"""Sample quality of a trained swarm: are prior samples the right digit, and as varied as real ones?

`splat_mmd` scores reconstructions. This scores what the swarm generates on its own.
Real digits and generated clouds are rendered with the same pen (a Gaussian of 0.75 px: the ink
is blurred, the boids are splatted), and a small CNN "judge" trained on rendered real digits looks at both:

  accuracy   fraction of prior samples the judge assigns to the class that was asked for
  frechet    Frechet distance between judge features of generated and real test digits
             (the same number for real train vs real test is the floor)
  spread     within-class feature variance of the samples relative to real digits
             (1 = as varied as real handwriting, << 1 = one template per digit)

  python eval_samples.py models/hq.pt [--prior fitted|standard] [--grid out.png]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from swarm import blur_image, splat
from train import fit_prior, load_checkpoint, load_mnist

ROOT = Path(__file__).resolve().parent


def render(xy, sigma_px=0.75):
    """Point clouds (B, N, 2) -> images (B, 28, 28) scaled to peak 1, like a pen stroke."""
    w = torch.full(xy.shape[:2], 1.0 / xy.shape[1], device=xy.device)
    img = splat(xy, w, sigma_px)
    return img / img.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def render_real(img, sigma_px=0.75):
    """Real digits (B, 28, 28) drawn with the same pen: what a cloud of infinitely many boids on the ink would render to."""
    out = blur_image(img, sigma_px)
    return out / out.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


class Judge(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
        )
        self.head = nn.Linear(128, 10)

    def features(self, img):
        return self.conv(img.unsqueeze(1))

    def forward(self, img):
        return self.head(self.features(img))


def get_judge(device, epochs=4, seed=0):
    """Train (or load) the judge on rendered real digits."""
    path = ROOT / "runs" / "judge_pen.pt"
    judge = Judge().to(device)
    if path.exists():
        judge.load_state_dict(torch.load(path, map_location=device))
        return judge.eval()
    torch.manual_seed(seed)
    images, labels = load_mnist(train=True, device=device)
    opt = torch.optim.Adam(judge.parameters(), lr=1e-3)
    for _ in range(epochs):
        perm = torch.randperm(images.shape[0], device=device)
        for i in range(0, images.shape[0], 256):
            idx = perm[i : i + 256]
            loss = F.cross_entropy(judge(render_real(images[idx])), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    path.parent.mkdir(exist_ok=True)
    torch.save(judge.state_dict(), path)
    return judge.eval()


@torch.no_grad()
def judge_stats(judge, imgs, batch_size=500):
    feats, preds = [], []
    for i in range(0, imgs.shape[0], batch_size):
        f = judge.features(imgs[i : i + batch_size])
        feats.append(f.cpu())
        preds.append(judge.head(f).argmax(dim=-1).cpu())
    return torch.cat(feats).double().numpy(), torch.cat(preds)


def frechet(a, b):
    mu_a, mu_b = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # trace of the matrix square root of ca @ cb, via the eigenvalues of the product
    eig = np.linalg.eigvals(ca @ cb)
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * np.sqrt(np.clip(eig.real, 0, None)).sum())


def class_spread(feats, labels):
    """Per-class total feature variance."""
    labels = labels.numpy()
    return np.array([feats[labels == c].var(axis=0).sum() for c in range(10)])


@torch.no_grad()
def generate(swarm, labels, style, device, batch_size=250):
    out = []
    for i in range(0, labels.shape[0], batch_size):
        out.append(swarm(labels[i : i + batch_size].to(device), style[i : i + batch_size].to(device))[..., :2])
    return torch.cat(out)


def evaluate_samples(swarm, encoder, device, prior="standard", n_points=256, per_class=1000, seed=0, temperature=1.0):
    judge = get_judge(device)
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    test_img, test_lab = load_mnist(train=False, device=device)
    train_img, train_lab = load_mnist(train=True, device=device)
    real_feats, real_pred = judge_stats(judge, render_real(test_img))
    ref_feats, _ = judge_stats(judge, render_real(train_img[:10000]))

    if prior == "standard":
        swarm.prior = None
    elif swarm.prior is None:
        fit_prior(swarm, encoder, train_img, train_lab)
    trained_n = swarm.n_boids
    swarm.resize(n_points)
    labels = torch.arange(10).repeat_interleave(per_class)
    style = swarm.sample_style(labels.to(device), gen, temperature)
    clouds = generate(swarm, labels, style, device)
    gen_feats, gen_pred = judge_stats(judge, render(clouds))
    mu = torch.cat([encoder(test_img[i : i + 500])[0] for i in range(0, test_img.shape[0], 500)])
    rec_feats, rec_pred = judge_stats(judge, render(generate(swarm, test_lab, mu, device)))
    swarm.resize(trained_n)

    test_lab_cpu = test_lab.cpu()
    spread_real = class_spread(real_feats, test_lab_cpu)
    return {
        "prior": prior,
        "temperature": temperature,
        "n_points": n_points,
        "accuracy_real": (real_pred == test_lab_cpu).float().mean().item(),
        "accuracy_recon": (rec_pred == test_lab_cpu).float().mean().item(),
        "accuracy_prior": (gen_pred == labels).float().mean().item(),
        "accuracy_prior_per_class": [(gen_pred[labels == c] == c).float().mean().item() for c in range(10)],
        "frechet_floor": frechet(ref_feats, real_feats),
        "frechet_recon": frechet(rec_feats, real_feats),
        "frechet_prior": frechet(gen_feats, real_feats),
        "spread_prior": float((class_spread(gen_feats, labels) / spread_real).mean()),
        "spread_recon": float((class_spread(rec_feats, test_lab_cpu) / spread_real).mean()),
        "in_frame": (clouds.abs() <= 1).all(dim=-1).float().mean().item(),
    }


def sample_figure(swarm, path, device, n_points=256, per_class=12, seed=1, temperature=1.0, rendered=True):
    """Rows: classes. Columns: independent prior draws, shown the way the judge sees them (or as dots)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gen = torch.Generator().manual_seed(seed)
    trained_n = swarm.n_boids
    swarm.resize(n_points)
    labels = torch.arange(10).repeat_interleave(per_class)
    clouds = generate(swarm, labels, swarm.sample_style(labels.to(device), gen, temperature), device)
    swarm.resize(trained_n)
    fig, axes = plt.subplots(10, per_class, figsize=(1.1 * per_class, 11))
    imgs = render(clouds).cpu()
    clouds = clouds.cpu()
    for i, ax in enumerate(axes.ravel()):
        if rendered:
            ax.imshow(imgs[i], cmap="gray_r", extent=(-1, 1, -1, 1), vmin=0, vmax=1)
        else:
            ax.scatter(clouds[i, :, 0], clouds[i, :, 1], s=1.5, c="k", linewidths=0)
            ax.set_xlim(-1, 1)
            ax.set_ylim(-1, 1)
            ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.3)
    fig.subplots_adjust(wspace=0.04, hspace=0.04, left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--prior", choices=["standard", "fitted"], default="fitted",
                        help="standard: z ~ N(0, I). fitted: class-conditional Gaussian fitted to the encoder's means on the training set")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--n-points", type=int, default=256)
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--grid", default=None, help="also write a sample grid to this path")
    parser.add_argument("--dots", action="store_true", help="draw the grid as boids rather than rendered ink")
    parser.add_argument("--json", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"))
    swarm, encoder, _ = load_checkpoint(args.checkpoint, device)
    swarm.eval()
    encoder.eval()
    stats = evaluate_samples(swarm, encoder, device, args.prior, args.n_points, args.per_class, temperature=args.temperature)
    print(json.dumps(stats, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(stats, indent=2))
    if args.grid:
        sample_figure(swarm, args.grid, device, args.n_points, temperature=args.temperature, rendered=not args.dots)


if __name__ == "__main__":
    main()
