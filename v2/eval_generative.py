"""Judge a swarm as a generative model: only samples from its prior count, at several ages and flock sizes.

Two sets of real digits and two judges keep model selection honest:

  --split val   (default) compares with 10,000 *training* digits through judge A. Use this to choose between models.
  --split test  compares with the 10,000 test digits through judge B, a different network never used for
                choosing or training anything. Use this once, for the final table.

For each age and flock size, on class-balanced samples with random births:

  fd        Frechet distance to real digits in judge features, averaged over the ten classes (class-conditional,
            so a 4 drawn in place of a 9 or one template per class both cost). Lower is better; `floor` is real vs real.
  acc       fraction the judge reads as the digit that was asked for
  spread    within-class feature variance relative to real digits (1 = as varied as real handwriting)
  prec/rec  k-NN precision (does each sample look like some real digit?) and recall (is each real digit near a sample?)
  recon_fd  the same Frechet distance for reconstructions: what a perfect prompt sampler would give this swarm
Also jerk: RMS change of a boid's step between rounds up to the settling step, in MNIST pixels.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_samples import get_judge, render, render_real
from train import load_checkpoint, load_mnist

ROOT = Path(__file__).resolve().parent


class JudgeB(nn.Module):
    """A second reader with another architecture and seed, kept out of all model selection."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 48, 5, stride=2, padding=2), nn.BatchNorm2d(48), nn.SiLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1), nn.BatchNorm2d(96), nn.SiLU(),
            nn.Flatten(), nn.Dropout(0.2), nn.Linear(96 * 49, 128), nn.SiLU(),
        )
        self.head = nn.Linear(128, 10)

    def features(self, img):
        return self.conv(img.unsqueeze(1))

    def forward(self, img):
        return self.head(self.features(img))


def get_judge_b(device):
    path = ROOT / "runs" / "judge_b.pt"
    judge = JudgeB().to(device)
    if path.exists():
        judge.load_state_dict(torch.load(path, map_location=device))
        return judge.eval()
    torch.manual_seed(1234)
    images, labels = load_mnist(True, device)
    opt = torch.optim.AdamW(judge.parameters(), lr=1e-3)
    for _ in range(8):
        for idx in torch.randperm(len(images), device=device).split(256):
            loss = F.cross_entropy(judge(render_real(images[idx])), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(judge.state_dict(), path)
    return judge.eval()


@torch.no_grad()
def features(judge, imgs):
    fs = [judge.features(i) for i in imgs.split(1000)]
    return torch.cat(fs).double(), torch.cat([judge.head(f).argmax(-1) for f in fs])


def frechet(a, b):
    ca, cb = torch.cov(a.T), torch.cov(b.T)
    ev, u = torch.linalg.eigh(ca)
    root = u * ev.clamp_min(0).sqrt() @ u.T
    cross = torch.linalg.eigvalsh(root @ cb @ root).clamp_min(0).sqrt().sum()
    return ((a.mean(0) - b.mean(0)).square().sum() + ca.trace() + cb.trace() - 2 * cross).item()


def class_frechet(fa, la, fb, lb):
    return sum(frechet(fa[la == c], fb[lb == c]) for c in range(10)) / 10


def prec_rec(real, gen, k=5):
    real, gen = real.float(), gen.float()
    rr = torch.cdist(real, real).kthvalue(k + 1, dim=1).values
    gg = torch.cdist(gen, gen).kthvalue(k + 1, dim=1).values
    d = torch.cdist(gen, real)
    return (d <= rr).any(1).float().mean().item(), (d.T <= gg).any(1).float().mean().item()


class Evaluator:
    def __init__(self, device, split="val"):
        self.device = device
        self.judge = get_judge(device) if split == "val" else get_judge_b(device)
        train_img, train_lab = load_mnist(True, device)
        if split == "val":
            self.img, self.lab = train_img[50000:], train_lab[50000:]
        else:
            self.img, self.lab = load_mnist(False, device)
        self.feat, pred = features(self.judge, render_real(self.img))
        other, _ = features(self.judge, render_real(train_img[:10000]))
        self.floor = class_frechet(other, train_lab[:10000], self.feat, self.lab)
        self.acc_real = (pred == self.lab).float().mean().item()
        self.spread_real = torch.stack([self.feat[self.lab == c].var(0).sum() for c in range(10)])

    @torch.no_grad()
    def rollout(self, swarm, labels, style, ages):
        out = {t: [] for t in ages}
        for lab, z in zip(labels.split(1000), style.split(1000)):
            x = swarm.initial_state(lab, z)
            for t in range(1, max(ages) + 1):
                x = swarm.block(x, swarm.update_mask)
                if t in out:
                    out[t].append(render(x[..., :2].nan_to_num(9.0)))
        return {t: torch.cat(v) for t, v in out.items()}

    def score(self, imgs, labels):
        f, pred = features(self.judge, imgs)
        spread = torch.stack([f[labels == c].var(0).sum() for c in range(10)]) / self.spread_real
        p, r = zip(*[prec_rec(self.feat[self.lab == c], f[labels == c]) for c in range(10)])
        return dict(fd=class_frechet(f, labels, self.feat, self.lab), acc=(pred == labels).float().mean().item(),
                    spread=spread.mean().item(), prec=sum(p) / 10, rec=sum(r) / 10)

    @torch.no_grad()
    def __call__(self, swarm, encoder=None, ages=(32, 128), sizes=(64, 256), per_class=1000, seed=5):
        swarm.eval()
        trained_n, iid = swarm.n_boids, swarm.init_iid
        state = torch.random.get_rng_state(), torch.cuda.get_rng_state()
        torch.manual_seed(seed)
        lab = torch.arange(10, device=self.device).repeat_interleave(per_class)
        z = swarm.sample_style(lab, torch.Generator().manual_seed(seed))
        swarm.init_iid, report = True, {}
        for n in sizes:
            swarm.resize(n)
            for t, imgs in self.rollout(swarm, lab, z, ages).items():
                report[f"n{n}_t{t}"] = self.score(imgs, lab)
        if encoder is not None:
            encoder.eval()
            swarm.resize(sizes[0])
            mu = torch.cat([encoder(i)[0] for i in self.img.split(1000)])
            report["recon_fd"] = self.score(self.rollout(swarm, self.lab, mu, ages[:1])[ages[0]], self.lab)["fd"]
        swarm.resize(trained_n)
        x = swarm.initial_state(lab[::10], z[::10])
        p = [x[..., :2]]
        for _ in range(swarm.steps):
            x = swarm.block(x, swarm.update_mask)
            p.append(x[..., :2])
        report["jerk"] = (torch.stack(p).diff(dim=0) * 14).diff(dim=0).square().sum(-1).mean().sqrt().item()
        swarm.init_iid = iid
        torch.random.set_rng_state(state[0])
        torch.cuda.set_rng_state(state[1])
        return report


def show(name, r):
    cells = "  ".join(f"{k}: fd {v['fd']:.2f} acc {v['acc']:.3f} spr {v['spread']:.2f} P {v['prec']:.2f} R {v['rec']:.2f}" for k, v in r.items() if isinstance(v, dict))
    return f"{name:26} {cells}  recon_fd {r.get('recon_fd', float('nan')):.2f}  jerk {r['jerk']:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--ages", type=int, nargs="+", default=[32, 128])
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda")
    ev = Evaluator(device, args.split)
    print(f"floor fd {ev.floor:.2f}, judge accuracy on real digits {ev.acc_real:.3f}")
    out = {}
    for path in args.checkpoints:
        swarm, encoder, _ = load_checkpoint(path, device)
        out[path] = ev(swarm, encoder, tuple(args.ages), tuple(args.sizes))
        print(show(path.replace("/last.pt", "").replace("runs/", ""), out[path]), flush=True)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
