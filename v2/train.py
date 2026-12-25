"""Train the swarm as a class-conditional VAE decoder on MNIST."""

import argparse
import json
import time
from pathlib import Path

import torch
import torchvision

from swarm import Encoder, Swarm, ink_nll, out_of_frame_penalty, sample_ink, sliced_wasserstein, splat_mmd

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


def load_mnist(train, device):
    ds = torchvision.datasets.MNIST(root=str(DATA_ROOT), train=train, download=True)
    images = ds.data.to(torch.float32).div_(255.0).to(device)  # (n, 28, 28), whole set lives on device
    labels = ds.targets.to(device)
    return images, labels


def build(cfg, device):
    swarm = Swarm(
        n_boids=cfg["n_boids"],
        d_style=cfg["d_style"],
        nhead=cfg["nhead"],
        hidden=cfg["hidden"],
        steps=cfg["steps"],
        step_scale=cfg["step_scale"],
        code_radius=cfg.get("code_radius", 1.0),
        pin_class=cfg.get("pin_class", False),
        ffn_layers=cfg.get("ffn_layers", 1),
        d_extra=cfg.get("d_extra", 0),
        init_jitter=cfg.get("init_jitter", 0.0),
        init_random=cfg.get("init_random", False),
        attention=not cfg.get("no_attention", False),
        init_iid=cfg.get("init_iid", False),
    ).to(device)
    encoder = Encoder(cfg["d_style"]).to(device)
    return swarm, encoder


def save_checkpoint(path, swarm, encoder, cfg, epoch):
    ckpt = {"swarm": swarm.state_dict(), "encoder": encoder.state_dict(), "cfg": cfg, "epoch": epoch}
    if swarm.prior is not None:
        ckpt["prior"] = tuple(t.cpu() for t in swarm.prior)
    torch.save(ckpt, path)


@torch.no_grad()
def fit_prior(swarm, encoder, images, labels, batch_size=1000):
    """Fit a Gaussian per class to the encoder's posterior means and hand it to the swarm as its style prior.

    With a wide latent and a small KL weight the codes of real digits do not fill N(0, I); they
    fill a class-dependent ellipsoid inside it. Sampling from that ellipsoid is what generates digits.
    """
    encoder.eval()
    mus = torch.cat([encoder(images[i : i + batch_size])[0] for i in range(0, images.shape[0], batch_size)]).cpu().double()
    labels = labels.cpu()
    means, chols = [], []
    for c in range(swarm.codes.shape[0]):
        m = mus[labels == c]
        cov = torch.cov(m.T) + 1e-6 * torch.eye(m.shape[1], dtype=torch.double)
        means.append(m.mean(0))
        chols.append(torch.linalg.cholesky(cov))
    return swarm.set_prior(torch.stack(means).float(), torch.stack(chols).float())


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    swarm, encoder = build(ckpt["cfg"], device)
    swarm.load_state_dict(ckpt["swarm"])
    encoder.load_state_dict(ckpt["encoder"])
    if "prior" in ckpt:
        swarm.set_prior(*ckpt["prior"])
    return swarm, encoder, ckpt["cfg"]


def kl_to_prior(mu, logvar):
    return 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(dim=-1).mean()


@torch.no_grad()
def evaluate(swarm, encoder, images, labels, cfg, batch_size=256):
    swarm.eval()
    encoder.eval()
    recon_total, kl_total, n = 0.0, 0.0, 0
    for i in range(0, images.shape[0], batch_size):
        img, lab = images[i : i + batch_size], labels[i : i + batch_size]
        mu, logvar = encoder(img)
        xy = swarm(lab, mu)[..., :2]
        recon_total += splat_mmd(xy, img, cfg["sigmas"]).item() * img.shape[0]
        kl_total += kl_to_prior(mu, logvar).item() * img.shape[0]
        n += img.shape[0]
    return recon_total / n, kl_total / n


@torch.no_grad()
def evaluate_hold(swarm, encoder, images, labels, cfg, horizons=(32, 64, 128), batch_size=256):
    """Keep running the block past the trained horizon: MMD and fraction of boids in frame at each horizon."""
    swarm.eval()
    encoder.eval()
    mmd = {h: 0.0 for h in horizons}
    inside = {h: 0.0 for h in horizons}
    n = 0
    for i in range(0, images.shape[0], batch_size):
        img, lab = images[i : i + batch_size], labels[i : i + batch_size]
        mu, _ = encoder(img)
        x = swarm(lab, mu)
        for t in range(swarm.steps + 1, max(horizons) + 1):
            x = swarm.block(x, swarm.update_mask)
            if t in mmd:
                mmd[t] += splat_mmd(x[..., :2], img, cfg["sigmas"]).item() * img.shape[0]
                inside[t] += (x[..., :2].abs() <= 1).all(dim=-1).float().mean().item() * img.shape[0]
        n += img.shape[0]
    return {h: (mmd[h] / n, inside[h] / n) for h in horizons}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/base")
    parser.add_argument("--n-boids", type=int, default=128)
    parser.add_argument("--d-style", type=int, default=2)
    parser.add_argument("--nhead", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--ffn-layers", type=int, default=1)
    parser.add_argument("--d-extra", type=int, default=0, help="scratch coordinates, zero at t=0")
    parser.add_argument("--init-jitter", type=float, default=0.0, help="training-time noise on the boids' birthplaces")
    births = parser.add_mutually_exclusive_group()
    births.add_argument("--init-iid", dest="births", action="store_const", const="iid", help="draw each boid independently and uniformly on the disk (default)")
    births.add_argument("--init-random", dest="births", action="store_const", const="random_sunflower", help="slide and turn the sunflower afresh for every training example")
    births.add_argument("--init-sunflower", dest="births", action="store_const", const="sunflower", help="use a fixed sunflower for every example")
    parser.set_defaults(births="iid")
    parser.add_argument("--no-attention", action="store_true", help="control: drop the flocking move, every boid moves on its own")
    parser.add_argument("--fit-prior", action="store_true", help="after each epoch fit the class-conditional style prior and sample from it")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--step-scale", type=float, default=0.1)
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.75, 1.5, 3.0])
    parser.add_argument("--mmd-weight", type=float, default=1.0)
    parser.add_argument("--swd-weight", type=float, default=0.0, help="sliced-Wasserstein weight (its scale is ~1/20 of the MMD's)")
    parser.add_argument("--n-proj", type=int, default=64)
    parser.add_argument("--nll-weight", type=float, default=0.0, help="weight of the boids' negative log-likelihood under the ink density")
    parser.add_argument("--nll-sigma", type=float, default=1.0, help="kernel width of that ink density, in pixels")
    parser.add_argument("--code-radius", type=float, default=1.0)
    parser.add_argument("--pin-class", action="store_true", help="block never writes to the class-code coordinates")
    parser.add_argument("--beta", type=float, default=0.01, help="final KL weight")
    parser.add_argument("--beta-warmup", type=float, default=2, help="epochs of linear KL warmup")
    parser.add_argument("--frame-weight", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=2000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init", default=None, help="fine-tune from this checkpoint; its architecture overrides the flags")
    parser.add_argument("--hold-steps", type=int, default=0, help="extra steps run past --steps during training, to teach the swarm to stay put")
    parser.add_argument("--hold-noise", type=float, default=0.02, help="jitter added to the state before the hold steps, so the digit is attracting")
    parser.add_argument("--hold-weight", type=float, default=1.0, help="weight of the MMD at the end of the hold")
    parser.add_argument("--still-weight", type=float, default=1.0, help="weight of the per-step movement during the hold, in units of step_scale^2")
    args = parser.parse_args()
    cfg = vars(args)
    birth_layout = cfg.pop("births")
    cfg["init_iid"] = birth_layout == "iid"
    cfg["init_random"] = birth_layout == "random_sunflower"
    if args.init:
        arch = torch.load(args.init, map_location="cpu", weights_only=False)["cfg"]
        for k in ("n_boids", "d_style", "nhead", "hidden", "ffn_layers", "steps", "step_scale", "code_radius", "pin_class"):
            cfg[k] = arch[k]
        cfg["d_extra"] = arch.get("d_extra", 0)
        cfg["no_attention"] = arch.get("no_attention", False)

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=2))

    train_img, train_lab = load_mnist(train=True, device=device)
    test_img, test_lab = load_mnist(train=False, device=device)
    if args.max_train:
        train_img, train_lab = train_img[: args.max_train], train_lab[: args.max_train]
    test_img, test_lab = test_img[: args.max_test], test_lab[: args.max_test]

    swarm, encoder = build(cfg, device)
    if args.init:
        init = torch.load(args.init, map_location=device, weights_only=False)
        swarm.load_state_dict(init["swarm"])
        encoder.load_state_dict(init["encoder"])
        print(f"fine-tuning from {args.init}")
    params = list(swarm.parameters()) + list(encoder.parameters())
    print(f"device {device}, swarm params {sum(p.numel() for p in swarm.parameters()):,}, encoder params {sum(p.numel() for p in encoder.parameters()):,}")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    n_train = train_img.shape[0]
    steps_per_epoch = n_train // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.1, anneal_strategy="cos"
    )

    from vis import sample_grid

    best = float("inf")
    step = 0
    for epoch in range(args.epochs):
        swarm.train()
        encoder.train()
        perm = torch.randperm(n_train, device=device)
        t0 = time.time()
        for i in range(steps_per_epoch):
            idx = perm[i * args.batch_size : (i + 1) * args.batch_size]
            img, lab = train_img[idx], train_lab[idx]
            beta = args.beta * min(1.0, (epoch + i / steps_per_epoch) / max(args.beta_warmup, 1e-9))

            mu, logvar = encoder(img)
            style = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            x = swarm(lab, style)
            xy = x[..., :2]
            recon = 0.0
            if args.mmd_weight:
                recon = recon + args.mmd_weight * splat_mmd(xy, img, args.sigmas)
            if args.swd_weight:
                recon = recon + args.swd_weight * sliced_wasserstein(xy, sample_ink(img, xy.shape[1]), args.n_proj)
            if args.nll_weight:
                recon = recon + args.nll_weight * ink_nll(xy, img, args.nll_sigma)
            kl = kl_to_prior(mu, logvar)
            frame = out_of_frame_penalty(xy)
            loss = recon + beta * kl + args.frame_weight * frame
            hold = still = torch.zeros((), device=device)
            if args.hold_steps:
                # Past the trained horizon the digit should be a resting point, and an attracting one.
                h = x + args.hold_noise * torch.randn_like(x) * swarm.update_mask
                for _ in range(args.hold_steps):
                    h_next = swarm.block(h, swarm.update_mask)
                    still = still + (h_next - h).pow(2).sum(dim=-1).mean() / cfg["step_scale"] ** 2
                    h = h_next
                still = still / args.hold_steps
                hold = splat_mmd(h[..., :2], img, args.sigmas)
                loss = loss + args.hold_weight * hold + args.still_weight * still + args.frame_weight * out_of_frame_penalty(h[..., :2])

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % args.log_every == 0:
                print(
                    f"epoch {epoch} step {i}/{steps_per_epoch} recon {recon.item():.4f} kl {kl.item():.3f} "
                    f"frame {frame.item():.5f} hold {hold.item():.4f} still {still.item():.5f} beta {beta:.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"{(time.time() - t0) / (i + 1):.3f}s/it",
                    flush=True,
                )
        test_recon, test_kl = evaluate(swarm, encoder, test_img, test_lab, cfg)
        print(f"=== epoch {epoch} done in {time.time() - t0:.0f}s: test recon {test_recon:.4f} test kl {test_kl:.3f}", flush=True)
        hold_stats = evaluate_hold(swarm, encoder, test_img[:500], test_lab[:500], cfg)
        print("    past step 16: " + ", ".join(f"t={h} mmd {m:.4f} in-frame {f:.0%}" for h, (m, f) in hold_stats.items()), flush=True)
        if args.fit_prior:
            fit_prior(swarm, encoder, train_img, train_lab)
        save_checkpoint(run / "last.pt", swarm, encoder, cfg, epoch)
        if test_recon < best:
            best = test_recon
            save_checkpoint(run / "best.pt", swarm, encoder, cfg, epoch)
        sample_grid(swarm, run / f"samples_epoch{epoch:02d}.png", device)


if __name__ == "__main__":
    main()
