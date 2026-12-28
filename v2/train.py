"""Train the swarm as a class-conditional VAE decoder on MNIST."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torchvision

from swarm import BigEncoder, Encoder, Swarm, ink_nll, out_of_frame_penalty, sample_ink, sliced_wasserstein, splat_mmd

DATA_ROOT = Path(os.environ.get("SWARM_DATA_ROOT", Path(__file__).resolve().parent.parent / "data"))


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
    encoder = (BigEncoder if cfg.get("encoder") == "big" else Encoder)(cfg["d_style"]).to(device)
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


class Pool:
    """Swarms that have already been running for a while, so that training sees old states without long backprop.

    A slot is refilled with a newborn swarm (one that has just run its first `steps` rounds) once it
    outlives the current maximum age or has lost too many boids. Ages are bookkeeping for the trainer;
    the boids never see them.
    """

    def __init__(self, size):
        self.size, self.x = size, None

    def refill(self, x, img, age, max_age):
        x = x.detach()
        if self.x is None:
            shape = (self.size,)
            self.x = x.new_zeros(shape + x.shape[1:])
            self.img = img.new_zeros(shape + img.shape[1:])
            self.age = torch.full(shape, 10**9, device=x.device)
        inside = (self.x[..., :2].abs() <= 1).all(-1).float().mean(-1)
        dead = (self.age >= max_age) | (inside < 0.5) | ~self.x.isfinite().all(-1).all(-1)
        slots = dead.nonzero().squeeze(1)[: x.shape[0]]
        n = len(slots)
        self.x[slots], self.img[slots], self.age[slots] = x[:n], img[:n], age

    def draw(self, n):
        alive = (self.age < 10**9).nonzero().squeeze(1)
        slots = alive[torch.randperm(len(alive), device=alive.device)[:n]]
        return slots, self.x[slots], self.img[slots]

    def put(self, slots, x, steps):
        self.x[slots] = x.detach()
        self.age[slots] += steps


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
    parser.add_argument("--stop-max", type=int, default=0, help="randomized stopping time: also score the digit at a round drawn uniformly from steps+1..stop-max")
    parser.add_argument("--stop-ramp", type=float, default=0.0, help="epochs over which the latest stopping time grows from steps+8 to stop-max")
    parser.add_argument("--stop-gate", type=float, default=0.0, help="widen the stopping range only while the late MMD is below this multiple of the MMD at --steps (replaces --stop-ramp)")
    parser.add_argument("--stop-samples", type=int, default=1, help="score this many random rounds of each continued run instead of one")
    parser.add_argument("--pool", type=int, default=0, help="with --stop-max: keep this many swarms running across batches and continue those, instead of backpropagating from birth")
    parser.add_argument("--pool-steps", type=int, default=32, help="longest stretch a pooled swarm is continued for in one batch")
    args = parser.parse_args()
    if args.stop_max and args.hold_steps:
        parser.error("--stop-max replaces --hold-steps")
    if args.pool and not args.stop_max:
        parser.error("--pool needs --stop-max")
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
    step = skipped = 0
    pool = Pool(args.pool) if args.pool else None
    latest, early_avg, late_avg = cfg["steps"] + 8, None, None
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

            elif args.stop_max:
                # The block is the same in every round and cannot know when it will be stopped, so the
                # digit has to be there at every round. No stillness term: boids may keep moving.
                first = cfg["steps"]
                if not args.stop_gate:
                    ramp = min(1.0, (epoch + i / steps_per_epoch) / max(args.stop_ramp, 1e-9))
                    latest = round(first + 8 + ramp * (args.stop_max - first - 8))
                if pool:
                    pool.refill(x, img, first, latest)
                    slots, h, target = pool.draw(img.shape[0])
                    n_more = int(torch.randint(1, args.pool_steps + 1, ()))
                else:
                    h, target = x, img
                    n_more = int(torch.randint(1, latest - first + 1, ()))
                h = h + args.hold_noise * torch.randn_like(h) * swarm.update_mask
                scored = {n_more} | set((torch.randperm(n_more)[: args.stop_samples - 1] + 1).tolist())
                late = 0.0
                for t in range(1, n_more + 1):
                    h = swarm.block(h, swarm.update_mask)
                    if t in scored:
                        hold = splat_mmd(h[..., :2], target, args.sigmas)
                        late = late + hold + args.frame_weight * out_of_frame_penalty(h[..., :2])
                        if args.nll_weight:
                            late = late + args.nll_weight * ink_nll(h[..., :2], target, args.nll_sigma)
                if pool:
                    pool.put(slots, h, n_more)
                loss = loss + args.hold_weight * late / len(scored)
                if args.stop_gate:
                    early = splat_mmd(xy.detach(), img, args.sigmas).item()
                    early_avg = early if early_avg is None else 0.95 * early_avg + 0.05 * early
                    if n_more > (latest - first) / 2 and hold.isfinite():  # judge readiness on the older half of the range
                        late_avg = hold.item() if late_avg is None else 0.9 * late_avg + 0.1 * hold.item()
                    if step % 10 == 9 and late_avg is not None and late_avg < args.stop_gate * early_avg:
                        latest = min(args.stop_max, latest + 1)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if norm.isfinite():
                opt.step()
            else:
                skipped += 1  # a long rollout blew up; one such step would turn every weight into NaN
            sched.step()
            step += 1
            if step % args.log_every == 0:
                print(
                    f"epoch {epoch} step {i}/{steps_per_epoch} recon {recon.item():.4f} kl {kl.item():.3f} "
                    f"frame {frame.item():.5f} hold {hold.item():.4f} still {still.item():.5f} {f'latest stop {latest} ' if args.stop_max else ''}beta {beta:.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"{(time.time() - t0) / (i + 1):.3f}s/it",
                    flush=True,
                )
        test_recon, test_kl = evaluate(swarm, encoder, test_img, test_lab, cfg)
        print(f"=== epoch {epoch} done in {time.time() - t0:.0f}s: test recon {test_recon:.4f} test kl {test_kl:.3f}", flush=True)
        horizons = (32, 64, 128, 512) if args.stop_max else (32, 64, 128)
        horizons = tuple(h for h in horizons if h > cfg["steps"])
        hold_stats = evaluate_hold(swarm, encoder, test_img[:500], test_lab[:500], cfg, horizons)
        print(f"    past step {cfg['steps']}: " + ", ".join(f"t={h} mmd {m:.4f} in-frame {f:.0%}" for h, (m, f) in hold_stats.items()) + (f", skipped {skipped}" if skipped else ""), flush=True)
        if args.fit_prior:
            fit_prior(swarm, encoder, train_img, train_lab)
        save_checkpoint(run / "last.pt", swarm, encoder, cfg, epoch)
        # With a randomized stop the best checkpoint is the one that is good over the whole trained range.
        scores = [test_recon] + [m for h, (m, _) in hold_stats.items() if h <= args.stop_max]
        score = sum(scores) / len(scores)
        if score < best:
            best = score
            save_checkpoint(run / "best.pt", swarm, encoder, cfg, epoch)
        sample_grid(swarm, run / f"samples_epoch{epoch:02d}.png", device)


if __name__ == "__main__":
    main()
