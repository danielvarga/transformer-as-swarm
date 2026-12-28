"""Long, careful training of a small swarm as a generative model.

Same swarm, same rules as train.py: one stationary block shared by all boids and all rounds, independent
random births, no timer, and a stopping time the boids cannot foresee. What is new is all on the training side:

  big batches, a long cosine schedule and an exponential moving average of the weights
  a class-conditional Gaussian prior learned together with the encoder (--prior class), so the codes the swarm
      practises on are the codes it will be given
  --perc   compare drawn and real digit in the features of a small CNN reader, as well as by MMD
  --adv    a critic that sees digits drawn from *sampled* prompts, at a random round, next to real ones
  --smooth a price on abrupt changes of step, for clean trails
  flocks of varying size

The reader and the critic are scaffolding, like the encoder. The reader is trained here, with its own seed and
architecture; it is neither of the judges in eval_generative.py.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from eval_generative import Evaluator, show
from eval_samples import render, render_real
from swarm import ink_nll, out_of_frame_penalty, splat_mmd
from train import build, load_checkpoint, load_mnist, save_checkpoint

ROOT = Path(__file__).resolve().parent


class ClassPrior(nn.Module):
    """p(style | class) = N(mean_c, (A_c^T A_c)^-1) with A_c lower triangular."""

    def __init__(self, classes, d):
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(classes, d))
        self.log_diag = nn.Parameter(torch.zeros(classes, d))
        self.lower = nn.Parameter(torch.zeros(classes, d, d))

    def factor(self):
        return torch.tril(self.lower, -1) + torch.diag_embed(self.log_diag.exp())

    def kl(self, mu, logvar, lab):
        a = self.factor()[lab]
        diff = torch.einsum("bij,bj->bi", a, mu - self.mean[lab]).square().sum(-1)
        trace = (a.square().sum(1) * logvar.exp()).sum(-1)
        return 0.5 * (diff + trace - mu.shape[1] - logvar.sum(-1) - 2 * self.log_diag[lab].sum(-1)).mean()


class Reader(nn.Module):
    """Digit classifier whose feature maps define the perceptual distance."""

    def __init__(self, w=32):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(nn.Conv2d(1, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, stride=2, padding=1), nn.GELU()),
            nn.Sequential(nn.Conv2d(w, 2 * w, 3, padding=1), nn.GELU(), nn.Conv2d(2 * w, 2 * w, 3, stride=2, padding=1), nn.GELU()),
            nn.Sequential(nn.Conv2d(2 * w, 3 * w, 3, stride=2, padding=1), nn.GELU()),
        ])
        self.head = nn.Linear(3 * w * 16, 10)

    def maps(self, img):
        x, out = img.unsqueeze(1), []
        for s in self.stages:
            x = s(x)
            out.append(x)
        return out

    def forward(self, img):
        return self.head(self.maps(img)[-1].flatten(1))

    def distance(self, a, b):
        with torch.no_grad():
            mb = self.maps(b)
        unit = lambda m: m / (m.square().sum(1, keepdim=True) + 1e-3).sqrt()
        return sum((unit(x) - unit(y)).square().sum(1).mean() for x, y in zip(self.maps(a), mb))


def energy_distance(fake, real, lab_f, lab_r):
    """Energy distance between two labelled batches, computed inside each class: zero only if the distributions agree."""

    def mean_dist(a, b, la, lb, same):
        d2 = (a.square().sum(1)[:, None] + b.square().sum(1)[None] - 2 * a @ b.T).clamp_min(0)
        m = (la[:, None] == lb[None]).float()
        if same:
            m = m - torch.eye(len(a), device=a.device)
        return ((d2 + 1e-6).sqrt() * m).sum() / m.sum()

    return 2 * mean_dist(fake, real, lab_f, lab_r, False) - mean_dist(fake, fake, lab_f, lab_f, True) - mean_dist(real, real, lab_r, lab_r, True)


def get_reader(device, images, labels):
    path = ROOT / "runs" / "reader.pt"
    r = Reader().to(device)
    if path.exists():
        r.load_state_dict(torch.load(path, map_location=device))
    else:
        opt = torch.optim.AdamW(r.parameters(), lr=1e-3)
        for _ in range(6):
            for idx in torch.randperm(len(images), device=device).split(256):
                img = render_real(images[idx])
                img = (img + 0.1 * torch.rand(len(idx), 1, 1, device=device) * torch.randn_like(img)).clamp(0, 1.2)
                loss = F.cross_entropy(r(img), labels[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        torch.save(r.state_dict(), path)
    return r.eval().requires_grad_(False)


class Critic(nn.Module):
    """Class-conditional projection critic on rendered digits."""

    def __init__(self, w=48):
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(1, w, 3, padding=1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(w, 2 * w, 4, stride=2, padding=1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(2 * w, 2 * w, 3, padding=1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(2 * w, 4 * w, 4, stride=2, padding=1)), nn.LeakyReLU(0.2),
            nn.Flatten(), sn(nn.Linear(4 * w * 49, 256)), nn.LeakyReLU(0.2),
        )
        self.out = sn(nn.Linear(256, 1))
        self.cls = sn(nn.Embedding(10, 256))

    def forward(self, img, lab):
        h = self.net(img.unsqueeze(1))
        return self.out(h).squeeze(1) + (h * self.cls(lab)).sum(1)


@torch.no_grad()
def fit_aggregate(swarm, encoder, images, labels):
    """Gaussian per class matching the codes the swarm trains on: spread of the means plus average posterior width."""
    encoder.eval()
    mu, lv = (torch.cat(t).double() for t in zip(*[encoder(i) for i in images.split(1000)]))
    means, chols = [], []
    for c in range(10):
        m = mu[labels == c]
        cov = torch.cov(m.T) + torch.diag(lv[labels == c].exp().mean(0))
        means.append(m.mean(0))
        chols.append(torch.linalg.cholesky(cov + 1e-6 * torch.eye(len(cov), device=cov.device, dtype=cov.dtype)))
    return swarm.set_prior(torch.stack(means).float(), torch.stack(chols).float())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--init", help="continue from this checkpoint (its architecture wins)")
    p.add_argument("--d-style", type=int, default=50)
    p.add_argument("--d-extra", type=int, default=0)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--ffn-layers", type=int, default=2)
    p.add_argument("--nhead", type=int, default=2)
    p.add_argument("--no-attention", action="store_true")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--stop-max", type=int, default=128)
    p.add_argument("--stop-samples", type=int, default=2)
    p.add_argument("--sizes", type=int, nargs="+", default=[64], help="flock sizes, one drawn per batch")
    p.add_argument("--encoder", choices=["small", "big"], default="big")
    p.add_argument("--prior", choices=["normal", "class"], default="class")
    p.add_argument("--beta", type=float, default=3e-4)
    p.add_argument("--nll-weight", type=float, default=0.05)
    p.add_argument("--perc", type=float, default=0.0)
    p.add_argument("--adv", type=float, default=0.0)
    p.add_argument("--ed", type=float, default=0.0, help="weight of the energy distance, per class, between reader features of real digits and of digits drawn from sampled prompts")
    p.add_argument("--adv-sigma", type=float, default=1.2, help="pen width shown to the critic: wide enough to hide the dots")
    p.add_argument("--adv-start", type=int, default=0)
    p.add_argument("--critic-lr", type=float, default=4e-4)
    p.add_argument("--smooth", type=float, default=0.0)
    p.add_argument("--noise", type=float, default=0.02)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--iters", type=int, default=6000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--mem", type=float, default=0.46, help="largest share of the GPU's memory this run may take")
    p.add_argument("--compile", action="store_true")
    a = p.parse_args()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.mem)  # the machine is shared
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    cfg = dict(n_boids=64, d_style=a.d_style, d_extra=a.d_extra, nhead=a.nhead, hidden=a.hidden, ffn_layers=a.ffn_layers,
               steps=a.steps, step_scale=0.1, code_radius=2.0, pin_class=True, init_iid=True, no_attention=a.no_attention,
               encoder=a.encoder, sigmas=[0.75, 1.5, 3.0], tune=vars(a))
    if a.init:
        swarm, encoder, old = load_checkpoint(a.init, device)
        cfg = {**old, "tune": vars(a)}
    else:
        swarm, encoder = build(cfg, device)
    first, sig = cfg["steps"], cfg["sigmas"]
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    images, labels = load_mnist(True, device)
    prior = ClassPrior(10, cfg["d_style"]).to(device)
    if a.init and swarm.prior is not None:
        with torch.no_grad():  # start the learned prior at the fitted one
            mean, basis = swarm.prior
            prec = torch.linalg.inv((basis @ basis.transpose(1, 2)).double())
            flip = torch.linalg.cholesky(prec.flip(1, 2)).flip(1, 2)  # prec = U U^T with U upper, so A = U^T is lower
            low = flip.transpose(1, 2).float()
            prior.mean.copy_(mean)
            prior.log_diag.copy_(low.diagonal(dim1=1, dim2=2).log())
            prior.lower.copy_(torch.tril(low, -1))
    reader = get_reader(device, images, labels) if a.perc or a.ed else None
    if a.ed:
        with torch.no_grad():  # per-stage scale, so that distances are of order one
            maps = reader.maps(render_real(images[:2000]))
            scale = [(m.flatten(1).var(0).sum() * len(maps)).sqrt() for m in maps]
        embed = lambda im: torch.cat([m.flatten(1) / c for m, c in zip(reader.maps(im), scale)], 1)
    params = list(swarm.parameters()) + list(encoder.parameters()) + list(prior.parameters())
    print(f"swarm params {sum(q.numel() for q in swarm.parameters()):,}, habitat {swarm.d}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=1e-4, fused=True)
    lr_at = lambda i: min(1.0, (i + 1) / a.warmup) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, i / a.iters))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    if a.adv:
        critic = Critic().to(device)
        copt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr, betas=(0.0, 0.99))
    ema_s, ema_e = copy.deepcopy(swarm).eval().requires_grad_(False), copy.deepcopy(encoder).eval().requires_grad_(False)
    evaluator = Evaluator(device, "val")
    mask = swarm.update_mask
    block = torch.compile(swarm.block) if a.compile else swarm.block

    def digit_loss(xy, img):
        loss = splat_mmd(xy, img, sig) + a.nll_weight * ink_nll(xy, img) + out_of_frame_penalty(xy)
        if a.perc:
            loss = loss + a.perc * reader.distance(render(xy), render_real(img))
        return loss

    skipped, t0, sums, best = 0, time.time(), {}, float("inf")
    swarm.train(), encoder.train()
    for it in range(a.iters):
        n = a.sizes[int(torch.randint(len(a.sizes), ()))]
        swarm.n_boids = n
        bs = a.batch * 64 // max(n, 64)
        idx = torch.randint(len(images), (bs,), device=device)
        img, lab = images[idx], labels[idx]
        mu, logvar = encoder(img)
        logvar = logvar.clamp(-12, 4)
        style = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        kl = prior.kl(mu, logvar, lab) if a.prior == "class" else 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum(-1).mean()
        # keeps the learned prior from drifting to an arbitrary scale
        anchor = 1e-6 * (mu.square().sum(-1).mean() + logvar.square().sum(-1).mean())
        x = swarm.initial_state(lab, style)
        extra = int(torch.randint(1, a.stop_max - first + 1, ()))
        scored = {first + extra} | {first + 1 + int(torch.randint(extra, ())) for _ in range(a.stop_samples - 1)}
        late, jerk, prev, v = 0.0, 0.0, x[..., :2], None
        for t in range(1, first + extra + 1):
            x = block(x, mask)
            if t <= first and a.smooth:
                step = (x[..., :2] - prev) * 14
                if v is not None:
                    jerk = jerk + (step - v).square().sum(-1).mean() / (first - 1)
                v, prev = step, x[..., :2]
            if t == first:
                early = digit_loss(x[..., :2], img)
                x = x + a.noise * torch.randn_like(x) * mask
            elif t in scored:
                late = late + digit_loss(x[..., :2], img) / len(scored)
        loss = early + late + a.beta * kl + anchor + a.smooth * jerk
        gan = cl = torch.zeros((), device=device)
        ed = torch.zeros((), device=device)
        if (a.adv or a.ed) and it >= a.adv_start:
            # the other half of a generative model: digits from prompts nobody encoded
            eps = torch.randn(bs, cfg["d_style"], device=device)
            z = eps
            if a.prior == "class":
                z = prior.mean[lab] + torch.linalg.solve_triangular(prior.factor()[lab], eps.unsqueeze(-1), upper=False).squeeze(-1)
            y = swarm.initial_state(lab, z.detach())
            for _ in range(first + int(torch.randint(0, 33, ()))):
                y = block(y, mask)
            y = y[..., :2]
            loss = loss + out_of_frame_penalty(y)
            real_i = torch.randint(len(images), (bs,), device=device)
            real_l = labels[real_i]
            if a.ed:
                with torch.no_grad():
                    fr = embed(render_real(images[real_i]))
                ed = energy_distance(embed(render(y)), fr, lab, real_l)
                loss = loss + a.ed * ed
            if a.adv:
                noisy = lambda im: im + 0.05 * torch.randn_like(im)
                fake, real = render(y, a.adv_sigma), render_real(images[real_i], a.adv_sigma)
                critic.requires_grad_(True)
                cl = F.relu(1 - critic(noisy(real), real_l)).mean() + F.relu(1 + critic(noisy(fake.detach()), lab)).mean()
                copt.zero_grad(set_to_none=True)
                cl.backward()
                copt.step()
                critic.requires_grad_(False)
                gan = -critic(noisy(fake), lab).mean()
                loss = loss + a.adv * gan
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, a.clip)
        if norm.isfinite():
            opt.step()
        else:
            skipped += 1
        sched.step()
        decay = min(a.ema, (it + 1) / (it + 10))
        with torch.no_grad():
            for e, m in ((ema_s, swarm), (ema_e, encoder)):
                torch._foreach_lerp_(list(e.parameters()), list(m.parameters()), 1 - decay)
        for k, val in dict(early=early, late=late, kl=kl, gan=gan, critic=cl, ed=ed, jerk=jerk, norm=norm).items():
            sums[k] = sums.get(k, 0.0) + (val.detach() if torch.is_tensor(val) else val)
        if (it + 1) % a.log_every == 0:
            print(f"it {it + 1} " + " ".join(f"{k} {float(val) / a.log_every:.4f}" for k, val in sums.items())
                  + f" skipped {skipped} {(time.time() - t0) / (it + 1):.3f}s/it", flush=True)
            sums = {}
        if (it + 1) % a.eval_every == 0 or it + 1 == a.iters:
            fit_aggregate(ema_s, ema_e, images, labels)
            ema_s.n_boids = 64
            r = evaluator(ema_s, ema_e, per_class=1000 if it + 1 == a.iters else 500)
            print("=== " + show(f"it {it + 1}", r), flush=True)
            save_checkpoint(run / "last.pt", ema_s, ema_e, cfg, it + 1)
            score = sum(v["fd"] for v in r.values() if isinstance(v, dict))
            if score < best:
                best = score
                save_checkpoint(run / "best.pt", ema_s, ema_e, cfg, it + 1)


if __name__ == "__main__":
    main()
