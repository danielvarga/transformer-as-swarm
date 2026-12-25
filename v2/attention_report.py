"""Quick read on how much a checkpoint leans on attention (a short form of ablate_attention.py).

  python attention_report.py runs/x/last.pt [more checkpoints] [--max-test 1000]

Per checkpoint: test MMD of the full model and under four interventions, plus how selective the
attention is (entropy as a fraction of uniform's, and the share of the attention move that is
*not* a common displacement of the whole swarm).
"""

import argparse
import math

import torch

from ablate_attention import mmd_each, rollout
from train import load_checkpoint, load_mnist

MODES = ("full", "no_attention", "uniform", "mean_message", "no_ffn")


@torch.no_grad()
def report(path, images, labels, device, batch_size=250):
    swarm, encoder, cfg = load_checkpoint(path, device)
    swarm.eval()
    encoder.eval()
    styles = torch.cat([encoder(images[i : i + batch_size])[0] for i in range(0, len(images), batch_size)])
    out = {}
    for mode in MODES:
        vals = [
            mmd_each(rollout(swarm, labels[i : i + batch_size], styles[i : i + batch_size], mode)[..., :2], images[i : i + batch_size], cfg["sigmas"])
            for i in range(0, len(images), batch_size)
        ]
        out[mode] = torch.cat(vals).mean().item()
    # selectivity, on the first batch
    _, _, attns = swarm(labels[:batch_size], styles[:batch_size], return_attn=True)
    ent = torch.stack([-(a * a.clamp_min(1e-12).log()).sum(-1).mean() for a in attns]) / math.log(swarm.n_boids)
    out["entropy_min"], out["entropy_mean"] = ent.min().item(), ent.mean().item()
    _, flocks, solos = swarm.decompose(labels[:batch_size], styles[:batch_size])
    flock = torch.stack(flocks)[..., :2]
    solo = torch.stack(solos)[..., :2]
    out["individual_share"] = ((flock - flock.mean(dim=2, keepdim=True)).pow(2).sum() / flock.pow(2).sum()).item()
    out["flock_vs_solo"] = (flock.pow(2).sum() / solo.pow(2).sum()).sqrt().item()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--max-test", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    images, labels = load_mnist(train=False, device=device)
    images, labels = images[: args.max_test], labels[: args.max_test]
    print(f"{'checkpoint':28s} {'full':>7s} {'no-attn':>8s} {'uniform':>8s} {'bcast':>7s} {'no-ffn':>7s} {'entropy min/mean':>17s} {'indiv.':>7s} {'flock/solo':>10s}")
    for path in args.checkpoints:
        r = report(path, images, labels, device)
        rel = lambda m: f"{(r[m] / r['full'] - 1) * 100:+.0f}%"
        print(
            f"{path[-28:]:28s} {r['full']:7.4f} {rel('no_attention'):>8s} {rel('uniform'):>8s} {rel('mean_message'):>7s} {rel('no_ffn'):>7s} "
            f"{r['entropy_min']:8.3f}/{r['entropy_mean']:.3f} {r['individual_share']:7.1%} {r['flock_vs_solo']:10.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
