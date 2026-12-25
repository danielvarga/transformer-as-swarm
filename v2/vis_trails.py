"""Prior samples with each boid's path from the sunflower disk to the digit drawn as a thin trail.

  python vis_trails.py models/hq.pt [--n-boids 256] [--per-class 6] [--out figures/hq/trails.png]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.collections import LineCollection

from train import fit_prior, load_checkpoint, load_mnist
from vis import boid_colors


@torch.no_grad()
def trails_figure(swarm, path, device, per_class=6, seed=1, cell=2.2):
    swarm.eval()
    labels = torch.arange(10, device=device).repeat_interleave(per_class)
    _, traj = swarm(labels, swarm.sample_style(labels, torch.Generator().manual_seed(seed)), return_traj=True)
    traj = torch.stack([t[..., :2] for t in traj], dim=2).cpu().numpy()  # (B, N, T+1, 2)
    colors = boid_colors(swarm.init_xy)
    fig, axes = plt.subplots(10, per_class, figsize=(cell * per_class, cell * 10))
    for i, ax in enumerate(axes.ravel()):
        ax.add_collection(LineCollection(traj[i], colors=colors, linewidths=0.25, alpha=0.45))
        ax.scatter(traj[i, :, -1, 0], traj[i, :, -1, 1], s=2.2, c="k", linewidths=0, zorder=3)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.3)
    fig.subplots_adjust(wspace=0.03, hspace=0.03, left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--n-boids", type=int, default=256)
    parser.add_argument("--per-class", type=int, default=6)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    swarm, encoder, _ = load_checkpoint(args.checkpoint, device)
    if swarm.prior is None and swarm.d_style > 2:
        fit_prior(swarm, encoder, *[t[:20000] for t in load_mnist(train=True, device=device)])
    swarm.resize(args.n_boids)
    out = Path(args.out or Path(args.checkpoint).with_name("trails.png"))
    trails_figure(swarm, out, device, args.per_class)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
