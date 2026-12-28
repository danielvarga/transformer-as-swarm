"""The same swarms photographed at several ages: does the digit survive, and does it stay the same digit?

  python vis_hold.py models/hq_iid.pt --out hold.png [--ages 16 32 64 128] [--n-boids 64]

Rows are ages, columns are prior samples (two per class). Boids are drawn as dots.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from train import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--out", required=True)
    parser.add_argument("--ages", type=int, nargs="+", default=[16, 32, 64, 96, 128])
    parser.add_argument("--n-boids", type=int, default=64)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--births", choices=["iid", "sunflower"], default="iid")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    swarm, _, _ = load_checkpoint(args.checkpoint, device)
    swarm.eval().resize(args.n_boids)
    swarm.init_iid = args.births == "iid"
    torch.manual_seed(3)
    labels = torch.arange(10, device=device).repeat_interleave(args.per_class)
    style = swarm.sample_style(labels, torch.Generator().manual_seed(1))
    fig, axes = plt.subplots(len(args.ages), len(labels), figsize=(len(labels), len(args.ages)), squeeze=False)
    with torch.no_grad():
        x = swarm.initial_state(labels, style)
        for t in range(1, max(args.ages) + 1):
            x = swarm.block(x, swarm.update_mask)
            if t in args.ages:
                row = axes[args.ages.index(t)]
                for ax, cloud in zip(row, x[..., :2].cpu()):
                    ax.scatter(cloud[:, 0], cloud[:, 1], s=2.5 * (64 / args.n_boids) ** 0.5, c="k", linewidths=0)
                    ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[], yticks=[], aspect="equal")
                row[0].set_ylabel(f"t={t}", fontsize=8)
    fig.subplots_adjust(wspace=0.04, hspace=0.04, left=0.03, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(args.out, dpi=100)


if __name__ == "__main__":
    main()
