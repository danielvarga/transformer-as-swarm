"""Real digits next to each model's prior samples, drawn with the same pen. Unselected draws.

  python compare_grid.py out.png ckpt1 ckpt2 ... [--age 32] [--n 64]
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from eval_samples import render, render_real
from train import load_checkpoint, load_mnist

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("ckpts", nargs="+")
p.add_argument("--age", type=int, default=32)
p.add_argument("--n", type=int, default=64)
p.add_argument("--per-class", type=int, default=8)
a = p.parse_args()
dev = torch.device("cuda")
img, lab = load_mnist(True, dev)
want = torch.arange(10, device=dev).repeat_interleave(a.per_class)
real = render_real(torch.cat([img[50000:][lab[50000:] == c][: a.per_class] for c in range(10)]))
panels = [("real", real)]
for c in a.ckpts:
    m, _, _ = load_checkpoint(c, dev)
    m.eval().resize(a.n)
    torch.manual_seed(11)
    with torch.no_grad():
        x = m.initial_state(want, m.sample_style(want, torch.Generator().manual_seed(11)))
        for _ in range(a.age):
            x = m.block(x, m.update_mask)
    panels.append((c.replace("/last.pt", "").replace("runs/", ""), render(x[..., :2])))
fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 6), squeeze=False)
for ax, (name, ims) in zip(axes[0], panels):
    ax.imshow(ims.cpu().view(10, a.per_class, 28, 28).permute(0, 2, 1, 3).reshape(280, -1), cmap="gray_r", vmin=0, vmax=1)
    ax.set_title(name, fontsize=11)
    ax.axis("off")
fig.tight_layout()
fig.savefig(a.out, dpi=90)
