"""Draw a preview and a thumbnail for every model on the web app's picker, into web/previews/.

    python web/make_previews.py [name ...]

<name>.png        10 x 10 digits: one class per row, ten prior samples each
<name>.thumb.png  0 to 9 once each, in two rows
Boids are black dots at the model's settling step, on the trails that brought them from the sunflower.
Models are read from web/models/*.js, so the pictures show exactly what the page runs.
"""

import base64
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from PIL import Image

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB.parent))
from swarm import Swarm  # noqa: E402
from vis import boid_colors  # noqa: E402


def load(name):
    text = (WEB / "models" / f"{name}.js").read_text()
    m = json.loads(text[text.index(".push(") + 6 : text.rindex(")")])
    arr = lambda s, *shape: torch.from_numpy(np.frombuffer(base64.b64decode(s), "<f4").copy()).reshape(shape)
    s = m.get("d_style", m["d"] - 4)
    swarm = Swarm(n_boids=256, d_style=s, d_extra=m["d"] - 4 - s, nhead=m["nhead"], hidden=m["ffn"][0]["out"],
                  ffn_layers=len(m["ffn"]) - 1, steps=m["steps"], step_scale=m["step_scale"], disk_radius=m["disk_radius"])
    d, block = m["d"], swarm.block
    with torch.no_grad():
        swarm.codes.copy_(torch.tensor(m["codes"]))
        swarm.update_mask.copy_(torch.tensor(m["update_mask"]))
        block.qkv.weight.copy_(arr(m["qkv"], -1, d))
        block.out.weight.copy_(arr(m["out_w"], d, d))
        block.out.bias.copy_(arr(m["out_b"], d))
        for layer, w in zip(block.ffn[::2], m["ffn"]):
            layer.weight.copy_(arr(w["w"], w["out"], w["in"]))
            layer.bias.copy_(arr(w["b"], w["out"]))
    if "prior" in m:
        swarm.prior = arr(m["prior"]["mean"], 10, s), arr(m["prior"]["basis"], 10, s, s)
    return swarm.eval()


@torch.no_grad()
def draw(swarm, labels, rows, cols, cell, path, dpi, dot, line, alpha):
    style = swarm.sample_style(labels, torch.Generator().manual_seed(1))
    _, traj = swarm(labels, style, return_traj=True)
    traj = torch.stack([x[..., :2] for x in traj], dim=2).numpy()  # (digits, boids, steps + 1, 2)
    fig, axes = plt.subplots(rows, cols, figsize=(cell * cols, cell * rows))
    for ax, t in zip(axes.ravel(), traj):
        ax.add_collection(LineCollection(t, colors=boid_colors(swarm.init_xy), linewidths=line, alpha=alpha))
        ax.scatter(t[:, -1, 0], t[:, -1, 1], s=dot, c="k", linewidths=0, zorder=3)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set(linewidth=0.3, color="0.6")
    fig.subplots_adjust(wspace=0.05, hspace=0.05, left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    Image.open(path).convert("RGB").quantize(128, dither=Image.Dither.NONE).save(path, optimize=True)  # a quarter of the size


def make(name):
    torch.set_num_threads(4)
    swarm, out = load(name), WEB / "previews"
    digits = torch.arange(10)
    draw(swarm, digits.repeat_interleave(10), 10, 10, 1.45, out / f"{name}.png", 110, 1.6, 0.25, 0.5)
    draw(swarm.resize(128), digits, 2, 5, 1.0, out / f"{name}.thumb.png", 128, 1.8, 0.3, 0.6)
    return name


if __name__ == "__main__":
    (WEB / "previews").mkdir(exist_ok=True)
    names = sys.argv[1:] or re.findall(r'<script src="models/(\w+)\.js"', (WEB / "index.html").read_text())
    with ProcessPoolExecutor(4) as pool:
        for name in pool.map(make, names):
            print("drew", name, flush=True)
