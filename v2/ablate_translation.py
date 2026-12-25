"""Separate digit placement from shape, and check the 256-boid rendering regime.

Both centering controls use privileged information and are diagnostics only:
the full model's final centroid, or the target image's ink centroid. In the latter
control BOTH full and ablated outputs are translated to the same target centroid.
No point is otherwise changed and no weight is trained.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from ablate_attention import mmd_each, paired_stats, rollout
from swarm import ink_measure, pixel_centers
from train import load_checkpoint, load_mnist


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--out", type=Path, default=root / "ablations/attention")
    parser.add_argument("--max-test", type=int, default=10000)
    parser.add_argument("--large-test", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    images, labels = load_mnist(False, "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "method": __doc__, "torch": torch.__version__, "python": platform.python_version(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "rollout_script_sha256": hashlib.sha256((root / "ablate_attention.py").read_bytes()).hexdigest(),
        "selection": "first N MNIST test images, deterministic encoder means, frozen weights",
        "models": {},
    }
    for name in ("final", "stable"):
        swarm, encoder, cfg = load_checkpoint(root / f"models/{name}.pt", "cpu")
        swarm.eval()
        encoder.eval()
        by_size = {}
        for n_boids, n_test in ((64, args.max_test), (256, args.large_test)):
            swarm.resize(n_boids)
            n_test = min(n_test, len(images))
            collected = {mode: {key: [] for key in ("raw", "full_centroid", "target_centroid", "centered_rms_px")}
                         for mode in ("full", "no_attention", "uniform", "mean_message")}
            for i in range(0, n_test, args.batch_size):
                img, lab = images[i:min(i + args.batch_size, n_test)], labels[i:min(i + args.batch_size, n_test)]
                mu, _ = encoder(img)
                full = rollout(swarm, lab, mu, "full")[..., :2]
                full_center = full.mean(1, keepdim=True)
                target = ink_measure(img)
                gx, gy = pixel_centers(img.shape[-1])
                target_center = torch.stack(((target * gx[None, None, :]).sum((-1, -2)),
                                             (target * gy[None, :, None]).sum((-1, -2))), -1)[:, None]
                for mode, metrics in collected.items():
                    xy = full if mode == "full" else rollout(swarm, lab, mu, mode)[..., :2]
                    center = xy.mean(1, keepdim=True)
                    metrics["raw"].append(mmd_each(xy, img, cfg["sigmas"]))
                    metrics["full_centroid"].append(mmd_each(xy - center + full_center, img, cfg["sigmas"]))
                    metrics["target_centroid"].append(mmd_each(xy - center + target_center, img, cfg["sigmas"]))
                    metrics["centered_rms_px"].append(((xy - center) - (full - full_center)).square().sum(-1).mean(1).sqrt() * 14)
            arrays = {f"{mode}_{key}": torch.cat(values).numpy()
                      for mode, metrics in collected.items() for key, values in metrics.items()}
            np.savez_compressed(args.out / f"translation_{name}_{n_boids}.npz", **arrays)
            conditions = {}
            for mode in collected:
                entry = {}
                for key in ("raw", "full_centroid", "target_centroid"):
                    values, baseline = arrays[f"{mode}_{key}"], arrays[f"full_{key}"]
                    entry[key] = {"mmd": float(values.mean()), "paired_delta": paired_stats(values, baseline)}
                entry["centered_rms_px"] = float(arrays[f"{mode}_centered_rms_px"].mean())
                conditions[mode] = entry
                print(f"{name:6s} N={n_boids:3d} {mode:13s} raw {entry['raw']['mmd']:.6f} "
                      f"full-centered {entry['full_centroid']['mmd']:.6f} "
                      f"target-centered {entry['target_centroid']['mmd']:.6f}", flush=True)
            by_size[str(n_boids)] = {"n_test": n_test, "conditions": conditions}
            results["models"][name] = by_size
            (args.out / "translation_controls.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
