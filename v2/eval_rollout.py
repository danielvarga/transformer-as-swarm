"""Compare reconstructions, prior samples and per-boid motion at common rollout horizons."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval_samples import class_spread, get_judge, judge_stats, render, render_real
from swarm import splat_mmd
from train import load_checkpoint, load_mnist


@torch.inference_mode()
def reconstruct(swarm, encoder, images, labels, horizons, sigmas):
    totals = {t: [0.0, 0.0] for t in horizons}
    for img, lab in zip(images.split(128), labels.split(128)):
        x = swarm.initial_state(lab, encoder(img)[0])
        for t in range(1, max(horizons) + 1):
            x = swarm.block(x, swarm.update_mask)
            if t in totals:
                xy = x[..., :2]
                totals[t][0] += splat_mmd(xy, img, sigmas).item() * len(img)
                totals[t][1] += (xy.abs() <= 1).all(-1).float().mean().item() * len(img)
    return {t: dict(mmd=m / len(images), in_frame=f / len(images)) for t, (m, f) in totals.items()}


@torch.inference_mode()
def prior_rollout(swarm, judge, reference_spread, labels, style, horizons):
    features = {t: [] for t in horizons}
    predictions = {t: [] for t in horizons}
    accel_sq, count = 0.0, 0
    for lab, z in zip(labels.split(64), style.split(64)):
        x = swarm.initial_state(lab, z)
        velocity = None
        for t in range(1, max(horizons) + 1):
            previous = x[..., :2]
            x = swarm.block(x, swarm.update_mask)
            xy = x[..., :2]
            delta = (xy - previous) * 14  # picture coordinates to MNIST pixels
            if 1 < t <= 16:
                accel_sq += (delta - velocity).square().sum().item()
                count += delta.shape[0] * delta.shape[1]
            velocity = delta
            if t in features:
                f, p = judge_stats(judge, render(xy))
                features[t].append(f)
                predictions[t].append(p)
    labels = labels.cpu()
    result = {}
    for t in horizons:
        feats = np.concatenate(features[t])
        acc = (torch.cat(predictions[t]) == labels).float().mean().item()
        result[t] = dict(accuracy=acc, spread=float((class_spread(feats, labels) / reference_spread).mean()))
    return dict(horizons=result, formation_acceleration_rms_px=(accel_sq / count) ** 0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-count", type=int, default=10000)
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--horizons", nargs="+", type=int, default=[16, 32, 64, 128])
    parser.add_argument("--recon-only", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    swarm, encoder, cfg = load_checkpoint(args.checkpoint, device)
    swarm.eval()
    encoder.eval()
    images, labels = load_mnist(False, device)
    # Keep reconstruction births paired across architectures.
    torch.manual_seed(291)
    recon = reconstruct(swarm, encoder, images[:args.test_count], labels[:args.test_count], args.horizons, cfg["sigmas"])
    report = dict(checkpoint=args.checkpoint, test_count=len(images[:args.test_count]), habitat=swarm.d,
                  style=swarm.d_style, swarm_parameters=sum(p.numel() for p in swarm.parameters()), reconstruction=recon)
    print(json.dumps(report), flush=True)
    if not args.recon_only:
        judge = get_judge(device)
        features, prediction = judge_stats(judge, render_real(images))
        real_spread = class_spread(features, labels.cpu())
        report["judge_accuracy_real"] = (prediction == labels.cpu()).float().mean().item()
        lab = torch.arange(10, device=device).repeat_interleave(args.per_class)
        z = swarm.sample_style(lab, torch.Generator().manual_seed(7))
        report["per_class"] = args.per_class
        report["prior"] = {}
        for n in (64, 256):
            swarm.resize(n)
            for layout in ("iid", "sunflower"):
                torch.manual_seed(292)
                swarm.init_iid = layout == "iid"
                result = prior_rollout(swarm, judge, real_spread, lab, z, args.horizons)
                report["prior"][f"{layout}_{n}"] = result
                print(n, layout, json.dumps(result), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
