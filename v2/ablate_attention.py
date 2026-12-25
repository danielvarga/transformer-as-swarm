"""Frozen-checkpoint causal interventions on v2's attention and FFN phases.

Run from any directory, e.g.:
  python v2/ablate_attention.py --out v2/ablations/attention

All conditions use identical images, encoder means, initial boids and weights.
`class_replay` is calibrated on TRAIN images only. No parameters are optimized.
This tests reliance of existing checkpoints, not what could be learned afresh.
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from swarm import blur_image, ink_measure, splat, splat_mmd
from train import load_checkpoint, load_mnist


MODES = {
    "full": "Original attention then FFN",
    "no_attention": "Skip the entire attention residual, including its output bias",
    "no_ffn": "Keep attention; skip the entire FFN residual",
    "uniform": "Replace learned attention probabilities by 1/N; retain V and output projection",
    "mean_message": "Compute learned attention, then broadcast the swarm-mean residual to every boid",
    "self_only": "Each boid reads only its own V; no interaction between boids",
    "bias_only": "Keep only the attention output bias before the FFN; no interaction",
    "xy_only": "Apply the attention residual only to picture-plane coordinates",
    "hidden_only": "Apply the attention residual only to hidden coordinates",
    "first_half": "Apply attention only in the first half of the trained steps",
    "last_half": "Apply attention only in the second half of the trained steps",
    "half_strength": "Multiply the attention residual by 0.5",
    "double_strength": "Multiply the attention residual by 2",
    "class_replay": "Replay a training-set mean attention residual for each class and timestep; no live interaction",
}
PLOT_MODES = ("full", "no_attention", "uniform", "mean_message", "self_only", "no_ffn", "class_replay")
LABELS = {
    "full": "Full model", "no_attention": "No attention", "no_ffn": "No FFN",
    "uniform": "Uniform attention", "mean_message": "Broadcast mean",
    "self_only": "Self only", "class_replay": "Class/time replay",
}


def attention_move(swarm, x, mode):
    block = swarm.block
    b, n, d = x.shape
    if mode == "bias_only":
        move = block.out.bias.expand_as(x)
    else:
        q, k, v = block.qkv(x).view(b, n, 3, block.nhead, d).permute(2, 0, 3, 1, 4)
        if mode == "uniform":
            msg = v.mean(dim=2, keepdim=True).mean(dim=1).expand(-1, n, -1)
        elif mode == "self_only":
            msg = v.mean(dim=1)
        else:
            msg = F.scaled_dot_product_attention(q, k, v, scale=1.0).mean(dim=1)
        move = block.out(msg)
    move = block.step_scale * move * swarm.update_mask
    if mode == "mean_message":
        move = move.mean(dim=1, keepdim=True).expand_as(x)
    elif mode == "xy_only":
        move = torch.cat([move[..., :2], torch.zeros_like(move[..., 2:])], dim=-1)
    elif mode == "hidden_only":
        move = torch.cat([torch.zeros_like(move[..., :2]), move[..., 2:]], dim=-1)
    elif mode == "half_strength":
        move = move * 0.5
    elif mode == "double_strength":
        move = move * 2
    return move


def step(swarm, x, mode, t, labels=None, replay=None):
    skip = mode == "no_attention" or (mode == "first_half" and t >= swarm.steps // 2)
    skip = skip or (mode == "last_half" and t < swarm.steps // 2)
    if mode == "class_replay":
        x = x + replay[t, labels, None, :]
    elif not skip:
        x = x + attention_move(swarm, x, mode)
    if mode != "no_ffn":
        x = x + swarm.block.field(x, swarm.update_mask)
    return x


def rollout(swarm, labels, style, mode, replay=None):
    x = swarm.initial_state(labels, style)
    for t in range(swarm.steps):
        x = step(swarm, x, mode, t, labels, replay)
    return x


def mmd_each(xy, img, sigmas):
    """Exactly the repository's splat_mmd, retaining the per-example values."""
    b, n, _ = xy.shape
    weights = xy.new_full((b, n), 1 / n)
    target = ink_measure(img)
    values = xy.new_zeros(b)
    for sigma in sigmas:
        pred = splat(xy, weights, sigma, res=img.shape[-1])
        tgt = blur_image(target, sigma)
        values += (pred - tgt).square().mean((-2, -1)) / tgt.square().mean((-2, -1)).clamp_min(1e-12)
    return values / len(sigmas)


def paired_stats(values, baseline):
    delta = (values - baseline).astype(np.float64)
    mean = float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else 0.0
    return {"mean": mean, "ci95": [mean - 1.96 * se, mean + 1.96 * se]}


@torch.no_grad()
def validate(swarm, encoder, images, labels, sigmas):
    """Check the intervention implementation against independent formulations."""
    img, lab = images[:8], labels[:8]
    mu, _ = encoder(img)
    original = swarm(lab, mu)
    full = rollout(swarm, lab, mu, "full")
    error = (original - full).abs().max().item()
    torch.testing.assert_close(full, original, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(mmd_each(full[..., :2], img, sigmas).mean(), splat_mmd(full[..., :2], img, sigmas))
    x = swarm.initial_state(lab, mu)
    # Nonidentical hidden states make the uniform/self checks nontrivial.
    gen = torch.Generator(device=x.device).manual_seed(2026)
    x = x + 0.2 * torch.randn(x.shape, generator=gen, device=x.device) * swarm.update_mask
    b, n, d = x.shape
    block = swarm.block
    _, _, v = block.qkv(x).view(b, n, 3, block.nhead, d).permute(2, 0, 3, 1, 4)
    for mode, matrix in (("uniform", x.new_full((n, n), 1 / n)), ("self_only", torch.eye(n, device=x.device))):
        expected = block.step_scale * block.out((matrix @ v).mean(1)) * swarm.update_mask
        torch.testing.assert_close(attention_move(swarm, x, mode), expected)
    torch.testing.assert_close(step(swarm, x, "no_attention", 0), x + block.field(x, swarm.update_mask))
    torch.testing.assert_close(step(swarm, x, "no_ffn", 0), x + attention_move(swarm, x, "full"))
    if not swarm.update_mask[2:4].any():
        torch.testing.assert_close(full[..., 2:4], swarm.initial_state(lab, mu)[..., 2:4])
    return {"full_vs_original_max_abs_error": error, "mmd_and_intervention_checks": "passed"}


@torch.no_grad()
def calibrate(swarm, encoder, images, labels, batch_size):
    """Mean full-model attention move by (t, class), with training examples only."""
    sums = images.new_zeros(swarm.steps, 10, swarm.d)
    counts = torch.bincount(labels, minlength=10)
    if (counts == 0).any():
        raise ValueError("Replay calibration needs at least one training image of every class")
    for start in range(0, len(images), batch_size):
        img, lab = images[start:start + batch_size], labels[start:start + batch_size]
        mu, _ = encoder(img)
        x = swarm.initial_state(lab, mu)
        for t in range(swarm.steps):
            move = attention_move(swarm, x, "full")
            sums[t].index_add_(0, lab, move.mean(1))
            x = x + move
            x = x + swarm.block.field(x, swarm.update_mask)
    return sums / counts[None, :, None]


@torch.no_grad()
def coupling_probe(swarm, replay, seed):
    """Hold half the boids fixed initially; move only their neighbors by +2.8 px.

    A noninteracting field must leave the untouched half's trajectory identical.
    This is a sensitivity probe, not a generative-quality metric.
    """
    device = swarm.init_xy.device
    lab = torch.arange(10, device=device).repeat_interleave(8)
    style = swarm.sample_style(lab, torch.Generator().manual_seed(seed))
    original = swarm.initial_state(lab, style)
    perturbed = original.clone()
    split = swarm.n_boids // 2
    perturbed[:, split:, 0] += 0.2
    result = {}
    for mode in ("full", "uniform", "self_only", "no_attention", "class_replay"):
        x, y = original.clone(), perturbed.clone()
        first = None
        for t in range(swarm.steps):
            x = step(swarm, x, mode, t, lab, replay)
            y = step(swarm, y, mode, t, lab, replay)
            if t == 0:
                first = (x[:, :split, :2] - y[:, :split, :2]).square().sum(-1).mean().sqrt().item() * 14
        last = (x[:, :split, :2] - y[:, :split, :2]).square().sum(-1).mean().sqrt().item() * 14
        result[mode] = {"untouched_boids_step1_rms_px": first, "untouched_boids_final_rms_px": last}
        if mode in ("self_only", "no_attention", "class_replay"):
            torch.testing.assert_close(x[:, :split], y[:, :split], atol=0, rtol=0)
    return result


@torch.no_grad()
def move_diagnostics(swarm, labels, styles):
    x = swarm.initial_state(labels, styles)
    rows = []
    for t in range(swarm.steps):
        flock, solo = swarm.block.moves(x, swarm.update_mask)
        row = {"step": t}
        for name, sl in (("xy", slice(0, 2)), ("style", slice(4, None))):
            f, s = flock[..., sl], solo[..., sl]
            energy = f.square().sum().item()
            mean_energy = (f.mean(1, keepdim=True).square().sum() * f.shape[1]).item()
            row[name] = {"attention_rms": f.square().sum(-1).mean().sqrt().item(),
                         "ffn_rms": s.square().sum(-1).mean().sqrt().item(),
                         "attention_common_energy_fraction": mean_energy / max(energy, 1e-30)}
        rows.append(row)
        x = x + flock + solo
    return rows


@torch.no_grad()
def figures(swarm, encoder, images, labels, replay, out, seed):
    device = images.device
    lab = torch.arange(10, device=device)
    style = swarm.sample_style(lab, torch.Generator().manual_seed(seed))
    # Same prior draw for each class across all interventions and checkpoints.
    batches = {"prior": (lab, style)}
    idx = torch.stack([(labels == c).nonzero()[0, 0] for c in range(10)])
    mu, _ = encoder(images[idx])
    batches["reconstruction"] = (lab, mu)
    for kind, (labs, styles) in batches.items():
        has_target = kind == "reconstruction"
        fig, axes = plt.subplots(len(PLOT_MODES) + int(has_target), 10, figsize=(13, 1.35 * (len(PLOT_MODES) + int(has_target))))
        if has_target:
            for c in range(10):
                axes[0, c].imshow(images[idx[c]].cpu(), cmap="gray_r", extent=(-1, 1, -1, 1), vmin=0, vmax=1)
            axes[0, 0].set_ylabel("Target", fontsize=9)
        for r, mode in enumerate(PLOT_MODES, start=int(has_target)):
            xy = rollout(swarm, labs, styles, mode, replay)[..., :2].cpu().numpy()
            for c in range(10):
                axes[r, c].scatter(xy[c, :, 0], xy[c, :, 1], s=5, color="#2455a4", linewidths=0)
            axes[r, 0].set_ylabel(LABELS.get(mode, mode), fontsize=9)
        for c in range(10):
            axes[0, c].set_title(str(c))
        for ax in axes.ravel():
            ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal", xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_color("#dddddd")
        fig.suptitle(f"{out.name}: {kind}, {swarm.n_boids} boids, frozen weights, identical inputs", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out / f"{kind}.png", dpi=160)
        plt.close(fig)


@torch.no_grad()
def evaluate_checkpoint(path, images, labels, train_images, train_labels, args):
    out = args.out / path.stem
    out.mkdir(parents=True, exist_ok=True)
    swarm, encoder, cfg = load_checkpoint(path, args.device)
    swarm.eval()
    encoder.eval()
    if args.n_boids:
        swarm.resize(args.n_boids)
    checks = validate(swarm, encoder, images, labels, cfg["sigmas"])
    replay = calibrate(swarm, encoder, train_images, train_labels, args.batch_size)
    np.savez_compressed(out / "replay.npz", moves=replay.cpu().numpy())
    styles = torch.cat([encoder(images[i:i + args.batch_size])[0] for i in range(0, len(images), args.batch_size)])
    result = {
        "checkpoint": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "checkpoint_config": cfg, "n_boids": swarm.n_boids, "steps": swarm.steps,
        "n_test": len(images), "n_train_calibration": len(train_images), "checks": checks,
        "conditions": {}, "coupling_probe": coupling_probe(swarm, replay, args.seed),
        "move_diagnostics": move_diagnostics(swarm, labels[:256], styles[:256]),
    }
    arrays = {"labels": labels.cpu().numpy()}
    baseline_xy = None
    for mode in MODES:
        start = time.perf_counter()
        values, coordinates = [], []
        for i in range(0, len(images), args.batch_size):
            xy = rollout(swarm, labels[i:i + args.batch_size], styles[i:i + args.batch_size], mode, replay)[..., :2]
            values.append(mmd_each(xy, images[i:i + args.batch_size], cfg["sigmas"]).cpu())
            coordinates.append(xy.cpu())
        values = torch.cat(values).numpy()
        xy = torch.cat(coordinates)
        if not torch.isfinite(xy).all() or not np.isfinite(values).all():
            raise RuntimeError(f"Nonfinite output in {path.stem}/{mode}")
        if mode == "full":
            baseline_xy = xy
        delta = xy - baseline_xy
        centered = delta - delta.mean(1, keepdim=True)
        rms_px = delta.square().sum(-1).mean(1).sqrt().numpy() * 14
        centered_rms_px = centered.square().sum(-1).mean(1).sqrt().numpy() * 14
        arrays[f"{mode}_mmd"] = values
        arrays[f"{mode}_rms_px"] = rms_px
        arrays[f"{mode}_centered_rms_px"] = centered_rms_px
        result["conditions"][mode] = {
            "description": MODES[mode], "mmd": float(values.mean()),
            "paired_delta_mmd": paired_stats(values, arrays["full_mmd"]),
            "relative_mmd_change_pct": float((values.mean() / arrays["full_mmd"].mean() - 1) * 100),
            "mean_endpoint_rms_px": float(rms_px.mean()),
            "mean_centered_endpoint_rms_px": float(centered_rms_px.mean()),
            "in_frame_fraction": (xy.abs() <= 1).all(-1).float().mean().item(),
            "per_class_mmd": {str(c): float(values[arrays["labels"] == c].mean()) for c in range(10)},
            "seconds": time.perf_counter() - start,
        }
        print(f"{path.stem:8s} {mode:17s} MMD {values.mean():.6f} "
              f"delta {result['conditions'][mode]['paired_delta_mmd']['mean']:+.6f} "
              f"shift {rms_px.mean():.3f}px ({time.perf_counter() - start:.1f}s)", flush=True)
        (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(out / "per_example.npz", **arrays)
    figures(swarm, encoder, images, labels, replay, out, args.seed)
    return result


def summary_plot(results, out):
    fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 6), squeeze=False)
    names = list(MODES)
    for ax, (checkpoint, result) in zip(axes[0], results.items()):
        vals = [result["conditions"][name]["mmd"] for name in names]
        ax.barh(range(len(names)), vals, color=["#2455a4" if name == "full" else "#8dabc9" for name in names])
        ax.set_yticks(range(len(names)), [LABELS.get(name, name.replace("_", " ")) for name in names])
        ax.invert_yaxis()
        ax.axvline(vals[0], color="#2455a4", linestyle="--", linewidth=1)
        for i, value in enumerate(vals):
            ax.text(value + 0.008, i, f"{value:.3f}", va="center", fontsize=8)
        ax.set(xlim=(0, max(vals) * 1.15), xlabel="Test reconstruction MMD (lower is better)", title=checkpoint)
    fig.suptitle("Frozen-checkpoint attention ablation; identical inputs and encoder means")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("checkpoints", type=Path, nargs="*", default=[root / "models/final.pt", root / "models/stable.pt"])
    parser.add_argument("--out", type=Path, default=root / "ablations/attention")
    parser.add_argument("--max-test", type=int, default=10000)
    parser.add_argument("--calibration-size", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-boids", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    test_img, test_lab = load_mnist(False, args.device)
    train_img, train_lab = load_mnist(True, args.device)
    test_img, test_lab = test_img[:args.max_test], test_lab[:args.max_test]
    train_img, train_lab = train_img[:args.calibration_size], train_lab[:args.calibration_size]
    metadata = {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
                "platform": platform.platform(), "args": {k: str(v) if isinstance(v, Path) else [str(p) for p in v] if k == "checkpoints" else v for k, v in vars(args).items()},
                "test_selection": "first max-test MNIST test images in original order",
                "posterior": "deterministic encoder mean, unchanged within each checkpoint",
                "confidence_interval": "paired per-image delta mean +/- 1.96 standard errors; describes test-image sampling, not training-seed uncertainty",
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = {}
    for path in args.checkpoints:
        results[path.stem] = evaluate_checkpoint(path, test_img, test_lab, train_img, train_lab, args)
    summary_plot(results, args.out)
    print(f"Wrote results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
