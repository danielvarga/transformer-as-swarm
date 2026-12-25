# Does v2 need attention?

Frozen-checkpoint ablation, 2026-11-16. Both `models/final.pt` and
`models/stable.pt` are evaluated; the latter was fine-tuned from the former,
so these are two checkpoints, not independent training seeds.

**The concern is substantially right about shape formation, but attention is
not inert.** The FFN produces most of the digit geometry. Attention mainly
provides a common, state-dependent displacement that improves placement,
with a smaller contribution to shape. Detailed query-dependent routing adds
relatively little compared with this shared signal.

## Main result

Mean reconstruction MMD on all 10,000 test images; 64 boids, 16 steps:

| Intervention | Original (`final.pt`) | Stable (`stable.pt`) |
|---|---:|---:|
| Full model | 0.11216 | 0.13031 |
| Remove attention | 0.22547 | 0.23020 |
| Remove FFN | 0.51460 | 0.51706 |
| Uniform attention weights | 0.12021 | 0.13372 |
| Broadcast mean learned attention move | 0.11555 | 0.13167 |
| Attend only to self | 0.63683 | 1.09829 |
| Attention output bias only | 0.22612 | 0.22832 |
| Attention in picture-plane coordinates only | 0.11377 | 0.13136 |
| Attention in hidden coordinates only | 0.22371 | 0.22810 |
| Attention in first eight steps only | 0.16093 | 0.16469 |
| Attention in last eight steps only | 0.12384 | 0.14114 |
| Half-strength attention | 0.13705 | 0.14945 |
| Double-strength attention | 0.17035 | 0.15787 |
| Fixed class/time replay (no live interaction) | 0.12874 | 0.13961 |

Removing attention raises error by **101%** in the original and **77%** in the
stable checkpoint. But replacing learned routing with uniform averaging
raises it by only **7.2%** and **2.6%**. Keeping the learned pooled signal and
broadcasting it to every boid costs only **3.0%** and **1.0%**. Thus most of the
benefit survives without different messages for different receivers.

Self-only attention is harmful: feeding a boid its own value is not a neutral
substitute for the swarm mean on which the trained FFN depends. Its failure
does not imply that a separately trained independent field would fail.

Keeping only attention's picture-plane component preserves most of its
benefit; keeping only its hidden-coordinate component does not. A fixed
class/time replay, calibrated only on training images, is 14.8% and 7.1% above
the full-model errors. This shows that a substantial part of the shared
signal is predictable without observing the live swarm.

Selected paired differences from the full model, with 95% intervals:

| Intervention | Original delta [95% interval] | Stable delta [95% interval] |
|---|---:|---:|
| Remove attention | +0.11331 [0.11180, 0.11482] | +0.09988 [0.09820, 0.10156] |
| Uniform attention | +0.00806 [0.00777, 0.00835] | +0.00341 [0.00327, 0.00354] |
| Broadcast mean | +0.00340 [0.00322, 0.00358] | +0.00135 [0.00127, 0.00143] |

The small routing effects are consistent across many images, not exactly
zero. Their practical scale is much smaller than removing the shared signal.

![All interventions](ablations/attention/comparison.png)

## Location versus shape

The usual MMD penalizes both bad geometry and misplaced geometry. To separate
these, translate each final ablated cloud to the **full model's final
centroid**, preserving all its relative coordinates. This is an oracle
diagnostic: it borrows information from the full model, so it is not a usable
attention-free replacement.

| Condition | Original MMD | Stable MMD |
|---|---:|---:|
| Full model | 0.11216 | 0.13031 |
| No attention | 0.22547 | 0.23020 |
| No attention, translated to full model's centroid | 0.12763 | 0.14432 |

This translation removes **86.3% of the excess MMD** caused by removing
attention: `(0.22547 - 0.12763) / (0.22547 - 0.11216)`. The remaining error is
13.8% above baseline. This percentage describes this intervention and metric;
it is not an additive attribution of model computation to the two phases.
The stable checkpoint agrees: translation removes 86.0% of its excess error,
with the remaining MMD 10.7% above baseline.

As a second check, translate **both** outputs to the target ink centroid. The
full model scores 0.10737 and no-attention scores 0.12289: a similar residual
shape gap. This control also uses privileged information, symmetrically.
For the stable model the corresponding scores are 0.12565 and 0.14032.

Without alignment, removing attention moves boids an average 1.843 pixels RMS
per image; after subtracting each cloud's centroid, the discrepancy is only
0.481 pixels. MMD is permutation-invariant; the displacement diagnostic uses
the same boid identities in the paired rollouts.

## Larger swarms and actual coupling

The first 2,000 test images at 256 boids show the same pattern:

| Intervention | Original MMD | Stable MMD |
|---|---:|---:|
| Full model | 0.11806 | 0.13362 |
| Remove attention | 0.21727 | 0.22561 |
| Uniform attention | 0.12526 | 0.13633 |
| Broadcast mean | 0.12107 | 0.13458 |

Compare conditions within this table: it uses a different image subset from
the 10,000-image table. On the first 2,000 images at 64 boids, the baseline is
0.12524 for the original model, reproducing the README's original 0.125 result.

For the neighbor perturbation described below, final RMS displacement of
the **initially untouched** boids is:

| Dynamics | Original (pixels) | Stable (pixels) |
|---|---:|---:|
| Full model | 0.424 | 0.367 |
| Uniform attention | 0.357 | 0.353 |
| Self only / no attention / class replay | exactly 0 | exactly 0 |

The trained model therefore does use other boids' state. Uniform pooling
retains this coupling. Across all steps on the first 256 test examples,
96.1–99.4% of the original model's picture-plane attention-move energy is
common displacement; the stable model's range is 99.2–99.6%.

## Experimental design

- All 10,000 MNIST test images, in original order, at the training resolution of
  64 boids and the trained horizon of 16 steps. A separate 256-boid check uses
  the first 2,000 test images.
- Within each checkpoint, every condition uses exactly the same test image,
  class, encoder posterior mean, sunflower initialization, weights, masks,
  residual scale, horizon and multiscale reconstruction metric. There is no
  retraining and no latent resampling between conditions.
- Metric: the repository's `splat_mmd` at sigma 0.75, 1.5 and 3 pixels, retaining
  one score per image. Lower is better. This is a reconstruction metric; prior
  sample panels are illustrative, not an independent generative-quality score.
- Reported confidence intervals are paired per-image mean differences plus or
  minus 1.96 standard errors. They describe test-image sampling uncertainty,
  not training-seed uncertainty or a correction for multiple comparisons.
- The unmodified intervention runner matches `Swarm.forward` exactly on the
  implementation check. Additional checks compare uniform attention with an
  explicit all-1/N matrix, self attention with an identity matrix, per-image
  MMD with the existing loss, and phase removal with the corresponding residual.

`no_attention` skips the entire attention residual, including its output bias.
`no_ffn` skips the entire FFN residual. `uniform` replaces the learned attention
probabilities with 1/N but retains V and the output projection. `mean_message`
computes normal attention and then broadcasts the mean residual to all boids.
`self_only` reads only each boid's own V, removing all communication while
retaining the learned value and output maps. `bias_only` retains just the
attention output bias. These last two controls help distinguish removing
communication from simply removing a learned affine component.

`class_replay` averages full-model attention moves over the first 2,000
**training** images, separately for each class and timestep. It then replays
these fixed moves on test examples, regardless of their latent or evolving
state. It has no live interaction, but it is class- and time-dependent; it is
not the original autonomous FFN alone. No test information enters calibration.

The remaining conditions restrict attention to picture-plane or hidden
coordinates, retain it only in the first or last eight steps, or multiply its
residual by 0.5 or 2. Each intervention is applied throughout its own rollout:
later FFN and attention evaluations see the changed state.

## Interpreting the mechanism

With exactly uniform attention, the message is the mean of the value vectors.
Because the V projection and output projection are affine/linear, the attention
move is an affine function of the swarm's mean state, identical for every boid.
It therefore acts as global feedback. This still couples the boids: changing
their neighbors changes the mean state and thus their subsequent motion.

A common shift can affect shape as well as location. The FFN is evaluated
*after* that shift at each step; its nonlinear field changes across positions.
Consequently, the fraction of attention energy that is common to all boids is
not the fraction of its causal importance that can be discarded.

The neighbor intervention moves the initial x-coordinate of half the boids by
0.2 normalized units (2.8 image pixels), leaving the other half unchanged.
It uses eight fixed prior draws for each of the ten classes. We measure only
the initially untouched half after one step and after all 16 steps. A field
that acts independently on each boid must give exactly the same trajectory
for that half, which the `self_only`, `no_attention` and `class_replay` controls
verify. This is a sensitivity probe, not a reconstruction-quality test.

## Reproduction and artifacts

From the repository root, with `v2/requirements.txt` installed:

```bash
python3 v2/ablate_attention.py --out v2/ablations/attention
python3 v2/ablate_translation.py --out v2/ablations/attention
```

Both scripts default to CPU, four threads and batches of 64. MNIST is already
present locally for this run. The centering script evaluates four conditions
at 64 and 256 boids. The first script evaluates all fourteen conditions.

- [Experiment metadata](ablations/attention/metadata.json): configuration,
  versions and script hash. Per-checkpoint JSON includes the checkpoint hash.
- [Original checkpoint results](ablations/attention/final/results.json) and
  [stable checkpoint results](ablations/attention/stable/results.json): every
  condition, paired intervals, per-class MMD, displacement and frame checks.
- [Translation and 256-boid controls](ablations/attention/translation_controls.json).
- Per-example compressed NumPy arrays are saved beside the JSON, including
  the raw scores used for the paired comparisons. `replay.npz` contains the
  calibrated class/time residuals.
- [Original prior samples](ablations/attention/final/prior.png),
  [original reconstructions](ablations/attention/final/reconstruction.png),
  [stable prior samples](ablations/attention/stable/prior.png), and
  [stable reconstructions](ablations/attention/stable/reconstruction.png).

## Scope of the conclusion

These interventions test what the **existing trained models rely on**. They do
not establish whether a standalone FFN trained from scratch could match the
full model, or whether attention helps optimization or robustness to other
initial states. That architectural comparison requires matched training runs
with and without communication, across multiple seeds. The stable checkpoint
also receives a hold loss during training; the main comparison here is at
step 16, not a test of its long-horizon stability.
