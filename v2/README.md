# v2: a swarm that settles into a digit

A weight-shared transformer block applied 16 times to a swarm of boids in R^6.
At t=0 the boids sit on a sunflower disk in the picture plane; when the swarm
settles, their positions form an MNIST digit. See [DESIGN.md](DESIGN.md) for
the reasoning behind the initial state — it is the whole design question.

## High-fidelity models (branch `hq-model`)

Two new checkpoints, drop-in for the old ones (same `Swarm` interface, same `splat_mmd` test
metric, same scripts). Everything below the next heading describes the original 6-D model.

| model | births | attention | test MMD (64 boids, 10,000 images) |
|---|---|---|---:|
| `models/final.pt` (original, 2-D style) | sunflower | yes | 0.1122 |
| **`models/hq.pt`** | sunflower | yes | **0.0239** |
| `models/hq_noattn.pt` (its twin) | sunflower | no | 0.0212 |
| **`models/hq_iid.pt`** | random | yes | **0.0214** |
| `models/hq_iid_noattn.pt` (its twin) | random | no | 0.1777 |

![Samples from hq.pt with each boid's trail](figures/hq/trails.png)

**What changed.** The style latent is 50-dimensional instead of 2, so a boid lives in R^54
(2 picture plane + 2 class code + 50 style); the feed-forward block is 2 x 512; training is 24
epochs. The rules are unchanged: one weight-shared block, 16 steps, no positional encoding, no
layer norm, every boid starts with the same prompt and differs only in where it was born.

Three additions, all in `swarm.py` / `train.py`:

- **A fitted class prior.** With 50 style dimensions and a small KL weight the codes of real
  digits do not fill N(0, I), and they carry class information: N(0, I) samples are the right
  digit 15% of the time. So after training a Gaussian is fitted per class to the encoder's means
  (`train.fit_prior`, stored in the checkpoint), and `swarm.sample_style(labels)` draws from it.
  It is kept in principal-axis form, so the first two coordinates are each class's two main
  handwriting axes; that is what the style pad of the web app moves along.
- **A per-boid loss term** (`ink_nll`, `--nll-weight`). The MMD is quadratic in misplaced mass,
  so a few boids left inside a loop cost almost nothing. The complement asks each boid "is there
  ink where you are?": the negative log-likelihood of the boids under the ink density. Linear in
  the number of strays, with a gradient that does not vanish far from the ink. Training only;
  the test metric is still `splat_mmd` alone.
- **Births that cover the disk** (`--init-random`). Trained on one fixed sunflower, the model
  learns where those 64 birthplaces go and nothing in between, and renders as a filled sheet at
  256 boids. Sliding and turning the sunflower afresh for every training example fixes that.

**How good is 0.024?** Jittering a near-perfect 64-point cloud by 0.35 px gives MMD 0.023, 0.5 px
gives 0.041, 1 px gives 0.108 (`figures/hq/mmd_calibration.png`). `eval_samples.py` scores the
samples themselves: a CNN judge trained on real digits assigns 98.0% of `hq.pt`'s prior samples
to the class that was asked for (98.3% on real test digits), and their within-class feature
spread is 0.91 of real handwriting's, so they are neither off-class nor one template per digit.
The weak spots are some 2s and 8s that still come out blobby.

### Is the attention doing anything?

Three different answers, depending on what is asked.

*Does the trained model rely on it?* Yes. In `hq.pt`, replacing the learned attention by uniform
weights raises the MMD by 552%, broadcasting the mean attention move by 530%, removing attention
by 591% (the original model: +7%, +3%, +101%). Attention entropy is 46% of uniform's, and each
boid mostly listens to its near neighbours (`figures/hq/attention_strip_8.png`), where the
original's attention was a centroid sensor. `attention_report.py` prints these numbers.

*Does the task need it?* No. The same model trained from scratch without attention scores
0.0212, slightly better than 0.0239. Starving the feed-forward block does not change this: at
width 64 (12 epochs) it is 0.0380 with attention and 0.0387 without. When every boid is born at
a known place and carries the whole prompt, each one can work out its destination alone, and
nothing is left for communication to add. Reliance measured on frozen weights is not need.

*When is it needed?* When boids cannot know where the others are. With births drawn
independently and uniformly on the disk (`--init-iid`), a field acting on one boid at a time can
only produce an independent sample of the ink, and that has a floor: 0.153 at 64 boids. Both
sunflower models sit on it when given random births (0.160 and 0.166), and the no-attention
model trained for random births stalls just above it (0.178). The same model with attention,
`hq_iid.pt`, reaches 0.0214: the boids negotiate an even cover of the digit, which no boid can
do alone. All boids still obey the same rules and the prompt is still broadcast; only the
birthplaces changed. This is the model in which attention is not optional.

`hq_iid.pt` has a 2 x 256 feed-forward block and was trained for 12 + 14 epochs. Its attention
moves are as large as its feed-forward moves in the picture plane (ratio 0.98; 0.17 in `hq.pt`),
and 95% of their energy differs from boid to boid. Take the attention away, or make it uniform,
and the flock leaves the frame altogether (MMD 1.0, the metric's maximum). The judge assigns
97.8% of its prior samples to the right class. Its digits are rougher than `hq.pt`'s at 256
boids, though: the cover is even, not regular the way a deformed sunflower is, and the
within-class spread is 0.75 of real handwriting's against 0.91.

![Random births, with attention](figures/hq/trails_iid.png)

### Reproducing

```bash
C="--n-boids 64 --d-style 50 --pin-class --code-radius 2 --beta 0.0003 --ffn-layers 2 --nll-weight 0.05 --fit-prior"
python train.py --run runs/hq $C --hidden 512 --epochs 24 --init-random                       # hq.pt, ~1.7 h on an M1
python train.py --run runs/hq_noattn $C --hidden 512 --epochs 24 --init-random --no-attention # its twin
python train.py --run runs/hq_iid $C --hidden 256 --epochs 12 --init-iid                      # then 14 more with --init
python eval_samples.py models/hq.pt --grid samples.png --dots   # judge accuracy, spread, sample grid
python attention_report.py models/hq.pt models/hq_iid.pt        # reliance on attention, selectivity
python vis_trails.py models/hq.pt                               # samples with trails
```

`hq.pt` is also in the web app (`web/models/hq.js`, "High fidelity" in the model picker):
"Sample style" draws all 50 style coordinates from the class prior, the pad moves the first two.
The guide text and the block diagram there still describe the 6-D model.

## What a boid is

A point `(x, y, c1, c2, s1, s2)`:

- `(x, y)` — picture plane, `[-1, 1]^2`. Starts on a fixed sunflower disk, so boid #37 is always
  born in the same place. That is its identity; there is no positional encoding.
- `(c1, c2)` — the class code, one of ten fixed points on a circle. Identical for every boid at t=0.
- `(s1, s2)` — the style latent, `z ~ N(0, I)` at sampling time. Identical for every boid at t=0.

The hidden coordinates are the prompt. They are part of the habitat, every boid reads them
locally, and the block is free to write to them, so they also let trajectories cross in the
picture plane and can act as a clock.

## The block

Standard attention + feed-forward, residual-scaled by 0.1, no layer norm. Heads live in the full
6-D habitat and are averaged, as in v1. Output layers are zero-initialised so an untrained swarm
stands still. `swarm.py`.

## The loss

`splat_mmd`: the final cloud is rendered onto the 28x28 grid with a Gaussian kernel, the target
image's ink is blurred with the same kernel, and the two are compared in L2 — at three kernel
widths (0.75, 1.5, 3 px), each normalised by the target's energy. That is a multi-scale Gaussian
MMD between the boid measure and the ink measure: a proper distribution metric, no Chamfer-style
clumping. Boids outside the frame get no gradient from it, so there is a small out-of-frame hinge.

## Result of the first full run

`models/final.pt` (run `runs/final`): 64 boids, 2-layer FFN (69k swarm parameters), 20 epochs, ~37 min on an M1.
Test MMD 0.125 (v2 control 0.185; a perfect ink sample scores 0.077). Rendered at 256 boids,
every class is recognisable from the prior; within-class variation is slant, width and foot
shape. Strokes are still fat and 2/3/5/8 are the softest. `vis.py` also writes style-plane
sweeps, per-class trajectory GIFs and reconstructions into the run directory.

![Samples from the prior](figures/samples.png)

![The disk folding into a digit](figures/trajectory_strip.png)

![One trajectory](figures/traj_7.gif)

## What the attention is doing

`vis_attention.py` animates the attention block ([figures/attention_7.gif](figures/attention_7.gif)): attention received per
boid, gaze arrows for a subsample, and one boid's full attention distribution, all relative to
uniform. The trained attention is close to uniform (entropy 97-99.9% of maximum, top-5 boids
carry ~7% of the mass vs 4% for uniform), so it acts as a centroid sensor rather than a
selective gaze — but a *biased* one: attention received correlates with height at -0.9 to
-0.98, so the swarm listens to its lowest boids and everyone looks at a point just below the
centre of mass. Head 1 does this from t=0, head 0 learns to do it as the swarm folds.

![Attention over time](figures/attention_strip_7.png)

## What the feed-forward block is doing

`vis_ffn.py` draws the alone-time behaviour as a vector field on the picture plane
(`ffn_fields_t0.png`, `ffn_strip_<c>.png`, [figures/ffn_7.gif](figures/ffn_7.gif)). It is an autonomous field on R^6,
not a gradient flow: the rotational share of its Jacobian is ~30% at t=0, falling to ~13% as the
swarm settles, by which point it is an almost pure contraction (negative divergence at 96% of
boids). Because the FFN also rewrites each boid's style coordinates — its largest output is in
the hidden dimensions, and the spread of hidden state across boids grows to ~1 — the effective
2-D field morphs over the 16 steps; the figures show it at the swarm-mean hidden state. At t=0
it is exact, and already legible: class 0's field *expands* where the hole goes, class 1's
streamlines converge on a single line. The alone-time move does 4x the picture-plane transport
of the flocking move at t=0 and about the same by the end. In the class-7 trajectory shown
here, the flocking move is nearly a **rigid translation**: 99% of its energy is the swarm-mean
displacement at every step, consistent with near-uniform attention. The FFN supplies most
of the shaping, but the common move changes where that nonlinear field is evaluated next;
move decomposition alone does not establish attention's causal importance.

![Alone-time fields per class](figures/ffn_fields_t0.png)

![Field over time and per-boid move decomposition](figures/ffn_strip_7.png)

## Attention ablation

[The frozen-checkpoint ablation](ABLATION.md) tests both saved models on all 10,000 MNIST
test images, using identical encoder means and initial states at 64 boids and 16 steps.

| intervention | original MMD | stable MMD |
|---|---:|---:|
| full model | 0.11216 | 0.13031 |
| remove attention | 0.22547 | 0.23020 |
| uniform attention | 0.12021 | 0.13372 |
| broadcast mean learned attention move | 0.11555 | 0.13167 |
| remove FFN | 0.51460 | 0.51706 |

The FFN makes most of the shape; attention primarily provides global feedback that improves
placement. For the original checkpoint, translating the no-attention output to the full
model's final centroid reduces MMD from 0.22547 to 0.12763, removing 86% of the excess error.
This is an oracle diagnostic, since it borrows the full model's position. A neighbor
perturbation also confirms that the trained dynamics are coupled. Learned selective routing
adds relatively little over pooling, but dropping the entire attention phase is not neutral.

The report includes all fourteen conditions, paired confidence intervals, a 256-boid
check, sample figures and reproducible scripts. These tests measure reliance of the existing
weights; an FFN-only model trained from scratch is a separate experiment.

## Training

Class-conditional VAE. A small conv encoder maps the image to `q(s | image)`; the swarm decodes
`(class, s)`; KL to `N(0, I)` with a linear warm-up. The encoder is training-time scaffolding —
at sampling time the swarm is alone.

```bash
python train.py --run runs/final --init-sunflower --n-boids 64 --epochs 20 --pin-class --code-radius 2 --ffn-layers 2 --hidden 256
python vis.py models/final.pt --n-boids 256       # samples.png, sweep_<c>.png, traj_<c>.gif, recon.png
python vis_attention.py models/final.pt --label 7  # what the attention block does
python vis_ffn.py models/final.pt --label 7        # what the feed-forward block does
```

`models/final.pt` is the trained model from the run described below (swarm + encoder weights
and config; `train.load_checkpoint` rebuilds it). `runs/` is gitignored.

To reproduce a figure on another machine: `pip install -r requirements.txt`, then e.g.
`python vis_ffn.py models/final.pt --label 7 --out figures_repro`. The vis scripts need no data
and no GPU (`--device cpu` works; MNIST is only downloaded by `train.py`, and by `vis.py` for
the reconstruction panel). Everything they draw is deterministic given the checkpoint.

The dynamics are permutation-equivariant and close to mean-field, so a swarm trained with 64
boids can be run with 256: `python vis.py models/final.pt --n-boids 256`. On an M1 the cost
is purely the B·H·N² attention tensor, so training small and rendering big is the way to go.

## In the browser: Murmuration

`web/` is **Murmuration**, the trained flock running in plain JavaScript (live at
https://danielvarga.github.io/transformer-as-swarm/, with a visual guide at `#guide`). It needs no ML library: pick a model, drag the class
code (between digits too) and the style latent, jitter the starting disk, scrub through the 16 steps,
or run past them. Every model in the browser starts on a sunflower disk with optional jitter.
New training runs and fine-tunes default to independent uniform births on the disk (`--init-iid`).
`web/export_weights.py` writes a swarm (not the encoder) to `web/models/<name>.js`;
`node web/check.js` compares each port against PyTorch
(max error ~5e-4 after 16 steps, float32 vs float64). Serve it with
`python3 -m http.server --directory web` and open http://localhost:8000.

## What the first round taught (64 boids, 3 epochs each, `compare.py`)

| run | test MMD | label sensitivity | note |
|---|---|---|---|
| control (6.9k-param swarm) | 0.185 | 0.061 | squashes the disk into a blob; class barely read |
| + pinned class code, radius 2 | 0.195 | 0.064 | no effect on its own |
| + 2-layer FFN (69k params) | **0.150** | **0.108** | hollow 0s, barred 7s appear in epoch 1 |
| same, sliced-Wasserstein loss instead of MMD | 0.213 | 0.039 | trails at equal time |

For reference, a perfect 128-point sample of the ink scores 0.077. Capacity of the per-step
field was the bottleneck, not the loss and not the conditioning. The style latent does leak
class-correlated shape (a nearest-centroid classifier on the 2-D style gets ~30-35%; 0s and
1s are round vs thin), which is partly legitimate style and partly the usual CVAE prior
mismatch — worth a higher KL weight later.
