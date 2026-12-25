# Handover: make the random-births swarm hold its digit

Written 2026-12-25 on a 16 GB M1 for an agent continuing on an A100. Everything below is in
`v2/` on branch `hq-model`. Read the "High-fidelity models" section of [README.md](README.md)
first; this file only adds what is needed for the next task.

## What the project is

A swarm of boids in R^d. One weight-shared transformer block (attention = flocking move,
feed-forward = solo move) is applied 16 times; the first two coordinates of the boids then
form an MNIST digit. There is no positional encoding and no layer norm. The prompt (class
code + style vector) is written identically into every boid's initial coordinates.

Owner's principles, which override any numeric target:

- **All boids obey the same rules.** No special boids, no per-boid parameters or roles.
- **The real goal** is good-looking, diverse digits from a swarm that uses attention in a
  meaningful way. MMD thresholds are guesses; look at the pictures.
- **Reliance is not need.** A frozen-weight ablation showing that attention matters proves
  nothing; always train the no-attention twin from scratch and compare.

## How to choose between models

These goals compete. Compare candidates on the same classes and seeds, and record what each
gain costs. The 16-step random-births checkpoint is the reference for those comparisons.

- **Digit quality and diversity.** Look at grids of samples from the fitted prior, with
  several examples of each requested digit. Can you read them, and do they look like
  different people's handwriting? Use judge accuracy and within-class spread alongside the
  grids. Reconstruction MMD alone cannot answer either question.
- **Settling time.** Aim for a recognizable digit by a fixed round. The current target is
  16, and 32 is also acceptable. Keep the simulation running after that point. The boids
  may keep moving or fluctuate between plausible renditions of the digit, as long as
  the image stays legible and the swarm stays bounded.
- **Simple boid brains.** Prefer a small shared block, both for speed and because the
  project aims to show how much a swarm of simple agents can do together. Record the
  swarm's parameter count separately from the training encoder.
- **Small habitat and small style latent.** Track these dimensions separately. A 2-D
  habitat is the ideal because the picture would show the boid's entire state. The
  current layout already reserves two *additional* coordinates for class, so reaching
  2-D would require changing how the prompt is represented. The reference uses 54 habitat
  coordinates, 50 of them for style. Look for a smaller habitat, and test how few style
  coordinates can preserve handwriting diversity. Scratch coordinates (`--d-extra`) let
  us vary style at fixed habitat size.
- **Birth layout.** Train with independent uniform births on the disk so the swarm learns
  to handle different starting positions. For the browser and SVG prints, start every
  checkpoint on the same sunflower layout with optional jitter for cleaner trails.
- **Smooth trajectories.** Watch individual boids from birth through the hold, and inspect
  the web app's exported SVG trails at print scale. A legible final frame can hide jumps
  and abrupt reversals on the way there. Smooth paths matter for the prints in their own
  right. Whether they also predict robustness or generalization is a hypothesis to test.

## Where things stand

Test MMD (`splat_mmd`, 10,000 test images, 64 boids, 16 steps, lower is better):

| checkpoint | births | attention | MMD |
|---|---|---|---:|
| `models/final.pt` (original, 6-D) | sunflower | yes | 0.1122 |
| `models/hq.pt` | sunflower | yes | 0.0239 |
| `models/hq_noattn.pt` | sunflower | no | 0.0212 |
| `models/hq_iid.pt` | iid uniform on the disk | yes | 0.0214 |
| `models/hq_iid_noattn.pt` | iid uniform on the disk | no | 0.1777 |

With fixed sunflower births attention is not needed (the twin matches). With iid births it
is: without communication the swarm is stuck at the iid-sampling floor of 0.153. So
**`hq_iid.pt` is the model worth developing**, and it is the subject of this handover.

## The task

**Problem.** `hq_iid.pt` forms a digit at step 16 and then falls apart when the block keeps
running. Use the "Random-birth training" model in the web app (`web/`) to inspect longer runs.
Nothing in its training looked past step 16.

**Existing remedy, never applied to this model.** `train.py` already has a hold phase
(`--hold-steps`, `--hold-noise`, `--hold-weight`, `--still-weight`, around line 225). After
step 16 it jitters the state, runs the block `hold-steps` more times, and adds
(a) the MMD at the end of the hold and (b) a penalty on per-step movement during the hold.
After each epoch it prints MMD at t = 32, 64, 128 (`evaluate_hold`). `models/stable.pt` was
made this way from `final.pt`:

```bash
python train.py --run runs/stable --init models/final.pt --init-sunflower --n-boids 64 --pin-class --code-radius 2 \
  --beta 0.01 --beta-warmup 0 --lr 3e-4 --epochs 8 --hold-steps 16
```

Be aware of how far that got: `stable.pt` holds to t = 32 (MMD 0.135 vs 0.143 at t = 16) but
still drifts at t = 64 (0.222) and t = 128 (0.514). A fixed 16-step hold buys about 16 steps.

**What to do.**

1. Baseline: measure `hq_iid.pt` at t = 16, 32, 64, 128 (`train.evaluate_hold`), so the
   improvement is quantified.
2. Fine-tune `hq_iid.pt` with the hold phase. Starting point:

   ```bash
   python train.py --run runs/hq_iid_hold --init models/hq_iid.pt --epochs 10 --lr 3e-4 \
     --beta 0.0003 --beta-warmup 0 --nll-weight 0.05 --fit-prior --hold-steps 16
   ```

   `--init` copies the architecture (54-D state, 2 x 256 feed-forward) from the checkpoint.
   Training defaults to iid births, including when fine-tuning.
3. If, as with `stable.pt`, it only holds for the trained horizon, make the horizon random.
   The owner remembers "a randomized stopping time" as the idea; it is not implemented.
   Suggested form: per batch draw the hold length from a wide distribution (e.g. geometric
   or uniform on 0..112), and/or score the MMD at a randomly chosen step of the hold rather
   than only its end. Truncating backprop through long holds is fine if memory demands it.
4. Once there is a stable reference, compare narrower blocks and smaller habitats. To
   isolate style capacity first, compare 2 style + 48 scratch coordinates with the current
   50 style + 0 scratch at the same 54-D habitat and iid births. Then reduce scratch space
   with style held fixed. A 512-wide block is an optional capacity comparison. The A100
   can also support longer training, larger batches and training at 128 boids.

**Done means.**

- For the 16-step fine-tune, aim to keep MMD near 0.021 at t = 16 and close to it at
  t = 32, 64 and 128. For a candidate designed to settle by 32, report the same horizons
  and judge sustained quality from t = 32 onward.
- Samples from the fitted prior still look like diverse digits (`eval_samples.py`,
  `vis_trails.py`), at 64 and at 256 boids.
- The no-attention twin under the same recipe is still far worse. Train it; do not assume.
- `node web/check.js` passes after exporting the new model.

## Things that will otherwise cost you time

- **Device.** `train.py` picks MPS, then CUDA, then CPU; on the A100 it will use CUDA with no
  change. `compare.py` only knows MPS/CPU.
- **Prior.** With a 50-D style vector and KL weight 3e-4, N(0, I) samples ignore the class
  (15% judge accuracy). Samples must come from the fitted class-conditional Gaussian:
  train with `--fit-prior`, sample with `swarm.sample_style(labels, generator)`. The prior
  is stored in the checkpoint.
- **Hold loss and iid births.** The hold phase was written before `--init-iid` and before the
  ink-likelihood term (`--nll-weight`); it has never been run with either. The hold loss has
  no ink-likelihood term, so strays during the hold are only penalised through the MMD.
  Check this and add the term if strays appear.
- **Frozen ablations saturate.** For `hq_iid.pt`, removing attention at test time sends the
  flock out of frame (MMD 1.0). That is uninformative; the trained twin is the evidence.
- **Scale.** `hq_iid.pt` was trained at 64 boids and 16 steps. It improves at 128 and 256
  boids (0.030 / 0.0215 / 0.020 for an earlier checkpoint) but its digits look rougher than
  `hq.pt`'s at 256, and its sample diversity is lower (class spread 0.75 vs 0.91).
- **Metric calibration.** Jittering a near-perfect 64-point cloud by 0.25 / 0.35 / 0.5 / 1.0 px
  gives MMD 0.013 / 0.023 / 0.041 / 0.108. The floor for 64 iid ink samples is 0.153.
- **Speed reference.** On the M1: 0.3 to 0.6 s per iteration at 64 boids, batch 128; a
  16-step hold roughly doubles that.

## Tools

| script | use |
|---|---|
| `train.py` | training, fine-tuning (`--init`), hold phase, per-epoch test MMD |
| `eval_samples.py CKPT --grid out.png --dots` | judge accuracy, Fréchet distance, class spread, sample grid |
| `attention_report.py CKPT...` | frozen ablations, attention entropy, flock/solo ratio |
| `vis_trails.py CKPT --n-boids 256` | prior samples with thin per-boid trails |
| `vis.py` | reconstructions, latent sweeps, trajectory GIFs |
| `web/export_weights.py`, `web/check.js` | export to the browser app and verify the JS port against PyTorch |

Requirements are in `requirements.txt`. MNIST downloads through torchvision on first run.
`runs/` is gitignored; copy a finished checkpoint to `models/` to keep it.

## VPN preview during training

When a run first produces legible digits, or a later checkpoint changes diversity, settling
or trail quality enough to compare by eye, add it to the browser's model picker. Keep the
random-births baseline available alongside it. Export the checkpoint with
`web/export_weights.py`, add its script to both the page and the worker's `MODEL_SCRIPTS`
list in `web/index.html`, and run `node web/check.js`. Serve `web/` on the training host's
VPN address at port 8000. Give the owner the same preview URL and the new picker's label
so they can inspect the run while training continues.

## Open items, not part of the task

- The web guide text and the Inspect block diagram still describe the 6-D model.
- Nothing on this branch has been pushed to the live site, and should not be without the
  owner's say.
