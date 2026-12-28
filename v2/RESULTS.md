# Tuning the small model (2026-12-26)

Goal: make the small swarm a better generator without bending the rules. It is still one stationary rule
shared by all boids, with no timer and no gate, and still scored at random stopping times up to 128.

**Result: `models/small_tuned.pt`,** the default in the web app. It has 27,048 parameters, fewer than
`hold32_small` (31,656) and under a quarter of `hold32` (114,216), and it beats both on every quality measure below.
Each boid has 20 numbers instead of 54.

## Final test

Judged on the 10,000 test digits by a second reader network that was not used for any choice. 10,000 samples from the
class prior, random births. "Distance" is the class-wise Frechet distance in the reader's features (lower is
better; real training digits score 23.7). "Readable" and "variety" are for 64 boids at step 32.

| model | parameters | 64 boids, t=32 | 64, t=128 | 256, t=32 | 256, t=128 | readable | variety | jerk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`small_tuned`** | 27,048 | **37** | **37** | **46** | 63 | 98.7% | 0.96 | 0.090 |
| same, before the polish | 27,048 | 38 | 37 | 47 | **61** | 98.6% | 0.96 | 0.124 |
| same recipe, second seed, no polish | 27,048 | 38 | 37 | 54 | 64 | 98.7% | 0.97 | 0.116 |
| no-attention twin, no polish | 27,048 | 981 | 977 | 296 | 294 | 74.4% | 0.46 | 0.042 |
| `hold32_small` | 31,656 | 385 | 405 | 343 | 368 | 89.6% | 0.73 | 0.050 |
| `hold32` | 114,216 | 119 | 103 | 169 | 186 | 97.0% | 0.87 | 0.218 |
| `hold16` | 114,216 | 113 | 122 | 162 | 174 | 97.1% | 0.88 | 0.745 |

This table was run twice. The first time its two halves had each trained their own copy of the second reader, so they
were not comparable. The numbers above all use one copy. The model had been chosen before either run.

## What helped

Validation distances (first reader, digits 50,000-60,000, real digits score 7), 64 boids at step 32. The
validation numbers and the test numbers above are on different scales.

- **A smaller habitat.** 16 style numbers (20 in total) ended at 21.5, 24 style numbers at 26.7. Short runs with 50 did worse
  and with 12 somewhat worse.
- **Training long, with big batches and averaged weights.** 40,000 updates: 46 at 12,000, 24 at 28,000, 21.5 at the end.
- **A bigger encoder** (training only, not part of the swarm) **and a perceptual loss** were part of the recipe
  throughout. Their separate effect was not measured.
- **Practising on sampled prompts** (energy distance) helped a half-trained model clearly, 66 to 54. On the
  finished model the gain was small on validation and about nil on the test.
- **A smoothness penalty** cut the jerk by about a quarter in the polish at no visible cost. Stronger ones reached
  0.055-0.061, but cost some quality at 64 boids.

**Attention is needed.** The twin without it, same recipe, stops improving early.

**The remaining gap is only partly the prompt sampler.** For the final model, prompts taken from real digits
scored 16.8 instead of 21.7 (this check drew its own samples, hence not 20.1). Four Gaussians per class would give 18.1. The single Gaussian was kept for simplicity.

## Giving a flying flock a new prompt

The web app's "New prompt: from here" keeps every boid's position and replaces its class code and style. Tested on
3,000 swarms of 128 boids that had formed one digit for 32 steps and then got another digit and style; share read
as the new digit 32 steps later (first reader), for `small_tuned`: style reset to the new one 98.7% (the same as
a fresh start), style shifted by the difference 45%, only the code changed 11%. `hold32` behaves alike (98.5%,
82%, 11%). So the style coordinates work as memory, and resetting them is enough; this was never trained.

## How long it holds (validation distance)

| boids | t=16 | t=24 | t=32 | t=64 | t=128 | t=256 | t=512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | 142 | 46 | 20 | 13 | 16 | 193 | 1450 |
| 128 | 98 | 30 | 15 | 12 | 16 | 200 | 1426 |
| 256 | 89 | 27 | 14 | 13 | 18 | 204 | 1423 |

Good from 32 to 128, visibly worn but 96% readable at 256, gone by 512. Training never goes past 128.

## Recipe

```bash
python tune.py --run runs/long_s16 --d-style 16 --hidden 136 --perc 0.1 --smooth 0.1 --iters 40000 --ema 0.9995 --seed 1
python tune.py --run runs/pol_a --init runs/long_s16/last.pt --perc 0.1 --ed 0.5 --smooth 0.5 --iters 10000 --lr 5e-4 --batch 384 --ema 0.999
```

## Caveats

- The final model is the best of five polish variants on validation. The polished recipe itself has one seed; the unpolished one has two.
- Training used all 60,000 training digits, so the "validation" digits were not unseen. They only served to choose
  between models. The test table is the clean measurement.
- Paths are smoother than before the polish but still jerkier than `hold32_small`. For prints, `runs/pol_e` is calmer.
- One 24-style run nearly broke down at learning rate 2e-3 (301 skipped updates), then recovered.

Pictures: `figures/hold/tuning_grid.png` (real digits, `hold32_small`, `small_tuned`, `hold32`; unpicked) and
`figures/hold/small_tuned_ages.png`. `web/make_previews.py` draws the picker's previews; rerun it after replacing a model.

---

# Making the swarm hold its digit, and how small its brain can be

2026-12-25. Follows [HANDOVER.md](HANDOVER.md). Goal set by the owner: coherent from step 16 (or 32)
to step 128, with one stationary rule: no timer and no slowing-down mechanism.

## Findings

1. **A randomized stopping time works, if used from the start.** Trained from scratch, the swarm forms
   the digit and keeps it to step 128. The same idea applied to the finished `hq_iid.pt` mostly failed.
2. **Attention is still needed.** The no-attention twin, same recipe, is stuck at MMD 0.178.
3. **A small brain is enough for readable digits.** Feed-forward width 64 instead of 256 keeps about 95%
   of 64-boid samples recognizable. MMD roughly doubles and variety drops somewhat.
4. **32 steps buy much smoother paths,** and make width 32 hold, which it does not do at 16 steps. At
   width 64 the extra steps do not clearly improve the MMD.
5. **Nothing holds forever.** By step 512 every model has degraded badly (MMD 0.47 or worse).

## Recipe

The digit is scored at `--steps` as before, and also at 3 random rounds up to a stopping time drawn
uniformly up to 128. The boids get no signal about when they will be stopped. Small noise (0.02) is added
once, at `--steps`. There is no stillness penalty.

```bash
python train.py --run runs/w64_s32 --n-boids 64 --d-style 50 --nhead 2 --ffn-layers 2 --hidden 64 --steps 32 \
  --pin-class --code-radius 2 --beta 0.0003 --nll-weight 0.05 --fit-prior --lr 1e-3 --epochs 12 \
  --stop-max 128 --stop-ramp 0 --stop-samples 3
```

`hold16.pt` is the same with `--hidden 256 --steps 16`. `hold32.pt` is `--hidden 256 --steps 32` with
`--stop-gate 1.5` in place of `--stop-ramp 0`: the range widens only while the late digit is good. At 16
steps the gate made no real difference to the result.

## Numbers

MMD on all 10,000 test images, 64 boids, random births, last epoch. "Readable" is the judge's accuracy
and "variety" the within-class spread relative to real digits, both at t=128 on 1,000 samples from the
fitted prior, 64 boids. "Jerk" is the RMS change of a boid's step between consecutive rounds, in MNIST
pixels, from birth to the settling step; lower is smoother.

| run | width | settles by | parameters | t=16 | t=32 | t=64 | t=128 | readable | variety | jerk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hq_iid.pt` (reference) | 256 | 16 | 114,216 | 0.021 | 0.524 | 0.634 | 0.968 | 9% | 0.31 | 0.158 |
| **`hold16.pt`** | 256 | 16 | 114,216 | 0.022 | 0.018 | 0.017 | 0.020 | 98% | 0.72 | 0.744 |
| `gate_scratch16` | 256 | 16 | 114,216 | 0.023 | 0.019 | 0.017 | 0.019 | 99% | 0.72 | n/m |
| `w128_s16` | 128 | 16 | 50,984 | 0.035 | 0.030 | 0.028 | 0.032 | 96% | 0.64 | 0.477 |
| `w96_s16` | 96 | 16 | 40,296 | 0.038 | 0.035 | 0.033 | 0.038 | 96% | 0.57 | 0.347 |
| `w64_s16` | 64 | 16 | 31,656 | 0.049 | 0.044 | 0.043 | 0.048 | 95% | 0.52 | 0.267 |
| `w64_s16_b` (seed 1) | 64 | 16 | 31,656 | 0.048 | 0.041 | 0.038 | 0.044 | 95% | 0.55 | 0.295 |
| `w32_s16` | 32 | 16 | 25,064 | 0.072 | 0.073 | 0.115 | 0.197 | 69% | 0.39 | 0.212 |
| **`hold32.pt`** | 256 | 32 | 114,216 | 0.048 | 0.018 | 0.016 | 0.018 | 98% | 0.76 | 0.215 |
| `w96_s32` (training broke down) | 96 | 32 | 40,296 | 0.655 | 0.388 | 0.392 | 0.423 | 13% | 0.29 | n/m |
| `w96_s32_b` (seed 1) | 96 | 32 | 40,296 | 0.221 | 0.037 | 0.035 | 0.040 | 96% | 0.55 | 0.073 |
| **`hold32_small.pt`** (`w64_s32`) | 64 | 32 | 31,656 | 0.167 | 0.038 | 0.035 | 0.041 | 96% | 0.55 | 0.050 |
| `w64_s32_b` (seed 1) | 64 | 32 | 31,656 | 0.181 | 0.042 | 0.039 | 0.044 | 94% | 0.54 | 0.061 |
| `w32_s32` | 32 | 32 | 25,064 | 0.202 | 0.047 | 0.044 | 0.053 | 93% | 0.53 | 0.064 |
| `w32_s32_b` (seed 1) | 32 | 32 | 25,064 | 0.235 | 0.049 | 0.045 | 0.053 | 93% | 0.52 | 0.055 |
| no attention | 256 | 16 | 114,216 | 0.178 | 0.178 | 0.178 | 0.179 | 75% | 0.37 | n/m |

n/m: not measured over the settling period. The no-attention model reaches 98% readable from an even
sunflower layout with 256 boids: attention matters for uneven random births, not for the tidy layout the
web page uses.

Below width 64 most parameters are in attention (54 habitat coordinates), so narrowing further saves
little. The next saving has to come from a smaller habitat.

**Speed.** The JavaScript port, run in `gjs` on the server and not in a browser: 15.7 / 35 / 84 ms per step
at 64 / 128 / 256 boids for width 256, and 6.1 / 15.5 / 45 ms for width 64. So 32 narrow steps cost
0.78 / 0.88 / 1.07 times as much as 16 wide ones.

## Fine-tuning `hq_iid.pt` (did not reach the goal)

Per-epoch checks: 2,000 test images at t=16, 500 later.

| run | t=16 | t=32 | t=64 | t=128 |
|---|---:|---:|---:|---:|
| old hold phase, handover settings | NaN | NaN | NaN | NaN |
| random stop, range widened on a schedule | 0.035 | 0.066 | 0.492 | 0.891 |
| same, continuing a pool of old swarms (best of 3 at t=32) | 0.037 | 0.255 | 0.608 | 0.880 |
| random stop, range widened only when ready | 0.021 | 0.024 | 0.151 | 0.894 |

The last one had only reached a latest stop of 51 when training ended and was still improving, so longer
training might get it there. Training from scratch was simply better.

## Caveats

- Only widths 32, 64 and 96 at 32 steps and width 64 at 16 steps have a second seed. Differences below
  about 0.005 MMD should not be trusted.
- One of 15 from-scratch runs broke down (`w96_s32`, 189 of 5,616 updates skipped for infinite gradients).
  Two others skipped about 110 updates. A lower learning rate or shorter backpropagation may help.
- `hold16.pt` moves in big angular first steps, a poor fit for prints.
- `hold32_small.pt` in the preview is the better of two seeds.

## Pictures and preview

- `figures/hold/*_ages*.png`: the same swarms at steps 16 to 128. `figures/hold/hold32_small_trails.png`: paths.
- `figures/hold/trails_reference_hold16_hold32.png`: left to right, reference, `hold16`, `hold32`.
- Web preview: `hold16`, `hold32` and `hold32_small` are in the model picker. Set Steps to 32 or more for the last two.
- All exported models match PyTorch. `node` is not installed here, so `web/check.js` was run unmodified
  through a `gjs` shim (`runs/check_gjs.js`, not tracked by git).

## Suggested next step (done, see the top of this file)

Shrink the habitat and style vector at width 64 and 32 steps (for example 8 to 16 style coordinates), using this recipe.
