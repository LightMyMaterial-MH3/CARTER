# Surface reconstruction in `finalize()`

## What it does

`TipMonitor.finalize()` now also returns `surface`. It levels min(trace, retrace) (see
[Levelling](#levelling)) and erodes it line by line, using for each line the organizers' tip: a cone
with a spherical cap, half-angle 15°, whose cap radius is **the radius TipMonitor already returns for
that line**. This applies to every class.
Two steps can replace the radius tip from the onset found in p, both on by default:
- the [tip-shape step](#tip-shape-step-not-yet-confirmed), for scans predicted fracture, double tip
  (5 nm/px only) or debris: the simulator tip that best fits the image. It is tried first. It relies
  on the test tips being the simulator's own tips, so it should be off on real scans;
- the [blind-tip debris step](#blind-tip-debris-step-on-by-default), for scans predicted debris at
  1 nm/px, used only when the tip-shape step does not apply (for example switched off, or the
  organizers' simulator not importable).

The code is `src/tipmonitor/detectors/levelling.py`, `src/tipmonitor/detectors/surface.py` and
`src/tipmonitor/detectors/tipshape.py` (numpy and scipy, plus the organizers' `simulator.tips` for
the tip-shape step). The kernels are identical to
`simulator.tips.tip_kernel`, which `tests/test_surface.py` checks. Erosion is the adjoint of the
simulator's imaging (`twin.dilate_rows`): with the right tip it gives an upper bound on the
surface, not its inverse.

**Unchanged:** p_deg, the class probabilities, the radius, the threshold, the checkpoints and
`results/hidden_test/predictions.csv`. `step()` returns exactly what it returned before; it now also
keeps a copy of p and of the last class probabilities for the surface step. `blind_submit.py` never calls `finalize()`, so the submitted CSV
is not affected. If the surface fails, the radius is still returned and the scorer uses its default
surface.

## Levelling

The image carries a background the true surface does not have: a fast-axis tilt and bow common to
every line, and one offset per line (slow-axis tilt and bow, drift, 1/f line noise). The scorer
removes only one constant, so this background stays in the surface error unless it is removed
first. `src/tipmonitor/detectors/levelling.py` removes it before the erosion:

1. align the retrace to the trace line by line, and take their minimum;
2. remove a quadratic fast-axis profile;
3. find the line offsets by least squares on median line differences at lags 1 to 16, using only
   pixels away from feature edges;
4. refine the offsets and the profile on the substrate: pixels near the height mode of the image.

The organizers' baseline levels too (median line steps and a quadratic profile). That fails on
bacteria, whose rods cover much of each line: on the dev scans its levelling error there is 1.36 nm,
more than no levelling (1.04 nm). Step 4 brings it to 0.08 nm. Over all dev scans, the levelling
error against the simulator's true background is 1.04 nm without levelling, 0.38 nm with the
baseline's and 0.03 nm with this one. It takes about 1 s per scan.

## Final results on d3 and real_test

The method was frozen before these runs (branch head 56f2bbc; the only change after the run started
is the NaN fix of that commit, and the five scans it can affect were rescored with it). d3 and
real_test are the team's final sets, the same as for detection; no reconstruction choice used them.
Every damaged scan was run once through the organizers' harness with TipMonitor and with their
baseline; all surfaces come from that one run. Mean surface RMSE in nm (lower is better).

- Default: the trace/retrace mean, what score.py stores without a surface.
- Baseline: the organizers' BaselineDetector.
- Erosion (PR #4): min(trace, retrace) eroded with TipMonitor's radius, blind-tip debris step.
- Levelled: the same on the levelled image.
- Final: levelled, with the tip-shape step; what `TipMonitor.finalize()` returns.

d3, 384 damaged simulated scans (interval from resampling scans):

| Scans | n | Default | Baseline | Erosion (PR #4) | Levelled | Final | Final − baseline [95%] | Better/worse |
|---|---|---|---|---|---|---|---|---|
| all | 384 | 4.42 | 3.62 | 3.60 | 3.20 | **2.69** | −0.93 [−1.14, −0.73] | 290/94 |
| blunting | 96 | 4.12 | 2.62 | 2.55 | 2.03 | **2.03** | −0.59 [−0.95, −0.25] | 60/36 |
| fracture | 96 | 4.24 | 3.44 | 3.04 | 2.72 | **2.42** | −1.02 [−1.44, −0.64] | 74/22 |
| double tip | 96 | 3.79 | 3.31 | 3.62 | 3.22 | **3.06** | −0.25 [−0.50, −0.02] | 68/28 |
| double tip, 1 nm/px | 48 | 4.03 | 3.52 | 3.81 | 3.43 | **3.46** | −0.06 [−0.17, +0.04] | 36/12 |
| double tip, 5 nm/px | 48 | 3.55 | 3.11 | 3.44 | 3.01 | **2.67** | −0.44 [−0.95, +0.02] | 32/16 |
| debris | 96 | 5.52 | 5.11 | 5.17 | 4.84 | **3.25** | −1.85 [−2.37, −1.37] | 88/8 |
| debris, 5 nm/px | 48 | 5.90 | 5.49 | 5.84 | 5.53 | **3.24** | −2.26 [−3.09, −1.48] | 47/1 |
| grating | 64 | 10.71 | 8.81 | 8.75 | 8.66 | **8.35** | −0.46 [−0.98, +0.02] | 37/27 |
| pores | 64 | 2.22 | 1.60 | 2.01 | 1.51 | **1.54** | −0.06 [−0.28, +0.17] | 40/24 |
| bacteria | 64 | 6.23 | 6.59 | 4.91 | 5.06 | **3.67** | −2.92 [−3.57, −2.30] | 62/2 |
| beads | 64 | 5.11 | 4.15 | 3.71 | 3.48 | **2.19** | −1.96 [−2.52, −1.43] | 50/14 |

real_test, 120 damaged scans of 30 real AFM height maps imaged by the organizers' simulator
(interval from resampling maps):

| Scans | n | Default | Baseline | Erosion (PR #4) | Levelled | Final | Final − baseline [95%] | Better/worse |
|---|---|---|---|---|---|---|---|---|
| all | 120 | 1.64 | 1.04 | 1.50 | 0.88 | **0.80** | −0.24 [−0.52, −0.06] | 90/30 |
| blunting | 30 | 1.39 | 0.76 | 1.15 | 0.47 | **0.47** | −0.29 [−0.76, −0.03] | 24/6 |
| fracture | 30 | 1.59 | 0.91 | 1.46 | 0.87 | **0.82** | −0.09 [−0.35, +0.11] | 18/12 |
| double tip | 30 | 1.72 | 1.11 | 1.65 | 0.98 | **0.98** | −0.13 [−0.25, −0.04] | 23/7 |
| debris | 30 | 1.84 | 1.40 | 1.74 | 1.20 | **0.94** | −0.46 [−0.84, −0.15] | 25/5 |

The final surface has a lower mean error than the baseline overall and in every class on both sets.
The difference is clear overall on both sets; per class its interval includes zero for real_test
fracture, and on d3 for double tips at 1 nm/px, gratings and pores. Erosion alone (PR #4)
does not: it ties the baseline on d3 (3.60 against 3.62). Levelling gives about 0.4 nm and the
tip-shape step about 0.5 nm on d3. The largest gain is debris (better on 88 of 96 d3 scans). Double
tips at 1 nm/px, where the tip-shape step is not used, are level with the baseline, and gratings
remain the largest error (trenches the tip cannot reach).

The real_test truth is the real map itself, which a real tip had already imaged and which was
levelled with a degree-3 polynomial. The tip-shape step applies there because the damaged tips are
the simulator's; on raw real scans it should be off (`TIPMONITOR_TIP_SHAPE=0`).

Numbers: `results/scores/surface_final.json` (per-scan rows and these tables). d3 is reproduced by
`scripts/surface_final.py`; real_test rows were made with the same methods by the real-map
simulation code of the analysis/false-alarms branch.

## Results against the organizers' baseline

These results are for the radius tip and the blind-tip debris step, without the tip-shape step:
`results/scores/surface_rmse.json` was written before that step existed. Running
`scripts/surface_rmse.py` with `TIPMONITOR_TIP_SHAPE=0` reproduces it (checked to 4 decimals on
`scan_extra_000257`, `000259` and `000263`).

**Comparison:** four surfaces per scan, scored with the organizers' `surface_rmse`:
- **default:** the trace/retrace mean, what `score.py` stores when a detector returns no surface;
- **baseline:** the organizers' `BaselineDetector`, run through their harness;
- **unlevelled:** the first version of this step, on min(trace, retrace);
- **levelled:** the current version.

**Sets:** damaged scans with analytic scenes (the only ones with a true surface here).
- `surface_confirm`: 92 generated test scans that neither version had seen, run once after every
  choice below was fixed (odd ids >= 250 in `release_test`, `configs/splits/surface_confirm_ids.txt`).
- `public_val`: the 34 damaged analytic val scans. Not held out: earlier choices used it.

The choices were made on 94 other generated test scans (`surface_dev`, even ids). In `release_test`
the dev and confirmation scans cover opposite pixel sizes for each class (for example fractures at
1 nm/px in dev and 5 nm/px in confirmation), so the confirmation also tests the other pixel size.

Mean / median surface RMSE in nm:

| set | n | default | baseline | unlevelled | **levelled** |
|---|---|---|---|---|---|
| `surface_confirm` | 92 | 4.32 / 3.04 | 3.47 / 2.11 | 3.61 / 1.87 | **3.20 / 1.46** |
| `public_val` | 34 | 4.40 / 2.48 | 3.64 / 2.58 | 3.41 / 1.58 | **2.96 / 1.07** |

Differences per scan, with a 95% interval from resampling base surfaces:

| set | levelled - baseline | scans better / worse | levelled - unlevelled | better / worse |
|---|---|---|---|---|
| `surface_confirm` | -0.28 [-0.52, -0.05] | 57 / 35 | -0.41 [-0.49, -0.33] | 86 / 6 |
| `public_val` | -0.68 [-1.16, -0.27] | 19 / 15 | -0.44 [-0.59, -0.30] | 33 / 1 |

By class on `surface_confirm` (mean, nm):

| class | default | baseline | unlevelled | levelled |
|---|---|---|---|---|
| blunting (1 nm/px, n=23) | 2.81 | 1.71 | 1.96 | 1.37 |
| fracture (5 nm/px, n=23) | 3.72 | 2.26 | 2.10 | 1.67 |
| double tip (1 nm/px, n=23) | 3.96 | 3.58 | 3.62 | 3.23 |
| debris (5 nm/px, n=23) | 6.79 | 6.35 | 6.75 | 6.53 |

- **Better than the baseline overall,** and on blunting, fracture and double tips.
- **Worse than the baseline on debris and on gratings,** with the radius tip. On debris the blind
  step never fired in the confirmation set (all its debris scans are at 5 nm/px, where the step is off). On gratings the
  erosion with TipMonitor's radius cuts deeper than the baseline's, which uses at most 12 nm of
  the tip; the worst case is `scan_extra_000567`, 2.12 nm for the baseline against 5.24.
- **Flat scenes** (fibres, pores) now match the baseline, at about 0.2 to 0.3 nm instead of about 1 nm.

### Tried and not used

Each was tested on `surface_dev` only and dropped:
- **Blind tip for double tips and at 5 nm/px:** mean 2.79 → 3.46 nm. The first-order estimate is far
  too blunt at 5 nm/px; bacteria scans went from about 4 to 14 nm.
- **Blind tip for predicted fractures at 1 nm/px:** 18 scans, 4 better, 1 worse, mean −0.09 nm. Too
  little evidence for a new rule.
- **Second-apex fit by opening consistency:** the image passes the test with the true double tip
  (6 violations against 164 for one apex on `scan_extra_000308`), but a fit with an approximate
  apex radius did not find the true offset, and took about 3 minutes per scan. This was an earlier
  attempt; the double-tip fit of the [tip-shape step](#tip-shape-step-not-yet-confirmed), at
  5 nm/px only, came later.
- **An opening-residual guard against an over-blunt blind tip:** it did not separate the scans the
  step hurt from those it helped.

## First results, against the default only

These numbers are for the first, unlevelled version and compare it only with the scorer's default.

**Test set:** 99 damaged scans generated by Volodymyr with the organizers' simulator: analytic scenes
that TipMonitor never saw in training, with a true surface.

**Metric:** the official `surface_rmse`, over lines from the onset, after removing one constant, in nm.

**Comparison:**
- **before:** the mean of trace and retrace, the scorer's default, which TipMonitor used until now;
- **after:** erosion with TipMonitor's radius.

The difference is after − before, with a 95% bootstrap interval over scans.

| scans | n | before | after | difference [95% interval] | better | worse |
|---|---|---|---|---|---|---|
| first sample, blunting + fracture | 19 | 5.13 | **3.17** | −1.96 [−3.15, −0.99] | 19 | 0 |
| new sample, blunting + fracture | 40 | 4.76 | **3.24** | −1.51 [−2.15, −0.95] | **40** | **0** |
| new sample, double tip + debris | 40 | 4.43 | **4.34** | −0.09 [−0.17, −0.04] | 27 | 13 |

- **Every blunting and fracture scan improves** (59 of 59).
- **Double tips and debris are not harmed.** TipMonitor's radius stays near 2 nm there, so the erosion is
  mild: −0.09 nm on average, and the worst single scan is worse by only 0.005 nm. A rule
  that erodes only for predicted classes 0 to 2 changed the result by −0.01 nm, so it isn't used.
- **For reference:** on the first sample, erosion with the true radius gives 3.39, so TipMonitor's radius
  is good enough for this purpose.

### Relative errors

**Surface:** RMSE divided by the standard deviation of the true height over the scored lines (99 scans).

| sample | n | std of true height (nm) | relative error, before → after (median per scan) |
|---|---|---|---|
| bacteria | 16 | 20.8 | 31% → 26% |
| beads | 14 | 6.3 | 77% → 49% |
| grating | 21 | 13.4 | 79% → 51% |
| pores | 13 | 3.3 | 63% → 46% |
| circular fibres | 17 | 0.36 | 240% → 235% |
| linear fibres | 18 | 0.32 | 350% → 343% |
| **all, pooled** (mean RMSE / mean std) | 99 | 7.64 | **62% → 48%** |

The fibre scenes are almost flat: their true height varies by about 0.3 nm, below the image's noise and
drift. Their relative error says nothing about the tip.

**Radius:** TipMonitor's radius RMSE divided by the mean true radius after the onset, for the 59 blunting
and fracture scans. The radius itself is unchanged by this branch.

| class | n | mean true radius (nm) | radius RMSE (nm) | relative, pooled | relative, median per scan |
|---|---|---|---|---|---|
| blunting | 30 | 20.9 | 5.55 | 27% | 16% |
| fracture | 29 | 22.8 | 10.22 | 45% | 35% |
| all | 59 | 21.8 | 7.85 | 36% | 23% |

## Timing

Measured on one CPU core, for `finalize()` alone:

| pixel size | time per scan |
|---|---|
| levelling, any pixel size | about 1 s |
| 5 nm/px | about 0.3 to 2 s |
| 1 nm/px | about 15 to 40 s. It grows with the largest radius and the height relief (35.6 s on `scan_train_005`, a fracture). |
| 1 nm/px, blind-tip debris step used | about 47 s on `scan_val_030` (debris, beads); 65 to 85 s per scan on the confirmation scans with 4 runs in parallel. |
| tip-shape step used, fit and erosion together | 1.6 s debris and 0.6 s fracture at 5 nm/px (`scan_extra_000259`, `000257`); 22 s double tip at 5 nm/px (`scan_extra_000298`); 10 s fracture and 19 s debris at 1 nm/px (`scan_extra_000252`, `000254`). One scan each, one run at a time. |

`step()` is not slowed down; it only keeps p and the class probabilities. The causality audit
(organizers' `harness.audit_causality`, the seeded cut from `score.py`) passes on `scan_train_005` and
`scan_train_017` (plain erosion), and with the blind-tip debris step on `scan_val_030` (debris, step
used) and `scan_val_032` (class 2, plain erosion). The surface output is (1024, 1024), float32 and
finite on all four.

With levelling, the audit passes again on `scan_val_032` (cut 344) and `scan_val_030` (cut 654), and
the surface from the harness run gives the same surface RMSE as `scripts/surface_rmse.py`, which
uses the stored batch predictions: 2.372 and 4.495 nm. These audits predate the tip-shape step,
which also runs only in `finalize()`, after the last line, so it cannot change what `step()` returns.

## Blind-tip debris step (on by default)

Debris stuck to the tip is not a blunter sphere, so a radius alone describes it badly. For scans that
TipMonitor calls debris, the tip after the onset is estimated from the image itself (blind tip
estimation, Villarrubia 1997, first order: at an image peak the apex is the contact point, so the tip
can be no sharper than the image around that peak).

### Rule

The blind tip is used only when **all** of these hold; otherwise the plain radius erosion above is kept.

1. **Predicted debris:** the argmax of TipMonitor's class probabilities at the last line is 4.
2. **Pixel size 1 nm/px.**
3. **Onset from p:** the onset is the change point of TipMonitor's p per line (9-line rolling mean, best
   two-mean split over lines ≥ 103). The true onset is never used.
4. **Window:** lines from onset + 32 to the last line, at least 64 lines.
5. **Valid estimate:** threshold t = 2 × the image noise (robust estimate of pixel and line noise). At
   least 10 distinct sharp peaks constrain the estimate, and the estimate is not sharper than the radius
   tip (half-width through the apex along x and y at depths 1, 2 and 5 nm).

When it is used, lines from the onset on are eroded with the blind tip, and lines before the onset keep
the radius tip. `TipMonitor.surface_info` says whether it was used and, if not, why.

**Switch:** `reconstruct_surface(..., blind_debris=False)`, or for a whole run set the environment
variable `TIPMONITOR_BLIND_DEBRIS=0`. Default: on.

### Results

Official `surface_rmse` in nm, blind-tip rule against plain erosion, on Volodymyr's generated debris
scans. The difference is rule − plain, with a 95% paired bootstrap interval over scans.

**Tuning:** the 20 debris scans `scan_extra_000050` to `000149`. The settings (window, threshold) and the
1 nm/px restriction were chosen here.

| pixel size | n | plain | rule | difference | better | worse |
|---|---|---|---|---|---|---|
| all | 20 | 5.89 | 5.40 | −0.49 [−1.26, +0.10] | 11 | 7 |
| 1 nm/px | 10 | 6.48 | 5.31 | −1.18 | 6 | 2 |
| 5 nm/px | 10 | 5.30 | 5.49 | +0.19 | 5 | 5 |

At 5 nm/px the blind tip did not help, so the rule keeps plain erosion there. The threshold (2, 3 or
4 × noise) made no difference.

**Confirmation, run once with the rule fixed beforehand:** 20 fresh debris scans,
`scan_extra_000154` to `000249` with numbers ending in 4 or 9, run through TipMonitor unchanged.

| pixel size | n | plain | rule | difference [95% interval] | better | worse |
|---|---|---|---|---|---|---|
| **1 nm/px** | 10 | 4.54 | **3.39** | **−1.15 [−2.04, −0.34]** | **7** | **0** |
| 5 nm/px (rule keeps plain) | 10 | 5.34 | 5.34 | 0 | 0 | 0 |
| all | 20 | 4.94 | 4.37 | −0.58 [−1.11, −0.13] | 7 | 0 |

The blind tip was used on 7 of the 10 scans at 1 nm/px. The other 3: too few sharp features (2 scans),
or not predicted debris (1 scan). The large gains are on beads (for example 5.60 → 2.15 nm).
The code in this repository reproduces the confirmation numbers to within 4 × 10⁻⁸ nm.

**Wrong-class check (safety only, nothing chosen on it):** every non-debris scan that TipMonitor calls
debris, among 99 generated scans and 34 damaged analytic val scans. There are 3, all generated and all
class 2; none in val. None is changed by the rule:

| scan | pixel size | why the rule keeps plain erosion | plain = rule |
|---|---|---|---|
| `scan_extra_000062` | 1 nm/px | too few sharp features (0) | 7.37 |
| `scan_extra_000077` | 5 nm/px | pixel size | 7.55 |
| `scan_extra_000097` | 5 nm/px | pixel size | 8.20 |

Without the pixel-size condition, `scan_extra_000077` would have got worse by 4.79 nm. The 1 nm/px
restriction was chosen after seeing this scan, so this protection was not tested on fresh data.

**Clean scans (class 0):** the surface is not scored on clean scans, so a clean scan wrongly called
debris cannot change the surface score. No clean scan was checked.

### Limits of the blind-tip debris step

- **Small samples:** 10 confirmation scans at 1 nm/px, so the interval is wide; most of the gain comes
  from 4 bead scans.
- **Analytic scenes only.** All test scans are simulated analytic scenes; real or image-based scenes
  have different peaks and noise.
- **5 nm/px is not helped:** at that pixel size the step is off.
- **First-order estimate:** apex contact only, without Villarrubia's further iterations, so the tip is
  an outer bound: never sharper than the real tip, possibly blunter.
- **Time:** see Timing.

## Tip-shape step

`src/tipmonitor/detectors/tipshape.py`, called first in `reconstruct_surface()` for scans predicted
fracture, double tip or debris. It replaces the radius tip from the onset found in p with a fitted
tip. The fit uses opening consistency: an image made by tip T satisfies (I eroded by T) dilated by
T = I, so a candidate that is too large or of the wrong shape leaves a residual. The step keeps the
largest candidate the image allows. The fit window starts 32 lines after the onset.

- Debris: the ten fixed shapes of the simulator's `DEBRIS_CATALOG`, ranked by the residual on the raw
  window and on a smoothed window; the best summed rank wins.
- Fracture: TipMonitor's radius with a plateau of 0 to 32 nm.
- Double tip, at 5 nm/px only: a second apex 5 to 40 nm from the apex, dz 0 to 3 nm, second apex
  radius 4 nm. At 1 nm/px the fit gained little (2.49 to 2.37 nm on 10 scans) and took minutes per
  scan, so it is not used.

`TIPMONITOR_TIP_SHAPE=0` switches it off. When the organizers' simulator is not importable, or the
class is blunting or clean, the surface is as before. For scans predicted debris at 1 nm/px it
takes the place of the blind-tip debris step; the two were not compared on fresh scans.

**It relies on the test tips being the simulator's own tips.** The debris candidates are the ten
catalog shapes of `simulator.tips`, and the fracture and double-tip candidates cover the
simulator's parameter ranges (plateau radius, second apex distance and height). Real debris is
irregular and real tips are not drawn from these ranges, so on real scans the step should be off
(`TIPMONITOR_TIP_SHAPE=0`).

Mean surface RMSE (nm) on the scans used to choose the rules (94 `surface_dev` scans and the 198
damaged `release_test` scans with id < 250), by predicted class:

| Predicted class | Baseline | Levelled, radius tip | Tip-shape step | True tip |
|---|---|---|---|---|
| Debris (77) | 5.18 | 4.85 | 3.18 | 2.98 |
| Debris at 5 nm/px (25) | 4.74 | 4.93 | 2.94 | 2.65 |
| Fracture (64) | 4.06 | 3.12 | 2.51 | |
| Double tip at 5 nm/px (18) | 2.77 | 2.75 | 1.49 | 0.74 |

These numbers chose the rules, so they are optimistic and not confirmed. They are not in
`results/scores/surface_rmse.json`. The one-shot test on fresh simulated scans is pending; until
then this step is not part of any claim.

## Limits

- **Analytic scans only.** All test scans are analytic simulated scans; image-based scenes and real
  images have no true surface here and are untested.
- **Gratings and debris at 5 nm/px** are still worse than the organizers' baseline with the radius
  tip (see above); the tip-shape step is not yet confirmed on debris.
  Gratings keep the largest errors (5 to 16 nm).
- **Single-apex radius tip.** Without the tip-shape step the tip has one apex and no plateau or
  second apex, because a radius alone can't describe those. The tip-shape step adds them only in
  the shapes and ranges of the organizers' simulator.
- **Blind test:** the blind-test `predictions.csv` has no surface column, so how reconstruction is scored
  on the hidden test is a question for the organizers.

## Where the numbers come from

- **Results against the baseline:** `scripts/surface_rmse.py` wrote
  `results/scores/surface_rmse.json` (command in its docstring). TipMonitor's radius, p and class come
  from the stored batch predictions in `outputs/predictions`, from the frozen checkpoints.
- **Dev-set choices** (levelling error, the variants tried and not used) **and the tip-shape
  table:** analysis scripts in the team workspace, not in this repository.
- **First results and the debris step:** scripts in the team workspace, not in this repository:
  `surface_imad.py`, `surface_safe.py`, `relative_errors.py` and `test_pr_surface.py`. TipMonitor's
  radius and p were taken from the frozen checkpoints in `checkpoints/`, run unchanged.
