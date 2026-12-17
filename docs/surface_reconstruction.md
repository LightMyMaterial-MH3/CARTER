# Surface reconstruction

`CarterDetector.finalize()` returns a surface in addition to the radius. It levels min(trace,
retrace) and erodes it line by line with the organizers' tip model: a cone of half-angle 15° with a
spherical cap whose radius is the radius the detector returns for that line. Two optional steps
replace this radius tip from the onset found in the damage probability:

- the [tip-shape step](#tip-shape-step), for scans predicted fracture, double tip (5 nm/px only) or
  debris: the simulator tip that best fits the image. It assumes simulator tips, so it should be off
  on real scans (`CARTER_TIP_SHAPE=0`);
- the [blind-tip debris step](#blind-tip-debris-step), for scans predicted debris at 1 nm/px, used
  when the tip-shape step does not apply (`CARTER_BLIND_DEBRIS=0` switches it off).

The code is in `carter/detectors/levelling.py`, `surface.py` and `tipshape.py`. The kernels equal
`simulator.tips.tip_kernel` (checked in `tests/test_surface.py`). Erosion is the adjoint of the
simulator's imaging, so with the right tip it gives an upper bound on the surface, not its inverse.

The surface step runs only in `finalize()`, after the last line: `step()` returns what it returned
before, and the alarm, class, radius and `results/hidden_test/predictions.csv` are unchanged. If the
surface fails, the radius is still returned and the scorer uses its default surface.

## Levelling
The image carries a background the true surface does not have: a fast-axis tilt and bow common to
all lines, and one offset per line (slow-axis tilt, drift, 1/f line noise). The scorer removes only
one constant, so this background adds to the surface error unless it is removed first:

1. align the retrace to the trace line by line and take their minimum;
2. remove a quadratic fast-axis profile;
3. find the line offsets by least squares on median line differences at lags 1 to 16, using only
   pixels away from feature edges;
4. refine the offsets and the profile on the substrate, the pixels near the height mode.

On the development scans the error against the simulator's true background is 1.04 nm without
levelling, 0.38 nm with the organizers' baseline levelling and 0.03 nm with this one. The baseline's
median line steps fail on bacteria, whose rods cover much of each line (1.36 nm; step 4 gives 0.08
nm). Levelling takes about 1 s per scan.

## Final results
The method was frozen before these runs, and no design choice used these sets. Every damaged scan
was run once through the organizers' harness, with this detector and with the organizers'
`BaselineDetector`. Five surfaces per scan are scored with the organizers' `surface_rmse` (lines
from the true onset, one constant removed):

- default: the mean of trace and retrace, what the scorer uses when a detector returns no surface;
- baseline: the organizers' baseline detector;
- erosion: min(trace, retrace) eroded with the detector's radius and the blind-tip debris step,
  without levelling;
- levelled: the same on the levelled image;
- final: levelled, with the tip-shape step, what `finalize()` returns.

Held-out test set (`d3`), 384 damaged simulated scans; mean surface RMSE in nm, intervals from
resampling scans:

| Scans | n | Default | Baseline | Erosion | Levelled | Final | Final − baseline [95%] | Better / worse |
|---|---|---|---|---|---|---|---|---|
| all | 384 | 4.42 | 3.62 | 3.60 | 3.20 | **2.69** | −0.93 [−1.14, −0.73] | 290 / 94 |
| blunting | 96 | 4.12 | 2.62 | 2.55 | 2.03 | **2.03** | −0.59 [−0.95, −0.25] | 60 / 36 |
| fracture | 96 | 4.24 | 3.44 | 3.04 | 2.72 | **2.42** | −1.02 [−1.44, −0.64] | 74 / 22 |
| double tip | 96 | 3.79 | 3.31 | 3.62 | 3.22 | **3.06** | −0.25 [−0.50, −0.02] | 68 / 28 |
| double tip, 1 nm/px | 48 | 4.03 | 3.52 | 3.81 | 3.43 | **3.46** | −0.06 [−0.17, +0.04] | 36 / 12 |
| double tip, 5 nm/px | 48 | 3.55 | 3.11 | 3.44 | 3.01 | **2.67** | −0.44 [−0.95, +0.02] | 32 / 16 |
| debris | 96 | 5.52 | 5.11 | 5.17 | 4.84 | **3.25** | −1.85 [−2.37, −1.37] | 88 / 8 |
| debris, 5 nm/px | 48 | 5.90 | 5.49 | 5.84 | 5.53 | **3.24** | −2.26 [−3.09, −1.48] | 47 / 1 |
| grating | 64 | 10.71 | 8.81 | 8.75 | 8.66 | **8.35** | −0.46 [−0.98, +0.02] | 37 / 27 |
| pores | 64 | 2.22 | 1.60 | 2.01 | 1.51 | **1.54** | −0.06 [−0.28, +0.17] | 40 / 24 |
| bacteria | 64 | 6.23 | 6.59 | 4.91 | 5.06 | **3.67** | −2.92 [−3.57, −2.30] | 62 / 2 |
| beads | 64 | 5.11 | 4.15 | 3.71 | 3.48 | **2.19** | −1.96 [−2.52, −1.43] | 50 / 14 |

Real height maps: 120 damaged scans of 30 published AFM height maps (afMLevel 16, SimuScan 10, AFMDB
4), imaged by the organizers' simulator with four damaged tips each; intervals from resampling maps:

| Scans | n | Default | Baseline | Erosion | Levelled | Final | Final − baseline [95%] | Better / worse |
|---|---|---|---|---|---|---|---|---|
| all | 120 | 1.64 | 1.04 | 1.50 | 0.88 | **0.80** | −0.24 [−0.52, −0.06] | 90 / 30 |
| blunting | 30 | 1.39 | 0.76 | 1.15 | 0.47 | **0.47** | −0.29 [−0.76, −0.03] | 24 / 6 |
| fracture | 30 | 1.59 | 0.91 | 1.46 | 0.87 | **0.82** | −0.09 [−0.35, +0.11] | 18 / 12 |
| double tip | 30 | 1.72 | 1.11 | 1.65 | 0.98 | **0.98** | −0.13 [−0.25, −0.04] | 23 / 7 |
| debris | 30 | 1.84 | 1.40 | 1.74 | 1.20 | **0.94** | −0.46 [−0.84, −0.15] | 25 / 5 |

The final surface has a lower mean error than the baseline overall and in every class on both sets;
the interval includes zero for fracture on the real maps, and for double tips at 1 nm/px, gratings
and pores on the held-out test set. Erosion without levelling only ties the baseline (3.60 against
3.62). On the held-out test set, levelling gains about 0.4 nm and the tip-shape step about 0.5 nm,
most on debris (lower on 88 of 96 scans). Double tips at 1 nm/px, where the tip-shape step is not
used, are level with the baseline, and gratings keep the largest error: their trenches are narrower
than the tip.

On the real maps the truth is the map itself, which a real tip had already imaged and which was
levelled with a degree-3 polynomial. The tip-shape step applies there because the damaged tips are
the simulator's; on experimental scans it should be off.

The numbers and per-scan rows are in `results/scores/surface_final.json`. `scripts/surface_final.py`
reproduces the held-out rows; the real-map rows were produced with the same methods by an earlier
real-map simulation script that is not in this repository.

## Development results
The choices above were made on other scans of the independent test set (`release_test`): 94 scans
with even ids >= 250 (`surface_dev`) and the damaged scans with ids < 250. Levelling was then
checked once on the 92 odd ids >= 250 (`surface_confirm`), without the tip-shape step: 3.20 nm
against 3.47 nm for the baseline (−0.28 [−0.52, −0.05]; `results/scores/surface_rmse.json`, from
`scripts/surface_rmse.py` with `CARTER_TIP_SHAPE=0`).

## Blind-tip debris step
Debris on the tip is not a blunter sphere, so a radius describes it poorly. For scans predicted
debris, the tip after the onset is estimated from the image (first-order blind tip estimation,
Villarrubia 1997: at an image peak the apex is the contact point, so the tip is no sharper than the
image around that peak). It is used only when all of these hold, otherwise the radius tip is kept:

1. the class with the highest probability at the last line is debris;
2. the pixel size is 1 nm/px;
3. the onset is the change point of the damage probability (9-line rolling mean, best two-mean split
   over lines >= 103); the true onset is never used;
4. the window from onset + 32 lines to the last line holds at least 64 lines;
5. at least 10 distinct peaks above twice the image noise constrain the estimate, and the estimate
   is not sharper than the radius tip.

`CarterDetector.surface_info` records whether it was used and why not. The settings were chosen on
20 debris scans of `release_gen`. Confirmation, run once with the rule fixed, on 20 other debris
scans (surface RMSE in nm, difference with a 95% paired interval):

| Pixel size | n | Radius tip | Blind tip | Difference | Better / worse |
|---|---|---|---|---|---|
| 1 nm/px | 10 | 4.54 | **3.39** | **−1.15 [−2.04, −0.34]** | 7 / 0 |
| 5 nm/px (step off) | 10 | 5.34 | 5.34 | 0 | 0 / 0 |

The step fired on 7 of the 10 scans at 1 nm/px; most of the gain comes from 4 bead scans. The three
non-debris scans that the detector called debris among 99 generated scans were left unchanged by the
rule, but the 1 nm/px condition was chosen after one of them, so this protection is not tested on
fresh data. The estimate is first order only, so the tip is an outer bound, possibly too blunt.

## Tip-shape step
For scans predicted fracture, double tip or debris, `tipshape.py` replaces the radius tip from the
onset with a fitted tip. The fit uses opening consistency: an image made by tip T satisfies (I
eroded by T) dilated by T = I, so a candidate that is too large or of the wrong shape leaves a
residual. The largest candidate the image allows is kept. The fit window starts 32 lines after the
onset.

- Debris: the ten shapes of the simulator's `DEBRIS_CATALOG`, ranked by the residual on the raw and
  on a smoothed window.
- Fracture: the detector's radius with a plateau of 0 to 32 nm.
- Double tip, at 5 nm/px only: a second apex 5 to 40 nm away, 0 to 3 nm lower, radius 4 nm. At 1
  nm/px the fit gained little (2.49 to 2.37 nm on 10 scans) and took minutes per scan.

The candidates are the simulator's own shapes and parameter ranges. Real tips are not drawn from
them, so the step should be off on real scans. For scans predicted debris at 1 nm/px it takes the
place of the blind-tip step; the two were not compared on fresh scans.

Mean surface RMSE (nm) on the scans used to choose the rules (94 `surface_dev` scans and the 198
damaged `release_test` scans with id < 250), by predicted class:

| Predicted class | Baseline | Levelled, radius tip | Tip-shape step | True tip |
|---|---|---|---|---|
| Debris (77) | 5.18 | 4.85 | 3.18 | 2.98 |
| Debris at 5 nm/px (25) | 4.74 | 4.93 | 2.94 | 2.65 |
| Fracture (64) | 4.06 | 3.12 | 2.51 | |
| Double tip at 5 nm/px (18) | 2.77 | 2.75 | 1.49 | 0.74 |

These scans chose the rules, so these numbers are optimistic; the final results above are not.

## Timing and causality
`finalize()` alone, one CPU core: levelling about 1 s; erosion 0.3 to 2 s at 5 nm/px and 15 to 40 s
at 1 nm/px, growing with the radius and the relief; the blind-tip step about 47 s on `scan_val_030`;
the tip-shape step 0.6 to 22 s at 5 nm/px and 10 to 19 s at 1 nm/px. The organizers'
`harness.audit_causality` passes with the surface step on `scan_train_005`, `scan_train_017`,
`scan_val_030` and `scan_val_032`.

## Limits
- The real-map test uses simulated damage on maps already imaged by a real tip; experimental scans
  with a known surface were not available.
- Gratings keep the largest errors, and double tips at 1 nm/px gain nothing over the baseline.
- The hidden-test `predictions.csv` has no surface column, so how reconstruction is scored on the
  hidden test is not known.
- The levelling errors on the development scans and the tip-shape table come from analysis scripts
  that are not in this repository.
