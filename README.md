# CARTER: Causal AFM Real-time Tip Evaluation and Reconstruction

Streaming detection and diagnosis of AFM tip degradation, for challenge 3.10 "SPM Tip Degradation
Detection" (lead: Mohtadin Hashemi) of the [3rd ML/AI for Microscopy
Hackathon](https://kaliningroup.github.io/mic_hackathon_3/), December 15 to 17, 2026. Team: Fedoua
EL-AQRAA, Volodymyr Hurtovyi, Imade Bouftini, Maksym Kotsiubailo.

On 480 simulated scans kept unseen until the system was final, the detector raises its alarm a
median of 4 scan lines after the tip changes, against 226 lines for the baseline detector supplied
by the organizers. It names the tip state with a macro-F1 of 0.866 against 0.179, and raises no
alarm on any of the 96 scans whose tip stays intact (baseline: 15).

The two-page report is [docs/CARTER_report.pdf](docs/CARTER_report.pdf). The video (2:35) is on
YouTube:

[![CARTER video on YouTube](https://img.youtube.com/vi/uG3eNDInKjw/hqdefault.jpg)](https://youtu.be/uG3eNDInKjw)

## Task
An AFM image is the sample surface dilated by the tip, so a change of the tip during a scan affects
every line imaged after it. The challenge considers five tip states: clean, blunting, fracture,
double tip and debris. The line at which the tip changes is the onset. The organizers fix the scan
format: 1024 × 1024 pixels at 1 nm per pixel (1.024 µm field of view) or 5 nm per pixel (5.12 µm).

The organizers provide a simulator that generates scans with a known tip and surface, and an
evaluation harness that passes a detector one line at a time and calls its `finalize()` method after
the last line. The detector must be causal: at each line it may use only the lines already scanned.
It must

1. raise an alarm as soon as possible after the onset;
2. name the tip state at the end of the scan;
3. estimate the tip radius along the scan and reconstruct the surface.

Teams submit predictions for 50 blinded scans whose labels are not released, called the hidden test.

## Method
![CARTER method: detection at every line; classification and surface reconstruction after the last line](docs/figures/pipeline.png)

The detector, `carter.detectors.monitor:CarterDetector`, runs in the organizers' harness. Its parts
share one causal preprocessing: each line is levelled by tracking flat substrate from line to line,
and a tilt profile is fixed from the first 32 lines, which the intact tip always images.

1. **Streaming alarm.** For each new line, a small CNN embeds the last seven lines of trace and
   retrace. The embedding is compared with the earlier lines of the same scan, and a GRU accumulates
   the evidence into a damage probability. The model asks whether the tip is still the one that
   imaged the earlier lines, so it needs no normalization over the whole image and no look-ahead.
   The alarm is raised at the first line whose damage probability exceeds a threshold.
2. **End-of-frame diagnosis.** After the last line, a classifier that sees the whole scan (two
   training seeds, averaged) names the tip state and estimates the tip radius every four lines. It
   does not change the damage probability, so the alarm line is that of stage 1.
3. **Surface reconstruction.** The minimum of trace and retrace is levelled: a quadratic profile
   along the fast axis and one offset per line are removed, both fitted on the flat substrate. The
   levelled image is then eroded line by line with the tip of that line, the organizers' tip model
   (a cone with a spherical cap) at the radius from stage 2. From the onset, taken as the change
   point of the damage probability, scans classified as fracture, double tip (5 nm per pixel only)
   or debris use instead the simulator tip shape that best explains the image: the largest candidate
   whose erosion followed by dilation reproduces the image within a tolerance. Erosion with the
   right tip gives an upper bound of the surface, exact where the tip touched it
   ([docs/surface_reconstruction.md](docs/surface_reconstruction.md)). The surface does not change
   the alarm, the tip state or the radius.

The threshold follows the organizers' rule (`calibrate_threshold`): over the 40 clean scans of the
organizers' public data (30 in the training set, 10 in the validation set), it is the smallest value
at which at most 5% of them, that is 2, raise an alarm.

Both models were trained on scans from the organizers' simulator at the two pixel sizes of the
challenge. Their surfaces are analytic scenes, six kinds of generated surfaces (bacteria, beads,
gratings, pores, and circular and linear fibres), and composite scenes that combine these kinds and
change along the slow scan axis. The 120 damaged scans of the organizers' public training set were
also used. One scan takes about 3 s on one CPU core without the surface step, which adds a few
seconds at 5 nm per pixel and up to about a minute at 1 nm per pixel.

## Results
### Evaluation sets
The held-out and height-map test sets were opened once, after the system (code, weights and
threshold) was frozen. No scan of the sets below was used for training. The second column gives each
set's identifier in `configs/data.yaml` and in the commands further down.

| Set | Identifier | Scans (clean) | Content | Use |
|---|---|---|---|---|
| Public validation | `public_val` | 50 (10) | the organizers' public validation scans | reported only; its 10 clean scans help set the threshold, so it is not held out |
| Selection | `d2b` | 960 (192) | analytic scenes, simulated with new seeds | choosing between models |
| Held-out test | `d3` | 480 (96) | analytic scenes, simulated with new seeds | final check, opened once after the freeze |
| Height-map test | `ext_final` | 130 (28) | published AFM height maps used as surfaces, imaged by the organizers' simulator | final check on scenes unlike the training data, opened once after the freeze |
| Independent test | `release_test` | 480 (96) | analytic scenes generated by the team with the organizers' simulator, separately from our simulation code, in the organizers' data format | check that the scores do not depend on our own generation code |

The height-map test set takes its surfaces from three collections, all under CC BY 4.0: 72 are
measured AFM images (afMLevel 30, SimuScan 27, AFMDB 15) and 58 are SimuScan synthetic images. The
tip, its damage and the noise come from the organizers' simulator. The organizers' public scans are
86% analytic scenes and 14% SimuScan and afMLevel scenes; if the hidden test is similar, the
held-out and height-map test sets bracket it.

| Collection | Source |
|---|---|
| SimuScan (ORNL) | https://zenodo.org/records/17037230 |
| afMLevel (Heath AFM Lab) | https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data |
| AFMDB (PSDI), DNA scans | https://data-collections.psdi.ac.uk/communities/afmdb |

### Metrics
- **Latency**, the organizers' primary criterion: the number of lines between the onset and the
  alarm. An alarm before the onset (premature) or no alarm on a damaged scan (missed) counts as the
  rest of the scan.
- **Macro-F1** over the five tip states, the official classification score. A scan without an alarm
  counts as clean.
- **Clean alarms**: clean scans on which an alarm is raised. The organizers ask for at most 5%.

### Scores
| | Held-out test | Independent test | Height-map test | Public validation (not held out) |
|---|---|---|---|---|
| **Latency mean / median (lines)** | **85 / 4** | 92 / 4 | 286 / 223 | 92 / 5 |
| Baseline | 345 / 226 | | 381 / 325 | 283 / 184 |
| **Macro-F1** | **0.866** [0.835, 0.896] | 0.877 [0.847, 0.906] | 0.447 [0.352, 0.533] | 0.880 [0.766, 0.959] |
| Baseline | 0.179 [0.150, 0.207] | | 0.209 | 0.251 |
| **Clean alarms** | **0 / 96** | 0 / 96 | 12 / 28 | 2 / 10 |
| Baseline | 15 / 96 | | 0 / 28 | 1 / 10 |

"Baseline" is the organizers' baseline detector. Brackets are 95% intervals from bootstrap
resampling of the base surfaces (the simulated sample surfaces; several scans can share one). The
height-map test set is too small to report per collection. Split by kind of surface
(`final_look/height_maps_by_kind.json`), the 72 scans of measured maps give a macro-F1 of 0.48 and 4
clean alarms out of 13, and the 58 scans of synthetic maps 0.36 and 8 out of 15.

- **Seed spread.** The streaming model was trained with three seeds. The submitted one, seed 0, was
  the only one trained before the freeze and is the best of the three on the selection set (macro-F1
  0.867, 0.834, 0.810). All three keep 0 clean alarms on the selection and independent test sets.
- **Tip radius.** RMSE of the radius on blunting and fracture scans from the onset (the organizers'
  `radius_rmse`), mean / median: 7.6 / 4.6 nm on the held-out test set and 7.7 / 5.1 nm on the
  public validation set, against 12.1 / 9.6 nm for the baseline on the public validation set. A
  constant radius of 21.8 nm (the median of the public training scans) gives 8.4 / 8.6 nm on the
  held-out test set. The estimate beats this constant on blunting (4.1 against 8.4 nm) but not on
  fracture (11.0 against 8.4 nm), so its mean gain on the held-out test set, 0.8 nm [−0.1, 1.8], is
  not significant; the median gain of 4 to 5 nm is.
- **Surface.** On the 384 damaged scans of the held-out test set, the surface RMSE is 2.69 nm
  against 3.62 nm for the baseline (difference −0.93 nm [−1.14, −0.73], lower on 290 scans). On 120
  damaged scans of 30 published height maps (afMLevel, SimuScan, AFMDB) imaged by the organizers'
  simulator, it is 0.80 nm against 1.04 nm (−0.24 [−0.52, −0.06]). Gratings keep the largest error.
  The fitted tip shapes assume the simulator's tips, so `CARTER_TIP_SHAPE=0` turns them off for
  experimental scans.

### Limitations
- **Clean scans of height maps.** On clean scans of height maps the damage probability drifts upward
  and crosses the threshold on 12 of the 28 clean scans of the height-map test set (4 of 13 measured,
  8 of 15 synthetic). The models were trained mostly on analytic and composite scenes: only 15 of the
  120 damaged public training scans are built on height maps (8 afMLevel, 7 SimuScan). One partial
  cause is tip shadowing: a feature taller than any before, appearing late in the scan, reveals tip
  flanks that earlier lines never probed, which looks like a tip change.
- **Missed double tips.** Most damaged scans the detector misses are double tips whose second image
  is faint or overlaps its own feature, although it is above the noise.
- **Simulated scans only.** All scores come from scans made by the organizers' simulator; the
  detector was not tested on experimental scans with a known tip state.

## Training on real height maps
A follow-up experiment, run after the hidden-test predictions were submitted and not part of the
submitted system, fine-tuned both models on simulated scans of about 1,100 published height maps
from the afMLevel, AFMDB and SimuScan collections
([docs/real_data_adaptation.md](docs/real_data_adaptation.md)). It was evaluated on 266 other maps,
each simulated once with a clean and once with a damaged tip. The fine-tuned classifier names the
damage correctly more often on these maps (accuracy on afMLevel maps: 0.54 to 0.82, paired gain
+0.28 [+0.18, +0.38]) with no loss on the independent test set (−0.008 [−0.025, +0.008]). The
fine-tuned streaming model cuts clean alarms from 141 to 8 of the 266 clean scans, but detects
damage on time on 63 scans instead of 109. It failed acceptance criteria fixed before the
experiment, among them those on the selection set. Neither improves the public validation macro-F1
(0.861 and 0.877 against 0.880).

## Installation
Python 3.12 and [uv](https://docs.astral.sh/uv/):
```bash
uv sync --extra dev          # add --extra real for the height map readers
source .venv/bin/activate
```
This installs the Python package `carter` and its command of the same name. The organizers'
challenge 3.10 package (simulator, evaluation code and public scans) is distributed to participants
and not included here. Unpack it into `data/raw/c310`, so that `data/raw/c310/code` holds its
`simulator` and `evaluation` folders (`configs/data.yaml`).

## Quick check
The submitted weights are in `checkpoints/`. These commands convert the public scans from the
organizers' container format, predict the public validation set and score it with the submitted
threshold; the prediction takes about 10 s on a CPU:
```bash
carter decode
carter predict public_val --out outputs/check
carter score public_val --predictions outputs/check --tau 0.9365905268705114
```
Expected: macro-F1 0.880, latency mean / median 91.7 / 5 lines, 2 clean alarms out of 10.

## Reproduction
```bash
carter simulate train_v1 d1 train_v2 train_v3    # simulated training sets, from their seeds
carter simulate c1 d2b d3                        # c1: simulated clean scans for false-alarm checks
carter audit                                     # no base surface shared with training
carter train stream --config configs/stream.yaml --out outputs/stream --seed 0
carter train classifier --config configs/classifier.yaml --out outputs/classifier_s0 --seed 0
carter train classifier --config configs/classifier.yaml --out outputs/classifier_s1 --seed 1
carter predict public_tau_train public_val d2b d3 release_test --out outputs/predictions
carter score public_val d2b d3 release_test --predictions outputs/predictions
```
`public_tau_train` holds the 30 clean public training scans; without `--tau`, `score` sets the
threshold from them and the 10 clean validation scans. `predict` uses the weights named in
`configs/submission.yaml`; pass `--submission` for another system and a new `--out` folder for each
system. On Kaggle (4 CPUs, two T4 GPUs), simulating `train_v1` and `d1` takes about 50 minutes and
training the streaming model about 50 minutes; each classifier takes a few hours.
`scripts/radius_rmse.py`, `scripts/surface_final.py` and `scripts/tau_check.py` compute the radius,
surface and threshold results.

The independent test set and its training counterpart (`release_train`) are listed in
`manifests/release_gen.json`, a manifest of 6,475 generated scans. A missing image is regenerated
from its manifest entry when read; `carter rebuild release_train` writes them once for training.
Every set in `configs/data.yaml` has a role (train, calib, tau, select, final, report), and `carter
audit` checks that no base surface is shared across roles.

## Hidden-test submission
`results/hidden_test/predictions.csv` holds the predictions submitted for the hidden test. They were
produced once, on Dec 16 at 17:05 CET, after the freeze, by the organizers' unmodified submission
script `blind_submit.py`; `results/hidden_test/run_log.txt` records the hashes of the organizers'
package, the scripts, the weights and the CSV. To run it again:
```bash
CARTER_CONFIG=configs/submission.yaml PYTHONPATH=data/raw/c310/code \
python data/raw/c310/code/evaluation/blind_submit.py \
    --detector carter.detectors.monitor:CarterDetector \
    --manifest <blind test>/manifest.json --scans <blind test> \
    --out predictions.csv --tau 0.9365905268705114
```
The threshold in `configs/submission.yaml` comes from the detector run through the organizers'
harness. The scores in `results/` use the same rule applied to the batch predictions of `carter
predict`, which gives 0.9365285634994508. Both give the same macro-F1, median latency and clean
alarms on the public validation, selection, held-out and independent test sets
(`results/scores/tau_check.json`).

## Repository
| Path | Content |
|---|---|
| `src/carter/data` | scan records and named sets, labels, causal preprocessing, augmentation, simulation, height map readers |
| `src/carter/models` | streaming model, whole-scan classifier, losses |
| `src/carter/detectors` | `CarterDetector`, and `StreamDetector` (stage 1 alone), for the organizers' harness; levelling, surface and tip-shape steps |
| `src/carter/training` | training and fine-tuning of the two models |
| `src/carter/evaluation` | batch predictions, official scoring, height-map evaluation |
| `src/carter/cli.py` | the `carter` command |
| `configs/` | sets, training recipes, the submitted system and the follow-up systems |
| `checkpoints/` | submitted weights; streaming seeds 1 and 2 for the seed spread; `real_data/` holds those of the follow-up experiment |
| `results/` | the files behind every number in this README and in `docs/` |
| `tests/` | `pytest`; `test_submitted_system.py` checks that the detector reproduces the submitted outputs bit for bit on a public validation scan |

| Results file | Content |
|---|---|
| `final_look/submitted_system.json` | held-out and height-map test sets, opened once after the freeze |
| `final_look/latency_comparison.md` | latency of the submitted system, of a GLR-CUSUM detector, of the organizers' baseline and of never raising an alarm |
| `final_look/organizers_baseline.json` | the organizers' baseline on the held-out and height-map test sets |
| `final_look/height_maps_by_kind.json` | both detectors on the height-map test set, split into measured and synthetic maps |
| `scores/stream_seed0.json`, `stream_seed0_release_test.json` | public validation, selection and independent test sets |
| `scores/stream_seed1.json`, `stream_seed2.json` | seed spread |
| `scores/surface_final.json` | surface on the held-out test set and the real height maps |
| `scores/radius_rmse.json`, `tau_check.json` | radius and threshold results |
| `scores/surface_rmse.json` | surface on the development scans |
| `scores/organizers_baseline_public_val.json` | the organizers' baseline on the public validation set |
| `real_data/` | the follow-up experiment |

The `final_look` files were produced by the team's first code, written during the first two days and
later rewritten into this package. From the shipped checkpoints, `carter predict` and `carter score`
reproduce the public validation, selection, held-out and independent test columns exactly. The
submitted weights were trained by that first code with the same recipes. The package was called
`tipmonitor` until the code was final, and the files in `results/` keep that name (for example
`tipmonitor.detectors.monitor:TipMonitor` in the hidden-test run log).

## AI assistance
Claude Code was used as an AI-assisted programming tool during the development of the project. Its assistance included code implementation, debugging, refactoring, and motion graphics. Its contributions were restricted to technical and editorial assistance under human supervision. All AI-generated code was reviewed, tested and validated by the authors. The authors retain full responsibility for the research objectives, methodological decisions, and final conclusions.

## Licence
MIT, see [LICENSE](LICENSE). The organizers' challenge package is not included. The height map
collections are under CC BY 4.0.
