# tipmonitor: catching a damaged AFM tip within a few scan lines

3rd ML/AI for Microscopy Hackathon (Dec 15 to 17, 2026), challenge 3.10: SPM tip degradation detection.
Team: Fedoua, Imade, Maksym, Volodymyr.

## The problem
An AFM image is the sample dilated by the tip. When the tip blunts, fractures, picks up debris or
becomes a double tip partway through a scan, every later line carries tip artifacts, and the
operator usually notices only after the frame. The challenge asks for a causal detector that:

- reads the scan line by line and raises an alarm as soon as the tip has changed;
- names the damage at the end of the frame (clean, blunting, fracture, double tip, debris);
- estimates the tip radius along the scan.

## How it works
The detector, `tipmonitor.detectors.monitor:TipMonitor`, has two stages.

1. **Streaming alarm.** For each new line, a small 2-D CNN embeds the last seven lines of trace
   and retrace. The embedding is compared with the same scan's earlier lines, and a GRU
   accumulates the evidence into a damage probability. The question it answers is "is this still
   the tip that imaged the earlier lines?", so it needs no global normalization and does not look
   ahead.
2. **End-of-frame diagnosis.** When the last line arrives, a whole-scan classifier (two seeds
   averaged) names the damage and estimates the tip radius per line. It never changes the damage
   probability, so the alarm time is that of stage 1.

Both stages read the same causal preprocessing. Each line is levelled by tracking flat substrate
from line to line, and a tilt profile is frozen from the first 32 lines, which are always imaged by
the intact tip. One scan takes about 3 s on one CPU core.

## Results
### Evaluation sets
None of these scans was used for training.

| Set | Scans | What it is | Used for |
|---|---|---|---|
| Public val | 50 (10 clean) | The organizers' public validation scans | Reporting; its 10 clean scans help set the threshold, so not held out |
| d2b | 960 (192 clean) | Our simulated scans, analytic scenes, fresh seeds | Choosing between models |
| d3 | 480 (96 clean) | Our simulated scans, analytic scenes, fresh seeds | Final check, opened once after the system was frozen |
| ext_final | 130 (28 clean) | Simulated scans of real AFM height maps (SimuScan, afMLevel and AFMDB collections), imaged by the organizers' simulator | Final check on real-image scenes, opened once after the freeze |
| `release_test` | 480 (96 clean) | Analytic scans generated independently by a teammate, in the organizers' release format | Independent-seed check |

The hidden test is about 86% analytic scenes and 14% SimuScan and afMLevel scenes, so d3 and
ext_final together bracket it. ext_final was built by the hackathon prototype code, which is not
part of this repository. Its surfaces are real AFM height maps from three public collections, all
CC BY 4.0; the tip, its damage and the noise come from the organizers' simulator:

| Collection | Source | ext_final scans |
|---|---|---|
| SimuScan (ORNL), `SyntheticAFM Datasets.zip` | https://zenodo.org/records/17037230 | 85 |
| afMLevel (Heath AFM Lab), test images | https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data | 30 |
| AFMDB (PSDI), DNA scans in Bruker `.spm` format | https://data-collections.psdi.ac.uk/communities/afmdb | 15 |

### Metrics
- **Latency,** the organizers' primary criterion: lines between the true onset and the alarm. A
  missed or premature alarm counts as the rest of the scan.
- **L_mix:** the mean latency over damaged scans, weighted like the hidden test: 0.86 on d3
  (analytic scenes) and 0.07 each on the SimuScan and afMLevel scans of ext_final.
- **Macro-F1:** the official score, the F1 averaged over the five classes. A scan with no alarm
  counts as clean.
- **Clean alarms:** clean scans on which the detector raises an alarm. The organizers ask for at
  most 5%.
- **Threshold:** for every row, the organizers' `calibrate_threshold` on the 40 public clean scans.
  Brackets are 95% intervals from resampling base surfaces.

### Scores
d3 is the headline: it is held out and was opened once, after the freeze. Its stored predictions
were later re-scored for the tip radius and the threshold check below; nothing was chosen on them. Public val is not held
out: its 10 clean scans are among the 40 that set the threshold, and earlier design choices were
looked at on it.

| | d3 | `release_test` | ext_final | Public val (not held out) |
|---|---|---|---|---|
| **Latency mean / median (lines)** | **85 / 4** | 92 / 4 | 286 / 223 | 92 / 5 |
| Baseline | 345 / 226 | | 381 / 325 | 283 / 184 |
| **Macro-F1** | **0.866** [0.835, 0.896] | 0.877 [0.847, 0.906] | 0.447 [0.352, 0.533] | 0.880 [0.766, 0.959] |
| Baseline | 0.179 [0.150, 0.207] | | 0.209 | 0.251 |
| **Clean alarms** | **0 / 96** | 0 / 96 | 12 / 28 | 2 / 10 |
| Baseline | 15 / 96 | | 0 / 28 | 1 / 10 |

"Baseline" is the organizers' baseline detector.

- **Latency.** The median alarm on d3 comes 4 lines after onset; the baseline's comes after 226.
  L_mix is 117 lines, against 354 for the baseline (difference 237 lines [212, 262]) and 534 for
  never raising an alarm.
- **Seed spread.** The stream model was trained with three seeds. The submitted one, seed 0, was
  the only one trained before the freeze, and it scored best of the three on d2b (0.867, 0.834,
  0.810) and on `release_test` (0.877, 0.836, 0.809). Seeds 1 and 2 are also slower: median
  latency 6 to 7 lines and mean 108 to 139, against 4 to 5 and 89 to 92 for seed 0. A retrained
  model should expect a macro-F1 of about 0.84 and a median latency of about 6 lines. Seeds 1 and
  2 were not scored on d3. Every seed keeps 0 clean alarms on d2b and
  `release_test`.
- **Tip radius RMSE** (blunting and fracture scans, from the onset, the organizers' `radius_rmse`):
  7.6 / 4.6 nm (mean / median) on d3 and 7.7 / 5.1 nm on public val, against 12.1 / 9.6 nm for
  the baseline on public val. The fair reference is a constant 21.8 nm (the median radius of the
  public train scans): 8.4 / 8.6 nm on d3 and 9.7 / 10.1 nm on public val. The radius head beats it
  clearly on blunting (d3 4.1 against 8.4 nm in the mean) but not on fracture (11.0 against 8.4),
  so its mean gain is not significant on d3 (0.8 nm [-0.1, 1.8]) or public val; the median gain,
  4 to 5 nm, holds. The d3 values come from a batch replica of the submitted path, which agrees
  with it to 0.05 nm on public val. The hidden-test CSV has no radius column.
- **`release_test` shares the simulator with our own sets.** It shows that the scores do not depend
  on our particular seeds and code. It does not show transfer to new kinds of scenes; ext_final does.
- **ext_final per source is anecdotal.** It has 28 clean scans in all, and its AFMDB share has 15
  scans and no clean one. Only the overall row is a result.

### Limitations
- **False alarms on real height maps.** On clean scans of real height maps the alarm probability
  drifts upward and crosses the threshold on 12 of 28 in ext_final. These maps likely look slightly
  damaged to a model trained on analytic scenes only, and in a controlled test objects that first
  appear late in a clean scan raised the alarm on 11 of 48 scans (`docs/false_alarms.md`, branch
  `analysis/false-alarms`).
- **Missed double tips.** Most missed double tips, with a faint ghost or a ghost that overlaps its
  own feature, print above the noise, so they are judged model failures rather than invisible
  damage; catching them would add up to 0.068 macro-F1 on d2b (`docs/missed_detections.md`, branch
  `analysis/missed-detections`).

## Data
Every set is declared in `configs/data.yaml` with a role (train, calib, tau, select, final, report).
Two manifest formats are read natively and give the same records:

- **The organizers' release format**, used by the public scans and by the release_gen sets
  (`sample_category`, `sample_source`, `file`). A missing analytic image is rebuilt from its
  manifest entry when it is read, so a set can be evaluated without downloading it;
  `tipmonitor rebuild <set>` writes the images once for training.
- **This package's simulation format** (`tipmonitor simulate`), which adds composite scenes and
  surface transforms.

Base surfaces get the same group id in both formats, so `tipmonitor audit` checks leakage across
sources. The release_gen data (6,475 independent-seed analytic scans, generated by Volodymyr in
the organizers' release format) is split into a pinned test share (`release_test`, 480 scans,
`configs/splits/release_test_ids.txt`) and a training share (`release_train`, 1,440 scans) with
no surface in common. Its image files are bit-identical to the rebuilt ones (checked on six files).

## Install
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # installs torch from PyPI; use the CUDA index if you train
pre-commit install
```
Place the organizers' challenge package so that `data/raw/c310/code` holds their `simulator` and
`evaluation` folders (see `configs/data.yaml`). It is not redistributed here.

## Reproduce
```bash
tipmonitor decode                                    # public train and val containers to npz
tipmonitor simulate train_v1 d1 train_v2 train_v3    # training sets, replayed from their seeds
tipmonitor simulate c1 d2b d3                        # evaluation sets
tipmonitor rebuild release_train                     # optional extra training scans, from their manifest
tipmonitor audit                                     # no base surface shared with training
tipmonitor train stream --config configs/stream.yaml --out outputs/stream --seed 0
tipmonitor train classifier --config configs/classifier.yaml --out outputs/classifier_s0 --seed 0
tipmonitor train classifier --config configs/classifier.yaml --out outputs/classifier_s1 --seed 1
tipmonitor predict public_tau_train public_val d2b d3 release_test --out outputs/predictions
tipmonitor score public_val d2b d3 release_test --predictions outputs/predictions
```
Training used a Kaggle 2x T4. The stream model trains in about 80 minutes and each classifier in
a few hours. Inference runs on CPU.

Use a fresh `--out` directory for each set of weights or changed input manifest. Batch predictions
live under `by_origin/<encoded origin>/<scan_id>.npz`, so two datasets can reuse a scan ID.
Pass the same output root to `score`. Repeating `predict` resumes completed files and checks the
checkpoint hashes in `checkpoints.json`. Older flat prediction folders remain readable for scoring.

## Checkpoints
The submitted system's weights are in `checkpoints/`, so a fresh clone runs it without training:

| File | sha256 |
|---|---|
| `stream_seed0.pt` | `ec3e8e745a86737801b056606f2b7cf2708628dc73461fd417eda8a27a7393f0` |
| `classifier_seed0.pt` | `2035c664eb64c8ae8151116f055e32ec9160c7be4a4f3ba0922eb6795fed7cc2` |
| `classifier_seed1.pt` | `26b10fb08027e6d1054252f451e276a4c5b9870bef90c4cd9c1dec7485aac45a` |

## Hidden test predictions
`results/hidden_test/predictions.csv` is our submission for the organizers' 50 blinded scans
(sha256 `b49bdad677af01be7a3231c576eec7d9964057041273b50437ac2820f7d670fb`). It was produced
once, on Dec 16 at 17:05 CET, after the system was frozen, by the organizers' `blind_submit.py`,
unmodified, with the checkpoints above and the threshold in `configs/submission.yaml`.
`results/hidden_test/run_log.txt` records the hashes of the blind package, of the organizers'
scripts, of each checkpoint and of the CSV. 39 of the 50 scans are flagged degraded.

## Results files
Every number in the Results section comes from a file in `results/`:

| File | Contents |
|---|---|
| `scores/stream_seed0.json` | Public val and d2b, the submitted system |
| `scores/stream_seed0_release_test.json` | `release_test`, the submitted system (the set was called `volodymyr_eval` when this file was written) |
| `scores/stream_seed1.json`, `scores/stream_seed2.json` | Seed spread: the same system with stream seeds 1 and 2, each with its own threshold |
| `scores/radius_rmse.json` | Tip radius RMSE on public val, d2b and d3, with the baseline and constant references (`scripts/radius_rmse.py`) |
| `scores/organizers_baseline_public_val.json` | The organizers' baseline on public val, run and scored with their `score.py`: macro-F1, latency, clean alarms (its radius is in `radius_rmse.json`) |
| `scores/tau_check.json` | Both thresholds traced to their predictions, and every set scored under each (`scripts/tau_check.py`) |
| `final_look/submitted_system.txt`, `.json` | d3 and ext_final, opened once after the freeze. The per-source rows of ext_final are anecdotal |
| `final_look/with_end_of_frame_check.txt` | The same final look with the end-of-frame check on (ablation, not submitted) |
| `final_look/latency_comparison.md`, `.json` | L_mix: submitted system, GLR v4, organizers' baseline, never alarming |
| `final_look/organizers_baseline.json`, `glr_v4.json` | Macro-F1 and latency of the comparison detectors on the final sets |

The `final_look` files were produced by the pipeline used before this package was written.
`tipmonitor` reproduced its outputs bit for bit on all 50 public val scans when it was written;
`tests/test_submitted_system.py` keeps one of them (`scan_val_042`) as a golden test.

**Which threshold the scores use.** The scores in `results/` use tau = 0.9365285634994508: the
organizers' rule applied to the batch predictions (`tipmonitor predict`) of the 40 public clean
scans. The submission and `configs/submission.yaml` use tau = 0.9365905268705114: the same rule
applied to the submitted detector run through the organizers' harness. The two runs differ by at
most 3.3e-4 in the peaks of the 40 clean scans. On public val, d2b, `release_test` and d3, the
macro-F1, median latency and clean alarm count are the same under either threshold, no mean
latency moves by more than 0.03 lines, and the alarm line of 1 to 3 scans per set moves
(`scores/tau_check.json`). ext_final was not re-scored.

## Submit
The organizers' `blind_submit.py`, unmodified, runs the detector on the hidden test:
```bash
TIPMONITOR_CONFIG=configs/submission.yaml PYTHONPATH=data/raw/c310/code \
python data/raw/c310/code/evaluation/blind_submit.py \
    --detector tipmonitor.detectors.monitor:TipMonitor \
    --manifest <blind test>/manifest.json --scans <blind test> \
    --out predictions.csv --tau 0.9365905268705114
```
Pass the threshold exactly as written in `configs/submission.yaml`.

## Code layout
| Module | Contents |
|---|---|
| `tipmonitor/data` | scan records and named sets, labels, causal preprocessing, augmentation, simulation, datasets |
| `tipmonitor/models` | stream model, whole-scan classifier, losses |
| `tipmonitor/detectors` | harness detectors: `StreamDetector` and the submitted `TipMonitor` |
| `tipmonitor/training` | the two training loops |
| `tipmonitor/evaluation` | batch predictions and official scoring with the organizers' metrics |
| `tipmonitor/cli.py` | the `tipmonitor` command |

`pytest` runs the tests. `tests/test_submitted_system.py` checks that the detector reproduces the
submitted system's outputs bit for bit on a public validation scan.

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md) for the change process and what is frozen.

## Prior work and AI assistance
See [PRIOR_WORK.md](PRIOR_WORK.md).

## Licence
MIT, see [LICENSE](LICENSE). The organizers' simulator and evaluation code are not included.
