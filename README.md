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
| Public val | 50 (10 clean) | The organizers' public validation scans | Reporting only |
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
- **Macro-F1:** the official score, the F1 averaged over the five classes. A scan with no alarm
  counts as clean.
- **Clean alarms:** clean scans on which the detector raises an alarm. The organizers ask for at
  most 5%.
- **Latency:** lines between the true onset and the alarm. A missed or premature alarm counts as
  the rest of the scan.
- **Threshold:** for every row, the organizers' `calibrate_threshold` on the 40 public clean scans.
  Brackets are 95% intervals from resampling base surfaces.

### Scores
| | Public val | d3 | d3 clean alarms | ext_final | ext_final clean alarms | `release_test` | `release_test` clean alarms |
|---|---|---|---|---|---|---|---|
| **This system** | **0.880** | **0.866** [0.835, 0.896] | **0 / 96** | 0.447 | 12 / 28 | **0.877** [0.847, 0.906] | **0 / 96** |
| Organizers' baseline | 0.251 | 0.179 [0.150, 0.207] | 15 / 96 | 0.209 | 0 / 28 | | |

- **Median alarm delay on d3: 4 lines.** The baseline's is 226.
- **Seed spread.** The stream model was trained with three seeds. The submitted one, seed 0, was
  the only one trained before the freeze, and it scores highest. Over the three seeds, macro-F1 on
  d2b is 0.837 ± 0.029 (0.867, 0.834, 0.810). Every seed keeps 0 clean alarms on d2b and
  `release_test`.
- **Tip radius RMSE on public val:** 7.7 / 5.2 nm (mean / median), against 12.1 / 9.6 nm for the
  baseline.
- **`release_test` shares the simulator with our own sets.** It shows that the scores do not depend
  on our particular seeds and code. It does not show transfer to new kinds of scenes; ext_final does.
- **Main limitation: scenes built from real images.** The models were trained on simulated analytic
  and composite scenes only, and 12 of the 28 clean real-image scans raise an alarm. On public val,
  2 of the 10 clean scans raise an alarm, both on SimuScan scenes.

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
| `scores/stream_seed1.json`, `scores/stream_seed2.json` | Seed spread: the same system with stream seeds 1 and 2 |
| `final_look/submitted_system.txt`, `.json` | d3 and ext_final, opened once after the freeze, with per-source breakdown |
| `final_look/with_end_of_frame_check.txt` | The same final look with the end-of-frame check on (ablation, not submitted) |
| `final_look/latency_comparison.md`, `.json` | Weighted latency L_mix: submitted system, GLR v4, organizers' baseline, do-nothing |
| `final_look/organizers_baseline.json`, `glr_v4.json` | Macro-F1 of the comparison detectors on the final sets |

The `final_look` files were produced by the pipeline used before this package was written.
`tipmonitor` reproduced its outputs bit for bit on all 50 public val scans when it was written;
`tests/test_submitted_system.py` keeps one of them (`scan_val_042`) as a golden test.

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

## Surface reconstruction
`TipMonitor.finalize()` also returns a surface: min(trace, retrace), levelled
(`tipmonitor/detectors/levelling.py`), eroded line by line with the organizers' cone-sphere tip at
TipMonitor's own radius (`tipmonitor/detectors/surface.py`), and, for scans predicted fracture,
double tip (5 nm/px) or debris, eroded from the onset with the simulator tip that best fits the image
(`tipmonitor/detectors/tipshape.py`). On the final set d3 (384 damaged scans, run once) its surface
RMSE is 2.69 nm against 3.62 nm for the organizers' baseline (difference −0.93 nm [−1.14, −0.73],
better on 290) and 4.42 nm for the scorer's default. On real_test (120 damaged scans of 30 real AFM
maps through the simulator) it is 0.80 nm against 1.04 nm (−0.24 [−0.52, −0.06], better on 90). The
largest gain is on debris (5.11 to 3.25 nm on d3); gratings remain the largest error. The tip-shape
step relies on the test tips being simulator tips, so set `TIPMONITOR_TIP_SHAPE=0` on raw real
scans. Tables, limits and timing are in [docs/surface_reconstruction.md](docs/surface_reconstruction.md);
the numbers are in `results/scores/surface_final.json`.

## Code layout
| Module | Contents |
|---|---|
| `tipmonitor/data` | scan records and named sets, labels, causal preprocessing, augmentation, simulation, datasets |
| `tipmonitor/models` | stream model, whole-scan classifier, losses |
| `tipmonitor/detectors` | harness detectors: `StreamDetector` and the submitted `TipMonitor`; `levelling.py`, `surface.py` and `tipshape.py`, the surface reconstruction |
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
