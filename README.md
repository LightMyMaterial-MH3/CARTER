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
Every threshold below follows the organizers' rule: `calibrate_threshold` on the 40 public clean
scans. The 480 simulated scans of d3 and the 130 simulated twins of real images in ext_final
were opened once, after the system was frozen.

| | d3 macro-F1 [95% CI] | d3 clean alarms | ext_final macro-F1 | ext_final clean alarms | Public val macro-F1 |
|---|---|---|---|---|---|
| **This system** | **0.866** [0.835, 0.896] | **0 / 96** | 0.447 | 12 / 28 | **0.880** |
| Organizers' baseline | 0.179 [0.150, 0.207] | 15 / 96 | 0.209 | 0 / 28 | 0.251 |

- **Median alarm delay on d3: 4 lines.** The baseline's is 226.
- **Tip radius RMSE on public val:** 7.7 / 5.2 nm (mean / median), against 12.1 / 9.6 nm for the
  baseline.
- **Main limitation:** scenes built from real images. The models were trained on simulated
  analytic and composite scenes only, and 12 of the 28 clean real-image scans raise an alarm.

## Data
Every set is declared in `configs/data.yaml` with a role (train, calib, tau, select, final, report).
Two manifest formats are read natively and give the same records:

- **The organizers' release format**, used by the public scans and by Volodymyr's generator
  (`sample_category`, `sample_source`, `file`). A missing analytic image is rebuilt from its
  manifest entry when it is read, so a set can be evaluated without downloading it;
  `tipmonitor rebuild <set>` writes the images once for training.
- **This package's simulation format** (`tipmonitor simulate`), which adds composite scenes and
  surface transforms.

Base surfaces get the same group id in both formats, so `tipmonitor audit` checks leakage across
sources. Volodymyr's 6,475 scans are split into a pinned test share (480 scans,
`configs/volodymyr/test_ids.txt`) and a training share (1,440 scans) with no surface in common.
His image files are bit-identical to the rebuilt ones (checked on six files).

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
tipmonitor audit                                     # no base surface shared with training
tipmonitor train stream --config configs/stream.yaml --out outputs/stream --seed 0
tipmonitor train classifier --config configs/classifier.yaml --out outputs/classifier_s0 --seed 0
tipmonitor train classifier --config configs/classifier.yaml --out outputs/classifier_s1 --seed 1
tipmonitor predict public_tau_train public_val d2b volodymyr_test --out outputs/predictions
tipmonitor score public_val d2b volodymyr_test --predictions outputs/predictions
```
Training used a Kaggle 2x T4. The stream model trains in about 80 minutes and each classifier in
a few hours. Inference runs on CPU.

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

## Prior work and AI assistance
See [PRIOR_WORK.md](PRIOR_WORK.md).
