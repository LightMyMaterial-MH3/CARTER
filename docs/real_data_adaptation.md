# Training on real height maps

This experiment is not part of the submitted system (`configs/submission.yaml`), which is unchanged.
This document describes a follow-up experiment run on Dec 17, after the hidden-test predictions were
frozen: the same two models, trained further on scans of real AFM height maps.

## Question
The submitted system was trained on analytic and composite scenes only. On clean scans of real
height maps it alarms often (12 of 28 on ext_final), and its classifier names the damage much less
reliably there than on analytic scenes. The experiment asked, for each model separately and then
together:

- **Stream detector:** does training on many real maps from several sources reduce false and
  premature alarms on held-out real maps, without losing analytic performance?
- **Whole-scan classifier:** does the same data make it name the damage correctly on real maps,
  without losing analytic accuracy?

## Answer
Measured once on locked panels, after the systems were frozen (`results/real_data/FREEZE.json`), at
each system's official threshold:

- **The classifier improves where it was trained and costs almost nothing elsewhere.** With every
  damaged scan counted, its damage-type accuracy on held-out afMLevel maps rises from 0.54 to 0.82
  (paired gain +0.28, 95% interval +0.18 to +0.38) and on the held-out Pyne Lab study from 0.58 to
  0.88. A control fine-tuned on the original data alone gained nothing. On `release_test` the change
  is −0.008 (interval −0.025 to +0.008). It does not improve on scans rendered by another pipeline
  (`locked_real_102`: +0.08, interval −0.03 to +0.18), nor on public val.
- **The detector trades detections for silence.** On 266 clean and damaged twins of held-out real
  maps, clean alarms fall from 141 to 8 and premature alarms from 74 to 4, but on-time detections
  fall from 109 to 63. It failed the gates fixed before the experiment, on d2b and on two real
  sources.
- **Neither beats the submitted system on public val** (0.861 and 0.877 against 0.880).

## Code
| Path | Contents |
|---|---|
| `carter/data/external.py` | Real maps as base surfaces: SimuScan PNG, afMLevel TIFF and AFMDB `.spm` readers, levelling and resampling |
| `carter/data/real_maps.py` | Inventory of the map files, near-duplicate groups, per-source panels and nested training subsets |
| `carter/data/simulation.py` | The `external` plan, with clean and damaged twins of each map; the `late_start` option |
| `carter/training/` | Fine-tuning for both models: `init_checkpoint`, weighted draws (`weights` per set, or a `mix` with fixed shares), and for the classifier draws per epoch and epoch checkpoints |
| `carter/evaluation/real_data.py` | Per-source thresholds, peak AUROC, twin win rate, classifier accuracy with every damaged scan counted, paired intervals by map |
| `carter split-real`, `compare`, `describe` | Build the map lists; compare two prediction folders; print a checkpoint's training record |
| `configs/experiments/real_data/` | The recipes (`stream_*`, `classifier_*`) and the two systems (`system_full.yaml`, `system_classifier.yaml`) |
| `checkpoints/real_data/` | The eight frozen checkpoints; their hashes are checked by `tests/test_real_data_system.py` |
| `results/real_data/` | The freeze record, the protocol, data sources, split hashes, the official audit and the evaluation files behind every number here |

## Data
| Source | Licence | Maps used | Notes |
|---|---|---|---|
| afMLevel (`Heath-AFM-Lab/afMLevel-data`), levelled heights | CC BY 4.0 | 955 training maps from labs other than Pyne Lab; Pyne Lab held out | Contributors from the dataset's source tables |
| AFMDB (PSDI), Bruker `.spm` | CC BY 4.0 | 67 files in 6 records | One group per record, so very few independent groups |
| SimuScan-AFMtools, GitHub COCO geometric images | CC BY 4.0 | 80 unique images in about 10 groups | The Zenodo archive (record 17037230) was blocked (HTTP 403) and not used |

- Maps were grouped before anything else (thumbnail correlation above 0.85 with mirrors, consecutive
  movie frames above 0.65, AFMDB records), and whole groups were dropped when they held a map behind
  a public, ext_final or locked scan.
- Each source got development, selection and locked panels of clean and damaged twins of the same
  map; the rest was training data. The campaign's split hashes are in
  `results/real_data/split_manifests.json`.
- **SimuScan bacteria and DNA scenes, behind both public val false alarms, were never in training.**

## Systems
| Config | Stream models | Classifiers | Official threshold |
|---|---|---|---|
| `configs/submission.yaml` (submitted) | `stream_seed0` | `classifier_seed{0,1}` | 0.9365905268705114 |
| `system_classifier.yaml` | `stream_seed0` | K3a and K4, seeds 0 and 1 | the same: the classifier never changes the alarms |
| `system_full.yaml` | S1 seeds 0 and 1, S2, S4 | K3a and K4, seeds 0 and 1 | 0.9068308800895699 |

- **S1:** the submitted stream model fine-tuned for 800 steps (learning rate 1e-4) on replay,
  late-object scenes and afMLevel twins, about 30% real. **S2:** S1 with AFMDB and SimuScan added.
  **S4:** the S2 data from scratch, 4,000 steps, learning rate 3e-4.
- **K3a:** each submitted classifier fine-tuned for 4 epochs of 3,000 scans (learning rate 1.5e-4)
  on replay, late-object and real-map scans, about 30% real. **K4:** about 38% real, learning rate
  2e-4, kept after epoch 3 of 5.
- The four streams and the four classifiers are averaged as the detector already does (mean logits).
  The full system's threshold comes from the organizers' `score.py calibrate` through the harness;
  the batch path gave 0.9068284023897921.
- The recipe files for S1, S2, S4 and K3a repeat the arguments stored in their checkpoints
  (`results/real_data/checkpoint_args.json`, also printed by `carter describe`). K4's epoch
  checkpoints store none: its learning rate, epochs and real share come from the run name and the
  report, and its weights are K3a's scaled to that share.
- The sets in `configs/data.yaml` carry the campaign's names, and the hash of each set the campaign
  trained on is stored in the checkpoints. Rebuilding them here (`split-real`, then `simulate`)
  follows the same rules but gives other scans and other hashes; the campaign's own map lists and
  scans are on the training machine. The `late_train` recipe is the one from
  `analysis/false-alarms`; the campaign built its 600 late-object scans with its own script.

## Results
### Locked panels, official thresholds
Twins: every map has one clean and one damaged scan. "Real maps" pools the held-out afMLevel, Pyne
Lab, SimuScan and `locked_real_102` panels (266 maps); AFMDB has 5 maps in one group and is reported
separately.

| | Submitted | Submitted stream, new classifier | Full system |
|---|---|---|---|
| Real maps: clean alarms | 141 / 266 | 141 / 266 | 8 / 266 |
| Real maps: on time / premature / missed | 109 / 74 / 83 | 109 / 74 / 83 | 63 / 4 / 199 |
| afMLevel (100 maps): macro-F1 | 0.310 | 0.482 | 0.371 |
| Pyne Lab (40 maps): macro-F1 | 0.417 | 0.587 | 0.481 |
| SimuScan (24 maps): macro-F1 | 0.349 | 0.577 | 0.395 |
| `locked_real_102`: macro-F1 | 0.315 | 0.353 | 0.330 |
| `locked_extra_real_val`: macro-F1, clean alarms | 0.711, 9 / 40 | 0.710, 9 / 40 | 0.722, 1 / 40 |
| Late objects (`late_locked_stress`): macro-F1, clean alarms | 0.633, 12 / 96 | 0.740, 12 / 96 | 0.779, 0 / 96 |
| `release_test` (analytic): macro-F1 | 0.877 | 0.870 | 0.868 |
| `release_test`: on time / premature / missed | 343 / 2 / 39 | 343 / 2 / 39 | 342 / 0 / 42 |

### Classifier alone, every damaged scan counted
| Locked panel | Submitted classifiers | New classifiers | Paired gain [95% interval] |
|---|---|---|---|
| afMLevel | 0.54 | 0.82 | +0.28 [+0.18, +0.38] |
| Pyne Lab | 0.58 | 0.88 | +0.30 [+0.15, +0.45] |
| SimuScan | 0.50 | 0.83 | +0.33 (3 groups) |
| `locked_real_102` | 0.38 | 0.46 | +0.08 [−0.03, +0.18] |
| `locked_extra_real_val` | 0.81 | 0.82 | +0.01 [−0.04, +0.06] |
| Late objects | 0.75 | 0.96 | +0.21 [+0.10, +0.33] |
| `release_test` | 0.94 | 0.93 | −0.008 [−0.025, +0.008] |

Radius RMSE (blunting and fracture) on `release_test` goes from 6.72 to 7.15 nm.

### Development sets (used for selection)
| | Submitted | Submitted stream, new classifier | Full system |
|---|---|---|---|
| Public val: macro-F1 | 0.880 | 0.877 | 0.861 |
| Public val: clean alarms; on time / premature / missed | 2 / 10; 36 / 2 / 2 | 2 / 10; 36 / 2 / 2 | 2 / 10; 35 / 1 / 4 |
| Public val: mean / median delay (lines) | 91.7 / 5 | 91.7 / 5 | 108.4 / 8.5 |
| d2b: macro-F1 [paired difference] | 0.867 | 0.860 [−0.016, +0.001] | 0.847 [−0.032, −0.008] |
| d2b: mean delay (lines) | 89.0 | 89.0 | 98.9 |

All three systems alarm on 2 of the 10 clean public val scans; the official calibration lets two of
the 40 public clean scans alarm by construction.

### More maps barely help a fine-tune
Peak AUROC on the afMLevel selection panel: submitted 0.579; S1 with 145, 300, 600 and 955 maps
0.643, 0.640, 0.651, 0.659. Trained from scratch on the same data, 0.719, but d2b macro-F1 falls to
0.715.

### Gates fixed before the experiment (`results/real_data/protocol.md`)
- Classifier (K3a + K4): passed all six.
- Full detector: failed on d2b (macro-F1 and mean delay), on afMLevel clean alarms at that source's
  threshold, on the Pyne Lab AUROC interval and on AFMDB.

## Limitations
- The full stream ensemble was chosen after looking at the selection panels; the locked panels
  confirm the direction, not the exact size.
- The real-map scans were rendered by one pipeline. The weaker result on `locked_real_102`, built by
  another, suggests part of the classifier's gain is specific to it.
- AFMDB and SimuScan have few independent groups; their intervals are wide or not computed.
- The lists of maps per panel were made on the training machine and are not in this repository;
  their hashes are. `carter split-real` rebuilds lists with the same rules from the downloaded
  files, but not necessarily the same lists, and K4's recipe is reconstructed.

## Reproduce
```bash
# 1. the frozen checkpoints, checked by hash, and one replayed public val scan
pytest tests/test_real_data_system.py

# 2. predictions of each system, then a paired comparison with the submitted system
carter predict public_tau_train public_val d2b release_test --out outputs/pred_submitted
carter predict public_tau_train public_val d2b release_test --out outputs/pred_full \
    --submission configs/experiments/real_data/system_full.yaml
carter compare public_val d2b release_test \
    --candidate outputs/pred_full --reference outputs/pred_submitted

# 3. the hidden-test command, if the team ever chooses this system (not run)
CARTER_CONFIG=configs/experiments/real_data/system_full.yaml PYTHONPATH=data/raw/c310/code \
python data/raw/c310/code/evaluation/blind_submit.py \
    --detector carter.detectors.monitor:CarterDetector \
    --manifest <blind test>/manifest.json --scans <blind test> \
    --out predictions.csv --tau 0.9068308800895699

# Training from scratch: maps in data/real (see configs/data.yaml, real_maps), then
carter split-real
carter simulate late_train real2_s1_all real2_train_afmdb real2_train_simu_gh \
    real2_dev_cal_other real2_select_other   # and the other panels
carter train stream --config configs/experiments/real_data/stream_s1_all.yaml \
    --out outputs/s1_all --seed 0
carter train classifier --config configs/experiments/real_data/classifier_k3a.yaml \
    --out outputs/k3a_s0 --seed 0
```
`compare` sets each system's threshold from its batch predictions on the 40 public clean scans
unless `--tau-candidate` and `--tau-reference` are given; for the exact official values pass those
of the configs. `--calibration real2_select_other=real2_dev_cal_other` adds the per-source threshold
for a real-map panel.

## Provenance
The experiment ran on Dec 17 (campaign `20261217T084300Z_real_data`: an RTX 4080, two Kaggle T4s and
Colab), run by an AI agent under the team's supervision, with its own scripts. That code was then
ported into this package; the frozen checkpoints and result files are the campaign's own. The
external-map reader, the late-object plan and the fine-tuning hooks of the stream trainer come from
an earlier real-map experiment by the team.
