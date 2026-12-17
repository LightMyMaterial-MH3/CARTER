# Campaign Protocol — `20261217T084300Z_real_data`

## 1. Research Questions
1. **Detector (Stream Model):** Does training TipMonitor's stream model on many more real height maps from varied sources (`afMLevel`, `SimuScan`, `AFMDB`) reduce false and premature alarms on held-out real maps without losing analytic performance?
2. **Classifier (Whole-Scan Model):** Does training TipMonitor's whole-scan classifier on the same real-map data make it classify tip degradation type and effective radius accurately on real maps without losing analytic accuracy?
3. **Combination (2x2):** Evaluate old vs new stream detector crossed with frozen vs real-trained classifier on every select panel, `d2b`, and `public_val`.

## 2. Reference Baselines
- **A0:** `stream_seed0.pt` + frozen `classifier_seed0.pt` & `classifier_seed1.pt`.
- **P0:** 3-seed mean of previous campaign's best external detector `A6_ext_real8_sm05_800_s{0,1,2}/final.pt` (`D1_A6_ext_real8_sm05_3seed_final`).
- **K0:** Frozen `classifier_seed0.pt` & `classifier_seed1.pt` outputs cached per scan.

## 3. Data Hygiene & Splitting Rules
- Split strictly by **parent map** and **near-duplicate family** (`64x64` thumbnail correlation `> 0.85` including horizontal/vertical flips, neighbouring IDs, same-date AFMDB scans) BEFORE rendering/cropping/twins/augmentation.
- Exclude every map matching: public `train` (150), public `val` (50), `ext_final_ids.txt`, `real_maps_select.txt`, `real_maps_test.txt`, `locked_real_102`, `locked_extra_real_val`, `late_locked_stress`, `release_test`.
- Keep all 40 public clean scans (`public_tau_train` 30 + `public_tau_val` 10) exclusively for official calibration & reporting.
- Reserve per-source evaluation panels FIRST (`dev_cal` >= 60 clean maps, `select` >= 100 clean+damaged twins, `locked` >= 100 clean+damaged twins), shrinking `dev_cal` first then training if a source is small.

## 4. Pre-Registered Gates
### Detector Gate (vs `A0`)
1. On **each real-source select panel**: 95% lower bound of paired peak-score AUROC gain (`cand - A0`, parent-map bootstrap) `> 0`, AND at each model's own per-source `dev_cal` 5% threshold, no more clean alarms (`<=`) and no fewer valid alarms (`>=`) than `A0`.
2. On **`d2b` at the official threshold** (`calibrate_threshold` on 30+10 public clean scans at 0.05):
   - `macro_f1 >= A0 - 0.01` with 95% LB `> -0.02`;
   - clean alarms `<= 1%` (`<= 1/192` or `<= 2/192`) on `d2b` and `<= 2%` (`<= 7/384`) on `c1`;
   - median latency `<= A0 + 2` lines, and 95% UB of mean penalized latency difference `<= +5` lines.
3. On **`public_val`** at official threshold: `macro_f1 >= A0 - 0.02`.

### Classifier Gate (vs `K0`)
1. On **each real-source select panel**: 95% lower bound of paired oracle 4-way type accuracy gain (`cand - K0`, parent-map bootstrap) `> 0`.
2. On **`d2b`**: oracle type accuracy `>= K0 - 0.01`, and radius RMSE (classes 1 & 2) `<= K0 + 0.5` nm.

## 5. Short List, Freeze, Locked Confirmation & Audit
- By 70% budget (`14:19 UTC`), freeze at most `2` detectors and `2` classifiers plus `A0` and `P0` in `protocol/FREEZE.json` before evaluating any locked set.
- One-pass locked confirmation on new per-source `locked` panels, `locked_real_102`, `locked_extra_real_val`, `late_locked_stress`, and `release_test`.
- Official unmodified `code/evaluation/score.py` audit + `.npz`/`.afmr` parity + team submission bundle (`bundle/`).
