# Grid evaluation

| Arm | Seeds | L_mix | analytic (w 0.86) | simuscan (w 0.07) | afmlevel (w 0.07) | Latency @ c1 FAR 7.5% | c1 FAR @ τ_off | Δ L_mix [95% CI] | p (Holm) | Beats ref |
|---|---|---|---|---|---|---|---|---|---|---|
| frozen_nn | 1 | 116.9 | 84.7 | 244.5 | 384.9 | 63.7 | 1.3% | ref |  |  |
| glr_v4 | 1 | 239.6 | 214.2 | 297.4 | 493.7 | 219.8 | 11.2% | +122.7 [+100.2, +146.2] | 0.0004 | no (holm_p<0.05_and_diff<0, matched_far_ci_upper<0, calib_far_diff_upper<=+2.5pp, mix_sensitivity_diff<0) |
| organizers_baseline | 1 | 353.7 | 345.0 | 351.8 | 463.2 | 368.0 | 11.2% | +236.8 [+212.0, +261.5] | 0.0004 | no (holm_p<0.05_and_diff<0, matched_far_ci_upper<0, calib_far_diff_upper<=+2.5pp, mix_sensitivity_diff<0) |
| do_nothing | 1 | 533.6 | 534.3 | 520.2 | 539.5 | 534.3 | 0.0% |  |  |  |

Decision: winner **frozen_nn** (passing: none; 2 comparisons).
