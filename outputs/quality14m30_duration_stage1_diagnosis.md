# Stage 1 duration diagnosis, Errata-14M 30ep

Decode-only diagnosis on the frozen ASAP test primary stochastic decode. Positive duration error means the model is too long. Official duration JSD is the published seconds-histogram metric; note-level decomposition uses tempo-invariant beat-duration ratios.

## A. Bias versus spread

| measure | mean per performance |
| --- | ---: |
| official_duration_jsd | 0.1085 |
| mean_corrected_jsd | 0.0659 |
| mean_spread_corrected_jsd | 0.0651 |
| mean_shift_jsd_delta | 0.0426 |
| spread_after_mean_jsd_delta | 0.0008 |
| residual_shape_jsd | 0.0651 |
| mean_log_ratio_bias_model_minus_human | 0.0297 |
| mean_duration_ratio_bias_exp | 1.0590 |
| model_log_ratio_spread_std | 0.5935 |
| human_log_ratio_spread_std | 0.6583 |
| spread_ratio_model_over_human | 0.9245 |

Ordered decomposition: mean-shift delta + spread-after-mean delta + residual shape JSD = official JSD by construction, but individual deltas can be negative because histogram JSD is not additive.

| piece | official JSD | mean-shift Δ | spread-after-mean Δ | residual JSD | mean bias ratio | model spread | human spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bach/fugue/bwv_862 | 0.3640 | 0.1700 | -0.0234 | 0.2175 | 0.673x | 0.570 | 0.510 |
| bach/prelude/bwv_880 | 0.3461 | 0.1168 | -0.0293 | 0.2585 | 0.794x | 0.480 | 0.374 |
| mozart/piano_sonatas/12-2 | 0.2635 | 0.0671 | 0.0036 | 0.1928 | 0.706x | 0.728 | 0.746 |
| bach/fugue/bwv_875 | 0.2014 | 0.0805 | -0.0057 | 0.1267 | 0.803x | 0.513 | 0.423 |
| bach/fugue/bwv_892 | 0.1920 | 0.0841 | 0.0006 | 0.1074 | 0.832x | 0.438 | 0.454 |
| chopin/sonata_2/2nd | 0.1654 | 0.0883 | 0.0185 | 0.0585 | 1.457x | 0.600 | 0.758 |
| bach/fugue/bwv_893 | 0.1505 | 0.1142 | -0.0352 | 0.0715 | 1.473x | 0.522 | 0.723 |
| chopin/etudes_op_10/7 | 0.1498 | 0.0755 | 0.0010 | 0.0733 | 1.242x | 0.584 | 0.575 |
| beethoven/piano_sonatas/26-2 | 0.1424 | 0.0178 | -0.0041 | 0.1287 | 0.941x | 0.635 | 0.604 |
| schumann/kreisleriana/1 | 0.1420 | 0.0902 | 0.0145 | 0.0373 | 0.739x | 0.573 | 0.867 |
| beethoven/piano_sonatas/4-1 | 0.1235 | 0.0497 | 0.0092 | 0.0646 | 1.211x | 0.561 | 0.710 |
| liszt/transcendental_etudes/5 | 0.1138 | 0.0806 | -0.0036 | 0.0368 | 1.346x | 0.639 | 0.687 |
| beethoven/piano_sonatas/1-1 | 0.1113 | -0.0011 | 0.0765 | 0.0360 | 0.940x | 0.701 | 0.912 |
| scriabin/sonatas/5 | 0.0999 | 0.0504 | 0.0036 | 0.0459 | 1.285x | 0.653 | 0.818 |
| bach/prelude/bwv_888 | 0.0942 | -0.0449 | 0.0188 | 0.1203 | 0.669x | 0.510 | 0.397 |
| beethoven/piano_sonatas/31-1 | 0.0887 | 0.0283 | 0.0025 | 0.0580 | 0.858x | 0.610 | 0.647 |
| bach/fugue/bwv_876 | 0.0745 | 0.0114 | -0.0024 | 0.0655 | 0.922x | 0.607 | 0.665 |
| beethoven/piano_sonatas/26-3 | 0.0737 | 0.0234 | -0.0018 | 0.0521 | 1.076x | 0.698 | 0.691 |
| bach/fugue/bwv_888 | 0.0701 | 0.0474 | 0.0010 | 0.0217 | 0.887x | 0.510 | 0.535 |
| haydn/keyboard_sonatas/48-1 | 0.0657 | 0.0211 | 0.0019 | 0.0426 | 0.894x | 0.638 | 0.669 |
| bach/prelude/bwv_893 | 0.0587 | 0.0167 | 0.0033 | 0.0387 | 0.856x | 0.508 | 0.451 |
| rachmaninoff/preludes_op_23/4 | 0.0537 | -0.0401 | -0.0028 | 0.0967 | 1.323x | 0.641 | 0.917 |
| chopin/etudes_op_25/10 | 0.0432 | 0.0133 | 0.0022 | 0.0278 | 1.089x | 0.552 | 0.601 |
| beethoven/piano_sonatas/5-1 | 0.0377 | 0.0124 | -0.0007 | 0.0260 | 1.015x | 0.568 | 0.668 |
| chopin/scherzos/39 | 0.0246 | 0.0061 | -0.0064 | 0.0249 | 1.047x | 0.600 | 0.674 |
| beethoven/piano_sonatas/21-3 | 0.0236 | 0.0081 | 0.0052 | 0.0103 | 1.080x | 0.619 | 0.710 |

## B. Score-duration quantiles

| bucket | score beats | n | signed log err | abs log err | median ratio error | too-long share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q1 | 0.050–0.250 | 63506 | +0.039 | 0.527 | 1.059x | 0.538 |
| Q2 | 0.250–0.500 | 91022 | +0.046 | 0.573 | 1.032x | 0.520 |
| Q3 | 0.500–1.000 | 67182 | -0.007 | 0.632 | 1.015x | 0.508 |
| Q4 | 1.000–26.000 | 110615 | +0.220 | 0.704 | 1.188x | 0.585 |

## C. Articulation

| model bucket | model share | human share | gap | signed log err | abs log err | allocated JSD share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| overlap | 0.247 | 0.273 | -0.026 | +0.469 | 0.714 | 0.285 |
| abutting | 0.106 | 0.111 | -0.005 | +0.253 | 0.544 | 0.087 |
| detached | 0.648 | 0.616 | +0.032 | -0.174 | 0.605 | 0.628 |

## D. Duration/onset coupling

Pooled Pearson r **0.0174** (Spearman 0.0138); mean per-performance Pearson **0.0037**. Absolute-error correlation is 0.0551. Mean absolute duration error 0.620 log units versus mean absolute onset error 0.153 beats.
