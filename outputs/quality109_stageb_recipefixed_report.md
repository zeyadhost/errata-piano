# Stage B: 109M optimisation-schedule correction

Frozen ASAP test, exactly one primary stochastic decode pass at cfg 1.60, sigma0 1.00, 12 Euler steps, seed offset 0.

| measure | matched floor | Errata-14M | recipefixed109 |
|---|---:|---:|---:|
| mean JSD | 0.0591 | 0.1003 | 0.1070 |
| velocity JSD | 0.0318 | 0.0468 | 0.0500 |
| duration JSD | 0.0400 | 0.1018 | 0.1098 |
| IOI JSD | 0.0332 | 0.0895 | 0.0904 |
| pedal JSD | 0.1313 | 0.1632 | 0.1777 |
| stochastic matched velocity r | 0.6525 | 0.2969 | 0.3217 |
| active depth JSD | 0.1426 | 0.1446 | 0.1601 |
| dwell JSD | 0.2394 | 0.2849 | 0.2779 |
| pedal interval IoU | 0.6744 | 0.6217 | 0.6278 |

## Validation curve

| epoch | train CFM | val CFM | LR end | sec |
|---|---:|---:|---:|---:|
| 1 | 1.39645 | 1.12048 | 0.000140 | 54.6 |
| 2 | 1.01281 | 0.93354 | 0.000280 | 54.8 |
| 3 | 0.88729 | 0.86517 | 0.000420 | 54.9 |
| 4 | 0.82804 | 0.82677 | 0.000560 | 55.0 |
| 5 | 0.80710 | 0.82080 | 0.000700 | 55.7 |
| 6 | 0.78333 | 0.79764 | 0.000840 | 55.7 |
| 7 | 0.77650 | 0.80906 | 0.000980 | 55.4 |
| 8 | 0.75714 | 0.78037 | 0.000817 | 54.9 |
| 9 | 0.71856 | 0.74093 | 0.000349 | 55.0 |
| 10 | 0.67845 | 0.71048 | 0.000100 | 55.3 |

Validation selected epoch 10 at val CFM 0.71048.
GPU hours upper bound: train 0.156, evaluation 0.129, total 0.285.
Checkpoint SHA256 `38775b8f32a33d8f955238dde793da5e75425950c152adbacb71a300a58b7059`.
