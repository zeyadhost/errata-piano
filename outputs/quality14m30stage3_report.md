# Stage 3: articulation/duration head

Frozen ASAP test, exactly one composed evaluation. The backbone decode is the already fixed Stage 2b primary stochastic decode; the head composition is deterministic.

| measure | matched floor | published Errata-14M 30ep | duration-W1 backbone | + articulation head |
|---|---:|---:|---:|---:|
| mean JSD | 0.0591 | 0.0988 | 0.0942 | 0.0917 |
| velocity JSD | 0.0318 | 0.0435 | 0.0433 | 0.0433 |
| duration JSD | 0.0400 | 0.1085 | 0.0964 | 0.0859 |
| IOI JSD | 0.0332 | 0.0875 | 0.0848 | 0.0848 |
| pedal JSD | 0.1313 | 0.1557 | 0.1524 | 0.1527 |
| stochastic matched velocity r | 0.6525 | 0.3434 | 0.3360 | 0.3360 |
| active depth JSD | 0.1426 | 0.1479 | 0.1461 | 0.1460 |
| dwell JSD | 0.2394 | 0.2676 | 0.2856 | 0.2856 |
| pedal interval IoU | 0.6744 | 0.6281 | 0.6291 | 0.6291 |

## Validation and selection

Backbone-only validation duration JSD 0.06557; validation-selected head epoch 3 at validation duration JSD 0.06224.

| epoch | train loss | class CE | residual MSE | validation duration JSD | validation class acc | mean abs offset | selected |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 1.27183 | 0.90785 | 0.36398 | 0.06749 | 0.4688 | 0.1014 | false |
| 2 | 1.21007 | 0.86607 | 0.34401 | 0.06782 | 0.4836 | 0.1491 | false |
| 3 | 1.18499 | 0.84798 | 0.33701 | 0.06224 | 0.4734 | 0.1726 | true |
| 4 | 1.16772 | 0.83326 | 0.33446 | 0.06652 | 0.4615 | 0.1807 | false |
| 5 | 1.15625 | 0.82262 | 0.33363 | 0.07002 | 0.4389 | 0.1929 | false |
| 6 | 1.14534 | 0.81197 | 0.33337 | 0.06780 | 0.4589 | 0.1862 | false |
| 7 | 1.13659 | 0.80318 | 0.33341 | 0.06254 | 0.4965 | 0.1848 | false |
| 8 | 1.12831 | 0.79498 | 0.33333 | 0.06421 | 0.5078 | 0.1881 | false |
| 9 | 1.12135 | 0.78777 | 0.33358 | 0.06436 | 0.5066 | 0.1861 | false |
| 10 | 1.11361 | 0.78033 | 0.33328 | 0.06349 | 0.5115 | 0.1912 | false |
| 11 | 1.10765 | 0.77438 | 0.33327 | 0.06298 | 0.4871 | 0.1870 | false |
| 12 | 1.10134 | 0.76795 | 0.33339 | 0.06367 | 0.5007 | 0.1888 | false |
| 13 | 1.09508 | 0.76164 | 0.33344 | 0.06310 | 0.4962 | 0.1876 | false |
| 14 | 1.09021 | 0.75697 | 0.33324 | 0.06443 | 0.5150 | 0.1885 | false |
| 15 | 1.08609 | 0.75269 | 0.33340 | 0.06292 | 0.5151 | 0.1852 | false |
| 16 | 1.08211 | 0.74881 | 0.33331 | 0.06364 | 0.5126 | 0.1854 | false |
| 17 | 1.07914 | 0.74573 | 0.33342 | 0.06384 | 0.5167 | 0.1863 | false |
| 18 | 1.07631 | 0.74290 | 0.33341 | 0.06373 | 0.5110 | 0.1877 | false |
| 19 | 1.07523 | 0.74175 | 0.33348 | 0.06354 | 0.5119 | 0.1871 | false |
| 20 | 1.07428 | 0.74094 | 0.33334 | 0.06360 | 0.5123 | 0.1866 | false |

## Frozen-test articulation diagnostics

Human articulation-class accuracy 0.5507; mean absolute applied offset 0.1756 log units. Mean absolute per-note duration log-ratio error 0.6329 before composition and 0.6579 after. Signed mean error 0.0630 before and 0.1249 after.

Confusion matrix rows=true classes ['overlap', 'abutting', 'detached'], columns=predicted classes: `[[41538, 20934, 10303], [4130, 22036, 2911], [40241, 70568, 119162]]`.

GPU hours upper bound: train 0.042, evaluation 0.003, total 0.045.
Head checkpoint SHA256 `ed2fe7dc49dee0d9fe7bd805581c86ca5abffede34744ae983a53a104ad0613c`. Backbone SHA256 `2bc8d7624428c70db542e90538aa0c49d746c9d3aabdbc0156a1dafd4e537430`.
