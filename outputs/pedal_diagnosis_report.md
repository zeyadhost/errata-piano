# Pedal depth and dwell diagnosis — frozen ASAP test

## Stage

No-training CPU diagnosis of `stage2_cfm_v2.pt` plus `stage3_pedal_interval_head.pt`. No model training, no published-repository modification.

## What runs now

`scripts/20_pedal_depth_diagnosis.py` runs inference on frozen `harness/asap_split_v1.json` test: 109 performances over 26 pieces. It writes `outputs/pedal_depth_diagnosis.json` with per-piece rows, pooled histograms, metric definitions, checkpoint SHA256, cfg, seed and decode provenance.

## Capture-type falsification

Measured on the corrected CPJKU ASAP checkout (`4097b457`) and MAESTRO v3.0.0 using time-weighted CC64 dwell:

| dataset | parsed | active | strict binary active | binary-like ≤0.10 | continuous >0.10 | max CC64 <127 |
|---|---:|---:|---:|---:|---:|---:|
| ASAP | 1066 | 1020 | 0 | 18 | 1002 | 31/1020 = 3.04% |
| MAESTRO | 1276 | 1250 | 0 | 36 | 1214 | 15/1250 = 1.20% |

The mixed-capture explanation does not survive measurement. No active performance is strict endpoint-only binary capture. Even the single strictest MAESTRO binary-like dwell case emits 81 distinct CC64 values, so it is continuous hardware with mostly full-pedal usage, not a switch. Low-cardinality files are zero-pedal/absent-pedal cases, not switch-pedal captures. Sensor depth-range mismatch is real but small: 2.84% of active ASAP and 1.12% of active MAESTRO never reach 120; 3.04% and 1.20% never reach 127.

## Frozen-split diagnosis numbers

All model cells share this provenance: stage2 SHA256 `355f18f90e5b464b0d551f36bc4956f4e9a38fdeee447c55e96db6d88953a035`, pedal-head SHA256 `08a7118ae97aa7277e246fcad918e7ed7219ae45897f5301c855f4690c856359`, cfg 1.6, sigma_0 1.0, 12 Euler steps, seed rule `stage2 seed=42+piece_index*1000+window_start; pedal decode seed=42+700+piece_index`, script `scripts/20_pedal_depth_diagnosis.py`. Inference used neutral VAT `[0,0,0]` and zero text embedding. The pedal decoder used tau_hold 0.64, tau_split 0.45, `empirical_disklavier`, ramp 0.0 seconds, empirical depths from ASAP train only.

| measure | model | human reference |
|---|---:|---:|
| existing pedal JSD, per-piece mean | 0.2065 | 0.1268 human-pair |
| depth JSD, active CC64 only, per-piece mean | 0.2507 | 0.1273 human-pair |
| depth JSD, pooled across test | 0.0440 | — |
| dwell-duration JSD, per-piece mean | 0.4335 | 0.2074 human-pair |
| dwell-duration JSD, pooled across test | 0.2477 | — |
| interval IoU | 0.6218 | — |
| start / end boundary error, beats | 1.6436 / 1.6344 | — |
| half-range fraction, all samples, 32–119 | 0.2655 | 0.3797 |
| mean-collapse fraction, active samples | 0.1116 | 0.1111 |
| mean-collapse median | 0.0317 | 0.0652 |
| active samples at full depth ≥120 | 0.6257 | 0.4124 |
| active samples in half range 32–119 | 0.3743 | 0.5876 |
| active depth mean | 109.36 | 94.06 |
| active depth mean error | +14.87 signed, 17.99 MAE | — |
| piece-level active-depth mean correlation | 0.1499 | — |
| dwell duty cycle | 0.7698 | 0.7108 |
| segments per performance | 190.80 | 133.97 |
| performances with zero predicted pedal segments | 2 | 0 |

The pooled histograms show the mechanism plainly: 67.04% of pooled predicted active samples sit in the top 123.2–128 bin versus 47.38% human; 49.20% of predicted dwells are 0.54–1.07 beats versus 14.39% human, while human dwells have substantially more mass in multi-beat holds.

## Diagnosis

1. The failure is not binary-versus-continuous capture mixing.
2. It is also not simple global mean collapse under the requested per-piece active-mean measurement: model 0.1116, human 0.1111. The median is lower for the model (0.0317 versus 0.0652).
3. Depth is miscalibrated and badly placed: predicted active depth is +14.87 CC64 too high on average, full-depth mass is 0.6257 versus 0.4124, and piece-level mean-depth correlation is only 0.1499. The low pooled depth JSD (0.0440) alongside high per-piece depth JSD (0.2507) means the marginal histogram is close while conditional placement is wrong.
4. Depth is not the whole gap. Dwell structure is worse than depth relative to the human reference: dwell JSD 0.4335 versus human-pair 0.2074. The head over-segments badly (190.80 versus 133.97 segments), producing too many short 0.54–1.07 beat holds, and two test performances get no predicted pedal at all.
5. The existing head already has a categorical five-bin depth output, so “make it categorical” alone is not a new fix. The supported fix is ordinal/calibrated depth plus explicit change-point/duration modeling. A jump-only decoder also cannot emit the small nonzero below-threshold CC64 values present in real continuous capture; transition/ramp representation remains a secondary fix to test, not the primary explanation.

## Proposed fix from the numbers

Train one controlled pedal-head revision, not a sweep:

- Replace independent softmax depth classes with an ordinal cumulative-logit depth head over the existing CC64 bins, with validation-calibrated decoding. Success criteria: lower per-piece depth JSD, lower active-depth MAE, higher piece-level mean-depth correlation, and no collapse of the human half-range fraction.
- Model transitions explicitly as change points with a duration/survival objective or minimum-dwell constraint, trained against segment count and dwell distribution rather than thresholding alone. Success criteria: lower dwell JSD and segment-count error while preserving or improving IoU.
- Add a small physical transition/ramp representation only after those two are measured, selecting ramp strictly on validation. Do not tune on test.

## Failures and causes

- Public mixed-capture claim: false; caused by an unmeasured plausible hypothesis, not by observed CC64 data. The model card/README claim should be corrected together with the replacement result in one later commit.
- Depth failure: over-full conditional depth and weak piece-level placement.
- Dwell failure: over-segmentation into short holds plus occasional total pedal absence.
- Current step decoder: no nonzero low CC64 transition mass, unlike real continuous capture.

## Next three steps

1. Implement ordinal depth loss/head and validation-only decode calibration.
2. Implement explicit segment-duration/change-point objective and compare against the current head on identical train/val data.
3. Run one frozen-test evaluation with the same script, checkpoint SHA, cfg and seed recorded; only if the pedal gate moves, start the single 10–30M fp16/GradScaler scale-up comparison.
