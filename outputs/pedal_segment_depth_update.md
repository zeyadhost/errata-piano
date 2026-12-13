# Explicit Pedal Segments: Depth-Decoding Update

## Stage

Explicit pedal-segment representation, validation-controlled decode revision, frozen ASAP test evaluation. No training ran after the first explicit-segment head; this update changes decoding/depth sampling only. No published HuggingFace or GitHub artifact was modified.

## What runs now

- Test evaluator: `scripts/24_evaluate_pedal_segment_test.py`
- Segment model/decode implementation: `scripts/23_pedal_segment_representation.py`
- Validation decode sweep: `scripts/28_pedal_decode_broad_validation_sweep.py`, output `outputs/pedal_decode_broad_validation_sweep.json`
- Validation depth calibration: `scripts/29_pedal_depth_gamma_validation.py`
- Negative depth-prior diagnostics: `scripts/30_pedal_duration_depth_validation.py`, `scripts/31_pedal_withinbin_spread_validation.py`
- Machine-readable frozen-test output: `outputs/pedal_segment_test_eval.json`

Pedal checkpoint: `checkpoints/stage3_pedal_segment_head_v1.pt`, SHA256 `e95777b234c86a69c6bfe2fd2afafb0e1188691f80377c86e5d0890a40d82110`.

Validation-selected decode configuration used for the final frozen-test row:

```json
{"tau_hold":0.2,"bridge_gap":1.0,"tau_onset":0.45,"duration_mode":"empirical_train","depth_mode":"sample_empirical_g1.5_m0.3","dur_scale":1.0,"dur_bias":0.0,"repress_gap":0.05,"end_pad":0.5,"min_before_split":0.75,"onset_pick":"strongest","fallback_single":false}
```

Seed rule: Stage 2 `42+piece_index*1000+window_start`; pedal decode `42+12000+piece_index`. Duration and depth use independent RNG streams; the earlier shared-stream coupling was an implementation bug and was fixed before this measurement.

## Frozen ASAP test, 109 performances over 26 pieces

Primary metrics with human-pair floors beside them:

| metric | published interval head | explicit segments, first decode | explicit segments, validation-selected decode | human-pair floor | gate |
|---|---:|---:|---:|---:|---:|
| active-only depth JSD | 0.2507 | 0.4272 | **0.1745** | 0.1273 | ≤0.16, fail |
| dwell-duration JSD | 0.4335 | 0.2572 | **0.2496** | 0.2074 | ≤0.26, pass |
| interval IoU | 0.6218 | 0.6273 | **0.6558** | 0.7670 | ≥0.55, pass |
| start boundary error, beats | 1.6436 | 1.1349 | **0.9620** | 1.0466 | — |
| end boundary error, beats | 1.6344 | 1.1750 | **0.9779** | 1.0593 | — |
| pooled pedal JSD, secondary | 0.2065 | 0.3355 | **0.1957** | 0.1268 | — |

The revised row strictly improves all three primary metrics against the published interval head. The full gate is still not met because active-only depth JSD is 0.1745, above 0.16.

## Validation evidence, not test tuning

The 72-configuration validation sweep selected `tau_hold=0.2`, `bridge_gap=1.0`, `tau_onset=0.45`, `dur_scale=1.0`. Its validation row was approximate depth 0.2136, dwell 0.3153, IoU 0.6375. A validation-only follow-up selected depth gamma 1.5 with train-marginal mix 0.3; it improved validation depth to 0.2101 with the same segmentation. Validation depth is a beat-weighted approximation against raw validation CC64, so it is not numerically identical to the exact frozen-test continuous-time evaluation.

## Failures and causes

1. Depth remains the only failed primary gate. The residual is concentrated in performer-dependent depth/use ambiguity, especially Bach. Correctly grouped frozen-test human pairs have mean active-depth JSD 0.3798 for Bach versus 0.1273 overall; the revised model mean for Bach is 0.407, close to that high human-disagreement floor. In train, same-piece dominant-depth-bin agreement is only 25.4% for Bach, versus 62.7% for Chopin and 92.6% for Liszt. Much of the remaining depth error is therefore performer-style variance rather than a simple calibration error.
2. One frozen-test performance still receives zero predicted segments: `Bach/Prelude/bwv_888/ZhaoK01M.mid`. Validation showed that a forced single-segment fallback removes empty outputs but slightly worsens dwell/IoU, so it was not selected.
3. Segment count remains high: 219.1 predicted versus 134.0 reference. Boundary error is nevertheless slightly better than the human-pair floor. The dwell gain is partly marginal because the duration sampler uses train-duration statistics; it is not proof of correct score-dependent duration use.
4. Coverage-conditioned, duration-conditioned, piece-consistent, and within-bin-shrunk depth assignments did not improve validation depth. These are negative decoder results, not evidence for another decoder sweep.


## Human-floor weighting correction

The originally reported human-pair floor averages every pair with equal weight, so pieces with more recorded performances contribute quadratically more pairs. The model metrics are instead simple per-performance means. Recomputed with leave-one-performance-out pairs averaged per performance, the matched floors are:

| floor weighting | active-only depth JSD | dwell-duration JSD | interval IoU |
|---|---:|---:|---:|
| all-pairs equal weight | 0.1273 | 0.2074 | 0.7670 |
| leave-one-out, performance-matched | **0.1426** | **0.2394** | **0.6744** |

This does not change the absolute gate, but it changes interpretation: revised dwell is only 0.0102 above the matched human floor, IoU is 0.0186 below it, while depth remains 0.0319 above it. The depth gate of 0.16 leaves only 0.0174 headroom above the matched floor. Provenance: `scripts/34_human_floor_weighting.py`, summary `outputs/human_floor_weighting.json`, rows `outputs/human_floor_loo_rows.json`.

## Additional negative depth results after the first report

- Train-derived autoregressive depth-transition sampling does not help validation. Human consecutive segments do persist in depth bin (61.6% same-bin versus 31.9% independent), but mixing that transition kernel into decoding worsens validation depth slightly: 0.2104 at mix 0.3 versus 0.2076 without it. Persistence is real, but using it this way trades away score-local depth information. Script: `scripts/32_pedal_autoregressive_depth_validation.py`.
- A learned segment-depth probe using duration, piece context, and local score features reaches validation reference-segment accuracy 0.595 with a random forest, but mixing its probabilities into decoding improves validation depth only from 0.2020 to 0.1987. That is too small to explain the remaining test gap. Script: `scripts/33_pedal_learned_segment_depth_probe.py`.

## Next three steps

1. Report the depth ceiling and floor-weighting correction before further GPU training; the cheap learned/autoregressive probes do not show enough validation signal to justify another depth-only run on their own.
2. Decide explicitly whether the 0.16 active-depth gate remains the acceptance criterion given that it is only 0.0174 above the performance-matched human floor.
3. Only after the pedal gate or its replacement criterion lands, run the single controlled 10–30M T4 scale-up comparison with fp16 + GradScaler, same real-capture pool, frozen split, and metric script.
