# Matched Human Floors and Depth Style-Spread Test

## Stage

Metric-weighting correction and decisive depth style-variance test before the T4 scale-up. No published artifact was modified.

## What runs now

- All-metric floor recomputation: `scripts/35_recompute_matched_human_floors.py`
- Depth human-average spread test: `scripts/36_pedal_depth_human_average_spread.py`
- Machine-readable outputs: `outputs/human_floor_all_metrics_weighting.json`, `outputs/pedal_depth_human_average_spread.json`

Both use frozen `harness/asap_split_v1.json` ASAP test performances and the existing 20-bin JSD definitions.

## Primary human floors: equal-pair versus performance-matched

Equal-pair weighting counts every human-human pair once, so pieces with more performances dominate quadratically. The model metric is a plain per-performance mean. The matched weighting therefore averages each performance against the other performances of the same piece, then averages per performance.

| metric | old equal-pair floor | matched leave-one-out floor | change |
|---|---:|---:|---:|
| overall mean JSD | 0.0483 | **0.0591** | **+0.0107 upward** |
| velocity JSD | 0.0221 | **0.0318** | **+0.0097 upward** |
| duration JSD | 0.0248 | **0.0400** | **+0.0152 upward** |
| IOI JSD | 0.0196 | **0.0332** | **+0.0136 upward** |
| pooled pedal JSD | 0.1268 | **0.1313** | **+0.0044 upward** |

The published card value 0.0499 is therefore in the mis-weighted family; the exact recomputation from the current scripts gives 0.0483 under equal-pair weighting and 0.0591 under matched weighting. The correction moves the main floor upward, closer to the model, not farther away.

## Restated pedal gate

Current explicit-segment frozen-test row: depth 0.1745, dwell 0.2496, interval IoU 0.6558.

| metric | model | matched floor | relative position | absolute old gate | relative 1.25x rule |
|---|---:|---:|---:|---:|---:|
| active-only depth JSD | 0.1745 | 0.1426 | **1.22x** | ≤0.16: misses by **0.0145** | **pass** |
| dwell-duration JSD | 0.2496 | 0.2394 | **1.04x** | ≤0.26: pass | **pass** |
| interval IoU | 0.6558 | 0.6744 | **97.2% of floor** | ≥0.55: pass | **pass** |

The absolute 0.16 depth gate was set against a mis-weighted floor; that error belongs to the project specification, not to the measurement code. Both the absolute and relative readings should remain visible.

## Depth style-spread test

Method: for each multi-human test piece, normalize each human's active CC64 depth histogram, average those human histograms into one piece-level reference distribution, then compute active-only depth JSD of each human against that piece mean and of the model against that piece mean. If the model were only failing to resemble one specific human, it would sit inside the spread of humans around their own average.

Result over 22 multi-human pieces:

| measure | value |
|---|---:|
| human-to-piece-mean JSD, piece-mean average | **0.1749** |
| model-to-piece-mean JSD, piece-mean average | **0.2952** |
| model minus human gap | **+0.1203** |
| model percentile against pooled human values | **81.9%** |
| mean per-piece percentile of model mean | **95.0%** |
| median per-piece percentile of model mean | **100%** |
| pieces where model mean is inside or below max human | **5/22** |

Conclusion: depth is not merely specific-human style variance. Style variance is real and large, especially in Bach, but the model usually lies outside the spread of humans around their own piece-level average. There is real depth error left, so the capacity test is justified.

## Negative results retained

The following did not survive validation and remain part of the evidence: autoregressive depth-transition decoding, coverage-conditioned depth, duration-conditioned depth, piece-level depth consistency, stratified depth assignment, within-bin spread shrinking, and a learned segment-depth probe whose 0.595 validation accuracy moved decoded depth only 0.2020 to 0.1987.

## Next three steps

1. Train one controlled 10–30M parameter Stage 2 comparison on the same real-capture pool, frozen split, seed/cfg rule, fp16 with GradScaler on the T4.
2. Evaluate mean JSD and matched velocity correlation with the same metric scripts; carry pedal depth as a secondary readout.
3. If scaling improves velocity/dwell but leaves depth flat, report that as independent evidence for the depth ceiling; if depth moves, re-run the same human-average spread test for the scaled model.
