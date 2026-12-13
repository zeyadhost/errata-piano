# Errata: a piano model that makes human mistakes, and a seven test benchmark for expressive performance

## Post-Publication Correction: Matched Floors, Pedal, Depth, and T4 Scale-Up

## Stage

Post-publication correction and one controlled capacity test. Frozen split throughout: `harness/asap_split_v1.json`, 109 measured ASAP test performances over 26 pieces. No test piece was used in training. No published HuggingFace artifact was modified.

## What runs now

- Matched floor recomputation: `scripts/35_recompute_matched_human_floors.py`
- Explicit-segment pedal evaluation: `scripts/24_evaluate_pedal_segment_test.py`
- Human-average depth spread: `scripts/36_pedal_depth_human_average_spread.py`
- Controlled scale-up training/evaluation: `scripts/37_stage2_t4_scaleup.py`
- Scale-up depth spread: `scripts/38_scaleup_depth_human_average_spread.py`
- Scale-up raw pedal dwell/interval completion: `scripts/39_scaleup_pedal_interval_metrics.py`

Machine-readable outputs are beside this file in `outputs/`.

## 1. Human-floor weighting correction

Equal-pair weighting counts every human-human pair once, so pieces with more performances dominate quadratically. The model metric is a plain per-performance mean. The matched leave-one-performance-out weighting is therefore the right comparison: each performance is compared with the other performances of the same piece, then averaged per performance.

| metric | old equal-pair floor | matched leave-one-out floor | change |
|---|---:|---:|---:|
| overall mean JSD | 0.0483 | **0.0591** | **+0.0107 upward** |
| velocity JSD | 0.0221 | **0.0318** | **+0.0097 upward** |
| duration JSD | 0.0248 | **0.0400** | **+0.0152 upward** |
| IOI JSD | 0.0196 | **0.0332** | **+0.0136 upward** |
| pooled pedal JSD | 0.1268 | **0.1313** | **+0.0044 upward** |

The previously published 0.0499 floor is superseded. The old-weighting column above is the recomputed equal-pair value on the currently aligned corpus; the already-public card value was 0.0499. Under the corrected floor, the published backbone's 0.1111 mean JSD is **1.88x** the floor rather than about 2.2x.

## 2. Capture-type falsification

The published explanation that pedal error came from mixing continuous half-pedal Disklavier capture with binary switch capture does not survive measurement.

| dataset | active performances | strict endpoint-only binary | binary-like, dwell ratio ≤0.10 | continuous, dwell ratio >0.10 |
|---|---:|---:|---:|---:|
| ASAP | 1020 | **0** | 18 | **1002** |
| MAESTRO | 1250 | **0** | 36 | **1214** |

Low-cardinality files are zero-pedal or absent-pedal files, not switch-pedal files. Sensor depth-range mismatch is real but small: 31/1020 active ASAP performances (3.04%) and 15/1250 active MAESTRO performances (1.20%) never reach CC64 127.

## 3. Explicit-segment pedal result

Checkpoint: `checkpoints/stage3_pedal_segment_head_v1.pt`, SHA256 `e95777b234c86a69c6bfe2fd2afafb0e1188691f80377c86e5d0890a40d82110`. Decode selected on validation only: `tau_hold=0.20`, `bridge_gap=1.0`, `tau_onset=0.45`, empirical train-duration sampling, empirical within-bin depth. Exact script: `scripts/24_evaluate_pedal_segment_test.py`.

| metric | published interval head | explicit segments | matched human floor | absolute old gate | relative gate reading |
|---|---:|---:|---:|---|---|
| active-only depth JSD | 0.2507 | **0.1745** | 0.1426 | ≤0.16: misses by **0.0145** | **1.22x, passes a 1.25x rule** |
| dwell-duration JSD | 0.4335 | **0.2496** | 0.2394 | ≤0.26: **passes** | **1.04x, passes** |
| interval IoU | 0.6218 | **0.6558** | 0.6744 | ≥0.55: **passes** | **97.2% of floor, passes** |
| start boundary error | 1.6436 | **0.9620** | 1.0466 | — | better than floor |
| end boundary error | 1.6344 | **0.9779** | 1.0593 | — | better than floor |

This is a strict improvement over the published head on depth, dwell, and IoU. The absolute 0.16 depth gate was set before the floor-weighting error was known, so both the absolute miss and the relative pass are reported.

## 4. Depth is real error, not only style

For each multi-human test piece, individual human active-depth histograms were averaged into a piece-level reference. Each human and the model were then compared with that reference.

| model | human-to-piece-mean | model-to-piece-mean | mean per-piece model percentile | pieces inside max human |
|---|---:|---:|---:|---:|
| explicit segments | 0.1749 | **0.2952** | **95.0%** | **5/22** |

If the model were only failing to resemble one specific human, it would sit inside the spread of humans around their own average. It does not. Depth error is therefore real model error, although performer-style variance remains large, especially in Bach.

## 5. Controlled T4 scale-up

One controlled comparison, no sweep. Same real-capture pool (ASAP train + clean non-test MAESTRO + EMOPIA), same frozen split, same training mixture and step budget, same cfg 1.60, same seed rule, same metric scripts. The only intended changes are capacity and fp16 execution. Training ran 10 epochs, best epoch 10, in fp16 autocast with GradScaler on a Tesla T4, never bf16.

| property | Errata-1.3M | Errata-14M |
|---|---:|---:|
| parameters | 1,328,837 | **14,092,037** |
| transformer | d160, 4 heads, 3 layers, ff384 | **d384, 6 heads, 6 layers, ff960** |
| precision | fp32 CPU original | **fp16 + GradScaler on Tesla T4** |
| validation CFM loss | 0.7751 | **0.7147** |
| NaN/Inf batches | — | **0** |

Errata-14M checkpoint: `checkpoints/errata-14m.pt`, SHA256 `fb3dd262641b7a0cbd2037862c4b9f787f99531b2944c14eabb3fb693f3a17f0`. The 57 MB checkpoint is intentionally not committed to git, consistent with the repository's checkpoint policy; it is regenerable from `scripts/37_stage2_t4_scaleup.py` and is the `errata-14m.pt` release asset. Errata-1.3M checkpoint SHA256 `355f18f90e5b464b0d551f36bc4956f4e9a38fdeee447c55e96db6d88953a035`.

Frozen-test controlled comparison, with both models re-measured through the same evaluation path:

| metric, stochastic cfg 1.60 sigma0 1.00 | Errata-1.3M | Errata-14M | delta |
|---|---:|---:|---:|
| mean expressive JSD | 0.1085 | **0.1003** | **−0.0081** |
| velocity JSD | 0.0427 | 0.0468 | +0.0041, worse |
| duration JSD | 0.0989 | 0.1018 | +0.0028, worse |
| IOI JSD | 0.0961 | **0.0895** | **−0.0067** |
| pedal JSD | 0.1960 | **0.1632** | **−0.0328** |
| matched velocity r | 0.2436 | **0.2969** | **+0.0533** |
| active-depth JSD | 0.1662 | **0.1446** | **−0.0216** |
| dwell-duration JSD, raw backbone | 0.3279 | **0.2849** | **−0.0430** |
| interval IoU, raw backbone | 0.6162 | **0.6217** | **+0.0055** |

Mean-ODE matched velocity correlation, the decode behind the published 0.48 row, also improves: **0.4843 to 0.5309** (+0.0466). Human matched velocity correlation remains 0.6525. Raw-backbone pedal gate reading: active depth 0.1446 is **1.01x** the matched floor 0.1426 and passes the old absolute ≤0.16 gate; dwell 0.2849 is **1.19x** the floor 0.2394 but misses the old absolute ≤0.26 gate by 0.0249; interval IoU 0.6217 is **92.2%** of the floor 0.6744 and passes the old absolute ≥0.55 gate. These are raw continuous-output rows, distinct from the stronger explicit-segment head.

Errata-14M's depth-spread position improves but is not solved:

| model | model-to-piece-mean depth JSD | mean per-piece percentile | pieces inside max human |
|---|---:|---:|---:|
| Errata-1.3M backbone | 0.2898 | 77.7% | 11/22 |
| Errata-14M backbone | **0.2742** | **68.8%** | **11/22** |

Scaling therefore improves mean JSD, matched velocity correlation, pedal JSD, and depth together. It does not confirm a pure capacity-independent style ceiling. Depth spread improved from the 77.7th to the 68.8th percentile but the model still sits inside the widest human in only 11 of 22 pieces: scaling helps, it does not solve piece-level depth structure. It also does not close the gap to human phrasing: stochastic velocity correlation remains far below 0.6525.

## Negative results retained

- The mixed binary/continuous capture explanation was falsified by measurement.
- Decoder-only recalibration could not recover correct pedal dwell structure: the decoder over-splits through onset heuristics while the raw hold mask over-merges.
- The first explicit-segment duration supervision trained shrinking remaining-time rather than full segment length and was not shippable.
- Coverage-conditioned depth, duration-conditioned depth, piece-level depth consistency, stratified depth assignment, within-bin spread shrinking, and autoregressive depth-transition decoding all failed validation.
- A learned segment-depth probe reached 0.595 validation accuracy but moved decoded validation depth only 0.2020 to 0.1987.
- Scaling does not improve every submetric: velocity JSD and duration JSD slightly worsen even while mean JSD, IOI, pedal, depth, and matched velocity correlation improve.

## Provenance notes

The processed dataset caches were regenerated from the raw corpora because they are explicitly excluded from publication. The regenerated ASAP target normalizer exactly matches the published checkpoint normalizer to floating-point precision, and the MAESTRO pool is 822 performances / 3286 windows as in the published run. The controlled baseline was re-measured through the same GPU evaluation path as Errata-14M; it is close to, but not bit-identical with, the published CPU record (mean JSD 0.1085 here versus 0.1118 in the earlier record). The comparison above is the internally controlled one.

## Next three steps

1. Correct the public model card and README in one commit, with both floor weightings and the capture falsification visible.
2. Combine the scaled backbone with the explicit-segment pedal head, retraining only the pedal head on the same train/val split, then evaluate once on frozen test.
3. If that combination holds, re-run the human-average depth spread and decide whether phrase-level depth supervision is justified before any emotion-depth work.
