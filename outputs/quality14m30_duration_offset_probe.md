# Stage 2a duration-offset decode probe

Decode-only probe on the published Errata-14M 30ep checkpoint. One sampled offset is added to every note's log beat-duration ratio within a performance. Positive offsets make all durations longer. The primary distribution is the ASAP train within-piece residual of per-performance mean log duration ratio; the global-deviation row is a sensitivity analysis, not the primary estimate.

| scheme | baseline JSD | 1-sample mean JSD | 1-sample gain | 8-sample expected JSD | 8-sample gain | oracle best-of-8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| piece_residual_primary | 0.1085 | 0.1120 | -0.0035 | 0.1112 | -0.0027 | 0.0778 |
| global_deviation_sensitivity | 0.1085 | 0.1267 | -0.0181 | 0.1272 | -0.0187 | 0.0585 |

Oracle per-performance mean matching from Stage 1 leaves **0.0659** duration JSD. Best-of-8 is an oracle diagnostic only, not a valid decode rule.

piece_residual_primary: std 0.0978, 5–95% range -0.154 to +0.156 log units.

global_deviation_sensitivity: std 0.2633, 5–95% range -0.494 to +0.479 log units.
