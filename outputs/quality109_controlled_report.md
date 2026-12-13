# Controlled 109M quality programme: rows A and B

## Stage

Post-publication Errata quality programme, rows 1–2: capacity and distributional loss. Frozen piece-level ASAP test split (`harness/asap_split_v1.json`, 109 performances / 26 pieces). Validation selected the checkpoint epoch before the test evaluation; the frozen test was used only in the single final evaluation pass for each candidate. No test metric was used to choose cfg, sigma, epoch, or loss weight.

## What ran

Both rows use the same real-capture pool, frozen split, tokenization, mixture, 10 epochs, 8,960 windows per epoch, batch 64, lr 1.6e-3 cosine, weight decay 3e-4, grad clip 1.0, fp16 autocast with GradScaler, seed 42, window 128, stride 96, cfg 1.60, sigma0 1.00 for the primary stochastic decode, and 12 Euler steps. Metric script: `scripts/40_controlled_quality_program.py`.

| row | controlled change | params | selected epoch | checkpoint SHA256 |
| --- | --- | ---: | ---: | --- |
| A `capacity109` | capacity only: d_model 768, 12 heads, 10 layers, ff 3072 | 109,042,949 | 1 | `4336139e4bf79cfdc34c972187568386119e0b9db684ea2ab8cb806ccffbb1f4` |
| B `distloss109` | row A plus endpoint batch 1D sliced-Wasserstein marginal term on velocity+duration, λ=0.10 | 109,042,949 | 7 | `9ffd303c7c0b8a2b4ca91dac102d30de347459db2b3cd09bff467f08073c62ea` |

For row B the validation dist-W1 term at the selected epoch was 0.37185; λ times that is 0.03719, about 2.0% of the validation objective, so the auxiliary term did not dominate training.

## Frozen-test metrics

Primary stochastic decode, inherited deterministic seed offset 0. Implementation note inherited from the published scale-up evaluator: batched windows use `42+piece_index*1000+first_window_start_in_batch` as the batch RNG seed, so window noise is deterministic and matched exactly across models, but not independently reseeded for every window. Errata-14M is the previous published best row, measured with the same frozen split and metric definitions.

| model | mean JSD | velocity JSD | duration JSD | IOI JSD | pedal JSD | stochastic velocity r | mean-ODE velocity r | active depth JSD | dwell JSD | interval IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| programme target | ≤0.0850 | ≤0.0320 | ≤0.0600 | — | ≤0.1400 | ≥0.3400 | ≥0.5600 | — | ≤0.2500 | ≥0.6500 |
| matched human floor | 0.0591 | 0.0318 | 0.0400 | 0.0332 | 0.1313 | 0.6525 human | 0.6525 human | 0.1426 | 0.2394 | 0.6744 |
| Errata-14M reference | 0.1003 | 0.0468 | 0.1018 | 0.0895 | 0.1632 | 0.2969 | 0.5309 | 0.1446 | 0.2849 | 0.6217 |
| row A capacity109 | 0.1649 | 0.0688 | 0.1760 | 0.1729 | 0.2417 | 0.0474 | 0.1328 | 0.1688 | 0.2715 | 0.6651 |
| row B distloss109 | 0.1659 | 0.0553 | 0.1785 | 0.1877 | 0.2420 | 0.0024 | 0.0611 | 0.1870 | 0.2682 | 0.6336 |

Regressions are regressions: neither row is a candidate for best model. Row A is worse than Errata-14M on mean JSD (+0.0645), velocity JSD (+0.0220), duration JSD (+0.0742), IOI JSD (+0.0834), pedal JSD (+0.0785), stochastic velocity r (−0.2495), mean-ODE velocity r (−0.3981), and active depth (+0.0242). It improves dwell by 0.0134 and interval IoU by 0.0434, but those isolated pedal movements do not rescue the row.

Row B is a real tradeoff, not a success: relative to row A, velocity JSD improves from 0.0688 to 0.0553 (−0.0135, far above decode noise), while mean JSD worsens slightly from 0.1649 to 0.1659 and duration JSD worsens from 0.1760 to 0.1785. IOI JSD, active depth, and velocity correlation also worsen; stochastic velocity r falls from 0.0474 to 0.0024. This is evidence that the distributional term does move the velocity marginal in the intended direction, but the surrounding 109M optimization failure is too large to interpret that as a useful model improvement.

## Train/validation curves

![train and validation curves](quality109_train_curves.png)

The curve turn is the central finding. Row A has its best validation objective at epoch 1 (1.64125), then jumps to about 1.94 and never recovers. Row B turns later, with best validation objective at epoch 7 (1.88449; validation CFM-only 1.84731), but remains far above the Errata-14M validation CFM of 0.71467. Row B is therefore not evidence that the loss idea failed in a well-trained model; it is evidence that λ=0.10 changes the velocity marginal even inside a badly optimized 109M run.

### capacity109

| epoch | train objective | validation objective | validation CFM |
| ---: | ---: | ---: | ---: |
| 1 | 3.46531 | 1.64125 | 1.64125 |
| 2 | 1.87649 | 1.93755 | 1.93755 |
| 3 | 1.88315 | 1.94554 | 1.94554 |
| 4 | 1.87655 | 1.94030 | 1.94030 |
| 5 | 1.88032 | 1.94565 | 1.94565 |
| 6 | 1.87596 | 1.94408 | 1.94408 |
| 7 | 1.88077 | 1.94012 | 1.94012 |
| 8 | 1.87575 | 1.93929 | 1.93929 |
| 9 | 1.94890 | 1.94507 | 1.94507 |
| 10 | 1.94497 | 1.94221 | 1.94221 |

### distloss109

| epoch | train objective | train CFM | train dist W1 | validation objective | validation CFM | validation dist W1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.61834 | 3.56960 | 0.48737 | 1.95827 | 1.89488 | 0.63395 |
| 2 | 2.03750 | 1.99652 | 0.40985 | 1.96798 | 1.92769 | 0.40292 |
| 3 | 1.95116 | 1.91659 | 0.34570 | 1.95126 | 1.91493 | 0.36329 |
| 4 | 1.93036 | 1.89625 | 0.34110 | 1.93168 | 1.89538 | 0.36306 |
| 5 | 1.92356 | 1.88932 | 0.34241 | 1.90990 | 1.87391 | 0.35998 |
| 6 | 1.91170 | 1.87820 | 0.33503 | 1.91591 | 1.87447 | 0.41441 |
| 7 | 1.91088 | 1.87754 | 0.33344 | 1.88449 | 1.84731 | 0.37185 |
| 8 | 1.90230 | 1.86933 | 0.32971 | 1.92349 | 1.88666 | 0.36831 |
| 9 | 1.95603 | 1.92351 | 0.32525 | 1.94656 | 1.90929 | 0.37275 |
| 10 | 1.94988 | 1.91784 | 0.32034 | 1.92111 | 1.88551 | 0.35603 |

## Decode seed variance

Three stochastic decode seed offsets (0, 500000, 1000000), same frozen test and cfg:

| model | mean JSD mean±sd | velocity JSD mean±sd | duration JSD mean±sd | stochastic velocity r mean±sd | dwell mean±sd | IoU mean±sd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| capacity109 | 0.1650±0.0005 | 0.0682±0.0006 | 0.1771±0.0015 | 0.0512±0.0061 | 0.2654±0.0053 | 0.6655±0.0003 |
| distloss109 | 0.1650±0.0007 | 0.0546±0.0005 | 0.1778±0.0006 | 0.0038±0.0034 | 0.2667±0.0011 | 0.6338±0.0003 |

The row B velocity-JSD improvement over row A is about 24 times the row-B decode-seed standard deviation, so it is not decode noise. The much larger regression is musical structure: velocity correlation collapses in both rows.

## GPU spend

Training: row A 0.133 h, row B 0.147 h. Evaluation upper bound: 0.972 h, including CPU-side metric scoring time while the GPU was reserved. Total upper bound: **1.252 GPU hours**, inside the stated 2.0 h cap.

## Failure reading

Verified facts: the 109M rows never reach the 14M validation CFM; row A selects epoch 1 and row B selects epoch 7; frozen-test velocity correlation collapses; row B lowers velocity JSD relative to row A. Inference: the fixed 14M training recipe does not optimize the 109M architecture properly, so these rows do not answer the asymptotic capacity question. The next controlled experiment has to fix optimization before the loss or parameterization question can be interpreted cleanly.

## Next three steps

1. Do not publish either 109M checkpoint as best; Errata-14M remains best current.
2. Parked recipe note, not started: the curves do **not** support reducing the number of windows. These rows already used 8,960 windows per epoch, only 140 optimizer steps per epoch at batch 64; 3,500 windows would halve that step count. Row A's flat high train/validation plateau after epoch 1 is not the classic overfitting shape either: it is consistent with early high-LR damage plus step starvation. The first controlled recipe row should therefore keep model, data, batch, windows, and loss fixed and change only the optimization schedule: peak LR 1.6e-3→4e-4, one epoch of linear warmup, then cosine decay. Do not add accumulation in that first row, because accumulation would further reduce optimizer steps; test accumulation/EMA only after the LR/warmup answer is known. Cost ceiling before starting: **1.0 additional GPU hour**, expected about 0.65 h including primary plus mean-ODE evaluation.
3. Only after validation CFM is back near the 14M regime, rerun the same distributional-loss comparison; do not start masked self-supervised pretraining.
