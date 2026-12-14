# Errata: a piano model that makes human mistakes, and a seven test benchmark for expressive performance

Errata is a score-to-performance model for solo piano, and the benchmark used to score it. You give it the notes of a score, as MIDI or MusicXML, and it writes back the performance: onset, offset, velocity and sustain pedal for every note, under an emotion condition (valence, arousal, tension) and an optional text condition. Errata-1.3M is a conditional flow-matching transformer with 1,328,837 parameters and runs on CPU in seconds; Errata-14M is the best-scoring 14,092,037-parameter scale-up. Alongside it sits a seven-test benchmark that scores a symbolic performance against human performances, a human mistake channel that adds wrong notes, wrong octaves and timing slips at human rates, an affect-state variant that was built and is not recommended, and a self-evolution loop that was tested and did not work. Those negatives are part of the contribution. Every number below comes from a checkpoint on a frozen, piece-level (n)ASAP test split, at a stated cfg scale and seed, and every raw result file is in `outputs/`.


## Calibrated Errata-14M

The calibrated checkpoint passed expressive distance on one frozen ASAP run. Mean JSD fell from 0.09169 to **0.08457** and velocity MAE from 14.114 to **12.230** MIDI units. All four expressive JSDs improved, as did active depth and dwell. The reference recording supplied the emotion quadrant for each of 109 performances across 26 pieces. [Full report and limitations](outputs/calibration_report.md) · [Frozen measurements](outputs/calibration_frozen.json)

The decoder ranks stochastic velocities with a second, zero-noise solve, expands predicted tempos around 0.45 seconds per beat and reduces residual pedal values below CC64 32. Matched duration and IOI correlations fell slightly. Dwell remains worse than the human reference, 32 takes exceeded 13 velocity MAE and blind listening has zero votes. The other harness results belong to earlier checkpoints.

Download [the combined checkpoint](https://github.com/zeyadhost/errata-piano/releases/download/v4-14m-calibrated/errata-14m-calibrated.pt) into `checkpoints/` and use the code at [v4-14m-calibrated](https://github.com/zeyadhost/errata-piano/tree/v4-14m-calibrated). It includes the duration-W1 backbone, articulation head, quadrant prompt embeddings and calibration. SHA256 `134983213f85919f959bf31f1027d1b746e421f9f890fed09db734ccff831a74`.

```bash
python infer.py --checkpoint checkpoints/errata-14m-calibrated.pt --quadrant 2 --score score.mid --out take.mid
python harness/run_harness.py --test expressive_distance --calibrated
```

## Correction and continuation, 2026-12-13

The original published human floors were weighted incorrectly. Equal-pair weighting counts every human-human pair once, so pieces with more performances dominate quadratically, while the model metric is a plain per-performance mean. The matched leave-one-performance-out floor is the right comparison: each performance is compared with the other performances of the same piece, then averaged per performance. Both weightings are shown here because the older weighting is already public.

| Metric | old equal-pair floor | matched leave-one-out floor | change |
| --- | ---: | ---: | ---: |
| Mean expressive JSD | 0.0483 | **0.0591** | **+0.0107 upward** |
| Velocity JSD | 0.0221 | **0.0318** | **+0.0097 upward** |
| Duration JSD | 0.0248 | **0.0400** | **+0.0152 upward** |
| IOI JSD | 0.0196 | **0.0332** | **+0.0136 upward** |
| Pooled pedal JSD | 0.1268 | **0.1313** | **+0.0044 upward** |

The published 0.0499 floor is superseded. The old-weighting column above is the recomputed equal-pair value on the currently aligned corpus; the already-public card value was 0.0499. The published backbone's 0.1111 mean JSD is **1.88x** the corrected floor, not about 2.2x.

The published explanation that pedal error came from mixing continuous half-pedal Disklavier capture with binary switch capture is falsified by measurement. Among active captures there are **zero strict endpoint-only binary performances** in both ASAP (1020 active) and MAESTRO (1250 active). Using a lenient binary-like dwell-ratio diagnostic, 1002/1020 ASAP and 1214/1250 MAESTRO active performances are continuous. Low-cardinality files are zero-pedal or absent-pedal files, not switch-pedal files. Sensor depth range mismatch is real but small: 31/1020 active ASAP performances (3.04%) and 15/1250 active MAESTRO performances (1.20%) never reach CC64 127.

Pedal is now modeled as explicit segments with start beat, length, and depth, rather than only as a smoothed per-note scalar. Frozen ASAP test, validation-selected decode, checkpoint `stage3_pedal_segment_head_v1.pt` SHA256 `e95777b234c86a69c6bfe2fd2afafb0e1188691f80377c86e5d0890a40d82110`, script `scripts/24_evaluate_pedal_segment_test.py`:

| Metric | published 1.3M interval head | explicit segments | matched human floor | absolute old gate | relative gate reading |
| --- | ---: | ---: | ---: | --- | --- |
| Active-only depth JSD | 0.2507 | **0.1745** | 0.1426 | ≤0.16: misses by **0.0145** | **1.22x, passes a 1.25x rule** |
| Dwell-duration JSD | 0.4335 | **0.2496** | 0.2394 | ≤0.26: **passes** | **1.04x, passes** |
| Interval IoU | 0.6218 | **0.6558** | 0.6744 | ≥0.55: **passes** | **97.2% of floor, passes** |
| Start/end boundary error | 1.6436 / 1.6344 | **0.9620 / 0.9779** | 1.0466 / 1.0593 | — | better than floor on this boundary metric only |

All three primary metrics strictly improve over the published head. The absolute 0.16 depth gate was written before the floor-weighting error was known, so both columns stay visible. Boundary-error attribution matters here: 1.63/1.61 beats is the original **1.3M interval-head** row, while the 30-epoch Errata-14M raw backbone measures **2.13/2.17 beats** and the explicit-segment head measures **0.962/0.978 beats**. These are distributional and interval agreement measurements, not evidence that the model chooses human-like depth in context; the piece-level depth-spread test below is the stronger test, and the model fails it.

Depth is not merely performer-style variance. Comparing each human and the explicit-segment model to the piece-level average human depth distribution gives human-to-piece-mean **0.1749** versus model-to-piece-mean **0.2943**. The model mean sits at the 95.0th percentile of the per-piece human spread on average and inside the widest human in only 5/22 multi-human pieces. Real depth error remains.

A controlled capacity programme compared 1,328,837 parameters with **14,092,037** parameters on the same real-capture pool, frozen split, training mixture, cfg, seed rule, and metric scripts. The original 10-epoch Errata-14M checkpoint, SHA256 `fb3dd262641b7a0cbd2037862c4b9f787f99531b2944c14eabb3fb693f3a17f0` from release `v2-scaleup`, scored 0.1003 mean JSD and is kept below as history. The file that now ships as `errata-14m.pt` is the **30-epoch checkpoint**, SHA256 `4fc3514799de9c36e3fa8ff917b1d799005bb7c96e411597f072be2a7deb418e`, release `v3-14m-30ep`, trained in fp16 autocast with GradScaler on a Tesla T4 (never bf16), with zero NaN batches; validation selected epoch 30. The 57 MB Errata-14M checkpoint is not committed to git, consistent with the repository's checkpoint policy. The original CPU-sized checkpoint filename is `errata-1.3m.pt`. **Errata-14M is the best-scoring model; Errata-1.3M is the CPU-sized one.**

| Frozen-test measure, stochastic cfg 1.60 sigma0 1.00 | Errata-1.3M | Errata-14M 10ep, history | Errata-14M 30ep, published | delta, 1.3M to published |
| --- | ---: | ---: | ---: | ---: |
| Mean expressive JSD | 0.1085 | 0.1003 | **0.0988** | **−0.0097** |
| Velocity JSD | 0.0427 | 0.0468 | 0.0435 | +0.0008, worse |
| Duration JSD | 0.0989 | 0.1018 | 0.1085 | +0.0096, worse |
| IOI JSD | 0.0961 | 0.0895 | **0.0875** | **−0.0086** |
| Pedal JSD | 0.1960 | 0.1632 | **0.1557** | **−0.0403** |
| Matched velocity r | 0.2436 | 0.2969 | **0.3434** | **+0.0998** |
| Active-depth JSD | 0.1662 | 0.1446 | **0.1479** | **−0.0183** |
| Dwell-duration JSD, raw backbone | 0.3279 | 0.2849 | **0.2676** | **−0.0603** |
| Interval IoU, raw backbone | 0.6162 | 0.6217 | **0.6281** | **+0.0119** |

The raw-backbone pedal gate reading is mixed rather than uniformly solved: active depth 0.1479 is **1.04x** the matched floor 0.1426 and passes the old absolute ≤0.16 gate as a marginal depth-distribution comparison only; dwell 0.2676 is **1.12x** the floor 0.2394 but misses the old absolute ≤0.26 gate by 0.0076; interval IoU 0.6281 is **93.1%** of the floor 0.6744 and passes the old absolute ≥0.55 gate. These raw continuous-output rows are not a replacement for the better explicit-segment head above, and the marginal depth row must not be read as human-like depth control. Mean-ODE matched velocity correlation improves from **0.4843 to 0.5413**; the human value remains 0.6525. **Duration is now the binding marginal: 0.1085 versus floor 0.0400, 2.71x.** Depth spread got worse with longer training: the raw backbone sits at the **80.2th percentile** of the per-piece human spread and inside the widest human in only **9/22** pieces, while the explicit-segment head remains unchanged at the **95.0th percentile** and **5/22**. Longer training improves mean JSD and velocity correlation, but it does not solve duration or piece-level depth structure. Full correction details and retained negatives are in `outputs/post_publication_correction_scaleup.md`, `outputs/quality14m30_stagec_report.md`, and `outputs/quality14m30_card_decode_metrics.json`.

## What didn't work: 109M

A short controlled programme then tried 109,042,949-parameter variants on the same frozen split and metric scripts. Row A changed capacity only; row B kept that capacity and added an endpoint batch 1D sliced-Wasserstein marginal term on velocity and duration at λ=0.10.

| Frozen-test measure, stochastic cfg 1.60 sigma0 1.00 | Errata-14M 30ep | row A capacity109 | row B distloss109 |
| --- | ---: | ---: | ---: |
| Mean expressive JSD | **0.0988** | 0.1649 | 0.1659 |
| Velocity JSD | **0.0435** | 0.0688 | 0.0553 |
| Duration JSD | **0.1085** | 0.1760 | 0.1785 |
| IOI JSD | **0.0875** | 0.1729 | 0.1877 |
| Pedal JSD | **0.1557** | 0.2417 | 0.2420 |
| Matched velocity r, stochastic | **0.3434** | 0.0474 | 0.0024 |
| Matched velocity r, mean ODE | **0.5413** | 0.1328 | 0.0611 |

Capacity alone at 109M never optimized under the inherited 14M recipe: validation turned at epoch 1 for row A and epoch 7 for row B, against 0.71467 validation CFM for the original 10-epoch 14M run. The sliced-Wasserstein term did move the velocity marginal in the intended direction at λ=0.10, but inside a run too broken to count as an improvement. **Errata-14M remains the best published size.** Full curves, checkpoint hashes, seed variance, and the failure reading are in `outputs/quality109_controlled_report.md`.

## What didn't work: 100 epochs

A separate 14M run extended the same recipe from 30 to 100 epochs, with validation-only checkpoint selection and one frozen-test pass. Validation CFM peaked at epoch 56 (0.67872) and was not still improving at epoch 100. The selected checkpoint had the best velocity numbers of any 14M run — velocity JSD 0.0426 and stochastic matched velocity r 0.3720 — but mean JSD was 0.1009, worse than 0.0988 at 30 epochs, and pedal JSD rose to 0.1684. Longer training bought velocity structure while losing the pedal marginal, so the published weights stay at 30 epochs. Full reports: `outputs/quality14m30_stagec_report.md` and `outputs/quality14m100_staged_report.md`.

## Headline numbers

Original publication floor from 144 same-piece human ASAP test pairs: mean expressive JSD 0.0499 under the superseded equal-pair weighting, velocity MAE 10.37, matched velocity r 0.6525. The corrected matched floor is 0.0591, shown above. The current published Errata-14M 30-epoch row is: mean JSD **0.0988**, velocity JSD **0.0435**, duration JSD **0.1085**, IOI JSD **0.0875**, pedal JSD **0.1557**, stochastic matched velocity r **0.3434**, mean-ODE matched velocity r **0.5413**, active-depth JSD **0.1479**, dwell-duration JSD **0.2676**, and pedal interval IoU **0.6281**. Duration is the binding marginal at 2.71x its floor, and raw-backbone depth spread worsened to the 80.2th percentile with only 9/22 pieces inside the widest human; the explicit-segment head remains at the 95.0th percentile and 5/22.

The table below preserves the original Errata-1.3M baseline rows as history; the model is `checkpoints/errata-1.3m.pt` at cfg 1.60, source token 0.

| What | Value | Note |
| --- | --- | --- |
| Mean expressive JSD | 0.1111 | passes the 0.119 gate, human 0.0499 equal-pair / 0.0591 matched |
| Duration JSD | 0.1017 | was 0.2381 before the duration fix, human 0.0320 original / 0.0400 matched |
| Velocity JSD | 0.0408 | human 0.0263 original / 0.0318 matched |
| IOI JSD | 0.096 | matched human floor 0.0332 |
| Pedal JSD | 0.2052 | misses the 0.16 gate, human 0.1155 original / 0.1313 matched pooled, superseded by correction above |
| Pedal interval IoU | 0.6303 | passes the 0.50 gate, human ceiling 0.7525 original / 0.6744 matched |
| Pedal boundary error, original 1.3M interval head | 1.63 and 1.61 beats | cut 32 percent from 2.39; not an Errata-14M row |
| Matched velocity r, stochastic decode | 0.2398 | above the 0.15 floor |
| Matched velocity r, mean ODE decode | 0.4801 | human 0.6525 |
| Velocity contour direction, mean ODE | 72.8 percent | human 69.5 |
| Emotion 4Q accuracy, conditioned | 0.4952 | chance 0.2644 |
| Emotion 4Q accuracy, after loudness and tempo normalisation | 0.3125 | near chance |
| Error rate | 6.47 per 100 notes | 43rd human percentile |
| Error type-mix JSD | 0.0077 | 7 Morsi-2024 error types |
| Wrong octave | 0.37 percent | human 0.44 |
| Error recovery | 0.339 beats | 62nd human percentile |
| Difficulty ratio, hard over easy | 2.16x | |
| Data scaling, ASAP then plus MAESTRO then plus PianoCoRe | 0.1102, 0.1118, 0.1130 | saturated |
| GPU spend | $0.00 of a $4.00 budget | trained on 4 CPU vCPU |
| Blind A/B listeners | 0 of 30 | study built, not yet run |

## Install and run

```bash
git clone https://github.com/zeyadhost/errata-piano.git
cd errata-piano
python -m venv .venv && . .venv/bin/activate && pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python infer.py --score score.mid --out performance.mid --quadrant 2
```

Torch CPU is enough for inference. The calibration experiment scripts use CUDA. `infer.py` reads a score MIDI or MusicXML and writes a performance MIDI with CC64 pedal. `--quadrant` picks an EMOPIA mood: 0 joyful, 1 stormy, 2 melancholic, 3 calm. Without it, the valence, arousal and tension sliders default to 0. `--sigma0 0.0` gives the deterministic mean ODE; for the published 30-epoch Errata-14M this decode has 0.5413 matched velocity correlation, while 0.4801 is the historical Errata-1.3M row. `--text "hushed and hesitant"` adds the text condition and pulls in `sentence-transformers`.

### Backbone plus articulation head

The duration-phase combination is the Stage 2b duration-W1 backbone plus the optional Stage 3 articulation/duration head:

```bash
curl -L -o checkpoints/errata-14m-30ep-durationw.pt https://github.com/zeyadhost/errata-piano/releases/download/v3-14m-30ep-durationw/errata-14m-30ep-durationw.pt
curl -L -o checkpoints/errata-14m-30ep-durationw-articulation-head.pt https://github.com/zeyadhost/errata-piano/releases/download/v3-14m-30ep-articulation-head/errata-14m-30ep-durationw-articulation-head.pt
python infer.py --score score.mid --out performance.mid --checkpoint checkpoints/errata-14m-30ep-durationw.pt --articulation-head checkpoints/errata-14m-30ep-durationw-articulation-head.pt --quadrant 2
```

On the frozen ASAP test this head improves duration JSD from 0.0964 to 0.0859 and mean JSD from 0.0942 to 0.0917. It rewrites note durations only; the pedal expects finger-sustain CC64 from the backbone unchanged.

Optional human-mistake postprocessing uses the scale-free Stage 4 channel, fitted from ASAP train human error statistics and never minimized in the neural loss:

```bash
python infer.py --score score.mid --out performance.mid --checkpoint checkpoints/errata-14m-30ep-durationw.pt --articulation-head checkpoints/errata-14m-30ep-durationw-articulation-head.pt --imperfection-params outputs/stage4_imperfection_params_v2.json --quadrant 2
```

A fixed listening pack is indexed in `outputs/listening-pack/index.md`: twelve MP3s and twelve performance MIDIs for three frozen-test excerpts, comparing Errata-1.3M and Errata-14M at seeds 42 and 7 with identical Salamander rendering and loudness normalization.

## Repository layout

```
src/piano_perf/     models (stage 1 to 5), midi_io, evaluation, emotion, datasets, config
scripts/            25 pipeline scripts, numbered in run order
harness/            the 7-test benchmark, the frozen split, the blind A/B app and generator
outputs/            measured result JSONs from every pass, including the closing pass
checkpoints/        errata-1.3m.pt (6.6 MB), stage3_pedal_interval_head.pt (2.5 MB), stage3_pedal_segment_head_v1.pt (2.5 MB)
data/processed/     dataset audit JSONs, no raw corpora
infer.py            score in, performance out
qualia.py           display shim, see Reproduce
```

The other 20 checkpoints from the original run are not here. Each is regenerable from the numbered scripts, and the set is on HuggingFace next to the paper model. The included files are the backbone that produced the published numbers, the original pedal interval head, and the corrected explicit pedal segment head, so the paper's results and the correction can be re-scored without retraining.

`checkpoints/errata-1.3m.pt` is the paper's backbone, `sha256` `355f18f90e5b464b0...`. `checkpoints/stage3_pedal_interval_head.pt` is the original pedal interval head, `sha256` `08a7118ae97aa727...`. `checkpoints/stage3_pedal_segment_head_v1.pt` is the explicit segment pedal head, `sha256` `e95777b234c86a...`. Full hashes are in `checkpoints/SHA256SUMS.txt`, which is what a clone should check against.

## The benchmark

Seven tests, all run against a frozen piece-level split of (n)ASAP: 174 pieces, 834 performances, 122 train, 25 validation, 27 test, with zero test piece in train, validation, MAESTRO or PianoCoRe. The split is `harness/asap_split_v1.json`, file SHA256 `850b33b688d30f76...`, and `harness/test_invariants.py` checks the zero-leakage invariant.

| Test | What it measures |
| --- | --- |
| `score_fidelity` | Whether the model reads MusicXML and MIDI scores, and lands the right notes: score-anchored note F1, median and p90 beat error, same-hand inter-onset error, onset error in milliseconds. |
| `expressive_distance` | How far the performance sits from human performances: velocity MAE, beat timing error, 20-bin JSD per expressive dimension, and interval agreement, for stages 1 to 5 against the human floor. |
| `blind_ab` | Whether a listener can tell the model from a human. Forced-choice web form, 12 model-versus-human pairs plus 4 blinded human-control pairs that must read near 50 percent, 30 unique listeners minimum. |
| `emotion_controllability` | Whether the emotion condition changes the performance in the intended direction, scored by a song-split EMOPIA quadrant classifier, including the ablation that holds the score, seed and checkpoint fixed and moves only the condition. |
| `personality_consistency` | Whether a performer identity stays stable across sessions while affect drifts inside one piece, measured by within-piece affect drift, cross-session identity stability and a removal ablation. |
| `error_realism` | Whether the mistake channel sounds human: error rate per 100 notes, the 7-type Morsi-2024 mix as a JSD, difficulty conditioning by piece difficulty, and recovery time against the human 5th to 95th percentile. |
| `self_evolution` | Whether rejection-based self evolution improves the composite score across rounds, and whether it catastrophically forgets held-out pieces. |

The [seven-test results](harness/harness_results.json) cover the duration-W1 backbone and articulation head before calibration. The [harness guide](harness/README.md) includes the command to read the calibrated expressive-distance result separately.

## Model card

The HuggingFace weights are split by size: [zeyadhost/errata-1.3m](https://huggingface.co/zeyadhost/errata-1.3m) holds `errata-1.3m.pt` and `pedal_interval_head.pt`, and [zeyadhost/errata-14m](https://huggingface.co/zeyadhost/errata-14m) holds `errata-14m.pt`. `errata-14m.pt` is Errata-14M, the best-scoring 14,092,037-parameter model; `errata-1.3m.pt` is Errata-1.3M, the CPU-sized 1,328,837-parameter model. Their configs differ: Errata-14M uses `d_model` 384, 6 heads, 6 transformer blocks and feed-forward width 960; Errata-1.3M uses `d_model` 160, 4 heads, 3 transformer blocks and feed-forward width 384. Input is 18 score features per note plus pitch. Condition is flow time, a 3-d emotion vector in [-1, 1], a 384-d all-MiniLM-L6-v2 text embedding, and a domain id of 0 for real MIDI capture at inference. Output is 5 continuous targets per note: log bar-level seconds per beat, onset deviation in beats, log duration ratio in beats, velocity over 127, and pedal level over 127. Inference runs 12 explicit Euler steps, window length 128, stride 96, classifier-free guidance 1.60, sigma_0 1.00. The model weights are MIT; the training datasets keep their own terms and most forbid commercial use.

## Demo

Pre-rendered takes with the inputs behind each one: [zeyadhost-errata-demo.static.hf.space](https://zeyadhost-errata-demo.static.hf.space/). The page is static, so it plays the three fixed takes rather than running your own score. For your own score, use `infer.py` above.

## Limits

- **Pedal is improved but not solved.** The capture-mixing explanation originally printed here is falsified: active ASAP and MAESTRO captures contain no strict endpoint-only binary pedal performances. The explicit segment head improves active-depth JSD 0.2507→0.1745, dwell JSD 0.4335→0.2496, and IoU 0.6218→0.6558, with matched floors 0.1426, 0.2394 and 0.6744. Depth still misses the old absolute 0.16 gate by 0.0145 and remains outside the piece-level human spread.
- **Emotion reduces to loudness and tempo.** After normalising every take to the same mean velocity and tempo, 4Q accuracy drops from 0.4952 to 0.3125, near chance. The condition mostly moves global dynamics and speed. Making emotion mean more needs phrase-level supervision, and EMOPIA quadrants are the only labelled data that exists.
- **Stage 3 affect is not recommended.** It buys a performer ID of 0.410 at a cost of 9.45 points of note fidelity. Freezing the backbone removes the cost and removes the effect as well, performer ID falls to 0.180 against 0.10 chance. Keep it out of the model.
- **Stage 5 self-evolution is a negative result.** With a 1,100-sample mistake log, a Bradley-Terry critic at 0.6939 held-out accuracy and rank-8 LoRA, the composite score fell every round, 0.7699 to 0.7618. Rejection-based self evolution does not work at this scale.
- **Zero listeners.** The blind A/B study is built and verified, with 4 human-control pairs inside it, but nobody has listened yet. 0 of 30.
- **Distribution is not intent.** The model matches the marginal distribution of a human performance at JSD 0.1111 while reaching only r 0.48 on per-note velocity under a deterministic decode, against 0.65 for two humans. Distributional similarity and musical intent are different things.
- **Small model, small data.** 741k to 1.33M parameters across the original stages, 555 training performances. Data scaling saturated at three corpora. A controlled 14.09M scale-up on the same real-capture pool improves mean JSD, matched velocity correlation, pedal and depth, but velocity correlation is 0.5413 mean-ODE against human 0.6525 and depth is not solved.

## Reproduce

Data: ASAP at CPJKU commit `4097b457`, MAESTRO v3.0.0 MIDI only, PianoCoRe v1.0, EMOPIA v1.0. None of them are redistributed here. See Licences. Put them under `data/raw/` and run the scripts in this order:

```
00_audit_and_split.py
00b_scale_data_and_audit_emotion.py
01_train_stage1.py
01b_fix_metrics_and_rescore.py
01c_retrain_stage1_8k.py
02_train_stage2.py
03_train_stage3.py
04_fit_stage4.py
05_run_stage5.py
06_render_and_plot.py
07_step1_honest_note_column.py
08_step2_3_duration_and_data_policy.py
09_step4_stage5_pairwise_lora.py
10_step6_tune_stage4_octave.py
11_step5_render_audio_and_ab_site.py
12_update_pass2_figures.py
13_cpass_step1_matched_agreement.py
14_cpass_step2_counterfactual_emotion.py
15_cpass_step3_pedal_interval_head.py
15b_cpass_step3_eval_and_calibrate.py
16_cpass_step4_stage3_frozen_fix.py
17_cpass_plot_fig7.py
18_cpass_step6_package_and_verify_zips.py
19_build_three_flat_zips_and_manifest.py
run_harness.py --all
```

The whole pipeline is about 3.5 hours of CPU across the numbered scripts, plus 5 GB of raw data. Every training script fits in under an hour on 4 vCPU. `qualia.py` at the repo root stands in for the notebook display module the scripts import from the original sandbox. It prints the tables to stdout and saves figures; nothing numeric depends on it.

To re-score the published checkpoint without retraining, run `python infer.py` on a score from the test split and compare with `outputs/cpass_step1_matched_agreement.json`, or run `python harness/run_harness.py --test expressive_distance`. The rule for every number in this repo: it comes from a checkpoint whose SHA is listed, on the frozen ASAP split, at a stated cfg and seed. A number that cannot be reproduced from a command here does not belong in a claim.

## Licences

The code in this repository is MIT, see `LICENSE`. The published model weights are also MIT, matching `LICENSE`, `CITATION.cff` and both HuggingFace model cards. The datasets are not redistributed here and keep their own licences: ASAP, MAESTRO, PianoCoRe and EMOPIA each carry their own terms and most forbid commercial use. Train on them only under those terms.
