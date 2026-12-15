# Errata-14M calibrated performance decoder

**Conditioned expressive distance passed.** In one frozen ASAP evaluation, mean JSD fell 7.77% from 0.09169 to 0.08457. Matched velocity MAE fell from 14.114 to 12.230 MIDI units. The release thresholds were mean JSD ≤0.0887, MAE ≤13.0 and an increase of at most 0.005 in any of the six JSD rows below. Each improved. The MAE gate applies to the average. **32 of 109 takes** still exceeded 13. [Frozen record and per-take measurements](calibration_frozen.json) · [Baseline MAE](../harness/harness_results.json) · [Release criteria](../scripts/55_evaluate_calibration.py)

Checkpoint `errata-14m-calibrated.pt` · SHA256 `134983213f85919f959bf31f1027d1b746e421f9f890fed09db734ccff831a74`. [Lock](calibration_selection.json)

| Measure | Earlier duration-W1 + head | Calibrated | Matched human |
|---|---:|---:|---:|
| Mean JSD | 0.09169 | 0.08457 | 0.0591 |
| Velocity JSD | 0.04334 | 0.03699 | 0.0318 |
| Duration JSD | 0.08586 | 0.08120 | 0.0400 |
| Inter-onset interval JSD | 0.08483 | 0.07754 | 0.0332 |
| Pedal JSD | 0.15274 | 0.14255 | 0.1313 |
| Active depth JSD | 0.14604 | 0.14291 | 0.1426 |
| Pedal dwell JSD | 0.28562 | 0.28395 | 0.2394 |
| Pedal interval IoU | 0.6291 | 0.6326 | 0.6744 |
| Matched velocity r | 0.3360 | 0.5193 | 0.6525 |
| Matched duration r | 0.6254 | 0.6214 | — |
| Matched IOI r | 0.8532 | 0.8520 | — |

Lower JSD and MAE are better. Higher correlation and interval IoU are better. Both matched timing correlations declined even though both timing distributions improved. Duration and IOI JSD remain over twice their respective human references. Dwell remains above the matched reference, and a near-reference active-depth histogram gives little evidence about pedal timing. [Earlier measurements](quality14m30stage3_eval.json) · [Matched references](quality14m30stage3_report.md) · [Leave-one-out weighting](human_floor_all_metrics_weighting.json)

## What the evaluation measures

The frozen manifest reserves 27 test pieces and 121 takes. The evaluation used the same ordered 109 robust alignments of 26 canonical pieces as the earlier benchmark. Human expressive JSD uses the 105 takes with another performance to compare against. For each generated take, the benchmark computes four 20-bin divergences in bits against the recording and averages them. It then averages over takes. MAE uses aligned, unrounded velocities in MIDI units. Correlations average by canonical piece. [Split](../harness/asap_split_v1.json) · [Ordering](quality14m30stage4_error_realism.json) · [Metrics](../scripts/frozen_eval_metrics.py) · [Histogram definitions](../src/piano_perf/midi_io.py)

The EMOPIA classifier selects the quadrant **from the reference performance** and supplies its valence, arousal, tension and first text prompt. This gives the decoder information about the intended performance. Score-only quality and free-text quality remain unmeasured. The inference CLI accepts a chosen quadrant. The frozen recipe used CFG 1.6, 12 Euler steps per branch, initial noise scales 1 and 0, windows of 128 with stride 96, and seed 42 + 1000 × filtered take index + first window start in each batch. Each take yields one prediction. The comparison uses the archived baseline, so differences from rebuilding the conditioning cache may contribute to the deltas. [Sampler](../scripts/37_stage2_t4_scaleup.py) · [Conditioning and composition](../scripts/53_calibration_decode.py)

Only expressive distance was assessed on this checkpoint. Score fidelity, emotion control and optional Stage 4 error realism have earlier results. Personality and self-evolution require other modules. Blind listening has zero votes. The benchmark gives no evidence of listener preference. [Earlier seven-test record](../harness/harness_results.json)

Recorded T4 decode wall time totaled 1,489 seconds across both machines (0.414 device-hours). The local train and validation decodes took 339 and 191 seconds. The independent velocity comparison took 821 seconds, exceeding the original 0.06-hour estimate, and the locked decode took 138 seconds. These figures exclude setup, CPU fitting and scoring. [Local timings](calibration_selection.json) · [Independent timings](calibration_velocity_ridge.json) · [Frozen timing](calibration_frozen.json)

## What changed

The checkpoint packs the released duration-W1 backbone and epoch-3 articulation head with four prompt embeddings and a calibration recipe. The backbone and head weights stayed fixed. The train-fitted regressions below were challengers. The deployed parameters came from validation sweeps. [Selection and component hashes](calibration_selection.json) · [Implementation](../src/piano_perf/models/calibration.py)

The decoder runs the same score twice. The stochastic flow supplies a take, and the zero-noise flow ranks its notes from softest to loudest. The decoder assigns the sampled velocities in that order, expands their spread by 5% about their mean and subtracts one MIDI unit before clipping. The ordering is deterministic for a fixed condition, which limits take-to-take changes in relative accents. Inference costs a second flow solve. The calibration uses the whole score, including future notes.

For timing, the decoder adds 0.2 times the difference between mean predicted log seconds per beat and log(0.45) to each log tempo, capped at ±0.35. For pedal, it replays the renderer’s four-count change filter and pushes values below CC64 32 toward zero. This targets low residual pedal readings. It offers no direct correction to active depth or dwell. [Inference](../infer.py) · [Validation switch checks](../scripts/select_calibration.py)

## Validation decisions

The rebuilt train set contained 555 ASAP captures of 121 pieces. Four Schubert alignments were unavailable. Validation used 154 takes of 25 pieces. The rebuilt head's validation duration proxy was 0.06232 versus 0.06224 previously. All comparisons below pair predictions within this rebuild. The fast duration and tempo sweeps approximate the renderer. The final gate uses reconstructed performances. [Decode records](calibration_selection.json) · [Original head](quality14m30stage3_eval.json) · [Missing alignments](calibration_velocity_ridge.json)

| Validation measure | Published recipe rebuilt | Locked recipe |
|---|---:|---:|
| Mean JSD | 0.08589 | 0.07857 |
| Velocity MAE | 12.715 | 11.035 |
| Velocity JSD | 0.04869 | 0.04311 |
| Duration JSD | 0.06173 | 0.05996 |
| IOI JSD | 0.06486 | 0.05977 |
| Pedal JSD | 0.16827 | 0.15144 |
| Active depth JSD | 0.18287 | 0.18281 |
| Dwell JSD | 0.34216 | 0.34216 |

Mean JSD improved on 22 of 25 validation pieces. Velocity MAE improved on all 25. The depth transform preserved each switch at CC64 32 and 64 at the candidate tempo across all 154 takes. [Paired deltas](calibration_selection.json)

- The train-fitted score and emotion regressor improved duration JSD by 0.00280, short of 0.003. Scaling chord spread and attack deviations improved IOI JSD by 0.00255, short of 0.005. Tempo expansion improved IOI JSD by 0.00588 in the sweep and 0.00509 after reconstruction. [Character](calibration_character.json) · [Onsets](calibration_onsets.json) · [Tempo](calibration_tempo.json)
- Mean ODE alone reached MAE 10.290 but pushed velocity JSD to 0.14322. The initial gates required at least 1.2 MAE improvement and at most 0.005 JSD regression. For the final combination we tightened the JSD requirement to a gain of 0.005 and minimized MAE among qualifiers. A 15% spread expansion reached 0.03860 JSD at MAE 11.427. A separate train-fitted ridge sweep reached 0.03736 at MAE 11.324. Its lowest qualifying MAE was 11.071. The fixed 5% expansion reached 11.035. [Rank sweep](calibration_velocity.json) · [Ridge sweep](calibration_velocity_ridge.json) · [Independent validation code](../scripts/velocity_validation.py)
- Expanding active depths by 1.8 above CC64 64 lowered pedal JSD to 0.13727 but worsened equally weighted piece-level active depth by 0.00722. A factor of 1.4 passed on average but the 95th percentile of the active-depth regression across 5,000 piece bootstrap samples reached 0.01021. We added this robustness check during validation and required it to stay within 0.005. The below-32 adjustment alone gained 0.01653 pedal JSD against a 0.005 minimum. [Pedal sweep](calibration_pedal.json) · [Selection code](../scripts/54_fit_calibration.py)

**Validation correction after release.** The original pedal sweep remapped samples after measuring the pedal curve. That counted changes the renderer suppresses when the new level differs by fewer than four counts. Replaying that filter before sampling changed scores for 43 of the 48 trials. The winning setting (low 6, no active-depth expansion) and its scores matched exactly. Reconstructing the combined candidate reproduced the locked validation record across all 154 takes. The original combined and frozen evaluations already used full reconstruction. [Original sweep](https://github.com/zeyadhost/errata-piano/blob/v4-14m-calibrated/outputs/calibration_pedal.json) · [Locked results](calibration_selection.json)

## Reproduction

Use the recorded results to audit the frozen evaluation. The following commands read the stored verdict and exercise inference with an explicitly chosen quadrant.

```bash
python harness/run_harness.py --test expressive_distance --calibrated
python infer.py --checkpoint checkpoints/errata-14m-calibrated.pt --quadrant 2 --score score.mid --out take.mid
```

For a separate validation reproduction, use Python 3.12, CUDA PyTorch 2.14.1, ASAP at CPJKU commit `4097b457` under `data/raw/asap-dataset` and EMOPIA 1.0 under `data/raw/emopia/EMOPIA_1.0` with `label.csv` and `midis/`. Put the verified duration-W1 `errata-14m.pt` and `articulation_head.pt` under `checkpoints/`. The real MIDI targets for this phase come from ASAP. EMOPIA supplies conditioning. [Cache builder](../scripts/52_calibration_data.py) · [GPU decoder](../scripts/53_calibration_decode.py)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/52_calibration_data.py emotion
for split in train val; do
    python scripts/52_calibration_data.py "$split"
    python scripts/53_calibration_decode.py "$split"
done
for stage in character velocity onsets tempo pedal; do
    python scripts/54_fit_calibration.py "$stage"
done
python scripts/select_calibration.py
```

The original run used `--freeze` at selection, the `test` partition of script 52 and a single invocation of [script 55](../scripts/55_evaluate_calibration.py). It locks the checkpoint, manifest and condition-cache digests, checks the published performance order, reserves the decode and stores predictions locally before scoring. Scripts 52–55 use local caches. The repository contains metrics and identifiers only. Rebuilding the classifier or serializing the checkpoint in another environment can change file hashes.
