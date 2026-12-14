# Errata Evaluation Harness

One-command evaluation harness covering all 7 required tests against the frozen piece-level (n)ASAP test split (`harness/asap_split_v1.json`). The published configuration is the duration-W1 Errata-14M backbone plus the Stage 3 articulation/duration head. Error realism is re-run through the optional post-hoc Stage 4 mistake channel. Personality and self-evolution are explicitly marked stale because those stage-specific modules are not part of the published backbone.

## One-Command Execution

Read the calibrated Errata-14M expressive-distance result from the single frozen pass. This checks the split and checkpoint identities and prints the verdict. The full seven-test run below covers the earlier duration-W1 plus articulation configuration.

```bash
python harness/run_harness.py --test expressive_distance --calibrated
```

Run all 7 tests:
```bash
python harness/run_harness.py --all
```

Run any individual test:
```bash
python harness/run_harness.py --test score_fidelity
python harness/run_harness.py --test expressive_distance
python harness/run_harness.py --test blind_ab
python harness/run_harness.py --test emotion_controllability
python harness/run_harness.py --test personality_consistency
python harness/run_harness.py --test error_realism
python harness/run_harness.py --test self_evolution
```

## Blind Human A/B Listening Server (Test 3)

Generate a fresh frozen manifest (12 model-vs-human pairs from the frozen ASAP test split + 4 blinded human-vs-human control pairs that must score near 50%) from **any** checkpoint with one command:

```bash
python harness/generate_ab_manifest.py --checkpoint checkpoints/errata-14m-30ep-durationw.pt --articulation-head checkpoints/errata-14m-30ep-durationw-articulation-head.pt --out harness/blind_ab_app/pairs_manifest.json
```

Launch the interactive forced-choice web form (30 unique listeners minimum; client-side WebAudio MIDI playback; cryptographically randomized A/B order per participant and excerpt; SQLite logging):

```bash
uvicorn harness.blind_ab_app.app:app --host 0.0.0.0 --port 8080
```

Run automated protocol & blinding verification tests:
```bash
PYTHONPATH=. pytest -q harness/blind_ab_app/test_app.py
```

## Frozen Split Policy

- Split file: `harness/asap_split_v1.json` (canonical piece-level split collapsing repeat variants such as `_no_repeat` / `_no_2_repeat` into a single canonical piece key so zero test piece appears in train, validation, MAESTRO, or PianoCoRe).
- Every harness run validates split integrity and zero piece overlap before executing tests.
