"""Evaluate the scale-free Stage 4 mistake channel on the published 14M stack.

Decode/postprocessing only: uses the existing one-pass Stage 3 corrected frozen-test
predictions, reconstructs them through infer.py's v2 path, applies the v2 human-trained
imperfection channel once with deterministic seeds, and compares against the already
measured frozen-test human reference ranges. No fitting or tuning is performed here.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import infer
from piano_perf.config import DATA_PROCESSED, ERROR_TYPES, OUTPUTS_DIR
from piano_perf.evaluation import item_to_score_notes
from piano_perf.midi_io import compute_score_features
from piano_perf.models.stage4_imperfection import StochasticImperfectionChannel

PARAMS = OUTPUTS_DIR / "stage4_imperfection_params_v2.json"
PRED_CACHE = OUTPUTS_DIR / "quality14m30stage3_corrected_test_predictions.pkl"
OUT = OUTPUTS_DIR / "quality14m30stage4_error_realism.json"


def stable_seed(text: str) -> int:
    return 42 + int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 100000


def jsd_discrete(p, q, keys, eps=1e-8):
    a = np.array([p.get(k, 0.0) for k in keys], dtype=float) + eps
    b = np.array([q.get(k, 0.0) for k in keys], dtype=float) + eps
    a /= a.sum(); b /= b.sum(); m = 0.5 * (a + b)
    return float(0.5 * np.sum(a * np.log2(a / m)) + 0.5 * np.sum(b * np.log2(b / m)))


def main():
    with open(DATA_PROCESSED / "scaleup_asap_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(PRED_CACHE, "rb") as f:
        preds = pickle.load(f)
    channel = StochasticImperfectionChannel.load(PARAMS)

    rates, counts = [], {t: 0 for t in ERROR_TYPES}
    rec_beats, rec_secs = [], []
    all_diff, all_err, all_density, all_leap, all_span = [], [], [], [], []
    note_deltas = []
    per_piece = []

    for item, pred_t in zip(bundle["asap_test"], preds):
        score_notes = item_to_score_notes(item)
        _, difficulty = compute_score_features(score_notes)
        clean_notes, clean_pedals = infer.reconstruct(score_notes, pred_t)
        mutated_notes, mutated_pedals, events = channel.apply(
            clean_notes, clean_pedals, infer.difficulty_in_performance_order(clean_notes, difficulty),
            seed=stable_seed(item["id"]), rate_scale=1.0,
        )
        n_score = max(len(score_notes), 1)
        rate = 100.0 * len(events) / n_score
        rates.append(rate)
        note_deltas.append(len(mutated_notes) - n_score)
        spb_med = float(np.median(np.exp(pred_t[:, 0])))
        err_idx = {e.note_index for e in events}
        for e in events:
            counts[e.error_type] += 1
            rec_secs.append(float(e.recovery_sec))
            rec_beats.append(float(e.recovery_sec / max(spb_med, 0.15)))
        ds, _ = channel.difficulty_hazard(
            difficulty["density"], difficulty["leap_size"], difficulty["hand_span"], difficulty["is_inner_voice"],
        )
        flags = np.array([1.0 if j in err_idx else 0.0 for j in range(n_score)], dtype=float)
        all_diff.append(ds[:n_score]); all_err.append(flags)
        all_density.append(difficulty["density"][:n_score])
        all_leap.append(difficulty["leap_size"][:n_score])
        all_span.append(difficulty["hand_span"][:n_score])
        per_piece.append({"id": item["id"], "events": len(events), "rate_per_100": rate, "note_count_delta": len(mutated_notes) - n_score})

    total_errors = max(sum(counts.values()), 1)
    model_mix = {t: counts[t] / total_errors for t in ERROR_TYPES}
    human_mix = {
        "wrong_note": 0.0478,
        "wrong_octave": 0.0044,
        "missed_note": 0.3679,
        "extra_note": 0.3196,
        "timing_slip": 0.1602,
        "dynamic_slip": 0.0655,
        "pedal_blur": 0.0345,
    }
    d = np.concatenate(all_diff); f = np.concatenate(all_err)
    q25, q75 = np.percentile(d, 25), np.percentile(d, 75)
    easy = float(f[d <= q25].mean() * 100.0)
    hard = float(f[d >= q75].mean() * 100.0)
    rb = np.asarray(rec_beats or [0.0]); rs = np.asarray(rec_secs or [0.0]); rates_a = np.asarray(rates)
    human_rate_band = [2.696, 23.032]
    human_recovery_band = [0.051, 1.698]
    out = {
        "stage": "published14m_stage4_imperfection_v2_posthoc",
        "parameter_file": str(PARAMS.relative_to(ROOT)),
        "parameter_provenance": "outputs/stage4_imperfection_params_v2.json; fitted from ASAP train human error statistics in scripts/10_step6_tune_stage4_octave.py, never minimized in a neural loss, post-hoc score-difficulty conditioned; byte-identical values to the imperfection_params.json currently shipped in zeyadhost/errata-1.3m",
        "backbone": "checkpoints/errata-14m-30ep-durationw.pt",
        "articulation_head": "checkpoints/errata-14m-30ep-durationw-articulation-head.pt",
        "prediction_source": str(PRED_CACHE.relative_to(ROOT)),
        "frozen_test_passes": 0,
        "seed_rule": "42 + first-8-hex SHA256(piece id) modulo 100000",
        "model_error_rate_per_100": {"mean": float(np.mean(rates_a)), "median": float(np.median(rates_a)), "p05": float(np.percentile(rates_a, 5)), "p95": float(np.percentile(rates_a, 95))},
        "human_test_error_rate_p05_p95": human_rate_band,
        "median_rate_within_human_p05_p95": bool(human_rate_band[0] <= float(np.median(rates_a)) <= human_rate_band[1]),
        "pct_pieces_within_human_rate_band": float(np.mean((rates_a >= human_rate_band[0]) & (rates_a <= human_rate_band[1])) * 100.0),
        "model_type_mix": {k: float(v) for k, v in model_mix.items()},
        "human_test_type_mix": human_mix,
        "type_mix_jsd": jsd_discrete(model_mix, human_mix, ERROR_TYPES),
        "model_recovery_time_beats": {"mean": float(np.mean(rb)), "median": float(np.median(rb)), "p05": float(np.percentile(rb, 5)), "p95": float(np.percentile(rb, 95))},
        "human_test_recovery_beats_p05_p95": human_recovery_band,
        "median_recovery_within_human_p05_p95": bool(human_recovery_band[0] <= float(np.median(rb)) <= human_recovery_band[1]),
        "pct_events_within_human_recovery_band": float(np.mean((rb >= human_recovery_band[0]) & (rb <= human_recovery_band[1])) * 100.0),
        "model_recovery_time_sec": {"mean": float(np.mean(rs)), "median": float(np.median(rs)), "p05": float(np.percentile(rs, 5)), "p95": float(np.percentile(rs, 95))},
        "difficulty_conditioning": {
            "easy_q25_error_rate_per_100": easy,
            "hard_q75_error_rate_per_100": hard,
            "hard_to_easy_ratio": float(hard / max(easy, 1e-6)),
            "spearman_difficulty": float(spearmanr(d, f)[0]),
            "spearman_density": float(spearmanr(np.concatenate(all_density), f)[0]),
            "spearman_leap": float(spearmanr(np.concatenate(all_leap), f)[0]),
            "spearman_hand_span": float(spearmanr(np.concatenate(all_span), f)[0]),
        },
        "note_count_delta_median": float(np.median(note_deltas)),
        "note_count_delta_p25": float(np.percentile(note_deltas, 25)),
        "note_count_delta_p75": float(np.percentile(note_deltas, 75)),
        "n_performances": len(rates),
        "total_mistake_events": int(total_errors),
        "per_piece": per_piece,
    }
    out["passed"] = bool(out["median_rate_within_human_p05_p95"] and out["median_recovery_within_human_p05_p95"] and out["difficulty_conditioning"]["hard_to_easy_ratio"] > 1.2)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["passed", "model_error_rate_per_100", "median_rate_within_human_p05_p95", "pct_pieces_within_human_rate_band", "type_mix_jsd", "model_recovery_time_beats", "median_recovery_within_human_p05_p95", "difficulty_conditioning", "total_mistake_events"]}, indent=2))


if __name__ == "__main__":
    main()
