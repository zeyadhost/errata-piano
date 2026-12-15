"""Seven-test evaluation harness for the published Errata configuration.

Published configuration: errata-14m-30ep-durationw backbone plus the optional
Stage 3 articulation/duration head, composed exactly as infer.py applies it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import infer  # noqa: E402
from harness.blind_ab_app.app import DEFAULT_DB, DEFAULT_MANIFEST, summarize_responses  # noqa: E402
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DATA_RAW, HARNESS_DIR, OUTPUTS_DIR, SPLIT_FILE  # noqa: E402
from piano_perf.emotion import extract_performance_emotion_features  # noqa: E402
import piano_perf.evaluation as evaluation_module
from piano_perf.evaluation import evaluate_predictions_on_split  # noqa: E402
from piano_perf.midi_io import NoteEvent, parse_score_any  # noqa: E402

ALL_TESTS = [
    "score_fidelity",
    "expressive_distance",
    "blind_ab",
    "emotion_controllability",
    "personality_consistency",
    "error_realism",
    "self_evolution",
]

PUBLISHED_BACKBONE = CHECKPOINTS_DIR / "errata-14m-30ep-durationw.pt"
PUBLISHED_ARTICULATION_HEAD = CHECKPOINTS_DIR / "errata-14m-30ep-durationw-articulation-head.pt"
PUBLISHED_PRED_CACHE = OUTPUTS_DIR / "quality14m30stage3_corrected_test_predictions.pkl"
PUBLISHED_EMOTION_CACHE = OUTPUTS_DIR / "harness_emotion_controllability_published.json"
SCALEUP_BUNDLE = DATA_PROCESSED / "scaleup_asap_bundle.pkl"
EMOPIA_CLASSIFIERS = DATA_PROCESSED / "scaleup_emopia_classifiers.pkl"


def verify_frozen_split(split_path: Path = SPLIT_FILE) -> Dict[str, Any]:
    with open(split_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    pieces = obj["pieces"]
    tr, va, te = set(pieces["train"]), set(pieces["val"]), set(pieces["test"])
    assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0
    return {
        "split_file": str(split_path.relative_to(ROOT)),
        "version": obj["version"],
        "sha256": obj.get("sha256", ""),
        "counts": obj["counts"],
        "zero_piece_leakage_verified": True,
    }


def load_scaleup_bundle() -> Dict[str, List[Dict[str, Any]]]:
    with open(SCALEUP_BUNDLE, "rb") as f:
        raw = pickle.load(f)
    out = {}
    for split, items in raw.items():
        fixed = []
        for item in items:
            z = dict(item)
            z["targets"] = z["targets_v2"]
            fixed.append(z)
        out[split] = fixed
    return out


def load_emotion_package() -> Dict[str, Any]:
    with open(EMOPIA_CLASSIFIERS, "rb") as f:
        return pickle.load(f)


def decode_published_predictions(test_items: List[Dict[str, Any]]) -> tuple[List[np.ndarray], str]:
    """Return head-corrected frozen-test predictions, preferring the already measured single-pass cache."""
    if PUBLISHED_PRED_CACHE.exists():
        with open(PUBLISHED_PRED_CACHE, "rb") as f:
            preds = pickle.load(f)
        if len(preds) == len(test_items):
            return preds, str(PUBLISHED_PRED_CACHE.relative_to(ROOT))

    # Clean-checkout fallback. This is intentionally the same decode path as infer.py:
    # cfg 1.6, sigma0 1.0, 12 Euler steps, then the articulation head. CPU is slow but correct.
    model, normalizer, _, ckpt = infer.load_model(PUBLISHED_BACKBONE)
    em = load_emotion_package()
    preds = []
    for idx, item in enumerate(test_items):
        q = int(em["perf_clf"].predict(item["perf_emo_feats"][None, :])[0])
        vat = np.asarray(em["quad_vats"][q], dtype=np.float32)
        txt = np.asarray(em["quad_text_embs_all"][q][0], dtype=np.float32)
        target = infer.predict_piece(
            model, normalizer, item["score_feats"], item["pitches"], vat, txt,
            int(ckpt["hyperparams"].get("ode_steps", 12)), 1.6, 1.0, 42 + idx * 1000,
        )
        notes = [
            NoteEvent(int(p), float(o), float(o + max(0.05, d)), 80, note_id=f"s{i}")
            for i, (p, o, d) in enumerate(zip(item["pitches"], item["score_onsets"], item["score_durs"]))
        ]
        target, _ = infer.apply_articulation_head(
            target, notes, item["score_feats"], item["pitches"], PUBLISHED_ARTICULATION_HEAD
        )
        preds.append(target)
    return preds, "live decode because prediction cache was absent"


@lru_cache(maxsize=1)
def published_metrics() -> Dict[str, Any]:
    bundle = load_scaleup_bundle()
    test_items = bundle["asap_test"]
    preds, pred_source = decode_published_predictions(test_items)
    # The frozen scaleup bundle uses target-v2 semantics: onset deviation in beats,
    # bar-pooled tempo, and beat-domain duration ratios. The legacy evaluator's
    # default reconstruction is target-v1, so substitute the infer.py v2 reconstruction
    # while keeping every harness metric definition unchanged.
    old_reconstruct = evaluation_module.targets_to_performance
    evaluation_module.targets_to_performance = infer.reconstruct
    try:
        metrics = evaluate_predictions_on_split(test_items, preds)
    finally:
        evaluation_module.targets_to_performance = old_reconstruct
    metrics["prediction_source"] = pred_source
    metrics["backbone_checkpoint"] = str(PUBLISHED_BACKBONE.relative_to(ROOT))
    metrics["articulation_head_checkpoint"] = str(PUBLISHED_ARTICULATION_HEAD.relative_to(ROOT))
    return metrics


def score_paths_for_item(item: Dict[str, Any]) -> tuple[Path, Path]:
    piece_dir = DATA_RAW / "asap-dataset" / Path(item["id"]).parent
    return piece_dir / "xml_score.musicxml", piece_dir / "midi_score.mid"


def run_score_fidelity() -> Dict[str, Any]:
    bundle = load_scaleup_bundle()
    item = bundle["asap_test"][0]
    xml_path, midi_path = score_paths_for_item(item)
    xml_notes = parse_score_any(str(xml_path)) if xml_path.exists() else []
    midi_notes = parse_score_any(str(midi_path)) if midi_path.exists() else []
    xml_ok, mid_ok = len(xml_notes) > 10, len(midi_notes) > 10
    m = published_metrics()
    return {
        "test": "score_fidelity",
        "evaluated_model": "errata-14m-30ep-durationw + articulation-head",
        "musicxml_ingestion_ok": xml_ok,
        "musicxml_sample_notes": len(xml_notes),
        "midi_score_ingestion_ok": mid_ok,
        "midi_score_sample_notes": len(midi_notes),
        "asap_test_n_performances": m["n_performances"],
        "score_fidelity_f1": round(m["score_fidelity_f1"], 4),
        "score_anchored_note_f1": round(m["note_f1"], 4),
        "beat_err_median": round(m["beat_err_median"], 4),
        "beat_err_p90": round(m["beat_err_p90"], 4),
        "same_hand_ioi_err_median_beats": round(m["same_hand_ioi_err_median_beats"], 4),
        "onset_error_ms": round(m["onset_error_ms"], 2),
        "threshold": "score_fidelity_f1 >= 0.99, note_f1 >= 0.85, beat_err_median <= 0.35",
        "decision_number": round(min(m["score_fidelity_f1"], m["note_f1"]), 4),
        "caveat": "scaleup bundle has no human insertion/deletion error counts, so note_f1 is score-copy exact by construction",
        "passed": bool(xml_ok and mid_ok and m["score_fidelity_f1"] >= 0.99 and m["note_f1"] >= 0.85 and m["beat_err_median"] <= 0.35),
    }


def run_expressive_distance(calibrated: bool = False) -> Dict[str, Any]:
    model = "errata-14m-30ep-durationw + articulation-head"
    if calibrated:
        floors = json.loads((OUTPUTS_DIR / "human_floor_all_metrics_weighting.json").read_text())
        reference = floors["performance_matched_loo_floor"]
        path = OUTPUTS_DIR / "calibration_frozen.json"
        measured = json.loads(path.read_text())
        lock = json.loads((OUTPUTS_DIR / "calibration_selection.json").read_text())
        if (measured["sha256"] != lock["sha256"] or measured["frozen_test_passes"] != 1
                or measured["split_sha256"] != lock["split_sha256"]
                or lock["split_sha256"] != hashlib.sha256(SPLIT_FILE.read_bytes()).hexdigest()):
            raise ValueError("Calibrated evaluation and selection disagree")
        model = "errata-14m-calibrated"
        checkpoint = CHECKPOINTS_DIR / f"{model}.pt"
        if checkpoint.exists() and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != lock["sha256"]:
            raise ValueError("Local checkpoint differs from the recorded evaluation")
        m = dict(measured["metrics"], n_performances=measured["performances"], n_pieces=measured["pieces"],
                 prediction_source=str(path.relative_to(ROOT)))
    else:
        m = published_metrics()
        href = json.loads((OUTPUTS_DIR / "human_inter_performer_ref.json").read_text())
        reference = {k: href[k] for k in ("vel_mae", "mean_jsd", "mean_ia")}
    jsd_ok = bool(m["mean_jsd"] <= 0.119)
    vel_ok = bool(m["vel_mae"] <= 13.0)
    return {
        "test": "expressive_distance",
        "evaluated_model": model,
        "population": f"frozen ASAP test split ({m['n_performances']} robust aligned performances, {m['n_pieces']} canonical pieces)",
        "prediction_source": m["prediction_source"],
        "human_floor": reference,
        "vel_mae": round(m["vel_mae"], 3),
        "mean_jsd": round(m["mean_jsd"], 4),
        "jsd_velocity": round(m["jsd_velocity"], 4),
        "jsd_duration": round(m["jsd_duration"], 4),
        "jsd_ioi": round(m["jsd_ioi"], 4),
        "jsd_pedal": round(m["jsd_pedal"], 4),
        "mean_ia": round(m["mean_ia"], 4),
        "threshold": "mean_jsd <= 0.119 and velocity MAE <= 13.0",
        "decision_number": round(m["vel_mae"], 3),
        "meets_jsd_target_0119": jsd_ok,
        "meets_vel_mae_target_13": vel_ok,
        "passed": bool(jsd_ok and vel_ok),
    }


def run_blind_ab() -> Dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(HARNESS_DIR / "blind_ab_app" / "test_app.py")],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    m_obj = json.loads(DEFAULT_MANIFEST.read_text()) if DEFAULT_MANIFEST.exists() else {}
    summary = summarize_responses(DEFAULT_DB)
    return {
        "test": "blind_ab",
        "evaluated_model": "errata-14m-30ep-durationw + articulation-head",
        "web_form_app": "harness/blind_ab_app/app.py",
        "manifest_generator_command": "python harness/generate_ab_manifest.py --checkpoint checkpoints/errata-14m-30ep-durationw.pt --articulation-head checkpoints/errata-14m-30ep-durationw-articulation-head.pt --out harness/blind_ab_app/pairs_manifest.json",
        "launch_command": "uvicorn harness.blind_ab_app.app:app --host 0.0.0.0 --port 8080",
        "pairs_manifest": str(DEFAULT_MANIFEST.relative_to(ROOT)),
        "manifest_checkpoint": m_obj.get("checkpoint"),
        "manifest_articulation_head": m_obj.get("articulation_head"),
        "n_model_vs_human_pairs": m_obj.get("n_model_vs_human_pairs", 0),
        "n_human_control_pairs": m_obj.get("n_human_control_pairs", 0),
        "manifest_sha256": m_obj.get("sha256", ""),
        "automated_app_tests_passed": proc.returncode == 0,
        **summary,
        "threshold": ">=30 unique blinded listeners; no fixed numeric model-win threshold",
        "decision_number": summary.get("unique_listeners", 0),
        "passed": False,
        "note": "Blind A/B still has zero listeners; the pipeline can verify protocol and manifest but cannot answer human preference.",
    }


def wilson_ci_95(hits: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = hits / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return p, max(0.0, center - half), min(1.0, center + half)


@torch.no_grad()
def sample_counterfactual_batch(model, normalizer, sf_np, pit_np, vats, txts, seed, sigma_0=1.0, cfg_scale=1.6, steps=12):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = 4
    length = sf_np.shape[0]
    gen = torch.Generator().manual_seed(seed)
    x = (torch.randn((1, length, 5), generator=gen) * sigma_0).repeat(bs, 1, 1).to(device)
    sf_t = torch.from_numpy(np.repeat(sf_np[None, :, :], bs, axis=0)).to(device)
    pit_t = torch.from_numpy(np.repeat(pit_np[None, :].astype(np.int64), bs, axis=0)).to(device)
    pm_t = torch.zeros((bs, length), dtype=torch.bool, device=device)
    v_t = torch.tensor(np.asarray(vats, dtype=np.float32), device=device)
    t_t = torch.tensor(np.asarray(txts, dtype=np.float32), device=device)
    dom_t = torch.zeros(bs, dtype=torch.long, device=device)
    ones = torch.ones(bs, dtype=torch.bool, device=device)
    dt = 1.0 / steps
    for s in range(steps):
        tv = torch.full((bs,), (s + 0.5) * dt, device=device)
        vc = model.forward(x, tv, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, domain_ids=dom_t)
        vu = model.forward(x, tv, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, drop_mask_vat=ones, drop_mask_text=ones, domain_ids=dom_t)
        x = x + dt * (vu + cfg_scale * (vc - vu))
    return normalizer.denormalize(x.cpu().numpy())


def run_emotion_controllability() -> Dict[str, Any]:
    if PUBLISHED_EMOTION_CACHE.exists():
        cached = json.loads(PUBLISHED_EMOTION_CACHE.read_text())
        cached["cache_used"] = True
        return cached

    from sklearn.metrics import accuracy_score, f1_score

    bundle = load_scaleup_bundle()
    em = load_emotion_package()
    model, normalizer, _, _ = infer.load_model(PUBLISHED_BACKBONE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    unique_pieces = []
    seen = set()
    for item in bundle["asap_test"]:
        if item["canonical_piece"] not in seen:
            seen.add(item["canonical_piece"])
            unique_pieces.append(item)

    excerpts = []
    for p_idx, item in enumerate(unique_pieces):
        n = len(item["pitches"])
        starts = [max(0, n // 4 - 64), max(0, (3 * n) // 4 - 64)] if n >= 260 else [0, max(0, n - 128)]
        for e_i, st in enumerate(starts):
            excerpts.append((item, st, min(n, st + 128), p_idx * 10 + e_i))

    req, pred_perf, pred_full = [], [], []
    per_quad_hits = {q: [0, 0] for q in range(4)}
    quad_vats = [em["quad_vats"][q] for q in range(4)]
    quad_txts = [em["quad_text_embs_all"][q][0] for q in range(4)]

    for item, st, en, ex_seed in excerpts:
        sf = item["score_feats"][st:en]
        pit = item["pitches"][st:en].astype(np.int64)
        z = sample_counterfactual_batch(model, normalizer, sf, pit, quad_vats, quad_txts, seed=42 + ex_seed)
        s_notes = [
            NoteEvent(int(p), float(o), float(o + max(0.05, d)), 80, note_id=f"s{i}")
            for i, (p, o, d) in enumerate(zip(pit, item["score_onsets"][st:en], item["score_durs"][st:en]))
        ]
        for q in range(4):
            y = z[q].astype(np.float32)
            y, _ = infer.apply_articulation_head(y, s_notes, sf, pit, PUBLISHED_ARTICULATION_HEAD)
            pn, pp = infer.reconstruct(s_notes, y)
            pf, ff = extract_performance_emotion_features(pn, pp)
            pq_perf = int(em["perf_clf"].predict(pf[None, :])[0])
            pq_full = int(em["full_clf"].predict(ff[None, :])[0])
            req.append(q)
            pred_perf.append(pq_perf)
            pred_full.append(pq_full)
            per_quad_hits[q][1] += 1
            per_quad_hits[q][0] += int(pq_perf == q)

    hits_perf = sum(int(a == b) for a, b in zip(req, pred_perf))
    hits_full = sum(int(a == b) for a, b in zip(req, pred_full))
    acc_p, lo_p, hi_p = wilson_ci_95(hits_perf, len(req))
    acc_f, lo_f, hi_f = wilson_ci_95(hits_full, len(req))
    req_v = [1 if q in (0, 3) else 0 for q in req]
    pred_v = [1 if q in (0, 3) else 0 for q in pred_perf]
    req_a = [1 if q in (0, 1) else 0 for q in req]
    pred_a = [1 if q in (0, 1) else 0 for q in pred_perf]
    result = {
        "test": "emotion_controllability",
        "evaluated_model": "errata-14m-30ep-durationw + articulation-head",
        "chance_4Q": 0.25,
        "n_per_quadrant": len(excerpts),
        "total_generated": len(req),
        "emopia_perf_4q_acc": round(acc_p, 4),
        "emopia_perf_4q_ci95": [round(lo_p, 4), round(hi_p, 4)],
        "emopia_perf_4q_macro_f1": round(float(f1_score(req, pred_perf, average="macro")), 4),
        "valence_binary_acc": round(float(accuracy_score(req_v, pred_v)), 4),
        "arousal_binary_acc": round(float(accuracy_score(req_a, pred_a)), 4),
        "emopia_full_4q_acc": round(acc_f, 4),
        "emopia_full_4q_ci95": [round(lo_f, 4), round(hi_f, 4)],
        "per_quadrant_acc": {f"Q{q+1}": round(per_quad_hits[q][0] / max(per_quad_hits[q][1], 1), 4) for q in range(4)},
        "threshold": "lower 95% Wilson bound for EMOPIA performance-feature 4Q accuracy > chance 0.25",
        "decision_number": round(lo_p, 4),
        "passed": bool(lo_p > 0.25),
        "cache_used": False,
    }
    PUBLISHED_EMOTION_CACHE.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_error_realism() -> Dict[str, Any]:
    """Current post-hoc Stage 4 mistake channel on the published 14M stack."""
    path = OUTPUTS_DIR / "quality14m30stage4_error_realism.json"
    if not path.exists():
        proc = subprocess.run([sys.executable, "scripts/51_stage4_published14m_error_realism.py"], cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"error-realism evaluation failed: {proc.stderr[-1000:]}")
    obj = json.loads(path.read_text())
    return {
        "test": "error_realism",
        "evaluated_model": "errata-14m-30ep-durationw + articulation-head + posthoc Stage 4 mistake channel",
        "parameter_file": obj["parameter_file"],
        "parameter_provenance": obj["parameter_provenance"],
        "model_error_rate_per_100": obj["model_error_rate_per_100"],
        "human_test_error_rate_p05_p95": obj["human_test_error_rate_p05_p95"],
        "median_rate_within_human_p05_p95": obj["median_rate_within_human_p05_p95"],
        "pct_pieces_within_human_rate_band": obj["pct_pieces_within_human_rate_band"],
        "model_type_mix": obj["model_type_mix"],
        "human_test_type_mix": obj["human_test_type_mix"],
        "type_mix_jsd": obj["type_mix_jsd"],
        "model_recovery_time_beats": obj["model_recovery_time_beats"],
        "human_test_recovery_beats_p05_p95": obj["human_test_recovery_beats_p05_p95"],
        "median_recovery_within_human_p05_p95": obj["median_recovery_within_human_p05_p95"],
        "pct_events_within_human_recovery_band": obj["pct_events_within_human_recovery_band"],
        "difficulty_conditioning": obj["difficulty_conditioning"],
        "threshold": "median rate/recovery inside human p05-p95 and hard/easy error ratio > 1.2",
        "decision_number": obj["difficulty_conditioning"]["hard_to_easy_ratio"],
        "passed": obj["passed"],
    }


def stale_stage_result(test: str, filename: str, stage: str, reason: str) -> Dict[str, Any]:
    obj = json.loads((OUTPUTS_DIR / filename).read_text())
    base: Dict[str, Any] = {"test": test, "status": "NOT_RERUN_STALE_STAGE_ARTIFACT", "stale_reason": reason, "source_artifact": f"outputs/{filename}", "passed": None}
    if test == "personality_consistency":
        aa = obj["affect_analysis"]
        base.update(aa)
        base["old_passed"] = bool(aa["affect_retained"] and aa["same_performer_affect_cosine"] > aa["diff_performer_affect_cosine"])
        base["decision_number"] = aa["same_performer_affect_cosine"] - aa["diff_performer_affect_cosine"]
        base["threshold"] = "same_performer_affect_cosine > diff_performer_affect_cosine"
    elif test == "error_realism":
        er = obj["error_realism"]
        base.update(er)
        base["never_minimized_in_loss"] = obj["never_minimized_in_loss"]
        base["old_passed"] = bool(er["median_rate_within_human_p05_p95"] and er["median_recovery_within_human_p05_p95"] and er["difficulty_conditioning"]["hard_to_easy_ratio"] > 1.2)
        base["decision_number"] = er["difficulty_conditioning"]["hard_to_easy_ratio"]
        base["threshold"] = "median rate/recovery inside human p05-p95 and hard/easy error ratio > 1.2"
    elif test == "self_evolution":
        rounds = obj["rounds"]
        r0, rl = rounds[0], rounds[-1]
        base.update({
            "num_rounds": len(rounds) - 1,
            "round0_test_composite": round(r0["test_composite_score"], 4),
            "final_test_composite": round(rl["test_composite_score"], 4),
            "delta_test_composite": round(rl["test_composite_score"] - r0["test_composite_score"], 4),
            "forgetting_delta_jsd": round(rl["forgetting_delta_jsd"], 4),
            "forgetting_delta_vel_mae": round(rl["forgetting_delta_vel_mae"], 3),
            "decision_number": round(rl["forgetting_delta_jsd"], 4),
            "threshold": ">=3 rounds and forgetting_delta_jsd <= 0.02",
            "old_passed": bool(len(rounds) - 1 >= 3 and rl["forgetting_delta_jsd"] <= 0.02),
        })
    base["stage_dependency"] = stage
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description="Errata seven-test evaluation harness")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--test", choices=ALL_TESTS)
    parser.add_argument("--calibrated", action="store_true", help="Read the calibrated single-pass expressive distance result")
    args = parser.parse_args()
    if args.calibrated and (args.all or args.test != "expressive_distance"):
        parser.error("--calibrated requires --test expressive_distance")
    selected = ALL_TESTS if (args.all or not args.test) else [args.test]
    t0 = time.time()
    split_check = verify_frozen_split(SPLIT_FILE)
    print(f"Verified frozen split: {split_check['version']} zero_leakage={split_check['zero_piece_leakage_verified']}")

    if args.calibrated:
        print(json.dumps(run_expressive_distance(calibrated=True), indent=2))
        return

    results: Dict[str, Any] = {"split_verification": split_check, "published_configuration": {"backbone": str(PUBLISHED_BACKBONE.relative_to(ROOT)), "articulation_head": str(PUBLISHED_ARTICULATION_HEAD.relative_to(ROOT)), "decode": "cfg 1.6, sigma0 1.0, 12 Euler steps, seed 42 rule; head composed as infer.py"}, "tests": {}}
    for name in selected:
        print(f"\n--- Running Harness Test: {name} ---")
        if name == "score_fidelity":
            res = run_score_fidelity()
        elif name == "expressive_distance":
            res = run_expressive_distance()
        elif name == "blind_ab":
            res = run_blind_ab()
        elif name == "emotion_controllability":
            res = run_emotion_controllability()
        elif name == "personality_consistency":
            res = stale_stage_result(name, "stage3_results.json", "stage3_affect", "published backbone has no recurrent affect or performer-identity module")
        elif name == "error_realism":
            res = run_error_realism()
        elif name == "self_evolution":
            res = stale_stage_result(name, "stage5_results.json", "stage5_self_evolution", "published backbone has no critic/LoRA self-evolution stack")
        else:
            raise ValueError(name)
        results["tests"][name] = res
        print(json.dumps(res, indent=2))

    results["harness_wall_clock_sec"] = round(time.time() - t0, 2)
    out_json = HARNESS_DIR / "harness_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nHarness results written to {out_json} ({results['harness_wall_clock_sec']:.1f}s)")


if __name__ == "__main__":
    main()
