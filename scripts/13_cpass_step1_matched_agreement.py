"""Closing Pass STEP 1: Matched-Note Agreement & Contour Direction Accuracy (Model vs 144 Human Pairs).

Tests whether the model is genuinely playing the piece's phrasing or only matching marginal histograms:
  - pearson_vel_r       : Pearson r between predicted & reference MIDI velocity on matched score notes
  - pearson_ioi_r       : Pearson r between consecutive matched-note IOIs (in beats, tempo-invariant)
  - pearson_dur_r       : Pearson r between matched note durations in beat units (key-release dur / bar_spb)
  - vel_contour_dir_acc : sign agreement on consecutive matched-note velocity changes (sign(d_pred) == sign(d_ref))
  - ioi_contour_dir_acc : sign agreement on consecutive matched-note IOI changes
  - vel_r2              : linear-fit R^2 (OLS regression vel_ref ~ a * vel_pred + b) on matched notes

Computed per piece/pair, then averaged across the 26 test pieces (and 144 human pairs across 22 paired pieces
as the empirical human ceiling — NOT 1.0!).
GATE: if pearson_vel_r < 0.15, abstract must state expression is distributionally matched but not phrase-matched.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DATA_RAW, DEFAULT_SEED, OUTPUTS_DIR, seed_everything
from piano_perf.emotion import CachedSentenceEncoder
from piano_perf.evaluation import item_to_score_notes, load_asap_score_alignment_map, predict_full_piece_batched
from piano_perf.midi_io import parse_midi_performance
from piano_perf.models.stage1_baseline import ScoreTokenizer, Stage1BaselineTransformer, TargetQuantizer
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 8 or float(np.std(a)) < 1e-8 or float(np.std(b)) < 1e-8:
        return 0.0
    r, _ = pearsonr(a, b)
    return float(r) if np.isfinite(r) else 0.0


def contour_direction_acc(a: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> float:
    """Sign agreement on consecutive changes (excluding exact-zero reference ties to avoid flat-tie inflation)."""
    if len(a) < 4:
        return 0.0
    da = np.diff(a)
    db = np.diff(b)
    active = np.abs(db) > eps
    if int(active.sum()) < 4:
        active = np.ones_like(db, dtype=bool)
    return float(np.mean(np.sign(da[active]) == np.sign(db[active])))


def linear_fit_r2(pred: np.ndarray, ref: np.ndarray) -> float:
    """OLS linear-fit R^2 of ref ~ a * pred + b (equals r^2 for 1D OLS when finite)."""
    r = safe_pearson(pred, ref)
    return float(r * r)


def compute_matched_agreement_arrays(
    score_onsets: np.ndarray,
    vel_a: np.ndarray,
    vel_b: np.ndarray,
    on_a_sec: np.ndarray,
    on_b_sec: np.ndarray,
    dur_a_beats: np.ndarray,
    dur_b_beats: np.ndarray,
) -> Dict[str, float]:
    # Compute beat-normalized IOIs between consecutive matched notes (dividing by median piece spb so tempo cancels)
    db = np.diff(score_onsets)
    spb_a = float(np.median(np.diff(on_a_sec)[db > 0.1] / db[db > 0.1])) if np.any(db > 0.1) else 0.5
    spb_b = float(np.median(np.diff(on_b_sec)[db > 0.1] / db[db > 0.1])) if np.any(db > 0.1) else 0.5
    ioi_a = np.clip(np.diff(on_a_sec) / max(spb_a, 0.1), 0.0, 8.0)
    ioi_b = np.clip(np.diff(on_b_sec) / max(spb_b, 0.1), 0.0, 8.0)

    r_vel = safe_pearson(vel_a, vel_b)
    r_ioi = safe_pearson(ioi_a, ioi_b)
    r_dur = safe_pearson(dur_a_beats, dur_b_beats)
    c_vel = contour_direction_acc(vel_a, vel_b, eps=0.5)   # >= 1 MIDI step change in reference
    c_ioi = contour_direction_acc(ioi_a, ioi_b, eps=0.01)  # >= 0.01 beat IOI change in reference
    r2_vel = linear_fit_r2(vel_a, vel_b)
    return {
        "pearson_vel_r": r_vel,
        "pearson_ioi_r": r_ioi,
        "pearson_dur_r": r_dur,
        "vel_contour_dir_acc": c_vel,
        "ioi_contour_dir_acc": c_ioi,
        "vel_r2": r2_vel,
    }


def aggregate_per_piece(per_perf_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Average per canonical piece first, then report mean +/- SD across unique test pieces."""
    by_p: Dict[str, List[Dict[str, Any]]] = {}
    for r in per_perf_rows:
        by_p.setdefault(r["canonical_piece"], []).append(r)
    keys = ["pearson_vel_r", "pearson_ioi_r", "pearson_dur_r", "vel_contour_dir_acc", "ioi_contour_dir_acc", "vel_r2"]
    out: Dict[str, Any] = {"n_pieces": len(by_p), "n_evals": len(per_perf_rows)}
    for k in keys:
        p_means = np.array([float(np.mean([x[k] for x in lst])) for lst in by_p.values()], dtype=np.float64)
        out[k] = round(float(np.mean(p_means)), 4)
        out[f"{k}_std"] = round(float(np.std(p_means)), 4)
    return out


async def main() -> None:
    spec = importlib.util.spec_from_file_location("s08", Path(__file__).resolve().parent / "08_step2_3_duration_and_data_policy.py")
    s08 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s08)

    t0 = time.time()
    seed_everything(DEFAULT_SEED)
    asap_dir = next(DATA_RAW.glob("*asap*"))
    meta = pd.read_csv(asap_dir / "metadata.csv")
    pf_map = dict(zip(meta["midi_performance"].astype(str), meta["parangonada_data_folder"].astype(str)))

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(DATA_PROCESSED / "asap_decoupled_v2.pkl", "rb") as f:
        v2_map = pickle.load(f)
    test_items = bundle["asap_test"]
    for it in test_items:
        it["targets_v2"] = v2_map[it["id"]]

    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf = em_pkg["perf_clf"]
    quad_vats, quad_texts = em_pkg["quad_vats"], em_pkg["quad_texts"]
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs = {q: text_enc.encode([quad_texts[q][0]])[0] for q in range(4)}

    # =========================================================================
    # 1. Human Inter-Performer Ceiling (144 ASAP test pairs across paired pieces)
    # =========================================================================
    print("=== Computing Matched-Note Agreement on 144 Human-to-Human ASAP Test Pairs ===")
    align_maps = {}
    key_rel_dur_maps = {}
    by_piece = {}
    for it in test_items:
        am = load_asap_score_alignment_map(asap_dir, pf_map[it["id"]])
        align_maps[it["id"]] = am
        rn, _, _ = parse_midi_performance(it["midi_performance_path"])
        by_p_m: Dict[int, List[Tuple[float, float]]] = {}
        for n in rn:
            by_p_m.setdefault(n.pitch, []).append((n.onset, max(0.015, n.offset - n.onset)))
        by_p_arr = {p: (np.array([x[0] for x in v]), np.array([x[1] for x in v])) for p, v in by_p_m.items()}
        # Estimate smooth bar tempo for this performance from v2 targets
        med_spb = float(np.median(np.exp(it["targets_v2"][:, 0])))
        kr_map = {}
        for k_pos, d_info in am["matched"].items():
            p = int(d_info["pitch"]); on_s = float(d_info["onset_sec"]); dur_s = float(d_info["duration_sec"])
            if p in by_p_arr:
                ons, durs = by_p_arr[p]
                j = int(np.argmin(np.abs(ons - on_s)))
                if abs(ons[j] - on_s) <= 0.08:
                    dur_s = float(durs[j])
            kr_map[k_pos] = dur_s / max(med_spb, 0.1)  # duration in beat units!
        key_rel_dur_maps[it["id"]] = kr_map
        by_piece.setdefault(it["canonical_piece"], []).append(it)

    human_pair_rows = []
    human_by_piece: Dict[str, List[Dict[str, float]]] = {}
    for cp, grp in sorted(by_piece.items()):
        if len(grp) < 2:
            continue
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                a, b = grp[i], grp[j]
                ma, mb = align_maps[a["id"]], align_maps[b["id"]]
                common = sorted(ma["matched_keys"] & mb["matched_keys"])
                if len(common) < 16:
                    continue
                sb = np.array([ma["matched"][k]["onset_beat"] for k in common], dtype=np.float64)
                va = np.array([ma["matched"][k]["velocity"] for k in common], dtype=np.float64)
                vb = np.array([mb["matched"][k]["velocity"] for k in common], dtype=np.float64)
                oa = np.array([ma["matched"][k]["onset_sec"] for k in common], dtype=np.float64)
                ob = np.array([mb["matched"][k]["onset_sec"] for k in common], dtype=np.float64)
                da = np.array([key_rel_dur_maps[a["id"]][k] for k in common], dtype=np.float64)
                db = np.array([key_rel_dur_maps[b["id"]][k] for k in common], dtype=np.float64)
                m = compute_matched_agreement_arrays(sb, va, vb, oa, ob, da, db)
                m["canonical_piece"] = cp
                human_pair_rows.append(m)
                human_by_piece.setdefault(cp, []).append(m)

    human_agg = aggregate_per_piece(human_pair_rows)
    print("HUMAN CEILING (144 pairs):", json.dumps(human_agg))

    # Helper for model-vs-human matched agreement + percentile inside human distribution
    def eval_model_agreement(name: str, ckpt_rel: str, preds_v2_list: List[np.ndarray], is_v2: bool = True) -> Dict[str, Any]:
        rows_m = []
        for it, pred_t in zip(test_items, preds_v2_list):
            sn = item_to_score_notes(it)
            ref_t = it["targets_v2"]
            if is_v2:
                pn, _ = s08.reconstruct_decoupled_performance(sn, pred_t)
                rn, _ = s08.reconstruct_decoupled_performance(sn, ref_t)
                dur_p_b = np.maximum(0.05, it["score_durs"]) * np.exp(np.clip(pred_t[:, 2], -3.2, 2.8))
                dur_r_b = np.maximum(0.05, it["score_durs"]) * np.exp(np.clip(ref_t[:, 2], -3.2, 2.8))
            else:
                from piano_perf.midi_io import targets_to_performance
                pn, _ = targets_to_performance(sn, pred_t)
                rn, _ = s08.reconstruct_decoupled_performance(sn, ref_t)
                dur_p_b = np.maximum(0.05, it["score_durs"]) * np.exp(np.clip(pred_t[:, 2], -2.0, 2.0))
                dur_r_b = np.maximum(0.05, it["score_durs"]) * np.exp(np.clip(ref_t[:, 2], -3.2, 2.8))
            # Match note-for-note by score index (pn/rn are in score order before sorting? Sort back by note_id s0..sN-1!)
            pn_by = {n.note_id: n for n in pn}
            rn_by = {n.note_id: n for n in rn}
            on_p = np.array([pn_by[f"s{k}"].onset for k in range(len(sn))], dtype=np.float64)
            on_r = np.array([rn_by[f"s{k}"].onset for k in range(len(sn))], dtype=np.float64)
            vel_p = np.clip(pred_t[:, 3] * 127.0, 1.0, 127.0)
            vel_r = np.clip(ref_t[:, 3] * 127.0, 1.0, 127.0)
            m = compute_matched_agreement_arrays(it["score_onsets"], vel_p, vel_r, on_p, on_r, dur_p_b, dur_r_b)
            m["canonical_piece"] = it["canonical_piece"]
            rows_m.append(m)

        agg = aggregate_per_piece(rows_m)
        # Percentile of model's velocity r inside same-piece human distribution (higher = closer to human ceiling!)
        pooled_h_r = np.array([x["pearson_vel_r"] for x in human_pair_rows], dtype=np.float64)
        pcts = []
        for r_row in rows_m:
            h_vals = np.array([x["pearson_vel_r"] for x in human_by_piece.get(r_row["canonical_piece"], [])], dtype=np.float64)
            ref_a = h_vals if len(h_vals) >= 2 else pooled_h_r
            pcts.append(100.0 * (np.sum(ref_a < r_row["pearson_vel_r"]) + 0.5 * np.sum(ref_a == r_row["pearson_vel_r"])) / len(ref_a))
        agg["vel_r_pct_in_human"] = round(float(np.mean(pcts)), 1)
        agg["model"] = name
        agg["checkpoint"] = ckpt_rel
        agg["passes_vel_r_gate_015"] = bool(agg["pearson_vel_r"] >= 0.15)
        return agg

    all_rows = [
        {"model": "human_ceiling_144_pairs", "checkpoint": "asap_test_144_human_pairs", "vel_r_pct_in_human": 50.0, "passes_vel_r_gate_015": True, **human_agg}
    ]

    # 2. Evaluate Stage 1 Baseline (8.6k) for reference
    print("Evaluating Stage 1 (8.6k) matched-note agreement...")
    ck1 = torch.load(CHECKPOINTS_DIR / "stage1_baseline_8k.pt", map_location="cpu", weights_only=False)
    hp1 = ck1["hyperparams"]; q1 = TargetQuantizer.from_state_dict(ck1["quantizer"])
    m1 = Stage1BaselineTransformer(d_model=hp1["d_model"], nhead=hp1["nhead"], num_layers=hp1["num_layers"], dim_feedforward=hp1["dim_feedforward"], dropout=hp1["dropout"], bin_counts=hp1["bins"])
    m1.load_state_dict(ck1["model_state"]); m1.eval()
    p1 = []
    for it in test_items:
        def _b1(sf_b, pit_b, pm_b, _st):
            toks = np.stack([ScoreTokenizer.encode(sf_b[k], pit_b[k]) for k in range(len(sf_b))], axis=0)
            with torch.no_grad():
                return m1.predict_continuous(torch.from_numpy(toks), q1, pad_mask=torch.from_numpy(pm_b), temperature=0.0)
        p1.append(predict_full_piece_batched(it, _b1, window_len=128, stride=96))
    all_rows.append(eval_model_agreement("stage1_baseline_8k", "checkpoints/stage1_baseline_8k.pt", p1, is_v2=False))

    # 3. Evaluate Pass-Two Primary Model (Stage 2 v2 ASAP + MAESTRO, cfg=1.60, sigma0=1.00, source_id=0)
    #    PLUS also evaluate deterministic mean-flow (sigma0=0.0, cfg=1.60) to separate stochastic variance from phrase-level signal!
    print("Evaluating Stage 2 v2 Primary (ASAP + MAESTRO, cfg=1.60, sigma0=1.00 AND sigma0=0.00 deterministic mean)...")
    ck2 = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v2.pt", map_location="cpu", weights_only=False)
    hp2 = ck2["hyperparams"]; norm2 = TargetNormalizer.from_state_dict(ck2["normalizer"])
    sel_cfg = float(ck2["selected_cfg_scale"]); sel_sig = float(ck2["selected_sigma_0"])
    m2 = Stage2CFMModel(d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"], dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0)
    m2.load_state_dict(ck2["model_state"]); m2.eval()

    for tag, sig_eval in [("stage2_v2_asap_maestro_stochastic", sel_sig), ("stage2_v2_asap_maestro_mean_ode", 0.0)]:
        preds = []
        for idx_i, it in enumerate(test_items):
            q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
            v_np = np.array(quad_vats[q_i], dtype=np.float32); t_np = quad_text_embs[q_i].astype(np.float32)
            def _b2(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np, _sg=sig_eval):
                return s08.sample_v2_batch(
                    m2, norm2, sf_b, pit_b, pm_b, _v, _t,
                    mode="both_on", num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=_sg,
                    seed=DEFAULT_SEED + _i * 1000 + b_st[0],
                )
            preds.append(predict_full_piece_batched(it, _b2, window_len=128, stride=96))
        all_rows.append(eval_model_agreement(tag, "checkpoints/stage2_cfm_v2.pt", preds, is_v2=True))

    # 4. Also check ASAP-only v2 checkpoint for comparison
    ck2a = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v2_asap_only.pt", map_location="cpu", weights_only=False)
    m2a = Stage2CFMModel(d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"], dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0)
    m2a.load_state_dict(ck2a["model_state"]); m2a.eval()
    p2a = []
    for idx_i, it in enumerate(test_items):
        q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
        v_np = np.array(quad_vats[q_i], dtype=np.float32); t_np = quad_text_embs[q_i].astype(np.float32)
        def _b2a(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np):
            return s08.sample_v2_batch(m2a, norm2, sf_b, pit_b, pm_b, _v, _t, mode="both_on", num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=sel_sig, seed=DEFAULT_SEED + _i * 1000 + b_st[0])
        p2a.append(predict_full_piece_batched(it, _b2a, window_len=128, stride=96))
    all_rows.append(eval_model_agreement("stage2_v2_asap_only", "checkpoints/stage2_cfm_v2_asap_only.pt", p2a, is_v2=True))

    out_path = OUTPUTS_DIR / "cpass_step1_matched_agreement.json"
    out_path.write_text(json.dumps({"wall_clock_sec": round(time.time() - t0, 1), "rows": all_rows}, indent=2), encoding="utf-8")

    tbl = qualia.table("cpass-step1-matched-agreement", title="Closing Pass Step 1: Matched-note Pearson correlations (vel/IOI/beat-dur), contour direction accuracy, and velocity R^2 vs 144 human pairs")
    rec = await tbl.write(all_rows, row_ids=[r["model"] for r in all_rows])
    print("\n=== CLOSING PASS STEP 1: MATCHED-NOTE AGREEMENT TABLE ===")
    for r in all_rows:
        print(
            f"{r['model']:34s} | vel_r={r['pearson_vel_r']:.4f} (R2={r['vel_r2']:.4f}) | "
            f"ioi_r={r['pearson_ioi_r']:.4f} | dur_r={r['pearson_dur_r']:.4f} | "
            f"vel_dir={r['vel_contour_dir_acc']:.4f} | ioi_dir={r['ioi_contour_dir_acc']:.4f} | "
            f"vel_r_pct={r['vel_r_pct_in_human']:4.1f}% | gate>=0.15:{r['passes_vel_r_gate_015']}"
        )
    print("Recorded table:", rec)


if __name__ == "__main__":
    asyncio.run(main())
