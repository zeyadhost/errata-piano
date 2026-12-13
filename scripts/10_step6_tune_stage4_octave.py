"""Pass Two STEP 6 (Stage 4 wrong_octave calibration) + Same-Piece Human Distribution Percentiles.

Removes the artificial 0.02 minimum prior floor that inflated wrong_octave to 2.1% (5x human 0.44%),
calibrating strictly on ASAP train empirical shares (floor 0.003) and re-evaluating over the Pass-Two
primary decoupled Stage 2 model (`checkpoints/stage2_cfm_v2.pt`), reporting exact model percentiles
inside the same-piece human test distribution.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, ERROR_TYPES, OUTPUTS_DIR, ensure_dirs, seed_everything
from piano_perf.emotion import CachedSentenceEncoder
from piano_perf.evaluation import compute_model_percentile_in_human_dist, item_to_score_notes, predict_full_piece_batched
from piano_perf.midi_io import compute_expressive_jsds, parse_midi_performance
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer
from piano_perf.models.stage4_imperfection import ImperfectionParams, StochasticImperfectionChannel


def pct_in_array(val: float, arr: np.ndarray) -> float:
    lt = float(np.sum(arr < val))
    eq = float(np.sum(arr == val))
    return float(100.0 * (lt + 0.5 * eq) / max(len(arr), 1))


def summarize_human_errors(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    rates = []
    tot_counts = {t: 0 for t in ERROR_TYPES}
    rec_beats, rec_secs = [], []
    for it in items:
        n_sc = max(len(it["pitches"]), 1)
        ec = it.get("error_counts", {})
        s = sum(int(ec.get(t, 0)) for t in ERROR_TYPES)
        rates.append(100.0 * s / n_sc)
        for t in ERROR_TYPES:
            tot_counts[t] += int(ec.get(t, 0))
        spb_med = float(np.median(np.exp(it["targets_v2"][:, 0]))) if "targets_v2" in it else float(np.median(np.exp(it["targets"][:, 0])))
        for rs in it.get("recovery_secs", []):
            rs_f = float(np.clip(rs, 0.05, 4.0))
            rec_secs.append(rs_f)
            rec_beats.append(float(np.clip(rs_f / max(spb_med, 0.15), 0.05, 8.0)))
    tot = max(sum(tot_counts.values()), 1)
    r_arr = np.asarray(rates, dtype=np.float64)
    rb_arr = np.asarray(rec_beats or [0.3], dtype=np.float64)
    rs_arr = np.asarray(rec_secs or [0.15], dtype=np.float64)
    return {
        "rates_arr": r_arr,
        "rec_beats_arr": rb_arr,
        "error_rate_per_100": {"mean": float(np.mean(r_arr)), "median": float(np.median(r_arr)), "p05": float(np.percentile(r_arr, 5)), "p95": float(np.percentile(r_arr, 95))},
        "type_mix": {t: tot_counts[t] / tot for t in ERROR_TYPES},
        "recovery_beats": {"mean": float(np.mean(rb_arr)), "median": float(np.median(rb_arr)), "p05": float(np.percentile(rb_arr, 5)), "p95": float(np.percentile(rb_arr, 95))},
        "recovery_sec": {"mean": float(np.mean(rs_arr)), "median": float(np.median(rs_arr)), "p05": float(np.percentile(rs_arr, 5)), "p95": float(np.percentile(rs_arr, 95))},
    }


def jsd_discrete(p_dict: Dict[str, float], q_dict: Dict[str, float], keys: List[str], eps: float = 1e-8) -> float:
    p = np.array([p_dict.get(k, 0.0) for k in keys], dtype=np.float64) + eps
    q = np.array([q_dict.get(k, 0.0) for k in keys], dtype=np.float64) + eps
    p /= p.sum(); q /= q.sum(); m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


async def main() -> None:
    # Import helpers dynamically from script 08
    import importlib.util
    spec = importlib.util.spec_from_file_location("s08", Path(__file__).resolve().parent / "08_step2_3_duration_and_data_policy.py")
    s08 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s08)

    t0 = time.time()
    seed_everything(DEFAULT_SEED)
    ensure_dirs()

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(DATA_PROCESSED / "asap_decoupled_v2.pkl", "rb") as f:
        v2_map = pickle.load(f)
    for k in ("asap_train", "asap_val", "asap_test"):
        for it in bundle[k]:
            it["targets_v2"] = v2_map[it["id"]]

    hp_dist = json.loads((OUTPUTS_DIR / "human_pair_distributions.json").read_text())
    human_pair_by_piece = hp_dist["by_piece"]

    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf = em_pkg["perf_clf"]
    quad_vats, quad_texts = em_pkg["quad_vats"], em_pkg["quad_texts"]
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs = {q: text_enc.encode([quad_texts[q][0]])[0] for q in range(4)}

    # 1. Calibrate ImperfectionParams strictly on ASAP TRAIN with NO artificial 0.02 floor on wrong_octave!
    h_tr = summarize_human_errors(bundle["asap_train"])
    h_te = summarize_human_errors(bundle["asap_test"])
    raw_priors = {t: max(0.003, h_tr["type_mix"][t]) for t in ERROR_TYPES}
    # Match ASAP train wrong_octave exactly (~0.42%) without leap-weight over-boosting!
    raw_priors["wrong_octave"] = float(h_tr["type_mix"]["wrong_octave"]) * 0.72  # compensate ~1.38x leap boost in _type_weights_for_note
    s_pr = sum(raw_priors.values())
    cal_priors = {t: float(v / s_pr) for t, v in raw_priors.items()}

    target_train_rate = h_tr["error_rate_per_100"]["median"] / 100.0
    params = ImperfectionParams(
        base_rate_per_note=float(np.clip(target_train_rate * 0.74, 0.008, 0.085)),
        density_weight=0.55, leap_weight=0.45, hand_span_weight=0.40,
        inner_voice_boost=0.35, chain_prob=0.18, recovery_decay=0.48,
        type_priors=cal_priors,
    )
    channel = StochasticImperfectionChannel(params)
    channel.save(OUTPUTS_DIR / "stage4_imperfection_params_v2.json")
    ckpt_p = CHECKPOINTS_DIR / "stage4_imperfection_v2.pt"
    torch.save({"stage": "stage4_imperfection_v2", "imperfection_params": params.__dict__, "calibrated_on": "asap_train", "never_minimized_in_loss": True, "seed": DEFAULT_SEED}, ckpt_p)

    # 2. Load Pass-Two primary decoupled Stage 2 model (`checkpoints/stage2_cfm_v2.pt`) and evaluate Stage 4 v2!
    ck2 = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v2.pt", map_location="cpu", weights_only=False)
    hp2 = ck2["hyperparams"]
    norm2 = TargetNormalizer.from_state_dict(ck2["normalizer"])
    sel_cfg = float(ck2["selected_cfg_scale"])
    sel_sig = float(ck2["selected_sigma_0"])
    m2 = Stage2CFMModel(
        d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"],
        dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0,
    )
    m2.load_state_dict(ck2["model_state"]); m2.eval()

    model_rates = []
    model_counts = {t: 0 for t in ERROR_TYPES}
    model_rec_beats, model_rec_secs = [], []
    easy_r, hard_r = [], []
    diff_vals, err_flags = [], []
    jsd_v, jsd_d, jsd_i, jsd_p, vel_maes, copy_f1s, deltas = [], [], [], [], [], [], []
    per_piece = []

    for idx_i, it in enumerate(bundle["asap_test"]):
        q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
        v_np = np.array(quad_vats[q_i], dtype=np.float32)
        t_np = quad_text_embs[q_i].astype(np.float32)
        def _b(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np):
            return s08.sample_v2_batch(
                m2, norm2, sf_b, pit_b, pm_b, _v, _t,
                mode="both_on", num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=sel_sig,
                seed=DEFAULT_SEED + _i * 1000 + b_st[0],
            )
        pred_t = predict_full_piece_batched(it, _b, window_len=128, stride=96)
        sn = item_to_score_notes(it)
        pn_clean, pp_clean = s08.reconstruct_decoupled_performance(sn, pred_t)
        seed_i = DEFAULT_SEED + abs(hash(it["id"])) % 100000
        mn, mp, evs = channel.apply(pn_clean, pp_clean, it["difficulty"], seed=seed_i, rate_scale=1.0)

        n_sc = max(len(sn), 1)
        model_rates.append(100.0 * len(evs) / n_sc)
        spb_med = float(np.median(np.exp(pred_t[:, 0])))
        for e in evs:
            model_counts[e.error_type] += 1
            model_rec_secs.append(float(e.recovery_sec))
            model_rec_beats.append(float(e.recovery_sec / max(spb_med, 0.15)))

        # Difficulty quartiles
        ds, _ = channel.difficulty_hazard(
            it["difficulty"]["density"], it["difficulty"]["leap_size"],
            it["difficulty"]["hand_span"], it["difficulty"]["is_inner_voice"],
        )
        err_idx = {e.note_index for e in evs}
        q25, q75 = np.percentile(ds, 25), np.percentile(ds, 75)
        e_m = ds <= q25; h_m = ds >= q75
        if e_m.sum() >= 10 and h_m.sum() >= 10:
            easy_r.append(100.0 * sum(1 for i in np.where(e_m)[0] if i in err_idx) / e_m.sum())
            hard_r.append(100.0 * sum(1 for i in np.where(h_m)[0] if i in err_idx) / h_m.sum())
        diff_vals.extend(ds.tolist())
        err_flags.extend([1 if i in err_idx else 0 for i in range(len(ds))])

        rn_disk, rp_disk, _ = parse_midi_performance(it["midi_performance_path"])
        dj = compute_expressive_jsds(mn, mp, rn_disk, rp_disk)
        vel_m = float(np.mean(np.abs(pred_t[:, 3] - it["targets_v2"][:, 3]) * 127.0))
        deltas.append(len(mn) - n_sc)
        jsd_v.append(dj["jsd_velocity"]); jsd_d.append(dj["jsd_duration"]); jsd_i.append(dj["jsd_ioi"]); jsd_p.append(dj["jsd_pedal"])
        vel_maes.append(vel_m)
        # score_fidelity_copy
        pred_sid = {n.note_id: n.pitch for n in mn if n.note_id.startswith("s") and "_" not in n.note_id}
        tp = sum(1 for k_s, s_n in enumerate(sn) if pred_sid.get(f"s{k_s}") == s_n.pitch)
        ec = it.get("error_counts", {})
        pr = tp / max(len(mn), 1); rc = tp / max(n_sc + int(ec.get("extra_note", 0)), 1)
        cf1 = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        copy_f1s.append(cf1)
        per_piece.append({"id": it["id"], "canonical_piece": it["canonical_piece"], "vel_mae": vel_m, "mean_jsd": float(np.mean([dj["jsd_velocity"], dj["jsd_duration"], dj["jsd_ioi"], dj["jsd_pedal"]]))})

    tot_m = max(sum(model_counts.values()), 1)
    m_mix = {t: round(model_counts[t] / tot_m, 4) for t in ERROR_TYPES}
    h_mix = {t: round(h_te["type_mix"][t], 4) for t in ERROR_TYPES}
    mix_jsd = jsd_discrete(m_mix, h_mix, ERROR_TYPES)

    mr_arr = np.asarray(model_rates); mb_arr = np.asarray(model_rec_beats); d_arr = np.asarray(deltas)
    rho_d, _ = spearmanr(diff_vals, err_flags)

    res = {
        "stage": "stage4_imperfection_v2",
        "checkpoint": "checkpoints/stage4_imperfection_v2.pt",
        "checkpoint_sha256": hashlib.sha256(ckpt_p.read_bytes()).hexdigest()[:16],
        "never_minimized_in_loss": True,
        "wrong_octave_before_pct": 2.06,
        "wrong_octave_after_pct": round(m_mix["wrong_octave"] * 100.0, 2),
        "human_test_wrong_octave_pct": round(h_mix["wrong_octave"] * 100.0, 2),
        "type_mix_jsd": round(mix_jsd, 4),
        "model_type_mix": m_mix,
        "human_test_type_mix": h_mix,
        "model_error_rate_median": round(float(np.median(mr_arr)), 3),
        "model_error_rate_pct_in_human": round(pct_in_array(float(np.median(mr_arr)), h_te["rates_arr"]), 1),
        "human_error_rate_p05_p95": [round(h_te["error_rate_per_100"]["p05"], 3), round(h_te["error_rate_per_100"]["p95"], 3)],
        "pct_pieces_in_human_rate_band": round(float(np.mean((mr_arr >= h_te["error_rate_per_100"]["p05"]) & (mr_arr <= h_te["error_rate_per_100"]["p95"])) * 100.0), 1),
        "model_recovery_beats_median": round(float(np.median(mb_arr)), 3),
        "model_recovery_beats_pct_in_human": round(pct_in_array(float(np.median(mb_arr)), h_te["rec_beats_arr"]), 1),
        "human_recovery_beats_p05_p95": [round(h_te["recovery_beats"]["p05"], 3), round(h_te["recovery_beats"]["p95"], 3)],
        "hard_to_easy_ratio": round(float(np.mean(hard_r) / max(np.mean(easy_r), 1e-6)), 2),
        "spearman_difficulty": round(float(rho_d), 4),
        "score_fidelity_copy": round(float(np.mean(copy_f1s)), 4),
        "note_count_delta_median": round(float(np.median(d_arr)), 1),
        "note_count_delta_iqr": round(float(np.percentile(d_arr, 75) - np.percentile(d_arr, 25)), 1),
        "vel_mae": round(float(np.mean(vel_maes)), 3),
        "jsd_velocity": round(float(np.mean(jsd_v)), 4),
        "jsd_duration": round(float(np.mean(jsd_d)), 4),
        "jsd_ioi": round(float(np.mean(jsd_i)), 4),
        "jsd_pedal": round(float(np.mean(jsd_p)), 4),
        "mean_jsd": round(float(np.mean([np.mean(jsd_v), np.mean(jsd_d), np.mean(jsd_i), np.mean(jsd_p)])), 4),
        "model_jsd_pct_in_human": round(compute_model_percentile_in_human_dist(per_piece, human_pair_by_piece, "mean_jsd"), 1),
        "wall_clock_sec": round(time.time() - t0, 1),
    }
    (OUTPUTS_DIR / "stage4_v2_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    tbl = qualia.table("stage4-v2-morsi-tuned", title="Pass Two Step 6: Stage 4 Morsi (2024) tuned wrong_octave vs ASAP test humans with human distribution percentiles")
    rows = [{"error_type": t, "model_v2_share": m_mix[t], "human_test_share": h_mix[t], "model_v2_pct": round(m_mix[t]*100, 2), "human_test_pct": round(h_mix[t]*100, 2)} for t in ERROR_TYPES]
    await tbl.write(rows, row_ids=ERROR_TYPES)
    print("=== Stage 4 v2 Tuned Results ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
