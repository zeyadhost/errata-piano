"""Closing Pass STEP 2: Counterfactual Emotion Audit — Interpretation or Two Sliders?

Fixes EVERYTHING except the emotion vector (same score, same source_id=0, same cfg_scale=1.60, same
checkpoint `checkpoints/stage2_cfm_v2.pt`, 16 seeds per condition, two opposed conditions:
Q1 High-Arousal Positive vs Q3 Low-Arousal Negative):
  1. global_delta     : mean velocity shift (MIDI units) & mean tempo shift (%) between Q1 and Q3.
  2. phrase_structure : variance of per-phrase mean delta divided by mean within-phrase variance
                        (flat global scaling -> ~0; phrase-level shaping -> large ratio).
  3. seed_consistency : mean pairwise cosine similarity of per-note delta vectors across C(16,2)=120 seed pairs.
  4. survival_test    : generate 4Q takes (52/quadrant = 208 takes), score with song-split EMOPIA classifier
                        BEFORE normalization, then normalize EVERY take to the EXACT SAME mean velocity (64.0 MIDI)
                        AND EXACT SAME mean tempo (0.50 s/beat = 120 BPM) and re-score AFTER normalization with 95% Wilson CIs.

GATE: if 4Q accuracy after normalization drops to chance (95% CI includes 0.25), headline must state:
      "emotion control reduces to global dynamics and tempo".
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, OUTPUTS_DIR, seed_everything
from piano_perf.emotion import CachedSentenceEncoder, extract_performance_emotion_features
from piano_perf.evaluation import predict_full_piece_batched
from piano_perf.midi_io import NoteEvent, PedalEvent
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer


def wilson_ci(k: int, n: int, z: float = 1.96) -> List[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    mar = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return [round(float(max(0.0, cen - mar)), 4), round(float(min(1.0, cen + mar)), 4)]


def phrase_variance_ratio(delta_vec: np.ndarray, phrase_len: int = 16) -> float:
    """Compute Var_phrases(mean_p(delta)) / mean_p(Var_{i in p}(delta)) across phrases."""
    n = (len(delta_vec) // phrase_len) * phrase_len
    if n < 2 * phrase_len:
        return 0.0
    blocks = delta_vec[:n].reshape(-1, phrase_len)
    between_var = float(np.var(blocks.mean(axis=1)))
    within_var = float(np.mean(np.var(blocks, axis=1)))
    return float(between_var / max(within_var, 1e-8))


def mean_pairwise_cosine(vecs: np.ndarray) -> float:
    """Average cosine similarity across all C(S, 2) pairs of delta vectors of shape (S, D)."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    u = vecs / np.maximum(norms, 1e-8)
    sim = u @ u.T
    s = len(vecs)
    iu = np.triu_indices(s, k=1)
    return float(np.mean(sim[iu]))


def normalize_take_vel_and_tempo(
    notes: List[NoteEvent],
    pedals: List[PedalEvent],
    score_onsets: np.ndarray,
    target_mean_vel: float = 64.0,
    target_spb: float = 0.50,
) -> Tuple[List[NoteEvent], List[PedalEvent]]:
    """Shift EVERY take to the exact same mean velocity AND rescale time to the exact same mean tempo (s/beat),
    leaving ONLY phrase-level dynamic contour, articulation ratios, micro-timing rubato, and pedal phrasing!"""
    if len(notes) < 4:
        return notes, pedals
    cur_vel = float(np.mean([n.velocity for n in notes]))
    vel_shift = target_mean_vel - cur_vel
    # Compute global mean sec/beat of this take from first-to-last score beat span
    b_span = max(float(score_onsets[-1] - score_onsets[0]), 1.0)
    t_span = max(float(notes[-1].onset - notes[0].onset), 0.25)
    cur_spb = t_span / b_span
    t_scale = target_spb / max(cur_spb, 0.05)

    t0 = notes[0].onset
    n_norm = [
        NoteEvent(
            pitch=n.pitch,
            onset=float(max(0.0, (n.onset - t0) * t_scale)),
            offset=float(max(0.02, (n.offset - t0) * t_scale)),
            velocity=int(np.clip(round(n.velocity + vel_shift), 1, 127)),
            note_id=n.note_id,
            staff=n.staff,
        )
        for n in notes
    ]
    p_norm = [PedalEvent(time=float(max(0.0, (p.time - t0) * t_scale)), value=p.value) for p in pedals]
    return n_norm, p_norm


async def main() -> None:
    spec = importlib.util.spec_from_file_location("s08", Path(__file__).resolve().parent / "08_step2_3_duration_and_data_policy.py")
    s08 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s08)

    t0 = time.time()
    seed_everything(DEFAULT_SEED)

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    test_items = bundle["asap_test"]

    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf, em_full_clf = em_pkg["perf_clf"], em_pkg["full_clf"]
    quad_vats, quad_texts = em_pkg["quad_vats"], em_pkg["quad_texts"]
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs = {q: text_enc.encode([quad_texts[q][0]])[0] for q in range(4)}

    ck2 = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v2.pt", map_location="cpu", weights_only=False)
    hp2 = ck2["hyperparams"]; norm2 = TargetNormalizer.from_state_dict(ck2["normalizer"])
    sel_cfg = float(ck2["selected_cfg_scale"]); sel_sig = float(ck2["selected_sigma_0"])
    model = Stage2CFMModel(
        d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"],
        dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0,
    )
    model.load_state_dict(ck2["model_state"]); model.eval()

    # =========================================================================
    # 1. Opposed Counterfactual (Q1 High-Arousal Positive vs Q3 Low-Arousal Negative)
    #    16 seeds per condition across 8 distinct held-out test pieces (same score, same source=0, same cfg=1.60,
    #    SAME noise x_0 per seed s so delta isolates pure emotion effect!)
    # =========================================================================
    uniq = []
    seen = set()
    for it in test_items:
        if it["canonical_piece"] not in seen and len(it["pitches"]) >= 256:
            seen.add(it["canonical_piece"]); uniq.append(it)
    cf_pieces = uniq[:8]
    v_q1 = np.array(quad_vats[0], dtype=np.float32); t_q1 = quad_text_embs[0].astype(np.float32)  # High-Arousal Positive
    v_q3 = np.array(quad_vats[2], dtype=np.float32); t_q3 = quad_text_embs[2].astype(np.float32)  # Low-Arousal Negative

    print(f"=== Running 16-seed Q1 vs Q3 Counterfactual on {len(cf_pieces)} held-out ASAP test pieces (cfg={sel_cfg}, source=0) ===")
    vel_deltas_global, tempo_pct_deltas = [], []
    phrase_ratios_vel, phrase_ratios_dur, phrase_ratios_ped = [], [], []
    seed_cos_vel, seed_cos_dur, seed_cos_all = [], [], []

    for pi, it in enumerate(cf_pieces):
        n = 256
        sub = {
            "score_feats": it["score_feats"][:n], "pitches": it["pitches"][:n],
            "score_onsets": it["score_onsets"][:n], "score_durs": it["score_durs"][:n],
        }
        d_vel_seeds, d_dur_seeds, d_all_seeds = [], [], []
        for s in range(16):
            seed_s = DEFAULT_SEED + pi * 1000 + s * 37
            def _run(v_vec, t_vec):
                def _b(sf_b, pit_b, pm_b, b_st):
                    return s08.sample_v2_batch(
                        model, norm2, sf_b, pit_b, pm_b, v_vec, t_vec,
                        mode="both_on", num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=sel_sig,
                        seed=seed_s + b_st[0],
                    )
                return predict_full_piece_batched(sub, _b, window_len=128, stride=96)
            y_q1 = _run(v_q1, t_q1)
            y_q3 = _run(v_q3, t_q3)

            vel_q1 = y_q1[:, 3] * 127.0; vel_q3 = y_q3[:, 3] * 127.0
            spb_q1 = np.exp(y_q1[:, 0]); spb_q3 = np.exp(y_q3[:, 0])
            bpm_q1 = 60.0 / np.mean(spb_q1); bpm_q3 = 60.0 / np.mean(spb_q3)
            vel_deltas_global.append(float(np.mean(vel_q1 - vel_q3)))
            tempo_pct_deltas.append(float(100.0 * (bpm_q1 - bpm_q3) / max(bpm_q3, 1.0)))

            dv = vel_q1 - vel_q3
            dd = y_q1[:, 2] - y_q3[:, 2]
            dp = y_q1[:, 4] - y_q3[:, 4]
            phrase_ratios_vel.append(phrase_variance_ratio(dv, phrase_len=16))
            phrase_ratios_dur.append(phrase_variance_ratio(dd, phrase_len=16))
            phrase_ratios_ped.append(phrase_variance_ratio(dp, phrase_len=16))

            d_vel_seeds.append(dv)
            d_dur_seeds.append(dd)
            d_all_seeds.append((y_q1 - y_q3).reshape(-1))

        seed_cos_vel.append(mean_pairwise_cosine(np.stack(d_vel_seeds)))
        seed_cos_dur.append(mean_pairwise_cosine(np.stack(d_dur_seeds)))
        seed_cos_all.append(mean_pairwise_cosine(np.stack(d_all_seeds)))

    # =========================================================================
    # 2. 4Q Survival Test: BEFORE vs AFTER Global Mean-Velocity + Mean-Tempo Normalization!
    # =========================================================================
    print("=== Running 4Q Emotion Survival Test (52 takes/quadrant = 208 takes) BEFORE vs AFTER Velocity+Tempo Normalization ===")
    uniq_all = []
    seen_a = set()
    for it in test_items:
        if it["canonical_piece"] not in seen_a and len(it["pitches"]) >= 128:
            seen_a.add(it["canonical_piece"]); uniq_all.append(it)
    n_rep = max(1, int(np.ceil(52 / max(len(uniq_all), 1))))

    yt, yp_before, yp_after, yf_before, yf_after = [], [], [], [], []
    vel_stds_before, vel_stds_after = [], []
    for q in range(4):
        v_np = np.array(quad_vats[q], dtype=np.float32); t_np = quad_text_embs[q].astype(np.float32)
        cnt = 0
        for rep in range(n_rep):
            for pi, it in enumerate(uniq_all):
                if cnt >= 52:
                    break
                n = len(it["pitches"])
                st = min(max(0, (n - 128) // 2 + rep * 48), max(0, n - 128)); en = min(n, st + 128); L = en - st
                sf = np.zeros((1, 128, 18), dtype=np.float32); sf[0, :L] = it["score_feats"][st:en]
                pit = np.full((1, 128), 60, dtype=np.int64); pit[0, :L] = it["pitches"][st:en]
                pm = np.ones((1, 128), dtype=bool); pm[0, :L] = False
                pred = s08.sample_v2_batch(
                    model, norm2, sf, pit, pm, v_np, t_np,
                    mode="both_on", num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=sel_sig,
                    seed=DEFAULT_SEED + q * 10000 + rep * 500 + pi,
                )[0, :L]
                so = it["score_onsets"][st:en]; sd = it["score_durs"][st:en]
                sn = [NoteEvent(int(p), float(o), float(o + max(0.05, d))) for p, o, d in zip(it["pitches"][st:en], so, sd)]
                pn_raw, pp_raw = s08.reconstruct_decoupled_performance(sn, pred)
                pn_nrm, pp_nrm = normalize_take_vel_and_tempo(pn_raw, pp_raw, so, target_mean_vel=64.0, target_spb=0.50)

                pf_b, ff_b = extract_performance_emotion_features(pn_raw, pp_raw)
                pf_a, ff_a = extract_performance_emotion_features(pn_nrm, pp_nrm)
                yt.append(q)
                yp_before.append(int(em_perf_clf.predict(pf_b[None, :])[0]))
                yp_after.append(int(em_perf_clf.predict(pf_a[None, :])[0]))
                yf_before.append(int(em_full_clf.predict(ff_b[None, :])[0]))
                yf_after.append(int(em_full_clf.predict(ff_a[None, :])[0]))
                vel_stds_before.append(float(np.mean([x.velocity for x in pn_raw])))
                vel_stds_after.append(float(np.mean([x.velocity for x in pn_nrm])))
                cnt += 1

    yt_a = np.asarray(yt); yb = np.asarray(yp_before); ya = np.asarray(yp_after)
    fb = np.asarray(yf_before); fa = np.asarray(yf_after)
    N = len(yt_a)
    kb, ka = int((yt_a == yb).sum()), int((yt_a == ya).sum())
    kfb, kfa = int((yt_a == fb).sum()), int((yt_a == fa).sum())
    ci_b, ci_a = wilson_ci(kb, N), wilson_ci(ka, N)
    ci_fb, ci_fa = wilson_ci(kfb, N), wilson_ci(kfa, N)

    drops_to_chance = bool(ci_a[0] <= 0.25)
    headline = (
        "emotion control reduces to global dynamics and tempo"
        if drops_to_chance
        else "emotion control partially survives global velocity and tempo normalization"
    )

    res = {
        "checkpoint": "checkpoints/stage2_cfm_v2.pt",
        "cfg_scale": sel_cfg,
        "sigma_0": sel_sig,
        "source_id": 0,
        "n_counterfactual_pieces": len(cf_pieces),
        "n_seeds_per_condition": 16,
        "opposed_conditions": "Q1 (High-Arousal Positive) vs Q3 (Low-Arousal Negative)",
        "global_delta_vel_midi_mean": round(float(np.mean(vel_deltas_global)), 2),
        "global_delta_vel_midi_std": round(float(np.std(vel_deltas_global)), 2),
        "global_delta_tempo_pct_mean": round(float(np.mean(tempo_pct_deltas)), 2),
        "global_delta_tempo_pct_std": round(float(np.std(tempo_pct_deltas)), 2),
        "phrase_var_ratio_vel": round(float(np.mean(phrase_ratios_vel)), 4),
        "phrase_var_ratio_dur": round(float(np.mean(phrase_ratios_dur)), 4),
        "phrase_var_ratio_ped": round(float(np.mean(phrase_ratios_ped)), 4),
        "seed_consistency_cos_vel": round(float(np.mean(seed_cos_vel)), 4),
        "seed_consistency_cos_dur": round(float(np.mean(seed_cos_dur)), 4),
        "seed_consistency_cos_all5d": round(float(np.mean(seed_cos_all)), 4),
        "survival_n_total": N,
        "survival_n_per_quad": N // 4,
        "perf_4q_before_acc": round(kb / N, 4),
        "perf_4q_before_ci95": ci_b,
        "perf_4q_after_acc": round(ka / N, 4),
        "perf_4q_after_ci95": ci_a,
        "perf_arousal_before": round(float(np.mean(np.isin(yt_a, [0, 1]) == np.isin(yb, [0, 1]))), 4),
        "perf_arousal_after": round(float(np.mean(np.isin(yt_a, [0, 1]) == np.isin(ya, [0, 1]))), 4),
        "perf_valence_before": round(float(np.mean(np.isin(yt_a, [0, 3]) == np.isin(yb, [0, 3]))), 4),
        "perf_valence_after": round(float(np.mean(np.isin(yt_a, [0, 3]) == np.isin(ya, [0, 3]))), 4),
        "full_4q_before_acc": round(kfb / N, 4),
        "full_4q_before_ci95": ci_fb,
        "full_4q_after_acc": round(kfa / N, 4),
        "full_4q_after_ci95": ci_fa,
        "drops_to_chance_after_norm": drops_to_chance,
        "honest_headline": headline,
        "wall_clock_sec": round(time.time() - t0, 1),
    }
    (OUTPUTS_DIR / "cpass_step2_counterfactual_emotion.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    tbl = qualia.table("cpass-step2-counterfactual-emotion", title="Closing Pass Step 2: Counterfactual emotion audit (global delta, phrase structure, seed cosine, and 4Q survival before/after vel+tempo normalization)")
    await tbl.write([res], row_ids=["stage2_v2_counterfactual"])
    print("\n=== CLOSING PASS STEP 2: COUNTERFACTUAL EMOTION AUDIT ===")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
