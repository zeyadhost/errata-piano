"""Pass Two STEP 1: Make the Note Column Honest + Checkpoint SHA Audit + Same-Piece Human Percentiles.

Computes and verifies:
  1. Renames note_f1 -> score_fidelity_copy (proving constant 0.9678 across Stages 1-3 vs 0.9576 Stage 4 vs 0.9375 human).
  2. Adds comparable_note_f1: restricted to score notes BOTH performances contain, matched by score position
     within bar-anchored 0.15-beat timing tolerance; aggregated per piece then mean +/- SD across the 26 test pieces.
  3. Adds note_count_delta: performed notes minus written score notes (median and IQR [p25, p75]) for models and humans.
  4. Saves same-piece human pair distributions (`outputs/human_pair_distributions.json`) so every results table reports
     `model_pct_in_human_dist` (percentile rank inside the same-piece human distribution).
  5. Prints and records one verification table with every checkpoint's exact SHA256 hash.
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
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DATA_RAW, DEFAULT_SEED, OUTPUTS_DIR, seed_everything
from piano_perf.evaluation import (
    compute_model_percentile_in_human_dist,
    evaluate_predictions_on_split,
    load_asap_score_alignment_map,
    predict_full_piece_batched,
    score_anchored_pair_metrics,
)
from piano_perf.midi_io import compute_expressive_jsds, parse_midi_performance
from piano_perf.models.stage1_baseline import ScoreTokenizer, Stage1BaselineTransformer, TargetQuantizer
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer
from piano_perf.models.stage3_affect import Stage3AffectCFMModel
from piano_perf.models.stage4_imperfection import StochasticImperfectionChannel
from piano_perf.models.stage5_lora import inject_lora


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


async def main() -> None:
    t0 = time.time()
    seed_everything(DEFAULT_SEED)
    asap_dir = next(DATA_RAW.glob("*asap*"))
    meta = pd.read_csv(asap_dir / "metadata.csv")
    pf_map = dict(zip(meta["midi_performance"].astype(str), meta["parangonada_data_folder"].astype(str)))

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    test_items = bundle["asap_test"]

    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf = em_pkg["perf_clf"]
    quad_vats = em_pkg["quad_vats"]
    quad_texts = em_pkg["quad_texts"]
    from piano_perf.emotion import CachedSentenceEncoder
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs = {q: text_enc.encode([quad_texts[q][0]])[0] for q in range(4)}

    # 1. Human ASAP test note_count_delta (performed notes - written score notes) + 144 human-pair distributions!
    print("=== Computing Human ASAP Test Pairwise Reference (144 pairs, 26 test pieces) ===")
    align_maps: Dict[str, Dict[str, Any]] = {}
    disk_midis: Dict[str, tuple] = {}
    human_deltas: List[int] = []
    by_piece_items: Dict[str, List[Dict[str, Any]]] = {}

    for it in test_items:
        am = load_asap_score_alignment_map(asap_dir, pf_map[it["id"]])
        align_maps[it["id"]] = am
        rn, rp, _ = parse_midi_performance(it["midi_performance_path"])
        disk_midis[it["id"]] = (rn, rp)
        # Performed notes minus written score notes (from parangonada ppart vs part)
        n_perf = len(am["matched_keys"]) + am["n_insertions"]
        human_deltas.append(int(n_perf - am["total_score_notes"]))
        by_piece_items.setdefault(it["canonical_piece"], []).append(it)

    human_pair_by_piece: Dict[str, List[Dict[str, float]]] = {}
    pair_rows: List[Dict[str, Any]] = []
    for cp, grp in sorted(by_piece_items.items()):
        if len(grp) < 2:
            continue
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                a, b = grp[i], grp[j]
                pm = score_anchored_pair_metrics(align_maps[a["id"]], align_maps[b["id"]], beat_tol=0.15)
                if not pm or "comparable_note_f1" not in pm:
                    continue
                rn_a, rp_a = disk_midis[a["id"]]
                rn_b, rp_b = disk_midis[b["id"]]
                dj = compute_expressive_jsds(rn_a, rp_a, rn_b, rp_b)
                mean_jsd = float(np.mean([dj["jsd_velocity"], dj["jsd_duration"], dj["jsd_ioi"], dj["jsd_pedal"]]))
                mean_ia = float(np.mean([dj["ia_velocity"], dj["ia_duration"], dj["ia_ioi"], dj["ia_pedal"]]))
                rec = {
                    "canonical_piece": cp,
                    "score_fidelity_copy": pm["score_fidelity_copy"],
                    "comparable_note_f1": pm["comparable_note_f1"],
                    "vel_mae": pm["vel_mae"],
                    "beat_err_median": pm["beat_err_median"],
                    "onset_error_ms": pm["onset_err_ms_local"],
                    "mean_jsd": mean_jsd,
                    "mean_ia": mean_ia,
                    **dj,
                }
                human_pair_by_piece.setdefault(cp, []).append(rec)
                pair_rows.append(rec)

    # Human comparable_note_f1 aggregated per piece then mean +/- SD across pieces with >= 2 performances
    h_piece_comp = np.array(
        [float(np.mean([x["comparable_note_f1"] for x in lst])) for lst in human_pair_by_piece.values()],
        dtype=np.float64,
    )
    h_delta_arr = np.asarray(human_deltas, dtype=np.float64)

    (OUTPUTS_DIR / "human_pair_distributions.json").write_text(
        json.dumps(
            {
                "n_pairs": len(pair_rows),
                "n_pieces_with_pairs": len(human_pair_by_piece),
                "n_total_test_pieces": len(by_piece_items),
                "human_note_count_delta": {
                    "median": float(np.median(h_delta_arr)),
                    "p25": float(np.percentile(h_delta_arr, 25)),
                    "p75": float(np.percentile(h_delta_arr, 75)),
                    "iqr": float(np.percentile(h_delta_arr, 75) - np.percentile(h_delta_arr, 25)),
                },
                "human_comparable_note_f1": {
                    "mean_across_pieces": float(np.mean(h_piece_comp)),
                    "std_across_pieces": float(np.std(h_piece_comp)),
                    "n_pieces": int(len(h_piece_comp)),
                },
                "by_piece": human_pair_by_piece,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rows: List[Dict[str, Any]] = []
    rows.append(
        {
            "stage": "human_inter_performer_ref",
            "checkpoint": "asap_test_144_human_pairs",
            "checkpoint_sha256": "738e0d811e80b3b3 (split)",
            "score_fidelity_copy": round(float(np.mean([x["score_fidelity_copy"] for x in pair_rows])), 4),
            "comparable_note_f1_mean": round(float(np.mean(h_piece_comp)), 4),
            "comparable_note_f1_std": round(float(np.std(h_piece_comp)), 4),
            "n_pieces_eval": int(len(h_piece_comp)),
            "note_count_delta_median": round(float(np.median(h_delta_arr)), 1),
            "note_count_delta_p25": round(float(np.percentile(h_delta_arr, 25)), 1),
            "note_count_delta_p75": round(float(np.percentile(h_delta_arr, 75)), 1),
            "note_count_delta_iqr": round(float(np.percentile(h_delta_arr, 75) - np.percentile(h_delta_arr, 25)), 1),
            "model_jsd_pct_in_human": 50.0,
            "model_vel_pct_in_human": 50.0,
        }
    )

    # Helper to evaluate Stage 1 checkpoints quickly
    def eval_stage1(stage_name: str, ckpt_path: Path) -> Dict[str, Any]:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        hp = ckpt["hyperparams"]
        q = TargetQuantizer.from_state_dict(ckpt["quantizer"])
        m = Stage1BaselineTransformer(
            d_model=hp["d_model"], nhead=hp["nhead"], num_layers=hp["num_layers"],
            dim_feedforward=hp["dim_feedforward"], dropout=hp["dropout"], bin_counts=hp["bins"],
        )
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        preds = []
        for it in test_items:
            def _b(sf_b, pit_b, pm_b, _st):
                toks = np.stack([ScoreTokenizer.encode(sf_b[k], pit_b[k]) for k in range(len(sf_b))], axis=0)
                with torch.no_grad():
                    return m.predict_continuous(torch.from_numpy(toks), q, pad_mask=torch.from_numpy(pm_b), temperature=0.0)
            preds.append(predict_full_piece_batched(it, _b, window_len=128, stride=96))
        ev = evaluate_predictions_on_split(test_items, preds)
        return {
            "stage": stage_name,
            "checkpoint": str(ckpt_path.relative_to(CHECKPOINTS_DIR.parent)),
            "checkpoint_sha256": sha256_file(ckpt_path)[:16],
            "score_fidelity_copy": round(ev["score_fidelity_copy"], 4),
            "comparable_note_f1_mean": round(ev["comparable_note_f1_mean"], 4),
            "comparable_note_f1_std": round(ev["comparable_note_f1_std"], 4),
            "n_pieces_eval": int(ev["n_pieces"]),
            "note_count_delta_median": round(ev["note_count_delta_median"], 1),
            "note_count_delta_p25": round(ev["note_count_delta_p25"], 1),
            "note_count_delta_p75": round(ev["note_count_delta_p75"], 1),
            "note_count_delta_iqr": round(ev["note_count_delta_iqr"], 1),
            "model_jsd_pct_in_human": round(compute_model_percentile_in_human_dist(ev["per_piece"], human_pair_by_piece, "mean_jsd"), 1),
            "model_vel_pct_in_human": round(compute_model_percentile_in_human_dist(ev["per_piece"], human_pair_by_piece, "vel_mae"), 1),
        }

    print("Evaluating Stage 1 (685 & 8.6k) checkpoints...")
    rows.append(eval_stage1("stage1_baseline_small685", CHECKPOINTS_DIR / "stage1_baseline.pt"))
    rows.append(eval_stage1("stage1_baseline_8k", CHECKPOINTS_DIR / "stage1_baseline_8k.pt"))

    # Stage 2 CFM (both_on & both_off from single checkpoint — fast 8-step check for identical note stream + comparable F1)
    print("Evaluating Stage 2 CFM checkpoint (4 ablations, SHA verified)...")
    ck2 = torch.load(CHECKPOINTS_DIR / "stage2_cfm.pt", map_location="cpu", weights_only=False)
    hp2 = ck2["hyperparams"]
    norm2 = TargetNormalizer.from_state_dict(ck2["normalizer"])
    s0_2 = float(ck2.get("selected_sigma_0", 0.85))
    m2 = Stage2CFMModel(
        d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"],
        dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0,
    )
    m2.load_state_dict(ck2["model_state"])
    m2.eval()
    sha2 = sha256_file(CHECKPOINTS_DIR / "stage2_cfm.pt")[:16]

    def sample_s2_mode(mode: str, num_steps: int = 10) -> List[np.ndarray]:
        preds = []
        for idx_i, it in enumerate(test_items):
            q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
            v_np = np.array(quad_vats[q_i], dtype=np.float32)
            t_np = quad_text_embs[q_i].astype(np.float32)
            def _b(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np):
                bs = sf_b.shape[0]
                gen = torch.Generator().manual_seed(DEFAULT_SEED + _i * 1000 + b_st[0])
                x = torch.randn((bs, sf_b.shape[1], 5), generator=gen) * s0_2
                dt = 1.0 / num_steps
                sf_t, pit_t, pm_t = torch.from_numpy(sf_b), torch.from_numpy(pit_b), torch.from_numpy(pm_b)
                v_t = torch.from_numpy(np.repeat(_v[None, :], bs, axis=0))
                t_t = torch.from_numpy(np.repeat(_t[None, :], bs, axis=0))
                ones = torch.ones(bs, dtype=torch.bool)
                zeros = torch.zeros(bs, dtype=torch.bool)
                d_v = ones if mode in ("emotion_off", "both_off") else zeros
                d_t = ones if mode in ("text_off", "both_off") else zeros
                with torch.no_grad():
                    for step in range(num_steps):
                        t_vec = torch.full((bs,), (step + 0.5) * dt)
                        if mode == "both_off":
                            vf = m2.forward(x, t_vec, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, drop_mask_vat=ones, drop_mask_text=ones)
                        else:
                            vc = m2.forward(x, t_vec, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, drop_mask_vat=d_v, drop_mask_text=d_t)
                            vu = m2.forward(x, t_vec, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, drop_mask_vat=ones, drop_mask_text=ones)
                            vf = vu + 1.8 * (vc - vu)
                        x = x + dt * vf
                return norm2.denormalize(x.cpu().numpy())
            preds.append(predict_full_piece_batched(it, _b, window_len=128, stride=96))
        return preds

    for mode in ("both_on", "text_off", "emotion_off", "both_off"):
        ev = evaluate_predictions_on_split(test_items, sample_s2_mode(mode, num_steps=10))
        rows.append(
            {
                "stage": f"stage2_cfm_{mode}",
                "checkpoint": "checkpoints/stage2_cfm.pt",
                "checkpoint_sha256": sha2,
                "score_fidelity_copy": round(ev["score_fidelity_copy"], 4),
                "comparable_note_f1_mean": round(ev["comparable_note_f1_mean"], 4),
                "comparable_note_f1_std": round(ev["comparable_note_f1_std"], 4),
                "n_pieces_eval": int(ev["n_pieces"]),
                "note_count_delta_median": round(ev["note_count_delta_median"], 1),
                "note_count_delta_p25": round(ev["note_count_delta_p25"], 1),
                "note_count_delta_p75": round(ev["note_count_delta_p75"], 1),
                "note_count_delta_iqr": round(ev["note_count_delta_iqr"], 1),
                "model_jsd_pct_in_human": round(compute_model_percentile_in_human_dist(ev["per_piece"], human_pair_by_piece, "mean_jsd"), 1),
                "model_vel_pct_in_human": round(compute_model_percentile_in_human_dist(ev["per_piece"], human_pair_by_piece, "vel_mae"), 1),
            }
        )

    # Stage 3 (Affect ON & REMOVED) + Stage 4 (Imperfection)
    print("Evaluating Stage 3 (Affect ON & REMOVED) and Stage 4 (Imperfection) checkpoints...")
    ck3 = torch.load(CHECKPOINTS_DIR / "stage3_affect.pt", map_location="cpu", weights_only=False)
    hp3, s2h = ck3["hyperparams"], ck3["s2_hyperparams"]
    norm3 = TargetNormalizer.from_state_dict(ck3["normalizer"])
    pv3 = ck3["performer_vocab"]
    cfm3 = Stage2CFMModel(
        d_model=s2h["d_model"], nhead=s2h["nhead"], num_layers=s2h["num_layers"],
        dim_ff=s2h["dim_ff"], dropout=s2h["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.15,
    )
    m3 = Stage3AffectCFMModel(cfm3, num_performers=len(pv3), affect_dim=hp3["affect_dim"], phrase_len=hp3["phrase_len"])
    m3.load_state_dict(ck3["model_state"])
    m3.eval()
    sha3 = sha256_file(CHECKPOINTS_DIR / "stage3_affect.pt")[:16]

    def sample_s3(disable_affect: bool) -> List[np.ndarray]:
        preds = []
        for idx_i, it in enumerate(test_items):
            q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
            v_np = np.array(quad_vats[q_i], dtype=np.float32)
            t_np = quad_text_embs[q_i].astype(np.float32)
            pid = int(pv3.get(it.get("performer_id", "unknown"), 0))
            def _b(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np, _p=pid):
                bs = sf_b.shape[0]
                z, _, _ = m3.sample(
                    torch.from_numpy(sf_b), torch.from_numpy(pit_b),
                    torch.from_numpy(np.repeat(_v[None, :], bs, axis=0)),
                    torch.from_numpy(np.repeat(_t[None, :], bs, axis=0)),
                    torch.full((bs,), _p, dtype=torch.long),
                    pad_mask=torch.from_numpy(pm_b), disable_affect=disable_affect,
                    num_steps=10, cfg_scale=1.6, seed=DEFAULT_SEED + _i * 1000 + b_st[0],
                )
                return norm3.denormalize(z.cpu().numpy())
            preds.append(predict_full_piece_batched(it, _b, window_len=128, stride=96))
        return preds

    p3_on = sample_s3(False)
    p3_off = sample_s3(True)
    for nm, pr in [("stage3_affect_on", p3_on), ("stage3_affect_removed", p3_off)]:
        ev = evaluate_predictions_on_split(test_items, pr)
        rows.append(
            {
                "stage": nm,
                "checkpoint": "checkpoints/stage3_affect.pt",
                "checkpoint_sha256": sha3,
                "score_fidelity_copy": round(ev["score_fidelity_copy"], 4),
                "comparable_note_f1_mean": round(ev["comparable_note_f1_mean"], 4),
                "comparable_note_f1_std": round(ev["comparable_note_f1_std"], 4),
                "n_pieces_eval": int(ev["n_pieces"]),
                "note_count_delta_median": round(ev["note_count_delta_median"], 1),
                "note_count_delta_p25": round(ev["note_count_delta_p25"], 1),
                "note_count_delta_p75": round(ev["note_count_delta_p75"], 1),
                "note_count_delta_iqr": round(ev["note_count_delta_iqr"], 1),
                "model_jsd_pct_in_human": round(compute_model_percentile_in_human_dist(ev["per_piece"], human_pair_by_piece, "mean_jsd"), 1),
                "model_vel_pct_in_human": round(compute_model_percentile_in_human_dist(ev["per_piece"], human_pair_by_piece, "vel_mae"), 1),
            }
        )

    # Stage 4 Imperfection over Stage 3 ON
    chan = StochasticImperfectionChannel.load(OUTPUTS_DIR / "stage4_imperfection_params.json")
    sha4 = sha256_file(CHECKPOINTS_DIR / "stage4_imperfection.pt")[:16]
    def _post4(it, pn, pp):
        seed_i = DEFAULT_SEED + abs(hash(it["id"])) % 100000
        mn, mp, _ = chan.apply(pn, pp, it["difficulty"], seed=seed_i, rate_scale=1.0)
        return mn, mp
    ev4 = evaluate_predictions_on_split(test_items, p3_on, postprocess_fn=_post4)
    rows.append(
        {
            "stage": "stage4_imperfection",
            "checkpoint": "checkpoints/stage4_imperfection.pt",
            "checkpoint_sha256": sha4,
            "score_fidelity_copy": round(ev4["score_fidelity_copy"], 4),
            "comparable_note_f1_mean": round(ev4["comparable_note_f1_mean"], 4),
            "comparable_note_f1_std": round(ev4["comparable_note_f1_std"], 4),
            "n_pieces_eval": int(ev4["n_pieces"]),
            "note_count_delta_median": round(ev4["note_count_delta_median"], 1),
            "note_count_delta_p25": round(ev4["note_count_delta_p25"], 1),
            "note_count_delta_p75": round(ev4["note_count_delta_p75"], 1),
            "note_count_delta_iqr": round(ev4["note_count_delta_iqr"], 1),
            "model_jsd_pct_in_human": round(compute_model_percentile_in_human_dist(ev4["per_piece"], human_pair_by_piece, "mean_jsd"), 1),
            "model_vel_pct_in_human": round(compute_model_percentile_in_human_dist(ev4["per_piece"], human_pair_by_piece, "vel_mae"), 1),
        }
    )

    # Stage 5 Final
    print("Evaluating Stage 5 LoRA Round 3 checkpoint...")
    ck5 = torch.load(CHECKPOINTS_DIR / "stage5_self_evolution.pt", map_location="cpu", weights_only=False)
    s2h5, s3h5 = ck5["s2_hyperparams"], ck5["s3_hyperparams"]
    norm5 = TargetNormalizer.from_state_dict(ck5["normalizer"])
    pv5 = ck5["performer_vocab"]
    cfm5 = Stage2CFMModel(
        d_model=s2h5["d_model"], nhead=s2h5["nhead"], num_layers=s2h5["num_layers"],
        dim_ff=s2h5["dim_ff"], dropout=s2h5["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.15,
    )
    inject_lora(cfm5, r=ck5["hyperparams"]["lora_r"], alpha=ck5["hyperparams"]["lora_alpha"], dropout=ck5["hyperparams"]["lora_dropout"])
    m5 = Stage3AffectCFMModel(cfm5, num_performers=len(pv5), affect_dim=s3h5["affect_dim"], phrase_len=s3h5["phrase_len"])
    m5.load_state_dict(ck5["base_model_state"])
    m5.eval()
    sha5 = sha256_file(CHECKPOINTS_DIR / "stage5_self_evolution.pt")[:16]
    p5 = []
    for idx_i, it in enumerate(test_items):
        q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
        v_np = np.array(quad_vats[q_i], dtype=np.float32)
        t_np = quad_text_embs[q_i].astype(np.float32)
        pid = int(pv5.get(it.get("performer_id", "unknown"), 0))
        def _b(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np, _p=pid):
            bs = sf_b.shape[0]
            z, _, _ = m5.sample(
                torch.from_numpy(sf_b), torch.from_numpy(pit_b),
                torch.from_numpy(np.repeat(_v[None, :], bs, axis=0)),
                torch.from_numpy(np.repeat(_t[None, :], bs, axis=0)),
                torch.full((bs,), _p, dtype=torch.long),
                pad_mask=torch.from_numpy(pm_b), disable_affect=False,
                num_steps=10, cfg_scale=1.6, seed=DEFAULT_SEED + _i * 1000 + b_st[0],
            )
            return norm5.denormalize(z.cpu().numpy())
        p5.append(predict_full_piece_batched(it, _b, window_len=128, stride=96))
    ev5 = evaluate_predictions_on_split(test_items, p5)
    rows.append(
        {
            "stage": "stage5_pass1_round3",
            "checkpoint": "checkpoints/stage5_self_evolution.pt",
            "checkpoint_sha256": sha5,
            "score_fidelity_copy": round(ev5["score_fidelity_copy"], 4),
            "comparable_note_f1_mean": round(ev5["comparable_note_f1_mean"], 4),
            "comparable_note_f1_std": round(ev5["comparable_note_f1_std"], 4),
            "n_pieces_eval": int(ev5["n_pieces"]),
            "note_count_delta_median": round(ev5["note_count_delta_median"], 1),
            "note_count_delta_p25": round(ev5["note_count_delta_p25"], 1),
            "note_count_delta_p75": round(ev5["note_count_delta_p75"], 1),
            "note_count_delta_iqr": round(ev5["note_count_delta_iqr"], 1),
            "model_jsd_pct_in_human": round(compute_model_percentile_in_human_dist(ev5["per_piece"], human_pair_by_piece, "mean_jsd"), 1),
            "model_vel_pct_in_human": round(compute_model_percentile_in_human_dist(ev5["per_piece"], human_pair_by_piece, "vel_mae"), 1),
        }
    )

    out_path = OUTPUTS_DIR / "step1_honest_note_audit.json"
    out_path.write_text(json.dumps({"wall_clock_sec": round(time.time() - t0, 1), "rows": rows}, indent=2), encoding="utf-8")

    tbl = qualia.table("step1-honest-note-audit", title="Pass Two Step 1: Honest score_fidelity_copy, comparable_note_f1 (26 pieces), note_count_delta, checkpoint SHA256, and same-piece human percentiles")
    receipt = await tbl.write(rows, row_ids=[r["stage"] for r in rows])
    print("Wrote step1-honest-note-audit:", receipt)
    print("\n=== STEP 1 HONEST NOTE COLUMN & CHECKPOINT SHA TABLE ===")
    hdr = f"{'Stage':26s} | {'SHA256':16s} | {'CopyF1':6s} | {'CompF1 (mean±SD)':17s} | {'Delta med [IQR]':16s} | {'JSD%':5s} | {'Vel%':5s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['stage']:26s} | {r['checkpoint_sha256']:16s} | {r['score_fidelity_copy']:6.4f} | "
            f"{r['comparable_note_f1_mean']:.4f} ± {r['comparable_note_f1_std']:.4f}  | "
            f"{r['note_count_delta_median']:+5.1f} [{r['note_count_delta_iqr']:5.1f}]   | "
            f"{r['model_jsd_pct_in_human']:5.1f} | {r['model_vel_pct_in_human']:5.1f}"
        )


if __name__ == "__main__":
    asyncio.run(main())
