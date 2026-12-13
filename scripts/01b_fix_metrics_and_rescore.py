"""Step 1 Corrective Gate: Verify score-anchored metrics on human-to-human ASAP test pairs
(HARD GATE: Note F1 > 0.85 AND median beat error < 0.35 beats) and re-score checkpoints/stage1_baseline.pt.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DATA_RAW, DEFAULT_SEED, OUTPUTS_DIR, ensure_dirs
from piano_perf.evaluation import (
    evaluate_predictions_on_split,
    load_asap_score_alignment_map,
    predict_full_piece_windows,
    score_anchored_pair_metrics,
)
from piano_perf.midi_io import compute_expressive_jsds, parse_midi_performance
from piano_perf.models.stage1_baseline import ScoreTokenizer, Stage1BaselineTransformer, TargetQuantizer


async def main() -> None:
    t0 = time.time()
    ensure_dirs()
    asap_root = DATA_RAW / "asap-dataset"
    asap_meta = pd.read_csv(asap_root / "metadata.csv")
    pf_lookup = {
        str(r["midi_performance"]): str(r["parangonada_data_folder"])
        for _, r in asap_meta.iterrows()
        if pd.notna(r.get("parangonada_data_folder"))
    }

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    test_items = bundle["asap_test"]

    # 1. Load score-anchored alignment maps for every ASAP test performance
    print("=== Step 1A: Loading ASAP score-anchored alignments for test split ===")
    aln_maps = {}
    disk_midis = {}
    for item in tqdm(test_items, desc="ASAP test align maps"):
        rel_pf = pf_lookup.get(item["id"])
        if rel_pf:
            aln_maps[item["id"]] = load_asap_score_alignment_map(asap_root, rel_pf)
        notes_d, peds_d, _ = parse_midi_performance(item["midi_performance_path"])
        disk_midis[item["id"]] = (notes_d, peds_d)

    # 2. Evaluate Human-to-Human Inter-Performer Reference on ALL test pairs of the same piece
    print("=== Step 1B: Evaluating Human-to-Human Reference (Score-Anchored) ===")
    by_piece = {}
    for it in test_items:
        by_piece.setdefault(it["canonical_piece"], []).append(it)

    pair_rows = []
    for cp, grp in sorted(by_piece.items()):
        if len(grp) < 2:
            continue
        for i in range(len(grp)):
            for j in range(i + 1, min(len(grp), i + 3)):
                a, b = grp[i], grp[j]
                if a["id"] not in aln_maps or b["id"] not in aln_maps:
                    continue
                pm = score_anchored_pair_metrics(aln_maps[a["id"]], aln_maps[b["id"]])
                if not pm or "beat_err_median" not in pm:
                    continue
                na, pa = disk_midis[a["id"]]
                nb, pb = disk_midis[b["id"]]
                dists = compute_expressive_jsds(na, pa, nb, pb)
                pair_rows.append({**pm, **dists, "piece": cp})

    df_h = pd.DataFrame(pair_rows)
    h_note_f1 = float(df_h["note_f1"].mean())
    h_beat_med = float(df_h["beat_err_median"].median())
    h_beat_p90 = float(df_h["beat_err_p90"].median())
    h_ioi_med = float(df_h["same_hand_ioi_err_median_beats"].median())
    h_ioi_mean = float(df_h["same_hand_ioi_err_mean_beats"].mean())
    h_onset_ms = float(df_h["onset_err_ms_local"].median())
    h_vel_mae = float(df_h["vel_mae"].mean())
    h_jsd_v = float(df_h["jsd_velocity"].mean())
    h_jsd_d = float(df_h["jsd_duration"].mean())
    h_jsd_i = float(df_h["jsd_ioi"].mean())
    h_jsd_p = float(df_h["jsd_pedal"].mean())
    h_mean_jsd = float(np.mean([h_jsd_v, h_jsd_d, h_jsd_i, h_jsd_p]))
    h_ia_v = float(df_h["ia_velocity"].mean())
    h_ia_d = float(df_h["ia_duration"].mean())
    h_ia_i = float(df_h["ia_ioi"].mean())
    h_ia_p = float(df_h["ia_pedal"].mean())
    h_mean_ia = float(np.mean([h_ia_v, h_ia_d, h_ia_i, h_ia_p]))

    human_ref = {
        "stage": "human_inter_performer_ref",
        "n_pairs": int(len(df_h)),
        "note_f1": round(h_note_f1, 4),
        "beat_err_median": round(h_beat_med, 4),
        "beat_err_p90": round(h_beat_p90, 4),
        "same_hand_ioi_err_median_beats": round(h_ioi_med, 4),
        "same_hand_ioi_err_mean_beats": round(h_ioi_mean, 4),
        "onset_error_ms": round(h_onset_ms, 2),
        "vel_mae": round(h_vel_mae, 3),
        "jsd_velocity": round(h_jsd_v, 4),
        "jsd_duration": round(h_jsd_d, 4),
        "jsd_ioi": round(h_jsd_i, 4),
        "jsd_pedal": round(h_jsd_p, 4),
        "mean_jsd": round(h_mean_jsd, 4),
        "ia_velocity": round(h_ia_v, 4),
        "ia_duration": round(h_ia_d, 4),
        "ia_ioi": round(h_ia_i, 4),
        "ia_pedal": round(h_ia_p, 4),
        "mean_ia": round(h_mean_ia, 4),
    }
    print("\n=== HUMAN-TO-HUMAN SCORE-ANCHORED REFERENCE ===")
    print(json.dumps(human_ref, indent=2))

    # HARD GATE CHECK!
    gate_f1 = h_note_f1 > 0.85
    gate_beat = h_beat_med < 0.35
    print(f"\nGATE CHECK: Note F1 = {h_note_f1:.4f} (>0.85: {gate_f1}) | Beat Median Err = {h_beat_med:.4f} (<0.35: {gate_beat})")
    if not (gate_f1 and gate_beat):
        raise RuntimeError(
            f"STEP 1 GATE FAILED! Human-to-human Note F1={h_note_f1:.4f}, beat_err_median={h_beat_med:.4f}. Fix alignment before proceeding!"
        )
    print("STEP 1 HARD GATE PASSED!")

    # 3. Re-score existing Stage 1 Baseline checkpoint (checkpoints/stage1_baseline.pt) on exact new metrics
    print("\n=== Step 1C: Re-scoring existing checkpoints/stage1_baseline.pt on fixed score-anchored metrics ===")
    ckpt = torch.load(CHECKPOINTS_DIR / "stage1_baseline.pt", map_location="cpu", weights_only=False)
    hp = ckpt["hyperparams"]
    quantizer = TargetQuantizer.from_state_dict(ckpt["quantizer"])
    model = Stage1BaselineTransformer(
        d_model=hp["d_model"], nhead=hp["nhead"], num_layers=hp["num_layers"],
        dim_feedforward=hp["dim_feedforward"], dropout=hp["dropout"], bin_counts=hp["bins"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    def predict_window(s_feats: np.ndarray, pitches: np.ndarray, st: int, en: int) -> np.ndarray:
        toks = torch.from_numpy(ScoreTokenizer.encode(s_feats, pitches)).unsqueeze(0)
        return model.predict_continuous(toks, quantizer, temperature=hp["decode_temperature"])[0]

    preds_s1 = [
        predict_full_piece_windows(item, predict_window, window_len=hp["window_len"], stride=hp["stride"])
        for item in tqdm(test_items, desc="Re-score S1")
    ]
    s1_fixed = evaluate_predictions_on_split(test_items, preds_s1)
    s1_clean = {k: v for k, v in s1_fixed.items() if k != "per_piece"}
    print("\n=== STAGE 1 (555 ASAP + 130 PianoCoRe) RE-SCORED ON FIXED METRICS ===")
    print(json.dumps(s1_clean, indent=2))

    # Save updated files
    (OUTPUTS_DIR / "human_inter_performer_ref.json").write_text(json.dumps(human_ref, indent=2), encoding="utf-8")
    old_s1 = json.loads((OUTPUTS_DIR / "stage1_results.json").read_text())
    old_s1["test_metrics_legacy_affine"] = old_s1.get("test_metrics")
    old_s1["test_metrics"] = s1_clean
    (OUTPUTS_DIR / "stage1_results.json").write_text(json.dumps(old_s1, indent=2), encoding="utf-8")

    # Create fresh canonical v2 comparison table with all corrected score-anchored metrics!
    tbl = qualia.table(
        "stage-comparison-v2",
        title="Score-anchored ASAP test metrics across stages and ablations",
        replace_own=True,
    )
    rows = [
        {
            "stage": "human_inter_performer_ref",
            "checkpoint": "asap_test_144_human_pairs",
            "n_train_perfs": 0,
            "note_f1": float(h_note_f1),
            "beat_err_median": float(h_beat_med),
            "beat_err_p90": float(h_beat_p90),
            "same_hand_ioi_err_beats": float(h_ioi_med),
            "onset_error_ms": float(h_onset_ms),
            "vel_mae": float(h_vel_mae),
            "jsd_velocity": float(h_jsd_v),
            "jsd_duration": float(h_jsd_d),
            "jsd_ioi": float(h_jsd_i),
            "jsd_pedal": float(h_jsd_p),
            "mean_jsd": float(h_mean_jsd),
            "pooled_mean_jsd": float(h_mean_jsd),
            "ia_velocity": float(h_ia_v),
            "ia_duration": float(h_ia_d),
            "ia_ioi": float(h_ia_i),
            "ia_pedal": float(h_ia_p),
            "mean_ia": float(h_mean_ia),
            "emotion_quad_acc": -1.0,
            "wall_clock_sec": 0.0,
            "gpu_hours": 0.0,
        },
        {
            "stage": "stage1_baseline_small685",
            "checkpoint": "checkpoints/stage1_baseline.pt",
            "n_train_perfs": 685,
            "note_f1": float(s1_clean["note_f1"]),
            "beat_err_median": float(s1_clean["beat_err_median"]),
            "beat_err_p90": float(s1_clean["beat_err_p90"]),
            "same_hand_ioi_err_beats": float(s1_clean["same_hand_ioi_err_median_beats"]),
            "onset_error_ms": float(s1_clean["onset_error_ms"]),
            "vel_mae": float(s1_clean["vel_mae"]),
            "jsd_velocity": float(s1_clean["jsd_velocity"]),
            "jsd_duration": float(s1_clean["jsd_duration"]),
            "jsd_ioi": float(s1_clean["jsd_ioi"]),
            "jsd_pedal": float(s1_clean["jsd_pedal"]),
            "mean_jsd": float(s1_clean["mean_jsd"]),
            "pooled_mean_jsd": float(s1_clean["pooled_mean_jsd"]),
            "ia_velocity": float(s1_clean["ia_velocity"]),
            "ia_duration": float(s1_clean["ia_duration"]),
            "ia_ioi": float(s1_clean["ia_ioi"]),
            "ia_pedal": float(s1_clean["ia_pedal"]),
            "mean_ia": float(s1_clean["mean_ia"]),
            "emotion_quad_acc": -1.0,
            "wall_clock_sec": float(old_s1["wall_clock_sec"]),
            "gpu_hours": 0.0,
        },
    ]
    receipt = await tbl.write(rows, row_ids=[r["stage"] for r in rows])
    await tbl.flush()
    print("Recorded canonical Qualia table stage-comparison-v2:", receipt)
    print(f"=== Step 1 complete in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    asyncio.run(main())
