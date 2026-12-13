"""No-training decoder diagnosis for the published pedal interval head.

Compares raw hold-mask runs, onset-splitting, offset blending, and final decoded segments
against human beat-domain pedal segments on the frozen ASAP test split.
Writes outputs/pedal_decoder_diagnosis.json.
"""

from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from piano_perf.config import CHECKPOINTS_DIR, DEFAULT_SEED, OUTPUTS_DIR, SPLIT_FILE, seed_everything
from piano_perf.datasets import extract_asap_aligned_performance
from piano_perf.evaluation import load_asap_score_alignment_map
from piano_perf.midi_io import js_divergence_hist, parse_midi_performance


def load_s15():
    spec15 = importlib.util.spec_from_file_location("s15", ROOT / "scripts" / "15_cpass_step3_pedal_interval_head.py")
    s15 = importlib.util.module_from_spec(spec15)
    spec15.loader.exec_module(s15)
    return s15


def extract_item_job(job: Tuple[str, Dict[str, Any]]) -> Dict[str, Any] | None:
    root_s, row_dict = job
    return extract_asap_aligned_performance(Path(root_s), pd.Series(row_dict))


def dwell_lengths(segs: List[Tuple[float, float, float]]) -> np.ndarray:
    return np.array([max(0.0, e - s) for s, e, _d in segs], dtype=np.float64)


def smooth_hold(hold_prob: np.ndarray) -> np.ndarray:
    hp = hold_prob.copy()
    n = len(hp)
    if n >= 3:
        hp = 0.2 * np.r_[hp[0], hp[:-1]] + 0.6 * hp + 0.2 * np.r_[hp[1:], hp[-1]]
    return hp


def raw_active_runs(score_onsets: np.ndarray, active: np.ndarray, min_seg_beats: float = 0.15) -> List[Tuple[float, float, float]]:
    segs: List[Tuple[float, float, float]] = []
    i = 0
    n = len(score_onsets)
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i + 1
        while j < n and active[j]:
            j += 1
        s_b = float(score_onsets[i])
        e_b = float(score_onsets[j - 1]) + 0.20
        if e_b - s_b >= min_seg_beats:
            segs.append((s_b, e_b, 1.0))
        i = j
    return segs


def instrumented_decode(
    score_onsets: np.ndarray,
    hold_prob: np.ndarray,
    onset_prob: np.ndarray,
    release_prob: np.ndarray,
    offset_log1p: np.ndarray,
    tau_hold: float,
    tau_split: float,
    min_seg_beats: float = 0.15,
) -> Tuple[List[Tuple[float, float, float]], List[Dict[str, Any]], np.ndarray]:
    """Exact boundary logic of decode_pedal_segments, with depth omitted and decisions recorded."""
    n = len(score_onsets)
    hp = smooth_hold(hold_prob)
    active = hp >= tau_hold
    segs: List[Tuple[float, float, float]] = []
    records: List[Dict[str, Any]] = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        s_i = i
        j = i + 1
        split_reason = "hold_off_or_piece_end"
        while j < n and active[j]:
            if (score_onsets[j] - score_onsets[s_i]) >= 0.75 and onset_prob[j] >= tau_split and (
                j + 1 >= n or onset_prob[j] >= onset_prob[j - 1]
            ):
                split_reason = "onset_split"
                break
            j += 1
        s_b = float(score_onsets[s_i])
        pred_dur_from_offset = float(np.expm1(np.clip(offset_log1p[s_i], 0.0, 3.5)))
        e_active = float(score_onsets[j - 1]) + 0.20
        e_off = s_b + max(min_seg_beats, pred_dur_from_offset)
        if j < n and active[j]:
            e_b = max(s_b + min_seg_beats, float(score_onsets[j]) - 0.10)
        else:
            e_b = 0.75 * e_active + 0.25 * e_off
        if (e_b - s_b) >= min_seg_beats:
            segs.append((s_b, e_b, 1.0))
            records.append({
                "start_beat": s_b,
                "end_beat": e_b,
                "length_beats": e_b - s_b,
                "start_index": int(s_i),
                "end_index": int(j - 1),
                "split_reason": split_reason,
                "e_active": e_active,
                "e_offset_head": e_off,
                "active_end_minus_final_end": e_active - e_b,
                "offset_head_end_minus_final_end": e_off - e_b,
                "onset_prob_at_split": float(onset_prob[j]) if j < n else float("nan"),
                "hold_prob_start": float(hold_prob[s_i]),
                "smoothed_hold_start": float(hp[s_i]),
            })
        i = j
    return segs, records, active


def mask_coverage(segs: List[Tuple[float, float, float]]) -> float:
    return float(sum(max(0.0, e - s) for s, e, _d in segs))


def hist_norm(x: np.ndarray, bins: np.ndarray) -> List[float]:
    if len(x) == 0:
        return [0.0] * (len(bins) - 1)
    h, _ = np.histogram(x, bins=bins)
    h = h.astype(np.float64)
    return (h / max(h.sum(), 1.0)).round(8).tolist()


def main() -> None:
    t0 = time.time()
    seed_everything(DEFAULT_SEED)
    torch.set_num_threads(4)
    s15 = load_s15()
    split = json.loads(SPLIT_FILE.read_text())
    asap_root = ROOT / "data" / "raw" / "asap-dataset"
    meta = pd.read_csv(asap_root / "metadata.csv")
    meta_by_id = {str(r["midi_performance"]): r for _i, r in meta.iterrows()}

    jobs = []
    for path in split["performances"]["test"]:
        row = meta_by_id.get(path)
        if row is not None and float(row.get("robust_note_alignment", 0.0)) == 1.0:
            jobs.append((str(asap_root), row.to_dict()))
    with mp.get_context("fork").Pool(processes=8) as pool:
        items = [x for x in pool.map(extract_item_job, jobs, chunksize=4) if x is not None]
    order = {p: i for i, p in enumerate(split["performances"]["test"])}
    items.sort(key=lambda x: order[x["id"]])

    p_ck = torch.load(CHECKPOINTS_DIR / "stage3_pedal_interval_head.pt", map_location="cpu", weights_only=False)
    pmodel = s15.PedalIntervalTransformer(d_model=128, nhead=4, num_layers=4, dim_ff=256, dropout=0.12)
    pmodel.load_state_dict(p_ck["model_state"])
    pmodel.eval()
    tau_h = float(p_ck.get("selected_tau_hold", 0.64))
    tau_s = float(p_ck.get("selected_tau_split", 0.45))

    rows = []
    all_records = []
    for idx, it in enumerate(items):
        pr = s15.predict_pedal_piece(pmodel, it, source_id=0)
        hp = smooth_hold(pr["hold_prob"])
        active = hp >= tau_h
        raw_segs = raw_active_runs(it["score_onsets"], active)
        final_segs, records, _ = instrumented_decode(
            it["score_onsets"], pr["hold_prob"], pr["onset_prob"], pr["release_prob"], pr["offset_log1p"], tau_h, tau_s
        )
        for ri, rec in enumerate(records):
            rec.update({"piece_idx": idx, "id": it["id"], "canonical_piece": it["canonical_piece"], "segment_index": ri})
        all_records.extend(records)

        meta_row = meta_by_id[it["id"]]
        am = load_asap_score_alignment_map(asap_root, str(meta_row["parangonada_data_folder"]))
        t_arr, b_arr = s15.build_time_to_beat_map(am)
        rn, rp, _ = parse_midi_performance(it["midi_performance_path"])
        b0 = float(it["score_onsets"][0])
        b1 = float(it["score_onsets"][-1] + it["score_durs"][-1])
        ref_segs = s15.pedals_to_beat_segments(rp, t_arr, b_arr, b0, b1)
        piece_len = max(1e-6, b1 - b0)

        rows.append({
            "idx": idx,
            "id": it["id"],
            "canonical_piece": it["canonical_piece"],
            "hold_prob_min": float(np.min(pr["hold_prob"])),
            "hold_prob_mean": float(np.mean(pr["hold_prob"])),
            "hold_prob_max": float(np.max(pr["hold_prob"])),
            "active_fraction_notes": float(np.mean(active)),
            "raw_n": len(raw_segs),
            "final_n": len(final_segs),
            "ref_n": len(ref_segs),
            "raw_len_total_beats": mask_coverage(raw_segs),
            "final_len_total_beats": mask_coverage(final_segs),
            "ref_len_total_beats": mask_coverage(ref_segs),
            "raw_coverage_frac": mask_coverage(raw_segs) / piece_len,
            "final_coverage_frac": mask_coverage(final_segs) / piece_len,
            "ref_coverage_frac": mask_coverage(ref_segs) / piece_len,
            "raw_lengths": dwell_lengths(raw_segs).tolist(),
            "final_lengths": dwell_lengths(final_segs).tolist(),
            "ref_lengths": dwell_lengths(ref_segs).tolist(),
            "raw_iou": s15.score_pedal_intervals(raw_segs, ref_segs, b0, b1)["pedal_interval_iou"],
            "final_iou": s15.score_pedal_intervals(final_segs, ref_segs, b0, b1)["pedal_interval_iou"],
        })

    bins = np.concatenate([[0.0], np.geomspace(0.05, 32.0, 20)])
    raw_all = np.concatenate([np.asarray(r["raw_lengths"], dtype=np.float64) for r in rows if len(r["raw_lengths"])])
    final_all = np.concatenate([np.asarray(r["final_lengths"], dtype=np.float64) for r in rows if len(r["final_lengths"])])
    ref_all = np.concatenate([np.asarray(r["ref_lengths"], dtype=np.float64) for r in rows if len(r["ref_lengths"])])
    raw_all = np.clip(raw_all, 0.0, 32.0); final_all = np.clip(final_all, 0.0, 32.0); ref_all = np.clip(ref_all, 0.0, 32.0)

    # Human-pair dwell floor recomputed from the same reference segment extraction.
    human_pair_vals = []
    by_piece: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_piece.setdefault(r["canonical_piece"], []).append(r)
    for grp in by_piece.values():
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                a = np.asarray(grp[i]["ref_lengths"], dtype=np.float64)
                b = np.asarray(grp[j]["ref_lengths"], dtype=np.float64)
                if len(a) and len(b):
                    human_pair_vals.append(float(js_divergence_hist(np.clip(a, 0, 32), np.clip(b, 0, 32), bins)))

    gaps = []
    for r in rows:
        # Recover gaps from records belonging to this piece.
        recs = [x for x in all_records if x["piece_idx"] == r["idx"]]
        for a, b in zip(recs, recs[1:]):
            gaps.append(float(b["start_beat"] - a["end_beat"]))
    gaps_a = np.asarray(gaps, dtype=np.float64)
    end_diffs = np.asarray([x["active_end_minus_final_end"] for x in all_records], dtype=np.float64)
    onset_counts = {}
    for x in all_records:
        onset_counts[x["split_reason"]] = onset_counts.get(x["split_reason"], 0) + 1

    summary = {
        "n_test_items": len(rows),
        "tau_hold": tau_h,
        "tau_split": tau_s,
        "hold_prob_mean_of_piece_means": float(np.mean([r["hold_prob_mean"] for r in rows])),
        "hold_prob_min_of_piece_mins": float(np.min([r["hold_prob_min"] for r in rows])),
        "active_note_fraction_mean": float(np.mean([r["active_fraction_notes"] for r in rows])),
        "raw_segments_mean": float(np.mean([r["raw_n"] for r in rows])),
        "final_segments_mean": float(np.mean([r["final_n"] for r in rows])),
        "ref_segments_mean": float(np.mean([r["ref_n"] for r in rows])),
        "raw_coverage_frac_mean": float(np.mean([r["raw_coverage_frac"] for r in rows])),
        "final_coverage_frac_mean": float(np.mean([r["final_coverage_frac"] for r in rows])),
        "ref_coverage_frac_mean": float(np.mean([r["ref_coverage_frac"] for r in rows])),
        "raw_iou_mean": float(np.mean([r["raw_iou"] for r in rows])),
        "final_iou_mean": float(np.mean([r["final_iou"] for r in rows])),
        "raw_dwell_jsd_mean": float(np.mean([js_divergence_hist(np.clip(np.asarray(r["raw_lengths"]), 0, 32), np.clip(np.asarray(r["ref_lengths"]), 0, 32), bins) if len(r["raw_lengths"]) or len(r["ref_lengths"]) else 0.0 for r in rows])),
        "final_dwell_jsd_mean": float(np.mean([js_divergence_hist(np.clip(np.asarray(r["final_lengths"]), 0, 32), np.clip(np.asarray(r["ref_lengths"]), 0, 32), bins) if len(r["final_lengths"]) or len(r["ref_lengths"]) else 0.0 for r in rows])),
        "human_pair_dwell_jsd_mean": float(np.mean(human_pair_vals)),
        "raw_pooled_dwell_jsd": float(js_divergence_hist(raw_all, ref_all, bins)),
        "final_pooled_dwell_jsd": float(js_divergence_hist(final_all, ref_all, bins)),
        "split_reason_counts": onset_counts,
        "onset_split_fraction": float(onset_counts.get("onset_split", 0) / max(len(all_records), 1)),
        "active_end_minus_final_end_mean": float(np.mean(end_diffs)) if len(end_diffs) else float("nan"),
        "active_end_minus_final_end_median": float(np.median(end_diffs)) if len(end_diffs) else float("nan"),
        "adjacent_segment_gap_mean": float(np.mean(gaps_a)) if len(gaps_a) else float("nan"),
        "adjacent_segment_gap_median": float(np.median(gaps_a)) if len(gaps_a) else float("nan"),
        "adjacent_segment_gaps_le_0_10": int(np.sum(gaps_a <= 0.10)) if len(gaps_a) else 0,
        "adjacent_segment_gaps_le_0_25": int(np.sum(gaps_a <= 0.25)) if len(gaps_a) else 0,
        "adjacent_segment_gaps_le_0_50": int(np.sum(gaps_a <= 0.50)) if len(gaps_a) else 0,
        "adjacent_segment_gaps_total": int(len(gaps_a)),
    }
    pooled = {
        "dwell_bins_beats": bins.round(6).tolist(),
        "raw_active_hist": hist_norm(raw_all, bins),
        "final_decode_hist": hist_norm(final_all, bins),
        "human_hist": hist_norm(ref_all, bins),
        "raw_lengths_beats": raw_all.round(5).tolist(),
        "final_lengths_beats": final_all.round(5).tolist(),
        "human_lengths_beats": ref_all.round(5).tolist(),
    }

    def clean(obj):
        if isinstance(obj, dict): return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list): return [clean(v) for v in obj]
        if isinstance(obj, float) and not np.isfinite(obj): return None
        return obj

    out = clean({
        "wall_clock_sec": round(time.time() - t0, 2),
        "provenance": {
            "script": "scripts/21_pedal_decoder_diagnosis.py",
            "split": "harness/asap_split_v1.json frozen ASAP test",
            "split_sha256": split.get("sha256"),
            "pedal_head_checkpoint": "checkpoints/stage3_pedal_interval_head.pt",
            "tau_hold": tau_h,
            "tau_split": tau_s,
            "seed": DEFAULT_SEED,
            "note": "boundary decode is deterministic; depth values are irrelevant here and set to 1.0",
        },
        "summary": summary,
        "pooled": pooled,
        "per_piece": rows,
        "segment_records": all_records,
    })
    path = OUTPUTS_DIR / "pedal_decoder_diagnosis.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
