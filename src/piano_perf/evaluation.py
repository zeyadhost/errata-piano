"""Standardized score-anchored evaluation across Stages 1-5 on frozen ASAP test split.

Metrics (all score-anchored using ASAP note-level alignments — NEVER affine time matching):
  - score_anchored_note_f1 : exact score-position Note F1 (no time tolerance; accounts for
    real human deletions/insertions from ASAP align.csv and model missed/extra/wrong notes)
  - beat_err_median / beat_err_p90 : median and 90th percentile absolute timing deviation
    in beat units (bar-anchored, tempo-invariant)
  - same_hand_ioi_err_median_beats / mean : successive same-hand IOI deviation in beats
  - onset_error_ms : local beat-anchored onset error converted to ms at reference tempo
  - vel_mae : per-note MIDI velocity MAE (0-127) on matched score notes
  - jsd_{velocity,duration,ioi,pedal}, mean_jsd (per-piece & pooled, 20 bins)
  - ia_{velocity,duration,ioi,pedal}, mean_ia (20-bin histogram intersection area)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .midi_io import (
    NoteEvent,
    PedalEvent,
    clip_targets,
    compute_expressive_jsds,
    compute_score_anchored_timing_metrics,
    extract_performance_distributions,
    histogram_intersection_area,
    js_divergence_hist,
    parse_midi_performance,
    targets_to_performance,
)


def load_asap_score_alignment_map(asap_root: Path, parangonada_rel: str) -> Dict[str, Any]:
    """Load exact score-anchored note map from ASAP parangonada CSVs for one performance.

    Returns dict mapping canonical score position key (round(onset_beat, 3), pitch, occ_idx) ->
      {onset_sec, duration_sec, velocity, pitch, onset_beat, part_id}
    plus n_deletions, n_insertions, total_score_notes, and matched_keys set.
    """
    pf_dir = asap_root / parangonada_rel
    part_df = pd.read_csv(pf_dir / "part.csv")
    ppart_df = pd.read_csv(pf_dir / "ppart.csv")
    align_df = pd.read_csv(pf_dir / "align.csv")

    # Assign canonical score position keys (beat_rounded, pitch, occ_idx) to every score note in part.csv
    part_df = part_df.sort_values(["onset_beat", "pitch", "id"]).reset_index(drop=True)
    occ_counter: Dict[Tuple[float, int], int] = {}
    part_key_by_id: Dict[str, Tuple[float, int, int]] = {}
    part_beat_by_id: Dict[str, float] = {}
    part_pitch_by_id: Dict[str, int] = {}
    for _, r in part_df.iterrows():
        b_q = round(float(r["onset_beat"]), 3)
        p_i = int(r["pitch"])
        occ = occ_counter.get((b_q, p_i), 0)
        occ_counter[(b_q, p_i)] = occ + 1
        pid = str(r["id"])
        part_key_by_id[pid] = (b_q, p_i, occ)
        part_beat_by_id[pid] = float(r["onset_beat"])
        part_pitch_by_id[pid] = p_i

    ppart_by_id = {
        str(r["id"]): (float(r["onset_sec"]), float(r["duration_sec"]), float(r["velocity"]), int(r["pitch"]))
        for _, r in ppart_df.iterrows()
    }

    matched: Dict[Tuple[float, int, int], Dict[str, float]] = {}
    n_del = 0
    n_ins = 0
    for _, a in align_df.iterrows():
        mt = int(a["matchtype"])
        pid = str(a["partid"])
        ppid = str(a["ppartid"])
        if mt == 0 and pid in part_key_by_id and ppid in ppart_by_id:
            on_s, dur_s, vel_f, p_perf = ppart_by_id[ppid]
            k = part_key_by_id[pid]
            matched[k] = {
                "onset_sec": on_s,
                "duration_sec": dur_s,
                "velocity": vel_f,
                "pitch": p_perf,
                "onset_beat": part_beat_by_id[pid],
            }
        elif mt == 1:
            n_del += 1
        elif mt == 2:
            n_ins += 1

    return {
        "matched": matched,
        "matched_keys": set(matched.keys()),
        "all_score_keys": set(part_key_by_id.values()),
        "n_deletions": n_del,
        "n_insertions": n_ins,
        "total_score_notes": len(part_df),
    }


def score_anchored_pair_metrics(
    map_a: Dict[str, Any],
    map_b: Dict[str, Any],
    beat_tol: float = 0.15,
) -> Dict[str, float]:
    """Compare two performances of the same score by score position.

    Returns:
      - score_fidelity_copy (alias note_f1): score-position F1 over shared score universe (penalizes human insertions/deletions)
      - comparable_note_f1: restricted strictly to score notes that BOTH performances contain, matched by score position
        within bar-anchored beat timing tolerance (`beat_tol` beats) so ornaments/deletions do not bias comparison
      - note_count_delta_a / b: performed notes minus written score notes
    """
    keys_a: Set[Tuple[float, int, int]] = map_a["matched_keys"]
    keys_b: Set[Tuple[float, int, int]] = map_b["matched_keys"]

    # When two performances use repeat variants of the same piece, intersect on shared score universe
    common_score_universe = map_a["all_score_keys"] & map_b["all_score_keys"]
    if len(common_score_universe) < 16:
        return {}

    played_a = keys_a & common_score_universe
    played_b = keys_b & common_score_universe
    tp = len(played_a & played_b)

    # Scale insertions proportionally to shared score universe (exact 1.0 when same score edition)
    scale_a = len(common_score_universe) / max(map_a["total_score_notes"], 1)
    scale_b = len(common_score_universe) / max(map_b["total_score_notes"], 1)
    denom_a = len(played_a) + map_a["n_insertions"] * scale_a
    denom_b = len(played_b) + map_b["n_insertions"] * scale_b

    prec = tp / max(denom_a, 1.0)
    rec = tp / max(denom_b, 1.0)
    note_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Extract matched common note streams sorted by score beat, then pitch
    common_keys = sorted(played_a & played_b)
    if len(common_keys) < 12:
        return {"score_fidelity_copy": note_f1, "note_f1": note_f1, "precision": prec, "recall": rec}

    sb = np.array([map_a["matched"][k]["onset_beat"] for k in common_keys], dtype=np.float64)
    pit = np.array([k[1] for k in common_keys], dtype=np.int32)
    on_a = np.array([map_a["matched"][k]["onset_sec"] for k in common_keys], dtype=np.float64)
    on_b = np.array([map_b["matched"][k]["onset_sec"] for k in common_keys], dtype=np.float64)
    vel_a = np.array([map_a["matched"][k]["velocity"] for k in common_keys], dtype=np.float64)
    vel_b = np.array([map_b["matched"][k]["velocity"] for k in common_keys], dtype=np.float64)

    timing = compute_score_anchored_timing_metrics(sb, pit, on_a, on_b)
    # Comparable Note F1 on shared score notes: fraction matched in bar-anchored beat timing <= beat_tol
    comp_f1 = compute_comparable_timing_f1(sb, on_a, on_b, beat_tol=beat_tol)
    delta_a = int(len(keys_a) + map_a["n_insertions"] - map_a["total_score_notes"])
    delta_b = int(len(keys_b) + map_b["n_insertions"] - map_b["total_score_notes"])
    return {
        "score_fidelity_copy": float(note_f1),
        "note_f1": float(note_f1),
        "comparable_note_f1": float(comp_f1),
        "note_count_delta_a": delta_a,
        "note_count_delta_b": delta_b,
        "precision": float(prec),
        "recall": float(rec),
        "vel_mae": float(np.mean(np.abs(vel_a - vel_b))),
        **timing,
    }


def compute_comparable_timing_f1(
    score_onsets_beat: np.ndarray,
    pred_onsets_sec: np.ndarray,
    ref_onsets_sec: np.ndarray,
    beat_tol: float = 0.15,
    bar_beats: float = 4.0,
) -> float:
    """Compute Comparable Note F1 strictly on shared score notes present in both performances.

    Both streams are already aligned 1-to-1 by score position (beat, pitch, occurrence);
    a shared note is counted as a true positive when its bar-anchored timing agrees within
    `beat_tol` beats (default 0.15 beats, tempo-invariant). Because N_pred == N_ref == N_shared,
    precision == recall == F1.
    """
    n = len(score_onsets_beat)
    if n < 4:
        return 0.0
    bar_idx = np.floor((score_onsets_beat - score_onsets_beat[0]) / bar_beats).astype(np.int64)
    uniq_bars = np.unique(bar_idx)
    bar_spb_p, bar_spb_r = {}, {}
    for b in uniq_bars:
        m = bar_idx == b
        db = float(score_onsets_beat[m][-1] - score_onsets_beat[m][0])
        if db >= 0.5:
            dt_p = float(pred_onsets_sec[m][-1] - pred_onsets_sec[m][0])
            dt_r = float(ref_onsets_sec[m][-1] - ref_onsets_sec[m][0])
            if dt_p > 0.02:
                bar_spb_p[b] = float(np.clip(dt_p / db, 0.15, 3.5))
            if dt_r > 0.02:
                bar_spb_r[b] = float(np.clip(dt_r / db, 0.15, 3.5))
    glob_spb_p = float(np.median(list(bar_spb_p.values()))) if bar_spb_p else 0.5
    glob_spb_r = float(np.median(list(bar_spb_r.values()))) if bar_spb_r else 0.5

    hits = 0
    total = 0
    for b in uniq_bars:
        m = bar_idx == b
        idx = np.where(m)[0]
        if len(idx) == 0:
            continue
        sp_p = bar_spb_p.get(b, glob_spb_p)
        sp_r = bar_spb_r.get(b, glob_spb_r)
        rel_p = (pred_onsets_sec[idx] - pred_onsets_sec[idx[0]]) / max(sp_p, 0.05)
        rel_r = (ref_onsets_sec[idx] - ref_onsets_sec[idx[0]]) / max(sp_r, 0.05)
        errs = np.abs(rel_p - rel_r)
        hits += int(np.sum(errs <= beat_tol))
        total += len(idx)
    return float(hits / max(total, 1))


def compute_model_percentile_in_human_dist(
    model_per_piece: List[Dict[str, Any]],
    human_pair_by_piece: Dict[str, List[Dict[str, float]]],
    metric: str = "mean_jsd",
) -> float:
    """Compute mean percentile rank (0-100) of model metric inside the same-piece human distribution.

    For lower-is-better metrics (mean_jsd, vel_mae, jsd_duration, jsd_pedal):
      50 = median human pair, 0 = better than all human pairs, 100 = worse than all human pairs.
    Falls back to pooled ASAP test human distribution for pieces with only 1 human performance.
    """
    pooled_h = [x[metric] for lst in human_pair_by_piece.values() for x in lst if metric in x]
    if not pooled_h:
        return float("nan")
    pooled_arr = np.asarray(pooled_h, dtype=np.float64)
    pcts = []
    for row in model_per_piece:
        if metric not in row:
            continue
        val = float(row[metric])
        cp = row.get("canonical_piece", "")
        h_vals = [x[metric] for x in human_pair_by_piece.get(cp, []) if metric in x]
        ref_arr = np.asarray(h_vals, dtype=np.float64) if len(h_vals) >= 2 else pooled_arr
        # Mid-rank percentile in [0, 100]
        lt = float(np.sum(ref_arr < val))
        eq = float(np.sum(ref_arr == val))
        pcts.append(100.0 * (lt + 0.5 * eq) / len(ref_arr))
    return float(np.mean(pcts)) if pcts else float("nan")


def item_to_score_notes(item: Dict[str, Any]) -> List[NoteEvent]:
    """Reconstruct beat-indexed score NoteEvents from a processed aligned item."""
    pitches = item["pitches"]
    onsets = item["score_onsets"]
    durs = item["score_durs"]
    out: List[NoteEvent] = []
    for i in range(len(pitches)):
        o = float(onsets[i])
        d = float(max(0.05, durs[i]))
        out.append(NoteEvent(pitch=int(pitches[i]), onset=o, offset=o + d, velocity=80, note_id=f"s{i}"))
    return out


def predict_full_piece_windows(
    item: Dict[str, Any],
    predict_window_fn: Callable[[np.ndarray, np.ndarray, int, int], np.ndarray],
    window_len: int = 128,
    stride: int = 96,
) -> np.ndarray:
    """Overlap-blend window predictions across an entire piece of arbitrary length N -> (N, 5)."""
    s_feats = item["score_feats"]
    pitches = item["pitches"]
    n = len(pitches)
    acc = np.zeros((n, 5), dtype=np.float64)
    wsum = np.zeros((n, 1), dtype=np.float64)

    starts = list(range(0, max(1, n - window_len + 1), stride))
    if not starts or starts[-1] + window_len < n:
        starts.append(max(0, n - window_len))
    starts = sorted(set(starts))

    for st in starts:
        en = min(n, st + window_len)
        L = en - st
        pred = predict_window_fn(s_feats[st:en], pitches[st:en], st, en)
        w = np.ones((L, 1), dtype=np.float64)
        if len(starts) > 1:
            ramp = min(16, L // 4)
            if st > 0 and ramp > 0:
                w[:ramp, 0] = np.linspace(0.2, 1.0, ramp)
            if en < n and ramp > 0:
                w[-ramp:, 0] = np.linspace(1.0, 0.2, ramp)
        acc[st:en] += pred[:L] * w
        wsum[st:en] += w

    return clip_targets((acc / np.maximum(wsum, 1e-6)).astype(np.float32))


def predict_full_piece_batched(
    item: Dict[str, Any],
    predict_batch_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, List[int]], np.ndarray],
    window_len: int = 128,
    stride: int = 96,
    max_batch: int = 32,
) -> np.ndarray:
    """Fast batched overlap-blended full-piece window prediction -> (N, 5)."""
    s_feats = item["score_feats"]
    pitches = item["pitches"]
    n = len(pitches)
    acc = np.zeros((n, 5), dtype=np.float64)
    wsum = np.zeros((n, 1), dtype=np.float64)

    starts = list(range(0, max(1, n - window_len + 1), stride))
    if not starts or starts[-1] + window_len < n:
        starts.append(max(0, n - window_len))
    starts = sorted(set(starts))

    for b0 in range(0, len(starts), max_batch):
        b_starts = starts[b0 : b0 + max_batch]
        bs = len(b_starts)
        sf_b = np.zeros((bs, window_len, s_feats.shape[1]), dtype=np.float32)
        pit_b = np.full((bs, window_len), 60, dtype=np.int64)
        pm_b = np.ones((bs, window_len), dtype=bool)
        lengths = []
        for k, st in enumerate(b_starts):
            en = min(n, st + window_len)
            L = en - st
            sf_b[k, :L] = s_feats[st:en]
            pit_b[k, :L] = pitches[st:en]
            pm_b[k, :L] = False
            lengths.append(L)

        preds = predict_batch_fn(sf_b, pit_b, pm_b, b_starts)
        for k, st in enumerate(b_starts):
            L = lengths[k]
            en = st + L
            w = np.ones((L, 1), dtype=np.float64)
            if len(starts) > 1:
                ramp = min(16, L // 4)
                if st > 0 and ramp > 0:
                    w[:ramp, 0] = np.linspace(0.2, 1.0, ramp)
                if en < n and ramp > 0:
                    w[-ramp:, 0] = np.linspace(1.0, 0.2, ramp)
            acc[st:en] += preds[k, :L] * w
            wsum[st:en] += w

    return clip_targets((acc / np.maximum(wsum, 1e-6)).astype(np.float32))


def evaluate_predictions_on_split(
    items: List[Dict[str, Any]],
    pred_targets_list: List[np.ndarray],
    postprocess_fn: Optional[
        Callable[[Dict[str, Any], List[NoteEvent], List[PedalEvent]], Tuple[List[NoteEvent], List[PedalEvent]]]
    ] = None,
) -> Dict[str, Any]:
    """Evaluate predicted (N, 5) targets across ASAP test split using score-anchored metrics.

    Every metric is score-anchored:
      - note_f1: score-position F1 (no time tolerance) against the aligned human performance
        (accounting for human deletions/insertions and any model deletions/insertions/substitutions)
      - beat_err_median, beat_err_p90: timing error in beats (bar-anchored)
      - same_hand_ioi_err_median_beats, same_hand_ioi_err_mean_beats: same-hand rhythmic IOI deviation in beats
      - onset_error_ms: local beat-anchored onset deviation in ms
      - vel_mae: aligned per-note velocity MAE (0-127)
      - jsd_{velocity,duration,ioi,pedal}, mean_jsd (per-piece and pooled, 20 bins)
      - ia_{velocity,duration,ioi,pedal}, mean_ia (per-piece and pooled, 20 bins)
    """
    note_f1s, comp_f1s, score_f1s, vel_maes, note_deltas = [], [], [], [], []
    beat_meds, beat_p90s, ioi_meds, ioi_means, onset_ms_list = [], [], [], [], []
    jsd_v, jsd_d, jsd_i, jsd_p = [], [], [], []
    ia_v, ia_d, ia_i, ia_p = [], [], [], []

    pooled_pred_vel, pooled_ref_vel = [], []
    pooled_pred_dur, pooled_ref_dur = [], []
    pooled_pred_ioi, pooled_ref_ioi = [], []
    pooled_pred_ped, pooled_ref_ped = [], []
    per_piece: List[Dict[str, Any]] = []

    for item, pred_t in zip(items, pred_targets_list):
        score_notes = item_to_score_notes(item)
        true_t = item["targets"]
        n_matched = len(score_notes)

        vel_mae_piece = float(np.mean(np.abs(pred_t[:, 3] - true_t[:, 3]) * 127.0))

        # Reconstruct both predicted and aligned-reference performance note streams on the exact same score positions
        pred_notes_clean, pred_pedals_clean = targets_to_performance(score_notes, pred_t)
        ref_notes_aligned, _ = targets_to_performance(score_notes, true_t)

        # Keep clean note onset vector aligned by score index before optional Stage 4 mistake channel
        pred_onsets_by_idx = np.array([n.onset for n in pred_notes_clean], dtype=np.float64)
        ref_onsets_by_idx = np.array([n.onset for n in ref_notes_aligned], dtype=np.float64)

        if postprocess_fn is not None:
            pred_notes, pred_pedals = postprocess_fn(item, pred_notes_clean, pred_pedals_clean)
        else:
            pred_notes, pred_pedals = pred_notes_clean, pred_pedals_clean

        # Real human performance MIDI on disk for JSD / IA distributions
        if "midi_performance_path" in item:
            ref_notes_disk, ref_pedals_disk, _ = parse_midi_performance(item["midi_performance_path"])
        else:
            ref_notes_disk, ref_pedals_disk = ref_notes_aligned, pred_pedals_clean

        # score_fidelity_copy (formerly note_f1): fixed by construction for score-copying Stages 1-3
        ec = item.get("error_counts", {})
        human_extra = int(ec.get("extra_note", 0))
        human_missed = int(ec.get("missed_note", 0))

        pred_by_sid: Dict[str, Tuple[int, float]] = {}
        model_extra = 0
        for pn in pred_notes:
            if pn.note_id.startswith("s") and "_" not in pn.note_id:
                pred_by_sid[pn.note_id] = (pn.pitch, pn.onset)
            else:
                model_extra += 1

        shared_idx = []
        shared_pred_onsets = []
        tp = 0
        for idx_s, sn in enumerate(score_notes):
            sid = f"s{idx_s}"
            if sid in pred_by_sid and pred_by_sid[sid][0] == sn.pitch:
                tp += 1
                shared_idx.append(idx_s)
                shared_pred_onsets.append(pred_by_sid[sid][1])

        model_total = len(pred_notes) + (human_missed if postprocess_fn is None else 0)
        human_total = n_matched + human_extra
        prec = tp / max(model_total, 1)
        rec = tp / max(human_total, 1)
        score_fidelity_copy = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        # comparable_note_f1: strictly on score notes BOTH performances contain, matched by score position + 0.15-beat timing
        if len(shared_idx) >= 4:
            si_arr = np.asarray(shared_idx, dtype=np.int64)
            comp_f1 = compute_comparable_timing_f1(
                item["score_onsets"][si_arr],
                np.asarray(shared_pred_onsets, dtype=np.float64),
                ref_onsets_by_idx[si_arr],
                beat_tol=0.15,
            )
        else:
            comp_f1 = 0.0

        # note_count_delta: performed notes minus written score notes (0 for score-copying Stages 1-3)
        model_note_count_delta = int(len(pred_notes) - n_matched)

        # Score fidelity F1 against the written score itself
        sf_prec = tp / max(len(pred_notes), 1)
        sf_rec = tp / max(n_matched, 1)
        score_fid_f1 = (2.0 * sf_prec * sf_rec / (sf_prec + sf_rec)) if (sf_prec + sf_rec) > 0 else 0.0

        # Beat-unit timing & same-hand IOI metrics on score-aligned notes
        timing = compute_score_anchored_timing_metrics(
            item["score_onsets"], item["pitches"], pred_onsets_by_idx, ref_onsets_by_idx
        )

        # 20-bin JSD & Histogram Intersection Area (IA) against true disk human MIDI
        dists = compute_expressive_jsds(pred_notes, pred_pedals, ref_notes_disk, ref_pedals_disk)

        note_f1s.append(score_fidelity_copy)
        comp_f1s.append(comp_f1)
        score_f1s.append(score_fid_f1)
        vel_maes.append(vel_mae_piece)
        note_deltas.append(model_note_count_delta)
        beat_meds.append(timing["beat_err_median"])
        beat_p90s.append(timing["beat_err_p90"])
        ioi_meds.append(timing["same_hand_ioi_err_median_beats"])
        ioi_means.append(timing["same_hand_ioi_err_mean_beats"])
        onset_ms_list.append(timing["onset_err_ms_local"])

        jsd_v.append(dists["jsd_velocity"])
        jsd_d.append(dists["jsd_duration"])
        jsd_i.append(dists["jsd_ioi"])
        jsd_p.append(dists["jsd_pedal"])
        ia_v.append(dists["ia_velocity"])
        ia_d.append(dists["ia_duration"])
        ia_i.append(dists["ia_ioi"])
        ia_p.append(dists["ia_pedal"])

        pd_dist = extract_performance_distributions(pred_notes, pred_pedals)
        rd_dist = extract_performance_distributions(ref_notes_disk, ref_pedals_disk)
        pooled_pred_vel.append(pd_dist["velocity"])
        pooled_ref_vel.append(rd_dist["velocity"])
        pooled_pred_dur.append(pd_dist["duration"])
        pooled_ref_dur.append(rd_dist["duration"])
        pooled_pred_ioi.append(pd_dist["ioi"])
        pooled_ref_ioi.append(rd_dist["ioi"])
        pooled_pred_ped.append(pd_dist["pedal"])
        pooled_ref_ped.append(rd_dist["pedal"])

        piece_mean_jsd = float(np.mean([dists["jsd_velocity"], dists["jsd_duration"], dists["jsd_ioi"], dists["jsd_pedal"]]))
        per_piece.append(
            {
                "id": item["id"],
                "canonical_piece": item["canonical_piece"],
                "score_fidelity_copy": round(score_fidelity_copy, 4),
                "note_f1": round(score_fidelity_copy, 4),
                "comparable_note_f1": round(comp_f1, 4),
                "note_count_delta": model_note_count_delta,
                "score_fidelity_f1": round(score_fid_f1, 4),
                "vel_mae": round(vel_mae_piece, 3),
                "mean_jsd": round(piece_mean_jsd, 4),
                "beat_err_median": round(timing["beat_err_median"], 4),
                "beat_err_p90": round(timing["beat_err_p90"], 4),
                "same_hand_ioi_err_median_beats": round(timing["same_hand_ioi_err_median_beats"], 4),
                "onset_error_ms": round(timing["onset_err_ms_local"], 2),
                **{k: round(v, 4) for k, v in dists.items()},
            }
        )

    # Aggregate comparable_note_f1 per canonical piece across the 26 test pieces, then mean & SD across pieces!
    by_piece_comp: Dict[str, List[float]] = {}
    for row in per_piece:
        by_piece_comp.setdefault(row["canonical_piece"], []).append(row["comparable_note_f1"])
    piece_comp_means = np.array([float(np.mean(v)) for v in by_piece_comp.values()], dtype=np.float64)
    delta_arr = np.asarray(note_deltas, dtype=np.float64)

    vel_bins = np.linspace(0.0, 128.0, 21)
    dur_bins = np.concatenate([[0.0], np.geomspace(0.02, 6.0, 20)])
    ioi_bins = np.concatenate([[0.0], np.geomspace(0.005, 4.0, 20)])
    ped_bins = np.linspace(0.0, 128.0, 21)

    p_vel, r_vel = np.concatenate(pooled_pred_vel), np.concatenate(pooled_ref_vel)
    p_dur, r_dur = np.concatenate(pooled_pred_dur), np.concatenate(pooled_ref_dur)
    p_ioi, r_ioi = np.concatenate(pooled_pred_ioi), np.concatenate(pooled_ref_ioi)
    p_ped, r_ped = np.concatenate(pooled_pred_ped), np.concatenate(pooled_ref_ped)

    pooled = {
        "pooled_jsd_velocity": js_divergence_hist(p_vel, r_vel, vel_bins),
        "pooled_jsd_duration": js_divergence_hist(p_dur, r_dur, dur_bins),
        "pooled_jsd_ioi": js_divergence_hist(p_ioi, r_ioi, ioi_bins),
        "pooled_jsd_pedal": js_divergence_hist(p_ped, r_ped, ped_bins),
        "pooled_ia_velocity": histogram_intersection_area(p_vel, r_vel, vel_bins),
        "pooled_ia_duration": histogram_intersection_area(p_dur, r_dur, dur_bins),
        "pooled_ia_ioi": histogram_intersection_area(p_ioi, r_ioi, ioi_bins),
        "pooled_ia_pedal": histogram_intersection_area(p_ped, r_ped, ped_bins),
    }

    mean_jsd = float(np.mean([np.mean(jsd_v), np.mean(jsd_d), np.mean(jsd_i), np.mean(jsd_p)]))
    mean_ia = float(np.mean([np.mean(ia_v), np.mean(ia_d), np.mean(ia_i), np.mean(ia_p)]))
    pooled_mean_jsd = float(np.mean([pooled["pooled_jsd_velocity"], pooled["pooled_jsd_duration"], pooled["pooled_jsd_ioi"], pooled["pooled_jsd_pedal"]]))
    pooled_mean_ia = float(np.mean([pooled["pooled_ia_velocity"], pooled["pooled_ia_duration"], pooled["pooled_ia_ioi"], pooled["pooled_ia_pedal"]]))

    return {
        "n_performances": len(items),
        "n_pieces": len(by_piece_comp),
        "score_fidelity_copy": float(np.mean(note_f1s)),
        "note_f1": float(np.mean(note_f1s)),
        "note_f1_std": float(np.std(note_f1s)),
        "comparable_note_f1_mean": float(np.mean(piece_comp_means)),
        "comparable_note_f1_std": float(np.std(piece_comp_means)),
        "comparable_note_f1_per_perf_mean": float(np.mean(comp_f1s)),
        "note_count_delta_median": float(np.median(delta_arr)),
        "note_count_delta_p25": float(np.percentile(delta_arr, 25)),
        "note_count_delta_p75": float(np.percentile(delta_arr, 75)),
        "note_count_delta_iqr": float(np.percentile(delta_arr, 75) - np.percentile(delta_arr, 25)),
        "score_fidelity_f1": float(np.mean(score_f1s)),
        "beat_err_median": float(np.median(beat_meds)),
        "beat_err_p90": float(np.median(beat_p90s)),
        "same_hand_ioi_err_median_beats": float(np.median(ioi_meds)),
        "same_hand_ioi_err_mean_beats": float(np.mean(ioi_means)),
        "onset_error_ms": float(np.median(onset_ms_list)),
        "vel_mae": float(np.mean(vel_maes)),
        "vel_mae_std": float(np.std(vel_maes)),
        "jsd_velocity": float(np.mean(jsd_v)),
        "jsd_duration": float(np.mean(jsd_d)),
        "jsd_ioi": float(np.mean(jsd_i)),
        "jsd_pedal": float(np.mean(jsd_p)),
        "mean_jsd": mean_jsd,
        "ia_velocity": float(np.mean(ia_v)),
        "ia_duration": float(np.mean(ia_d)),
        "ia_ioi": float(np.mean(ia_i)),
        "ia_pedal": float(np.mean(ia_p)),
        "mean_ia": mean_ia,
        **pooled,
        "pooled_mean_jsd": pooled_mean_jsd,
        "pooled_mean_ia": pooled_mean_ia,
        "per_piece": per_piece,
    }
