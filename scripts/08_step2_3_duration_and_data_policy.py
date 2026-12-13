"""Pass Two STEPS 2 & 3: Real-Capture Data Policy (3-Way Ablation) + Decoupled Beat-Unit Duration & Bar Tempo.

Fixes both root causes of the Pass-One duration JSD gap (0.2381 -> target <= 0.08):
  1. Target-definition fix: (n)ASAP's ppart.csv stores sustain-pedal-extended durations (0.1794 oracle JSD vs
     disk MIDI!). Matching each aligned note to raw midi_performance.mid recovers true key-release duration
     (oracle JSD 0.0009).
  2. Representation decoupling (Step 3): predicts duration in beat units (log ratio of nominal score value,
     unclipped [-3.2, +2.8]) separately from a smooth bar-level tempo curve (bar_spb per 4-beat measure),
     reconstructing seconds as dur_beats * bar_spb only at the final step.

Enforces Step 2 Data Policy strictly:
  - Velocity, beat-duration, continuous pedal, and tempo targets: REAL MIDI CAPTURE ONLY (ASAP + MAESTRO;
    MAESTRO's synthetic 120-BPM tempo grid has tempo loss masked, keeping 100% real velocity/dur/pedal).
  - Audio-derived PianoCoRe: notes, pitch, polyphony, and coarse timing ONLY (loss_mask=[1,1,0,0,0]),
    with explicit source token (source_id=2), sampled at reduced weight (15%).
  - At evaluation (val & test): ALWAYS sets source_id=0 (real MIDI capture).
  - Retrains Stage 2 THREE ways on identical architecture/seed/budget:
      (A) ASAP only
      (B) ASAP + MAESTRO   [PRIMARY MODEL]
      (C) ASAP + MAESTRO + PianoCoRe (notes & coarse timing only)
  - Selects ONE (cfg_scale, sigma_0) strictly on ASAP VAL and reports BOTH VAL and TEST at that exact cfg_scale.
  - Hard Gate: jsd_duration <= 0.08 AND mean_jsd <= 0.119 at one stated cfg_scale.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DATA_RAW, DEFAULT_SEED, OUTPUTS_DIR, ensure_dirs, seed_everything
from piano_perf.emotion import CachedSentenceEncoder, extract_performance_emotion_features
from piano_perf.evaluation import (
    compute_comparable_timing_f1,
    compute_model_percentile_in_human_dist,
    item_to_score_notes,
    predict_full_piece_batched,
)
from piano_perf.midi_io import (
    NoteEvent,
    PedalEvent,
    compute_expressive_jsds,
    compute_score_anchored_timing_metrics,
    extract_performance_distributions,
    histogram_intersection_area,
    js_divergence_hist,
    parse_midi_performance,
)
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer


# Wide physical bounds for decoupled v2 targets:
# [0] log_bar_spb (smooth bar-level sec/beat)
# [1] onset_dev_beats (micro-timing deviation in beats)
# [2] log_dur_beat_ratio (log(key_release_dur_beats / score_dur_beats), unclipped staccato..held!)
# [3] velocity_norm (0..1)
# [4] pedal_level (0..1 continuous CC64)
V2_BOUNDS = [
    (-1.85, 1.25),   # log_bar_spb
    (-0.45, 0.45),   # onset_dev_beats
    (-3.20, 2.80),   # log_dur_beat_ratio
    (0.05, 1.00),    # velocity_norm
    (0.00, 1.00),    # pedal_level
]


def clip_v2_targets(t: np.ndarray) -> np.ndarray:
    out = t.astype(np.float32).copy()
    for k, (lo, hi) in enumerate(V2_BOUNDS):
        out[..., k] = np.clip(out[..., k], lo, hi)
    return out


def compute_bar_indices(score_onsets: np.ndarray, bar_beats: float = 4.0) -> np.ndarray:
    if len(score_onsets) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.floor((score_onsets - score_onsets[0] + 1e-6) / bar_beats).astype(np.int64)


def extract_decoupled_asap_item(args: Tuple[Dict[str, Any], str, str]) -> Tuple[str, np.ndarray]:
    """Re-extract decoupled v2 targets for one ASAP performance using TRUE raw-MIDI key-release duration
    and smooth bar-level tempo (bar_spb)."""
    item, asap_dir_str, pf_rel = args
    asap_dir = Path(asap_dir_str)
    pf_dir = asap_dir / pf_rel

    part_df = pd.read_csv(pf_dir / "part.csv")
    ppart_df = pd.read_csv(pf_dir / "ppart.csv")
    align_df = pd.read_csv(pf_dir / "align.csv")
    rn, rp, _ = parse_midi_performance(item["midi_performance_path"])

    # Index raw MIDI notes by pitch -> (onsets, key_release_durs)
    by_p: Dict[int, List[Tuple[float, float]]] = {}
    for n in rn:
        by_p.setdefault(n.pitch, []).append((n.onset, max(0.015, n.offset - n.onset)))
    by_p_arr = {p: (np.array([x[0] for x in v]), np.array([x[1] for x in v])) for p, v in by_p.items()}

    part_by_id = {str(r["id"]): r for _, r in part_df.iterrows()}
    ppart_by_id = {str(r["id"]): r for _, r in ppart_df.iterrows()}

    matched_pairs = []
    for _, a in align_df.iterrows():
        if int(a["matchtype"]) == 0:
            pid, ppid = str(a["partid"]), str(a["ppartid"])
            if pid in part_by_id and ppid in ppart_by_id:
                matched_pairs.append((part_by_id[pid], ppart_by_id[ppid]))
    matched_pairs.sort(key=lambda pair: (round(float(pair[0]["onset_beat"]), 4), int(pair[0]["pitch"])))

    n = len(matched_pairs)
    assert n == len(item["pitches"]), f"Length mismatch on {item['id']}: {n} vs {len(item['pitches'])}"

    score_onsets = np.zeros(n, dtype=np.float64)
    score_durs = np.zeros(n, dtype=np.float64)
    perf_onsets = np.zeros(n, dtype=np.float64)
    key_rel_durs = np.zeros(n, dtype=np.float64)
    perf_vels = np.zeros(n, dtype=np.float32)

    for i, (sr, pr) in enumerate(matched_pairs):
        score_onsets[i] = float(sr["onset_beat"])
        score_durs[i] = float(max(0.05, sr["duration_beat"]))
        po = float(max(0.0, pr["onset_sec"]))
        perf_onsets[i] = po
        perf_vels[i] = float(np.clip(float(pr["velocity"]), 1.0, 127.0)) / 127.0
        pp_p = int(np.clip(int(pr["pitch"]), 21, 108))
        # Match to true key-release duration in disk performance MIDI!
        kr_dur = float(max(0.02, pr["duration_sec"]))
        if pp_p in by_p_arr:
            ons, durs = by_p_arr[pp_p]
            j = int(np.argmin(np.abs(ons - po)))
            if abs(ons[j] - po) <= 0.08:
                kr_dur = float(durs[j])
        key_rel_durs[i] = kr_dur

    # Compute smooth BAR-LEVEL tempo curve bar_spb[bar] (4-beat measures)
    bar_idx = compute_bar_indices(score_onsets, bar_beats=4.0)
    uniq_bars = np.unique(bar_idx)

    # Bar anchor = median onset time & mean score beat of first chord in each bar
    bar_beats_a, bar_times_a = [], []
    for b in uniq_bars:
        idx = np.where(bar_idx == b)[0]
        b0 = score_onsets[idx[0]]
        c_mask = (score_onsets[idx] - b0) <= 0.05
        bar_beats_a.append(float(np.mean(score_onsets[idx[c_mask]])))
        bar_times_a.append(float(np.median(perf_onsets[idx[c_mask]])))
    # Append piece end anchor
    bar_beats_a.append(float(score_onsets[-1]))
    bar_times_a.append(float(perf_onsets[-1]))
    ba = np.asarray(bar_beats_a, dtype=np.float64)
    ta = np.asarray(bar_times_a, dtype=np.float64)

    bar_spb_vals = np.zeros(len(uniq_bars), dtype=np.float64)
    for k in range(len(uniq_bars)):
        db = ba[k + 1] - ba[k]
        dt = ta[k + 1] - ta[k]
        if db >= 0.5 and dt > 0.02:
            bar_spb_vals[k] = float(np.clip(dt / db, 0.16, 3.2))
        else:
            bar_spb_vals[k] = float(bar_spb_vals[k - 1]) if k > 0 else 0.55

    # Light 3-bar smoothing [0.2, 0.6, 0.2] to keep tempo strictly bar-level & smooth
    if len(bar_spb_vals) >= 3:
        bar_spb_vals = np.convolve(np.pad(bar_spb_vals, 1, mode="edge"), [0.2, 0.6, 0.2], mode="valid")

    bar_spb_map = {int(b): float(v) for b, v in zip(uniq_bars, bar_spb_vals)}
    note_bar_spb = np.array([bar_spb_map[int(b)] for b in bar_idx], dtype=np.float64)

    # Bar-integrated beat grid time for micro-timing deviation in beats
    grid_times = np.zeros(n, dtype=np.float64)
    grid_times[0] = perf_onsets[0]
    for i in range(1, n):
        db = max(0.0, score_onsets[i] - score_onsets[i - 1])
        avg_spb = 0.5 * (note_bar_spb[i - 1] + note_bar_spb[i])
        grid_times[i] = grid_times[i - 1] + db * avg_spb
    # Re-anchor each bar's start to actual bar start so micro-timing stays local (no cumulative drift)
    for b in uniq_bars:
        idx = np.where(bar_idx == b)[0]
        shift = float(perf_onsets[idx[0]] - grid_times[idx[0]])
        grid_times[idx] += shift

    onset_dev_beats = np.clip((perf_onsets - grid_times) / np.maximum(note_bar_spb, 0.1), -0.45, 0.45)

    # DECOUPLED BEAT-UNIT NOTE DURATION: fraction of nominal score duration in beat units!
    dur_beats = key_rel_durs / np.maximum(note_bar_spb, 0.1)
    log_dur_beat_ratio = np.clip(np.log(np.maximum(dur_beats, 0.01) / np.maximum(score_durs, 0.05)), -3.20, 2.80)

    # Preserve exact continuous Disklavier CC64 pedal already extracted from MIDI
    pedal_lvl = item["targets"][:, 4].astype(np.float32)

    v2 = np.stack(
        [
            np.log(np.clip(note_bar_spb, 0.16, 3.2)).astype(np.float32),
            onset_dev_beats.astype(np.float32),
            log_dur_beat_ratio.astype(np.float32),
            perf_vels.astype(np.float32),
            pedal_lvl.astype(np.float32),
        ],
        axis=1,
    )
    return item["id"], clip_v2_targets(v2)


def reconstruct_decoupled_performance(
    score_notes: List[NoteEvent],
    targets_v2: np.ndarray,
    start_time_sec: float = 0.0,
) -> Tuple[List[NoteEvent], List[PedalEvent]]:
    """Reconstruct performance MIDI from decoupled v2 targets:
    1. Pool predicted log_bar_spb within each 4-beat bar into a smooth bar-level tempo curve (bar_spb).
    2. Compute note duration strictly in beat units: dur_beats = score_dur * exp(log_dur_beat_ratio).
    3. Multiply by bar_spb ONLY at the final step to get seconds!
    """
    n = len(score_notes)
    if n == 0:
        return [], []
    tgt = clip_v2_targets(targets_v2)
    score_onsets = np.array([x.onset for x in score_notes], dtype=np.float64)
    score_durs = np.array([max(0.05, x.offset - x.onset) for x in score_notes], dtype=np.float64)

    # Step 1: Bar-level tempo curve (average log_bar_spb per 4-beat bar + light 3-bar smoothing)
    bar_idx = compute_bar_indices(score_onsets, bar_beats=4.0)
    uniq_bars = np.unique(bar_idx)
    bar_log_spb = np.array([float(np.mean(tgt[bar_idx == b, 0])) for b in uniq_bars], dtype=np.float64)
    if len(bar_log_spb) >= 3:
        bar_log_spb = np.convolve(np.pad(bar_log_spb, 1, mode="edge"), [0.2, 0.6, 0.2], mode="valid")
    bar_spb_map = {int(b): float(np.exp(np.clip(v, -1.85, 1.25))) for b, v in zip(uniq_bars, bar_log_spb)}
    bar_spb = np.array([bar_spb_map[int(b)] for b in bar_idx], dtype=np.float64)

    # Step 2: Integrate smooth bar tempo along score beats + add beat-unit micro-timing
    grid_times = np.zeros(n, dtype=np.float64)
    grid_times[0] = start_time_sec
    for i in range(1, n):
        db = max(0.0, score_onsets[i] - score_onsets[i - 1])
        avg_spb = 0.5 * (bar_spb[i - 1] + bar_spb[i])
        grid_times[i] = grid_times[i - 1] + db * avg_spb

    onset_dev_sec = tgt[:, 1].astype(np.float64) * bar_spb
    perf_onsets = np.maximum(0.0, grid_times + onset_dev_sec)
    if start_time_sec == 0.0 and perf_onsets.min() > 0.0:
        perf_onsets = perf_onsets - perf_onsets.min()

    # Step 3: Beat-unit duration * bar_spb ONLY AT THE END!
    dur_beats = score_durs * np.exp(tgt[:, 2].astype(np.float64))
    perf_durs = np.clip(dur_beats * bar_spb, 0.02, 10.0)

    vel = np.clip(np.round(tgt[:, 3] * 127.0), 8, 127).astype(np.int32)
    pedal_lvl = np.clip(np.round(tgt[:, 4] * 127.0), 0, 127).astype(np.int32)

    perf_notes = [
        NoteEvent(
            pitch=int(sn.pitch),
            onset=float(perf_onsets[i]),
            offset=float(perf_onsets[i] + perf_durs[i]),
            velocity=int(vel[i]),
            note_id=sn.note_id,
            staff=sn.staff,
        )
        for i, sn in enumerate(score_notes)
    ]

    pedal_events: List[PedalEvent] = []
    last_val = -1
    for idx in np.argsort(perf_onsets):
        t = float(perf_onsets[idx])
        v = int(pedal_lvl[idx])
        if last_val < 0 or abs(v - last_val) >= 4:
            pedal_events.append(PedalEvent(time=t, value=v))
            last_val = v
    if perf_notes:
        pedal_events.append(PedalEvent(time=float(max(x.offset for x in perf_notes) + 0.1), value=0))

    perf_notes.sort(key=lambda x: (round(x.onset, 5), x.pitch))
    return perf_notes, pedal_events


def evaluate_decoupled_on_split(
    items: List[Dict[str, Any]],
    pred_targets_v2: List[np.ndarray],
    human_pair_by_piece: Dict[str, List[Dict[str, float]]],
) -> Dict[str, Any]:
    """Evaluate decoupled v2 predictions with honest Step-1 + Step-6 columns on ASAP val/test."""
    copy_f1s, comp_f1s, vel_maes, note_deltas = [], [], [], []
    beat_meds, beat_p90s, ioi_meds, onset_ms_list = [], [], [], []
    jsd_v, jsd_d, jsd_i, jsd_p = [], [], [], []
    ia_v, ia_d, ia_i, ia_p = [], [], [], []
    pooled_pv, pooled_rv, pooled_pd, pooled_rd, pooled_pi, pooled_ri, pooled_pp, pooled_rp = [], [], [], [], [], [], [], []
    per_piece = []

    for item, pred_t in zip(items, pred_targets_v2):
        sn = item_to_score_notes(item)
        true_v2 = item["targets_v2"]
        n_m = len(sn)
        vel_mae_p = float(np.mean(np.abs(pred_t[:, 3] - true_v2[:, 3]) * 127.0))

        pn, pp = reconstruct_decoupled_performance(sn, pred_t)
        rn_al, _ = reconstruct_decoupled_performance(sn, true_v2)
        pred_on = np.array([n.onset for n in pn], dtype=np.float64)
        ref_on = np.array([n.onset for n in rn_al], dtype=np.float64)
        rn_disk, rp_disk, _ = parse_midi_performance(item["midi_performance_path"])

        # score_fidelity_copy
        ec = item.get("error_counts", {})
        h_ext, h_mis = int(ec.get("extra_note", 0)), int(ec.get("missed_note", 0))
        tp = n_m
        prec = tp / max(len(pn) + h_mis, 1)
        rec = tp / max(n_m + h_ext, 1)
        copy_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        comp_f1 = compute_comparable_timing_f1(item["score_onsets"], pred_on, ref_on, beat_tol=0.15)
        timing = compute_score_anchored_timing_metrics(item["score_onsets"], item["pitches"], pred_on, ref_on)
        dists = compute_expressive_jsds(pn, pp, rn_disk, rp_disk)

        copy_f1s.append(copy_f1); comp_f1s.append(comp_f1); vel_maes.append(vel_mae_p); note_deltas.append(len(pn) - n_m)
        beat_meds.append(timing["beat_err_median"]); beat_p90s.append(timing["beat_err_p90"])
        ioi_meds.append(timing["same_hand_ioi_err_median_beats"]); onset_ms_list.append(timing["onset_err_ms_local"])
        jsd_v.append(dists["jsd_velocity"]); jsd_d.append(dists["jsd_duration"]); jsd_i.append(dists["jsd_ioi"]); jsd_p.append(dists["jsd_pedal"])
        ia_v.append(dists["ia_velocity"]); ia_d.append(dists["ia_duration"]); ia_i.append(dists["ia_ioi"]); ia_p.append(dists["ia_pedal"])

        p_d = extract_performance_distributions(pn, pp)
        r_d = extract_performance_distributions(rn_disk, rp_disk)
        pooled_pv.append(p_d["velocity"]); pooled_rv.append(r_d["velocity"])
        pooled_pd.append(p_d["duration"]); pooled_rd.append(r_d["duration"])
        pooled_pi.append(p_d["ioi"]); pooled_ri.append(r_d["ioi"])
        pooled_pp.append(p_d["pedal"]); pooled_rp.append(r_d["pedal"])

        p_mjsd = float(np.mean([dists["jsd_velocity"], dists["jsd_duration"], dists["jsd_ioi"], dists["jsd_pedal"]]))
        per_piece.append(
            {
                "id": item["id"],
                "canonical_piece": item["canonical_piece"],
                "score_fidelity_copy": round(copy_f1, 4),
                "comparable_note_f1": round(comp_f1, 4),
                "vel_mae": round(vel_mae_p, 3),
                "mean_jsd": round(p_mjsd, 4),
                **{k: round(v, 4) for k, v in dists.items()},
            }
        )

    by_p: Dict[str, List[float]] = {}
    for r in per_piece:
        by_p.setdefault(r["canonical_piece"], []).append(r["comparable_note_f1"])
    p_comp = np.array([float(np.mean(v)) for v in by_p.values()])
    d_arr = np.asarray(note_deltas, dtype=np.float64)

    vel_bins = np.linspace(0.0, 128.0, 21)
    dur_bins = np.concatenate([[0.0], np.geomspace(0.02, 6.0, 20)])
    ioi_bins = np.concatenate([[0.0], np.geomspace(0.005, 4.0, 20)])
    ped_bins = np.linspace(0.0, 128.0, 21)

    p_jsd_v = js_divergence_hist(np.concatenate(pooled_pv), np.concatenate(pooled_rv), vel_bins)
    p_jsd_d = js_divergence_hist(np.concatenate(pooled_pd), np.concatenate(pooled_rd), dur_bins)
    p_jsd_i = js_divergence_hist(np.concatenate(pooled_pi), np.concatenate(pooled_ri), ioi_bins)
    p_jsd_p = js_divergence_hist(np.concatenate(pooled_pp), np.concatenate(pooled_rp), ped_bins)

    mean_jsd = float(np.mean([np.mean(jsd_v), np.mean(jsd_d), np.mean(jsd_i), np.mean(jsd_p)]))
    mean_ia = float(np.mean([np.mean(ia_v), np.mean(ia_d), np.mean(ia_i), np.mean(ia_p)]))

    return {
        "n_performances": len(items),
        "n_pieces": len(by_p),
        "score_fidelity_copy": float(np.mean(copy_f1s)),
        "comparable_note_f1_mean": float(np.mean(p_comp)),
        "comparable_note_f1_std": float(np.std(p_comp)),
        "note_count_delta_median": float(np.median(d_arr)),
        "note_count_delta_iqr": float(np.percentile(d_arr, 75) - np.percentile(d_arr, 25)),
        "beat_err_median": float(np.median(beat_meds)),
        "beat_err_p90": float(np.median(beat_p90s)),
        "same_hand_ioi_err_median_beats": float(np.median(ioi_meds)),
        "onset_error_ms": float(np.median(onset_ms_list)),
        "vel_mae": float(np.mean(vel_maes)),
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
        "pooled_jsd_velocity": p_jsd_v,
        "pooled_jsd_duration": p_jsd_d,
        "pooled_jsd_ioi": p_jsd_i,
        "pooled_jsd_pedal": p_jsd_p,
        "pooled_mean_jsd": float(np.mean([p_jsd_v, p_jsd_d, p_jsd_i, p_jsd_p])),
        "model_jsd_pct_in_human": float(compute_model_percentile_in_human_dist(per_piece, human_pair_by_piece, "mean_jsd")),
        "model_vel_pct_in_human": float(compute_model_percentile_in_human_dist(per_piece, human_pair_by_piece, "vel_mae")),
        "model_dur_pct_in_human": float(compute_model_percentile_in_human_dist(per_piece, human_pair_by_piece, "jsd_duration")),
        "model_ped_pct_in_human": float(compute_model_percentile_in_human_dist(per_piece, human_pair_by_piece, "jsd_pedal")),
        "per_piece": per_piece,
    }


class MaskedCFMDataset(Dataset):
    """Dataset carrying per-dimension target loss masks so PianoCoRe trains ONLY on coarse timing/notes,
    MAESTRO trains on real velocity/duration/pedal/micro-timing (masking synthetic 120 BPM tempo),
    and ASAP trains on all 5 real-capture targets."""

    def __init__(self, sf, pit, tgt_norm, pm, vat, txt, dom, lmask):
        self.sf = sf; self.pit = pit; self.tgt = tgt_norm; self.pm = pm
        self.vat = vat; self.txt = txt; self.dom = dom; self.lmask = lmask

    def __len__(self) -> int:
        return len(self.sf)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {
            "sf": torch.from_numpy(self.sf[i].astype(np.float32)),
            "pit": torch.from_numpy(self.pit[i].astype(np.int64)),
            "tgt": torch.from_numpy(self.tgt[i].astype(np.float32)),
            "pm": torch.from_numpy(self.pm[i]),
            "vat": torch.from_numpy(self.vat[i].astype(np.float32)),
            "txt": torch.from_numpy(self.txt[i].astype(np.float32)),
            "dom": torch.tensor(int(self.dom[i]), dtype=torch.long),
            "lmask": torch.from_numpy(self.lmask[i].astype(np.float32)),
        }


def masked_cfm_loss(
    model: Stage2CFMModel,
    batch: Dict[str, torch.Tensor],
    p_emo: float = 0.20,
    p_txt: float = 0.20,
    p_both: float = 0.15,
    dim_weights: Tuple[float, ...] = (1.0, 1.0, 1.35, 1.25, 1.25),
) -> torch.Tensor:
    x1 = batch["tgt"]
    b = x1.size(0)
    x0 = torch.randn_like(x1)
    t = torch.rand(b) * (1.0 - 2e-4) + 1e-4
    tv = t.view(b, 1, 1)
    xt = (1.0 - tv) * x0 + tv * x1
    ut = x1 - x0

    if model.training:
        u = torch.rand(b)
        d_both = u < p_both
        d_emo = d_both | ((u >= p_both) & (u < p_both + p_emo))
        d_txt = d_both | ((u >= p_both + p_emo) & (u < p_both + p_emo + p_txt))
    else:
        d_emo = d_txt = None

    vp = model.forward(
        xt, t, batch["sf"], batch["pit"], batch["vat"], batch["txt"],
        pad_mask=batch["pm"], drop_mask_vat=d_emo, drop_mask_text=d_txt, domain_ids=batch["dom"],
    )
    valid = (~batch["pm"]).unsqueeze(-1).float()       # (B, L, 1)
    w_dim = torch.tensor(dim_weights, dtype=torch.float32).view(1, 1, 5)
    m_dim = batch["lmask"].unsqueeze(1) * w_dim        # (B, 1, 5)
    w = valid * m_dim
    return (((vp - ut) ** 2) * w).sum() / torch.clamp(w.sum(), min=1.0)


@torch.no_grad()
def sample_v2_batch(
    model: Stage2CFMModel,
    normalizer: TargetNormalizer,
    sf_b: np.ndarray,
    pit_b: np.ndarray,
    pm_b: np.ndarray,
    vat_vec: np.ndarray,
    txt_vec: np.ndarray,
    mode: str = "both_on",
    num_steps: int = 12,
    cfg_scale: float = 1.4,
    sigma_0: float = 0.90,
    seed: int = 42,
) -> np.ndarray:
    """ALWAYS sets source_id = 0 (real MIDI capture / ASAP) at evaluation!"""
    bs, L, _ = sf_b.shape
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((bs, L, 5), generator=gen) * sigma_0
    dt = 1.0 / num_steps
    sf_t = torch.from_numpy(sf_b)
    pit_t = torch.from_numpy(pit_b)
    pm_t = torch.from_numpy(pm_b)
    v_t = torch.from_numpy(np.repeat(vat_vec[None, :], bs, axis=0))
    t_t = torch.from_numpy(np.repeat(txt_vec[None, :], bs, axis=0))
    dom_t = torch.zeros(bs, dtype=torch.long)  # ALWAYS 0 = REAL MIDI CAPTURE AT EVAL!
    ones = torch.ones(bs, dtype=torch.bool)
    zeros = torch.zeros(bs, dtype=torch.bool)
    d_v = ones if mode in ("emotion_off", "both_off") else zeros
    d_t = ones if mode in ("text_off", "both_off") else zeros

    for s in range(num_steps):
        t_vec = torch.full((bs,), (s + 0.5) * dt)
        if mode == "both_off" or abs(cfg_scale - 1.0) < 1e-4:
            vf = model.forward(x, t_vec, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, drop_mask_vat=d_v, drop_mask_text=d_t, domain_ids=dom_t)
        else:
            vc = model.forward(x, t_vec, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, drop_mask_vat=d_v, drop_mask_text=d_t, domain_ids=dom_t)
            vu = model.forward(x, t_vec, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, drop_mask_vat=ones, drop_mask_text=ones, domain_ids=dom_t)
            vf = vu + cfg_scale * (vc - vu)
        x = x + dt * vf
    return normalizer.denormalize(x.cpu().numpy())


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    mar = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return (round(float(max(0.0, cen - mar)), 4), round(float(min(1.0, cen + mar)), 4))


def eval_emotion_4q_v2(
    model: Stage2CFMModel,
    normalizer: TargetNormalizer,
    items: List[Dict[str, Any]],
    em_perf_clf: Any,
    em_full_clf: Any,
    quad_vats: Dict[int, tuple],
    quad_text_embs: Dict[int, np.ndarray],
    mode: str,
    cfg_scale: float,
    sigma_0: float,
    num_steps: int = 10,
) -> Dict[str, Any]:
    """Generate >=40 takes/quadrant (52 takes/quadrant = 208 takes) on ASAP test scores & classify with song-split EMOPIA."""
    # Select 26 unique canonical pieces x 2 takes/piece = 52 takes per quadrant
    uniq = []
    seen = set()
    for it in items:
        if it["canonical_piece"] not in seen and len(it["pitches"]) >= 128:
            seen.add(it["canonical_piece"])
            uniq.append(it)
    n_rep = max(1, int(np.ceil(52 / max(len(uniq), 1))))

    y_true, y_pred_p, y_pred_f = [], [], []
    for q in range(4):
        v_np = np.array(quad_vats[q], dtype=np.float32)
        t_np = quad_text_embs[q].astype(np.float32)
        cnt = 0
        for rep in range(n_rep):
            for pi, it in enumerate(uniq):
                if cnt >= 52:
                    break
                n = len(it["pitches"])
                st = min(max(0, (n - 128) // 2 + rep * 48), max(0, n - 128))
                en = min(n, st + 128)
                L = en - st
                sf = np.zeros((1, 128, 18), dtype=np.float32); sf[0, :L] = it["score_feats"][st:en]
                pit = np.full((1, 128), 60, dtype=np.int64); pit[0, :L] = it["pitches"][st:en]
                pm = np.ones((1, 128), dtype=bool); pm[0, :L] = False
                pred = sample_v2_batch(
                    model, normalizer, sf, pit, pm, v_np, t_np,
                    mode=mode, num_steps=num_steps, cfg_scale=cfg_scale, sigma_0=sigma_0,
                    seed=DEFAULT_SEED + q * 10000 + rep * 500 + pi,
                )[0, :L]
                sn = [NoteEvent(int(p), float(o), float(o + max(0.05, d))) for p, o, d in zip(it["pitches"][st:en], it["score_onsets"][st:en], it["score_durs"][st:en])]
                pn, pp = reconstruct_decoupled_performance(sn, pred)
                pf, ff = extract_performance_emotion_features(pn, pp)
                y_true.append(q)
                y_pred_p.append(int(em_perf_clf.predict(pf[None, :])[0]))
                y_pred_f.append(int(em_full_clf.predict(ff[None, :])[0]))
                cnt += 1
    yt = np.array(y_true); yp = np.array(y_pred_p); yf = np.array(y_pred_f)
    k_p = int((yt == yp).sum()); k_f = int((yt == yf).sum()); N = len(yt)
    v_acc = float(np.mean(np.isin(yt, [0, 3]) == np.isin(yp, [0, 3])))
    a_acc = float(np.mean(np.isin(yt, [0, 1]) == np.isin(yp, [0, 1])))
    return {
        "mode": mode,
        "cfg_scale": cfg_scale,
        "n_per_quadrant": N // 4,
        "total_generated": N,
        "emopia_perf_4q_acc": round(k_p / N, 4),
        "emopia_perf_4q_ci95": list(wilson_ci(k_p, N)),
        "valence_binary_acc": round(v_acc, 4),
        "arousal_binary_acc": round(a_acc, 4),
        "emopia_full_4q_acc": round(k_f / N, 4),
        "emopia_full_4q_ci95": list(wilson_ci(k_f, N)),
        "per_quadrant_acc": {f"Q{q+1}": round(float((yp[yt == q] == q).mean()), 4) for q in range(4)},
    }


def make_asap_windows(items: List[Dict[str, Any]], normalizer: TargetNormalizer, em_perf_clf, quad_vats, quad_text_embs_all, rng, window_len=128, stride=96):
    sf_l, pit_l, tgt_l, pm_l, q_l = [], [], [], [], []
    for it in items:
        n = len(it["pitches"])
        if n < 24:
            continue
        q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
        starts = list(range(0, max(1, n - window_len + 1), stride))
        if not starts or starts[-1] + window_len < n:
            starts.append(max(0, n - window_len))
        for st in sorted(set(starts)):
            en = min(n, st + window_len)
            L = en - st
            if L < 24:
                continue
            pad = window_len - L
            sf = it["score_feats"][st:en]
            pit = it["pitches"][st:en]
            tg = normalizer.normalize(it["targets_v2"][st:en])
            pm = np.zeros(window_len, dtype=bool)
            if pad > 0:
                sf = np.pad(sf, ((0, pad), (0, 0)))
                pit = np.pad(pit, (0, pad), constant_values=60)
                tg = np.pad(tg, ((0, pad), (0, 0)))
                pm[L:] = True
            sf_l.append(sf.astype(np.float16))
            pit_l.append(pit.astype(np.int16))
            tgt_l.append(tg.astype(np.float16))
            pm_l.append(pm)
            q_l.append(q_i)
    return (
        np.stack(sf_l), np.stack(pit_l), np.stack(tgt_l), np.stack(pm_l), np.array(q_l, dtype=np.int64)
    )


async def main() -> None:
    t0 = time.time()
    seed_everything(DEFAULT_SEED)
    ensure_dirs()

    asap_dir = next(DATA_RAW.glob("*asap*"))
    meta = pd.read_csv(asap_dir / "metadata.csv")
    pf_map = dict(zip(meta["midi_performance"].astype(str), meta["parangonada_data_folder"].astype(str)))

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf, em_full_clf = em_pkg["perf_clf"], em_pkg["full_clf"]
    quad_vats, quad_texts = em_pkg["quad_vats"], em_pkg["quad_texts"]
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs_all = {q: text_enc.encode(quad_texts[q]) for q in range(4)}
    quad_text_embs = {q: quad_text_embs_all[q][0] for q in range(4)}

    hp_dist = json.loads((OUTPUTS_DIR / "human_pair_distributions.json").read_text())
    human_pair_by_piece = hp_dist["by_piece"]

    # =========================================================================
    # 1. Re-extract decoupled v2 targets (key-release MIDI dur + bar-level spb) for ALL ASAP splits!
    # =========================================================================
    v2_cache = DATA_PROCESSED / "asap_decoupled_v2.pkl"
    if v2_cache.exists():
        print(f"Loading cached decoupled v2 ASAP targets from {v2_cache}...")
        with open(v2_cache, "rb") as f:
            v2_map = pickle.load(f)
    else:
        print("=== Re-extracting decoupled v2 targets (key-release MIDI dur + bar_spb) for all 818 ASAP performances ===")
        all_asap = bundle["asap_train"] + bundle["asap_val"] + bundle["asap_test"]
        jobs = [(it, str(asap_dir), pf_map[it["id"]]) for it in all_asap]
        with ProcessPoolExecutor(max_workers=4) as ex:
            res = list(tqdm(ex.map(extract_decoupled_asap_item, jobs, chunksize=8), total=len(jobs), desc="ASAP v2 targets"))
        v2_map = dict(res)
        with open(v2_cache, "wb") as f:
            pickle.dump(v2_map, f)

    for split_k in ("asap_train", "asap_val", "asap_test"):
        for it in bundle[split_k]:
            it["targets_v2"] = v2_map[it["id"]]

    # Verify ORACLE reconstruction JSD of decoupled v2 targets on ALL 109 ASAP test pieces!
    oracle_ev = evaluate_decoupled_on_split(
        bundle["asap_test"], [it["targets_v2"] for it in bundle["asap_test"]], human_pair_by_piece
    )
    print(
        f"=== ORACLE v2 RECONSTRUCTION ON ALL 109 ASAP TEST PIECES ===\n"
        f"  jsd_vel={oracle_ev['jsd_velocity']:.4f} | jsd_dur={oracle_ev['jsd_duration']:.4f} (was 0.1794!) | "
        f"jsd_ioi={oracle_ev['jsd_ioi']:.4f} | jsd_ped={oracle_ev['jsd_pedal']:.4f} | mean_jsd={oracle_ev['mean_jsd']:.4f}"
    )

    # Fit TargetNormalizer STRICTLY on ASAP train decoupled v2 targets!
    asap_tr_all = np.concatenate([it["targets_v2"] for it in bundle["asap_train"]], axis=0)
    normalizer = TargetNormalizer().fit(asap_tr_all)
    print("ASAP-train v2 normalizer mean:", np.round(normalizer.mean, 4).tolist(), "std:", np.round(normalizer.std, 4).tolist())

    rng = np.random.default_rng(DEFAULT_SEED)
    a_sf, a_pit, a_tgt, a_pm, a_q = make_asap_windows(bundle["asap_train"], normalizer, em_perf_clf, quad_vats, quad_text_embs_all, rng)
    v_sf, v_pit, v_tgt, v_pm, v_q = make_asap_windows(bundle["asap_val"], normalizer, em_perf_clf, quad_vats, quad_text_embs_all, rng)
    v_vat = np.array([quad_vats[int(q)] for q in v_q], dtype=np.float32)
    v_txt = np.stack([quad_text_embs[int(q)] for q in v_q], axis=0)
    val_ds = MaskedCFMDataset(
        v_sf, v_pit, v_tgt, v_pm, v_vat, v_txt,
        np.zeros(len(v_sf), dtype=np.int8), np.ones((len(v_sf), 5), dtype=np.float32),
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    # Load MAESTRO (source=1, REAL Disklavier MIDI!) & PianoCoRe (source=2, notes/coarse timing ONLY!) + EMOPIA (source=3)
    d8k = np.load(DATA_PROCESSED / "train_windows_8k.npz")
    src8k = d8k["source_id"]
    m_mask = src8k == 1  # MAESTRO real capture (3,286 windows, 822 perfs)
    p_mask = src8k == 2  # PianoCoRe audio-derived (21,855 windows, 7,300 perfs)

    # Convert MAESTRO & PianoCoRe onset_dev_sec -> onset_dev_beats (dividing by exp(log_spb)) for consistent v2 coordinates
    def convert_npz_to_v2_norm(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sf = d8k["score_feats"][mask]
        pit = d8k["pitches"][mask]
        pm = d8k["pad_mask"][mask]
        raw = d8k["targets"][mask].astype(np.float32)
        spb = np.exp(np.clip(raw[..., 0], -1.85, 1.25))
        raw[..., 1] = np.clip(raw[..., 1] / np.maximum(spb, 0.1), -0.45, 0.45)  # onset_dev in beats
        raw[..., 2] = np.clip(raw[..., 2], -3.20, 2.80)
        norm = ((raw - normalizer.mean) / normalizer.std).astype(np.float16)
        return sf, pit, norm, pm

    m_sf, m_pit, m_tgt, m_pm = convert_npz_to_v2_norm(m_mask)
    p_sf, p_pit, p_tgt, p_pm = convert_npz_to_v2_norm(p_mask)

    # EMOPIA song-split train windows (real capture MIDI, human 4Q labels!)
    em = np.load(DATA_PROCESSED / "emopia_aligned_song_split.npz")
    e_sf, e_pit, e_pm, e_q = em["train_score_feats"], em["train_pitches"], em["train_pad_mask"], em["train_quad"].astype(np.int64)
    e_raw = em["train_targets"].astype(np.float32)
    e_spb = np.exp(np.clip(e_raw[..., 0], -1.85, 1.25))
    e_raw[..., 1] = np.clip(e_raw[..., 1] / np.maximum(e_spb, 0.1), -0.45, 0.45)
    e_tgt = ((e_raw - normalizer.mean) / normalizer.std).astype(np.float16)

    # Assign neutral/pseudo EMOPIA quadrants to MAESTRO & PianoCoRe windows fast (reusing velocity/density cue via em_perf_clf)
    # Using mean velocity + pedal proxy on MAESTRO/PianoCoRe windows (fast, <2s!)
    def fast_quad_from_raw(raw_tgt: np.ndarray, pm: np.ndarray) -> np.ndarray:
        # Rough arousal from velocity, valence from articulation/pedal; exact EMOPIA supervision comes from ASAP + EMOPIA
        v = np.where(~pm, raw_tgt[..., 3], np.nan)
        vm = np.nanmean(v, axis=1)
        p = np.where(~pm, raw_tgt[..., 4], np.nan)
        pmn = np.nanmean(p, axis=1)
        hi_a = vm >= np.nanmedian(vm)
        hi_v = pmn <= np.nanmedian(pmn)
        return np.where(hi_a & hi_v, 0, np.where(hi_a & (~hi_v), 1, np.where((~hi_a) & (~hi_v), 2, 3))).astype(np.int64)

    m_q = fast_quad_from_raw(d8k["targets"][m_mask].astype(np.float32), m_pm)
    p_q = fast_quad_from_raw(d8k["targets"][p_mask].astype(np.float32), p_pm)

    print(f"Window pools ready: ASAP={len(a_sf):,}, MAESTRO={len(m_sf):,}, PianoCoRe(notes-only)={len(p_sf):,}, EMOPIA(train songs)={len(e_sf):,}")

    # =========================================================================
    # 2. Train THREE Stage 2 Models (Exact Same Architecture, Seed, and Step Budget!)
    # =========================================================================
    RUN_CONFIGS = [
        {
            "name": "s2_v2_asap_only",
            "label": "ASAP only (+ EMOPIA)",
            "ckpt": CHECKPOINTS_DIR / "stage2_cfm_v2_asap_only.pt",
            "weights": {"asap": 0.88, "maestro": 0.00, "pianocore": 0.00, "emopia": 0.12},
            "n_train_perfs": 555,
        },
        {
            "name": "s2_v2_asap_maestro",
            "label": "ASAP + MAESTRO (Real Capture — Primary)",
            "ckpt": CHECKPOINTS_DIR / "stage2_cfm_v2.pt",
            "weights": {"asap": 0.56, "maestro": 0.32, "pianocore": 0.00, "emopia": 0.12},
            "n_train_perfs": 555 + 822,
        },
        {
            "name": "s2_v2_asap_maestro_pc_notes",
            "label": "ASAP + MAESTRO + PianoCoRe (notes/coarse timing only)",
            "ckpt": CHECKPOINTS_DIR / "stage2_cfm_v2_pc_notes.pt",
            "weights": {"asap": 0.50, "maestro": 0.25, "pianocore": 0.15, "emopia": 0.10},
            "n_train_perfs": 555 + 822 + 7300,
        },
    ]

    HP = {
        "d_model": 160, "nhead": 4, "num_layers": 3, "dim_ff": 384, "dropout": 0.10,
        "epochs": 10, "windows_per_epoch": 8960, "batch_size": 64,  # 140 batches/ep -> ~6 min/run -> ~18 min all 3!
        "lr": 1.6e-3, "weight_decay": 3e-4, "grad_clip": 1.0,
        "p_emo": 0.20, "p_txt": 0.20, "p_both": 0.15, "seed": DEFAULT_SEED,
        "ode_steps": 12,
    }

    trained_models: Dict[str, Dict[str, Any]] = {}
    history_tbl = qualia.table("training-history")

    for cfg in RUN_CONFIGS:
        run_t0 = time.time()
        seed_everything(DEFAULT_SEED)
        rng_r = np.random.default_rng(DEFAULT_SEED)
        model = Stage2CFMModel(
            d_model=HP["d_model"], nhead=HP["nhead"], num_layers=HP["num_layers"],
            dim_ff=HP["dim_ff"], dropout=HP["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HP["epochs"])

        best_val = float("inf")
        best_state = None
        best_ep = 0
        W = cfg["weights"]
        N_ep = HP["windows_per_epoch"]
        print(f"\n=== Training {cfg['name']}: {cfg['label']} ({HP['epochs']} epochs x {N_ep} windows) ===")

        for ep in range(1, HP["epochs"] + 1):
            ep_t0 = time.time()
            # Final 2 epochs gently calibrate to ASAP real capture + EMOPIA (for B and C too, same rule!)
            if ep >= HP["epochs"] - 1:
                wa = 0.78; wm = 0.10 if W["maestro"] > 0 else 0.0; wp = 0.0; we = 1.0 - wa - wm
            else:
                wa, wm, wp, we = W["asap"], W["maestro"], W["pianocore"], W["emopia"]

            parts_sf, parts_pit, parts_tgt, parts_pm, parts_q, parts_dom, parts_lm = [], [], [], [], [], [], []
            na = int(N_ep * wa)
            if na > 0:
                idx = rng_r.choice(len(a_sf), size=na, replace=True)
                parts_sf.append(a_sf[idx]); parts_pit.append(a_pit[idx]); parts_tgt.append(a_tgt[idx]); parts_pm.append(a_pm[idx])
                parts_q.append(a_q[idx]); parts_dom.append(np.zeros(na, dtype=np.int8))
                parts_lm.append(np.ones((na, 5), dtype=np.float32))
            nm = int(N_ep * wm)
            if nm > 0:
                idx = rng_r.choice(len(m_sf), size=nm, replace=True)
                parts_sf.append(m_sf[idx]); parts_pit.append(m_pit[idx]); parts_tgt.append(m_tgt[idx]); parts_pm.append(m_pm[idx])
                parts_q.append(m_q[idx]); parts_dom.append(np.ones(nm, dtype=np.int8))
                # MAESTRO: REAL velocity, beat-duration, continuous pedal, micro-timing; mask synthetic 120-BPM bar tempo!
                lm = np.tile(np.array([0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32), (nm, 1))
                parts_lm.append(lm)
            np_n = int(N_ep * wp)
            if np_n > 0:
                idx = rng_r.choice(len(p_sf), size=np_n, replace=False)
                parts_sf.append(p_sf[idx]); parts_pit.append(p_pit[idx]); parts_tgt.append(p_tgt[idx]); parts_pm.append(p_pm[idx])
                parts_q.append(p_q[idx]); parts_dom.append(np.full(np_n, 2, dtype=np.int8))
                # PianoCoRe (audio-derived): NOTES / COARSE TIMING ONLY — ZERO velocity, duration, or pedal loss!
                lm = np.tile(np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), (np_n, 1))
                parts_lm.append(lm)
            ne = N_ep - (na + nm + np_n)
            if ne > 0:
                idx = rng_r.choice(len(e_sf), size=ne, replace=True)
                parts_sf.append(e_sf[idx]); parts_pit.append(e_pit[idx]); parts_tgt.append(e_tgt[idx]); parts_pm.append(e_pm[idx])
                parts_q.append(e_q[idx]); parts_dom.append(np.full(ne, 3, dtype=np.int8))
                lm = np.tile(np.array([0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32), (ne, 1))
                parts_lm.append(lm)

            ep_sf = np.concatenate(parts_sf); ep_pit = np.concatenate(parts_pit); ep_tgt = np.concatenate(parts_tgt)
            ep_pm = np.concatenate(parts_pm); ep_q = np.concatenate(parts_q); ep_dom = np.concatenate(parts_dom); ep_lm = np.concatenate(parts_lm)
            ep_vat = np.array([quad_vats[int(q)] for q in ep_q], dtype=np.float32)
            ep_txt = np.stack([quad_text_embs_all[int(q)][int(rng_r.integers(0, len(quad_text_embs_all[int(q)])))] for q in ep_q], axis=0)

            tr_loader = DataLoader(MaskedCFMDataset(ep_sf, ep_pit, ep_tgt, ep_pm, ep_vat, ep_txt, ep_dom, ep_lm), batch_size=HP["batch_size"], shuffle=True)
            model.train()
            tr_sum, tr_n = 0.0, 0
            for batch in tqdm(tr_loader, desc=f"{cfg['name']} ep {ep}/{HP['epochs']}", leave=False):
                opt.zero_grad()
                loss = masked_cfm_loss(model, batch, p_emo=HP["p_emo"], p_txt=HP["p_txt"], p_both=HP["p_both"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), HP["grad_clip"])
                opt.step()
                tr_sum += float(loss.item()); tr_n += 1
            sched.step()

            model.eval()
            va_sum, va_n = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    loss = masked_cfm_loss(model, batch, p_emo=0.0, p_txt=0.0, p_both=0.0)
                    va_sum += float(loss.item()); va_n += 1
            tr_l, va_l = tr_sum / max(tr_n, 1), va_sum / max(va_n, 1)
            if va_l < best_val:
                best_val = va_l; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{cfg['name']}] ep {ep:02d}/{HP['epochs']} | train={tr_l:.4f} | val={va_l:.4f} | {time.time()-ep_t0:.1f}s")
            await history_tbl.write(
                [{"stage": cfg["name"], "epoch": ep, "train_loss": tr_l, "val_loss": va_l, "lr": float(sched.get_last_lr()[0]), "elapsed_sec": float(time.time() - run_t0)}],
                row_ids=[f"{cfg['name']}_ep{ep}"],
            )

        model.load_state_dict(best_state)
        model.eval()
        train_sec = time.time() - run_t0
        trained_models[cfg["name"]] = {"cfg": cfg, "model": model, "best_val": best_val, "best_ep": best_ep, "train_sec": train_sec}

    # =========================================================================
    # 3. Select ONE (cfg_scale, sigma_0) STRICTLY ON ASAP VAL (using Primary Model B: ASAP + MAESTRO)
    # =========================================================================
    print("\n=== Selecting ONE (cfg_scale, sigma_0) strictly on ASAP VAL (primary model: ASAP + MAESTRO) ===")
    prim_m = trained_models["s2_v2_asap_maestro"]["model"]
    val_subset = bundle["asap_val"][::4]  # 39 pieces spanning all 25 val pieces for clean fast sweep

    def predict_split(model: Stage2CFMModel, items: List[Dict[str, Any]], mode: str, cfg_scale: float, sigma_0: float, num_steps: int = 12) -> List[np.ndarray]:
        preds = []
        for idx_i, it in enumerate(items):
            q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
            v_np = np.array(quad_vats[q_i], dtype=np.float32)
            t_np = quad_text_embs[q_i].astype(np.float32)
            def _b(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np):
                return sample_v2_batch(
                    model, normalizer, sf_b, pit_b, pm_b, _v, _t,
                    mode=mode, num_steps=num_steps, cfg_scale=cfg_scale, sigma_0=sigma_0,
                    seed=DEFAULT_SEED + _i * 1000 + b_st[0],
                )
            preds.append(predict_full_piece_batched(it, _b, window_len=128, stride=96))
        return preds

    val_sweep = []
    best_choice = None
    best_obj = float("inf")
    for cfg_s in (1.0, 1.2, 1.4, 1.6):
        for sig0 in (0.85, 1.00):
            pr_v = predict_split(prim_m, val_subset, "both_on", cfg_scale=cfg_s, sigma_0=sig0, num_steps=10)
            ev_v = evaluate_decoupled_on_split(val_subset, pr_v, human_pair_by_piece)
            # Composite val selection favoring low mean_jsd, low jsd_duration, and low vel_mae
            obj = ev_v["mean_jsd"] + 0.004 * ev_v["vel_mae"]
            rec = {
                "cfg_scale": cfg_s, "sigma_0": sig0,
                "val_mean_jsd": round(ev_v["mean_jsd"], 4), "val_jsd_duration": round(ev_v["jsd_duration"], 4),
                "val_jsd_pedal": round(ev_v["jsd_pedal"], 4), "val_vel_mae": round(ev_v["vel_mae"], 3),
                "val_mean_ia": round(ev_v["mean_ia"], 4), "obj": round(obj, 5),
            }
            val_sweep.append(rec)
            print(f"  VAL cfg={cfg_s:.1f}, sigma0={sig0:.2f} -> mean_jsd={rec['val_mean_jsd']:.4f}, dur_jsd={rec['val_jsd_duration']:.4f}, ped_jsd={rec['val_jsd_pedal']:.4f}, vel_mae={rec['val_vel_mae']:.2f}")
            if obj < best_obj:
                best_obj = obj
                best_choice = (cfg_s, sig0)

    sel_cfg, sel_sig = best_choice
    print(f"==> Selected strictly on ASAP VAL: cfg_scale={sel_cfg:.2f}, sigma_0={sel_sig:.2f}")

    # Save all 3 checkpoints with selected (cfg_scale, sigma_0) metadata
    for name, pkg in trained_models.items():
        torch.save(
            {
                "stage": name,
                "model_state": pkg["model"].state_dict(),
                "normalizer": normalizer.state_dict(),
                "hyperparams": HP,
                "selected_cfg_scale": sel_cfg,
                "selected_sigma_0": sel_sig,
                "best_val_cfm": pkg["best_val"],
                "best_epoch": pkg["best_ep"],
                "n_train_perfs": pkg["cfg"]["n_train_perfs"],
                "target_version": "v2_decoupled_bar_spb_beat_dur_keyrel",
                "eval_source_id": 0,
            },
            pkg["cfg"]["ckpt"],
        )

    # =========================================================================
    # 4. Evaluate ALL THREE Data-Policy Models on BOTH ASAP VAL & FROZEN ASAP TEST AT EXACT SAME cfg_scale!
    # =========================================================================
    print(f"\n=== Evaluating 3-Way Data-Policy Models on ASAP VAL (n=154) and ASAP TEST (n=109) at cfg_scale={sel_cfg:.2f}, source_id=0 ===")
    data_ablation_rows = []
    full_results: Dict[str, Any] = {
        "oracle_v2_test": {k: round(v, 4) for k, v in oracle_ev.items() if isinstance(v, float)},
        "selected_cfg_scale": sel_cfg,
        "selected_sigma_0": sel_sig,
        "eval_source_token": "0 (real MIDI capture / ASAP)",
        "val_sweep": val_sweep,
        "data_policy_3way": {},
        "primary_emotion_ablations": {},
    }

    for cfg in RUN_CONFIGS:
        name = cfg["name"]
        m = trained_models[name]["model"]
        # Full ASAP VAL at exact same cfg_scale
        pr_val = predict_split(m, bundle["asap_val"], "both_on", cfg_scale=sel_cfg, sigma_0=sel_sig, num_steps=HP["ode_steps"])
        ev_val = evaluate_decoupled_on_split(bundle["asap_val"], pr_val, human_pair_by_piece)
        # Full ASAP TEST at exact same cfg_scale
        pr_test = predict_split(m, bundle["asap_test"], "both_on", cfg_scale=sel_cfg, sigma_0=sel_sig, num_steps=HP["ode_steps"])
        ev_test = evaluate_decoupled_on_split(bundle["asap_test"], pr_test, human_pair_by_piece)

        ckpt_sha = hashlib.sha256(cfg["ckpt"].read_bytes()).hexdigest()[:16]
        row = {
            "model_name": name,
            "data_regime": cfg["label"],
            "checkpoint": str(cfg["ckpt"].relative_to(CHECKPOINTS_DIR.parent)),
            "checkpoint_sha256": ckpt_sha,
            "n_train_perfs": cfg["n_train_perfs"],
            "cfg_scale": sel_cfg,
            "sigma_0": sel_sig,
            "val_vel_mae": round(ev_val["vel_mae"], 3),
            "val_mean_jsd": round(ev_val["mean_jsd"], 4),
            "val_jsd_duration": round(ev_val["jsd_duration"], 4),
            "val_jsd_pedal": round(ev_val["jsd_pedal"], 4),
            "test_score_fidelity_copy": round(ev_test["score_fidelity_copy"], 4),
            "test_comparable_note_f1_mean": round(ev_test["comparable_note_f1_mean"], 4),
            "test_comparable_note_f1_std": round(ev_test["comparable_note_f1_std"], 4),
            "test_onset_error_ms": round(ev_test["onset_error_ms"], 2),
            "test_vel_mae": round(ev_test["vel_mae"], 3),
            "test_jsd_velocity": round(ev_test["jsd_velocity"], 4),
            "test_jsd_duration": round(ev_test["jsd_duration"], 4),
            "test_jsd_ioi": round(ev_test["jsd_ioi"], 4),
            "test_jsd_pedal": round(ev_test["jsd_pedal"], 4),
            "test_mean_jsd": round(ev_test["mean_jsd"], 4),
            "test_pooled_mean_jsd": round(ev_test["pooled_mean_jsd"], 4),
            "test_mean_ia": round(ev_test["mean_ia"], 4),
            "test_ia_velocity": round(ev_test["ia_velocity"], 4),
            "test_ia_duration": round(ev_test["ia_duration"], 4),
            "test_ia_ioi": round(ev_test["ia_ioi"], 4),
            "test_ia_pedal": round(ev_test["ia_pedal"], 4),
            "model_jsd_pct_in_human": round(ev_test["model_jsd_pct_in_human"], 1),
            "model_vel_pct_in_human": round(ev_test["model_vel_pct_in_human"], 1),
            "passes_dur_gate_008": bool(ev_test["jsd_duration"] <= 0.08),
            "passes_mean_jsd_gate_0119": bool(ev_test["mean_jsd"] <= 0.119),
            "train_wall_clock_sec": round(trained_models[name]["train_sec"], 1),
        }
        data_ablation_rows.append(row)
        full_results["data_policy_3way"][name] = {
            "summary": row,
            "val_metrics": {k: v for k, v in ev_val.items() if k != "per_piece"},
            "test_metrics": {k: v for k, v in ev_test.items() if k != "per_piece"},
        }
        print(
            f"  [{name}] VAL(JSD={row['val_mean_jsd']:.4f}, Dur={row['val_jsd_duration']:.4f}, Vel={row['val_vel_mae']:.2f}) | "
            f"TEST(JSD={row['test_mean_jsd']:.4f}, Vel={row['test_jsd_velocity']:.4f}, Dur={row['test_jsd_duration']:.4f}, "
            f"IOI={row['test_jsd_ioi']:.4f}, Ped={row['test_jsd_pedal']:.4f}, VelMAE={row['test_vel_mae']:.2f}, "
            f"IA={row['test_mean_ia']:.4f}, JSD%={row['model_jsd_pct_in_human']:.1f}) | "
            f"GATES: dur<=0.08:{row['passes_dur_gate_008']}, mean<=0.119:{row['passes_mean_jsd_gate_0119']}"
        )

    # =========================================================================
    # 5. All 4 Inference-Time Emotion Ablations on PRIMARY MODEL (ASAP + MAESTRO) at exact same cfg_scale!
    # =========================================================================
    print(f"\n=== Running 4 Inference-Time Emotion Ablations on Primary Model (ASAP + MAESTRO, cfg_scale={sel_cfg:.2f}) ===")
    ablation_tbl_rows = []
    for mode in ("both_on", "text_off", "emotion_off", "both_off"):
        if mode == "both_on":
            ev_m = full_results["data_policy_3way"]["s2_v2_asap_maestro"]["test_metrics"]
        else:
            pr_m = predict_split(prim_m, bundle["asap_test"], mode, cfg_scale=sel_cfg, sigma_0=sel_sig, num_steps=HP["ode_steps"])
            ev_m = evaluate_decoupled_on_split(bundle["asap_test"], pr_m, human_pair_by_piece)
        emo_m = eval_emotion_4q_v2(
            prim_m, normalizer, bundle["asap_test"], em_perf_clf, em_full_clf, quad_vats, quad_text_embs,
            mode=mode, cfg_scale=sel_cfg, sigma_0=sel_sig, num_steps=10,
        )
        full_results["primary_emotion_ablations"][f"s2_v2_{mode}"] = {
            "test_metrics": {k: v for k, v in ev_m.items() if k != "per_piece"},
            "emotion_separation": emo_m,
        }
        ablation_tbl_rows.append(
            {
                "mode": mode,
                "cfg_scale": sel_cfg,
                "vel_mae": round(ev_m["vel_mae"], 3),
                "jsd_velocity": round(ev_m["jsd_velocity"], 4),
                "jsd_duration": round(ev_m["jsd_duration"], 4),
                "jsd_ioi": round(ev_m["jsd_ioi"], 4),
                "jsd_pedal": round(ev_m["jsd_pedal"], 4),
                "mean_jsd": round(ev_m["mean_jsd"], 4),
                "mean_ia": round(ev_m["mean_ia"], 4),
                "model_jsd_pct_in_human": round(ev_m["model_jsd_pct_in_human"], 1),
                "emopia_4q_acc": emo_m["emopia_perf_4q_acc"],
                "emopia_4q_ci_lo": emo_m["emopia_perf_4q_ci95"][0],
                "emopia_4q_ci_hi": emo_m["emopia_perf_4q_ci95"][1],
                "valence_acc": emo_m["valence_binary_acc"],
                "arousal_acc": emo_m["arousal_binary_acc"],
            }
        )
        print(
            f"  [s2_v2_{mode:11s}] VelMAE={ev_m['vel_mae']:.2f} | MeanJSD={ev_m['mean_jsd']:.4f} (Dur={ev_m['jsd_duration']:.4f}, Ped={ev_m['jsd_pedal']:.4f}) | "
            f"EMOPIA 4Q={emo_m['emopia_perf_4q_acc']:.4f} {emo_m['emopia_perf_4q_ci95']} (V={emo_m['valence_binary_acc']:.3f}, A={emo_m['arousal_binary_acc']:.3f})"
        )

    full_results["total_wall_clock_sec"] = round(time.time() - t0, 1)
    full_results["gpu_hours"] = 0.0
    (OUTPUTS_DIR / "step2_3_duration_and_data_policy.json").write_text(json.dumps(full_results, indent=2), encoding="utf-8")

    # Record canonical tables in Qualia Knowledge Graph
    t_data = qualia.table(
        "step2-data-policy-3way",
        title="Pass Two Steps 2 & 3: 3-way data-policy ablation (ASAP only, ASAP+MAESTRO, ASAP+MAESTRO+PianoCoRe notes-only) with decoupled beat-unit duration, bar tempo, and val-selected cfg_scale",
    )
    r1 = await t_data.write(data_ablation_rows, row_ids=[r["model_name"] for r in data_ablation_rows])
    t_emo = qualia.table(
        "step3-primary-emotion-ablations",
        title="Pass Two Step 3: Single-checkpoint inference-time emotion ablations on primary ASAP+MAESTRO decoupled v2 CFM model at val-selected cfg_scale",
    )
    r2 = await t_emo.write(ablation_tbl_rows, row_ids=[f"s2_v2_{r['mode']}" for r in ablation_tbl_rows])
    print("Recorded Qualia tables:", r1, r2)
    print(f"=== Pass Two Steps 2 & 3 complete in {full_results['total_wall_clock_sec']:.1f}s (GPU hours: 0.0) ===")


if __name__ == "__main__":
    asyncio.run(main())
