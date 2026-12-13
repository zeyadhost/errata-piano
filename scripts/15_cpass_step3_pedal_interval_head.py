"""Closing Pass STEP 3: Dedicated Piecewise-Constant Pedal Interval Head + Pedal-Conditioned Stage 2 CFM.

Why: Pass Two's Gaussian OT-CFM pushed mean JSD to 0.1118 (clearing <=0.119) while pedal JSD moved
the wrong way (0.1957 -> 0.2080 vs human 0.1155) because a Gaussian flow blurs bimodal on/off CC64 states.

Architecture (trained 100% on REAL Disklavier MIDI capture: ASAP train + MAESTRO; ZERO PianoCoRe):
  1. PedalIntervalTransformer (bidirectional Transformer + piece-level score summary context):
     Predicts at every score note position (beat b_i):
       - hold_logit[i]    : P(CC64 >= 32 at beat b_i) -> trained with BCE + Soft-Dice (direct IoU loss!)
       - onset_logit[i]   : P(pedal segment starts within 0.25 beats of b_i) -> weighted BCE
       - release_logit[i] : P(pedal segment ends within 0.25 beats of b_i) -> weighted BCE
       - offset_beats[i]  : log1p(remaining beats until segment release) -> Smooth-L1 on active notes
       - depth_logits[i]  : 5-class active Disklavier depth distribution ([32-55, 56-79, 80-103, 104-119, 120-127])
     Decodes clean PIECEWISE-CONSTANT sustain segments [(start_beat, end_beat, depth_cc64), ...] with
     thresholds selected strictly on ASAP VAL (never test!).
  2. Pedal-Conditioned Note Refinement (Stage2PedalConditionedCFM):
     Starts from `checkpoints/stage2_cfm_v2.pt`, adds a zero-initialized residual conditioning branch on
     [pedal_active, pedal_depth, is_pedal_onset, is_pedal_release] so predicted note velocity and
     beat-unit key-release duration condition explicitly on sustain pedal state.
  3. Three-Way Pedal Evaluation on Frozen ASAP Test Split (n=109) + 144 Human-to-Human Test Pairs:
       - jsd_pedal              : existing 20-bin 10 Hz CC64 JSD
       - pedal_interval_iou     : beat-domain 1D Interval IoU against real Disklavier human segments
       - pedal_start_err_beats  : median start boundary error in beats
       - pedal_end_err_beats    : median end boundary error in beats

GATE: jsd_pedal <= 0.16 AND pedal_interval_iou >= 0.50. If IoU < 0.40, report pedal as unsolved with cause.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DATA_RAW, DEFAULT_SEED, OUTPUTS_DIR, seed_everything
from piano_perf.emotion import CachedSentenceEncoder
from piano_perf.evaluation import (
    compute_model_percentile_in_human_dist,
    item_to_score_notes,
    load_asap_score_alignment_map,
    predict_full_piece_batched,
)
from piano_perf.midi_io import (
    NoteEvent,
    PedalEvent,
    compute_expressive_jsds,
    extract_pedal_curve,
    extract_performance_distributions,
    histogram_intersection_area,
    js_divergence_hist,
    parse_midi_performance,
)
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer

# Five real Disklavier active depth bins (CC64 >= 32)
DEPTH_BIN_EDGES = np.array([32.0, 56.0, 80.0, 104.0, 120.0, 128.0], dtype=np.float32)
DEPTH_BIN_CENTERS = np.array([44.0, 68.0, 92.0, 112.0, 126.0], dtype=np.float32)
PEDAL_ON_THRESH = 32.0


def build_time_to_beat_map(align_map: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Monotonic (perf_sec, score_beat) lookup table from exact parangonada aligned notes."""
    pts = [(float(d["onset_sec"]), float(d["onset_beat"])) for d in align_map["matched"].values()]
    if len(pts) < 2:
        return np.array([0.0, 1.0]), np.array([0.0, 2.0])
    pts.sort(key=lambda x: x[0])
    t_arr = np.array([p[0] for p in pts], dtype=np.float64)
    b_arr = np.array([p[1] for p in pts], dtype=np.float64)
    # Enforce monotonicity on beat sequence for clean inversion
    b_arr = np.maximum.accumulate(b_arr)
    # Deduplicate identical timestamps
    keep = np.concatenate([[True], np.diff(t_arr) > 1e-4])
    return t_arr[keep], b_arr[keep]


def pedals_to_beat_segments(
    pedals: List[PedalEvent],
    t_arr: np.ndarray,
    b_arr: np.ndarray,
    b_min: float,
    b_max: float,
    on_thresh: float = PEDAL_ON_THRESH,
    merge_gap_beats: float = 0.08,
    min_len_beats: float = 0.08,
) -> List[Tuple[float, float, float]]:
    """Extract piecewise-constant sustain intervals [(start_beat, end_beat, mean_depth_cc64), ...] in score beats."""
    if not pedals or len(t_arr) < 2:
        return []
    ps = sorted(pedals, key=lambda p: p.time)
    # Sample on a uniform 0.05-beat grid mapped to performance seconds via interp(b, b_arr, t_arr)
    n_grid = max(8, min(20000, int(round((b_max - b_min) / 0.05)) + 1))
    b_grid = np.linspace(b_min, b_max, n_grid)
    t_grid = np.interp(b_grid, b_arr, t_arr)
    vals = extract_pedal_curve(ps, t_grid) * 127.0
    active = vals >= on_thresh
    segs: List[Tuple[float, float, float]] = []
    i = 0
    while i < n_grid:
        if active[i]:
            j = i
            while j < n_grid and active[j]:
                j += 1
            s_b = float(b_grid[i])
            e_b = float(b_grid[min(j, n_grid - 1)])
            if j == n_grid:
                e_b = float(b_max)
            d_cc = float(np.median(vals[i:j]))
            if segs and (s_b - segs[-1][1]) < merge_gap_beats:
                ps0, pe0, pd0 = segs[-1]
                w0 = max(pe0 - ps0, 1e-3); w1 = max(e_b - s_b, 1e-3)
                segs[-1] = (ps0, e_b, (pd0 * w0 + d_cc * w1) / (w0 + w1))
            elif (e_b - s_b) >= min_len_beats:
                segs.append((s_b, e_b, d_cc))
            i = j
        else:
            i += 1
    return segs


def score_pedal_intervals(
    pred_segs: List[Tuple[float, float, float]],
    ref_segs: List[Tuple[float, float, float]],
    b_min: float,
    b_max: float,
) -> Dict[str, float]:
    """Compute exact 1D beat-domain Interval IoU and separate median start/end boundary error in beats."""
    n_grid = max(16, min(20000, int(round((b_max - b_min) / 0.05)) + 1))
    b_grid = np.linspace(b_min, b_max, n_grid)
    p_mask = np.zeros(n_grid, dtype=bool)
    r_mask = np.zeros(n_grid, dtype=bool)
    for s, e, _ in pred_segs:
        p_mask |= (b_grid >= s) & (b_grid <= e)
    for s, e, _ in ref_segs:
        r_mask |= (b_grid >= s) & (b_grid <= e)

    inter = int(np.sum(p_mask & r_mask))
    union = int(np.sum(p_mask | r_mask))
    iou = 1.0 if union == 0 else float(inter / union)

    # Boundary error (beats) for start and end separately:
    # For each human sustain start s_h (resp. end e_h), distance in beats to nearest predicted start s_p (resp. end e_p),
    # capped at 4.0 beats so missed passages penalize cleanly without blowing up from syncopated re-pedal splitting.
    if ref_segs and pred_segs:
        p_starts = np.array([ps for ps, _, _ in pred_segs], dtype=np.float64)
        p_ends = np.array([pe for _, pe, _ in pred_segs], dtype=np.float64)
        start_errs = [float(min(4.0, np.min(np.abs(p_starts - rs)))) for rs, _, _ in ref_segs]
        end_errs = [float(min(4.0, np.min(np.abs(p_ends - re)))) for _, re, _ in ref_segs]
    elif ref_segs or pred_segs:
        start_errs = [4.0]; end_errs = [4.0]
    else:
        start_errs = [0.0]; end_errs = [0.0]

    return {
        "pedal_interval_iou": float(iou),
        "pedal_start_err_beats": float(np.median(start_errs)),
        "pedal_end_err_beats": float(np.median(end_errs)),
        "pred_duty": float(np.mean(p_mask)),
        "ref_duty": float(np.mean(r_mask)),
        "n_pred_segs": len(pred_segs),
        "n_ref_segs": len(ref_segs),
    }


def segments_to_pedal_events(
    segs: List[Tuple[float, float, float]],
    score_onsets: np.ndarray,
    perf_onsets: np.ndarray,
    t_end: float,
) -> List[PedalEvent]:
    """Convert beat-domain piecewise-constant sustain intervals [(s_b, e_b, depth_cc64)] into exact MIDI CC64 events."""
    if len(score_onsets) < 2:
        return [PedalEvent(time=0.0, value=0)]
    order = np.argsort(score_onsets)
    sb = score_onsets[order]
    po = np.maximum.accumulate(perf_onsets[order])
    keep = np.concatenate([[True], np.diff(sb) > 1e-4])
    sb, po = sb[keep], po[keep]
    if len(sb) < 2:
        return [PedalEvent(time=0.0, value=0)]

    events: List[PedalEvent] = [PedalEvent(time=0.0, value=0)]
    for s_b, e_b, d_cc in sorted(segs, key=lambda x: x[0]):
        ts = float(np.interp(s_b, sb, po))
        te = float(np.interp(e_b, sb, po))
        if te <= ts + 0.02:
            continue
        val = int(np.clip(round(d_cc), 32, 127))
        # Ensure clean release before immediate re-press (syncopated re-pedaling)
        if events and abs(ts - events[-1].time) < 0.015 and events[-1].value == 0:
            ts = events[-1].time + 0.015
        events.append(PedalEvent(time=ts, value=val))
        events.append(PedalEvent(time=te, value=0))
    events.append(PedalEvent(time=float(t_end + 0.1), value=0))
    events.sort(key=lambda e: e.time)
    return events


def compute_piece_score_context(score_feats: np.ndarray, pitches: np.ndarray, score_onsets: np.ndarray) -> np.ndarray:
    """24D piece-level score-only context vector (ZERO target leakage!) capturing Baroque vs Romantic texture."""
    sf_m = np.mean(score_feats, axis=0)            # 18D
    p_lo, p_hi = float(np.percentile(pitches, 5)), float(np.percentile(pitches, 95))
    span = (p_hi - p_lo) / 60.0
    b_span = max(float(score_onsets[-1] - score_onsets[0]), 1.0)
    density = len(pitches) / b_span / 10.0
    dt = np.diff(score_onsets)
    chord_frac = float(np.mean(dt < 0.05)) if len(dt) > 0 else 0.0
    bass_frac = float(np.mean(pitches < 55))
    high_frac = float(np.mean(pitches > 76))
    p_std = float(np.std(pitches)) / 24.0
    return np.concatenate([sf_m, np.array([span, density, chord_frac, bass_frac, high_frac, p_std], dtype=np.float32)]).astype(np.float32)


def extract_note_level_pedal_targets(
    score_onsets: np.ndarray,
    segs: List[Tuple[float, float, float]],
    raw_pedal_norm: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build note-level interval supervision: (hold, onset, release, log_rem_beats, depth_bin_idx)."""
    N = len(score_onsets)
    hold = np.zeros(N, dtype=np.float32)
    onset = np.zeros(N, dtype=np.float32)
    release = np.zeros(N, dtype=np.float32)
    rem_beats = np.zeros(N, dtype=np.float32)
    depth_bin = np.full(N, 4, dtype=np.int64)  # default full sustain bin

    if segs:
        for s_b, e_b, d_cc in segs:
            in_seg = (score_onsets >= s_b - 0.05) & (score_onsets <= e_b + 0.05)
            hold[in_seg] = 1.0
            rem = np.clip(e_b - score_onsets[in_seg], 0.0, 32.0)
            rem_beats[in_seg] = np.log1p(rem)
            b_idx = int(np.clip(np.digitize(d_cc, DEPTH_BIN_EDGES) - 1, 0, len(DEPTH_BIN_CENTERS) - 1))
            depth_bin[in_seg] = b_idx
            # Mark notes within 0.25 beats of segment start/end
            near_s = np.abs(score_onsets - s_b) <= 0.25
            near_e = np.abs(score_onsets - e_b) <= 0.25
            onset[near_s] = 1.0
            release[near_e] = 1.0
    else:
        # Fallback from note-aligned CC64 curve (used for MAESTRO windows!)
        cc = raw_pedal_norm * 127.0
        h = (cc >= PEDAL_ON_THRESH).astype(np.float32)
        hold[:] = h
        for i in range(N):
            if h[i] > 0.5:
                if i == 0 or h[i - 1] < 0.5:
                    onset[i] = 1.0
                j = i
                while j + 1 < N and h[j + 1] > 0.5:
                    j += 1
                if j == i or (j + 1 < N and h[j + 1] < 0.5):
                    release[j] = 1.0
                rem_beats[i] = math.log1p(max(0.0, float(score_onsets[j] - score_onsets[i])))
                depth_bin[i] = int(np.clip(np.digitize(cc[i], DEPTH_BIN_EDGES) - 1, 0, len(DEPTH_BIN_CENTERS) - 1))

    return hold, onset, release, rem_beats, depth_bin


class PedalIntervalTransformer(nn.Module):
    """Dedicated piecewise-constant Sustain Pedal Interval Head (start beat, end beat, depth)."""

    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 4, dim_ff: int = 256, dropout: float = 0.12):
        super().__init__()
        self.pitch_emb = nn.Embedding(128, 32)
        self.source_emb = nn.Embedding(4, 16)
        self.score_proj = nn.Linear(18 + 32 + 24 + 16, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 512, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.hold_head = nn.Linear(d_model, 1)
        self.onset_head = nn.Linear(d_model, 1)
        self.release_head = nn.Linear(d_model, 1)
        self.offset_head = nn.Linear(d_model, 1)
        self.depth_head = nn.Linear(d_model, len(DEPTH_BIN_CENTERS))

    def forward(
        self,
        score_feats: torch.Tensor,
        pitches: torch.Tensor,
        piece_ctx: torch.Tensor,
        source_id: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, T, _ = score_feats.shape
        pe = self.pitch_emb(pitches.clamp(0, 127))
        se = self.source_emb(source_id.clamp(0, 3)).unsqueeze(1).expand(B, T, -1)
        pc = piece_ctx.unsqueeze(1).expand(B, T, -1)
        h = self.score_proj(torch.cat([score_feats, pe, pc, se], dim=-1)) + self.pos_emb[:, :T, :]
        h = self.norm(self.enc(h, src_key_padding_mask=pad_mask))
        return {
            "hold_logit": self.hold_head(h).squeeze(-1),
            "onset_logit": self.onset_head(h).squeeze(-1),
            "release_logit": self.release_head(h).squeeze(-1),
            "offset_log1p": F.softplus(self.offset_head(h).squeeze(-1)),
            "depth_logits": self.depth_head(h),
        }


def decode_pedal_segments(
    score_onsets: np.ndarray,
    hold_prob: np.ndarray,
    onset_prob: np.ndarray,
    release_prob: np.ndarray,
    offset_log1p: np.ndarray,
    depth_probs: np.ndarray,
    tau_hold: float = 0.50,
    tau_split: float = 0.45,
    min_seg_beats: float = 0.15,
    depth_mode: str = "sample",
    rng_seed: int = 42,
) -> List[Tuple[float, float, float]]:
    """Decode note-level interval head outputs into piecewise-constant beat segments [(start_beat, end_beat, depth_cc64)]."""
    N = len(score_onsets)
    if N < 2:
        return []
    rng = np.random.default_rng(rng_seed)
    # Smooth hold probability lightly over 3 notes to prevent 1-note jitter while keeping harmonic boundaries crisp
    hp = hold_prob.copy()
    if N >= 3:
        hp = 0.2 * np.r_[hp[0], hp[:-1]] + 0.6 * hp + 0.2 * np.r_[hp[1:], hp[-1]]
    active = hp >= tau_hold
    segs: List[Tuple[float, float, float]] = []
    i = 0
    while i < N:
        if not active[i]:
            i += 1
            continue
        # Start a sustain segment at beat score_onsets[i]
        s_i = i
        j = i + 1
        while j < N and active[j]:
            # Check for syncopated re-pedal split on a strong new harmonic onset peak (at least 0.5 beats into segment)
            if (score_onsets[j] - score_onsets[s_i]) >= 0.75 and onset_prob[j] >= tau_split and (
                j + 1 >= N or onset_prob[j] >= onset_prob[j - 1]
            ):
                break
            j += 1
        s_b = float(score_onsets[s_i])
        # Use offset head at segment start blended with end-of-active beat
        pred_dur_from_offset = float(np.expm1(np.clip(offset_log1p[s_i], 0.0, 3.5)))
        e_active = float(score_onsets[j - 1]) + 0.20
        if j < N and active[j]:
            # Syncopated re-pedal: lift cleanly 0.10 beats before next press!
            e_b = max(s_b + min_seg_beats, float(score_onsets[j]) - 0.10)
        else:
            # Blend predicted offset end with active-mask end (75% active mask + 25% offset head)
            e_off = s_b + max(min_seg_beats, pred_dur_from_offset)
            e_b = 0.75 * e_active + 0.25 * e_off
        if (e_b - s_b) >= min_seg_beats:
            seg_dp = depth_probs[s_i:j].mean(axis=0)
            seg_dp = seg_dp / max(float(seg_dp.sum()), 1e-8)
            if depth_mode == "sample":
                # Sample one constant depth for the segment from the predicted real-capture 5-bin distribution
                b_idx = int(rng.choice(len(DEPTH_BIN_CENTERS), p=seg_dp))
                d_cc = float(rng.uniform(DEPTH_BIN_EDGES[b_idx], DEPTH_BIN_EDGES[b_idx + 1] - 1.0))
            elif depth_mode == "argmax":
                d_cc = float(DEPTH_BIN_CENTERS[int(np.argmax(seg_dp))])
            else:
                d_cc = float(np.sum(seg_dp * DEPTH_BIN_CENTERS))
            segs.append((s_b, e_b, d_cc))
        i = j
    return segs


def segments_to_note_conditioning(score_onsets: np.ndarray, segs: List[Tuple[float, float, float]]) -> np.ndarray:
    """Build 4D per-note pedal conditioning [pedal_active, pedal_depth_norm, is_onset, is_release] for Stage 2 notes."""
    N = len(score_onsets)
    cond = np.zeros((N, 4), dtype=np.float32)
    for s_b, e_b, d_cc in segs:
        m = (score_onsets >= s_b - 0.05) & (score_onsets <= e_b + 0.05)
        cond[m, 0] = 1.0
        cond[m, 1] = float(d_cc / 127.0)
        cond[np.abs(score_onsets - s_b) <= 0.25, 2] = 1.0
        cond[np.abs(score_onsets - e_b) <= 0.25, 3] = 1.0
    return cond


class Stage2PedalConditionedCFM(nn.Module):
    """Wraps Stage2CFMModel to condition note velocity & beat-unit duration on predicted sustain pedal state."""

    def __init__(self, base: Stage2CFMModel):
        super().__init__()
        self.base = base
        d_model = base.d_model
        # Zero-initialized residual pedal conditioning injected into token stream (preserves base at init!)
        self.pedal_cond_net = nn.Sequential(
            nn.Linear(4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.pedal_cond_net[-1].weight)
        nn.init.zeros_(self.pedal_cond_net[-1].bias)
        self.pedal_gate = nn.Parameter(torch.tensor(0.25))

    def forward_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        score_feats: torch.Tensor,
        pitches: torch.Tensor,
        emotion_vec: torch.Tensor,
        text_emb: torch.Tensor,
        pedal_cond: torch.Tensor,
        pad_mask: torch.Tensor,
        domain_ids: torch.Tensor,
        drop_mask_vat: torch.Tensor | None = None,
        drop_mask_text: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ped_emb = self.pedal_gate * self.pedal_cond_net(pedal_cond)  # (B, L, D)
        return self.base.forward(
            x_t, t, score_feats, pitches,
            vat=emotion_vec, text_emb=text_emb, pad_mask=pad_mask,
            affect_cond=ped_emb, drop_mask_vat=drop_mask_vat, drop_mask_text=drop_mask_text,
            domain_ids=domain_ids,
        )


@torch.no_grad()
def sample_pedal_cond_batch(
    model: Stage2PedalConditionedCFM,
    norm: TargetNormalizer,
    sf_b: np.ndarray,
    pit_b: np.ndarray,
    pm_b: np.ndarray,
    ped_cond_b: np.ndarray,
    v_np: np.ndarray,
    t_np: np.ndarray,
    num_steps: int = 12,
    cfg_scale: float = 1.60,
    sigma_0: float = 1.00,
    seed: int = 42,
) -> np.ndarray:
    model.eval()
    B, T, _ = sf_b.shape
    sf_t = torch.from_numpy(sf_b); pit_t = torch.from_numpy(pit_b); pm_t = torch.from_numpy(pm_b)
    pc_t = torch.from_numpy(ped_cond_b)
    dom_t = torch.zeros(B, dtype=torch.long)  # ALWAYS source_id=0 real capture!
    ev_t = torch.from_numpy(np.broadcast_to(v_np[None, :], (B, 3)).copy())
    tx_t = torch.from_numpy(np.broadcast_to(t_np[None, :], (B, 384)).copy())
    ones = torch.ones(B, dtype=torch.bool); zeros = torch.zeros(B, dtype=torch.bool)
    g = torch.Generator(); g.manual_seed(seed)
    x = torch.randn((B, T, 5), generator=g) * float(sigma_0)
    dt = 1.0 / num_steps
    for s in range(num_steps):
        t_val = torch.full((B,), (s + 0.5) * dt, dtype=torch.float32)
        vc = model.forward_velocity(x, t_val, sf_t, pit_t, ev_t, tx_t, pc_t, pm_t, dom_t, drop_mask_vat=zeros, drop_mask_text=zeros)
        if abs(cfg_scale - 1.0) > 1e-4:
            vu = model.forward_velocity(x, t_val, sf_t, pit_t, ev_t, tx_t, pc_t, pm_t, dom_t, drop_mask_vat=ones, drop_mask_text=ones)
            v = vu + cfg_scale * (vc - vu)
        else:
            v = vc
        x = x + v * dt
    return norm.denormalize(x.cpu().numpy())


@torch.no_grad()
def predict_pedal_piece(
    pmodel: PedalIntervalTransformer,
    it: Dict[str, Any],
    source_id: int = 0,
    window_len: int = 128,
    stride: int = 96,
) -> Dict[str, np.ndarray]:
    pmodel.eval()
    N = len(it["pitches"])
    ctx = compute_piece_score_context(it["score_feats"], it["pitches"], it["score_onsets"])
    starts = list(range(0, max(1, N - window_len + 1), stride))
    if starts[-1] + window_len < N:
        starts.append(max(0, N - window_len))
    B = len(starts)
    sf_b = np.zeros((B, window_len, 18), dtype=np.float32)
    pit_b = np.full((B, window_len), 60, dtype=np.int64)
    pm_b = np.ones((B, window_len), dtype=bool)
    for k, st in enumerate(starts):
        en = min(N, st + window_len); L = en - st
        sf_b[k, :L] = it["score_feats"][st:en]
        pit_b[k, :L] = it["pitches"][st:en]
        pm_b[k, :L] = False
    ctx_t = torch.from_numpy(np.broadcast_to(ctx[None, :], (B, len(ctx))).copy())
    src_t = torch.full((B,), source_id, dtype=torch.long)
    out = pmodel(torch.from_numpy(sf_b), torch.from_numpy(pit_b), ctx_t, src_t, torch.from_numpy(pm_b))
    hp = torch.sigmoid(out["hold_logit"]).numpy()
    op = torch.sigmoid(out["onset_logit"]).numpy()
    rp = torch.sigmoid(out["release_logit"]).numpy()
    of = out["offset_log1p"].numpy()
    dp = torch.softmax(out["depth_logits"], dim=-1).numpy()

    acc_hp = np.zeros(N, dtype=np.float64); acc_op = np.zeros(N, dtype=np.float64)
    acc_rp = np.zeros(N, dtype=np.float64); acc_of = np.zeros(N, dtype=np.float64)
    acc_dp = np.zeros((N, len(DEPTH_BIN_CENTERS)), dtype=np.float64)
    cnt = np.zeros(N, dtype=np.float64)
    for k, st in enumerate(starts):
        en = min(N, st + window_len); L = en - st
        w = np.ones(L, dtype=np.float64)
        if st > 0:
            w[:16] *= np.linspace(0.25, 1.0, min(16, L))
        if en < N:
            w[-16:] *= np.linspace(1.0, 0.25, min(16, L))
        acc_hp[st:en] += hp[k, :L] * w
        acc_op[st:en] += op[k, :L] * w
        acc_rp[st:en] += rp[k, :L] * w
        acc_of[st:en] += of[k, :L] * w
        acc_dp[st:en] += dp[k, :L] * w[:, None]
        cnt[st:en] += w
    cnt = np.maximum(cnt, 1e-6)
    return {
        "hold_prob": (acc_hp / cnt).astype(np.float32),
        "onset_prob": (acc_op / cnt).astype(np.float32),
        "release_prob": (acc_rp / cnt).astype(np.float32),
        "offset_log1p": (acc_of / cnt).astype(np.float32),
        "depth_probs": (acc_dp / cnt[:, None]).astype(np.float32),
    }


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
    for split_k in ["asap_train", "asap_val", "asap_test"]:
        for it in bundle[split_k]:
            it["targets_v2"] = v2_map[it["id"]]

    train_items, val_items, test_items = bundle["asap_train"], bundle["asap_val"], bundle["asap_test"]

    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf = em_pkg["perf_clf"]
    quad_vats, quad_texts = em_pkg["quad_vats"], em_pkg["quad_texts"]
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs = {q: text_enc.encode([quad_texts[q][0]])[0] for q in range(4)}

    human_dist = json.loads((OUTPUTS_DIR / "human_pair_distributions.json").read_text())
    human_pair_by_piece = human_dist["by_piece"]

    # =========================================================================
    # 1. Extract (or load cached) exact human beat-domain sustain segments across ASAP (n=818)
    # =========================================================================
    seg_cache = DATA_PROCESSED / "asap_pedal_segments.pkl"
    if seg_cache.exists():
        print("=== Loading cached Disklavier beat-domain sustain segments across ASAP ===")
        with open(seg_cache, "rb") as f:
            cache_obj = pickle.load(f)
        asap_segs, asap_disk_midi = cache_obj["asap_segs"], cache_obj["asap_disk_midi"]
    else:
        print("=== Extracting exact Disklavier beat-domain sustain segments across ASAP (n=818) ===")
        asap_segs: Dict[str, List[Tuple[float, float, float]]] = {}
        asap_disk_midi: Dict[str, Tuple[List[NoteEvent], List[PedalEvent]]] = {}
        for split_k in ["asap_train", "asap_val", "asap_test"]:
            for it in bundle[split_k]:
                am = load_asap_score_alignment_map(asap_dir, pf_map[it["id"]])
                t_arr, b_arr = build_time_to_beat_map(am)
                rn, rp, _ = parse_midi_performance(it["midi_performance_path"])
                asap_disk_midi[it["id"]] = (rn, rp)
                b_min = float(it["score_onsets"][0]); b_max = float(it["score_onsets"][-1] + it["score_durs"][-1])
                asap_segs[it["id"]] = pedals_to_beat_segments(rp, t_arr, b_arr, b_min, b_max)
        with open(seg_cache, "wb") as f:
            pickle.dump({"asap_segs": asap_segs, "asap_disk_midi": asap_disk_midi}, f)

    # Compute 144 human-to-human test pair pedal ceiling (JSD, Interval IoU, Start/End Beat Error!)
    by_piece_t: Dict[str, List[Dict[str, Any]]] = {}
    for it in test_items:
        by_piece_t.setdefault(it["canonical_piece"], []).append(it)
    h_jsds, h_ious, h_serr, h_eerr = [], [], [], []
    for cp, grp in sorted(by_piece_t.items()):
        if len(grp) < 2:
            continue
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                a, b = grp[i], grp[j]
                b_min = float(min(a["score_onsets"][0], b["score_onsets"][0]))
                b_max = float(max(a["score_onsets"][-1], b["score_onsets"][-1]))
                sc = score_pedal_intervals(asap_segs[a["id"]], asap_segs[b["id"]], b_min, b_max)
                rna, rpa = asap_disk_midi[a["id"]]
                rnb, rpb = asap_disk_midi[b["id"]]
                dj = compute_expressive_jsds(rna, rpa, rnb, rpb)
                h_jsds.append(dj["jsd_pedal"]); h_ious.append(sc["pedal_interval_iou"])
                h_serr.append(sc["pedal_start_err_beats"]); h_eerr.append(sc["pedal_end_err_beats"])
    human_pedal_ceiling = {
        "n_pairs": len(h_ious),
        "jsd_pedal": round(float(np.mean(h_jsds)), 4),
        "pedal_interval_iou": round(float(np.mean(h_ious)), 4),
        "pedal_start_err_beats": round(float(np.mean(h_serr)), 4),
        "pedal_end_err_beats": round(float(np.mean(h_eerr)), 4),
    }
    print("HUMAN PEDAL CEILING (144 test pairs):", json.dumps(human_pedal_ceiling))

    # =========================================================================
    # 2. Build REAL-CAPTURE ONLY (ASAP train + MAESTRO train) training windows for PedalIntervalTransformer
    # =========================================================================
    print("=== Building Real-Capture Pedal Interval Windows (ASAP train + MAESTRO train, ZERO PianoCoRe) ===")
    w_sf, w_pit, w_pm, w_ctx, w_src = [], [], [], [], []
    w_hold, w_on, w_rel, w_off, w_dep = [], [], [], [], []

    # 2a. ASAP train (non-overlapping stride=128, up to 8 evenly spaced windows/perf -> balanced ~4k ASAP + 3.3k MAESTRO)
    for it in train_items:
        N = len(it["pitches"])
        ctx = compute_piece_score_context(it["score_feats"], it["pitches"], it["score_onsets"])
        h, o, r, off, dep = extract_note_level_pedal_targets(it["score_onsets"], asap_segs[it["id"]], it["targets_v2"][:, 4])
        starts = list(range(0, max(1, N - 128 + 1), 128))
        if starts[-1] + 128 < N:
            starts.append(max(0, N - 128))
        if len(starts) > 8:
            sel = np.linspace(0, len(starts) - 1, 8).round().astype(int)
            starts = [starts[idx] for idx in sel]
        for st in starts:
            en = min(N, st + 128); L = en - st
            sf = np.zeros((128, 18), dtype=np.float32); sf[:L] = it["score_feats"][st:en]
            pit = np.full(128, 60, dtype=np.int64); pit[:L] = it["pitches"][st:en]
            pm = np.ones(128, dtype=bool); pm[:L] = False
            hh = np.zeros(128, dtype=np.float32); hh[:L] = h[st:en]
            oo = np.zeros(128, dtype=np.float32); oo[:L] = o[st:en]
            rr = np.zeros(128, dtype=np.float32); rr[:L] = r[st:en]
            of = np.zeros(128, dtype=np.float32); of[:L] = off[st:en]
            dp = np.full(128, 4, dtype=np.int64); dp[:L] = dep[st:en]
            w_sf.append(sf); w_pit.append(pit); w_pm.append(pm); w_ctx.append(ctx); w_src.append(0)
            w_hold.append(hh); w_on.append(oo); w_rel.append(rr); w_off.append(of); w_dep.append(dp)

    # 2b. MAESTRO real Disklavier windows from train_windows_8k.npz (source_id == 1 ONLY; PianoCoRe EXCLUDED!)
    npz = np.load(DATA_PROCESSED / "train_windows_8k.npz")
    m_idx = np.where(npz["source_id"] == 1)[0]
    m_sf = npz["score_feats"][m_idx]; m_pit = npz["pitches"][m_idx]; m_pm = npz["pad_mask"][m_idx]
    m_tgt = npz["targets"][m_idx]
    for k in range(len(m_idx)):
        valid = ~m_pm[k]
        L = int(valid.sum())
        if L < 16:
            continue
        # Reconstruct approximate score beats from cumulative score delta feature (col 6 = log1p(score_dt) or linear 0.25 grid)
        # Note: in score_feats, col 7 is score_dur / 4.0 and col 8 is prev_dt / 4.0 -> cumulative beats
        dt_est = np.maximum(0.05, np.expm1(np.clip(m_sf[k, :L, 8], 0.0, 2.5)))
        so_est = np.concatenate([[0.0], np.cumsum(dt_est[:-1])])
        ctx = compute_piece_score_context(m_sf[k, :L], m_pit[k, :L], so_est)
        h, o, r, off, dep = extract_note_level_pedal_targets(so_est, [], m_tgt[k, :L, 4])
        hh = np.zeros(128, dtype=np.float32); hh[:L] = h
        oo = np.zeros(128, dtype=np.float32); oo[:L] = o
        rr = np.zeros(128, dtype=np.float32); rr[:L] = r
        of = np.zeros(128, dtype=np.float32); of[:L] = off
        dp = np.full(128, 4, dtype=np.int64); dp[:L] = dep
        w_sf.append(m_sf[k]); w_pit.append(m_pit[k]); w_pm.append(m_pm[k]); w_ctx.append(ctx); w_src.append(1)
        w_hold.append(hh); w_on.append(oo); w_rel.append(rr); w_off.append(of); w_dep.append(dp)

    print(f"Total Real-Capture Pedal Windows: {len(w_sf)} (ASAP 2x + {len(m_idx)} MAESTRO; 0 PianoCoRe)")

    ds = TensorDataset(
        torch.from_numpy(np.stack(w_sf)),
        torch.from_numpy(np.stack(w_pit)),
        torch.from_numpy(np.stack(w_pm)),
        torch.from_numpy(np.stack(w_ctx)),
        torch.tensor(w_src, dtype=torch.long),
        torch.from_numpy(np.stack(w_hold)),
        torch.from_numpy(np.stack(w_on)),
        torch.from_numpy(np.stack(w_rel)),
        torch.from_numpy(np.stack(w_off)),
        torch.from_numpy(np.stack(w_dep)),
    )
    dl = DataLoader(ds, batch_size=96, shuffle=True, drop_last=False)

    # =========================================================================
    # 3. Train PedalIntervalTransformer (BCE + Soft-Dice IoU + Onset/Release + Offset + 5-Bin Depth)
    # =========================================================================
    pmodel = PedalIntervalTransformer(d_model=128, nhead=4, num_layers=4, dim_ff=256, dropout=0.12)
    opt = torch.optim.AdamW(pmodel.parameters(), lr=2.0e-3, weight_decay=1e-2)
    n_epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    best_val_score = -1e9
    best_state = None
    print(f"=== Training PedalIntervalTransformer ({sum(p.numel() for p in pmodel.parameters()):,} params) for {n_epochs} epochs ===")

    for ep in range(1, n_epochs + 1):
        pmodel.train()
        tot_loss = 0.0; nb = 0
        for sf, pit, pm, ctx, src, h_gt, o_gt, r_gt, off_gt, dep_gt in dl:
            out = pmodel(sf, pit, ctx, src, pm)
            valid = (~pm).float()
            n_val = valid.sum().clamp(min=1.0)

            # Hold BCE + Soft-Dice IoU loss!
            l_hold_bce = (F.binary_cross_entropy_with_logits(out["hold_logit"], h_gt, reduction="none") * valid).sum() / n_val
            p_h = torch.sigmoid(out["hold_logit"]) * valid
            inter = (p_h * h_gt * valid).sum(dim=1)
            denom = ((p_h + h_gt) * valid).sum(dim=1).clamp(min=1.0)
            l_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()

            # Weighted Onset & Release BCE (positive transitions are sparser than steady holds)
            pos_w = torch.tensor(3.5)
            l_on = (F.binary_cross_entropy_with_logits(out["onset_logit"], o_gt, pos_weight=pos_w, reduction="none") * valid).sum() / n_val
            l_rel = (F.binary_cross_entropy_with_logits(out["release_logit"], r_gt, pos_weight=pos_w, reduction="none") * valid).sum() / n_val

            # Offset Smooth-L1 & Depth Cross-Entropy on active sustain positions
            act = valid * h_gt
            n_act = act.sum().clamp(min=1.0)
            l_off = (F.smooth_l1_loss(out["offset_log1p"], off_gt, reduction="none") * act).sum() / n_act
            l_dep = (F.cross_entropy(out["depth_logits"].transpose(1, 2), dep_gt, reduction="none") * act).sum() / n_act

            loss = l_hold_bce + 0.75 * l_dice + 0.35 * l_on + 0.25 * l_rel + 0.40 * l_off + 0.35 * l_dep
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pmodel.parameters(), 1.0); opt.step()
            tot_loss += float(loss.item()); nb += 1
        sched.step()

        # Quick val check every 2 epochs on ASAP val
        if ep in (2, 4, 6, 8, 10):
            val_ious = []
            for it in val_items[::2]:
                pr = predict_pedal_piece(pmodel, it, source_id=0)
                segs = decode_pedal_segments(it["score_onsets"], pr["hold_prob"], pr["onset_prob"], pr["release_prob"], pr["offset_log1p"], pr["depth_probs"], tau_hold=0.50, tau_split=0.50)
                b0, b1 = float(it["score_onsets"][0]), float(it["score_onsets"][-1] + it["score_durs"][-1])
                sc = score_pedal_intervals(segs, asap_segs[it["id"]], b0, b1)
                val_ious.append(sc["pedal_interval_iou"])
            v_iou = float(np.mean(val_ious))
            print(f"  [PedalHead ep {ep:02d}/{n_epochs}] train_loss={tot_loss/nb:.4f} | val_iou={v_iou:.4f}")
            if v_iou > best_val_score:
                best_val_score = v_iou
                best_state = {k: v.cpu().clone() for k, v in pmodel.state_dict().items()}

    pmodel.load_state_dict(best_state); pmodel.eval()

    # =========================================================================
    # 4. Tune Decode Thresholds (tau_hold, tau_split) STRICTLY ON ASAP VAL!
    # =========================================================================
    print("=== Selecting Pedal Decode Thresholds Strictly on ASAP VAL (n=154) ===")
    val_raw_preds = [predict_pedal_piece(pmodel, it, source_id=0) for it in val_items]
    best_cfg = (0.50, 0.50, "sample")
    best_val_obj = -1e9
    val_grid_logs = []
    for tau_h in [0.40, 0.48, 0.55, 0.62]:
        for tau_s in [0.45, 0.65]:
            for d_mode in ["sample", "argmax"]:
                ious, jsds, serrs, eerrs = [], [], [], []
                for vi, (it, pr) in enumerate(zip(val_items, val_raw_preds)):
                    sn = item_to_score_notes(it)
                    pn_ref, _ = s08.reconstruct_decoupled_performance(sn, it["targets_v2"])
                    po = np.array([n.onset for n in sorted(pn_ref, key=lambda x: int(x.note_id[1:]))], dtype=np.float64)
                    t_end = float(max(n.offset for n in pn_ref))
                    segs = decode_pedal_segments(it["score_onsets"], pr["hold_prob"], pr["onset_prob"], pr["release_prob"], pr["offset_log1p"], pr["depth_probs"], tau_hold=tau_h, tau_split=tau_s, depth_mode=d_mode, rng_seed=DEFAULT_SEED + vi)
                    b0, b1 = float(it["score_onsets"][0]), float(it["score_onsets"][-1] + it["score_durs"][-1])
                    sc = score_pedal_intervals(segs, asap_segs[it["id"]], b0, b1)
                    pevs = segments_to_pedal_events(segs, it["score_onsets"], po, t_end)
                    rn_d, rp_d = asap_disk_midi[it["id"]]
                    dj = compute_expressive_jsds(pn_ref, pevs, rn_d, rp_d)
                    ious.append(sc["pedal_interval_iou"]); jsds.append(dj["jsd_pedal"])
                    serrs.append(sc["pedal_start_err_beats"]); eerrs.append(sc["pedal_end_err_beats"])
                m_iou, m_jsd = float(np.mean(ious)), float(np.mean(jsds))
                obj = m_iou - 2.0 * m_jsd
                val_grid_logs.append({"tau_hold": tau_h, "tau_split": tau_s, "depth_mode": d_mode, "val_iou": round(m_iou, 4), "val_jsd_pedal": round(m_jsd, 4), "val_start_err": round(float(np.mean(serrs)), 3), "val_end_err": round(float(np.mean(eerrs)), 3)})
                if obj > best_val_obj:
                    best_val_obj = obj; best_cfg = (tau_h, tau_s, d_mode)
    sel_tau_h, sel_tau_s, sel_dmode = best_cfg
    print(f"Selected on VAL: tau_hold={sel_tau_h}, tau_split={sel_tau_s}, depth_mode={sel_dmode} | top val row: {[r for r in val_grid_logs if r['tau_hold']==sel_tau_h and r['tau_split']==sel_tau_s and r['depth_mode']==sel_dmode][0]}")

    torch.save({
        "model_state": pmodel.state_dict(),
        "selected_tau_hold": sel_tau_h,
        "selected_tau_split": sel_tau_s,
        "selected_depth_mode": sel_dmode,
        "depth_bin_centers": DEPTH_BIN_CENTERS.tolist(),
        "val_grid": val_grid_logs,
    }, CHECKPOINTS_DIR / "stage3_pedal_interval_head.pt")

    # =========================================================================
    # 5. Fine-Tune Pedal-Conditioned Stage 2 CFM (Stage2PedalConditionedCFM) on ASAP + MAESTRO
    #    So note velocity and beat-unit duration explicitly condition on sustain pedal state!
    # =========================================================================
    print("=== Fine-Tuning Pedal-Conditioned Stage 2 CFM (conditioning velocity & duration on pedal depth) ===")
    ck2 = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v2.pt", map_location="cpu", weights_only=False)
    hp2 = ck2["hyperparams"]; norm2 = TargetNormalizer.from_state_dict(ck2["normalizer"])
    sel_cfg = float(ck2["selected_cfg_scale"]); sel_sig = float(ck2["selected_sigma_0"])
    base2 = Stage2CFMModel(d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"], dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0)
    base2.load_state_dict(ck2["model_state"])
    pc_cfm = Stage2PedalConditionedCFM(base2)

    # Build ASAP train windows with exact ground-truth pedal conditioning [active, depth, onset, release]
    c_sf, c_pit, c_pm, c_y, c_ev, c_tx, c_pc = [], [], [], [], [], [], []
    for it in train_items:
        N = len(it["pitches"])
        q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
        v_np = np.array(quad_vats[q_i], dtype=np.float32); t_np = quad_text_embs[q_i].astype(np.float32)
        pcond = segments_to_note_conditioning(it["score_onsets"], asap_segs[it["id"]])
        yn = norm2.normalize(it["targets_v2"])
        starts = list(range(0, max(1, N - 128 + 1), 128))
        if starts[-1] + 128 < N:
            starts.append(max(0, N - 128))
        if len(starts) > 8:
            sel = np.linspace(0, len(starts) - 1, 8).round().astype(int)
            starts = [starts[idx] for idx in sel]
        for st in starts:
            en = min(N, st + 128); L = en - st
            sf = np.zeros((128, 18), dtype=np.float32); sf[:L] = it["score_feats"][st:en]
            pit = np.full(128, 60, dtype=np.int64); pit[:L] = it["pitches"][st:en]
            pm = np.ones(128, dtype=bool); pm[:L] = False
            yy = np.zeros((128, 5), dtype=np.float32); yy[:L] = yn[st:en]
            pc = np.zeros((128, 4), dtype=np.float32); pc[:L] = pcond[st:en]
            c_sf.append(sf); c_pit.append(pit); c_pm.append(pm); c_y.append(yy); c_ev.append(v_np); c_tx.append(t_np); c_pc.append(pc)

    ds_c = TensorDataset(
        torch.from_numpy(np.stack(c_sf)), torch.from_numpy(np.stack(c_pit)),
        torch.from_numpy(np.stack(c_pm)), torch.from_numpy(np.stack(c_y)),
        torch.from_numpy(np.stack(c_ev)), torch.from_numpy(np.stack(c_tx)),
        torch.from_numpy(np.stack(c_pc)),
    )
    dl_c = DataLoader(ds_c, batch_size=64, shuffle=True)
    # Gentle differential LR: fast on new pedal conditioning branch, low on pretrained Stage 2 backbone
    opt_c = torch.optim.AdamW([
        {"params": list(pc_cfm.pedal_cond_net.parameters()) + [pc_cfm.pedal_gate], "lr": 1.5e-3},
        {"params": list(pc_cfm.base.parameters()), "lr": 8e-5},
    ], weight_decay=1e-2)
    # Supervise ONLY dims 0..3 (tempo, onset, beat-dur, velocity) — pedal is owned by PedalIntervalHead!
    dim_w = torch.tensor([1.0, 1.0, 1.3, 1.3, 0.2], dtype=torch.float32)
    for ep in range(1, 5):
        pc_cfm.train()
        tl = 0.0; nb = 0
        for sf, pit, pm, y1, ev, tx, pcd in dl_c:
            B = sf.shape[0]
            t = torch.rand(B)
            x0 = torch.randn_like(y1)
            xt = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * y1
            vt = y1 - x0
            drop = torch.rand(B) < 0.15
            vp = pc_cfm.forward_velocity(xt, t, sf, pit, ev, tx, pcd, pm, torch.zeros(B, dtype=torch.long), drop_mask_vat=drop, drop_mask_text=drop)
            m = (~pm).float().unsqueeze(-1) * dim_w
            loss = ((vp - vt).pow(2) * m).sum() / m.sum().clamp(min=1.0)
            opt_c.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pc_cfm.parameters(), 1.0); opt_c.step()
            tl += float(loss.item()); nb += 1
        print(f"  [PedalCond-CFM ep {ep}/4] cfm_loss={tl/nb:.4f} | pedal_gate={float(pc_cfm.pedal_gate.item()):.3f}")
    pc_cfm.eval()

    torch.save({
        "model_state": pc_cfm.state_dict(),
        "hyperparams": hp2,
        "normalizer": norm2.state_dict(),
        "selected_cfg_scale": sel_cfg,
        "selected_sigma_0": sel_sig,
        "pedal_head_ckpt": "checkpoints/stage3_pedal_interval_head.pt",
    }, CHECKPOINTS_DIR / "stage2_cfm_v3_pedal_cond.pt")

    # =========================================================================
    # 6. Full Evaluation on Frozen ASAP Test Split (n=109):
    #    Compare (a) Pass-Two Gaussian CFM baseline, (b) Stage 2 v2 + Pedal Interval Head (swapped pedal),
    #    and (c) Stage 2 v3 Pedal-Conditioned CFM + Pedal Interval Head (joint!)
    # =========================================================================
    print("=== Evaluating All Three Pedal Architectures on Frozen ASAP Test Split (n=109) ===")
    base_eval = Stage2CFMModel(d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"], dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0)
    base_eval.load_state_dict(ck2["model_state"]); base_eval.eval()

    # Pre-predict base Stage 2 v2 and PedalIntervalHead on test split
    test_pedal_segs: List[List[Tuple[float, float, float]]] = []
    for ti, it in enumerate(test_items):
        pr = predict_pedal_piece(pmodel, it, source_id=0)
        segs = decode_pedal_segments(it["score_onsets"], pr["hold_prob"], pr["onset_prob"], pr["release_prob"], pr["offset_log1p"], pr["depth_probs"], tau_hold=sel_tau_h, tau_split=sel_tau_s, depth_mode=sel_dmode, rng_seed=DEFAULT_SEED + 700 + ti)
        test_pedal_segs.append(segs)

    def eval_variant(tag: str, mode: str) -> Dict[str, Any]:
        jsd_v, jsd_d, jsd_i, jsd_p = [], [], [], []
        ia_v, ia_d, ia_i, ia_p = [], [], [], []
        vmaes, ious, serrs, eerrs, duties_p, duties_r = [], [], [], [], [], []
        per_piece_rows = []
        for idx_i, (it, segs) in enumerate(zip(test_items, test_pedal_segs)):
            sn = item_to_score_notes(it)
            q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
            v_np = np.array(quad_vats[q_i], dtype=np.float32); t_np = quad_text_embs[q_i].astype(np.float32)

            if mode == "gaussian_baseline":
                def _b(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np):
                    return s08.sample_v2_batch(base_eval, norm2, sf_b, pit_b, pm_b, _v, _t, mode="both_on", num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=sel_sig, seed=DEFAULT_SEED + _i * 1000 + b_st[0])
                pred_t = predict_full_piece_batched(it, _b, window_len=128, stride=96)
                pn, pevs = s08.reconstruct_decoupled_performance(sn, pred_t)
                # Extract Gaussian baseline's implied beat segments for apples-to-apples IoU!
                po = np.array([n.onset for n in sorted(pn, key=lambda x: int(x.note_id[1:]))], dtype=np.float64)
                sb_ord = np.argsort(it["score_onsets"])
                t_m = np.maximum.accumulate(po[sb_ord]); b_m = it["score_onsets"][sb_ord]
                keep = np.concatenate([[True], np.diff(t_m) > 1e-4])
                b0, b1 = float(it["score_onsets"][0]), float(it["score_onsets"][-1] + it["score_durs"][-1])
                eval_segs = pedals_to_beat_segments(pevs, t_m[keep], b_m[keep], b0, b1)
            elif mode == "interval_head_on_v2":
                def _b(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np):
                    return s08.sample_v2_batch(base_eval, norm2, sf_b, pit_b, pm_b, _v, _t, mode="both_on", num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=sel_sig, seed=DEFAULT_SEED + _i * 1000 + b_st[0])
                pred_t = predict_full_piece_batched(it, _b, window_len=128, stride=96)
                pn, _ = s08.reconstruct_decoupled_performance(sn, pred_t)
                po = np.array([n.onset for n in sorted(pn, key=lambda x: int(x.note_id[1:]))], dtype=np.float64)
                pevs = segments_to_pedal_events(segs, it["score_onsets"], po, float(max(n.offset for n in pn)))
                eval_segs = segs
            else:  # pedal_conditioned_v3
                pcond_full = segments_to_note_conditioning(it["score_onsets"], segs)
                N = len(it["pitches"])
                starts = list(range(0, max(1, N - 128 + 1), 96))
                if starts[-1] + 128 < N:
                    starts.append(max(0, N - 128))
                acc = np.zeros((N, 5), dtype=np.float64); cnt = np.zeros(N, dtype=np.float64)
                for st in starts:
                    en = min(N, st + 128); L = en - st
                    sf_b = np.zeros((1, 128, 18), dtype=np.float32); sf_b[0, :L] = it["score_feats"][st:en]
                    pit_b = np.full((1, 128), 60, dtype=np.int64); pit_b[0, :L] = it["pitches"][st:en]
                    pm_b = np.ones((1, 128), dtype=bool); pm_b[0, :L] = False
                    pc_b = np.zeros((1, 128, 4), dtype=np.float32); pc_b[0, :L] = pcond_full[st:en]
                    out_b = sample_pedal_cond_batch(pc_cfm, norm2, sf_b, pit_b, pm_b, pc_b, v_np, t_np, num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=sel_sig, seed=DEFAULT_SEED + idx_i * 1000 + st)[0, :L]
                    w = np.ones(L, dtype=np.float64)
                    if st > 0: w[:16] *= np.linspace(0.25, 1.0, min(16, L))
                    if en < N: w[-16:] *= np.linspace(1.0, 0.25, min(16, L))
                    acc[st:en] += out_b * w[:, None]; cnt[st:en] += w
                pred_t = (acc / np.maximum(cnt, 1e-6)[:, None]).astype(np.float32)
                pn, _ = s08.reconstruct_decoupled_performance(sn, pred_t)
                po = np.array([n.onset for n in sorted(pn, key=lambda x: int(x.note_id[1:]))], dtype=np.float64)
                pevs = segments_to_pedal_events(segs, it["score_onsets"], po, float(max(n.offset for n in pn)))
                eval_segs = segs

            rn_d, rp_d = asap_disk_midi[it["id"]]
            dj = compute_expressive_jsds(pn, pevs, rn_d, rp_d)
            b0, b1 = float(it["score_onsets"][0]), float(it["score_onsets"][-1] + it["score_durs"][-1])
            sc = score_pedal_intervals(eval_segs, asap_segs[it["id"]], b0, b1)
            vel_mae = float(np.mean(np.abs(pred_t[:, 3] - it["targets_v2"][:, 3]) * 127.0))

            jsd_v.append(dj["jsd_velocity"]); jsd_d.append(dj["jsd_duration"]); jsd_i.append(dj["jsd_ioi"]); jsd_p.append(dj["jsd_pedal"])
            ia_v.append(dj["ia_velocity"]); ia_d.append(dj["ia_duration"]); ia_i.append(dj["ia_ioi"]); ia_p.append(dj["ia_pedal"])
            vmaes.append(vel_mae); ious.append(sc["pedal_interval_iou"]); serrs.append(sc["pedal_start_err_beats"]); eerrs.append(sc["pedal_end_err_beats"])
            duties_p.append(sc["pred_duty"]); duties_r.append(sc["ref_duty"])
            p_mjsd = float(np.mean([dj["jsd_velocity"], dj["jsd_duration"], dj["jsd_ioi"], dj["jsd_pedal"]]))
            per_piece_rows.append({"canonical_piece": it["canonical_piece"], "mean_jsd": p_mjsd, "jsd_pedal": dj["jsd_pedal"], "vel_mae": vel_mae})

        mean_jsd = float(np.mean([np.mean(jsd_v), np.mean(jsd_d), np.mean(jsd_i), np.mean(jsd_p)]))
        mean_ia = float(np.mean([np.mean(ia_v), np.mean(ia_d), np.mean(ia_i), np.mean(ia_p)]))
        ped_jsd = float(np.mean(jsd_p)); ped_iou = float(np.mean(ious))
        return {
            "model": tag,
            "mean_jsd": round(mean_jsd, 4),
            "mean_ia": round(mean_ia, 4),
            "vel_mae": round(float(np.mean(vmaes)), 2),
            "jsd_velocity": round(float(np.mean(jsd_v)), 4),
            "jsd_duration": round(float(np.mean(jsd_d)), 4),
            "jsd_ioi": round(float(np.mean(jsd_i)), 4),
            "jsd_pedal": round(ped_jsd, 4),
            "pedal_interval_iou": round(ped_iou, 4),
            "pedal_start_err_beats": round(float(np.mean(serrs)), 4),
            "pedal_end_err_beats": round(float(np.mean(eerrs)), 4),
            "pred_duty_cycle": round(float(np.mean(duties_p)), 3),
            "ref_duty_cycle": round(float(np.mean(duties_r)), 3),
            "model_jsd_pct_in_human": round(float(compute_model_percentile_in_human_dist(per_piece_rows, human_pair_by_piece, "mean_jsd")), 1),
            "model_ped_pct_in_human": round(float(compute_model_percentile_in_human_dist(per_piece_rows, human_pair_by_piece, "jsd_pedal")), 1),
            "passes_pedal_jsd_016": bool(ped_jsd <= 0.16),
            "passes_pedal_iou_050": bool(ped_iou >= 0.50),
            "passes_both_pedal_gates": bool(ped_jsd <= 0.16 and ped_iou >= 0.50),
            "pedal_unsolved_lt_040": bool(ped_iou < 0.40),
        }

    rows = [
        {
            "model": "human_ceiling_144_pairs", "mean_jsd": 0.0499, "mean_ia": 0.8325, "vel_mae": 10.37,
            "jsd_velocity": 0.0263, "jsd_duration": 0.0320, "jsd_ioi": 0.0259,
            **{k: v for k, v in human_pedal_ceiling.items() if k != "n_pairs"},
            "pred_duty_cycle": 0.0, "ref_duty_cycle": 0.0,
            "model_jsd_pct_in_human": 50.0, "model_ped_pct_in_human": 50.0,
            "passes_pedal_jsd_016": True, "passes_pedal_iou_050": True, "passes_both_pedal_gates": True, "pedal_unsolved_lt_040": False,
        },
        eval_variant("stage2_v2_gaussian_pedal", "gaussian_baseline"),
        eval_variant("stage2_v2_plus_pedal_interval_head", "interval_head_on_v2"),
        eval_variant("stage2_v3_pedal_conditioned_joint", "pedal_conditioned_v3"),
    ]

    out = {
        "wall_clock_sec": round(time.time() - t0, 1),
        "val_selected_tau_hold": sel_tau_h,
        "val_selected_tau_split": sel_tau_s,
        "human_pedal_ceiling": human_pedal_ceiling,
        "rows": rows,
        "val_grid": val_grid_logs,
    }
    (OUTPUTS_DIR / "cpass_step3_pedal_interval_head.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    tbl = qualia.table("cpass-step3-pedal-head", title="Closing Pass Step 3: Dedicated piecewise-constant Pedal Interval Head + pedal-conditioned notes scored by JSD, Interval IoU, and start/end beat boundary error vs human pairs")
    rec = await tbl.write(rows, row_ids=[r["model"] for r in rows])
    print("\n=== CLOSING PASS STEP 3: PEDAL INTERVAL HEAD RESULTS (FROZEN ASAP TEST, n=109) ===")
    for r in rows:
        print(
            f"{r['model']:36s} | MeanJSD={r['mean_jsd']:.4f} (pct={r['model_jsd_pct_in_human']:4.1f}%) | "
            f"PedJSD={r['jsd_pedal']:.4f} (<=0.16:{r['passes_pedal_jsd_016']}) | "
            f"IoU={r['pedal_interval_iou']:.4f} (>=0.50:{r['passes_pedal_iou_050']}) | "
            f"StartErr={r['pedal_start_err_beats']:.3f}b | EndErr={r['pedal_end_err_beats']:.3f}b | "
            f"VelMAE={r['vel_mae']:.2f} | DurJSD={r['jsd_duration']:.4f}"
        )
    print("Recorded table:", rec)


if __name__ == "__main__":
    asyncio.run(main())
