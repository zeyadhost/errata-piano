"""Shared configuration, constants, seeds, expressive bounds, and plot style."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = WORKSPACE_ROOT / "data" / "raw"
DATA_PROCESSED = WORKSPACE_ROOT / "data" / "processed"
CHECKPOINTS_DIR = WORKSPACE_ROOT / "checkpoints"
HARNESS_DIR = WORKSPACE_ROOT / "harness"
OUTPUTS_DIR = WORKSPACE_ROOT / "outputs"
FIGURES_DIR = WORKSPACE_ROOT / "figures"
REPORTS_DIR = WORKSPACE_ROOT / "reports"

SPLIT_FILE = HARNESS_DIR / "asap_split_v1.json"

DEFAULT_SEED = 42

# Continuous expressive target dimensions per aligned score note:
# 0: log_tempo_ratio  = log(local_sec_per_beat / piece_median_sec_per_beat)  clipped [-1.5, 1.5]
#    Wait: storing log_sec_per_beat directly (clipped [-2.0, 1.2], i.e., ~0.135s to ~3.32s per beat)
#    allows reconstructing absolute tempo directly from the score without leaking test piece median!
# 1: onset_dev_sec    = micro-timing deviation / chord asynchrony in seconds relative to local beat grid, clipped [-0.25, 0.25]
# 2: log_dur_ratio    = log((perf_dur_sec) / (score_dur_beats * local_sec_per_beat)), clipped [-2.0, 2.0]
# 3: velocity_norm    = MIDI velocity / 127.0 in [0.05, 1.0]
# 4: pedal_level      = CC64 sustain pedal mean level over note window / 127.0 in [0.0, 1.0]
TARGET_NAMES: List[str] = [
    "log_sec_per_beat",
    "onset_dev_sec",
    "log_dur_ratio",
    "velocity_norm",
    "pedal_level",
]

TARGET_BOUNDS = {
    "log_sec_per_beat": (-1.8, 1.2),   # ~0.165s to ~3.32s per beat (18 - 363 BPM)
    "onset_dev_sec": (-0.25, 0.25),
    "log_dur_ratio": (-2.0, 2.0),
    "velocity_norm": (0.05, 1.0),
    "pedal_level": (0.0, 1.0),
}

# Score note feature names (18 continuous + discrete pitch/metrical descriptors)
SCORE_FEAT_NAMES: List[str] = [
    "pitch_norm",          # (pitch - 60) / 36
    "pitch_class_sin",     # sin(2*pi*pc/12)
    "pitch_class_cos",     # cos(2*pi*pc/12)
    "octave_norm",         # (octave - 4) / 3
    "log_score_dur",       # log1p(score_dur_beats)
    "log_prev_ioi",        # log1p(prev_score_ioi_beats)
    "log_next_ioi",        # log1p(next_score_ioi_beats)
    "beat_phase_sin",      # sin(2*pi*beat_in_bar)
    "beat_phase_cos",      # cos(2*pi*beat_in_bar)
    "is_downbeat",         # 1.0 if start of bar else 0.0
    "chord_size_norm",     # min(chord_size, 8) / 8
    "rel_pitch_in_chord",  # 0=bass, 0.5=inner/single, 1=melody/top
    "is_melody_top",       # 1.0 if top note in onset group
    "is_inner_voice",      # 1.0 if strictly between lowest and highest in chord
    "density_norm",        # notes per beat in +/-1 beat window / 12
    "leap_size_norm",      # |pitch - prev_same_hand_pitch| / 24
    "hand_span_norm",      # max-min pitch in same-hand simultaneous onset / 16
    "piece_progress",      # note_idx / max(N-1, 1) in [0, 1]
]

# Morsi (2024) + requested 7-class error taxonomy
ERROR_TYPES: List[str] = [
    "wrong_note",
    "wrong_octave",
    "missed_note",
    "extra_note",
    "timing_slip",
    "dynamic_slip",
    "pedal_blur",
]

# Stage 1 discrete tokenization bins per target dimension
STAGE1_BINS: Dict[str, int] = {
    "log_sec_per_beat": 32,
    "onset_dev_sec": 32,
    "log_dur_ratio": 32,
    "velocity_norm": 32,
    "pedal_level": 16,
}

# Shared semantic plotting palette (consistent across every figure in workspace)
def get_stage_palette() -> Dict[str, str]:
    """Return consistent semantic colors bound to model stages and references."""
    try:
        from qualia import colors as qc
        return {
            "human": qc.theme_gray,
            "stage1": qc.theme_blue,
            "stage2": qc.theme_orange,
            "stage3": qc.theme_green,
            "stage4": qc.theme_red,
            "stage5": qc.theme_purple,
            "ablation_no_emo": qc.theme_cyan,
            "ablation_no_text": qc.theme_pink,
            "neutral": qc.theme_brown,
        }
    except Exception:
        return {
            "human": "#555555",
            "stage1": "#1f77b4",
            "stage2": "#ff7f0e",
            "stage3": "#2ca02c",
            "stage4": "#d62728",
            "stage5": "#9467bd",
            "ablation_no_emo": "#17becf",
            "ablation_no_text": "#e377c2",
            "neutral": "#8c564b",
        }


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs() -> None:
    for d in [DATA_RAW, DATA_PROCESSED, CHECKPOINTS_DIR, HARNESS_DIR, OUTPUTS_DIR, FIGURES_DIR, REPORTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
