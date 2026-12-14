"""Automated structural & scientific invariant tests for the symbolic piano pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from piano_perf.config import ERROR_TYPES, SPLIT_FILE
from piano_perf.datasets import canonicalize_asap_piece
from piano_perf.midi_io import NoteEvent, PedalEvent, compute_score_features
from piano_perf.models.calibration import calibrate, emitted_depths, rank_velocity
from piano_perf.models.stage2_cfm import Stage2CFMModel
from piano_perf.models.stage4_imperfection import StochasticImperfectionChannel
from piano_perf.models.stage5_lora import inject_lora


def test_rank_velocity_preserves_sample_and_breaks_ties_stably() -> None:
    sample = np.array([.9, .1, .4, .7], dtype=np.float32)
    ode = np.array([.4, .4, .9, .1], dtype=np.float32)
    pred = rank_velocity(sample, ode, mix=1., spread=1., bias=0)
    np.testing.assert_array_equal(pred, sample[[2, 3, 0, 1]])


def test_depth_remap_preserves_filtered_switches_in_performance_order() -> None:
    # Near-threshold changes smaller than four counts must remain suppressed.
    levels = np.array([31, 33, 29, 35, 61, 64, 67, 63, 60, 31, 34, 0])
    base = np.zeros((len(levels), 5), dtype=np.float32)
    base[:, 4] = levels / 127
    beats = np.repeat(np.arange(len(levels) // 2), 2)
    base[::2, 1] = .02
    order = np.argsort(beats + base[:, 1])
    config = {"velocity": {"mix": 1., "spread": 1., "bias": 0}, "pedal": {"low": 6., "high": None}}
    pred = calibrate(base, base, beats, None, None, config)
    before = emitted_depths(base[:, 4], order)
    after = emitted_depths(pred[:, 4], order)
    np.testing.assert_array_equal(before[before >= 32], after[before >= 32])
    assert np.any(before != after)
    for threshold in (32, 64):
        np.testing.assert_array_equal(before >= threshold, after >= threshold)


def test_frozen_split_zero_leakage() -> None:
    obj = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    tr = set(obj["pieces"]["train"])
    va = set(obj["pieces"]["val"])
    te = set(obj["pieces"]["test"])
    assert len(tr & va) == 0
    assert len(tr & te) == 0
    assert len(va & te) == 0
    assert len(te) >= 20
    # Verify repeat canonicalization collapses variants to same key
    assert canonicalize_asap_piece("Beethoven", "Beethoven/Piano_Sonatas/17-1") == canonicalize_asap_piece(
        "Beethoven", "Beethoven/Piano_Sonatas/17-1_no_repeat"
    )
    # If scaled >=8k audit exists, verify gate and zero test leakage across merged corpora
    scaled = ROOT / "data" / "processed" / "scaled_dataset_audit.json"
    if scaled.exists():
        sa = json.loads(scaled.read_text(encoding="utf-8"))
        assert sa["train_pool"]["passes_8k_gate"] is True
        assert sa["train_pool"]["total_train_performances"] >= 8000
        assert sa["train_pool"]["maestro_excluded_test_overlap"] > 0
        assert sa["train_pool"]["pianocore_excluded_test_overlap"] > 0


def test_stage4_unminimized_and_all_7_morsi_types() -> None:
    ch = StochasticImperfectionChannel()
    # Channel holds no torch.nn.Parameters and cannot be minimized by any optimizer
    assert not isinstance(ch, torch.nn.Module)
    notes = [NoteEvent(pitch=60 + (i % 12), onset=i * 0.15, offset=i * 0.15 + 0.14, velocity=75, note_id=f"n{i}") for i in range(1200)]
    pedals = [PedalEvent(time=i * 0.6, value=110 if i % 2 == 0 else 0) for i in range(300)]
    _, diff = compute_score_features(notes)
    # Increase leaps & hand spans synthetically to exercise every branch
    diff["leap_size"][::3] = 15.0
    diff["hand_span"][::3] = 11.0
    diff["is_inner_voice"][::3] = 1.0
    m_notes, m_peds, events = ch.apply(notes, pedals, diff, seed=7, rate_scale=4.5)
    seen = {e.error_type for e in events}
    assert set(ERROR_TYPES).issubset(seen), f"Missing error types: {set(ERROR_TYPES) - seen}"
    assert len(m_notes) > 0 and len(m_peds) > 0


def test_lora_freezes_base_weights() -> None:
    m = Stage2CFMModel(d_model=64, nhead=4, num_layers=2, dim_ff=128)
    trainable, total = inject_lora(m, r=4, alpha=8.0)
    assert 0 < trainable < total
    for name, p in m.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            assert p.requires_grad
        else:
            assert not p.requires_grad
