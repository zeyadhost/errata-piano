"""MusicXML / MIDI score parsing, performance MIDI extraction, reconstruction, and metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mido
import numpy as np
import pretty_midi

from .config import SCORE_FEAT_NAMES, TARGET_BOUNDS, TARGET_NAMES


@dataclass
class NoteEvent:
    pitch: int
    onset: float     # seconds (performance) or beats (score)
    offset: float    # seconds (performance) or beats (score)
    velocity: int = 80
    note_id: str = ""
    staff: int = 0   # 1=RH, 2=LH, 0=unknown
    beat_in_bar: float = 0.0
    is_downbeat: bool = False
    ts_num: float = 4.0


@dataclass
class PedalEvent:
    time: float
    value: int  # 0..127 (CC64)


def parse_midi_performance(midi_path: str | Path) -> Tuple[List[NoteEvent], List[PedalEvent], float]:
    """Parse performance MIDI into sorted notes (with onset/offset/velocity) and CC64 pedal events."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes: List[NoteEvent] = []
    pedals: List[PedalEvent] = []
    idx = 0
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            onset = float(max(0.0, n.start))
            offset = float(max(onset + 0.015, n.end))
            notes.append(
                NoteEvent(
                    pitch=int(np.clip(n.pitch, 21, 108)),
                    onset=onset,
                    offset=offset,
                    velocity=int(np.clip(n.velocity, 1, 127)),
                    note_id=f"n{idx}",
                )
            )
            idx += 1
        for cc in inst.control_changes:
            if cc.number == 64:
                pedals.append(PedalEvent(time=float(max(0.0, cc.time)), value=int(np.clip(cc.value, 0, 127))))
    notes.sort(key=lambda x: (round(x.onset, 5), x.pitch))
    pedals.sort(key=lambda x: x.time)
    duration = float(pm.get_end_time()) if notes else 0.0
    return notes, pedals, duration


def parse_midi_score(midi_path: str | Path) -> List[NoteEvent]:
    """Parse a score MIDI file into beat-indexed NoteEvents."""
    mid = mido.MidiFile(str(midi_path))
    tpb = float(mid.ticks_per_beat) if mid.ticks_per_beat > 0 else 480.0

    # Track time signature changes in ticks
    ts_changes: List[Tuple[int, float]] = [(0, 4.0)]
    active: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    raw_notes: List[Tuple[int, int, int, int, int]] = []  # start_tick, end_tick, pitch, vel, track

    for track_idx, track in enumerate(mid.tracks):
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.type == "time_signature":
                beats_per_bar = msg.numerator * (4.0 / max(msg.denominator, 1))
                ts_changes.append((abs_tick, float(beats_per_bar)))
            elif msg.type == "note_on" and msg.velocity > 0:
                key = (track_idx, msg.note)
                active.setdefault(key, []).append((abs_tick, msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (track_idx, msg.note)
                if active.get(key):
                    start_t, vel = active[key].pop(0)
                    end_t = max(abs_tick, start_t + int(0.05 * tpb))
                    raw_notes.append((start_t, end_t, msg.note, vel, track_idx))

    ts_changes.sort(key=lambda x: x[0])

    def bar_info(tick: int) -> Tuple[float, bool, float]:
        beats = tick / tpb
        # Find latest ts_change <= tick
        ts_num = 4.0
        ref_tick = 0
        for ct, bpb in ts_changes:
            if ct <= tick:
                ref_tick = ct
                ts_num = bpb
            else:
                break
        rel_beats = (tick - ref_tick) / tpb
        beat_in_bar = rel_beats % max(ts_num, 1.0)
        is_downbeat = beat_in_bar < 1e-3 or abs(beat_in_bar - ts_num) < 1e-3
        return float(beat_in_bar), bool(is_downbeat), float(ts_num)

    notes: List[NoteEvent] = []
    for i, (st, et, pitch, vel, trk) in enumerate(raw_notes):
        if pitch < 21 or pitch > 108:
            continue
        bib, is_db, ts_num = bar_info(st)
        notes.append(
            NoteEvent(
                pitch=int(pitch),
                onset=float(st / tpb),
                offset=float(et / tpb),
                velocity=int(vel),
                note_id=f"s{i}",
                staff=1 if trk == 1 else (2 if trk >= 2 else 0),
                beat_in_bar=bib,
                is_downbeat=is_db,
                ts_num=ts_num,
            )
        )
    notes.sort(key=lambda x: (round(x.onset, 4), x.pitch))
    return notes


def parse_musicxml_score(xml_path: str | Path) -> List[NoteEvent]:
    """Parse a MusicXML score into beat-indexed NoteEvents using partitura."""
    import partitura as pt

    score = pt.load_score(str(xml_path))
    part = pt.score.merge_parts(score.parts) if hasattr(score, "parts") else pt.score.merge_parts(score)
    try:
        part = pt.score.unfold_part_maximal(part)
    except Exception:
        pass
    na = part.note_array(include_metrical_position=True, include_staff=True)
    # Build measure start map for downbeats
    notes: List[NoteEvent] = []
    for i, row in enumerate(na):
        pitch = int(row["pitch"])
        if pitch < 21 or pitch > 108:
            continue
        onset_b = float(row["onset_beat"])
        dur_b = float(max(0.05, row["duration_beat"]))
        staff = int(row["staff"]) if "staff" in na.dtype.names else 0
        is_db = bool(row["is_downbeat"]) if "is_downbeat" in na.dtype.names else False
        rel_pos = float(row["rel_onset_div"]) if "rel_onset_div" in na.dtype.names else 0.0
        tot_div = float(row["tot_measure_div"]) if "tot_measure_div" in na.dtype.names else 1.0
        ts_num = 4.0
        bib = (rel_pos / max(tot_div, 1e-6)) * ts_num
        nid = str(row["id"]) if "id" in na.dtype.names else f"x{i}"
        notes.append(
            NoteEvent(
                pitch=pitch,
                onset=onset_b,
                offset=onset_b + dur_b,
                velocity=80,
                note_id=nid,
                staff=staff,
                beat_in_bar=bib,
                is_downbeat=is_db,
                ts_num=ts_num,
            )
        )
    notes.sort(key=lambda x: (round(x.onset, 4), x.pitch))
    return notes


def parse_score_any(path: str | Path) -> List[NoteEvent]:
    """Parse either MusicXML (.xml, .musicxml, .mxl) or MIDI (.mid, .midi) score."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in {".xml", ".musicxml", ".mxl"}:
        return parse_musicxml_score(p)
    elif ext in {".mid", ".midi"}:
        return parse_midi_score(p)
    raise ValueError(f"Unsupported score format: {ext}")


def extract_pedal_curve(pedals: List[PedalEvent], times: np.ndarray) -> np.ndarray:
    """Evaluate continuous CC64 sustain pedal level in [0, 1] at given onset timestamps."""
    if len(times) == 0:
        return np.zeros(0, dtype=np.float32)
    if not pedals:
        return np.zeros(len(times), dtype=np.float32)
    p_times = np.array([p.time for p in pedals], dtype=np.float64)
    p_vals = np.array([p.value / 127.0 for p in pedals], dtype=np.float32)
    idx = np.searchsorted(p_times, times, side="right") - 1
    out = np.where(idx >= 0, p_vals[np.clip(idx, 0, len(p_vals) - 1)], 0.0)
    return out.astype(np.float32)


def compute_score_features(notes: List[NoteEvent]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Compute (N, 18) score feature matrix + raw difficulty arrays (density, leap, hand_span)."""
    n = len(notes)
    if n == 0:
        empty = np.zeros((0, len(SCORE_FEAT_NAMES)), dtype=np.float32)
        return empty, {
            "density": np.zeros(0, dtype=np.float32),
            "leap_size": np.zeros(0, dtype=np.float32),
            "hand_span": np.zeros(0, dtype=np.float32),
            "is_inner_voice": np.zeros(0, dtype=np.float32),
            "chord_size": np.zeros(0, dtype=np.float32),
        }

    pitches = np.array([x.pitch for x in notes], dtype=np.float32)
    onsets = np.array([x.onset for x in notes], dtype=np.float64)
    offsets = np.array([x.offset for x in notes], dtype=np.float64)
    durs = np.maximum(0.05, offsets - onsets).astype(np.float32)
    bib = np.array([x.beat_in_bar for x in notes], dtype=np.float32)
    ts_num = np.array([max(x.ts_num, 1.0) for x in notes], dtype=np.float32)
    is_db = np.array([1.0 if x.is_downbeat else 0.0 for x in notes], dtype=np.float32)
    staff = np.array([x.staff for x in notes], dtype=np.int32)

    # Infer hand if staff is unknown (split at middle C = 60)
    hand = np.where(staff > 0, staff, np.where(pitches >= 60, 1, 2))

    # Group simultaneous onsets (within 0.03 beats)
    chord_size = np.ones(n, dtype=np.float32)
    rel_pitch_in_chord = np.full(n, 0.5, dtype=np.float32)
    is_melody_top = np.zeros(n, dtype=np.float32)
    is_inner_voice = np.zeros(n, dtype=np.float32)
    hand_span = np.zeros(n, dtype=np.float32)

    i = 0
    while i < n:
        j = i + 1
        while j < n and (onsets[j] - onsets[i]) <= 0.03:
            j += 1
        grp_p = pitches[i:j]
        grp_h = hand[i:j]
        k = j - i
        chord_size[i:j] = float(k)
        p_min, p_max = float(grp_p.min()), float(grp_p.max())
        if k == 1 or p_max == p_min:
            rel_pitch_in_chord[i:j] = 0.5
            is_melody_top[i:j] = 1.0
        else:
            rel_pitch_in_chord[i:j] = (grp_p - p_min) / (p_max - p_min)
            is_melody_top[i:j] = (grp_p >= p_max - 0.5).astype(np.float32)
            if k >= 3:
                is_inner_voice[i:j] = ((grp_p > p_min + 0.5) & (grp_p < p_max - 0.5)).astype(np.float32)
        # Hand span within each hand in this simultaneous group
        for h_val in (1, 2):
            mask = grp_h == h_val
            if mask.sum() >= 2:
                span = float(grp_p[mask].max() - grp_p[mask].min())
                hand_span[i:j][mask] = span
        i = j

    # Score IOIs between distinct onset clusters (prev and next)
    prev_ioi = np.zeros(n, dtype=np.float32)
    next_ioi = np.zeros(n, dtype=np.float32)
    if n > 1:
        prev_ioi[1:] = np.maximum(0.0, onsets[1:] - onsets[:-1]).astype(np.float32)
        next_ioi[:-1] = np.maximum(0.0, onsets[1:] - onsets[:-1]).astype(np.float32)

    # Local note density (notes per beat within +/- 1.0 beat window)
    left = np.searchsorted(onsets, onsets - 1.0, side="left")
    right = np.searchsorted(onsets, onsets + 1.0, side="right")
    density = ((right - left) / 2.0).astype(np.float32)

    # Leap size from previous note in same hand (distinct onset)
    leap_size = np.zeros(n, dtype=np.float32)
    last_pitch_by_hand: Dict[int, Tuple[float, float]] = {}
    for idx in range(n):
        h_val = int(hand[idx])
        if h_val in last_pitch_by_hand:
            prev_onset, prev_p = last_pitch_by_hand[h_val]
            if onsets[idx] - prev_onset > 0.03:
                leap_size[idx] = abs(float(pitches[idx]) - prev_p)
        last_pitch_by_hand[h_val] = (float(onsets[idx]), float(pitches[idx]))

    pc = pitches % 12.0
    octave = np.floor(pitches / 12.0) - 1.0
    phase = 2.0 * np.pi * (bib / ts_num)
    progress = np.linspace(0.0, 1.0, n, dtype=np.float32) if n > 1 else np.zeros(1, dtype=np.float32)

    feats = np.stack(
        [
            (pitches - 60.0) / 36.0,
            np.sin(2.0 * np.pi * pc / 12.0),
            np.cos(2.0 * np.pi * pc / 12.0),
            (octave - 4.0) / 3.0,
            np.log1p(np.clip(durs, 0.0, 32.0)),
            np.log1p(np.clip(prev_ioi, 0.0, 32.0)),
            np.log1p(np.clip(next_ioi, 0.0, 32.0)),
            np.sin(phase),
            np.cos(phase),
            is_db,
            np.minimum(chord_size, 8.0) / 8.0,
            rel_pitch_in_chord,
            is_melody_top,
            is_inner_voice,
            np.minimum(density, 24.0) / 12.0,
            np.minimum(leap_size, 36.0) / 24.0,
            np.minimum(hand_span, 24.0) / 16.0,
            progress,
        ],
        axis=1,
    ).astype(np.float32)

    diff = {
        "density": density,
        "leap_size": leap_size,
        "hand_span": hand_span,
        "is_inner_voice": is_inner_voice,
        "chord_size": chord_size,
    }
    return feats, diff


def clip_targets(targets: np.ndarray) -> np.ndarray:
    """Clip (N, 5) continuous targets to valid physical bounds."""
    out = targets.copy().astype(np.float32)
    for k, name in enumerate(TARGET_NAMES):
        lo, hi = TARGET_BOUNDS[name]
        out[:, k] = np.clip(out[:, k], lo, hi)
    return out


def targets_to_performance(
    score_notes: List[NoteEvent],
    targets: np.ndarray,
    start_time_sec: float = 0.0,
) -> Tuple[List[NoteEvent], List[PedalEvent]]:
    """Deterministically reconstruct performance NoteEvents & CC64 PedalEvents from score + (N,5) targets."""
    n = len(score_notes)
    if n == 0:
        return [], []
    tgt = clip_targets(targets)
    sec_per_beat = np.exp(tgt[:, 0])
    onset_dev = tgt[:, 1]
    dur_ratio = np.exp(tgt[:, 2])
    vel = np.clip(np.round(tgt[:, 3] * 127.0), 8, 127).astype(np.int32)
    pedal_lvl = np.clip(np.round(tgt[:, 4] * 127.0), 0, 127).astype(np.int32)

    score_onsets = np.array([x.onset for x in score_notes], dtype=np.float64)
    score_durs = np.array([max(0.05, x.offset - x.onset) for x in score_notes], dtype=np.float64)

    # Integrate local tempo along score beats to construct monotonic beat-grid time
    grid_times = np.zeros(n, dtype=np.float64)
    grid_times[0] = start_time_sec
    for i in range(1, n):
        db = max(0.0, score_onsets[i] - score_onsets[i - 1])
        avg_spb = 0.5 * (float(sec_per_beat[i - 1]) + float(sec_per_beat[i]))
        grid_times[i] = grid_times[i - 1] + db * avg_spb

    perf_onsets = np.maximum(0.0, grid_times + onset_dev)
    # Prevent large inversions across non-simultaneous score beats
    min_start = float(perf_onsets.min())
    if min_start > 0.0 and start_time_sec == 0.0:
        perf_onsets = perf_onsets - min_start

    perf_durs = np.clip(score_durs * sec_per_beat * dur_ratio, 0.03, 12.0)

    perf_notes: List[NoteEvent] = []
    for i, sn in enumerate(score_notes):
        on = float(perf_onsets[i])
        off = float(on + perf_durs[i])
        perf_notes.append(
            NoteEvent(
                pitch=int(sn.pitch),
                onset=on,
                offset=off,
                velocity=int(vel[i]),
                note_id=sn.note_id,
                staff=sn.staff,
            )
        )

    # Reconstruct CC64 sustain pedal trajectory sampled at distinct onset times (de-duplicated)
    pedal_events: List[PedalEvent] = []
    last_val = -1
    order = np.argsort(perf_onsets)
    for idx in order:
        t = float(perf_onsets[idx])
        v = int(pedal_lvl[idx])
        # Emit event when value changes meaningfully (or at start)
        if last_val < 0 or abs(v - last_val) >= 4:
            pedal_events.append(PedalEvent(time=t, value=v))
            last_val = v
    if perf_notes:
        end_t = max(x.offset for x in perf_notes) + 0.1
        pedal_events.append(PedalEvent(time=float(end_t), value=0))

    perf_notes.sort(key=lambda x: (round(x.onset, 5), x.pitch))
    return perf_notes, pedal_events


def write_performance_midi(
    notes: List[NoteEvent],
    pedals: List[PedalEvent],
    out_path: str | Path,
) -> Path:
    """Write performance NoteEvents and CC64 PedalEvents to a standard Type-1 MIDI file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    piano = pretty_midi.Instrument(program=0, name="Acoustic Grand Piano")
    for n in notes:
        start = float(max(0.0, n.onset))
        end = float(max(start + 0.02, n.offset))
        piano.notes.append(
            pretty_midi.Note(
                velocity=int(np.clip(n.velocity, 1, 127)),
                pitch=int(np.clip(n.pitch, 21, 108)),
                start=start,
                end=end,
            )
        )
    for p in pedals:
        piano.control_changes.append(
            pretty_midi.ControlChange(
                number=64,
                value=int(np.clip(p.value, 0, 127)),
                time=float(max(0.0, p.time)),
            )
        )
    pm.instruments.append(piano)
    pm.write(str(out_path))
    return out_path


def js_divergence_hist(
    p_samples: np.ndarray,
    q_samples: np.ndarray,
    bins: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Compute base-2 Jensen-Shannon divergence (bounded in [0, 1]) between two 1D sample arrays."""
    p_samples = np.asarray(p_samples, dtype=np.float64)
    q_samples = np.asarray(q_samples, dtype=np.float64)
    p_samples = p_samples[np.isfinite(p_samples)]
    q_samples = q_samples[np.isfinite(q_samples)]
    if len(p_samples) == 0 or len(q_samples) == 0:
        return 1.0
    ph, _ = np.histogram(p_samples, bins=bins)
    qh, _ = np.histogram(q_samples, bins=bins)
    p = (ph.astype(np.float64) + eps)
    q = (qh.astype(np.float64) + eps)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    js = 0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m))
    return float(np.clip(js, 0.0, 1.0))


def compute_note_f1(
    pred_notes: List[NoteEvent],
    ref_notes: List[NoteEvent],
    onset_tol_sec: float = 0.10,
    align_time_affine: bool = True,
) -> Dict[str, float]:
    """Compute pitch+onset Note F1 between predicted and reference performance note streams.

    When `align_time_affine=True`, linearly maps global duration (shift+scale) if evaluating
    overall score-to-performance alignment without global tempo-drift double-penalization;
    also returns raw unaligned exact-time F1 and pitch-sequence F1 for full transparency.
    """
    if len(pred_notes) == 0 or len(ref_notes) == 0:
        return {
            "note_f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "raw_note_f1": 0.0,
            "pitch_bag_f1": 0.0,
        }

    def greedy_match(p_on: np.ndarray, p_pit: np.ndarray, r_on: np.ndarray, r_pit: np.ndarray, tol: float) -> Tuple[float, float, float]:
        # Match by pitch bucket with two-pointer greedy matching (optimal for 1D interval matching)
        matched = 0
        for pitch in np.unique(r_pit):
            pi = np.sort(p_on[p_pit == pitch])
            ri = np.sort(r_on[r_pit == pitch])
            a = b = 0
            while a < len(pi) and b < len(ri):
                diff = pi[a] - ri[b]
                if abs(diff) <= tol:
                    matched += 1
                    a += 1
                    b += 1
                elif diff < -tol:
                    a += 1
                else:
                    b += 1
        prec = matched / max(len(p_on), 1)
        rec = matched / max(len(r_on), 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return float(f1), float(prec), float(rec)

    p_on = np.array([n.onset for n in pred_notes], dtype=np.float64)
    p_pit = np.array([n.pitch for n in pred_notes], dtype=np.int32)
    r_on = np.array([n.onset for n in ref_notes], dtype=np.float64)
    r_pit = np.array([n.pitch for n in ref_notes], dtype=np.int32)

    raw_f1, _, _ = greedy_match(p_on, p_pit, r_on, r_pit, onset_tol_sec)

    # Pitch multiset F1 (score pitch fidelity independent of tempo drift)
    p_counts = np.bincount(p_pit, minlength=128)
    r_counts = np.bincount(r_pit, minlength=128)
    overlap = int(np.minimum(p_counts, r_counts).sum())
    pb_prec = overlap / max(len(p_pit), 1)
    pb_rec = overlap / max(len(r_pit), 1)
    pb_f1 = (2 * pb_prec * pb_rec / (pb_prec + pb_rec)) if (pb_prec + pb_rec) > 0 else 0.0

    if align_time_affine and len(p_on) >= 2 and len(r_on) >= 2:
        p_span = max(float(p_on[-1] - p_on[0]), 1e-3)
        r_span = max(float(r_on[-1] - r_on[0]), 1e-3)
        p_on_aligned = (p_on - p_on[0]) * (r_span / p_span) + r_on[0]
        f1, prec, rec = greedy_match(p_on_aligned, p_pit, r_on, r_pit, onset_tol_sec)
    else:
        f1, prec, rec = raw_f1, pb_prec, pb_rec

    return {
        "note_f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "raw_note_f1": float(raw_f1),
        "pitch_bag_f1": float(pb_f1),
    }


def extract_performance_distributions(
    notes: List[NoteEvent],
    pedals: List[PedalEvent],
) -> Dict[str, np.ndarray]:
    """Extract velocity, note duration, IOI (non-zero chord-grouped), and pedal sample arrays."""
    if not notes:
        return {
            "velocity": np.zeros(0),
            "duration": np.zeros(0),
            "ioi": np.zeros(0),
            "pedal": np.zeros(0),
        }
    vel = np.array([n.velocity for n in notes], dtype=np.float64)
    dur = np.array([max(0.01, n.offset - n.onset) for n in notes], dtype=np.float64)
    onsets = np.sort(np.array([n.onset for n in notes], dtype=np.float64))
    raw_ioi = np.diff(onsets)
    # Include both chord asynchrony (<30ms) and inter-onset intervals up to 4s
    ioi = np.clip(raw_ioi, 0.0, 4.0) if len(raw_ioi) > 0 else np.zeros(1)
    # Sample pedal uniformly at 10 Hz across piece duration
    t_end = max(float(max(n.offset for n in notes)), 0.5)
    grid = np.linspace(0.0, t_end, max(10, min(5000, int(t_end * 10))))
    ped = extract_pedal_curve(pedals, grid) * 127.0
    return {
        "velocity": vel,
        "duration": np.clip(dur, 0.0, 6.0),
        "ioi": ioi,
        "pedal": ped,
    }


def histogram_intersection_area(
    p_samples: np.ndarray,
    q_samples: np.ndarray,
    bins: np.ndarray,
) -> float:
    """Compute histogram intersection area (overlap in [0, 1], 1 = identical distributions)."""
    p_samples = np.asarray(p_samples, dtype=np.float64)
    q_samples = np.asarray(q_samples, dtype=np.float64)
    p_samples = p_samples[np.isfinite(p_samples)]
    q_samples = q_samples[np.isfinite(q_samples)]
    if len(p_samples) == 0 or len(q_samples) == 0:
        return 0.0
    ph, _ = np.histogram(p_samples, bins=bins)
    qh, _ = np.histogram(q_samples, bins=bins)
    p = ph.astype(np.float64) / max(float(ph.sum()), 1.0)
    q = qh.astype(np.float64) / max(float(qh.sum()), 1.0)
    return float(np.clip(np.sum(np.minimum(p, q)), 0.0, 1.0))


def compute_expressive_jsds(
    pred_notes: List[NoteEvent],
    pred_pedals: List[PedalEvent],
    ref_notes: List[NoteEvent],
    ref_pedals: List[PedalEvent],
) -> Dict[str, float]:
    """Compute JS divergence (bits, in [0, 1]) AND 20-bin histogram intersection area (in [0, 1])
    for velocity, duration, IOI, and sustain pedal."""
    pd = extract_performance_distributions(pred_notes, pred_pedals)
    rd = extract_performance_distributions(ref_notes, ref_pedals)

    # 20-bin grids for consistent JSD and Intersection Area (IA) across all 4 expressive dimensions
    vel_bins = np.linspace(0.0, 128.0, 21)
    dur_bins = np.concatenate([[0.0], np.geomspace(0.02, 6.0, 20)])
    ioi_bins = np.concatenate([[0.0], np.geomspace(0.005, 4.0, 20)])
    ped_bins = np.linspace(0.0, 128.0, 21)

    return {
        "jsd_velocity": js_divergence_hist(pd["velocity"], rd["velocity"], vel_bins),
        "jsd_duration": js_divergence_hist(pd["duration"], rd["duration"], dur_bins),
        "jsd_ioi": js_divergence_hist(pd["ioi"], rd["ioi"], ioi_bins),
        "jsd_pedal": js_divergence_hist(pd["pedal"], rd["pedal"], ped_bins),
        "ia_velocity": histogram_intersection_area(pd["velocity"], rd["velocity"], vel_bins),
        "ia_duration": histogram_intersection_area(pd["duration"], rd["duration"], dur_bins),
        "ia_ioi": histogram_intersection_area(pd["ioi"], rd["ioi"], ioi_bins),
        "ia_pedal": histogram_intersection_area(pd["pedal"], rd["pedal"], ped_bins),
    }


def compute_score_anchored_timing_metrics(
    score_onsets_beat: np.ndarray,
    pitches: np.ndarray,
    pred_onsets_sec: np.ndarray,
    ref_onsets_sec: np.ndarray,
    bar_beats: float = 4.0,
) -> Dict[str, float]:
    """Compute beat-unit timing error (median & p90) and same-hand successive IOI beat deviation.

    Within each measure (bar_beats), anchors onset time to the bar's first note and normalizes
    by a smooth 4-bar local tempo estimate (sec/beat) so global tempo changes cancel while
    intra-bar rubato, asynchrony, and rhythmic character survive in beat units.
    """
    n = len(score_onsets_beat)
    if n < 8:
        return {
            "beat_err_median": 0.0,
            "beat_err_p90": 0.0,
            "same_hand_ioi_err_median_beats": 0.0,
            "same_hand_ioi_err_mean_beats": 0.0,
            "onset_err_ms_local": 0.0,
        }

    sb = np.asarray(score_onsets_beat, dtype=np.float64)
    pt = np.asarray(pred_onsets_sec, dtype=np.float64)
    rt = np.asarray(ref_onsets_sec, dtype=np.float64)
    pit = np.asarray(pitches, dtype=np.int32)

    def to_bar_beat_positions(times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Group simultaneous score onsets to build clean beat -> time anchors
        ub, ut = [], []
        i = 0
        while i < n:
            j = i + 1
            while j < n and (sb[j] - sb[i]) <= 0.03:
                j += 1
            ub.append(float(np.mean(sb[i:j])))
            ut.append(float(np.median(times[i:j])))
            i = j
        ub_a = np.array(ub, dtype=np.float64)
        ut_a = np.array(ut, dtype=np.float64)

        # Smooth ~8-beat local tempo estimate (sec per beat)
        spb_anchors = np.full(len(ub_a), 0.55, dtype=np.float64)
        for k in range(len(ub_a)):
            lo = np.searchsorted(ub_a, ub_a[k] - 4.0, side="left")
            hi = min(len(ub_a) - 1, np.searchsorted(ub_a, ub_a[k] + 4.0, side="right") - 1)
            db = ub_a[hi] - ub_a[lo]
            dt = ut_a[hi] - ut_a[lo]
            if db >= 0.5 and dt > 0.02:
                spb_anchors[k] = np.clip(dt / db, 0.16, 3.2)
            elif len(ub_a) >= 2 and (ub_a[-1] - ub_a[0]) > 0.5:
                spb_anchors[k] = np.clip((ut_a[-1] - ut_a[0]) / (ub_a[-1] - ub_a[0]), 0.16, 3.2)

        spb_note = np.interp(sb, ub_a, spb_anchors)

        # Bar-anchored beat positions within each 4-beat measure
        bars = np.floor((sb - sb[0]) / bar_beats).astype(np.int64)
        beat_pos = np.zeros(n, dtype=np.float64)
        for b_id in np.unique(bars):
            idx = np.where(bars == b_id)[0]
            anchor_t = float(np.median(times[idx[sb[idx] <= sb[idx[0]] + 0.03]]))
            anchor_b = float(sb[idx[0]])
            local_spb = float(np.median(spb_note[idx]))
            beat_pos[idx] = (sb[idx] - anchor_b) + ((times[idx] - anchor_t) / max(local_spb, 0.1) - (sb[idx] - anchor_b))
            # Simplifies cleanly to (times[idx] - anchor_t) / local_spb (relative beat offset from bar start!)
            beat_pos[idx] = (times[idx] - anchor_t) / max(local_spb, 0.1)
        return beat_pos, spb_note

    pred_bpos, pred_spb = to_bar_beat_positions(pt)
    ref_bpos, ref_spb = to_bar_beat_positions(rt)

    # Bar-relative beat deviation between predicted and reference performance
    beat_diffs = np.abs(pred_bpos - ref_bpos)
    # Clip extreme alignment glitches only above 4 beats (1 full bar) for stability? No — report true unclipped percentiles!
    beat_err_med = float(np.median(beat_diffs))
    beat_err_p90 = float(np.percentile(beat_diffs, 90))
    onset_err_ms_local = float(np.median(beat_diffs * ref_spb) * 1000.0)

    # Same-hand successive IOI deviation (in beat units)
    ioi_diffs: List[float] = []
    hands = np.where(pit >= 60, 1, 2)
    for h_val in (1, 2):
        h_idx = np.where(hands == h_val)[0]
        if len(h_idx) < 3:
            continue
        # Collapse simultaneous chord notes in same hand to one onset per score beat
        grp_b, grp_pt, grp_rt, grp_pspb, grp_rspb = [], [], [], [], []
        i = 0
        while i < len(h_idx):
            j = i + 1
            while j < len(h_idx) and (sb[h_idx[j]] - sb[h_idx[i]]) <= 0.03:
                j += 1
            sl = h_idx[i:j]
            grp_b.append(float(np.mean(sb[sl])))
            grp_pt.append(float(np.median(pt[sl])))
            grp_rt.append(float(np.median(rt[sl])))
            grp_pspb.append(float(np.median(pred_spb[sl])))
            grp_rspb.append(float(np.median(ref_spb[sl])))
            i = j
        if len(grp_b) < 2:
            continue
        for k in range(len(grp_b) - 1):
            score_db = grp_b[k + 1] - grp_b[k]
            if score_db <= 0.03 or score_db > 8.0:
                continue
            pred_ioi_b = (grp_pt[k + 1] - grp_pt[k]) / max(0.5 * (grp_pspb[k] + grp_pspb[k + 1]), 0.1)
            ref_ioi_b = (grp_rt[k + 1] - grp_rt[k]) / max(0.5 * (grp_rspb[k] + grp_rspb[k + 1]), 0.1)
            ioi_diffs.append(abs(pred_ioi_b - ref_ioi_b))

    if ioi_diffs:
        ioi_arr = np.array(ioi_diffs, dtype=np.float64)
        ioi_med = float(np.median(ioi_arr))
        ioi_mean = float(np.mean(ioi_arr))
    else:
        ioi_med = 0.0
        ioi_mean = 0.0

    return {
        "beat_err_median": beat_err_med,
        "beat_err_p90": beat_err_p90,
        "same_hand_ioi_err_median_beats": ioi_med,
        "same_hand_ioi_err_mean_beats": ioi_mean,
        "onset_err_ms_local": onset_err_ms_local,
    }
