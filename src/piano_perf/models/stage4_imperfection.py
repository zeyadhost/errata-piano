"""Stage 4 Imperfection: Separate unminimized stochastic error channel (Morsi 2024 taxonomy).

CRITICAL DESIGN CONSTRAINT:
  This channel is strictly separate from the neural training loss and NEVER minimized.
  It models human-rate performance errors conditioned on local passage difficulty
  (note density, leap size, hand span) and includes error-chaining & recovery dynamics
  (pre/during/post error risk & re-orientation per Morsi et al., SMC 2024).

Implemented 7-class error taxonomy:
  1. wrong_note   : pitch substitution (±1 or ±2 semitones, harmonic/accidental slip)
  2. wrong_octave : ±12 semitone pitch displacement (hand register slip on wide leaps)
  3. missed_note  : omitted note (preferentially inner voices / fast chords)
  4. extra_note   : concurrent mistouch (±1..2 semitones, reduced velocity per Morsi 2024)
  5. timing_slip  : onset hesitation / dragging note / brief time interruption + recovery
  6. dynamic_slip : ghost note (weak velocity) or unintended accent spike
  7. pedal_blur   : delayed CC64 sustain release causing harmonic overlap across chord change
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import ERROR_TYPES
from ..midi_io import NoteEvent, PedalEvent


@dataclass
class MistakeEvent:
    note_index: int
    time_sec: float
    error_type: str
    pitch_orig: int
    pitch_new: Optional[int]
    difficulty_score: float
    recovery_notes: int
    recovery_sec: float
    detail: str


@dataclass
class ImperfectionParams:
    """Calibrated parameters for the difficulty-conditioned stochastic error channel."""
    base_rate_per_note: float = 0.018          # calibrated on ASAP train alignments
    density_weight: float = 0.55
    leap_weight: float = 0.45
    hand_span_weight: float = 0.40
    inner_voice_boost: float = 0.35
    chain_prob: float = 0.22                   # error-chaining probability (Morsi 2024 Fig. 2)
    recovery_decay: float = 0.48               # geometric decay per note back to clean tracking
    type_priors: Optional[Dict[str, float]] = None
    timing_slip_mean_sec: float = 0.095
    timing_slip_std_sec: float = 0.045
    dynamic_ghost_scale: float = 0.42
    dynamic_accent_scale: float = 1.38
    pedal_blur_extra_sec: float = 0.42
    extra_note_vel_scale: float = 0.62         # Morsi 2024 Sec 2.1.3: insertions played softer

    def __post_init__(self) -> None:
        if self.type_priors is None:
            # Default empirical prior before train-set calibration (sums to 1.0)
            self.type_priors = {
                "missed_note": 0.30,
                "extra_note": 0.22,
                "wrong_note": 0.14,
                "timing_slip": 0.13,
                "dynamic_slip": 0.10,
                "pedal_blur": 0.07,
                "wrong_octave": 0.04,
            }


class StochasticImperfectionChannel:
    """Unminimized stochastic error injector conditioned on difficulty (density, leap, hand span)."""

    def __init__(self, params: Optional[ImperfectionParams] = None) -> None:
        self.params = params or ImperfectionParams()

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(asdict(self.params), f, indent=2)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "StochasticImperfectionChannel":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(ImperfectionParams(**d))

    def difficulty_hazard(
        self,
        density: np.ndarray,
        leap_size: np.ndarray,
        hand_span: np.ndarray,
        is_inner_voice: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-note difficulty score and instantaneous error probability p_i."""
        p = self.params
        # Standardize difficulty cues to roughly [0, 3]
        d_norm = np.clip(density / 6.0, 0.0, 3.0)
        l_norm = np.clip(leap_size / 12.0, 0.0, 3.0)
        h_norm = np.clip(hand_span / 10.0, 0.0, 3.0)
        diff_score = (
            p.density_weight * d_norm
            + p.leap_weight * l_norm
            + p.hand_span_weight * h_norm
            + p.inner_voice_boost * is_inner_voice
        )
        # Normalize multiplier so average note stays near base_rate_per_note while hard passages spike
        mult = np.exp(0.65 * (diff_score - float(np.mean(diff_score))))
        prob = np.clip(p.base_rate_per_note * mult, 0.0005, 0.25)
        return diff_score.astype(np.float32), prob.astype(np.float32)

    def _type_weights_for_note(
        self,
        density_i: float,
        leap_i: float,
        span_i: float,
        is_inner_i: float,
        pedal_i: float,
    ) -> np.ndarray:
        """Modulate 7-class Morsi error probabilities by local musical context."""
        priors = self.params.type_priors or {}
        w = np.array([priors.get(t, 1.0 / len(ERROR_TYPES)) for t in ERROR_TYPES], dtype=np.float64)
        # Context modulation grounded in Morsi 2024 & Repp 1996:
        # 0:wrong_note, 1:wrong_octave, 2:missed_note, 3:extra_note, 4:timing_slip, 5:dynamic_slip, 6:pedal_blur
        if leap_i >= 9.0:
            w[1] *= 3.0  # wide leaps increase wrong_octave slips
            w[0] *= 1.5  # and wrong_note target misses
        if is_inner_i > 0.5:
            w[2] *= 2.0  # inner voices omitted more frequently (Repp 1996)
        if density_i >= 6.0:
            w[3] *= 1.6  # mistouches in fast runs/scales
            w[4] *= 1.5  # timing slips in rapid passages
        if span_i >= 8.0:
            w[3] *= 1.5  # large hand spans cause adjacent-key mistouches
            w[5] *= 1.4  # 5th-finger ghost notes on wide stretches
        if pedal_i > 0.35:
            w[6] *= 1.8  # pedal blur occurs when sustain pedal is active
        else:
            w[6] *= 0.25
        w = np.maximum(w, 1e-6)
        w /= w.sum()
        return w

    def apply(
        self,
        notes: List[NoteEvent],
        pedals: List[PedalEvent],
        difficulty: Dict[str, np.ndarray],
        seed: int = 42,
        rate_scale: float = 1.0,
    ) -> Tuple[List[NoteEvent], List[PedalEvent], List[MistakeEvent]]:
        """Apply difficulty-conditioned stochastic mistakes + recovery to a clean rendered performance."""
        rng = np.random.default_rng(seed)
        n = len(notes)
        if n == 0:
            return [], list(pedals), []

        density = difficulty["density"]
        leap_size = difficulty["leap_size"]
        hand_span = difficulty["hand_span"]
        is_inner = difficulty["is_inner_voice"]

        # Estimate pedal level at each note onset
        onsets = np.array([x.onset for x in notes], dtype=np.float64)
        if pedals:
            pt = np.array([x.time for x in pedals], dtype=np.float64)
            pv = np.array([x.value / 127.0 for x in pedals], dtype=np.float32)
            idx = np.clip(np.searchsorted(pt, onsets, side="right") - 1, 0, len(pv) - 1)
            ped_at_note = np.where(onsets >= pt[0], pv[idx], 0.0)
        else:
            ped_at_note = np.zeros(n, dtype=np.float32)

        diff_score, base_prob = self.difficulty_hazard(density, leap_size, hand_span, is_inner)
        base_prob = np.clip(base_prob * rate_scale, 0.0, 0.40)

        out_notes: List[NoteEvent] = []
        out_pedals: List[PedalEvent] = [PedalEvent(time=p.time, value=p.value) for p in pedals]
        mistakes: List[MistakeEvent] = []

        cum_time_shift = 0.0
        recovery_remaining = 0
        recovery_jitter_sec = 0.0
        recovery_vel_damp = 1.0

        for i, note in enumerate(notes):
            # Exponential recovery decay back toward clean flow after a mistake
            if recovery_remaining > 0:
                jitter = float(rng.normal(0.0, recovery_jitter_sec))
                vel_scale = recovery_vel_damp
                recovery_jitter_sec *= self.params.recovery_decay
                recovery_vel_damp = 1.0 - (1.0 - recovery_vel_damp) * self.params.recovery_decay
                recovery_remaining -= 1
                p_err = min(0.35, float(base_prob[i]) + self.params.chain_prob * (recovery_remaining + 1) / 4.0)
            else:
                jitter = 0.0
                vel_scale = 1.0
                p_err = float(base_prob[i])

            cur_on = max(0.0, note.onset + cum_time_shift + jitter)
            cur_dur = max(0.03, note.offset - note.onset)
            cur_vel = int(np.clip(round(note.velocity * vel_scale), 8, 127))

            if rng.random() >= p_err:
                out_notes.append(
                    NoteEvent(
                        pitch=note.pitch,
                        onset=cur_on,
                        offset=cur_on + cur_dur,
                        velocity=cur_vel,
                        note_id=note.note_id,
                        staff=note.staff,
                    )
                )
                continue

            # Sample error type conditioned on local musical context
            tw = self._type_weights_for_note(
                float(density[i]), float(leap_size[i]), float(hand_span[i]),
                float(is_inner[i]), float(ped_at_note[i]),
            )
            err_type = str(rng.choice(ERROR_TYPES, p=tw))

            # Sample recovery horizon (1 to 4 notes ~ 0.2s to 1.8s depending on local tempo)
            rec_notes = int(rng.integers(1, 5))
            next_idx = min(n - 1, i + rec_notes)
            rec_sec = float(max(0.08, notes[next_idx].onset - note.onset))

            if err_type == "missed_note":
                # Delete note; mild risk-management recovery on next notes
                recovery_remaining = max(recovery_remaining, rec_notes)
                recovery_jitter_sec = 0.018
                recovery_vel_damp = 0.90
                mistakes.append(
                    MistakeEvent(i, cur_on, err_type, note.pitch, None, float(diff_score[i]), rec_notes, rec_sec, "Omitted score note")
                )
                continue

            elif err_type == "wrong_note":
                delta = int(rng.choice([-2, -1, 1, 2], p=[0.18, 0.32, 0.32, 0.18]))
                new_pitch = int(np.clip(note.pitch + delta, 21, 108))
                out_notes.append(NoteEvent(new_pitch, cur_on, cur_on + cur_dur, cur_vel, note.note_id, note.staff))
                recovery_remaining = max(recovery_remaining, rec_notes)
                recovery_jitter_sec = 0.032
                recovery_vel_damp = 0.86
                mistakes.append(
                    MistakeEvent(i, cur_on, err_type, note.pitch, new_pitch, float(diff_score[i]), rec_notes, rec_sec, f"Pitch substituted by {delta:+d} st")
                )

            elif err_type == "wrong_octave":
                delta = 12 if (note.pitch < 60 or (note.pitch <= 96 and rng.random() < 0.5)) else -12
                new_pitch = int(np.clip(note.pitch + delta, 21, 108))
                out_notes.append(NoteEvent(new_pitch, cur_on, cur_on + cur_dur, cur_vel, note.note_id, note.staff))
                recovery_remaining = max(recovery_remaining, rec_notes + 1)
                recovery_jitter_sec = 0.040
                recovery_vel_damp = 0.84
                mistakes.append(
                    MistakeEvent(i, cur_on, err_type, note.pitch, new_pitch, float(diff_score[i]), rec_notes + 1, rec_sec, f"Octave displacement {delta:+d} st")
                )

            elif err_type == "extra_note":
                # Keep original note + add adjacent mistouch note played softer (Morsi 2024)
                out_notes.append(NoteEvent(note.pitch, cur_on, cur_on + cur_dur, cur_vel, note.note_id, note.staff))
                delta = int(rng.choice([-2, -1, 1, 2], p=[0.15, 0.35, 0.35, 0.15]))
                mistouch_pitch = int(np.clip(note.pitch + delta, 21, 108))
                mt_on = max(0.0, cur_on + float(rng.normal(0.008, 0.015)))
                mt_dur = max(0.03, cur_dur * float(rng.uniform(0.35, 0.85)))
                mt_vel = int(np.clip(round(cur_vel * self.params.extra_note_vel_scale * rng.uniform(0.8, 1.15)), 10, 110))
                out_notes.append(NoteEvent(mistouch_pitch, mt_on, mt_on + mt_dur, mt_vel, f"{note.note_id}_extra", note.staff))
                recovery_remaining = max(recovery_remaining, rec_notes)
                recovery_jitter_sec = 0.022
                recovery_vel_damp = 0.92
                mistakes.append(
                    MistakeEvent(i, mt_on, err_type, note.pitch, mistouch_pitch, float(diff_score[i]), rec_notes, rec_sec, f"Adjacent mistouch {delta:+d} st (vel={mt_vel})")
                )

            elif err_type == "timing_slip":
                # Hesitation / dragging note / brief anticipation; hesitation shifts subsequent notes briefly
                if rng.random() < 0.75:
                    slip = float(np.clip(rng.normal(self.params.timing_slip_mean_sec, self.params.timing_slip_std_sec), 0.04, 0.35))
                    cur_on += slip
                    # Partial persistent shift (re-orientation gap) while player catches up over recovery notes
                    cum_time_shift += 0.45 * slip
                    detail = f"Timing hesitation +{slip*1000:.0f} ms"
                else:
                    slip = -float(np.clip(rng.normal(0.065, 0.025), 0.03, 0.16))
                    cur_on = max(0.0, cur_on + slip)
                    detail = f"Premature anticipation {slip*1000:.0f} ms"
                out_notes.append(NoteEvent(note.pitch, cur_on, cur_on + cur_dur, cur_vel, note.note_id, note.staff))
                recovery_remaining = max(recovery_remaining, rec_notes)
                recovery_jitter_sec = 0.028
                recovery_vel_damp = 0.92
                mistakes.append(
                    MistakeEvent(i, cur_on, err_type, note.pitch, note.pitch, float(diff_score[i]), rec_notes, rec_sec + abs(slip), detail)
                )

            elif err_type == "dynamic_slip":
                if rng.random() < 0.65:
                    # Ghost note (Morsi 2024: overly light stroke)
                    new_vel = int(np.clip(round(cur_vel * self.params.dynamic_ghost_scale), 8, 42))
                    detail = f"Ghost note velocity drop ({cur_vel}->{new_vel})"
                else:
                    # Unintended harsh accent
                    new_vel = int(np.clip(round(cur_vel * self.params.dynamic_accent_scale), 85, 127))
                    detail = f"Unintended accent spike ({cur_vel}->{new_vel})"
                out_notes.append(NoteEvent(note.pitch, cur_on, cur_on + cur_dur, new_vel, note.note_id, note.staff))
                recovery_remaining = max(recovery_remaining, max(1, rec_notes - 1))
                recovery_jitter_sec = 0.015
                recovery_vel_damp = 0.93
                mistakes.append(
                    MistakeEvent(i, cur_on, err_type, note.pitch, note.pitch, float(diff_score[i]), max(1, rec_notes - 1), rec_sec, detail)
                )

            elif err_type == "pedal_blur":
                # Keep note, delay sustain pedal release over upcoming harmony change
                out_notes.append(NoteEvent(note.pitch, cur_on, cur_on + cur_dur, cur_vel, note.note_id, note.staff))
                blur_end = cur_on + float(rng.uniform(0.28, 0.70))
                out_pedals.append(PedalEvent(time=cur_on, value=int(rng.integers(96, 127))))
                out_pedals.append(PedalEvent(time=blur_end, value=0))
                recovery_remaining = max(recovery_remaining, 1)
                recovery_jitter_sec = 0.010
                recovery_vel_damp = 0.97
                mistakes.append(
                    MistakeEvent(i, cur_on, err_type, note.pitch, note.pitch, float(diff_score[i]), 1, blur_end - cur_on, f"Delayed pedal release +{blur_end-cur_on:.2f}s")
                )

        out_notes.sort(key=lambda x: (round(x.onset, 5), x.pitch))
        out_pedals.sort(key=lambda x: x.time)
        return out_notes, out_pedals, mistakes
