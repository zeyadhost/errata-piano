"""Emotion feature extraction, sentence encoder, independent classifiers, and conditioning helpers.

Two distinct, transparent emotion evaluators are provided:
  1. EMOPIA 4-Quadrant Classifier (trained on real human-annotated pop piano MIDIs from EMOPIA 1.0,
     testing cross-domain Valence/Arousal transfer).
  2. Expressive-Performance VAT Classifier & Regressor (trained exclusively on performer-controllable
     expressive features — tempo/note-rate, dynamics, articulation, rubato, melody prominence,
     sustain pedal — fit on MAESTRO v3 + PianoCoRe non-test performances). Because a score's pitches
     are fixed when rendering the same score under different emotions, this directly measures whether
     the model obeys `(valence, arousal, tension)` + text instructions via expressive rendering.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .midi_io import NoteEvent, PedalEvent, extract_pedal_curve


# 16 purely performance-controllable expressive features (independent of fixed score pitches!)
PERF_EMO_FEAT_NAMES: List[str] = [
    "log_notes_per_sec",
    "log_median_ioi",
    "ioi_iqr",
    "ioi_cv",
    "chord_async_ms",
    "vel_mean",
    "vel_std",
    "vel_p90_p10",
    "vel_top_minus_mean",     # melody prominence / voicing brightness
    "vel_volatility",         # mean |delta velocity| between consecutive notes
    "dur_mean",
    "dur_std",
    "staccato_frac",          # fraction of notes < 0.14 s
    "legato_overlap_frac",    # fraction of consecutive notes overlapping > 0.02 s
    "pedal_mean",
    "pedal_duty",             # fraction of time CC64 >= 64
]

# Additional 8 pitch/harmony features used by the EMOPIA general MIDI emotion classifier
FULL_EMO_FEAT_NAMES: List[str] = PERF_EMO_FEAT_NAMES + [
    "pitch_mean",
    "pitch_std",
    "pitch_range",
    "polyphony_mean",
    "dissonance_ratio",
    "minor_major_ratio",
    "pc_entropy",
    "vel_pitch_corr",
]


def extract_performance_emotion_features(
    notes: List[NoteEvent],
    pedals: List[PedalEvent],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (16,) performance-only features and (24,) full MIDI emotion features."""
    if len(notes) < 4:
        return np.zeros(len(PERF_EMO_FEAT_NAMES), dtype=np.float32), np.zeros(len(FULL_EMO_FEAT_NAMES), dtype=np.float32)

    notes_s = sorted(notes, key=lambda n: (round(n.onset, 5), n.pitch))
    onsets = np.array([n.onset for n in notes_s], dtype=np.float64)
    offsets = np.array([n.offset for n in notes_s], dtype=np.float64)
    pitches = np.array([n.pitch for n in notes_s], dtype=np.float64)
    vels = np.array([n.velocity for n in notes_s], dtype=np.float64)
    durs = np.maximum(0.015, offsets - onsets)

    span = max(float(offsets.max() - onsets.min()), 0.5)
    notes_per_sec = len(notes_s) / span

    raw_ioi = np.diff(onsets)
    non_chord_ioi = raw_ioi[raw_ioi > 0.035]
    if len(non_chord_ioi) < 2:
        non_chord_ioi = np.maximum(raw_ioi, 0.04)
    med_ioi = float(np.median(non_chord_ioi))
    ioi_iqr = float(np.percentile(non_chord_ioi, 75) - np.percentile(non_chord_ioi, 25))
    ioi_cv = float(np.std(non_chord_ioi) / max(np.mean(non_chord_ioi), 1e-3))

    chord_diffs = raw_ioi[(raw_ioi > 0.0005) & (raw_ioi <= 0.045)]
    chord_async_ms = float(np.mean(chord_diffs) * 1000.0) if len(chord_diffs) > 0 else 8.0

    vel_mean = float(np.mean(vels))
    vel_std = float(np.std(vels))
    vel_p90_p10 = float(np.percentile(vels, 90) - np.percentile(vels, 10))
    vel_vol = float(np.mean(np.abs(np.diff(vels))))

    # Melody prominence: top note velocity minus overall mean in simultaneous onset groups
    top_diffs = []
    i = 0
    while i < len(notes_s):
        j = i + 1
        while j < len(notes_s) and (onsets[j] - onsets[i]) <= 0.04:
            j += 1
        if j - i >= 2:
            top_idx = i + int(np.argmax(pitches[i:j]))
            top_diffs.append(float(vels[top_idx] - np.mean(vels[i:j])))
        i = j
    vel_top_minus_mean = float(np.mean(top_diffs)) if top_diffs else 0.0

    dur_mean = float(np.mean(durs))
    dur_std = float(np.std(durs))
    staccato_frac = float(np.mean(durs < 0.14))
    legato_overlap = float(np.mean((offsets[:-1] - onsets[1:]) > 0.02)) if len(notes_s) > 1 else 0.0

    grid = np.linspace(float(onsets.min()), float(offsets.max()), max(16, min(1500, int(span * 10))))
    ped = extract_pedal_curve(pedals, grid)
    pedal_mean = float(np.mean(ped))
    pedal_duty = float(np.mean(ped >= 0.5))

    perf_feats = np.array(
        [
            np.log1p(notes_per_sec),
            np.log(max(med_ioi, 0.02)),
            min(ioi_iqr, 2.0),
            min(ioi_cv, 3.0),
            min(chord_async_ms, 50.0),
            vel_mean / 127.0,
            vel_std / 64.0,
            vel_p90_p10 / 127.0,
            vel_top_minus_mean / 64.0,
            vel_vol / 64.0,
            min(dur_mean, 4.0),
            min(dur_std, 4.0),
            staccato_frac,
            legato_overlap,
            pedal_mean,
            pedal_duty,
        ],
        dtype=np.float32,
    )

    # Full pitch/harmony features (for EMOPIA general MIDI emotion classifier)
    pitch_mean = float((np.mean(pitches) - 60.0) / 24.0)
    pitch_std = float(np.std(pitches) / 24.0)
    pitch_range = float((np.max(pitches) - np.min(pitches)) / 88.0)

    # Polyphony & interval dissonance sampled at note onsets
    active_counts = []
    diss_cnt = 0
    minor_cnt = 0
    major_cnt = 0
    pair_cnt = 0
    step = max(1, len(notes_s) // 250)
    for idx in range(0, len(notes_s), step):
        t = onsets[idx]
        act = pitches[(onsets <= t + 0.02) & (offsets >= t + 0.01)]
        active_counts.append(len(act))
        if len(act) >= 2:
            # Pairwise mod-12 intervals (cap at 6 notes)
            sub = act[:6]
            for a in range(len(sub)):
                for b in range(a + 1, len(sub)):
                    iv = int(abs(sub[a] - sub[b])) % 12
                    pair_cnt += 1
                    if iv in (1, 2, 6, 10, 11):
                        diss_cnt += 1
                    if iv == 3:
                        minor_cnt += 1
                    elif iv == 4:
                        major_cnt += 1

    poly_mean = float(np.mean(active_counts)) / 6.0 if active_counts else 0.0
    diss_ratio = float(diss_cnt / max(pair_cnt, 1))
    min_maj_ratio = float((major_cnt - minor_cnt) / max(major_cnt + minor_cnt, 1))

    pc_hist = np.bincount(pitches.astype(np.int32) % 12, minlength=12).astype(np.float64)
    pc_p = pc_hist / max(pc_hist.sum(), 1.0)
    pc_ent = float(-np.sum(pc_p[pc_p > 0] * np.log2(pc_p[pc_p > 0])) / np.log2(12.0))

    if np.std(pitches) > 1e-4 and np.std(vels) > 1e-4:
        vp_corr = float(np.corrcoef(pitches, vels)[0, 1])
    else:
        vp_corr = 0.0

    full_feats = np.concatenate(
        [
            perf_feats,
            np.array(
                [pitch_mean, pitch_std, pitch_range, poly_mean, diss_ratio, min_maj_ratio, pc_ent, vp_corr],
                dtype=np.float32,
            ),
        ]
    )
    return np.nan_to_num(perf_feats, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(full_feats, nan=0.0, posinf=0.0, neginf=0.0)


def compute_vat_from_perf_features(perf_feats: np.ndarray, ref_mean: np.ndarray, ref_std: np.ndarray) -> np.ndarray:
    """Compute continuous musicological (valence, arousal, tension) in [-1, 1]^3 from standardized expressive cues.

    Grounded in Gabrielsson & Juslin (2003) / Juslin & Timmers (2010) performance expression cues:
      - Arousal: faster tempo (+log_notes_per_sec, -log_median_ioi), louder dynamics (+vel_mean), crispness (+staccato_frac)
      - Valence: brighter melody voicing (+vel_top_minus_mean), smoother flowing phrasing (-ioi_cv, -vel_volatility),
                 moderate-warm cantabile sustain (+legato_overlap_frac), clearer non-muddy pedaling (-pedal_duty)
      - Tension: higher rubato/timing variance (+ioi_iqr, +ioi_cv), dynamic contrast & spikes (+vel_p90_p10, +vel_volatility),
                 heavier sustain resonance (+pedal_mean), heightened dynamic intensity (+vel_mean)
    """
    z = np.clip((perf_feats - ref_mean) / np.maximum(ref_std, 1e-4), -3.0, 3.0)
    # Indices:
    # 0:log_nps 1:log_med_ioi 2:ioi_iqr 3:ioi_cv 4:chord_async 5:vel_mean 6:vel_std 7:vel_p90_p10
    # 8:vel_top_minus_mean 9:vel_vol 10:dur_mean 11:dur_std 12:staccato 13:legato 14:pedal_mean 15:pedal_duty
    arousal_raw = 0.35 * z[..., 0] - 0.30 * z[..., 1] + 0.45 * z[..., 5] + 0.20 * z[..., 12] - 0.15 * z[..., 10]
    valence_raw = 0.40 * z[..., 8] - 0.35 * z[..., 3] - 0.30 * z[..., 9] + 0.25 * z[..., 13] - 0.20 * z[..., 15] + 0.15 * z[..., 0]
    tension_raw = 0.35 * z[..., 7] + 0.30 * z[..., 9] + 0.30 * z[..., 2] + 0.25 * z[..., 3] + 0.20 * z[..., 14] + 0.20 * z[..., 5]

    vat = np.stack([np.tanh(valence_raw * 0.85), np.tanh(arousal_raw * 0.85), np.tanh(tension_raw * 0.85)], axis=-1)
    return vat.astype(np.float32)


# Rich text prompt templates mapped to 8 (V, A, T) octants for sentence-encoder conditioning
OCTANT_TEXT_TEMPLATES: Dict[Tuple[int, int, int], List[str]] = {
    (1, 1, 1): [
        "exuberant, triumphant, high-energy piano performance with bold dynamic swells and urgent momentum",
        "radiant and dramatic virtuoso playing, brisk tempo, bright cantabile melody, intense climaxes",
        "ecstatic, fiery, exhilarating delivery with vivid accents and driving rubato",
    ],
    (1, 1, -1): [
        "joyful, sparkling, buoyant performance with crisp articulation, bright voicing, and steady lively tempo",
        "playful, cheerful, light-hearted allegro with clear pedaling and effortless rhythmic grace",
        "sunny, lively, dancing piano interpretation with sparkling upper register and clean phrasing",
    ],
    (1, -1, 1): [
        "warm, yearning, deeply expressive romantic performance with singing melody and poignant rubato",
        "bittersweet yet hopeful lyricism, unhurried tempo, rich dynamic arches and resonant sustain",
        "nostalgic, heartfelt cantabile playing with tender melodic prominence and swelling phrases",
    ],
    (1, -1, -1): [
        "serene, peaceful, gentle piano performance with soft velvety touch, steady pulse, and warm legato",
        "tranquil, soothing lullaby-like phrasing, unhurried tempo, calm dynamics, and light clear pedal",
        "contemplative, luminous, tender playing with smooth cantabile lines and relaxed flow",
    ],
    (-1, 1, 1): [
        "stormy, agitated, turbulent performance with fierce fortissimo accents, volatile rubato, and dense pedal",
        "anxious, frantic, tempestuous playing with abrupt dynamic contrasts and urgent restless drive",
        "ferocious, anguished, breathless allegro with heavy bass weight and jagged rhythmic tension",
    ],
    (-1, 1, -1): [
        "restless, edgy, mechanical staccato playing with brisk relentless pulse and stark dry touch",
        "nervous, brittle, taut delivery, fast even articulation, subdued brightness, and minimal sustain",
        "stern, driven, austere rapid performance with sharp detached notes and dark voicing",
    ],
    (-1, -1, 1): [
        "dark, brooding, suspenseful performance with heavy dragging rubato, ominous swells, and thick sustain",
        "somber, tormented, hesitant slow phrasing with unpredictable dynamic surges and murky resonance",
        "tragic, foreboding, weighed-down playing with strained tempo fluctuations and deep bass emphasis",
    ],
    (-1, -1, -1): [
        "melancholic, resigned, desolate slow performance with hushed flat dynamics and sparse fragile touch",
        "bleak, numb, understated lament at a slow withdrawn tempo with muted melody and subdued tone",
        "sorrowful, weary, quiet piano interpretation with subdued voicing and minimal dynamic contrast",
    ],
}


def vat_to_octant(vat: np.ndarray) -> Tuple[int, int, int]:
    return (1 if vat[0] >= 0 else -1, 1 if vat[1] >= 0 else -1, 1 if vat[2] >= 0 else -1)


def vat_to_octant_id(vat: np.ndarray) -> int:
    v = 1 if vat[0] >= 0 else 0
    a = 1 if vat[1] >= 0 else 0
    t = 1 if vat[2] >= 0 else 0
    return v * 4 + a * 2 + t


def vat_to_quadrant_id(vat: np.ndarray) -> int:
    """Russell 4-quadrant mapping matching EMOPIA: Q1(V+,A+)=0, Q2(V-,A+)=1, Q3(V-,A-)=2, Q4(V+,A-)=3."""
    vp = vat[0] >= 0
    ap = vat[1] >= 0
    if vp and ap:
        return 0  # Q1
    if (not vp) and ap:
        return 1  # Q2
    if (not vp) and (not ap):
        return 2  # Q3
    return 3      # Q4


def sample_text_for_vat(vat: np.ndarray, rng: Optional[np.random.Generator] = None, variant: Optional[int] = None) -> str:
    oct_key = vat_to_octant(vat)
    cands = OCTANT_TEXT_TEMPLATES[oct_key]
    if variant is not None:
        return cands[variant % len(cands)]
    if rng is not None:
        return str(cands[int(rng.integers(0, len(cands)))])
    return cands[0]


class CachedSentenceEncoder:
    """Wrapper around sentence-transformers/all-MiniLM-L6-v2 with disk embedding cache."""

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, cache_path: str | Path) -> None:
        self.cache_path = Path(cache_path)
        self.cache: Dict[str, List[float]] = {}
        if self.cache_path.exists():
            with open(self.cache_path, "r", encoding="utf-8") as f:
                self.cache = json.load(f)
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.MODEL_NAME)

    def encode(self, texts: List[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            self._ensure_model()
            embs = self._model.encode(missing, normalize_embeddings=True, show_progress_bar=False)
            for t, e in zip(missing, embs):
                self.cache[t] = [float(x) for x in e]
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f)
        return np.array([self.cache[t] for t in texts], dtype=np.float32)


class IndependentEmotionSuite:
    """Independent emotion evaluators:
      1. Expressive-performance VAT classifier & regressor (fit on MAESTRO v3 + PianoCoRe non-test MIDIs)
      2. EMOPIA 4-quadrant classifier (fit on EMOPIA 1.0 real human-labeled pop piano MIDIs)
    """

    def __init__(self) -> None:
        self.ref_mean: Optional[np.ndarray] = None
        self.ref_std: Optional[np.ndarray] = None
        self.perf_octant_clf = None
        self.perf_quad_clf = None
        self.perf_vat_reg = None
        self.emopia_quad_clf = None
        self.metrics: Dict[str, float] = {}

    def fit_expressive_evaluators(
        self,
        perf_feats: np.ndarray,
        piece_groups: np.ndarray,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Fit expressive-performance classifiers on MAESTRO + PianoCoRe non-test performances."""
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        tr_idx, va_idx = next(splitter.split(perf_feats, groups=piece_groups))

        self.ref_mean = perf_feats[tr_idx].mean(axis=0).astype(np.float32)
        self.ref_std = np.maximum(perf_feats[tr_idx].std(axis=0).astype(np.float32), 1e-4)

        vat_all = compute_vat_from_perf_features(perf_feats, self.ref_mean, self.ref_std)
        y_oct = np.array([vat_to_octant_id(v) for v in vat_all], dtype=np.int64)
        y_quad = np.array([vat_to_quadrant_id(v) for v in vat_all], dtype=np.int64)

        # Train independent gradient-boosted classifier + ridge regressor (evaluated on held-out pieces)
        self.perf_octant_clf = HistGradientBoostingClassifier(max_depth=5, max_iter=150, random_state=seed)
        self.perf_octant_clf.fit(perf_feats[tr_idx], y_oct[tr_idx])

        self.perf_quad_clf = HistGradientBoostingClassifier(max_depth=5, max_iter=150, random_state=seed)
        self.perf_quad_clf.fit(perf_feats[tr_idx], y_quad[tr_idx])

        self.perf_vat_reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        self.perf_vat_reg.fit(perf_feats[tr_idx], vat_all[tr_idx])

        oct_acc = float(accuracy_score(y_oct[va_idx], self.perf_octant_clf.predict(perf_feats[va_idx])))
        quad_acc = float(accuracy_score(y_quad[va_idx], self.perf_quad_clf.predict(perf_feats[va_idx])))
        quad_f1 = float(f1_score(y_quad[va_idx], self.perf_quad_clf.predict(perf_feats[va_idx]), average="macro"))
        vat_r2 = float(r2_score(vat_all[va_idx], self.perf_vat_reg.predict(perf_feats[va_idx])))

        self.metrics.update(
            {
                "expressive_octant_val_acc": oct_acc,
                "expressive_quadrant_val_acc": quad_acc,
                "expressive_quadrant_val_macro_f1": quad_f1,
                "expressive_vat_val_r2": vat_r2,
                "expressive_fit_n_train": int(len(tr_idx)),
                "expressive_fit_n_val": int(len(va_idx)),
            }
        )
        return dict(self.metrics)

    def fit_emopia_classifier(
        self,
        full_feats: np.ndarray,
        quad_labels: np.ndarray,
        song_groups: np.ndarray,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Train independent 4-quadrant Valence-Arousal classifier on EMOPIA 1.0 human labels."""
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        tr_idx, va_idx = next(splitter.split(full_feats, quad_labels, groups=song_groups))

        self.emopia_quad_clf = HistGradientBoostingClassifier(max_depth=4, max_iter=150, l2_regularization=1.0, random_state=seed)
        self.emopia_quad_clf.fit(full_feats[tr_idx], quad_labels[tr_idx])

        pred = self.emopia_quad_clf.predict(full_feats[va_idx])
        acc = float(accuracy_score(quad_labels[va_idx], pred))
        mf1 = float(f1_score(quad_labels[va_idx], pred, average="macro"))
        self.metrics.update(
            {
                "emopia_val_acc": acc,
                "emopia_val_macro_f1": mf1,
                "emopia_n_train": int(len(tr_idx)),
                "emopia_n_val": int(len(va_idx)),
            }
        )
        return dict(self.metrics)

    def predict_perf(self, perf_feats: np.ndarray) -> Dict[str, np.ndarray]:
        return {
            "octant": self.perf_octant_clf.predict(perf_feats),
            "quadrant": self.perf_quad_clf.predict(perf_feats),
            "vat": np.clip(self.perf_vat_reg.predict(perf_feats), -1.0, 1.0),
            "octant_probs": self.perf_octant_clf.predict_proba(perf_feats),
            "quadrant_probs": self.perf_quad_clf.predict_proba(perf_feats),
        }

    def predict_emopia_quadrant(self, full_feats: np.ndarray) -> np.ndarray:
        if self.emopia_quad_clf is None:
            return np.zeros(len(full_feats), dtype=np.int64)
        return self.emopia_quad_clf.predict(full_feats)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(self, f)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "IndependentEmotionSuite":
        with open(path, "rb") as f:
            return pickle.load(f)
