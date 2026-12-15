"""Read a score MIDI or MusicXML, write a performance MIDI.

Example:
    python infer.py --score score.mid --out out/performance.mid --quadrant 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from piano_perf.midi_io import (  # noqa: E402
    NoteEvent,
    PedalEvent,
    compute_score_features,
    parse_score_any,
    write_performance_midi,
)
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer  # noqa: E402
from piano_perf.models.stage4_imperfection import StochasticImperfectionChannel  # noqa: E402
from piano_perf.models.calibration import calibrate  # noqa: E402
from piano_perf.evaluation import predict_full_piece_batched  # noqa: E402

V2_BOUNDS = [(-1.85, 1.25), (-0.45, 0.45), (-3.20, 2.80), (0.05, 1.00), (0.00, 1.00)]
WINDOW_LEN = 128
STRIDE = 96
QUADRANT_VATS = {
    0: (1.0, 1.0, 0.0),
    1: (-1.0, 1.0, 1.0),
    2: (-1.0, -1.0, 0.0),
    3: (1.0, -1.0, -1.0),
}


def clip_v2(targets: np.ndarray) -> np.ndarray:
    out = targets.astype(np.float32).copy()
    for k, (lo, hi) in enumerate(V2_BOUNDS):
        out[..., k] = np.clip(out[..., k], lo, hi)
    return out


def load_model(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyperparams", {})
    model = Stage2CFMModel(
        d_model=int(hp.get("d_model", 160)),
        nhead=int(hp.get("nhead", 4)),
        num_layers=int(hp.get("num_layers", 3)),
        dim_ff=int(hp.get("dim_ff", 384)),
        dropout=float(hp.get("dropout", 0.1)),
        use_emotion_vec=True,
        use_text_emb=True,
        cond_dropout_prob=0.0,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    normalizer = TargetNormalizer.from_state_dict(ckpt["normalizer"])
    return model, normalizer, hp, ckpt


@torch.no_grad()
def sample_batch(model, normalizer, sf_b, pit_b, pm_b, vat, txt, steps, cfg_scale, sigma_0, seed):
    bs, length, _ = sf_b.shape
    gen = torch.Generator().manual_seed(int(seed))
    x = torch.randn((bs, length, 5), generator=gen) * sigma_0
    dt = 1.0 / steps
    sf_t = torch.from_numpy(sf_b)
    pit_t = torch.from_numpy(pit_b)
    pm_t = torch.from_numpy(pm_b)
    v_t = torch.from_numpy(np.repeat(np.asarray(vat, dtype=np.float32)[None, :], bs, axis=0))
    t_t = torch.from_numpy(np.repeat(np.asarray(txt, dtype=np.float32)[None, :], bs, axis=0))
    dom_t = torch.zeros(bs, dtype=torch.long)
    ones = torch.ones(bs, dtype=torch.bool)
    for s in range(steps):
        t_vec = torch.full((bs,), (s + 0.5) * dt)
        vc = model.forward(x, t_vec, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, domain_ids=dom_t)
        if abs(cfg_scale - 1.0) < 1e-4:
            vf = vc
        else:
            vu = model.forward(
                x, t_vec, sf_t, pit_t, v_t, t_t, pad_mask=pm_t,
                drop_mask_vat=ones, drop_mask_text=ones, domain_ids=dom_t,
            )
            vf = vu + cfg_scale * (vc - vu)
        x = x + dt * vf
    return normalizer.denormalize(x.cpu().numpy())


def predict_piece(model, normalizer, feats, pitches, vat, txt, steps, cfg_scale, sigma_0, seed):
    n = len(pitches)
    acc = np.zeros((n, 5), dtype=np.float64)
    wsum = np.zeros((n, 1), dtype=np.float64)
    starts = list(range(0, max(1, n - WINDOW_LEN + 1), STRIDE))
    if not starts or starts[-1] + WINDOW_LEN < n:
        starts.append(max(0, n - WINDOW_LEN))
    starts = sorted(set(starts))
    for b0 in range(0, len(starts), 8):
        batch_starts = starts[b0 : b0 + 8]
        bs = len(batch_starts)
        sf_b = np.zeros((bs, WINDOW_LEN, feats.shape[1]), dtype=np.float32)
        pit_b = np.full((bs, WINDOW_LEN), 60, dtype=np.int64)
        pm_b = np.ones((bs, WINDOW_LEN), dtype=bool)
        lengths = []
        for k, st in enumerate(batch_starts):
            en = min(n, st + WINDOW_LEN)
            length = en - st
            sf_b[k, :length] = feats[st:en]
            pit_b[k, :length] = pitches[st:en]
            pm_b[k, :length] = False
            lengths.append(length)
        preds = sample_batch(
            model, normalizer, sf_b, pit_b, pm_b, vat, txt, steps, cfg_scale, sigma_0,
            seed + int(batch_starts[0]),
        )
        for k, st in enumerate(batch_starts):
            length = lengths[k]
            en = st + length
            w = np.ones((length, 1), dtype=np.float64)
            if len(starts) > 1:
                ramp = min(16, length // 4)
                if st > 0 and ramp > 0:
                    w[:ramp, 0] = np.linspace(0.2, 1.0, ramp)
                if en < n and ramp > 0:
                    w[-ramp:, 0] = np.linspace(1.0, 0.2, ramp)
            acc[st:en] += preds[k, :length] * w
            wsum[st:en] += w
    return clip_v2((acc / np.maximum(wsum, 1e-6)).astype(np.float32))


def reconstruct(score_notes: List[NoteEvent], targets: np.ndarray) -> tuple[List[NoteEvent], List[PedalEvent]]:
    n = len(score_notes)
    if n == 0:
        return [], []
    tgt = clip_v2(targets)
    score_onsets = np.array([x.onset for x in score_notes], dtype=np.float64)
    score_durs = np.array([max(0.05, x.offset - x.onset) for x in score_notes], dtype=np.float64)

    bar_idx = np.floor((score_onsets - score_onsets[0] + 1e-6) / 4.0).astype(np.int64)
    uniq_bars = np.unique(bar_idx)
    bar_log_spb = np.array([float(np.mean(tgt[bar_idx == b, 0])) for b in uniq_bars], dtype=np.float64)
    if len(bar_log_spb) >= 3:
        bar_log_spb = np.convolve(np.pad(bar_log_spb, 1, mode="edge"), [0.2, 0.6, 0.2], mode="valid")
    bar_spb_map = {int(b): float(np.exp(np.clip(v, -1.85, 1.25))) for b, v in zip(uniq_bars, bar_log_spb)}
    bar_spb = np.array([bar_spb_map[int(b)] for b in bar_idx], dtype=np.float64)

    grid_times = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        db = max(0.0, score_onsets[i] - score_onsets[i - 1])
        grid_times[i] = grid_times[i - 1] + db * 0.5 * (bar_spb[i - 1] + bar_spb[i])

    perf_onsets = np.maximum(0.0, grid_times + tgt[:, 1].astype(np.float64) * bar_spb)
    perf_onsets = perf_onsets - perf_onsets.min()
    perf_durs = np.clip(score_durs * np.exp(tgt[:, 2].astype(np.float64)) * bar_spb, 0.02, 10.0)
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
        value = int(pedal_lvl[idx])
        if last_val < 0 or abs(value - last_val) >= 4:
            pedal_events.append(PedalEvent(time=float(perf_onsets[idx]), value=value))
            last_val = value
    pedal_events.append(PedalEvent(time=float(max(x.offset for x in perf_notes) + 0.1), value=0))

    perf_notes.sort(key=lambda x: (round(x.onset, 5), x.pitch))
    return perf_notes, pedal_events


def difficulty_in_performance_order(perf_notes: List[NoteEvent], difficulty: dict) -> dict:
    """Reorder score-indexed difficulty arrays to reconstructed performance order using score note ids."""
    order = []
    for note in perf_notes:
        if not note.note_id.startswith("s") or "_" in note.note_id:
            raise ValueError("imperfection channel requires score-anchored note ids")
        order.append(int(note.note_id[1:]))
    idx = np.asarray(order, dtype=np.int64)
    return {k: np.asarray(v)[idx] for k, v in difficulty.items()}


class ArticulationDurationHead(torch.nn.Module):
    """Separate Stage 3 head: articulation class plus class-conditional duration offsets."""

    def __init__(self, d_model=128, nhead=4, num_layers=4, dim_ff=256, dropout=0.10):
        super().__init__()
        self.pitch_emb = torch.nn.Embedding(128, 32)
        self.input_proj = torch.nn.Linear(62, d_model)
        self.pos_emb = torch.nn.Parameter(torch.zeros(1, WINDOW_LEN, d_model))
        layer = torch.nn.TransformerEncoderLayer(
            d_model, nhead, dim_ff, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = torch.nn.TransformerEncoder(layer, num_layers=num_layers)
        self.class_head = torch.nn.Linear(d_model, 3)
        self.class_offsets = torch.nn.Parameter(torch.zeros(3))

    def forward(self, x, pitches, pad_mask):
        pe = self.pitch_emb(pitches.clamp(0, 127))
        h = self.input_proj(torch.cat([x, pe], dim=-1)) + self.pos_emb[:, : x.shape[1]]
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        return self.class_head(h), self.class_offsets.view(1, 1, 3).expand(x.shape[0], x.shape[1], 3)


def next_gap_beats(score_onsets: np.ndarray) -> np.ndarray:
    on = np.asarray(score_onsets, dtype=np.float64)
    out = np.full(len(on), np.nan, dtype=np.float32)
    i = 0
    while i < len(on):
        j = i + 1
        while j < len(on) and on[j] <= on[i] + 0.03:
            j += 1
        if j < len(on):
            for k in range(i, j):
                out[k] = on[j] - on[k]
        i = j
    return out


def articulation_note_features(notes: List[NoteEvent], feats: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Exact evaluated Stage 3 inputs: score context plus non-duration backbone outputs only."""
    n = len(notes)
    sf = np.asarray(feats, dtype=np.float32)
    bb = np.asarray(targets, dtype=np.float32)
    score_onsets = np.array([x.onset for x in notes], dtype=np.float64)
    score_durs = np.maximum(0.05, np.array([x.offset - x.onset for x in notes], dtype=np.float32))
    gaps = next_gap_beats(score_onsets)
    has_gap = np.isfinite(gaps).astype(np.float32)
    gap_fill = np.where(np.isfinite(gaps), gaps, 4.0).astype(np.float32)
    score_gap_logratio = np.where(has_gap > 0.5, np.log(score_durs / np.maximum(gap_fill, 1e-4)), 0.0).astype(np.float32)
    bb_nondur = bb[:, [0, 1, 3, 4]]
    piece_mean = np.repeat(bb_nondur.mean(axis=0, keepdims=True), n, axis=0)
    return np.concatenate([
        sf,
        bb_nondur,
        np.log1p(score_durs)[:, None].astype(np.float32),
        np.log1p(gap_fill)[:, None],
        has_gap[:, None],
        score_gap_logratio[:, None],
        piece_mean,
    ], axis=1).astype(np.float32)


def blend_window_offsets(n: int, starts: list[int], values: np.ndarray) -> np.ndarray:
    acc = np.zeros((n, 1), dtype=np.float64)
    wsum = np.zeros((n, 1), dtype=np.float64)
    for row, st in enumerate(starts):
        en = min(n, st + WINDOW_LEN)
        length = en - st
        vals = values[row, :length, None]
        w = np.ones((length, 1), dtype=np.float64)
        if len(starts) > 1:
            ramp = min(16, length // 4)
            if st > 0 and ramp > 0:
                w[:ramp, 0] = np.linspace(0.2, 1.0, ramp)
            if en < n and ramp > 0:
                w[-ramp:, 0] = np.linspace(1.0, 0.2, ramp)
        acc[st:en] += vals * w
        wsum[st:en] += w
    return (acc / np.maximum(wsum, 1e-6)).astype(np.float32)[:, 0]


@torch.no_grad()
def apply_articulation_head(targets: np.ndarray, notes: List[NoteEvent], feats: np.ndarray, pitches: np.ndarray, head_path: Path):
    ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
    return compose_articulation(targets, notes, feats, pitches, ckpt)


@torch.no_grad()
def compose_articulation(targets, notes, feats, pitches, ckpt):
    hp = ckpt.get("hyperparams", {})
    head = ArticulationDurationHead(
        d_model=int(hp.get("d_model", 128)),
        nhead=int(hp.get("nhead", 4)),
        num_layers=int(hp.get("num_layers", 4)),
        dim_ff=int(hp.get("dim_ff", 256)),
        dropout=float(hp.get("dropout", 0.10)),
    )
    head.load_state_dict(ckpt["model_state"])
    head.eval()

    raw_feats = articulation_note_features(notes, feats, targets)
    mean = np.asarray(ckpt["feature_mean"], dtype=np.float32)
    std = np.asarray(ckpt["feature_std"], dtype=np.float32)
    if raw_feats.shape[1] != len(mean):
        raise ValueError(f"articulation feature width {raw_feats.shape[1]} does not match checkpoint width {len(mean)}")
    norm_feats = np.clip((raw_feats - mean) / std, -10.0, 10.0).astype(np.float32)

    n = len(notes)
    starts = list(range(0, max(1, n - WINDOW_LEN + 1), STRIDE))
    if not starts or starts[-1] + WINDOW_LEN < n:
        starts.append(max(0, n - WINDOW_LEN))
    starts = sorted(set(starts))
    offsets = np.zeros((len(starts), WINDOW_LEN), dtype=np.float32)
    for b0 in range(0, len(starts), 8):
        batch_starts = starts[b0 : b0 + 8]
        bs = len(batch_starts)
        x_b = np.zeros((bs, WINDOW_LEN, raw_feats.shape[1]), dtype=np.float32)
        pit_b = np.full((bs, WINDOW_LEN), 60, dtype=np.int64)
        pm_b = np.ones((bs, WINDOW_LEN), dtype=bool)
        for k, st in enumerate(batch_starts):
            en = min(n, st + WINDOW_LEN)
            length = en - st
            x_b[k, :length] = norm_feats[st:en]
            pit_b[k, :length] = pitches[st:en]
            pm_b[k, :length] = False
        logits, class_offsets = head(
            torch.from_numpy(x_b), torch.from_numpy(pit_b), torch.from_numpy(pm_b)
        )
        pred_cls = torch.argmax(torch.softmax(logits.float(), dim=-1), dim=-1, keepdim=True)
        hard_offsets = torch.gather(class_offsets.float(), 2, pred_cls).squeeze(-1)
        offsets[b0 : b0 + bs] = hard_offsets.cpu().numpy()

    note_offsets = blend_window_offsets(n, starts, offsets)
    corrected = np.asarray(targets, dtype=np.float32).copy()
    corrected[:, 2] = np.clip(corrected[:, 2] + np.clip(note_offsets, -1.5, 1.5), -3.2, 2.8)
    return corrected, {
        "mean_abs_offset": float(np.mean(np.abs(note_offsets))),
        "max_abs_offset": float(np.max(np.abs(note_offsets))) if n else 0.0,
        "head_epoch": ckpt.get("best_epoch"),
    }


def predict_calibrated(model, normalizer, notes, feats, pitches, vat, txt, steps, cfg, sigma, seed, ckpt):
    # Use the same batch size, window seeds and pre-head clipping as script 37.
    item = {"score_feats": feats, "pitches": pitches}

    def run(noise):
        def sample(sf, pit, mask, starts):
            return sample_batch(model, normalizer, sf, pit, mask, vat, txt, steps, cfg, noise, seed + starts[0])

        return predict_full_piece_batched(item, sample)

    sample = run(sigma)
    ode = run(0.0) if sigma else sample
    base, info = compose_articulation(sample, notes, feats, pitches, ckpt["articulation"])
    onsets = np.array([n.onset for n in notes], dtype=np.float64)
    return calibrate(base, ode, onsets, feats, vat, ckpt["calibration"]), info


def text_embedding(text: str, quadrant: int) -> np.ndarray:
    if not text:
        return np.zeros(384, dtype=np.float32)
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return encoder.encode([text], normalize_embeddings=True)[0].astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Score to piano performance with the Stage 2 flow-matching checkpoint.")
    parser.add_argument("--score", required=True, help="score MIDI (.mid, .midi) or MusicXML (.xml, .musicxml, .mxl)")
    parser.add_argument("--out", required=True, help="path of the performance MIDI to write")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "errata-1.3m.pt"))
    parser.add_argument("--quadrant", type=int, choices=[0, 1, 2, 3], default=None,
                        help="EMOPIA mood quadrant: 0 joyful, 1 stormy, 2 melancholic, 3 calm")
    parser.add_argument("--valence", type=float, default=0.0)
    parser.add_argument("--arousal", type=float, default=0.0)
    parser.add_argument("--tension", type=float, default=0.0)
    parser.add_argument("--text", default="", help="optional mood sentence, needs sentence-transformers")
    parser.add_argument("--cfg", type=float, default=None, help="classifier-free guidance scale")
    parser.add_argument("--sigma0", type=float, default=None, help="0.0 gives the deterministic mean ODE")
    parser.add_argument("--steps", type=int, default=None, help="Euler steps per window")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--articulation-head", default=None, help="optional Stage 3 articulation/duration head checkpoint")
    parser.add_argument("--imperfection-params", default=None, help="optional Stage 4 stochastic mistake-channel parameter JSON")
    args = parser.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model, normalizer, hp, ckpt = load_model(Path(args.checkpoint))
    cfg_scale = float(args.cfg if args.cfg is not None else ckpt.get("selected_cfg_scale", 1.6))
    sigma_0 = float(args.sigma0 if args.sigma0 is not None else ckpt.get("selected_sigma_0", 1.0))
    steps = int(args.steps if args.steps is not None else hp.get("ode_steps", 12))

    if args.quadrant is not None:
        vat = list(QUADRANT_VATS[args.quadrant])
    else:
        vat = [args.valence, args.arousal, args.tension]
    txt = text_embedding(args.text, int(args.quadrant or 0))

    notes = parse_score_any(args.score)
    if not notes:
        print(f"no notes found in {args.score}", file=sys.stderr)
        return 1
    feats, difficulty = compute_score_features(notes)
    pitches = np.array([x.pitch for x in notes], dtype=np.int64)

    articulation_info = None
    if "calibration" in ckpt:
        if args.articulation_head:
            parser.error("The calibrated checkpoint already includes its articulation head.")
        if args.quadrant is not None and not args.text:
            txt = np.asarray(ckpt["quadrant_embeddings"][args.quadrant], dtype=np.float32)
        targets, articulation_info = predict_calibrated(
            model, normalizer, notes, feats, pitches, vat, txt, steps, cfg_scale, sigma_0, args.seed, ckpt
        )
    else:
        targets = predict_piece(model, normalizer, feats, pitches, vat, txt, steps, cfg_scale, sigma_0, args.seed)
        if args.articulation_head:
            targets, articulation_info = apply_articulation_head(targets, notes, feats, pitches, Path(args.articulation_head))
    perf_notes, pedals = reconstruct(notes, targets)
    mistake_info = None
    if args.imperfection_params:
        channel = StochasticImperfectionChannel.load(Path(args.imperfection_params))
        perf_notes, pedals, mistakes = channel.apply(
            perf_notes, pedals, difficulty_in_performance_order(perf_notes, difficulty),
            seed=int(args.seed), rate_scale=1.0,
        )
        type_counts = {}
        for event in mistakes:
            type_counts[event.error_type] = type_counts.get(event.error_type, 0) + 1
        mistake_info = {
            "events": len(mistakes),
            "rate_per_100_score_notes": round(100.0 * len(mistakes) / max(len(notes), 1), 4),
            "type_counts": type_counts,
        }
    out = write_performance_midi(perf_notes, pedals, args.out)

    bpm = 60.0 / np.exp(np.clip(targets[:, 0], -1.85, 1.25))
    vels = np.array([x.velocity for x in perf_notes], dtype=np.float64)
    print(json.dumps({
        "score": str(args.score),
        "out": str(out),
        "score_notes": len(notes),
        "performance_notes": len(perf_notes),
        "pedal_events": len(pedals),
        "mean_velocity": round(float(vels.mean()), 1),
        "tempo_bpm_median": round(float(np.median(bpm)), 1),
        "duration_seconds": round(max(x.offset for x in perf_notes), 1),
        "vat": [round(float(x), 2) for x in vat],
        "text": "MiniLM" if args.text else ("quadrant" if np.any(txt) else "zero"),
        "cfg_scale": cfg_scale,
        "sigma_0": sigma_0,
        "ode_steps": steps,
        "seed": args.seed,
        "articulation_head": "embedded" if "calibration" in ckpt else args.articulation_head,
        "articulation": articulation_info,
        "imperfection_params": str(args.imperfection_params) if args.imperfection_params else None,
        "mistakes": mistake_info,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
