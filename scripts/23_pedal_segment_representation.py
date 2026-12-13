"""Train and validate an explicit change-point/duration pedal segment head.

This is a local experimental pedal representation. It uses the frozen ASAP split,
real-capture ASAP pedal only, fp16 + GradScaler on the T4, and validation-only decode
selection. It does not touch published HuggingFace artifacts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from piano_perf.config import CHECKPOINTS_DIR, DEFAULT_SEED, OUTPUTS_DIR, SPLIT_FILE, seed_everything
from piano_perf.datasets import extract_asap_aligned_performance
from piano_perf.evaluation import load_asap_score_alignment_map
from piano_perf.midi_io import js_divergence_hist, parse_midi_performance

CACHE_PATH = OUTPUTS_DIR / "asap_pedal_segment_item_cache.pkl"
TRAIN_CACHE_PATH = OUTPUTS_DIR / "asap_pedal_segment_train_windows_v2.npz"
RESULT_PATH = OUTPUTS_DIR / "pedal_segment_representation_train_v2.json"
CKPT_PATH = CHECKPOINTS_DIR / "stage3_pedal_segment_head_v2.pt"

DEPTH_BIN_EDGES = np.array([32.0, 56.0, 80.0, 104.0, 120.0, 128.0], dtype=np.float32)
DEPTH_BIN_CENTERS = np.array([44.0, 68.0, 92.0, 112.0, 126.0], dtype=np.float32)
DUR_BIN_EDGES = np.geomspace(0.15, 32.0, 25).astype(np.float32)
DUR_BIN_CENTERS = np.sqrt(DUR_BIN_EDGES[:-1] * DUR_BIN_EDGES[1:]).astype(np.float32)
N_DUR_BINS = len(DUR_BIN_CENTERS)
G: Dict[str, Any] = {}


def load_s15():
    spec = importlib.util.spec_from_file_location("s15", ROOT / "scripts" / "15_cpass_step3_pedal_interval_head.py")
    s15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s15)
    return s15


def extract_one(job: Tuple[str, str, Dict[str, Any]]) -> Dict[str, Any] | None:
    split_name, root_s, row_dict = job
    root = Path(root_s)
    row = pd.Series(row_dict)
    it = extract_asap_aligned_performance(root, row)
    if it is None:
        return None
    s15 = load_s15()
    am = load_asap_score_alignment_map(root, str(row["parangonada_data_folder"]))
    t_arr, b_arr = s15.build_time_to_beat_map(am)
    _rn, rp, _ = parse_midi_performance(it["midi_performance_path"])
    b0 = float(it["score_onsets"][0])
    b1 = float(it["score_onsets"][-1] + it["score_durs"][-1])
    ref_segs = s15.pedals_to_beat_segments(rp, t_arr, b_arr, b0, b1)
    return {
        "split": split_name,
        "id": it["id"],
        "canonical_piece": it["canonical_piece"],
        "score_feats": np.asarray(it["score_feats"], dtype=np.float32),
        "pitches": np.asarray(it["pitches"], dtype=np.int16),
        "score_onsets": np.asarray(it["score_onsets"], dtype=np.float32),
        "score_durs": np.asarray(it["score_durs"], dtype=np.float32),
        "b0": b0,
        "b1": b1,
        "ref_segs": [(float(a), float(b), float(c)) for a, b, c in ref_segs],
    }


def build_item_cache() -> Dict[str, List[Dict[str, Any]]]:
    if CACHE_PATH.exists():
        with CACHE_PATH.open("rb") as f:
            return pickle.load(f)
    split = json.loads(SPLIT_FILE.read_text())
    asap_root = ROOT / "data" / "raw" / "asap-dataset"
    meta = pd.read_csv(asap_root / "metadata.csv")
    meta_by_id = {str(r["midi_performance"]): r for _i, r in meta.iterrows()}
    jobs = []
    for split_name in ["train", "val", "test"]:
        for path in split["performances"][split_name]:
            row = meta_by_id.get(path)
            if row is not None and float(row.get("robust_note_alignment", 0.0)) == 1.0:
                jobs.append((split_name, str(asap_root), row.to_dict()))
    print(f"building ASAP pedal segment cache for {len(jobs)} aligned performances", flush=True)
    with mp.get_context("fork").Pool(processes=8) as pool:
        rows = [x for x in pool.map(extract_one, jobs, chunksize=2) if x is not None]
    out = {k: [r for r in rows if r["split"] == k] for k in ["train", "val", "test"]}
    for split_name in ["train", "val", "test"]:
        order = {p: i for i, p in enumerate(split["performances"][split_name])}
        out[split_name].sort(key=lambda x: order[x["id"]])
    with CACHE_PATH.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {CACHE_PATH}", flush=True)
    return out


def sharp_heat(onsets: np.ndarray, positions: List[float], sigma_beats: float = 0.12) -> np.ndarray:
    out = np.zeros(len(onsets), dtype=np.float32)
    for x in positions:
        z = (onsets - float(x)) / sigma_beats
        out = np.maximum(out, np.exp(-0.5 * z * z).astype(np.float32))
    return out


def note_targets(it: Dict[str, Any]) -> Dict[str, np.ndarray]:
    on = np.asarray(it["score_onsets"], dtype=np.float64)
    n = len(on)
    hold = np.zeros(n, dtype=np.float32)
    start_positions, end_positions = [], []
    dur_bin = np.zeros(n, dtype=np.int64)
    depth_bin = np.zeros(n, dtype=np.int64)
    active = np.zeros(n, dtype=bool)
    for s_b, e_b, d_cc in it["ref_segs"]:
        m = (on >= s_b) & (on < e_b)
        hold[m] = 1.0
        active[m] = True
        rem = np.clip(e_b - on[m], 0.0, 32.0)
        db = np.clip(np.digitize(rem, DUR_BIN_EDGES) - 1, 0, N_DUR_BINS - 1)
        dur_bin[m] = db
        # Explicit-object duration supervision: near a segment start, the target is the
        # full committed segment length, not the shrinking remainder at mid-segment notes.
        start_zone = np.abs(on - s_b) <= 0.18
        full_len = np.clip(e_b - s_b, 0.0, 32.0)
        dur_bin[start_zone] = int(np.clip(np.digitize(full_len, DUR_BIN_EDGES) - 1, 0, N_DUR_BINS - 1))
        depi = int(np.clip(np.digitize(d_cc, DEPTH_BIN_EDGES) - 1, 0, 4))
        depth_bin[m] = depi
        start_positions.append(float(s_b))
        end_positions.append(float(e_b))
    return {
        "hold": hold,
        "start": sharp_heat(on, start_positions),
        "release": sharp_heat(on, end_positions),
        "dur_bin": dur_bin,
        "depth_bin": depth_bin,
        "active": active,
    }


def build_train_windows(items: List[Dict[str, Any]], window_len: int = 128, max_windows: int = 10) -> None:
    if TRAIN_CACHE_PATH.exists():
        return
    s15 = load_s15()
    arrays: Dict[str, List[np.ndarray]] = {k: [] for k in ["sf", "pit", "pm", "ctx", "hold", "start", "release", "dur", "dep", "act"]}
    for it in items:
        n = len(it["pitches"])
        ctx = s15.compute_piece_score_context(it["score_feats"], it["pitches"], it["score_onsets"])
        tg = note_targets(it)
        starts = list(range(0, max(1, n - window_len + 1), window_len))
        if starts[-1] + window_len < n:
            starts.append(max(0, n - window_len))
        if len(starts) > max_windows:
            sel = np.linspace(0, len(starts) - 1, max_windows).round().astype(int)
            starts = [starts[i] for i in sel]
        for st in starts:
            en = min(n, st + window_len)
            L = en - st
            sf = np.zeros((window_len, 18), dtype=np.float16); sf[:L] = it["score_feats"][st:en].astype(np.float16)
            pit = np.full(window_len, 60, dtype=np.int16); pit[:L] = it["pitches"][st:en]
            pm = np.ones(window_len, dtype=bool); pm[:L] = False
            vals = {
                "sf": sf, "pit": pit, "pm": pm, "ctx": ctx.astype(np.float32),
                "hold": np.pad(tg["hold"][st:en], (0, window_len - L)).astype(np.float16),
                "start": np.pad(tg["start"][st:en], (0, window_len - L)).astype(np.float16),
                "release": np.pad(tg["release"][st:en], (0, window_len - L)).astype(np.float16),
                "dur": np.pad(tg["dur_bin"][st:en], (0, window_len - L)).astype(np.uint8),
                "dep": np.pad(tg["depth_bin"][st:en], (0, window_len - L)).astype(np.uint8),
                "act": np.pad(tg["active"][st:en], (0, window_len - L)),
            }
            for k, v in vals.items():
                arrays[k].append(v)
    np.savez_compressed(TRAIN_CACHE_PATH, **{k: np.stack(v) for k, v in arrays.items()})
    print(f"wrote {TRAIN_CACHE_PATH} windows={len(arrays['sf'])}", flush=True)


class PedalSegmentTransformer(nn.Module):
    """Windowed score encoder with change-point, duration-bin, and depth-bin heads."""

    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 4, dim_ff: int = 256, dropout: float = 0.12):
        super().__init__()
        self.pitch_emb = nn.Embedding(128, 32)
        self.source_emb = nn.Embedding(4, 16)
        self.score_proj = nn.Linear(18 + 32 + 24 + 16, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 512, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_ff, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.hold_head = nn.Linear(d_model, 1)
        self.onset_head = nn.Linear(d_model, 1)
        self.release_head = nn.Linear(d_model, 1)
        self.duration_head = nn.Linear(d_model, N_DUR_BINS)
        self.depth_head = nn.Linear(d_model, 5)

    def forward(self, score_feats: torch.Tensor, pitches: torch.Tensor, piece_ctx: torch.Tensor, source_id: torch.Tensor, pad_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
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
            "duration_logits": self.duration_head(h),
            "depth_logits": self.depth_head(h),
        }


def init_from_interval_head(model: PedalSegmentTransformer) -> None:
    old = torch.load(CHECKPOINTS_DIR / "stage3_pedal_interval_head.pt", map_location="cpu", weights_only=False)["model_state"]
    missing, unexpected = model.load_state_dict(old, strict=False)
    print(f"initialised compatible weights from interval head; missing={missing}, unexpected={unexpected}", flush=True)


def train_model(epochs: int, batch_size: int, lr: float) -> PedalSegmentTransformer:
    z = np.load(TRAIN_CACHE_PATH)
    ds = TensorDataset(
        torch.from_numpy(z["sf"]), torch.from_numpy(z["pit"]), torch.from_numpy(z["pm"]), torch.from_numpy(z["ctx"]),
        torch.zeros(len(z["sf"]), dtype=torch.long),
        torch.from_numpy(z["hold"].astype(np.float32)), torch.from_numpy(z["start"].astype(np.float32)), torch.from_numpy(z["release"].astype(np.float32)),
        torch.from_numpy(z["dur"].astype(np.int64)), torch.from_numpy(z["dep"].astype(np.int64)), torch.from_numpy(z["act"]),
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=2, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PedalSegmentTransformer().to(device)
    init_from_interval_head(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    print(f"training on {device}; params={sum(p.numel() for p in model.parameters()):,}; windows={len(ds)}; fp16_grad_scaler={device.type == 'cuda'}", flush=True)
    for ep in range(1, epochs + 1):
        model.train(); tot = 0.0; nb = 0
        for sf16, pit, pm, ctx, src, hold, start, release, dur, dep, act in dl:
            sf = sf16.float().to(device, non_blocking=True); pit = pit.long().to(device); pm = pm.to(device); ctx = ctx.to(device); src = src.to(device)
            hold = hold.to(device); start = start.to(device); release = release.to(device); dur = dur.to(device); dep = dep.to(device); act = act.to(device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=torch.float16):
                out = model(sf, pit, ctx, src, pm)
                valid = (~pm).float(); nv = valid.sum().clamp(min=1.0)
                l_hold = (F.binary_cross_entropy_with_logits(out["hold_logit"], hold, reduction="none") * valid).sum() / nv
                pos_w = torch.tensor(4.0, device=device)
                l_start = (F.binary_cross_entropy_with_logits(out["onset_logit"], start, pos_weight=pos_w, reduction="none") * valid).sum() / nv
                l_rel = (F.binary_cross_entropy_with_logits(out["release_logit"], release, pos_weight=pos_w, reduction="none") * valid).sum() / nv
                actf = act.float() * valid; na = actf.sum().clamp(min=1.0)
                dur_w = actf * start
                no_start = dur_w.sum(dim=1) <= 1e-4
                if torch.any(no_start):
                    dur_w[no_start] = actf[no_start]
                nd = dur_w.sum().clamp(min=1.0)
                l_dur = (F.cross_entropy(out["duration_logits"].transpose(1, 2), dur, reduction="none") * dur_w).sum() / nd
                l_dep = (F.cross_entropy(out["depth_logits"].transpose(1, 2), dep, reduction="none") * actf).sum() / na
                loss = l_hold + 1.25 * l_start + 0.75 * l_rel + 1.00 * l_dur + 0.45 * l_dep
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tot += float(loss.item()); nb += 1
        sched.step()
        print(f"epoch {ep:02d}/{epochs} loss={tot/max(nb,1):.4f}", flush=True)
    model.eval()
    torch.save({"model_state": model.state_dict(), "dur_bin_edges": DUR_BIN_EDGES.tolist(), "dur_bin_centers": DUR_BIN_CENTERS.tolist(), "depth_bin_edges": DEPTH_BIN_EDGES.tolist(), "depth_bin_centers": DEPTH_BIN_CENTERS.tolist(), "seed": DEFAULT_SEED, "epochs": epochs, "batch_size": batch_size, "lr": lr}, CKPT_PATH)
    print(f"wrote {CKPT_PATH}", flush=True)
    return model


@torch.no_grad()
def predict_piece(model: PedalSegmentTransformer, it: Dict[str, Any], device: torch.device, window_len: int = 128, stride: int = 96) -> Dict[str, np.ndarray]:
    s15 = load_s15()
    n = len(it["pitches"])
    ctx = s15.compute_piece_score_context(it["score_feats"], it["pitches"], it["score_onsets"])
    starts = list(range(0, max(1, n - window_len + 1), stride))
    if starts[-1] + window_len < n:
        starts.append(max(0, n - window_len))
    B = len(starts)
    sf = np.zeros((B, window_len, 18), dtype=np.float32); pit = np.full((B, window_len), 60, dtype=np.int64); pm = np.ones((B, window_len), dtype=bool)
    for k, st in enumerate(starts):
        en = min(n, st + window_len); L = en - st
        sf[k, :L] = it["score_feats"][st:en]; pit[k, :L] = it["pitches"][st:en]; pm[k, :L] = False
    ctx_t = torch.from_numpy(np.broadcast_to(ctx[None, :], (B, len(ctx))).copy()).to(device)
    src_t = torch.zeros(B, dtype=torch.long, device=device)
    acc = {k: np.zeros((n,) + vshape, dtype=np.float64) for k, vshape in {"hold": (), "onset": (), "release": (), "dur": (N_DUR_BINS,), "dep": (5,)}.items()}
    cnt = np.zeros(n, dtype=np.float64)
    bs = 32
    for b0 in range(0, B, bs):
        b1 = min(B, b0 + bs)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=torch.float16):
            out = model(torch.from_numpy(sf[b0:b1]).to(device), torch.from_numpy(pit[b0:b1]).to(device), ctx_t[b0:b1], src_t[b0:b1], torch.from_numpy(pm[b0:b1]).to(device))
        hp = torch.sigmoid(out["hold_logit"].float()).cpu().numpy(); op = torch.sigmoid(out["onset_logit"].float()).cpu().numpy(); rp = torch.sigmoid(out["release_logit"].float()).cpu().numpy()
        du = torch.softmax(out["duration_logits"].float(), -1).cpu().numpy(); dp = torch.softmax(out["depth_logits"].float(), -1).cpu().numpy()
        for kk in range(b1 - b0):
            st = starts[b0 + kk]; en = min(n, st + window_len); L = en - st
            w = np.ones(L, dtype=np.float64)
            if st > 0: w[:16] *= np.linspace(0.25, 1.0, min(16, L))
            if en < n: w[-16:] *= np.linspace(1.0, 0.25, min(16, L))
            acc["hold"][st:en] += hp[kk, :L] * w; acc["onset"][st:en] += op[kk, :L] * w; acc["release"][st:en] += rp[kk, :L] * w
            acc["dur"][st:en] += du[kk, :L] * w[:, None]; acc["dep"][st:en] += dp[kk, :L] * w[:, None]; cnt[st:en] += w
    cnt = np.maximum(cnt, 1e-6)
    return {"hold_prob": (acc["hold"] / cnt).astype(np.float32), "onset_prob": (acc["onset"] / cnt).astype(np.float32), "release_prob": (acc["release"] / cnt).astype(np.float32), "dur_probs": (acc["dur"] / cnt[:, None]).astype(np.float32), "depth_probs": (acc["dep"] / cnt[:, None]).astype(np.float32)}


def smooth_prob(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64).copy()
    if len(y) >= 3:
        y = 0.2 * np.r_[y[0], y[:-1]] + 0.6 * y + 0.2 * np.r_[y[1:], y[-1]]
    return y


def bridge_false_gaps(active: np.ndarray, onsets: np.ndarray, max_gap_beats: float) -> np.ndarray:
    out = active.copy(); i = 0; n = len(out)
    while i < n:
        if out[i]: i += 1; continue
        j = i
        while j < n and not out[j]: j += 1
        if i > 0 and j < n and float(onsets[j - 1] - onsets[i]) <= max_gap_beats:
            out[i:j] = True
        i = j
    return out


def first_false_indices(active: np.ndarray) -> np.ndarray:
    n = len(active); out = np.full(n, n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        out[i] = i if not active[i] else (out[i + 1] if i + 1 < n else n)
    return out


def train_duration_samples() -> np.ndarray:
    if "train_dwell_samples" not in G:
        with open(CACHE_PATH, "rb") as f:
            cache = pickle.load(f)
        G["train_dwell_samples"] = np.array([min(32.0, e - s) for it in cache["train"] for s, e, _d in it["ref_segs"]], dtype=np.float64)
    return G["train_dwell_samples"]


def duration_sample(dp: np.ndarray, mode: str, rng: np.random.Generator) -> float:
    if mode == "empirical_train":
        return float(rng.choice(train_duration_samples()))
    dp = dp / max(float(dp.sum()), 1e-9)
    if mode == "expected":
        return float(np.sum(dp * DUR_BIN_CENTERS))
    if mode == "argmax":
        return float(DUR_BIN_CENTERS[int(np.argmax(dp))])
    bi = int(rng.choice(len(dp), p=dp))
    if mode == "center":
        return float(DUR_BIN_CENTERS[bi])
    return float(rng.uniform(DUR_BIN_EDGES[bi], DUR_BIN_EDGES[bi + 1]))


def train_depth_bin_samples() -> List[np.ndarray]:
    if "train_depth_bins" not in G:
        raw_path = OUTPUTS_DIR / "pedal_raw_active_depths_train_val.pkl"
        if not raw_path.exists():
            raise FileNotFoundError(f"run scripts/27_pedal_depth_validation_diagnosis.py first to build {raw_path}")
        with open(raw_path, "rb") as f:
            raw = pickle.load(f)
        with open(CACHE_PATH, "rb") as f:
            cache = pickle.load(f)
        train_all = np.concatenate([np.asarray(raw[it["id"]], dtype=np.float64) for it in cache["train"] if len(raw[it["id"]])])
        bins = []
        for bi in range(5):
            lo, hi = DEPTH_BIN_EDGES[bi], DEPTH_BIN_EDGES[bi + 1]
            vals = train_all[(train_all >= lo) & (train_all < hi)]
            bins.append(vals if len(vals) else np.array([DEPTH_BIN_CENTERS[bi]], dtype=np.float64))
        G["train_depth_bins"] = bins
    return G["train_depth_bins"]


def depth_sample(dp: np.ndarray, mode: str, rng: np.random.Generator) -> float:
    dp = dp / max(float(dp.sum()), 1e-9)
    if mode == "argmax_center":
        return float(DEPTH_BIN_CENTERS[int(np.argmax(dp))])
    if mode == "expected":
        return float(np.sum(dp * DEPTH_BIN_CENTERS))
    if mode.startswith("sample_empirical_g"):
        # Validation-calibrated power/mixture form: sample_empirical_g<gamma>_m<mix>.
        rest = mode[len("sample_empirical_g"):]
        gs, ms = rest.split("_m", 1)
        gamma, mix = float(gs), float(ms)
        if gamma != 1.0:
            dp = dp ** gamma
            dp = dp / max(float(dp.sum()), 1e-9)
        if mix > 0.0:
            hist = np.array([len(x) for x in train_depth_bin_samples()], dtype=np.float64)
            hist = hist / max(float(hist.sum()), 1e-9)
            dp = (1.0 - mix) * dp + mix * hist
            dp = dp / max(float(dp.sum()), 1e-9)
        bi = int(rng.choice(len(dp), p=dp))
        return float(rng.choice(train_depth_bin_samples()[bi]))
    bi = int(rng.choice(len(dp), p=dp))
    if mode == "sample_empirical":
        return float(rng.choice(train_depth_bin_samples()[bi]))
    return float(rng.uniform(DEPTH_BIN_EDGES[bi], min(127.0, DEPTH_BIN_EDGES[bi + 1] - 0.1)))


def decode_segments(item: Dict[str, Any], pr: Dict[str, np.ndarray], cfg: Dict[str, Any], seed: int) -> List[Tuple[float, float, float]]:
    on = np.asarray(item["score_onsets"], dtype=np.float64); n = len(on)
    hp = smooth_prob(pr["hold_prob"]); active0 = hp >= cfg["tau_hold"]
    active = bridge_false_gaps(active0, on, cfg["bridge_gap"]) if cfg["bridge_gap"] > 0 else active0
    ff = first_false_indices(active)
    sp = np.asarray(pr["onset_prob"], dtype=np.float64)
    rng_duration = np.random.default_rng(seed)
    rng_depth = np.random.default_rng(seed + 1000003)
    out: List[Tuple[float, float, float]] = []
    i = 0
    while i < n:
        while i < n and not active[i]: i += 1
        if i >= n: break
        si = i; sb = float(on[si])
        dur = duration_sample(np.asarray(pr["dur_probs"][si], dtype=np.float64), cfg["duration_mode"], rng_duration) * cfg["dur_scale"] + cfg["dur_bias"]
        dur = float(np.clip(dur, 0.15, 32.0)); end = sb + dur
        if cfg["tau_onset"] < 1.0:
            j0 = int(np.searchsorted(on, sb + cfg["min_before_split"]))
            j1 = min(n, int(np.searchsorted(on, end)))
            if j1 > j0:
                cand = []
                for j in range(j0, j1):
                    if sp[j] >= cfg["tau_onset"] and (j + 1 >= n or sp[j] >= sp[j - 1]): cand.append(j)
                if cand:
                    j = max(cand, key=lambda q: sp[q]) if cfg["onset_pick"] == "strongest" else cand[0]
                    end = max(sb + 0.15, float(on[j]) - cfg["repress_gap"])
        joff = int(ff[si])
        active_end = float(on[joff - 1] if joff > 0 else on[si]) + cfg["end_pad"]
        end = min(end, active_end)
        if end - sb >= 0.15:
            ei = min(n - 1, int(np.searchsorted(on, end)))
            dd = np.asarray(pr["depth_probs"][si:max(si + 1, ei + 1)], dtype=np.float64).mean(axis=0)
            dep = depth_sample(dd, cfg["depth_mode"], rng_depth)
            out.append((sb, float(end), dep))
        ni = int(np.searchsorted(on, end + cfg["repress_gap"]))
        i = max(ni, i + 1)
    if not out and cfg.get("fallback_single", False) and n > 0:
        si = int(np.argmax(hp))
        sb = float(on[si])
        dur = duration_sample(np.asarray(pr["dur_probs"][si], dtype=np.float64), cfg["duration_mode"], rng_duration) * cfg["dur_scale"] + cfg["dur_bias"]
        end = min(float(on[-1]) + cfg["end_pad"], sb + float(np.clip(dur, 0.15, 32.0)))
        if end - sb >= 0.15:
            dd = np.asarray(pr["depth_probs"][si], dtype=np.float64)
            dep = depth_sample(dd, cfg["depth_mode"], rng_depth)
            out.append((sb, float(end), dep))
    return out


def merge_len(segs: List[Tuple[float, float, float]]) -> float:
    if not segs: return 0.0
    ss = sorted((float(s), float(e)) for s, e, _ in segs)
    total = 0.0; cs, ce = ss[0]
    for s, e in ss[1:]:
        if s <= ce: ce = max(ce, e)
        else: total += ce - cs; cs, ce = s, e
    return total + ce - cs


def interval_score(pred: List[Tuple[float, float, float]], ref: List[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    a = sorted((float(s), float(e)) for s, e, _ in pred); b = sorted((float(s), float(e)) for s, e, _ in ref)
    i = j = 0; inter = 0.0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0]); hi = min(a[i][1], b[j][1])
        if hi > lo: inter += hi - lo
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    la, lb = merge_len(pred), merge_len(ref); union = la + lb - inter
    iou = 1.0 if union <= 0 else inter / union
    if pred and ref:
        ps = np.array([x[0] for x in pred]); pe = np.array([x[1] for x in pred])
        serr = float(np.median([min(4.0, float(np.min(np.abs(ps - z[0])))) for z in ref]))
        eerr = float(np.median([min(4.0, float(np.min(np.abs(pe - z[1])))) for z in ref]))
    else: serr = eerr = 4.0
    return float(iou), serr, eerr


def weighted_hist_jsd(a: List[Tuple[float, float]], b: List[Tuple[float, float]], bins: np.ndarray) -> float:
    def wh(x):
        h = np.zeros(len(bins) - 1, dtype=np.float64)
        for v, w in x:
            bi = int(np.searchsorted(bins, v, side="right") - 1)
            if 0 <= bi < len(h): h[bi] += max(0.0, float(w))
        s = h.sum(); return h / s if s > 0 else h
    p, q = wh(a), wh(b)
    if p.sum() == 0 and q.sum() == 0: return 0.0
    m = 0.5 * (p + q)
    def kl(x, y):
        mask = (x > 0) & (y > 0)
        return float(np.sum(x[mask] * np.log(x[mask] / y[mask])))
    return float(np.sqrt(max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))))


def score_segments(item: Dict[str, Any], pred: List[Tuple[float, float, float]], dwell_bins: np.ndarray, depth_bins: np.ndarray) -> Dict[str, float]:
    ref = item["ref_segs"]
    iou, serr, eerr = interval_score(pred, ref)
    pd = np.clip(np.array([e - s for s, e, _ in pred], dtype=np.float64), 0, 32)
    rd = np.clip(np.array([e - s for s, e, _ in ref], dtype=np.float64), 0, 32)
    dwell = 0.0 if len(pd) == 0 and len(rd) == 0 else float(js_divergence_hist(pd, rd, dwell_bins))
    pw = [(d, max(0.0, e - s)) for s, e, d in pred if d >= 32.0]
    rw = [(d, max(0.0, e - s)) for s, e, d in ref if d >= 32.0]
    depth = weighted_hist_jsd(pw, rw, depth_bins)
    return {"iou": iou, "start_err": serr, "end_err": eerr, "dwell_jsd": dwell, "depth_jsd": depth, "n_pred": float(len(pred)), "coverage": merge_len(pred) / max(1e-6, item["b1"] - item["b0"])}


def validation_sweep(model: PedalSegmentTransformer, val_items: List[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    pred_cache = OUTPUTS_DIR / "pedal_segment_head_val_predictions_v2.pkl"
    if pred_cache.exists():
        with pred_cache.open("rb") as f: preds = pickle.load(f)
    else:
        preds = [predict_piece(model, it, device) for it in val_items]
        with pred_cache.open("wb") as f: pickle.dump(preds, f, protocol=pickle.HIGHEST_PROTOCOL)
    dwell_bins = np.concatenate([[0.0], np.geomspace(0.05, 32.0, 20)])
    depth_bins = np.linspace(32.0, 128.0, 21)
    configs = []
    for tau_hold in [0.45, 0.55, 0.65]:
        for bridge in [0.0, 0.35]:
            for tau_onset in [0.55, 0.7, 1.1]:
                for duration_mode in ["expected", "sample", "center"]:
                    configs.append({"tau_hold": tau_hold, "bridge_gap": bridge, "tau_onset": tau_onset, "duration_mode": duration_mode, "depth_mode": "sample_uniform", "dur_scale": 1.0, "dur_bias": 0.0, "repress_gap": 0.15, "end_pad": 0.15, "min_before_split": 0.75, "onset_pick": "strongest"})
    rows = []
    for ci, cfg in enumerate(configs):
        per = []
        for ii, (it, pr) in enumerate(zip(val_items, preds)):
            segs = decode_segments(it, pr, cfg, DEFAULT_SEED + 9000 + ci * 1000 + ii)
            per.append(score_segments(it, segs, dwell_bins, depth_bins))
        row = dict(cfg)
        for k in ["iou", "start_err", "end_err", "dwell_jsd", "depth_jsd", "n_pred", "coverage"]:
            row[k] = float(np.mean([x[k] for x in per]))
        rows.append(row)
    rows_sorted = sorted(rows, key=lambda r: (r["dwell_jsd"] + 0.5 * r["depth_jsd"] - 0.15 * r["iou"]))
    return {"n_configs": len(rows), "rows": rows, "top_joint": rows_sorted[:10], "top_dwell": sorted(rows, key=lambda r: r["dwell_jsd"])[:10]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    t0 = time.time(); seed_everything(DEFAULT_SEED)
    cache = build_item_cache()
    build_train_windows(cache["train"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.skip_train and CKPT_PATH.exists():
        model = PedalSegmentTransformer().to(device)
        model.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=False)["model_state"]); model.eval()
    else:
        model = train_model(args.epochs, args.batch_size, args.lr)
    sweep = validation_sweep(model, cache["val"], device)
    out = {"wall_clock_sec": round(time.time() - t0, 2), "script": "scripts/23_pedal_segment_representation.py", "checkpoint": str(CKPT_PATH), "split": "harness/asap_split_v1.json; train/val only, zero test use", "device": str(device), "fp16_grad_scaler": device.type == "cuda", "n_train_items": len(cache["train"]), "n_val_items": len(cache["val"]), "validation_sweep": sweep}
    RESULT_PATH.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"top_joint": sweep["top_joint"][:3], "top_dwell": sweep["top_dwell"][:3]}, indent=2), flush=True)
    print(f"wrote {RESULT_PATH}", flush=True)


if __name__ == "__main__":
    main()
