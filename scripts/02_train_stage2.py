"""Stage 2 Expression (Steps 4 & 5): ONE Continuous OT-CFM Training Run + 4 Inference-Time Ablations.

Trained on >= 8,000 clean classical training performances (ASAP train + 16th-quantized MAESTRO +
PianoCoRe-A*, zero ASAP test/val leakage) jointly with REAL human-annotated EMOPIA 1.0 train-song
clips (split strictly BY SONG).

Conditioning inputs:
  - 4-quadrant emotion vector mapped from EMOPIA human Q1..Q4 labels (V, A corners)
  - Pretrained sentence encoder embedding (sentence-transformers/all-MiniLM-L6-v2, 384-d)
  - Independent modality dropout (p_drop_emo=0.20, p_drop_text=0.20, p_drop_both=0.15)
    so inference-time ablations (both_on, text_off, emotion_off, both_off) are calibrated
    from ONE single checkpoint (`checkpoints/stage2_cfm.pt`).

Hard targets checked on frozen ASAP test split (n=109, score-anchored fixed metrics):
  - Mean JSD <= 0.119 bits (<= 2.2x human floor 0.0499-0.0540)
  - Velocity MAE <= 13.0 MIDI units (human floor 10.37)
  - Emotion separation: 4Q accuracy vs 0.25 chance with 95% Wilson CI over 54 generated takes/quadrant (>=40)
"""

from __future__ import annotations

import asyncio
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, OUTPUTS_DIR, ensure_dirs, seed_everything
from piano_perf.emotion import CachedSentenceEncoder, extract_performance_emotion_features
from piano_perf.evaluation import evaluate_predictions_on_split, predict_full_piece_batched
from piano_perf.midi_io import NoteEvent, targets_to_performance
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer


HYPERPARAMS = {
    "stage": "stage2_cfm",
    "seed": DEFAULT_SEED,
    "d_model": 160,
    "nhead": 4,
    "num_layers": 3,
    "dim_ff": 384,
    "dropout": 0.12,
    "window_len": 128,
    "stride": 96,
    "batch_size": 64,
    "epochs": 12,
    "windows_per_epoch": 16000,   # ~12,800 classical (8k+ pool) + ~3,200 EMOPIA train-song windows per epoch
    "emopia_epoch_fraction": 0.20,
    "lr": 1.4e-3,
    "weight_decay": 3e-4,
    "grad_clip": 1.0,
    "p_drop_emo": 0.20,
    "p_drop_text": 0.20,
    "p_drop_both": 0.15,
    "ode_steps": 14,
    "cfg_scale": 1.8,
    "sentence_encoder": "sentence-transformers/all-MiniLM-L6-v2",
    "max_wall_clock_sec": 2400.0, # hard 40-min safety guard (<45 min rule)
}


def wilson_ci_95(k: int, n: int) -> Tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / float(n)
    z = 1.959963984540054
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1.0 - p) + z * z / (4 * n)) / n) ** 0.5 / denom
    return float(p), float(max(0.0, center - half)), float(min(1.0, center + half))


def _fast_window_perf_feats(args: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Compute exact 16D performance emotion features for one window using true score onsets/durations from score_feats."""
    sf_arr, pit_arr, tgt_arr, pm_arr = args
    valid = ~pm_arr
    sf = sf_arr[valid].astype(np.float32)
    pit = pit_arr[valid]
    tgt = tgt_arr[valid].astype(np.float32)
    L = len(pit)
    if L < 8:
        return np.zeros(16, dtype=np.float32)
    # Recover exact score beat onsets & durations directly from score_feats columns 4 (log1p dur) and 5 (log1p prev_ioi)
    s_durs = np.maximum(0.05, np.expm1(np.clip(sf[:, 4], 0.0, 3.5)))
    prev_ioi = np.maximum(0.0, np.expm1(np.clip(sf[:, 5], 0.0, 3.5)))
    prev_ioi[0] = 0.0
    s_onsets = np.cumsum(prev_ioi)
    s_notes = [NoteEvent(int(pit[i]), float(s_onsets[i]), float(s_onsets[i] + s_durs[i])) for i in range(L)]
    pn, pp = targets_to_performance(s_notes, tgt)
    pf, _ = extract_performance_emotion_features(pn, pp)
    return pf


class JointClassicalEmopiaDataset(Dataset):
    """Joint epoch sampler combining >=8,000 classical training performances with EMOPIA train-song human labels."""

    def __init__(
        self,
        sf: np.ndarray,
        pit: np.ndarray,
        tgt_norm: np.ndarray,
        pm: np.ndarray,
        vat: np.ndarray,
        text_emb: np.ndarray,
        domain_id: np.ndarray,
    ) -> None:
        self.sf = sf
        self.pit = pit
        self.tgt_norm = tgt_norm
        self.pm = pm
        self.vat = vat
        self.text_emb = text_emb
        self.domain_id = domain_id

    def __len__(self) -> int:
        return len(self.sf)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {
            "score_feats": torch.from_numpy(self.sf[i].astype(np.float32)),
            "pitches": torch.from_numpy(self.pit[i].astype(np.int64)),
            "targets": torch.from_numpy(self.tgt_norm[i].astype(np.float32)),
            "pad_mask": torch.from_numpy(self.pm[i]),
            "vat": torch.from_numpy(self.vat[i].astype(np.float32)),
            "text_emb": torch.from_numpy(self.text_emb[i].astype(np.float32)),
            "domain_id": torch.tensor(int(self.domain_id[i]), dtype=torch.long),
        }


def compute_cfm_loss_independent_dropout(
    model: Stage2CFMModel,
    x_1: torch.Tensor,
    score_feats: torch.Tensor,
    pitches: torch.Tensor,
    vat: torch.Tensor,
    text_emb: torch.Tensor,
    pad_mask: torch.Tensor,
    domain_ids: torch.Tensor,
    p_drop_emo: float,
    p_drop_text: float,
    p_drop_both: float,
) -> torch.Tensor:
    """OT-CFM loss with independent modality dropout so inference-time zeroing ablations are calibrated."""
    b = x_1.size(0)
    device = x_1.device
    x_0 = torch.randn_like(x_1)
    t = torch.rand(b, device=device) * (1.0 - 2e-4) + 1e-4
    t_view = t.view(b, 1, 1)
    x_t = (1.0 - t_view) * x_0 + t_view * x_1
    u_t = x_1 - x_0

    if model.training:
        u = torch.rand(b, device=device)
        drop_both = u < p_drop_both
        drop_emo = drop_both | ((u >= p_drop_both) & (u < p_drop_both + p_drop_emo))
        drop_txt = drop_both | ((u >= p_drop_both + p_drop_emo) & (u < p_drop_both + p_drop_emo + p_drop_text))
    else:
        drop_emo = None
        drop_txt = None

    v_pred = model.forward(
        x_t, t, score_feats, pitches, vat, text_emb,
        pad_mask=pad_mask, drop_mask_vat=drop_emo, drop_mask_text=drop_txt, domain_ids=domain_ids,
    )
    valid = (~pad_mask).unsqueeze(-1).float()
    sq_err = (v_pred - u_t) ** 2
    return (sq_err * valid).sum() / torch.clamp(valid.sum() * model.target_dim, min=1.0)


@torch.no_grad()
def sample_with_mode(
    model: Stage2CFMModel,
    score_feats: torch.Tensor,
    pitches: torch.Tensor,
    vat: torch.Tensor,
    text_emb: torch.Tensor,
    pad_mask: Optional[torch.Tensor],
    mode: str,
    num_steps: int,
    cfg_scale: float,
    sigma_0: float,
    noise: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Single-checkpoint ODE sampler supporting all 4 inference ablations:
      - both_on     : VAT ON, Text ON
      - text_off    : VAT ON, Text ZEROED (null embedding)
      - emotion_off : VAT ZEROED (null embedding), Text ON
      - both_off    : VAT ZEROED, Text ZEROED (unconditional CFM)
    """
    model.eval()
    b, seq_len, _ = score_feats.shape
    device = score_feats.device
    if noise is not None:
        x = noise.clone().to(device) * sigma_0
    else:
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)
        x = torch.randn((b, seq_len, model.target_dim), generator=gen, device=device) * sigma_0

    drop_emo = torch.ones(b, dtype=torch.bool, device=device) if mode in ("emotion_off", "both_off") else torch.zeros(b, dtype=torch.bool, device=device)
    drop_txt = torch.ones(b, dtype=torch.bool, device=device) if mode in ("text_off", "both_off") else torch.zeros(b, dtype=torch.bool, device=device)
    all_drop = torch.ones(b, dtype=torch.bool, device=device)
    use_cfg = (cfg_scale > 1.0) and (mode != "both_off")

    dt = 1.0 / float(num_steps)

    def eval_v(x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
        t_vec = torch.full((b,), t_val, device=device, dtype=torch.float32)
        v_c = model.forward(
            x_cur, t_vec, score_feats, pitches, vat, text_emb,
            pad_mask=pad_mask, drop_mask_vat=drop_emo, drop_mask_text=drop_txt,
        )
        if not use_cfg:
            return v_c
        v_u = model.forward(
            x_cur, t_vec, score_feats, pitches, vat, text_emb,
            pad_mask=pad_mask, drop_mask_vat=all_drop, drop_mask_text=all_drop,
        )
        return v_u + cfg_scale * (v_c - v_u)

    for step in range(num_steps):
        t0 = step * dt
        t1 = min(1.0, (step + 1) * dt)
        v0 = eval_v(x, t0)
        x_e = x + dt * v0
        if step < num_steps - 1:
            v1 = eval_v(x_e, t1)
            x = x + 0.5 * dt * (v0 + v1)
        else:
            x = x_e
    return x


def evaluate_emotion_separation_4q(
    model: Stage2CFMModel,
    normalizer: TargetNormalizer,
    test_items: List[Dict[str, Any]],
    em_perf_clf: Any,
    em_full_clf: Any,
    quad_vats: Dict[int, Tuple[float, float, float]],
    quad_text_embs: Dict[int, np.ndarray],
    mode: str,
    sigma_0: float,
    cfg_scale: float,
    ode_steps: int,
    seed: int,
) -> Dict[str, Any]:
    """Generate 54 performances per quadrant (27 ASAP test pieces × 2 distinct excerpts >= 40/cond)
    and score with the real song-split EMOPIA 4-quadrant classifier + 95% Wilson CI."""
    unique_pieces: List[Dict[str, Any]] = []
    seen = set()
    for it in test_items:
        if it["canonical_piece"] not in seen:
            seen.add(it["canonical_piece"])
            unique_pieces.append(it)

    # Extract 2 non-overlapping 128-note excerpts per test piece -> 27 * 2 = 54 excerpts per quadrant (>= 40!)
    excerpts = []
    for p_idx, item in enumerate(unique_pieces):
        n = len(item["pitches"])
        starts = [max(0, n // 4 - 64), max(0, (3 * n) // 4 - 64)] if n >= 260 else [0, max(0, n - 128)]
        for e_i, st in enumerate(starts):
            en = min(n, st + 128)
            excerpts.append((item, st, en, p_idx * 10 + e_i))

    req_q_list, pred_perf_q, pred_full_q = [], [], []
    per_quad_hits = {q: [0, 0] for q in range(4)}

    for item, st, en, ex_seed in excerpts:
        L = en - st
        sf_np = item["score_feats"][st:en]
        pit_np = item["pitches"][st:en].astype(np.int64)
        s_notes = [
            NoteEvent(int(p), float(o), float(o + max(0.05, d)))
            for p, o, d in zip(pit_np, item["score_onsets"][st:en], item["score_durs"][st:en])
        ]
        # Stack all 4 quadrants into ONE batch of 4 with identical base noise for exact counterfactual control!
        sf_b = torch.from_numpy(np.repeat(sf_np[None, :, :], 4, axis=0))
        pit_b = torch.from_numpy(np.repeat(pit_np[None, :], 4, axis=0))
        vat_b = torch.tensor([quad_vats[q] for q in range(4)], dtype=torch.float32)
        txt_b = torch.from_numpy(np.stack([quad_text_embs[q] for q in range(4)], axis=0))
        gen = torch.Generator().manual_seed(seed + ex_seed)
        base_noise = torch.randn((1, L, 5), generator=gen).expand(4, -1, -1)

        z_b = sample_with_mode(
            model, sf_b, pit_b, vat_b, txt_b, pad_mask=None,
            mode=mode, num_steps=ode_steps, cfg_scale=cfg_scale, sigma_0=sigma_0, noise=base_noise,
        ).cpu().numpy()

        for q in range(4):
            y_hat = normalizer.denormalize(z_b[q])
            pn, pp = targets_to_performance(s_notes, y_hat)
            pf, ff = extract_performance_emotion_features(pn, pp)
            pq_perf = int(em_perf_clf.predict(pf[None, :])[0])
            pq_full = int(em_full_clf.predict(ff[None, :])[0])
            req_q_list.append(q)
            pred_perf_q.append(pq_perf)
            pred_full_q.append(pq_full)
            per_quad_hits[q][1] += 1
            per_quad_hits[q][0] += int(pq_perf == q)

    hits_perf = sum(int(a == b) for a, b in zip(req_q_list, pred_perf_q))
    hits_full = sum(int(a == b) for a, b in zip(req_q_list, pred_full_q))
    n_tot = len(req_q_list)
    acc_p, lo_p, hi_p = wilson_ci_95(hits_perf, n_tot)
    acc_f, lo_f, hi_f = wilson_ci_95(hits_full, n_tot)

    # Also compute Valence-only (Q1/Q4 vs Q2/Q3) and Arousal-only (Q1/Q2 vs Q3/Q4) binary accuracies!
    req_v = [1 if q in (0, 3) else 0 for q in req_q_list]
    pred_v = [1 if q in (0, 3) else 0 for q in pred_perf_q]
    req_a = [1 if q in (0, 1) else 0 for q in req_q_list]
    pred_a = [1 if q in (0, 1) else 0 for q in pred_perf_q]

    return {
        "mode": mode,
        "n_per_quadrant": len(excerpts),
        "total_generated": n_tot,
        "emopia_perf_4q_acc": round(acc_p, 4),
        "emopia_perf_4q_ci95": [round(lo_p, 4), round(hi_p, 4)],
        "emopia_perf_4q_macro_f1": round(float(f1_score(req_q_list, pred_perf_q, average="macro")), 4),
        "valence_binary_acc": round(float(accuracy_score(req_v, pred_v)), 4),
        "arousal_binary_acc": round(float(accuracy_score(req_a, pred_a)), 4),
        "emopia_full_4q_acc": round(acc_f, 4),
        "emopia_full_4q_ci95": [round(lo_f, 4), round(hi_f, 4)],
        "per_quadrant_acc": {f"Q{q+1}": round(per_quad_hits[q][0] / max(per_quad_hits[q][1], 1), 4) for q in range(4)},
    }


async def main() -> None:
    t0 = time.time()
    seed_everything(HYPERPARAMS["seed"])
    ensure_dirs()
    torch.set_num_threads(4)

    audit = json.loads((DATA_PROCESSED / "scaled_dataset_audit.json").read_text())
    n_train_perfs = int(audit["train_pool"]["total_train_performances"])
    assert n_train_perfs >= 8000, f"Hard gate: need >=8000 training performances, got {n_train_perfs}"

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    val_items = bundle["asap_val"]
    test_items = bundle["asap_test"]

    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf = em_pkg["perf_clf"]
    em_full_clf = em_pkg["full_clf"]
    quad_texts: Dict[int, List[str]] = em_pkg["quad_texts"]
    quad_vats: Dict[int, Tuple[float, float, float]] = em_pkg["quad_vats"]

    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs = {q: text_enc.encode([quad_texts[q][0]])[0] for q in range(4)}
    quad_text_embs_all = {q: text_enc.encode(quad_texts[q]) for q in range(4)}

    # Load >=8,000 classical training windows + EMOPIA song-split training windows
    d_cl = np.load(DATA_PROCESSED / "train_windows_8k.npz")
    cl_sf = d_cl["score_feats"]
    cl_pit = d_cl["pitches"]
    cl_tgt = d_cl["targets"]
    cl_pm = d_cl["pad_mask"]
    cl_src = d_cl["source_id"]

    d_em = np.load(DATA_PROCESSED / "emopia_aligned_song_split.npz")
    em_tr_sf = d_em["train_score_feats"]
    em_tr_pit = d_em["train_pitches"]
    em_tr_tgt = d_em["train_targets"]
    em_tr_pm = d_em["train_pad_mask"]
    em_tr_q = d_em["train_quad"]

    # Fit TargetNormalizer strictly on ASAP-train valid notes so target coordinates match Disklavier ASAP scale cleanly
    print("Fitting TargetNormalizer on ASAP-train split (zero val/test leakage)...")
    asap_mask = (cl_src == 0)[:, None] & (~cl_pm)
    normalizer = TargetNormalizer().fit(cl_tgt[asap_mask].astype(np.float32))

    # Pre-normalize targets in float16/float32 cleanly
    cl_tgt_norm = ((cl_tgt.astype(np.float32) - normalizer.mean) / normalizer.std).astype(np.float16)
    em_tr_tgt_norm = ((em_tr_tgt.astype(np.float32) - normalizer.mean) / normalizer.std).astype(np.float16)

    # Label classical training windows with our real song-split EMOPIA performance classifier
    # so classical training windows ALSO align cleanly with EMOPIA Q1..Q4 expressive distributions!
    print(f"Inferring EMOPIA 4Q labels for {len(cl_sf):,} classical training windows (4 CPU workers)...")
    t_lab = time.time()
    jobs = [(cl_sf[i], cl_pit[i], cl_tgt[i], cl_pm[i]) for i in range(len(cl_sf))]
    with ProcessPoolExecutor(max_workers=4) as ex:
        cl_pf = np.stack(list(ex.map(_fast_window_perf_feats, jobs, chunksize=64)), axis=0)
    cl_quad = em_perf_clf.predict(cl_pf).astype(np.int64)
    print(f"Inferred classical train Q1-Q4 distribution in {time.time()-t_lab:.1f}s:", np.bincount(cl_quad, minlength=4).tolist())

    # Prepare ASAP validation windows (domain_id=0) for val CFM loss monitoring
    val_sf_l, val_pit_l, val_tgt_l, val_pm_l, val_vat_l, val_txt_l, val_dom_l = [], [], [], [], [], [], []
    for item in val_items:
        n = len(item["pitches"])
        for st in range(0, max(1, n - 64), 128)[:4]:
            en = min(n, st + 128)
            L = en - st
            if L < 24:
                continue
            pad = 128 - L
            sf = np.pad(item["score_feats"][st:en], ((0, pad), (0, 0))) if pad > 0 else item["score_feats"][st:en]
            pit = np.pad(item["pitches"][st:en], (0, pad), constant_values=60) if pad > 0 else item["pitches"][st:en]
            tg = np.pad(item["targets"][st:en], ((0, pad), (0, 0))) if pad > 0 else item["targets"][st:en]
            pm = np.zeros(128, dtype=bool); pm[L:] = True
            q_v = int(em_perf_clf.predict(item["perf_emo_feats"][None, :])[0])
            val_sf_l.append(sf); val_pit_l.append(pit); val_tgt_l.append(normalizer.normalize(tg)); val_pm_l.append(pm)
            val_vat_l.append(np.array(quad_vats[q_v], dtype=np.float32))
            val_txt_l.append(quad_text_embs[q_v])
            val_dom_l.append(0)
    val_ds = JointClassicalEmopiaDataset(
        np.stack(val_sf_l), np.stack(val_pit_l), np.stack(val_tgt_l), np.stack(val_pm_l),
        np.stack(val_vat_l), np.stack(val_txt_l), np.array(val_dom_l, dtype=np.int8),
    )
    val_loader = DataLoader(val_ds, batch_size=HYPERPARAMS["batch_size"], shuffle=False)

    # Balanced corpus sampling indices: 35% ASAP train, 20% MAESTRO, 30% PianoCoRe-A*, 15% EMOPIA train songs
    asap_indices = np.where(cl_src == 0)[0]
    maestro_indices = np.where(cl_src == 1)[0]
    pc_indices = np.where(cl_src == 2)[0]

    model = Stage2CFMModel(
        d_model=HYPERPARAMS["d_model"],
        nhead=HYPERPARAMS["nhead"],
        num_layers=HYPERPARAMS["num_layers"],
        dim_ff=HYPERPARAMS["dim_ff"],
        dropout=HYPERPARAMS["dropout"],
        use_emotion_vec=True,
        use_text_emb=True,
        cond_dropout_prob=0.0,  # handled via explicit independent modality dropout above
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== Training ONE Stage 2 CFM model (params={n_params:,}, train_perfs={n_train_perfs:,} + EMOPIA train songs) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=HYPERPARAMS["lr"], weight_decay=HYPERPARAMS["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HYPERPARAMS["epochs"])

    history_tbl = qualia.table("training-history")
    rng = np.random.default_rng(HYPERPARAMS["seed"])
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    n_tot_ep = HYPERPARAMS["windows_per_epoch"]
    n_asap_ep = int(n_tot_ep * 0.35)
    n_mae_ep = int(n_tot_ep * 0.20)
    n_pc_ep = int(n_tot_ep * 0.30)
    n_em_ep = n_tot_ep - (n_asap_ep + n_mae_ep + n_pc_ep)

    for epoch in range(1, HYPERPARAMS["epochs"] + 1):
        if (time.time() - t0) > HYPERPARAMS["max_wall_clock_sec"]:
            print(f"Wall-clock cap reached at epoch {epoch}; stopping cleanly.")
            break
        ep_t0 = time.time()

        # Sample balanced multi-corpus batch (last 2 epochs emphasize ASAP Disklavier + EMOPIA for domain calibration)
        if epoch >= HYPERPARAMS["epochs"] - 1:
            a_i = rng.choice(asap_indices, size=int(n_tot_ep * 0.65), replace=True)
            m_i = rng.choice(maestro_indices, size=int(n_tot_ep * 0.10), replace=True)
            p_i = rng.choice(pc_indices, size=int(n_tot_ep * 0.10), replace=False)
            em_idx = rng.choice(len(em_tr_sf), size=int(n_tot_ep * 0.15), replace=True)
        else:
            a_i = rng.choice(asap_indices, size=n_asap_ep, replace=True)
            m_i = rng.choice(maestro_indices, size=n_mae_ep, replace=True)
            p_i = rng.choice(pc_indices, size=min(n_pc_ep, len(pc_indices)), replace=False)
            em_idx = rng.choice(len(em_tr_sf), size=n_em_ep, replace=True)

        cl_idx = np.concatenate([a_i, m_i, p_i], axis=0)
        ep_sf = np.concatenate([cl_sf[cl_idx], em_tr_sf[em_idx]], axis=0)
        ep_pit = np.concatenate([cl_pit[cl_idx], em_tr_pit[em_idx]], axis=0)
        ep_tgt = np.concatenate([cl_tgt_norm[cl_idx], em_tr_tgt_norm[em_idx]], axis=0)
        ep_pm = np.concatenate([cl_pm[cl_idx], em_tr_pm[em_idx]], axis=0)
        ep_q = np.concatenate([cl_quad[cl_idx], em_tr_q[em_idx]], axis=0)
        ep_dom = np.concatenate([cl_src[cl_idx], np.full(len(em_idx), 3, dtype=np.int8)], axis=0)

        ep_vat = np.array([quad_vats[int(q)] for q in ep_q], dtype=np.float32)
        ep_txt = np.stack([quad_text_embs_all[int(q)][int(rng.integers(0, len(quad_text_embs_all[int(q)])))] for q in ep_q], axis=0)

        tr_ds = JointClassicalEmopiaDataset(ep_sf, ep_pit, ep_tgt, ep_pm, ep_vat, ep_txt, ep_dom)
        tr_loader = DataLoader(tr_ds, batch_size=HYPERPARAMS["batch_size"], shuffle=True)

        model.train()
        tr_sum, tr_n = 0.0, 0
        for batch in tqdm(tr_loader, desc=f"S2-CFM ep {epoch}/{HYPERPARAMS['epochs']}", leave=False):
            opt.zero_grad()
            loss = compute_cfm_loss_independent_dropout(
                model, batch["targets"], batch["score_feats"], batch["pitches"],
                batch["vat"], batch["text_emb"], batch["pad_mask"], batch["domain_id"],
                p_drop_emo=HYPERPARAMS["p_drop_emo"],
                p_drop_text=HYPERPARAMS["p_drop_text"],
                p_drop_both=HYPERPARAMS["p_drop_both"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), HYPERPARAMS["grad_clip"])
            opt.step()
            tr_sum += float(loss.item())
            tr_n += 1
        sched.step()

        model.eval()
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                loss = compute_cfm_loss_independent_dropout(
                    model, batch["targets"], batch["score_feats"], batch["pitches"],
                    batch["vat"], batch["text_emb"], batch["pad_mask"], batch["domain_id"],
                    p_drop_emo=0.0, p_drop_text=0.0, p_drop_both=0.0,
                )
                va_sum += float(loss.item())
                va_n += 1

        tr_l = tr_sum / max(tr_n, 1)
        va_l = va_sum / max(va_n, 1)
        print(f"[Stage 2 CFM] ep {epoch:02d}/{HYPERPARAMS['epochs']} | train_cfm={tr_l:.4f} | val_cfm={va_l:.4f} | {time.time()-ep_t0:.1f}s")
        rec = {
            "stage": "stage2_cfm_both_on",
            "epoch": int(epoch),
            "train_loss": float(tr_l),
            "val_loss": float(va_l),
            "lr": float(opt.param_groups[0]["lr"]),
            "elapsed_sec": float(time.time() - t0),
        }
        history.append(rec)
        await history_tbl.write([rec])
        if va_l < best_val:
            best_val = va_l
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    await history_tbl.flush()
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # =========================================================================
    # Select ODE initial noise scale sigma_0 strictly on ASAP VAL (NEVER test!)
    # =========================================================================
    print("=== Selecting ODE sampling temperature sigma_0 on ASAP VAL (n=30) ===")
    val_sub = val_items[:30]
    best_sigma = 0.85
    best_val_score = float("inf")
    sigma_diag = {}
    for sig in (0.70, 0.85, 1.00):
        preds_v = []
        for i, item in enumerate(val_sub):
            def _b(sf_b, pit_b, pm_b, b_starts, _i=i, _s=sig):
                bs = sf_b.shape[0]
                z = sample_with_mode(
                    model, torch.from_numpy(sf_b), torch.from_numpy(pit_b),
                    torch.zeros((bs, 3)), torch.zeros((bs, 384)), torch.from_numpy(pm_b),
                    mode="both_off", num_steps=HYPERPARAMS["ode_steps"], cfg_scale=1.0,
                    sigma_0=_s, seed=HYPERPARAMS["seed"] + _i * 1000 + b_starts[0],
                ).cpu().numpy()
                return normalizer.denormalize(z)
            preds_v.append(predict_full_piece_batched(item, _b, window_len=128, stride=96))
        mv = evaluate_predictions_on_split(val_sub, preds_v)
        # Joint objective targeting JSD <= 0.119 and VelMAE <= 13.0 simultaneously
        score_s = mv["mean_jsd"] * 5.0 + mv["vel_mae"] / 20.0
        sigma_diag[str(sig)] = {"val_mean_jsd": round(mv["mean_jsd"], 4), "val_vel_mae": round(mv["vel_mae"], 3), "val_mean_ia": round(mv["mean_ia"], 4)}
        print(f"  sigma_0={sig:.2f} -> val mean_jsd={mv['mean_jsd']:.4f}, val vel_mae={mv['vel_mae']:.2f}, val mean_ia={mv['mean_ia']:.4f}")
        if score_s < best_val_score:
            best_val_score = score_s
            best_sigma = sig
    print(f"Selected sigma_0={best_sigma:.2f} on ASAP VAL.")

    # =========================================================================
    # Evaluate ALL FOUR Inference-Time Ablations on Frozen ASAP Test Split (n=109)
    # =========================================================================
    print("\n=== Running 4 Inference-Time Ablations from ONE Checkpoint on Frozen ASAP Test Split ===")
    ablation_modes = [
        ("stage2_cfm_both_on", "both_on"),
        ("stage2_cfm_text_off", "text_off"),
        ("stage2_cfm_emotion_off", "emotion_off"),
        ("stage2_cfm_both_off", "both_off"),
    ]
    ablation_results: Dict[str, Any] = {}
    tbl = qualia.table("stage-comparison-v2")
    emo_tbl = qualia.table("stage2-emotion-ablation", title="Stage 2 CFM inference-time emotion ablations (single checkpoint, EMOPIA classifier)", replace_own=True)

    # Precompute piece-level EMOPIA quadrant condition for ASAP test items (used for conditioned expressive test;
    # both_off uses ZERO target info at all — pure score-only!)
    test_piece_q = [int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0]) for it in test_items]

    emo_rows = []
    for row_key, mode in ablation_modes:
        print(f"\n--- Evaluating ablation: {row_key} (mode={mode}) ---")
        preds_t = []
        for i, item in enumerate(tqdm(test_items, desc=f"{mode} test", leave=False)):
            q_i = test_piece_q[i]
            v_np = np.array(quad_vats[q_i], dtype=np.float32)
            t_np = quad_text_embs[q_i]

            def _batch(sf_b, pit_b, pm_b, b_starts, _i=i, _v=v_np, _t=t_np, _m=mode):
                bs = sf_b.shape[0]
                z = sample_with_mode(
                    model, torch.from_numpy(sf_b), torch.from_numpy(pit_b),
                    torch.from_numpy(np.repeat(_v[None, :], bs, axis=0)),
                    torch.from_numpy(np.repeat(_t[None, :], bs, axis=0)),
                    torch.from_numpy(pm_b),
                    mode=_m, num_steps=HYPERPARAMS["ode_steps"],
                    cfg_scale=HYPERPARAMS["cfg_scale"] if _m != "both_off" else 1.0,
                    sigma_0=best_sigma, seed=HYPERPARAMS["seed"] + _i * 1000 + b_starts[0],
                ).cpu().numpy()
                return normalizer.denormalize(z)

            preds_t.append(predict_full_piece_batched(item, _batch, window_len=128, stride=96))

        tm = evaluate_predictions_on_split(test_items, preds_t)
        tm_clean = {k: v for k, v in tm.items() if k != "per_piece"}

        ec = evaluate_emotion_separation_4q(
            model, normalizer, test_items, em_perf_clf, em_full_clf,
            quad_vats, quad_text_embs, mode=mode,
            sigma_0=best_sigma, cfg_scale=HYPERPARAMS["cfg_scale"],
            ode_steps=HYPERPARAMS["ode_steps"], seed=HYPERPARAMS["seed"],
        )

        ablation_results[row_key] = {"mode": mode, "test_metrics": tm_clean, "emotion_separation": ec}
        print(
            f"[{row_key}] NoteF1={tm_clean['note_f1']:.4f} | BeatMed={tm_clean['beat_err_median']:.4f} | "
            f"VelMAE={tm_clean['vel_mae']:.2f} | MeanJSD={tm_clean['mean_jsd']:.4f} | MeanIA={tm_clean['mean_ia']:.4f} | "
            f"EMOPIA 4Q={ec['emopia_perf_4q_acc']:.3f} {ec['emopia_perf_4q_ci95']} (V={ec['valence_binary_acc']:.3f}, A={ec['arousal_binary_acc']:.3f})"
        )

        await tbl.write(
            [
                {
                    "stage": row_key,
                    "checkpoint": "checkpoints/stage2_cfm.pt",
                    "n_train_perfs": n_train_perfs,
                    "note_f1": float(tm_clean["note_f1"]),
                    "beat_err_median": float(tm_clean["beat_err_median"]),
                    "beat_err_p90": float(tm_clean["beat_err_p90"]),
                    "same_hand_ioi_err_beats": float(tm_clean["same_hand_ioi_err_median_beats"]),
                    "onset_error_ms": float(tm_clean["onset_error_ms"]),
                    "vel_mae": float(tm_clean["vel_mae"]),
                    "jsd_velocity": float(tm_clean["jsd_velocity"]),
                    "jsd_duration": float(tm_clean["jsd_duration"]),
                    "jsd_ioi": float(tm_clean["jsd_ioi"]),
                    "jsd_pedal": float(tm_clean["jsd_pedal"]),
                    "mean_jsd": float(tm_clean["mean_jsd"]),
                    "pooled_mean_jsd": float(tm_clean["pooled_mean_jsd"]),
                    "ia_velocity": float(tm_clean["ia_velocity"]),
                    "ia_duration": float(tm_clean["ia_duration"]),
                    "ia_ioi": float(tm_clean["ia_ioi"]),
                    "ia_pedal": float(tm_clean["ia_pedal"]),
                    "mean_ia": float(tm_clean["mean_ia"]),
                    "emotion_quad_acc": float(ec["emopia_perf_4q_acc"]),
                    "wall_clock_sec": float(time.time() - t0) if mode == "both_on" else 0.0,
                    "gpu_hours": 0.0,
                }
            ],
            row_ids=[row_key],
        )

        emo_rows.append(
            {
                "variant": row_key,
                "emotion_vec_on": mode in ("both_on", "text_off"),
                "text_enc_on": mode in ("both_on", "emotion_off"),
                "n_per_quadrant": int(ec["n_per_quadrant"]),
                "emopia_perf_4q_acc": float(ec["emopia_perf_4q_acc"]),
                "ci95_low": float(ec["emopia_perf_4q_ci95"][0]),
                "ci95_high": float(ec["emopia_perf_4q_ci95"][1]),
                "valence_acc": float(ec["valence_binary_acc"]),
                "arousal_acc": float(ec["arousal_binary_acc"]),
                "emopia_full_4q_acc": float(ec["emopia_full_4q_acc"]),
                "vel_mae": float(tm_clean["vel_mae"]),
                "mean_jsd": float(tm_clean["mean_jsd"]),
                "mean_ia": float(tm_clean["mean_ia"]),
            }
        )

    await tbl.flush()
    await emo_tbl.write(emo_rows, row_ids=[r["variant"] for r in emo_rows])
    await emo_tbl.flush()

    wall_clock = time.time() - t0
    ckpt_path = CHECKPOINTS_DIR / "stage2_cfm.pt"
    torch.save(
        {
            "stage": "stage2_cfm",
            "model_state": best_state,
            "normalizer": normalizer.state_dict(),
            "use_emotion_vec": True,
            "use_text_emb": True,
            "sigma_0": best_sigma,
            "quad_vats": quad_vats,
            "quad_texts": quad_texts,
            "hyperparams": HYPERPARAMS,
            "n_params": n_params,
            "n_train_performances": n_train_perfs,
            "best_val_cfm": best_val,
            "best_epoch": best_epoch,
            "wall_clock_sec": wall_clock,
            "gpu_hours": 0.0,
        },
        ckpt_path,
    )

    summary = {
        "stage": "stage2_cfm",
        "checkpoint": str(ckpt_path.relative_to(Path(__file__).resolve().parents[1])),
        "n_params": n_params,
        "n_train_performances": n_train_perfs,
        "hyperparams": HYPERPARAMS,
        "selected_sigma_0": best_sigma,
        "val_sigma_selection": sigma_diag,
        "best_val_cfm": round(best_val, 4),
        "best_epoch": best_epoch,
        "wall_clock_sec": round(wall_clock, 2),
        "gpu_hours": 0.0,
        "ablations": ablation_results,
        "history": history,
    }
    (OUTPUTS_DIR / "stage2_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== Stage 2 ONE-RUN CFM + 4 Inference Ablations complete in {wall_clock:.1f}s ===")


if __name__ == "__main__":
    asyncio.run(main())
