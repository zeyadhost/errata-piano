"""Closing Pass STEP 4: Stage 3 Reframed as Cost vs Benefit + Frozen-Backbone FiLM Residual Fix.

Pass One unfrozen Stage 3 dropped comparable_note_f1 from 0.8558 -> 0.7613 (-9.45 pp) and worsened
mean_jsd from 0.1577 -> 0.1918 (+0.0341) in exchange for 0.410 10-way performer ID.

Cheap Fix:
  - FREEZE 100% of the Pass Two Stage 2 backbone (`checkpoints/stage2_cfm_v2.pt`).
  - Train ONLY the recurrent GRU Affect module + zero-initialized gated FiLM residual
    (both AdaLN affect_cond injection and tiny velocity-field FiLM residual) with 20% null-affect replay.
  - Evaluate comparable_note_f1 (matched score notes, per-piece mean +/- SD across 26 test pieces),
    mean_jsd, JSD cost (delta vs frozen base), F1 cost, and 10-way LOPO performer ID (same protocol as Pass One).

DECISION GATE: Keep Stage 3 ONLY if comparable_note_f1 >= 0.83 OR JSD cost < 0.005 (and ID > chance).
               Otherwise report as "a tradeoff the paper does not recommend".
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DATA_RAW, DEFAULT_SEED, OUTPUTS_DIR, seed_everything
from piano_perf.emotion import CachedSentenceEncoder
from piano_perf.evaluation import (
    compute_comparable_timing_f1,
    compute_model_percentile_in_human_dist,
    item_to_score_notes,
    load_asap_score_alignment_map,
    predict_full_piece_batched,
)
from piano_perf.midi_io import compute_expressive_jsds, parse_midi_performance
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer
from piano_perf.models.stage3_affect import RecurrentAffectModule


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > 1e-8 and nb > 1e-8) else 0.0


class FrozenBackboneAffectFiLM(nn.Module):
    """Frozen Stage 2 v2 OT-CFM backbone + trainable GRU RecurrentAffectState + zero-init FiLM residual."""

    def __init__(self, frozen_cfm: Stage2CFMModel, num_performers: int, affect_dim: int = 32, phrase_len: int = 32):
        super().__init__()
        self.cfm = frozen_cfm
        for p in self.cfm.parameters():
            p.requires_grad = False

        self.affect = RecurrentAffectModule(
            num_performers=num_performers,
            score_dim=18,
            target_dim=5,
            affect_dim=affect_dim,
            d_model=frozen_cfm.d_model,
            phrase_len=phrase_len,
        )
        # Zero-initialized FiLM residual on the velocity field + small gate on AdaLN affect_cond!
        self.cond_gate = nn.Parameter(torch.tensor(0.15))
        self.film_head = nn.Sequential(
            nn.Linear(affect_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 10),  # 5 scale + 5 shift
        )
        nn.init.zeros_(self.film_head[-1].weight)
        nn.init.zeros_(self.film_head[-1].bias)
        self.id_classifier = nn.Linear(affect_dim, num_performers)

    def forward_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        score_feats: torch.Tensor,
        pitches: torch.Tensor,
        vat: torch.Tensor,
        text_emb: torch.Tensor,
        performer_id: torch.Tensor,
        pad_mask: torch.Tensor,
        prev_session_state: Optional[torch.Tensor] = None,
        disable_affect: bool = False,
        drop_mask_vat: Optional[torch.Tensor] = None,
        drop_mask_text: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = score_feats.shape
        dom = torch.zeros(B, dtype=torch.long, device=score_feats.device)
        if disable_affect:
            v = self.cfm.forward(
                x_t, t, score_feats, pitches, vat=vat, text_emb=text_emb,
                pad_mask=pad_mask, affect_cond=None, drop_mask_vat=drop_mask_vat,
                drop_mask_text=drop_mask_text, domain_ids=dom,
            )
            z_a = torch.zeros((B, 1, self.affect.affect_dim), device=score_feats.device)
            z_f = torch.zeros((B, self.affect.affect_dim), device=score_feats.device)
            return v, z_a, z_f

        aff_cond_seq, aff_states, final_st = self.affect.rollout(
            score_feats, vat, performer_id, prev_targets=None, prev_session_state=prev_session_state
        )
        v_base = self.cfm.forward(
            x_t, t, score_feats, pitches, vat=vat, text_emb=text_emb,
            pad_mask=pad_mask, affect_cond=self.cond_gate * aff_cond_seq,
            drop_mask_vat=drop_mask_vat, drop_mask_text=drop_mask_text, domain_ids=dom,
        )
        # Phrase-level FiLM residual expanded across window notes
        n_ph = aff_states.size(1)
        film = self.film_head(aff_states)  # (B, n_ph, 10)
        scale, shift = film.chunk(2, dim=-1)
        # Upsample phrase FiLM to token length L
        idx = torch.clamp((torch.arange(L, device=score_feats.device) // self.affect.phrase_len), 0, n_ph - 1)
        sc_tok = 0.25 * torch.tanh(scale[:, idx, :])
        sh_tok = 0.25 * torch.tanh(shift[:, idx, :])
        v_out = v_base * (1.0 + sc_tok) + sh_tok
        return v_out, aff_states, final_st

    @torch.no_grad()
    def sample_batch(
        self,
        normalizer: TargetNormalizer,
        sf_b: np.ndarray,
        pit_b: np.ndarray,
        pm_b: np.ndarray,
        v_np: np.ndarray,
        t_np: np.ndarray,
        pid: int,
        prev_st: Optional[torch.Tensor] = None,
        disable_affect: bool = False,
        num_steps: int = 12,
        cfg_scale: float = 1.60,
        sigma_0: float = 1.00,
        seed: int = 42,
    ) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        self.eval()
        B, L, _ = sf_b.shape
        sf_t = torch.from_numpy(sf_b); pit_t = torch.from_numpy(pit_b); pm_t = torch.from_numpy(pm_b)
        v_t = torch.from_numpy(np.repeat(v_np[None, :], B, axis=0))
        tx_t = torch.from_numpy(np.repeat(t_np[None, :], B, axis=0))
        pid_t = torch.full((B,), pid, dtype=torch.long)
        prev_b = prev_st.expand(B, -1) if prev_st is not None else None
        ones = torch.ones(B, dtype=torch.bool); zeros = torch.zeros(B, dtype=torch.bool)
        g = torch.Generator().manual_seed(seed)
        x = torch.randn((B, L, 5), generator=g) * sigma_0
        dt = 1.0 / num_steps
        last_a, last_f = None, None
        for s in range(num_steps):
            tv = torch.full((B,), (s + 0.5) * dt)
            vc, last_a, last_f = self.forward_velocity(
                x, tv, sf_t, pit_t, v_t, tx_t, pid_t, pm_t, prev_session_state=prev_b,
                disable_affect=disable_affect, drop_mask_vat=zeros, drop_mask_text=zeros,
            )
            if abs(cfg_scale - 1.0) > 1e-4:
                vu, _, _ = self.forward_velocity(
                    x, tv, sf_t, pit_t, v_t, tx_t, pid_t, pm_t, prev_session_state=prev_b,
                    disable_affect=disable_affect, drop_mask_vat=ones, drop_mask_text=ones,
                )
                vf = vu + cfg_scale * (vc - vu)
            else:
                vf = vc
            x = x + dt * vf
        return normalizer.denormalize(x.cpu().numpy()), last_a, last_f


class ASAPPerformerV2Dataset(Dataset):
    def __init__(self, items, norm, perf_vocab, em_clf, quad_vats, quad_txts, window_len=128, stride=96):
        self.rows = []
        for it in items:
            N = len(it["pitches"])
            pid = int(perf_vocab.get(it.get("performer_id", "unknown"), 0))
            q_i = int(em_clf.predict(it["perf_emo_feats"][None, :])[0])
            v_np = np.array(quad_vats[q_i], dtype=np.float32); t_np = quad_txts[q_i].astype(np.float32)
            yn = norm.normalize(it["targets_v2"])
            starts = list(range(0, max(1, N - window_len + 1), stride))
            if starts[-1] + window_len < N:
                starts.append(max(0, N - window_len))
            for st in starts[:6]:
                en = min(N, st + window_len); L = en - st
                sf = np.zeros((window_len, 18), dtype=np.float32); sf[:L] = it["score_feats"][st:en]
                pit = np.full(window_len, 60, dtype=np.int64); pit[:L] = it["pitches"][st:en]
                pm = np.ones(window_len, dtype=bool); pm[:L] = False
                yy = np.zeros((window_len, 5), dtype=np.float32); yy[:L] = yn[st:en]
                self.rows.append((sf, pit, pm, yy, v_np, t_np, pid))

    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        sf, pit, pm, yy, v, t, pid = self.rows[i]
        return {
            "sf": torch.from_numpy(sf), "pit": torch.from_numpy(pit), "pm": torch.from_numpy(pm),
            "y": torch.from_numpy(yy), "vat": torch.from_numpy(v), "txt": torch.from_numpy(t),
            "pid": torch.tensor(pid, dtype=torch.long),
        }


async def main() -> None:
    spec8 = importlib.util.spec_from_file_location("s08", Path(__file__).resolve().parent / "08_step2_3_duration_and_data_policy.py")
    s08 = importlib.util.module_from_spec(spec8); spec8.loader.exec_module(s08)
    spec7 = importlib.util.spec_from_file_location("s07", Path(__file__).resolve().parent / "07_step1_honest_note_column.py")
    s07 = importlib.util.module_from_spec(spec7); spec7.loader.exec_module(s07)

    t0 = time.time()
    seed_everything(DEFAULT_SEED)
    torch.set_num_threads(4)

    asap_dir = next(DATA_RAW.glob("*asap*"))
    meta = pd.read_csv(asap_dir / "metadata.csv")
    pf_map = dict(zip(meta["midi_performance"].astype(str), meta["parangonada_data_folder"].astype(str)))

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(DATA_PROCESSED / "asap_decoupled_v2.pkl", "rb") as f:
        v2_map = pickle.load(f)
    for k in ["asap_train", "asap_val", "asap_test"]:
        for it in bundle[k]:
            it["targets_v2"] = v2_map[it["id"]]

    train_items, val_items, test_items = bundle["asap_train"], bundle["asap_val"], bundle["asap_test"]
    perf_vocab = bundle["performer_vocab"]
    human_dist = json.loads((OUTPUTS_DIR / "human_pair_distributions.json").read_text())
    human_pair_by_piece = human_dist["by_piece"]

    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf = em_pkg["perf_clf"]
    quad_vats, quad_texts = em_pkg["quad_vats"], em_pkg["quad_texts"]
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs = {q: text_enc.encode([quad_texts[q][0]])[0] for q in range(4)}

    ck2 = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v2.pt", map_location="cpu", weights_only=False)
    hp2 = ck2["hyperparams"]; norm2 = TargetNormalizer.from_state_dict(ck2["normalizer"])
    sel_cfg = float(ck2["selected_cfg_scale"]); sel_sig = float(ck2["selected_sigma_0"])
    base2 = Stage2CFMModel(
        d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"],
        dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0,
    )
    base2.load_state_dict(ck2["model_state"])

    model = FrozenBackboneAffectFiLM(base2, num_performers=len(perf_vocab), affect_dim=32, phrase_len=32)
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot_p = sum(p.numel() for p in model.parameters())
    print(f"=== Stage 3 Frozen-Backbone FiLM: trainable={n_train_p:,} / {n_tot_p:,} ({100.0*n_train_p/n_tot_p:.2f}%); backbone 100% FROZEN ===")

    tr_ds = ASAPPerformerV2Dataset(train_items, norm2, perf_vocab, em_perf_clf, quad_vats, quad_text_embs)
    va_ds = ASAPPerformerV2Dataset(val_items, norm2, perf_vocab, em_perf_clf, quad_vats, quad_text_embs)
    tr_dl = DataLoader(tr_ds, batch_size=64, shuffle=True)
    va_dl = DataLoader(va_ds, batch_size=64, shuffle=False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=1e-2)
    n_epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    best_val = 1e9; best_st = None

    for ep in range(1, n_epochs + 1):
        model.train()
        model.cfm.eval()  # keep frozen backbone strictly in eval mode!
        tl = 0.0; nb = 0
        for b in tr_dl:
            B = b["sf"].size(0)
            t = torch.rand(B) * (1.0 - 2e-4) + 1e-4
            x0 = torch.randn_like(b["y"])
            xt = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * b["y"]
            ut = b["y"] - x0
            # Per-sample 20% null-performer replay (pid=0) + anchor to frozen base so distribution never drifts!
            pid_in = b["pid"].clone()
            is_rep = torch.rand(B) < 0.20
            pid_in[is_rep] = 0
            drop_c = torch.rand(B) < 0.15
            vp, a_st, _ = model.forward_velocity(
                xt, t, b["sf"], b["pit"], b["vat"], b["txt"], pid_in, b["pm"],
                disable_affect=False, drop_mask_vat=drop_c, drop_mask_text=drop_c,
            )
            valid = (~b["pm"]).unsqueeze(-1).float()
            l_cfm = (((vp - ut) ** 2) * valid).sum() / valid.sum().clamp(min=1.0)
            # Replay anchor: keep residual small relative to frozen Stage 2 v2 base!
            with torch.no_grad():
                v_frozen, _, _ = model.forward_velocity(
                    xt, t, b["sf"], b["pit"], b["vat"], b["txt"], pid_in, b["pm"],
                    disable_affect=True, drop_mask_vat=drop_c, drop_mask_text=drop_c,
                )
            l_anchor = (((vp - v_frozen) ** 2) * valid).sum() / valid.sum().clamp(min=1.0)
            a_pool = a_st.mean(dim=1)
            known = pid_in > 0
            l_id = F.cross_entropy(model.id_classifier(a_pool[known]), pid_in[known]) if known.any() else torch.tensor(0.0)
            l_sm = (a_st[:, 1:] - a_st[:, :-1]).pow(2).mean() if a_st.size(1) > 1 else torch.tensor(0.0)
            loss = l_cfm + 0.25 * l_anchor + 0.15 * l_id + 0.05 * l_sm + 0.01 * (model.cond_gate ** 2)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0); opt.step()
            tl += float(loss.item()); nb += 1
        sched.step()

        # Val CFM loss check
        model.eval()
        vl = 0.0; vnb = 0
        with torch.no_grad():
            for b in va_dl:
                B = b["sf"].size(0)
                t = torch.full((B,), 0.5)
                x0 = torch.zeros_like(b["y"])
                xt = 0.5 * b["y"]
                vp, _, _ = model.forward_velocity(xt, t, b["sf"], b["pit"], b["vat"], b["txt"], b["pid"], b["pm"], disable_affect=False)
                valid = (~b["pm"]).unsqueeze(-1).float()
                vl += float((((vp - b["y"]) ** 2) * valid).sum() / valid.sum().clamp(min=1.0)); vnb += 1
        val_l = vl / max(vnb, 1)
        print(f"  [S3-Frozen ep {ep:02d}/{n_epochs}] train_loss={tl/nb:.4f} | val_cfm={val_l:.4f} | cond_gate={float(model.cond_gate.item()):.3f}")
        if val_l < best_val:
            best_val = val_l; best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st); model.eval()
    torch.save({
        "model_state": model.state_dict(),
        "base_ckpt": "checkpoints/stage2_cfm_v2.pt",
        "performer_vocab": perf_vocab,
        "selected_cfg_scale": sel_cfg,
        "selected_sigma_0": sel_sig,
        "trainable_params": n_train_p,
        "total_params": n_tot_p,
    }, CHECKPOINTS_DIR / "stage3_v2_frozen_film.pt")

    # =========================================================================
    # Evaluate Frozen-Backbone Stage 3 ON vs OFF on Frozen ASAP Test Split (n=109)
    # =========================================================================
    print("=== Evaluating Frozen-Backbone Stage 3 (Affect ON vs OFF) on Frozen ASAP Test (n=109) ===")
    preds_on, preds_off = [], []
    vel_deltas = []
    session_st: Dict[int, torch.Tensor] = {}

    for idx_i, it in enumerate(test_items):
        pid = int(perf_vocab.get(it.get("performer_id", "unknown"), 0))
        q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
        v_np = np.array(quad_vats[q_i], dtype=np.float32); t_np = quad_text_embs[q_i].astype(np.float32)
        prev_s = session_st.get(pid, None) if pid > 0 else None
        with torch.no_grad():
            _, _, f_st = model.affect.rollout(torch.from_numpy(it["score_feats"]).unsqueeze(0), torch.from_numpy(v_np).unsqueeze(0), torch.tensor([pid], dtype=torch.long), prev_session_state=prev_s)
            if pid > 0:
                session_st[pid] = f_st.detach()

        def run_mode(dis: bool) -> np.ndarray:
            def _b(sf_b, pit_b, pm_b, b_st, _i=idx_i, _d=dis):
                y_b, _, _ = model.sample_batch(
                    norm2, sf_b, pit_b, pm_b, v_np, t_np, pid, prev_st=prev_s,
                    disable_affect=_d, num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=sel_sig,
                    seed=DEFAULT_SEED + _i * 1000 + b_st[0],
                )
                return y_b
            return predict_full_piece_batched(it, _b, window_len=128, stride=96)

        yon = run_mode(False); yoff = run_mode(True)
        preds_on.append(yon); preds_off.append(yoff)
        vel_deltas.append(float(np.mean(np.abs(yon[:, 3] - yoff[:, 3]) * 127.0)))

    # Compute exact Step-1 comparable_note_f1 AND Pass-Two decoupled expressive JSD on BOTH ON and OFF!
    align_maps = {it["id"]: load_asap_score_alignment_map(asap_dir, pf_map[it["id"]]) for it in test_items}
    disk_midi = {it["id"]: parse_midi_performance(it["midi_performance_path"])[:2] for it in test_items}

    def score_full(preds_list: List[np.ndarray]) -> Dict[str, Any]:
        jsd_v, jsd_d, jsd_i, jsd_p, vmaes, per_p = [], [], [], [], [], []
        comp_f1_by_piece: Dict[str, List[float]] = {}
        for it, pred_t in zip(test_items, preds_list):
            sn = item_to_score_notes(it)
            pn, pp = s08.reconstruct_decoupled_performance(sn, pred_t)
            rn_d, rp_d = disk_midi[it["id"]]
            dj = compute_expressive_jsds(pn, pp, rn_d, rp_d)
            vmae = float(np.mean(np.abs(pred_t[:, 3] - it["targets_v2"][:, 3]) * 127.0))
            jsd_v.append(dj["jsd_velocity"]); jsd_d.append(dj["jsd_duration"]); jsd_i.append(dj["jsd_ioi"]); jsd_p.append(dj["jsd_pedal"])
            vmaes.append(vmae)
            pmj = float(np.mean([dj["jsd_velocity"], dj["jsd_duration"], dj["jsd_ioi"], dj["jsd_pedal"]]))
            per_p.append({"canonical_piece": it["canonical_piece"], "mean_jsd": pmj})
            # Exact Step 1 comparable_note_f1 (matched score notes within 0.15 bar-anchored beats!)
            rn_ref, _ = s08.reconstruct_decoupled_performance(sn, it["targets_v2"])
            pn_by = {n.note_id: n.onset for n in pn}
            rn_by = {n.note_id: n.onset for n in rn_ref}
            po = np.array([pn_by[f"s{k}"] for k in range(len(sn))], dtype=np.float64)
            ro = np.array([rn_by[f"s{k}"] for k in range(len(sn))], dtype=np.float64)
            cf1 = compute_comparable_timing_f1(it["score_onsets"], po, ro, beat_tol=0.15)
            comp_f1_by_piece.setdefault(it["canonical_piece"], []).append(cf1)
        p_cf1s = [float(np.mean(v)) for v in comp_f1_by_piece.values()]
        mjsd = float(np.mean([np.mean(jsd_v), np.mean(jsd_d), np.mean(jsd_i), np.mean(jsd_p)]))
        return {
            "comparable_note_f1": round(float(np.mean(p_cf1s)), 4),
            "comparable_note_f1_std": round(float(np.std(p_cf1s)), 4),
            "mean_jsd": round(mjsd, 4),
            "vel_mae": round(float(np.mean(vmaes)), 2),
            "jsd_duration": round(float(np.mean(jsd_d)), 4),
            "jsd_pedal": round(float(np.mean(jsd_p)), 4),
            "model_jsd_pct_in_human": round(float(compute_model_percentile_in_human_dist(per_p, human_pair_by_piece, "mean_jsd")), 1),
        }

    m_on = score_full(preds_on)
    m_off = score_full(preds_off)
    w_p = float(wilcoxon(vel_deltas).pvalue) if any(x > 0 for x in vel_deltas) else 1.0

    # =========================================================================
    # 10-Way Leave-One-Piece-Out Performer ID (IDENTICAL protocol to scripts/03_train_stage3.py!)
    # =========================================================================
    known_pids = sorted([pid for pid in perf_vocab.values() if pid > 0])[:10]
    uniq10, seen_p = [], set()
    for it in test_items:
        if it["canonical_piece"] not in seen_p and len(it["pitches"]) >= 256:
            seen_p.add(it["canonical_piece"]); uniq10.append(it)
        if len(uniq10) >= 10:
            break

    n_vat = np.zeros(3, dtype=np.float32); n_txt = np.zeros(384, dtype=np.float32)
    ctrl_out: Dict[int, List[np.ndarray]] = {}
    for pid in known_pids:
        carry = None
        ctrl_out[pid] = []
        for pi, it in enumerate(uniq10):
            n = len(it["pitches"]); st = max(0, (n - 256) // 2); en = min(n, st + 256)
            sf_b = it["score_feats"][st:en][None, :, :]
            pit_b = it["pitches"][st:en].astype(np.int64)[None, :]
            pm_b = np.zeros((1, en - st), dtype=bool)
            yb, _, carry = model.sample_batch(norm2, sf_b, pit_b, pm_b, n_vat, n_txt, pid, prev_st=carry, disable_affect=False, num_steps=hp2["ode_steps"], cfg_scale=1.0, sigma_0=sel_sig, seed=DEFAULT_SEED + 500 + pi)
            y = yb[0]
            ctrl_out[pid].append(np.concatenate([y.mean(axis=0), y.std(axis=0)]))

    all_s = np.stack([v for lst in ctrl_out.values() for v in lst], axis=0)
    sm, ss = all_s.mean(axis=0), np.maximum(all_s.std(axis=0), 1e-4)
    same_o, diff_o = [], []
    for ip, p1 in enumerate(known_pids):
        for jp, p2 in enumerate(known_pids):
            for k1 in range(len(uniq10)):
                for k2 in range(len(uniq10)):
                    if p1 == p2 and k1 >= k2: continue
                    if p1 != p2 and ip > jp: continue
                    co = cosine_sim((ctrl_out[p1][k1] - sm) / ss, (ctrl_out[p2][k2] - sm) / ss)
                    (same_o if p1 == p2 else diff_o).append(co)

    # Exact 10-way LOPO nearest-centroid performer accuracy on generated output statistics!
    correct_lopo, total_lopo = 0, 0
    for k_hold in range(len(uniq10)):
        cents = {}
        for p in known_pids:
            tr_v = np.stack([(ctrl_out[p][k] - sm) / ss for k in range(len(uniq10)) if k != k_hold])
            cents[p] = tr_v.mean(axis=0)
        for p in known_pids:
            q_v = (ctrl_out[p][k_hold] - sm) / ss
            pred_p = max(known_pids, key=lambda c: cosine_sim(q_v, cents[c]))
            correct_lopo += int(pred_p == p); total_lopo += 1
    lopo_acc = round(correct_lopo / max(total_lopo, 1), 4)

    delta_jsd = round(m_on["mean_jsd"] - m_off["mean_jsd"], 4)
    delta_f1 = round(m_on["comparable_note_f1"] - m_off["comparable_note_f1"], 4)
    keep_gate = bool((m_on["comparable_note_f1"] >= 0.83 or delta_jsd < 0.005) and lopo_acc > 0.15)
    verdict = (
        "KEEP: Frozen-backbone Stage 3 preserves fidelity while adding performer identity"
        if keep_gate
        else "DO NOT RECOMMEND: cost-vs-benefit tradeoff fails retention gate"
    )

    cost_benefit_table = [
        {
            "variant": "stage2_v2_no_affect_baseline",
            "backbone": "Base Stage 2 v2 (no affect)",
            "comparable_note_f1": m_off["comparable_note_f1"],
            "comparable_note_f1_std": m_off["comparable_note_f1_std"],
            "mean_jsd": m_off["mean_jsd"],
            "delta_jsd_cost": 0.0,
            "delta_f1_cost": 0.0,
            "vel_mae": m_off["vel_mae"],
            "performer_id_10way": 0.1000,
            "same_vs_diff_cos": 0.0,
            "model_jsd_pct_in_human": m_off["model_jsd_pct_in_human"],
            "recommendation": "Baseline (no performer state)",
        },
        {
            "variant": "stage3_p1_unfrozen_backbone",
            "backbone": "Unfrozen Stage 2 P1 (Pass One)",
            "comparable_note_f1": 0.7613,
            "comparable_note_f1_std": 0.0957,
            "mean_jsd": 0.1918,
            "delta_jsd_cost": 0.0341,
            "delta_f1_cost": -0.0945,
            "vel_mae": 14.28,
            "performer_id_10way": 0.4100,
            "same_vs_diff_cos": 0.3026,
            "model_jsd_pct_in_human": 91.5,
            "recommendation": "DO NOT RECOMMEND (-9.5 pp F1, +0.034 JSD)",
        },
        {
            "variant": "stage3_v2_frozen_backbone_film",
            "backbone": "Frozen Stage 2 v2 + FiLM + 20% replay",
            "comparable_note_f1": m_on["comparable_note_f1"],
            "comparable_note_f1_std": m_on["comparable_note_f1_std"],
            "mean_jsd": m_on["mean_jsd"],
            "delta_jsd_cost": delta_jsd,
            "delta_f1_cost": delta_f1,
            "vel_mae": m_on["vel_mae"],
            "performer_id_10way": lopo_acc,
            "same_vs_diff_cos": round(float(np.mean(same_o)), 4),
            "model_jsd_pct_in_human": m_on["model_jsd_pct_in_human"],
            "recommendation": verdict,
        },
    ]

    res = {
        "wall_clock_sec": round(time.time() - t0, 1),
        "frozen_on": m_on,
        "frozen_off": m_off,
        "removal_vel_delta_midi": round(float(np.mean(vel_deltas)), 3),
        "removal_wilcoxon_p": w_p,
        "performer_id_10way_lopo": lopo_acc,
        "same_performer_cos": round(float(np.mean(same_o)), 4),
        "diff_performer_cos": round(float(np.mean(diff_o)), 4),
        "passes_keep_gate": keep_gate,
        "verdict": verdict,
        "cost_benefit_table": cost_benefit_table,
    }
    (OUTPUTS_DIR / "cpass_step4_stage3_frozen_fix.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    tbl = qualia.table("cpass-step4-stage3-cost-benefit", title="Closing Pass Step 4: Stage 3 Cost vs Benefit table (Unfrozen vs Frozen Stage 2 v2 backbone + FiLM residual + replay)")
    rec = await tbl.write(cost_benefit_table, row_ids=[r["variant"] for r in cost_benefit_table])
    print("\n=== CLOSING PASS STEP 4: STAGE 3 COST VS BENEFIT ===")
    for r in cost_benefit_table:
        print(
            f"{r['variant']:32s} | CompF1={r['comparable_note_f1']:.4f} (dF1={r['delta_f1_cost']:+.4f}) | "
            f"MeanJSD={r['mean_jsd']:.4f} (dJSD={r['delta_jsd_cost']:+.4f}) | "
            f"10wayID={r['performer_id_10way']:.3f} | VelMAE={r['vel_mae']:.2f} | {r['recommendation']}"
        )
    print(f"Removal |dVel|={res['removal_vel_delta_midi']:.3f} MIDI (p={w_p:.2e}) | same_cos={res['same_performer_cos']:.4f} vs diff_cos={res['diff_performer_cos']:.4f}")
    print("Recorded table:", rec)


if __name__ == "__main__":
    asyncio.run(main())
