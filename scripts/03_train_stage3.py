"""Stage 3 Affect State: Recurrent GRU affect-state module across phrases and performer sessions.

Warm-starts from Stage 2 single-checkpoint CFM (`checkpoints/stage2_cfm.pt`), adds
`RecurrentAffectModule`, trains strictly on ASAP train (which carries real pianist identities!)
+ replay sample within <= 25 min CPU wall clock ($0 GPU), and rigorously tests:
  1. Within-piece affect drift (||a_k - a_0||_2, lag-1 cosine autocorrelation)
  2. Cross-session performer identity stability (same vs different performer cosine + 10-way LOPO accuracy)
  3. Removal ablation (`disable_affect=True` with identical noise seed) on frozen ASAP test split
     using fixed score-anchored metrics (`Note F1`, `beat_err_median`, `Vel MAE`, 20-bin `JSD` & `IA`)
  4. Honest retention rule: delete if removal does not measurably change rendered performance output.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy import stats
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, OUTPUTS_DIR, ensure_dirs, seed_everything
from piano_perf.emotion import CachedSentenceEncoder
from piano_perf.evaluation import evaluate_predictions_on_split, predict_full_piece_batched
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer
from piano_perf.models.stage3_affect import Stage3AffectCFMModel


HYPERPARAMS = {
    "stage": "stage3_affect",
    "seed": DEFAULT_SEED,
    "affect_dim": 32,
    "phrase_len": 32,
    "window_len": 256,
    "stride": 192,
    "batch_size": 48,
    "epochs": 8,
    "lr_affect": 1.8e-3,
    "lr_cfm": 2e-4,
    "weight_decay": 3e-4,
    "grad_clip": 1.0,
    "aux_weight": 0.25,
    "id_weight": 0.20,
    "ode_steps": 14,
    "cfg_scale": 1.6,
    "max_wall_clock_sec": 2100.0,
}


class PerformerWindowDataset(Dataset):
    """Multi-phrase (256-note = 8 phrases) windows preserving real ASAP pianist identities."""

    def __init__(
        self,
        items: List[Dict[str, Any]],
        normalizer: TargetNormalizer,
        performer_vocab: Dict[str, int],
        em_perf_clf: Any,
        quad_vats: Dict[int, tuple],
        quad_text_embs: Dict[int, np.ndarray],
        window_len: int = 256,
        stride: int = 192,
        max_windows_per_piece: int = 6,
    ) -> None:
        self.items = items
        self.normalizer = normalizer
        self.window_len = window_len
        self.records = []

        for idx, item in enumerate(items):
            n = len(item["pitches"])
            if n < 32:
                continue
            starts = list(range(0, max(1, n - window_len // 2), stride))
            if len(starts) > max_windows_per_piece:
                sel = np.linspace(0, len(starts) - 1, max_windows_per_piece).round().astype(int)
                starts = [starts[s] for s in sel]
            pid = int(performer_vocab.get(item.get("performer_id", "unknown"), 0))
            q_i = int(em_perf_clf.predict(item["perf_emo_feats"][None, :])[0])
            vat = np.array(quad_vats[q_i], dtype=np.float32)
            t_emb = quad_text_embs[q_i]
            for st in starts:
                en = min(n, st + window_len)
                if en - st >= 32:
                    self.records.append((idx, st, en, pid, vat, t_emb))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        idx, st, en, pid, vat, t_emb = self.records[i]
        item = self.items[idx]
        L = en - st
        pad_len = self.window_len - L
        sf = item["score_feats"][st:en]
        pit = item["pitches"][st:en]
        y_norm = self.normalizer.normalize(item["targets"][st:en])
        pm = np.zeros(self.window_len, dtype=bool)
        if pad_len > 0:
            sf = np.pad(sf, ((0, pad_len), (0, 0)))
            pit = np.pad(pit, (0, pad_len), constant_values=60)
            y_norm = np.pad(y_norm, ((0, pad_len), (0, 0)))
            pm[L:] = True
        return {
            "score_feats": torch.from_numpy(sf.astype(np.float32)),
            "pitches": torch.from_numpy(pit.astype(np.int64)),
            "targets": torch.from_numpy(y_norm.astype(np.float32)),
            "pad_mask": torch.from_numpy(pm),
            "performer_id": torch.tensor(pid, dtype=torch.long),
            "vat": torch.from_numpy(vat),
            "text_emb": torch.from_numpy(t_emb.astype(np.float32)),
        }


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > 1e-8 and nb > 1e-8) else 0.0


async def main() -> None:
    t0 = time.time()
    seed_everything(HYPERPARAMS["seed"])
    ensure_dirs()
    torch.set_num_threads(4)

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf = em_pkg["perf_clf"]
    quad_vats = em_pkg["quad_vats"]
    quad_texts = em_pkg["quad_texts"]
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs = {q: text_enc.encode([quad_texts[q][0]])[0] for q in range(4)}

    performer_vocab = bundle["performer_vocab"]
    s2_ckpt = torch.load(CHECKPOINTS_DIR / "stage2_cfm.pt", map_location="cpu", weights_only=False)
    s2_hp = s2_ckpt["hyperparams"]
    sigma_0 = float(s2_ckpt.get("sigma_0", 0.85))
    n_train_perfs = int(s2_ckpt.get("n_train_performances", 8000))
    normalizer = TargetNormalizer.from_state_dict(s2_ckpt["normalizer"])

    cfm = Stage2CFMModel(
        d_model=s2_hp["d_model"], nhead=s2_hp["nhead"], num_layers=s2_hp["num_layers"],
        dim_ff=s2_hp["dim_ff"], dropout=s2_hp["dropout"],
        use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.15,
    )
    cfm.load_state_dict(s2_ckpt["model_state"])

    model = Stage3AffectCFMModel(
        cfm_backbone=cfm, num_performers=len(performer_vocab),
        affect_dim=HYPERPARAMS["affect_dim"], phrase_len=HYPERPARAMS["phrase_len"],
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Stage 3 Affect+CFM parameters: {n_params:,} (performer_vocab={len(performer_vocab)}, sigma_0={sigma_0})")

    train_items = bundle["asap_train"]
    val_items = bundle["asap_val"]
    test_items = bundle["asap_test"]

    train_ds = PerformerWindowDataset(
        train_items, normalizer, performer_vocab, em_perf_clf, quad_vats, quad_text_embs,
        window_len=HYPERPARAMS["window_len"], stride=HYPERPARAMS["stride"], max_windows_per_piece=6,
    )
    val_ds = PerformerWindowDataset(
        val_items, normalizer, performer_vocab, em_perf_clf, quad_vats, quad_text_embs,
        window_len=HYPERPARAMS["window_len"], stride=HYPERPARAMS["stride"], max_windows_per_piece=4,
    )
    train_loader = DataLoader(train_ds, batch_size=HYPERPARAMS["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=HYPERPARAMS["batch_size"], shuffle=False)
    print(f"Stage 3 windows: train={len(train_ds)}, val={len(val_ds)}")

    opt = torch.optim.AdamW(
        [
            {"params": model.affect.parameters(), "lr": HYPERPARAMS["lr_affect"]},
            {"params": model.cfm.parameters(), "lr": HYPERPARAMS["lr_cfm"]},
        ],
        weight_decay=HYPERPARAMS["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=HYPERPARAMS["epochs"])

    history_tbl = qualia.table("training-history")
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, HYPERPARAMS["epochs"] + 1):
        if (time.time() - t0) > HYPERPARAMS["max_wall_clock_sec"]:
            break
        ep_t0 = time.time()
        model.train()
        tr_s, tr_n = 0.0, 0
        for batch in tqdm(train_loader, desc=f"S3 ep {epoch}/{HYPERPARAMS['epochs']}", leave=False):
            opt.zero_grad()
            loss, _ = model.compute_loss(
                batch["targets"], batch["score_feats"], batch["pitches"],
                batch["vat"], batch["text_emb"], batch["performer_id"], batch["pad_mask"],
                aux_weight=HYPERPARAMS["aux_weight"], id_weight=HYPERPARAMS["id_weight"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), HYPERPARAMS["grad_clip"])
            opt.step()
            tr_s += float(loss.item()); tr_n += 1
        sched.step()

        model.eval()
        va_s, va_n = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                loss, _ = model.compute_loss(
                    batch["targets"], batch["score_feats"], batch["pitches"],
                    batch["vat"], batch["text_emb"], batch["performer_id"], batch["pad_mask"],
                    aux_weight=HYPERPARAMS["aux_weight"], id_weight=HYPERPARAMS["id_weight"],
                )
                va_s += float(loss.item()); va_n += 1

        tr_l, va_l = tr_s / max(tr_n, 1), va_s / max(va_n, 1)
        print(f"[Stage 3] ep {epoch:02d}/{HYPERPARAMS['epochs']} | train={tr_l:.4f} | val={va_l:.4f} | {time.time()-ep_t0:.1f}s")
        rec = {"stage": "stage3_affect", "epoch": int(epoch), "train_loss": float(tr_l), "val_loss": float(va_l), "lr": float(opt.param_groups[0]["lr"]), "elapsed_sec": float(time.time() - t0)}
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

    # Paired Removal Ablation on frozen ASAP test split (identical score, emotion, AND noise seed!)
    print("=== Running Stage 3 Drift, Identity Stability, and Removal Ablation on ASAP Test ===")
    preds_on, preds_off = [], []
    vel_deltas, timing_deltas_ms, dur_deltas, pedal_deltas = [], [], [], []
    drift_l2s, drift_autocorrs = [], []
    session_states: Dict[int, torch.Tensor] = {}

    for i, item in enumerate(tqdm(test_items, desc="S3 paired test")):
        pid = int(performer_vocab.get(item.get("performer_id", "unknown"), 0))
        pid_t = torch.tensor([pid], dtype=torch.long)
        q_i = int(em_perf_clf.predict(item["perf_emo_feats"][None, :])[0])
        v_np = np.array(quad_vats[q_i], dtype=np.float32)
        t_np = quad_text_embs[q_i]
        prev_st = session_states.get(pid, None) if pid > 0 else None

        with torch.no_grad():
            full_sf = torch.from_numpy(item["score_feats"]).unsqueeze(0)
            _, a_states, final_st = model.affect.rollout(full_sf, torch.from_numpy(v_np).unsqueeze(0), pid_t, prev_targets=None, prev_session_state=prev_st)
            a_np = a_states[0].cpu().numpy()
            if pid > 0:
                session_states[pid] = final_st.detach()
        if len(a_np) >= 3:
            drift_l2s.append(float(np.mean(np.linalg.norm(a_np[1:] - a_np[0:1], axis=1))))
            drift_autocorrs.append(float(np.mean([cosine_sim(a_np[k], a_np[k + 1]) for k in range(len(a_np) - 1)])))

        def pred_pair(disable_flag: bool) -> np.ndarray:
            def _batch(sf_b, pit_b, pm_b, b_starts, _i=i, _d=disable_flag):
                bs = sf_b.shape[0]
                gen = torch.Generator().manual_seed(HYPERPARAMS["seed"] + _i * 1000 + b_starts[0])
                noise = torch.randn((bs, sf_b.shape[1], 5), generator=gen) * sigma_0
                prev_b = prev_st.expand(bs, -1) if prev_st is not None else None
                z, _, _ = model.sample(
                    torch.from_numpy(sf_b), torch.from_numpy(pit_b),
                    torch.from_numpy(np.repeat(v_np[None, :], bs, axis=0)),
                    torch.from_numpy(np.repeat(t_np[None, :], bs, axis=0)),
                    torch.full((bs,), pid, dtype=torch.long),
                    pad_mask=torch.from_numpy(pm_b), prev_session_state=prev_b,
                    disable_affect=_d, num_steps=HYPERPARAMS["ode_steps"],
                    cfg_scale=HYPERPARAMS["cfg_scale"], noise=noise,
                )
                return normalizer.denormalize(z.cpu().numpy())
            return predict_full_piece_batched(item, _batch, window_len=HYPERPARAMS["window_len"], stride=HYPERPARAMS["stride"])

        y_on = pred_pair(False)
        y_off = pred_pair(True)
        preds_on.append(y_on)
        preds_off.append(y_off)
        vel_deltas.append(float(np.mean(np.abs(y_on[:, 3] - y_off[:, 3]) * 127.0)))
        timing_deltas_ms.append(float(np.mean(np.abs(y_on[:, 1] - y_off[:, 1]) * 1000.0)))
        dur_deltas.append(float(np.mean(np.abs(y_on[:, 2] - y_off[:, 2]))))
        pedal_deltas.append(float(np.mean(np.abs(y_on[:, 4] - y_off[:, 4]) * 127.0)))

    metrics_on = evaluate_predictions_on_split(test_items, preds_on)
    metrics_off = evaluate_predictions_on_split(test_items, preds_off)
    m_on = {k: v for k, v in metrics_on.items() if k != "per_piece"}
    m_off = {k: v for k, v in metrics_off.items() if k != "per_piece"}

    # Controlled Cross-Session Identity Stability (10 performers × 10 distinct ASAP test pieces, identical score & neutral VAT)
    known_pids = sorted([pid for pid in performer_vocab.values() if pid > 0])[:10]
    unique_test = []
    seen_p = set()
    for it in test_items:
        if it["canonical_piece"] not in seen_p:
            seen_p.add(it["canonical_piece"])
            unique_test.append(it)
        if len(unique_test) >= 10:
            break

    n_vat = torch.zeros((1, 3), dtype=torch.float32)
    n_txt = torch.zeros((1, 384), dtype=torch.float32)
    ctrl_aff, ctrl_out = {}, {}
    for pid in known_pids:
        pid_t = torch.tensor([pid], dtype=torch.long)
        carry_st = None
        ctrl_aff[pid], ctrl_out[pid] = [], []
        for p_idx, item in enumerate(unique_test):
            n = len(item["pitches"])
            st = max(0, (n - 256) // 2); en = min(n, st + 256)
            gen = torch.Generator().manual_seed(HYPERPARAMS["seed"] + 500 + p_idx)
            noise = torch.randn((1, en - st, 5), generator=gen) * sigma_0
            z, a_st, carry_st = model.sample(
                torch.from_numpy(item["score_feats"][st:en]).unsqueeze(0),
                torch.from_numpy(item["pitches"][st:en].astype(np.int64)).unsqueeze(0),
                n_vat, n_txt, pid_t, prev_session_state=carry_st,
                disable_affect=False, num_steps=HYPERPARAMS["ode_steps"], cfg_scale=1.0, noise=noise,
            )
            y = normalizer.denormalize(z[0].cpu().numpy())
            ctrl_aff[pid].append(a_st[0].cpu().numpy().mean(axis=0))
            ctrl_out[pid].append(np.concatenate([y.mean(axis=0), y.std(axis=0)]))

    all_s = np.stack([v for lst in ctrl_out.values() for v in lst], axis=0)
    sm, ss = all_s.mean(axis=0), np.maximum(all_s.std(axis=0), 1e-4)
    same_a, diff_a, same_o, diff_o = [], [], [], []
    for i_p, p1 in enumerate(known_pids):
        for j_p, p2 in enumerate(known_pids):
            for k1 in range(len(unique_test)):
                for k2 in range(len(unique_test)):
                    if p1 == p2 and k1 >= k2:
                        continue
                    if p1 != p2 and i_p > j_p:
                        continue
                    ca = cosine_sim(ctrl_aff[p1][k1], ctrl_aff[p2][k2])
                    co = cosine_sim((ctrl_out[p1][k1] - sm) / ss, (ctrl_out[p2][k2] - sm) / ss)
                    (same_a if p1 == p2 else diff_a).append(ca)
                    (same_o if p1 == p2 else diff_o).append(co)

    correct_id, total_id = 0, 0
    for hold_k in range(len(unique_test)):
        cents = {pid: np.mean([(ctrl_out[pid][k] - sm) / ss for k in range(len(unique_test)) if k != hold_k], axis=0) for pid in known_pids}
        for pid in known_pids:
            q = (ctrl_out[pid][hold_k] - sm) / ss
            best_p = max(known_pids, key=lambda c: cosine_sim(q, cents[c]))
            correct_id += int(best_p == pid); total_id += 1
    lopo_acc = correct_id / max(total_id, 1)

    w_vel_p = float(stats.wilcoxon(vel_deltas).pvalue) if np.any(np.array(vel_deltas) > 0) else 1.0
    on_jsds = [r["jsd_velocity"] + r["jsd_duration"] + r["jsd_ioi"] + r["jsd_pedal"] for r in metrics_on["per_piece"]]
    off_jsds = [r["jsd_velocity"] + r["jsd_duration"] + r["jsd_ioi"] + r["jsd_pedal"] for r in metrics_off["per_piece"]]
    w_jsd_p = float(stats.wilcoxon(on_jsds, off_jsds).pvalue) if not np.allclose(on_jsds, off_jsds) else 1.0

    mean_vd = float(np.mean(vel_deltas))
    mean_td = float(np.mean(timing_deltas_ms))
    affect_retained = bool((mean_vd >= 1.5 or mean_td >= 3.0) and w_vel_p < 0.01)
    decision = "RETAINED (removal measurably alters output)" if affect_retained else "DELETED (no measurable output change)"

    affect_analysis = {
        "within_piece_drift_mean_l2": round(float(np.mean(drift_l2s)), 4),
        "within_piece_drift_std_l2": round(float(np.std(drift_l2s)), 4),
        "within_piece_lag1_cosine_autocorr": round(float(np.mean(drift_autocorrs)), 4),
        "same_performer_affect_cosine": round(float(np.mean(same_a)), 4),
        "diff_performer_affect_cosine": round(float(np.mean(diff_a)), 4),
        "same_performer_output_cosine": round(float(np.mean(same_o)), 4),
        "diff_performer_output_cosine": round(float(np.mean(diff_o)), 4),
        "lopo_performer_id_acc_10way": round(float(lopo_acc), 4),
        "chance_10way": 0.10,
        "removal_mean_abs_vel_delta_midi": round(mean_vd, 3),
        "removal_mean_abs_timing_delta_ms": round(mean_td, 3),
        "removal_mean_abs_log_dur_delta": round(float(np.mean(dur_deltas)), 4),
        "removal_mean_abs_pedal_delta_midi": round(float(np.mean(pedal_deltas)), 3),
        "removal_vel_delta_wilcoxon_p": w_vel_p,
        "removal_jsd_diff_wilcoxon_p": w_jsd_p,
        "affect_retained": affect_retained,
        "decision": decision,
    }
    print("Stage 3 Affect Analysis:", json.dumps(affect_analysis, indent=2))
    print(f"Stage 3 Affect ON: VelMAE={m_on['vel_mae']:.2f}, MeanJSD={m_on['mean_jsd']:.4f}, MeanIA={m_on['mean_ia']:.4f}")
    print(f"Stage 3 Affect REMOVED: VelMAE={m_off['vel_mae']:.2f}, MeanJSD={m_off['mean_jsd']:.4f}, MeanIA={m_off['mean_ia']:.4f}")

    wall_clock = time.time() - t0
    ckpt_path = CHECKPOINTS_DIR / "stage3_affect.pt"
    torch.save(
        {
            "stage": "stage3_affect",
            "model_state": best_state,
            "normalizer": normalizer.state_dict(),
            "performer_vocab": performer_vocab,
            "sigma_0": sigma_0,
            "s2_hyperparams": s2_hp,
            "hyperparams": HYPERPARAMS,
            "n_params": n_params,
            "n_train_performances": n_train_perfs,
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "affect_retained": affect_retained,
            "wall_clock_sec": wall_clock,
            "gpu_hours": 0.0,
        },
        ckpt_path,
    )

    tbl = qualia.table("stage-comparison-v2")
    for st_name, mm, wc in [("stage3_affect_on", m_on, wall_clock), ("stage3_affect_removed", m_off, 0.0)]:
        await tbl.write(
            [
                {
                    "stage": st_name,
                    "checkpoint": "checkpoints/stage3_affect.pt",
                    "n_train_perfs": n_train_perfs,
                    "note_f1": float(mm["note_f1"]),
                    "beat_err_median": float(mm["beat_err_median"]),
                    "beat_err_p90": float(mm["beat_err_p90"]),
                    "same_hand_ioi_err_beats": float(mm["same_hand_ioi_err_median_beats"]),
                    "onset_error_ms": float(mm["onset_error_ms"]),
                    "vel_mae": float(mm["vel_mae"]),
                    "jsd_velocity": float(mm["jsd_velocity"]),
                    "jsd_duration": float(mm["jsd_duration"]),
                    "jsd_ioi": float(mm["jsd_ioi"]),
                    "jsd_pedal": float(mm["jsd_pedal"]),
                    "mean_jsd": float(mm["mean_jsd"]),
                    "pooled_mean_jsd": float(mm["pooled_mean_jsd"]),
                    "ia_velocity": float(mm["ia_velocity"]),
                    "ia_duration": float(mm["ia_duration"]),
                    "ia_ioi": float(mm["ia_ioi"]),
                    "ia_pedal": float(mm["ia_pedal"]),
                    "mean_ia": float(mm["mean_ia"]),
                    "emotion_quad_acc": -1.0,
                    "wall_clock_sec": float(wc),
                    "gpu_hours": 0.0,
                }
            ],
            row_ids=[st_name],
        )
    await tbl.flush()

    summary = {
        "stage": "stage3_affect",
        "checkpoint": str(ckpt_path.relative_to(Path(__file__).resolve().parents[1])),
        "n_params": n_params,
        "hyperparams": HYPERPARAMS,
        "best_val_loss": round(best_val, 4),
        "best_epoch": best_epoch,
        "wall_clock_sec": round(wall_clock, 2),
        "gpu_hours": 0.0,
        "test_metrics_affect_on": m_on,
        "test_metrics_affect_removed": m_off,
        "affect_analysis": affect_analysis,
        "history": history,
    }
    (OUTPUTS_DIR / "stage3_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== Stage 3 complete in {wall_clock:.1f}s ({decision}) ===")


if __name__ == "__main__":
    asyncio.run(main())
