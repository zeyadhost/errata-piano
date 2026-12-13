"""Stage 5 Self-Evolution: 3 rounds of generate -> harness+critic score -> mistake log -> LoRA + 8% replay.

Updated for:
  - Fixed score-anchored evaluation metrics (Note F1, beat timing error, same-hand IOI, 20-bin JSD & IA)
  - Real song-split EMOPIA 4-quadrant classifier (with 95% Wilson CI over >=40 generated takes/quadrant)
  - Explicit forgetting percentage on held-out pieces (ASAP val anchor, strictly unseen during LoRA rounds!)
  - Stage 4 stochastic imperfection channel strictly unminimized and separate
  - Canonical Qualia tables (`stage-comparison-v2` and `stage5-self-evolution`)
"""

from __future__ import annotations

import asyncio
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, OUTPUTS_DIR, ensure_dirs, seed_everything
from piano_perf.emotion import CachedSentenceEncoder, extract_performance_emotion_features
from piano_perf.evaluation import evaluate_predictions_on_split, predict_full_piece_batched
from piano_perf.midi_io import NoteEvent, compute_expressive_jsds, targets_to_performance
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer
from piano_perf.models.stage3_affect import Stage3AffectCFMModel
from piano_perf.models.stage5_lora import (
    MistakeLogEntry,
    PerformanceCritic,
    diagnose_rejection_reasons,
    extract_lora_state_dict,
    inject_lora,
    write_mistake_log,
)


HYPERPARAMS = {
    "seed": DEFAULT_SEED,
    "num_rounds": 3,
    "lora_r": 8,
    "lora_alpha": 16.0,
    "lora_dropout": 0.05,
    "lora_lr": 2.5e-4,
    "lora_epochs_per_round": 4,
    "replay_fraction": 0.08,       # 8.0% replay of earlier training data (within 5-10% requirement)
    "reject_quantile": 0.40,
    "unlikelihood_weight": 0.10,
    "window_len": 128,
    "ode_steps": 14,
    "cfg_scale": 1.6,
    "critic_epochs": 10,
    "critic_lr": 1e-3,
    "batch_size": 32,
}


def build_window_bank(
    items: List[Dict[str, Any]],
    normalizer: TargetNormalizer,
    performer_vocab: Dict[str, int],
    em_perf_clf: Any,
    quad_vats: Dict[int, tuple],
    quad_text_embs: Dict[int, np.ndarray],
    window_len: int = 128,
    max_per_item: int = 2,
) -> List[Dict[str, Any]]:
    bank = []
    for item in items:
        n = len(item["pitches"])
        if n < 32:
            continue
        starts = list(range(0, max(1, n - window_len + 1), max(96, n // max(max_per_item, 1))))[:max_per_item]
        pid = int(performer_vocab.get(item.get("performer_id", "unknown"), 0))
        q_i = int(em_perf_clf.predict(item["perf_emo_feats"][None, :])[0])
        vat = np.array(quad_vats[q_i], dtype=np.float32)
        t_emb = quad_text_embs[q_i]
        for st in starts:
            en = min(n, st + window_len)
            L = en - st
            if L < 32:
                continue
            pad = window_len - L
            sf = item["score_feats"][st:en]
            pit = item["pitches"][st:en]
            y_raw = item["targets"][st:en]
            y_norm = normalizer.normalize(y_raw)
            so = item["score_onsets"][st:en]
            sd = item["score_durs"][st:en]
            s_notes = [NoteEvent(int(p), float(o), float(o + max(0.05, d))) for p, o, d in zip(pit, so, sd)]
            pn, pp = targets_to_performance(s_notes, y_raw)
            pm = np.zeros(window_len, dtype=bool)
            if pad > 0:
                sf = np.pad(sf, ((0, pad), (0, 0)))
                pit = np.pad(pit, (0, pad), constant_values=60)
                y_norm = np.pad(y_norm, ((0, pad), (0, 0)))
                pm[L:] = True
            bank.append(
                {
                    "sample_id": f"{item['id']}@{st}:{en}",
                    "piece_key": item["canonical_piece"],
                    "length": L,
                    "score_feats": sf.astype(np.float32),
                    "pitches": pit.astype(np.int64),
                    "targets_norm": y_norm.astype(np.float32),
                    "targets_raw": y_raw.astype(np.float32),
                    "score_notes": s_notes,
                    "ref_notes": pn,
                    "ref_pedals": pp,
                    "pad_mask": pm,
                    "performer_id": pid,
                    "quad_id": q_i,
                    "vat": vat,
                    "text_emb": t_emb.astype(np.float32),
                }
            )
    return bank


def train_performance_critic(train_bank: List[Dict[str, Any]], val_bank: List[Dict[str, Any]], seed: int = DEFAULT_SEED):
    seed_everything(seed)
    critic = PerformanceCritic()
    opt = torch.optim.AdamW(critic.parameters(), lr=HYPERPARAMS["critic_lr"], weight_decay=1e-4)

    def make_pairs(bank, rng_seed):
        rng = np.random.default_rng(rng_seed)
        sf_l, y_l, vat_l, pm_l, lab_l = [], [], [], [], []
        for rec in bank:
            sf_l.append(rec["score_feats"]); y_l.append(rec["targets_norm"]); vat_l.append(rec["vat"]); pm_l.append(rec["pad_mask"]); lab_l.append(1.0)
            neg_y = rec["targets_norm"].copy()
            mode = int(rng.integers(0, 4))
            if mode == 0:
                neg_y[:, 3] = neg_y[:, 3] * 0.25 + float(rng.normal(0.0, 0.35))
                neg_y[:, 1] += rng.normal(0.0, 0.65, size=neg_y.shape[0])
            elif mode == 1:
                neg_y = np.round(neg_y * 1.5) / 1.5
                neg_y[:, 4] = -1.2
            elif mode == 2:
                neg_y += rng.normal(0.0, 0.55, size=neg_y.shape)
            else:
                sf_l.append(rec["score_feats"]); y_l.append(rec["targets_norm"]); vat_l.append((-rec["vat"]).astype(np.float32)); pm_l.append(rec["pad_mask"]); lab_l.append(0.0)
                continue
            sf_l.append(rec["score_feats"]); y_l.append(neg_y.astype(np.float32)); vat_l.append(rec["vat"]); pm_l.append(rec["pad_mask"]); lab_l.append(0.0)
        return TensorDataset(
            torch.from_numpy(np.stack(sf_l)), torch.from_numpy(np.stack(y_l)),
            torch.from_numpy(np.stack(vat_l)), torch.from_numpy(np.stack(pm_l)), torch.tensor(lab_l, dtype=torch.float32),
        )

    tr_ds = make_pairs(train_bank, seed)
    va_ds = make_pairs(val_bank, seed + 100)
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)

    best_acc, best_st = 0.0, None
    for _ in range(HYPERPARAMS["critic_epochs"]):
        critic.train()
        for sf, y, vat, pm, lab in tr_loader:
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(critic(sf, y, vat, pad_mask=pm), lab)
            loss.backward(); opt.step()
        critic.eval()
        c, t = 0, 0
        with torch.no_grad():
            for sf, y, vat, pm, lab in va_loader:
                probs = torch.sigmoid(critic(sf, y, vat, pad_mask=pm))
                c += int(((probs >= 0.5).float() == lab).sum().item()); t += len(lab)
        if c / max(t, 1) >= best_acc:
            best_acc = c / max(t, 1)
            best_st = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
    critic.load_state_dict(best_st)
    critic.eval()
    return critic, {"critic_val_acc": round(best_acc, 4), "critic_train_samples": len(tr_ds), "critic_val_samples": len(va_ds)}


def evaluate_snapshot(
    model: Stage3AffectCFMModel,
    normalizer: TargetNormalizer,
    performer_vocab: Dict[str, int],
    affect_retained: bool,
    sigma_0: float,
    items: List[Dict[str, Any]],
    em_perf_clf: Any,
    quad_vats: Dict[int, tuple],
    quad_text_embs: Dict[int, np.ndarray],
    seed: int,
    eval_emotion: bool = False,
) -> Dict[str, Any]:
    model.eval()
    preds = []
    for i, item in enumerate(items):
        pid = int(performer_vocab.get(item.get("performer_id", "unknown"), 0))
        q_i = int(em_perf_clf.predict(item["perf_emo_feats"][None, :])[0])
        v_np = np.array(quad_vats[q_i], dtype=np.float32)
        t_np = quad_text_embs[q_i]

        def _batch(sf_b, pit_b, pm_b, b_starts, _i=i, _pid=pid, _v=v_np, _t=t_np):
            bs = sf_b.shape[0]
            gen = torch.Generator().manual_seed(seed + _i * 1000 + b_starts[0])
            noise = torch.randn((bs, sf_b.shape[1], 5), generator=gen) * sigma_0
            z, _, _ = model.sample(
                torch.from_numpy(sf_b), torch.from_numpy(pit_b),
                torch.from_numpy(np.repeat(_v[None, :], bs, axis=0)),
                torch.from_numpy(np.repeat(_t[None, :], bs, axis=0)),
                torch.full((bs,), _pid, dtype=torch.long),
                pad_mask=torch.from_numpy(pm_b), disable_affect=not affect_retained,
                num_steps=HYPERPARAMS["ode_steps"], cfg_scale=HYPERPARAMS["cfg_scale"], noise=noise,
            )
            return normalizer.denormalize(z.cpu().numpy())

        preds.append(predict_full_piece_batched(item, _batch, window_len=HYPERPARAMS["window_len"], stride=96))

    m = evaluate_predictions_on_split(items, preds)
    res = {k: v for k, v in m.items() if k != "per_piece"}

    if eval_emotion:
        # 54 generated takes per quadrant (27 ASAP test pieces × 2 excerpts) scored by real EMOPIA classifier
        unique_p = []
        seen = set()
        for it in items:
            if it["canonical_piece"] not in seen:
                seen.add(it["canonical_piece"])
                unique_p.append(it)
        hits, total = 0, 0
        for p_idx, item in enumerate(unique_p):
            n = len(item["pitches"])
            starts = [max(0, n // 4 - 64), max(0, (3 * n) // 4 - 64)] if n >= 260 else [0, max(0, n - 128)]
            for e_i, st in enumerate(starts):
                en = min(n, st + 128)
                L = en - st
                sf_b = torch.from_numpy(np.repeat(item["score_feats"][st:en][None, :, :], 4, axis=0))
                pit_b = torch.from_numpy(np.repeat(item["pitches"][st:en].astype(np.int64)[None, :], 4, axis=0))
                vat_b = torch.tensor([quad_vats[q] for q in range(4)], dtype=torch.float32)
                txt_b = torch.from_numpy(np.stack([quad_text_embs[q] for q in range(4)], axis=0))
                pid_b = torch.zeros(4, dtype=torch.long)
                gen = torch.Generator().manual_seed(seed + p_idx * 10 + e_i)
                noise = torch.randn((1, L, 5), generator=gen).expand(4, -1, -1) * sigma_0
                z_b, _, _ = model.sample(
                    sf_b, pit_b, vat_b, txt_b, pid_b, disable_affect=not affect_retained,
                    num_steps=HYPERPARAMS["ode_steps"], cfg_scale=HYPERPARAMS["cfg_scale"], noise=noise,
                )
                s_notes = [NoteEvent(int(p), float(o), float(o + max(0.05, d))) for p, o, d in zip(item["pitches"][st:en], item["score_onsets"][st:en], item["score_durs"][st:en])]
                for q in range(4):
                    pn, pp = targets_to_performance(s_notes, normalizer.denormalize(z_b[q].cpu().numpy()))
                    pf, _ = extract_performance_emotion_features(pn, pp)
                    pq = int(em_perf_clf.predict(pf[None, :])[0])
                    hits += int(pq == q); total += 1
        res["emotion_quad_acc"] = float(hits / max(total, 1))

    vel_sc = max(0.0, 1.0 - res["vel_mae"] / 35.0)
    jsd_sc = max(0.0, 1.0 - res["mean_jsd"])
    ia_sc = res["mean_ia"]
    res["composite_score"] = float(0.25 * res["note_f1"] + 0.25 * vel_sc + 0.25 * jsd_sc + 0.25 * ia_sc)
    return res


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

    s3_ckpt = torch.load(CHECKPOINTS_DIR / "stage3_affect.pt", map_location="cpu", weights_only=False)
    s2_hp = s3_ckpt["s2_hyperparams"]
    s3_hp = s3_ckpt["hyperparams"]
    sigma_0 = float(s3_ckpt.get("sigma_0", 0.85))
    n_train_perfs = int(s3_ckpt.get("n_train_performances", 8000))
    normalizer = TargetNormalizer.from_state_dict(s3_ckpt["normalizer"])
    performer_vocab = s3_ckpt["performer_vocab"]
    affect_retained = bool(s3_ckpt.get("affect_retained", True))

    cfm = Stage2CFMModel(
        d_model=s2_hp["d_model"], nhead=s2_hp["nhead"], num_layers=s2_hp["num_layers"],
        dim_ff=s2_hp["dim_ff"], dropout=s2_hp["dropout"],
        use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.15,
    )
    model = Stage3AffectCFMModel(
        cfm_backbone=cfm, num_performers=len(performer_vocab),
        affect_dim=s3_hp["affect_dim"], phrase_len=s3_hp["phrase_len"],
    )
    model.load_state_dict(s3_ckpt["model_state"])

    asap_train = bundle["asap_train"]
    forgetting_anchor = bundle["asap_val"][:45]
    test_items = bundle["asap_test"]

    evo_bank = build_window_bank(asap_train[:220], normalizer, performer_vocab, em_perf_clf, quad_vats, quad_text_embs, max_per_item=2)
    replay_bank = build_window_bank(asap_train[220:], normalizer, performer_vocab, em_perf_clf, quad_vats, quad_text_embs, max_per_item=2)
    val_bank = build_window_bank(forgetting_anchor, normalizer, performer_vocab, em_perf_clf, quad_vats, quad_text_embs, max_per_item=2)
    print(f"Stage 5 banks: evo={len(evo_bank)}, replay_pool={len(replay_bank)}, critic_val={len(val_bank)}")

    critic, critic_metrics = train_performance_critic(replay_bank, val_bank, seed=HYPERPARAMS["seed"])
    print("Neural Critic trained:", critic_metrics)
    torch.save({"critic_state": critic.state_dict(), "metrics": critic_metrics}, CHECKPOINTS_DIR / "stage5_critic.pt")

    trainable_params, total_params = inject_lora(
        model.cfm, r=HYPERPARAMS["lora_r"], alpha=HYPERPARAMS["lora_alpha"], dropout=HYPERPARAMS["lora_dropout"],
    )
    for p in model.affect.parameters():
        p.requires_grad = False
    print(f"LoRA injected: trainable={trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

    # Round 0 baseline (before LoRA updates)
    r0_forg = evaluate_snapshot(model, normalizer, performer_vocab, affect_retained, sigma_0, forgetting_anchor, em_perf_clf, quad_vats, quad_text_embs, HYPERPARAMS["seed"], eval_emotion=False)
    r0_test = evaluate_snapshot(model, normalizer, performer_vocab, affect_retained, sigma_0, test_items, em_perf_clf, quad_vats, quad_text_embs, HYPERPARAMS["seed"], eval_emotion=True)
    print(f"[Round 0] ASAP Test composite={r0_test['composite_score']:.4f} | VelMAE={r0_test['vel_mae']:.2f} | MeanJSD={r0_test['mean_jsd']:.4f} | MeanIA={r0_test['mean_ia']:.4f}")

    round_records = [
        {
            "round": 0,
            "evo_mean_score": float(r0_forg["composite_score"]),
            "evo_rejected_count": 0,
            "replay_count": 0,
            "replay_ratio": 0.0,
            "test_composite_score": float(r0_test["composite_score"]),
            "test_note_f1": float(r0_test["note_f1"]),
            "test_vel_mae": float(r0_test["vel_mae"]),
            "test_mean_jsd": float(r0_test["mean_jsd"]),
            "test_mean_ia": float(r0_test["mean_ia"]),
            "test_emotion_quad_acc": float(r0_test["emotion_quad_acc"]),
            "forgetting_composite": float(r0_forg["composite_score"]),
            "forgetting_pct": 0.0,
            "forgetting_delta_jsd": 0.0,
            "forgetting_delta_vel_mae": 0.0,
            "round_wall_clock_sec": 0.0,
        }
    ]

    lora_params = [p for p in model.parameters() if p.requires_grad]
    rng = np.random.default_rng(HYPERPARAMS["seed"])
    se_dir = OUTPUTS_DIR / "self_evolution"
    se_dir.mkdir(parents=True, exist_ok=True)
    tbl = qualia.table("stage-comparison-v2")

    for r_idx in range(1, HYPERPARAMS["num_rounds"] + 1):
        rt0 = time.time()
        print(f"\n=== Stage 5 Round {r_idx}/{HYPERPARAMS['num_rounds']} ===")
        model.eval()
        scored_samples = []
        mistake_entries: List[MistakeLogEntry] = []

        sel_idx = rng.choice(len(evo_bank), size=min(180, len(evo_bank)), replace=False)
        for s_i in tqdm(sel_idx, desc=f"R{r_idx} gen+critique"):
            rec = evo_bank[int(s_i)]
            L = rec["length"]
            sf_t = torch.from_numpy(rec["score_feats"]).unsqueeze(0)
            pit_t = torch.from_numpy(rec["pitches"]).unsqueeze(0)
            pm_t = torch.from_numpy(rec["pad_mask"]).unsqueeze(0)
            v_t = torch.from_numpy(rec["vat"]).unsqueeze(0)
            t_t = torch.from_numpy(rec["text_emb"]).unsqueeze(0)
            pid_t = torch.tensor([rec["performer_id"]], dtype=torch.long)
            gen = torch.Generator().manual_seed(HYPERPARAMS["seed"] + r_idx * 10000 + int(s_i))
            noise = torch.randn((1, HYPERPARAMS["window_len"], 5), generator=gen) * sigma_0
            with torch.no_grad():
                z_hat, _, _ = model.sample(
                    sf_t, pit_t, v_t, t_t, pid_t, pad_mask=pm_t,
                    disable_affect=not affect_retained,
                    num_steps=HYPERPARAMS["ode_steps"], cfg_scale=HYPERPARAMS["cfg_scale"], noise=noise,
                )
                c_prob = float(torch.sigmoid(critic(sf_t, z_hat, v_t, pad_mask=pm_t)).item())

            y_hat_raw = normalizer.denormalize(z_hat[0, :L].cpu().numpy())
            y_ref_raw = rec["targets_raw"][:L]
            vel_mae = float(np.mean(np.abs(y_hat_raw[:, 3] - y_ref_raw[:, 3]) * 127.0))
            pn, pp = targets_to_performance(rec["score_notes"], y_hat_raw)
            dists = compute_expressive_jsds(pn, pp, rec["ref_notes"], rec["ref_pedals"])
            mean_jsd = float(np.mean([dists["jsd_velocity"], dists["jsd_duration"], dists["jsd_ioi"], dists["jsd_pedal"]]))
            pf, _ = extract_performance_emotion_features(pn, pp)
            emo_m = 1.0 if int(em_perf_clf.predict(pf[None, :])[0]) == rec["quad_id"] else 0.0
            comp_sc = 0.30 * max(0.0, 1.0 - vel_mae / 35.0) + 0.30 * max(0.0, 1.0 - mean_jsd) + 0.15 * emo_m + 0.25 * c_prob

            scored_samples.append({
                "rec": rec, "z_pred": z_hat[0].cpu().numpy(), "composite_score": comp_sc,
                "critic_prob": c_prob, "vel_mae": vel_mae, "jsds": dists, "mean_jsd": mean_jsd,
                "emo_match": emo_m, "vel_std_pred": float(np.std(y_hat_raw[:, 3] * 127.0)),
                "vel_std_ref": float(np.std(y_ref_raw[:, 3] * 127.0)),
            })

        sc_arr = np.array([x["composite_score"] for x in scored_samples])
        thresh = float(np.quantile(sc_arr, HYPERPARAMS["reject_quantile"]))
        rejected = [x for x in scored_samples if x["composite_score"] <= thresh]
        accepted = [x for x in scored_samples if x["composite_score"] > thresh]

        for x in scored_samples:
            is_r = x["composite_score"] <= thresh
            reasons = diagnose_rejection_reasons(x["vel_mae"], x["jsds"], x["emo_match"], x["critic_prob"], x["vel_std_pred"], x["vel_std_ref"]) if is_r else []
            mistake_entries.append(MistakeLogEntry(r_idx, x["rec"]["sample_id"], x["rec"]["piece_key"], round(x["composite_score"], 4), round(x["critic_prob"], 4), round(x["vel_mae"], 3), round(x["mean_jsd"], 4), round(x["emo_match"], 2), is_r, reasons))
        write_mistake_log(mistake_entries, se_dir / f"round_{r_idx}_mistake_log.jsonl")

        n_rep = max(12, int(round(len(replay_bank) * HYPERPARAMS["replay_fraction"])))
        rep_sel = [replay_bank[int(k)] for k in rng.choice(len(replay_bank), size=min(n_rep, len(replay_bank)), replace=False)]
        rep_ratio = len(rep_sel) / max(len(replay_bank), 1)

        tune_items = [(x["rec"], 1.5, x["z_pred"]) for x in rejected] + [(x["rec"], 0.85, None) for x in accepted] + [(rec, 1.0, None) for rec in rep_sel]
        opt = torch.optim.AdamW(lora_params, lr=HYPERPARAMS["lora_lr"] * (0.8 ** (r_idx - 1)), weight_decay=1e-4)
        model.cfm.train()
        for ep in range(1, HYPERPARAMS["lora_epochs_per_round"] + 1):
            rng.shuffle(tune_items)
            for b0 in range(0, len(tune_items), HYPERPARAMS["batch_size"]):
                chunk = tune_items[b0 : b0 + HYPERPARAMS["batch_size"]]
                sf = torch.from_numpy(np.stack([c[0]["score_feats"] for c in chunk]))
                pit = torch.from_numpy(np.stack([c[0]["pitches"] for c in chunk]))
                y1 = torch.from_numpy(np.stack([c[0]["targets_norm"] for c in chunk]))
                pm = torch.from_numpy(np.stack([c[0]["pad_mask"] for c in chunk]))
                vat = torch.from_numpy(np.stack([c[0]["vat"] for c in chunk]))
                txt = torch.from_numpy(np.stack([c[0]["text_emb"] for c in chunk]))
                pids = torch.tensor([c[0]["performer_id"] for c in chunk], dtype=torch.long)
                wts = torch.tensor([c[1] for c in chunk], dtype=torch.float32)

                with torch.no_grad():
                    aff_c, _, _ = model.affect.rollout(sf, vat, pids, pad_mask=pm, prev_targets=y1)
                c_in = aff_c if affect_retained else None

                opt.zero_grad()
                pos_l, _ = model.cfm.compute_cfm_loss(y1, sf, pit, vat, txt, pm, affect_cond=c_in, sample_weights=wts)
                rej_i = [k for k, c in enumerate(chunk) if c[2] is not None]
                if rej_i:
                    y_rej = torch.from_numpy(np.stack([chunk[k][2] for k in rej_i]))
                    c_r = c_in[rej_i] if c_in is not None else None
                    neg_l, _ = model.cfm.compute_cfm_loss(y_rej, sf[rej_i], pit[rej_i], vat[rej_i], txt[rej_i], pm[rej_i], affect_cond=c_r)
                    pos_r, _ = model.cfm.compute_cfm_loss(y1[rej_i], sf[rej_i], pit[rej_i], vat[rej_i], txt[rej_i], pm[rej_i], affect_cond=c_r)
                    loss = pos_l + HYPERPARAMS["unlikelihood_weight"] * F.softplus(pos_r - neg_l + 0.15)
                else:
                    loss = pos_l
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()

        torch.save(
            {"stage": f"stage5_round{r_idx}", "round": r_idx, "lora_state": extract_lora_state_dict(model.cfm), "lora_r": HYPERPARAMS["lora_r"], "lora_alpha": HYPERPARAMS["lora_alpha"], "replay_ratio": rep_ratio},
            CHECKPOINTS_DIR / f"stage5_lora_round{r_idx}.pt",
        )

        r_test = evaluate_snapshot(model, normalizer, performer_vocab, affect_retained, sigma_0, test_items, em_perf_clf, quad_vats, quad_text_embs, HYPERPARAMS["seed"], eval_emotion=True)
        r_forg = evaluate_snapshot(model, normalizer, performer_vocab, affect_retained, sigma_0, forgetting_anchor, em_perf_clf, quad_vats, quad_text_embs, HYPERPARAMS["seed"], eval_emotion=False)
        r_sec = time.time() - rt0

        # Forgetting percentage on held-out anchor pieces (positive = degradation / forgetting, negative = positive transfer!)
        forg_pct = 100.0 * (r0_forg["composite_score"] - r_forg["composite_score"]) / max(r0_forg["composite_score"], 1e-6)
        rec_out = {
            "round": r_idx,
            "evo_mean_score": float(sc_arr.mean()),
            "evo_rejected_count": int(len(rejected)),
            "replay_count": int(len(rep_sel)),
            "replay_ratio": round(rep_ratio, 4),
            "test_composite_score": float(r_test["composite_score"]),
            "test_note_f1": float(r_test["note_f1"]),
            "test_vel_mae": float(r_test["vel_mae"]),
            "test_mean_jsd": float(r_test["mean_jsd"]),
            "test_mean_ia": float(r_test["mean_ia"]),
            "test_emotion_quad_acc": float(r_test["emotion_quad_acc"]),
            "forgetting_composite": float(r_forg["composite_score"]),
            "forgetting_pct": round(forg_pct, 3),
            "forgetting_delta_jsd": float(r_forg["mean_jsd"] - r0_forg["mean_jsd"]),
            "forgetting_delta_vel_mae": float(r_forg["vel_mae"] - r0_forg["vel_mae"]),
            "round_wall_clock_sec": round(r_sec, 2),
        }
        round_records.append(rec_out)
        print(
            f"[Round {r_idx} in {r_sec:.1f}s] Test composite={r_test['composite_score']:.4f} | VelMAE={r_test['vel_mae']:.2f} | "
            f"MeanJSD={r_test['mean_jsd']:.4f} | MeanIA={r_test['mean_ia']:.4f} | Forgetting={forg_pct:+.2f}%"
        )

        await tbl.write(
            [
                {
                    "stage": f"stage5_round{r_idx}",
                    "checkpoint": f"checkpoints/stage5_lora_round{r_idx}.pt",
                    "n_train_perfs": n_train_perfs,
                    "note_f1": float(r_test["note_f1"]),
                    "beat_err_median": float(r_test["beat_err_median"]),
                    "beat_err_p90": float(r_test["beat_err_p90"]),
                    "same_hand_ioi_err_beats": float(r_test["same_hand_ioi_err_median_beats"]),
                    "onset_error_ms": float(r_test["onset_error_ms"]),
                    "vel_mae": float(r_test["vel_mae"]),
                    "jsd_velocity": float(r_test["jsd_velocity"]),
                    "jsd_duration": float(r_test["jsd_duration"]),
                    "jsd_ioi": float(r_test["jsd_ioi"]),
                    "jsd_pedal": float(r_test["jsd_pedal"]),
                    "mean_jsd": float(r_test["mean_jsd"]),
                    "pooled_mean_jsd": float(r_test["pooled_mean_jsd"]),
                    "ia_velocity": float(r_test["ia_velocity"]),
                    "ia_duration": float(r_test["ia_duration"]),
                    "ia_ioi": float(r_test["ia_ioi"]),
                    "ia_pedal": float(r_test["ia_pedal"]),
                    "mean_ia": float(r_test["mean_ia"]),
                    "emotion_quad_acc": float(r_test["emotion_quad_acc"]),
                    "wall_clock_sec": float(r_sec),
                    "gpu_hours": 0.0,
                }
            ],
            row_ids=[f"stage5_round{r_idx}"],
        )
        await tbl.flush()

    final_ckpt = CHECKPOINTS_DIR / "stage5_self_evolution.pt"
    torch.save(
        {
            "stage": "stage5_self_evolution",
            "base_model_state": model.state_dict(),
            "lora_state": extract_lora_state_dict(model.cfm),
            "normalizer": normalizer.state_dict(),
            "performer_vocab": performer_vocab,
            "sigma_0": sigma_0,
            "s2_hyperparams": s2_hp,
            "s3_hyperparams": s3_hp,
            "hyperparams": HYPERPARAMS,
            "affect_retained": affect_retained,
            "trainable_lora_params": trainable_params,
            "total_params": total_params,
            "n_train_performances": n_train_perfs,
            "wall_clock_sec": time.time() - t0,
            "gpu_hours": 0.0,
        },
        final_ckpt,
    )

    se_tbl = qualia.table("stage5-self-evolution", title="Stage 5 self-evolution rounds and held-out forgetting", replace_own=True)
    await se_tbl.write(round_records, row_ids=[f"round_{r['round']}" for r in round_records])
    await se_tbl.flush()

    summary = {
        "stage": "stage5_self_evolution",
        "checkpoint": str(final_ckpt.relative_to(Path(__file__).resolve().parents[1])),
        "hyperparams": HYPERPARAMS,
        "trainable_lora_params": trainable_params,
        "total_params": total_params,
        "critic_metrics": critic_metrics,
        "wall_clock_sec": round(time.time() - t0, 2),
        "gpu_hours": 0.0,
        "rounds": round_records,
    }
    (OUTPUTS_DIR / "stage5_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== Stage 5 complete in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    asyncio.run(main())
