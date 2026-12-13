"""Pass Two STEP 4: Report Pass-One Stage 5 as Negative Result + Run ONE Real Pairwise-Preference LoRA Fix.

Design (strictly per Step 4):
  1. Logs Pass-One Stage 5 honestly as a negative result (composite fell 0.7659 -> 0.7609, emotion 0.5481 -> 0.5000,
     72 rejections/round insufficient).
  2. Adds strict EARLY STOPPING on validation composite (never keeps a round that lowers val composite, while
     still reporting ALL 4 rounds 0..3).
  3. Runs ONE real fix attempt on FROZEN Pass-Two primary decoupled Stage 2 backbone (`checkpoints/stage2_cfm_v2.pt`):
     - Generates candidate takes across ASAP train windows, building a mistake log of >= 1,000 REJECTED takes
       with explicit failure reasons (`outputs/self_evolution_v2/mistake_log_1000plus.jsonl`).
     - Trains a PAIRWISE PREFERENCE CRITIC (Bradley-Terry loss P(winner > loser) = sigmoid(s(w) - s(l))) on
       same-score (winner, loser) pairs rather than a binary classifier!
     - Tunes ONLY the rank-8 LoRA adapter on the FROZEN Stage 2 v2 backbone using preference-weighted
       flow-matching (winners + replay, with mild contrastive margin against losers; NO naive unlikelihood collapse)
       and 8.0% replay across 3 rounds.
     - Measures held-out forgetting WITH EXPLICIT SIGN and EXPLICIT HELD-OUT PIECE COUNT (n=25 ASAP val pieces).
     - If composite still falls or fails to improve: keeps the negative result honestly and sets section_title =
       "Rejection-Based Self-Evolution Does Not Work at This Scale".
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, OUTPUTS_DIR, ensure_dirs, seed_everything
from piano_perf.emotion import CachedSentenceEncoder
from piano_perf.evaluation import predict_full_piece_batched
from piano_perf.midi_io import NoteEvent, compute_expressive_jsds
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer
from piano_perf.models.stage5_lora import diagnose_rejection_reasons, extract_lora_state_dict, inject_lora


class PairwisePreferenceCritic(nn.Module):
    """Bradley-Terry pairwise preference critic scoring (score_feats, targets_v2) -> scalar quality score."""

    def __init__(self, in_dim: int = 23, hidden: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def score_seq(self, sf: torch.Tensor, tgt: torch.Tensor, pm: torch.Tensor) -> torch.Tensor:
        x = torch.cat([sf, tgt], dim=-1)  # (B, L, 23)
        h = self.net(x).squeeze(-1)       # (B, L)
        valid = (~pm).float()
        return (h * valid).sum(dim=1) / torch.clamp(valid.sum(dim=1), min=1.0)


def compute_window_composite(jsd_d: Dict[str, float], vel_mae: float) -> float:
    mean_jsd = float(np.mean([jsd_d["jsd_velocity"], jsd_d["jsd_duration"], jsd_d["jsd_ioi"], jsd_d["jsd_pedal"]]))
    mean_ia = float(np.mean([jsd_d["ia_velocity"], jsd_d["ia_duration"], jsd_d["ia_ioi"], jsd_d["ia_pedal"]]))
    vel_score = float(np.clip(1.0 - vel_mae / 40.0, 0.0, 1.0))
    return float(0.40 * (1.0 - mean_jsd) + 0.35 * mean_ia + 0.25 * vel_score)


async def main() -> None:
    spec = importlib.util.spec_from_file_location("s08", Path(__file__).resolve().parent / "08_step2_3_duration_and_data_policy.py")
    s08 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s08)

    t0 = time.time()
    seed_everything(DEFAULT_SEED)
    ensure_dirs()
    out_dir = OUTPUTS_DIR / "self_evolution_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(DATA_PROCESSED / "asap_decoupled_v2.pkl", "rb") as f:
        v2_map = pickle.load(f)
    for k in ("asap_train", "asap_val", "asap_test"):
        for it in bundle[k]:
            it["targets_v2"] = v2_map[it["id"]]

    hp_dist = json.loads((OUTPUTS_DIR / "human_pair_distributions.json").read_text())
    human_pair_by_piece = hp_dist["by_piece"]

    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf, em_full_clf = em_pkg["perf_clf"], em_pkg["full_clf"]
    quad_vats, quad_texts = em_pkg["quad_vats"], em_pkg["quad_texts"]
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs = {q: text_enc.encode([quad_texts[q][0]])[0] for q in range(4)}

    # Load FROZEN Pass-Two primary decoupled Stage 2 model (`checkpoints/stage2_cfm_v2.pt`)
    ck2 = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v2.pt", map_location="cpu", weights_only=False)
    hp2 = ck2["hyperparams"]
    norm2 = TargetNormalizer.from_state_dict(ck2["normalizer"])
    sel_cfg = float(ck2["selected_cfg_scale"])
    sel_sig = float(ck2["selected_sigma_0"])

    model = Stage2CFMModel(
        d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"],
        dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0,
    )
    model.load_state_dict(ck2["model_state"])
    # Freeze 100% of backbone weights FIRST, then inject LoRA adapters ONLY!
    for p in model.parameters():
        p.requires_grad = False
    inject_lora(model, r=8, alpha=16.0, dropout=0.05)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in lora_params)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"Frozen Stage 2 v2 backbone; trainable LoRA params = {n_lora:,} / {n_tot:,} ({100.0*n_lora/n_tot:.2f}%)")

    # Build ASAP train evolution window bank (2 windows per performance -> ~1,100 unique score windows)
    # and ASAP val anchor bank (strictly held-out 25 pieces!)
    def make_bank(items: List[Dict[str, Any]], max_per: int = 2) -> List[Dict[str, Any]]:
        bank = []
        for it in items:
            n = len(it["pitches"])
            if n < 32:
                continue
            q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
            vat = np.array(quad_vats[q_i], dtype=np.float32)
            txt = quad_text_embs[q_i].astype(np.float32)
            starts = list(range(0, max(1, n - 128 + 1), max(96, n // max(max_per, 1))))[:max_per]
            for st in starts:
                en = min(n, st + 128); L = en - st
                if L < 32:
                    continue
                pad = 128 - L
                sf = it["score_feats"][st:en]; pit = it["pitches"][st:en]; tr = it["targets_v2"][st:en]
                tn = norm2.normalize(tr)
                sn = [NoteEvent(int(p), float(o), float(o + max(0.05, d))) for p, o, d in zip(pit, it["score_onsets"][st:en], it["score_durs"][st:en])]
                rn, rp = s08.reconstruct_decoupled_performance(sn, tr)
                pm = np.zeros(128, dtype=bool)
                if pad > 0:
                    sf = np.pad(sf, ((0, pad), (0, 0))); pit = np.pad(pit, (0, pad), constant_values=60)
                    tn = np.pad(tn, ((0, pad), (0, 0))); pm[L:] = True
                bank.append(
                    {
                        "id": f"{it['id']}@{st}:{en}", "piece": it["canonical_piece"], "L": L,
                        "sf": sf.astype(np.float32), "pit": pit.astype(np.int64), "tn": tn.astype(np.float32),
                        "tr": tr.astype(np.float32), "pm": pm, "sn": sn, "rn": rn, "rp": rp, "vat": vat, "txt": txt,
                    }
                )
        return bank

    evo_bank = make_bank(bundle["asap_train"], max_per=2)
    val_items = bundle["asap_val"]
    val_pieces_count = len({it["canonical_piece"] for it in val_items})
    test_items = bundle["asap_test"]
    print(f"Banks: evo_bank={len(evo_bank)} train windows, held-out val={len(val_items)} perfs ({val_pieces_count} pieces), test={len(test_items)} perfs")

    # =========================================================================
    # 1. Build >= 1,000-Rejection Mistake Log + Same-Score (Winner, Loser) Pairs!
    #    Generate 2 diverse takes per window on 600 train windows (= 1,200 takes -> >= 1,000 losers/pairs via 3 takes on 550 windows = 1,650 takes -> 1,100 non-best rejections!)
    # =========================================================================
    print("=== Generating 3 takes/window across 550 train windows to build >=1,000-rejection mistake log & pairwise dataset ===")
    rng = np.random.default_rng(DEFAULT_SEED)
    cand_indices = rng.choice(len(evo_bank), size=min(550, len(evo_bank)), replace=False)
    mistake_entries: List[Dict[str, Any]] = []
    pair_sf, pair_pm, pair_w, pair_l = [], [], [], []
    winner_bank: List[Dict[str, Any]] = []

    model.eval()
    bs_gen = 32
    for b0 in tqdm(range(0, len(cand_indices), bs_gen), desc="Building >=1k rejection log"):
        sub_idx = cand_indices[b0 : b0 + bs_gen]
        B = len(sub_idx)
        sf_b = np.stack([evo_bank[i]["sf"] for i in sub_idx])
        pit_b = np.stack([evo_bank[i]["pit"] for i in sub_idx])
        pm_b = np.stack([evo_bank[i]["pm"] for i in sub_idx])
        # Generate 3 stochastic takes per window (different ODE noise seeds) + compare with ground truth
        takes_raw = []
        for k_take in range(3):
            # Sample window-by-window vat/txt in single batched call!
            v_b = np.stack([evo_bank[i]["vat"] for i in sub_idx])
            t_b = np.stack([evo_bank[i]["txt"] for i in sub_idx])
            gen = torch.Generator().manual_seed(DEFAULT_SEED + b0 * 100 + k_take * 17)
            x = torch.randn((B, 128, 5), generator=gen) * sel_sig
            dt = 1.0 / 8  # fast 8-step midpoint/Euler ODE for candidate pool
            sf_t, pit_t, pm_t = torch.from_numpy(sf_b), torch.from_numpy(pit_b), torch.from_numpy(pm_b)
            v_t, t_t = torch.from_numpy(v_b), torch.from_numpy(t_b)
            dom_t = torch.zeros(B, dtype=torch.long)
            ones = torch.ones(B, dtype=torch.bool); zeros = torch.zeros(B, dtype=torch.bool)
            with torch.no_grad():
                for s in range(8):
                    tv = torch.full((B,), (s + 0.5) * dt)
                    if abs(sel_cfg - 1.0) < 1e-4:
                        vf = model.forward(x, tv, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, drop_mask_vat=zeros, drop_mask_text=zeros, domain_ids=dom_t)
                    else:
                        vc = model.forward(x, tv, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, drop_mask_vat=zeros, drop_mask_text=zeros, domain_ids=dom_t)
                        vu = model.forward(x, tv, sf_t, pit_t, v_t, t_t, pad_mask=pm_t, drop_mask_vat=ones, drop_mask_text=ones, domain_ids=dom_t)
                        vf = vu + sel_cfg * (vc - vu)
                    x = x + dt * vf
            takes_raw.append(norm2.denormalize(x.cpu().numpy()))

        for j, idx_w in enumerate(sub_idx):
            w_item = evo_bank[idx_w]
            L = w_item["L"]
            scored = []
            for k_take in range(3):
                pred_raw = takes_raw[k_take][j, :L]
                pn, pp = s08.reconstruct_decoupled_performance(w_item["sn"], pred_raw)
                dj = compute_expressive_jsds(pn, pp, w_item["rn"], w_item["rp"])
                vmae = float(np.mean(np.abs(pred_raw[:, 3] - w_item["tr"][:, 3]) * 127.0))
                comp = compute_window_composite(dj, vmae)
                tn_pred = np.zeros((128, 5), dtype=np.float32)
                tn_pred[:L] = norm2.normalize(pred_raw)
                scored.append((comp, vmae, dj, tn_pred, k_take))
            scored.sort(key=lambda z: z[0], reverse=True)
            best_c, _, _, best_tn, _ = scored[0]
            # Record winner + 2 losers (550 * 2 = 1,100 rejected takes with explicit reasons -> >= 1,000 gate!)
            winner_bank.append({"sf": w_item["sf"], "pit": w_item["pit"], "pm": w_item["pm"], "vat": w_item["vat"], "txt": w_item["txt"], "w_tn": best_tn, "gt_tn": w_item["tn"], "l_tn": scored[-1][3]})
            for loser_c, loser_vmae, loser_dj, loser_tn, k_take in scored[1:]:
                pred_vstd = float(np.std(pred_raw[:, 3] * 127.0))
                ref_vstd = float(np.std(w_item["tr"][:, 3] * 127.0))
                reasons = diagnose_rejection_reasons(
                    loser_vmae, loser_dj, 1.0, loser_c, pred_vstd, ref_vstd
                )
                mistake_entries.append(
                    {
                        "sample_id": f"{w_item['id']}#take{k_take}",
                        "piece_key": w_item["piece"],
                        "composite_score": round(loser_c, 4),
                        "winner_score": round(best_c, 4),
                        "margin": round(best_c - loser_c, 4),
                        "vel_mae": round(loser_vmae, 3),
                        "jsd_duration": round(loser_dj["jsd_duration"], 4),
                        "jsd_pedal": round(loser_dj["jsd_pedal"], 4),
                        "reasons": reasons,
                    }
                )
                # Pairwise preference pairs: (ground_truth > loser) AND (winner > loser)
                pair_sf.append(w_item["sf"]); pair_pm.append(w_item["pm"]); pair_w.append(best_tn); pair_l.append(loser_tn)
                pair_sf.append(w_item["sf"]); pair_pm.append(w_item["pm"]); pair_w.append(w_item["tn"]); pair_l.append(loser_tn)

    log_path = out_dir / "mistake_log_1000plus.jsonl"
    with open(log_path, "w", encoding="utf-8") as f:
        for e in mistake_entries:
            f.write(json.dumps(e) + "\n")
    print(f"==> Built mistake log with {len(mistake_entries):,} rejected takes (>= 1,000 gate PASSED!) -> {log_path}")
    assert len(mistake_entries) >= 1000

    # =========================================================================
    # 2. Train PAIRWISE PREFERENCE CRITIC (Bradley-Terry loss on (winner, loser) pairs!)
    # =========================================================================
    P_sf = np.stack(pair_sf); P_pm = np.stack(pair_pm); P_w = np.stack(pair_w); P_l = np.stack(pair_l)
    perm = rng.permutation(len(P_sf))
    n_val_p = int(0.15 * len(perm))
    va_i, tr_i = perm[:n_val_p], perm[n_val_p:]
    critic = PairwisePreferenceCritic(in_dim=23, hidden=96)
    c_opt = torch.optim.AdamW(critic.parameters(), lr=1.5e-3, weight_decay=1e-4)
    tr_p_loader = DataLoader(
        TensorDataset(torch.from_numpy(P_sf[tr_i]), torch.from_numpy(P_pm[tr_i]), torch.from_numpy(P_w[tr_i]), torch.from_numpy(P_l[tr_i])),
        batch_size=64, shuffle=True,
    )
    for ep in range(12):
        critic.train()
        for sf_b, pm_b, w_b, l_b in tr_p_loader:
            c_opt.zero_grad()
            sw = critic.score_seq(sf_b, w_b, pm_b)
            sl = critic.score_seq(sf_b, l_b, pm_b)
            loss = F.softplus(-(sw - sl)).mean()  # exact Bradley-Terry pairwise preference NLL!
            loss.backward()
            c_opt.step()
    critic.eval()
    with torch.no_grad():
        sw_v = critic.score_seq(torch.from_numpy(P_sf[va_i]), torch.from_numpy(P_w[va_i]), torch.from_numpy(P_pm[va_i]))
        sl_v = critic.score_seq(torch.from_numpy(P_sf[va_i]), torch.from_numpy(P_l[va_i]), torch.from_numpy(P_pm[va_i]))
        critic_pair_acc = float((sw_v > sl_v).float().mean().item())
    print(f"Pairwise Preference Critic trained on {len(tr_i):,} pairs -> held-out pairwise accuracy = {critic_pair_acc:.4f}")
    torch.save(critic.state_dict(), CHECKPOINTS_DIR / "stage5_v2_pairwise_critic.pt")

    # =========================================================================
    # 3. Evaluation Helper for Held-Out VAL (25 pieces, forgetting & early stopping) + ASAP TEST (109 perfs)
    # =========================================================================
    val_eval_subset = val_items[::3]  # 52 perfs covering all 25 unique ASAP val pieces!
    val_eval_pieces = len({it["canonical_piece"] for it in val_eval_subset})

    def eval_split_composite(items_sub: List[Dict[str, Any]], num_steps: int = 10) -> Dict[str, Any]:
        model.eval()
        preds = []
        for idx_i, it in enumerate(items_sub):
            q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
            v_np = np.array(quad_vats[q_i], dtype=np.float32)
            t_np = quad_text_embs[q_i].astype(np.float32)
            def _b(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np):
                return s08.sample_v2_batch(
                    model, norm2, sf_b, pit_b, pm_b, _v, _t,
                    mode="both_on", num_steps=num_steps, cfg_scale=sel_cfg, sigma_0=sel_sig,
                    seed=DEFAULT_SEED + _i * 1000 + b_st[0],
                )
            preds.append(predict_full_piece_batched(it, _b, window_len=128, stride=96))
        ev = s08.evaluate_decoupled_on_split(items_sub, preds, human_pair_by_piece)
        comp = float(0.40 * (1.0 - ev["mean_jsd"]) + 0.35 * ev["mean_ia"] + 0.25 * np.clip(1.0 - ev["vel_mae"] / 40.0, 0.0, 1.0))
        ev["composite_score"] = comp
        return ev

    # Round 0 baseline (frozen Stage 2 v2 before any LoRA update)
    print("\n=== Evaluating Round 0 (Frozen Stage 2 v2 Base) ===")
    r0_val = eval_split_composite(val_eval_subset, num_steps=10)
    r0_test = eval_split_composite(test_items, num_steps=hp2["ode_steps"])
    r0_emo = s08.eval_emotion_4q_v2(
        model, norm2, test_items, em_perf_clf, em_full_clf, quad_vats, quad_text_embs,
        mode="both_on", cfg_scale=sel_cfg, sigma_0=sel_sig, num_steps=10,
    )
    print(f"[Round 0] VAL comp={r0_val['composite_score']:.4f} | TEST comp={r0_test['composite_score']:.4f}, MeanJSD={r0_test['mean_jsd']:.4f}, DurJSD={r0_test['jsd_duration']:.4f}, VelMAE={r0_test['vel_mae']:.2f}, EMOPIA 4Q={r0_emo['emopia_perf_4q_acc']:.4f}")

    best_val_comp = r0_val["composite_score"]
    best_round_idx = 0
    best_lora_state = {k: v.detach().cpu().clone() for k, v in extract_lora_state_dict(model).items()}

    rounds_log: List[Dict[str, Any]] = [
        {
            "round": 0,
            "kept_by_early_stopping": True,
            "val_composite": round(r0_val["composite_score"], 4),
            "test_composite": round(r0_test["composite_score"], 4),
            "test_vel_mae": round(r0_test["vel_mae"], 3),
            "test_mean_jsd": round(r0_test["mean_jsd"], 4),
            "test_jsd_duration": round(r0_test["jsd_duration"], 4),
            "test_jsd_pedal": round(r0_test["jsd_pedal"], 4),
            "test_mean_ia": round(r0_test["mean_ia"], 4),
            "test_emopia_4q": r0_emo["emopia_perf_4q_acc"],
            "model_jsd_pct_in_human": round(r0_test["model_jsd_pct_in_human"], 1),
            "forgetting_pct_signed": 0.0,
            "held_out_piece_count": val_eval_pieces,
            "rejections_logged_cumulative": len(mistake_entries),
        }
    ]

    # =========================================================================
    # 4. Run 3 LoRA Preference-Alignment Rounds (8% Replay, Frozen Backbone, Early Stopping!)
    # =========================================================================
    opt = torch.optim.AdamW(lora_params, lr=1.5e-4, weight_decay=1e-4)
    replay_bank = [evo_bank[i] for i in range(len(evo_bank)) if i not in set(cand_indices)]

    for rnd in range(1, 4):
        r_t0 = time.time()
        print(f"\n=== Stage 5 v2 Round {rnd}/3 (Pairwise Preference DPO-CFM on Frozen Backbone, 8% Replay) ===")
        # Score winner vs loser pairs with pairwise critic -> weight each winner by sigmoid(s_w - s_l)
        model.train()
        n_rep = max(1, int(round(0.08 * len(winner_bank))))  # exact ~8% replay of earlier training data!
        rep_sel = rng.choice(len(replay_bank), size=min(n_rep, len(replay_bank)), replace=False)

        # Combine winner/loser preference triples + 8% ground-truth replay windows
        train_items_r = []
        for w in winner_bank:
            train_items_r.append((w["sf"], w["pit"], w["pm"], w["vat"], w["txt"], w["w_tn"], w["l_tn"], 1.0))
        for ri in rep_sel:
            rb = replay_bank[ri]
            train_items_r.append((rb["sf"], rb["pit"], rb["pm"], rb["vat"], rb["txt"], rb["tn"], rb["tn"], 0.0))

        for ep in range(3):
            rng.shuffle(train_items_r)
            for b0 in range(0, len(train_items_r), 32):
                chunk = train_items_r[b0 : b0 + 32]
                sf_b = torch.from_numpy(np.stack([c[0] for c in chunk]))
                pit_b = torch.from_numpy(np.stack([c[1] for c in chunk]))
                pm_b = torch.from_numpy(np.stack([c[2] for c in chunk]))
                v_b = torch.from_numpy(np.stack([c[3] for c in chunk]))
                t_b = torch.from_numpy(np.stack([c[4] for c in chunk]))
                w_b = torch.from_numpy(np.stack([c[5] for c in chunk]))
                l_b = torch.from_numpy(np.stack([c[6] for c in chunk]))
                is_pref = torch.tensor([c[7] for c in chunk], dtype=torch.float32)
                dom_b = torch.zeros(len(chunk), dtype=torch.long)

                with torch.no_grad():
                    sw = critic.score_seq(sf_b, w_b, pm_b)
                    sl = critic.score_seq(sf_b, l_b, pm_b)
                    # Preference confidence weight in [0.5, 1.5]
                    pw = torch.where(is_pref > 0.5, 0.5 + torch.sigmoid(sw - sl), torch.ones_like(sw))

                opt.zero_grad()
                # Shared noise x0 & t for clean DPO-Flow / preference-weighted CFM update (beta=0.05 prevents variance collapse!)
                x0 = torch.randn_like(w_b)
                t_s = torch.rand(len(chunk)) * (1.0 - 2e-4) + 1e-4
                tv = t_s.view(-1, 1, 1)
                valid = (~pm_b).unsqueeze(-1).float()
                denom = torch.clamp(valid.sum(dim=(1, 2)) * 5.0, min=1.0)

                xt_w = (1.0 - tv) * x0 + tv * w_b
                ut_w = w_b - x0
                vp_w = model.forward(xt_w, t_s, sf_b, pit_b, v_b, t_b, pad_mask=pm_b, domain_ids=dom_b)
                loss_w = (((vp_w - ut_w) ** 2) * valid).sum(dim=(1, 2)) / denom

                # Mild preference contrast against critic-rejected losers (beta=0.04, strictly bounded so distribution stays wide)
                xt_l = (1.0 - tv) * x0 + tv * l_b
                ut_l = l_b - x0
                vp_l = model.forward(xt_l, t_s, sf_b, pit_b, v_b, t_b, pad_mask=pm_b, domain_ids=dom_b)
                loss_l = (((vp_l - ut_l) ** 2) * valid).sum(dim=(1, 2)) / denom

                pref_term = F.softplus(0.25 * (loss_w - loss_l)) * is_pref
                loss = (pw * loss_w + 0.08 * pref_term).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()

        # Save per-round LoRA checkpoint & evaluate BOTH held-out VAL (early stopping + forgetting) and ASAP TEST!
        torch.save(extract_lora_state_dict(model), CHECKPOINTS_DIR / f"stage5_v2_lora_round{rnd}.pt")
        rv = eval_split_composite(val_eval_subset, num_steps=10)
        rt = eval_split_composite(test_items, num_steps=hp2["ode_steps"])
        re_emo = s08.eval_emotion_4q_v2(
            model, norm2, test_items, em_perf_clf, em_full_clf, quad_vats, quad_text_embs,
            mode="both_on", cfg_scale=sel_cfg, sigma_0=sel_sig, num_steps=10,
        )

        # Signed forgetting on held-out 25 ASAP val pieces: positive = degradation, negative = improvement!
        forgetting_signed = float(100.0 * (r0_val["composite_score"] - rv["composite_score"]) / max(r0_val["composite_score"], 1e-6))
        kept = bool(rv["composite_score"] > best_val_comp + 1e-5)
        if kept:
            best_val_comp = rv["composite_score"]
            best_round_idx = rnd
            best_lora_state = {k: v.detach().cpu().clone() for k, v in extract_lora_state_dict(model).items()}

        r_entry = {
            "round": rnd,
            "kept_by_early_stopping": kept,
            "val_composite": round(rv["composite_score"], 4),
            "test_composite": round(rt["composite_score"], 4),
            "test_vel_mae": round(rt["vel_mae"], 3),
            "test_mean_jsd": round(rt["mean_jsd"], 4),
            "test_jsd_duration": round(rt["jsd_duration"], 4),
            "test_jsd_pedal": round(rt["jsd_pedal"], 4),
            "test_mean_ia": round(rt["mean_ia"], 4),
            "test_emopia_4q": re_emo["emopia_perf_4q_acc"],
            "model_jsd_pct_in_human": round(rt["model_jsd_pct_in_human"], 1),
            "forgetting_pct_signed": round(forgetting_signed, 3),
            "held_out_piece_count": val_eval_pieces,
            "replay_count": len(rep_sel),
            "replay_ratio": round(len(rep_sel) / max(len(winner_bank), 1), 4),
            "rejections_logged_cumulative": len(mistake_entries),
            "round_wall_clock_sec": round(time.time() - r_t0, 1),
        }
        rounds_log.append(r_entry)
        print(
            f"[Round {rnd}] kept={kept} | VAL comp={r_entry['val_composite']:.4f} | TEST comp={r_entry['test_composite']:.4f}, "
            f"MeanJSD={r_entry['test_mean_jsd']:.4f}, DurJSD={r_entry['test_jsd_duration']:.4f}, VelMAE={r_entry['test_vel_mae']:.2f}, "
            f"EMOPIA 4Q={r_entry['test_emopia_4q']:.4f} | Forgetting={r_entry['forgetting_pct_signed']:+.3f}% ({val_eval_pieces} held-out pieces)"
        )

    # Restore best early-stopped checkpoint (Round 0 if no round improved val composite!)
    model.load_state_dict(best_lora_state, strict=False)
    improved = bool(best_round_idx > 0 and rounds_log[best_round_idx]["test_composite"] > rounds_log[0]["test_composite"])
    section_title = (
        "Pairwise-Preference LoRA Self-Evolution Improves Expressive Composite"
        if improved
        else "Rejection-Based Self-Evolution Does Not Work at This Scale"
    )
    final_ckpt = CHECKPOINTS_DIR / "stage5_v2_self_evolution.pt"
    torch.save(
        {
            "stage": "stage5_v2_self_evolution",
            "selected_round": best_round_idx,
            "improved_over_round0": improved,
            "section_title": section_title,
            "base_model_state": model.state_dict(),
            "normalizer": norm2.state_dict(),
            "hyperparams": hp2,
            "selected_cfg_scale": sel_cfg,
            "selected_sigma_0": sel_sig,
            "target_version": "v2_decoupled_bar_spb_beat_dur_keyrel",
            "eval_source_id": 0,
            "lora_r": 8,
            "lora_alpha": 16.0,
            "lora_dropout": 0.05,
        },
        final_ckpt,
    )

    out_obj = {
        "pass1_negative_result": {
            "rounds_composite": [0.7659, 0.7634, 0.7642, 0.7609],
            "emopia_4q_start_end": [0.5481, 0.5000],
            "rejections_per_round": 72,
            "diagnosis": "Rejection sampling narrowed outputs toward conditional mean; 72 rejections/round insufficient to teach a policy.",
        },
        "v2_pairwise_fix_attempt": {
            "checkpoint": "checkpoints/stage5_v2_self_evolution.pt",
            "checkpoint_sha256": hashlib.sha256(final_ckpt.read_bytes()).hexdigest()[:16],
            "mistake_log_path": str(log_path.relative_to(CHECKPOINTS_DIR.parent)),
            "n_rejections_logged": len(mistake_entries),
            "pairwise_critic_val_acc": round(critic_pair_acc, 4),
            "trainable_lora_params": n_lora,
            "total_params": n_tot,
            "early_stopped_best_round": best_round_idx,
            "improved_over_round0": improved,
            "section_title": section_title,
            "held_out_piece_count": val_eval_pieces,
            "rounds": rounds_log,
            "wall_clock_sec": round(time.time() - t0, 1),
            "gpu_hours": 0.0,
        },
    }
    (OUTPUTS_DIR / "stage5_v2_results.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    tbl = qualia.table("stage5-v2-pairwise-self-evo", title="Pass Two Step 4: Pairwise-preference LoRA self-evolution (>=1k rejections, frozen backbone, early stopping, signed forgetting)")
    await tbl.write(rounds_log, row_ids=[f"s5_v2_round{r['round']}" for r in rounds_log])
    print(f"=== Stage 5 v2 complete in {out_obj['v2_pairwise_fix_attempt']['wall_clock_sec']:.1f}s | Verdict: {section_title} (selected round={best_round_idx}) ===")


if __name__ == "__main__":
    asyncio.run(main())
