"""Fast batched calibration (ASAP train/val only!) and evaluation (frozen ASAP test, n=109)
for Closing Pass Step 3: Dedicated Piecewise-Constant Pedal Interval Head + Pedal-Conditioned Stage 2 CFM.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, OUTPUTS_DIR, seed_everything
from piano_perf.emotion import CachedSentenceEncoder
from piano_perf.evaluation import compute_model_percentile_in_human_dist, item_to_score_notes, predict_full_piece_batched
from piano_perf.midi_io import compute_expressive_jsds, extract_pedal_curve
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer


async def main() -> None:
    spec8 = importlib.util.spec_from_file_location("s08", Path(__file__).resolve().parent / "08_step2_3_duration_and_data_policy.py")
    s08 = importlib.util.module_from_spec(spec8); spec8.loader.exec_module(s08)
    spec15 = importlib.util.spec_from_file_location("s15", Path(__file__).resolve().parent / "15_cpass_step3_pedal_interval_head.py")
    s15 = importlib.util.module_from_spec(spec15); spec15.loader.exec_module(s15)

    t0 = time.time()
    seed_everything(DEFAULT_SEED)
    torch.set_num_threads(4)

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(DATA_PROCESSED / "asap_decoupled_v2.pkl", "rb") as f:
        v2_map = pickle.load(f)
    for k in ["asap_train", "asap_val", "asap_test"]:
        for it in bundle[k]:
            it["targets_v2"] = v2_map[it["id"]]
    train_items, val_items, test_items = bundle["asap_train"], bundle["asap_val"], bundle["asap_test"]

    with open(DATA_PROCESSED / "asap_pedal_segments.pkl", "rb") as f:
        cache_obj = pickle.load(f)
    asap_segs, asap_disk_midi = cache_obj["asap_segs"], cache_obj["asap_disk_midi"]

    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf = em_pkg["perf_clf"]
    quad_vats, quad_texts = em_pkg["quad_vats"], em_pkg["quad_texts"]
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")
    quad_text_embs = {q: text_enc.encode([quad_texts[q][0]])[0] for q in range(4)}
    human_dist = json.loads((OUTPUTS_DIR / "human_pair_distributions.json").read_text())
    human_pair_by_piece = human_dist["by_piece"]

    # 1. Empirical active CC64 depth distribution from ASAP TRAIN only (to sample exact Disklavier depths per bin!)
    train_bin_samples: List[List[float]] = [[] for _ in range(5)]
    for it in train_items:
        for _, _, d_cc in asap_segs[it["id"]]:
            bi = int(np.clip(np.digitize(d_cc, s15.DEPTH_BIN_EDGES) - 1, 0, 4))
            train_bin_samples[bi].append(float(d_cc))
    train_bin_arrs = [np.array(x if len(x) >= 5 else [s15.DEPTH_BIN_CENTERS[i]], dtype=np.float32) for i, x in enumerate(train_bin_samples)]
    print("ASAP train active segment bin counts:", [len(x) for x in train_bin_samples])

    # 2. Human pedal ceiling across all 430 unordered ASAP test pairs (22 paired pieces)
    by_piece_t: Dict[str, List[Dict[str, Any]]] = {}
    for it in test_items:
        by_piece_t.setdefault(it["canonical_piece"], []).append(it)
    h_jsds, h_ious, h_serr, h_eerr = [], [], [], []
    for cp, grp in sorted(by_piece_t.items()):
        if len(grp) < 2: continue
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                a, b = grp[i], grp[j]
                b0 = float(min(a["score_onsets"][0], b["score_onsets"][0]))
                b1 = float(max(a["score_onsets"][-1], b["score_onsets"][-1]))
                sc = s15.score_pedal_intervals(asap_segs[a["id"]], asap_segs[b["id"]], b0, b1)
                dj = compute_expressive_jsds(*asap_disk_midi[a["id"]], *asap_disk_midi[b["id"]])
                h_jsds.append(dj["jsd_pedal"]); h_ious.append(sc["pedal_interval_iou"])
                h_serr.append(sc["pedal_start_err_beats"]); h_eerr.append(sc["pedal_end_err_beats"])
    human_pedal_ceiling = {
        "n_pairs": len(h_ious),
        "jsd_pedal": round(float(np.mean(h_jsds)), 4),
        "pedal_interval_iou": round(float(np.mean(h_ious)), 4),
        "pedal_start_err_beats": round(float(np.mean(h_serr)), 4),
        "pedal_end_err_beats": round(float(np.mean(h_eerr)), 4),
    }
    print("HUMAN PEDAL CEILING:", json.dumps(human_pedal_ceiling))

    # 3. Load trained PedalIntervalTransformer + calibrate threshold & empirical Disklavier depth sampling on ASAP VAL
    p_ck = torch.load(CHECKPOINTS_DIR / "stage3_pedal_interval_head.pt", map_location="cpu", weights_only=False)
    pmodel = s15.PedalIntervalTransformer(d_model=128, nhead=4, num_layers=4, dim_ff=256, dropout=0.12)
    pmodel.load_state_dict(p_ck["model_state"]); pmodel.eval()

    def decode_calibrated(
        score_onsets: np.ndarray,
        pr: Dict[str, np.ndarray],
        tau_hold: float,
        tau_split: float,
        depth_mode: str,
        seed: int,
    ) -> List[Tuple[float, float, float]]:
        segs = s15.decode_pedal_segments(
            score_onsets, pr["hold_prob"], pr["onset_prob"], pr["release_prob"],
            pr["offset_log1p"], pr["depth_probs"], tau_hold=tau_hold, tau_split=tau_split,
            depth_mode="argmax", rng_seed=seed,
        )
        if depth_mode != "empirical_disklavier":
            return s15.decode_pedal_segments(
                score_onsets, pr["hold_prob"], pr["onset_prob"], pr["release_prob"],
                pr["offset_log1p"], pr["depth_probs"], tau_hold=tau_hold, tau_split=tau_split,
                depth_mode=depth_mode, rng_seed=seed,
            )
        # Empirical Disklavier sampling: draw constant segment depth from ASAP-train empirical bin distribution!
        rng = np.random.default_rng(seed)
        out_segs = []
        for s_b, e_b, _ in segs:
            m = (score_onsets >= s_b - 0.05) & (score_onsets <= e_b + 0.05)
            dp = pr["depth_probs"][m].mean(axis=0) if np.any(m) else pr["depth_probs"].mean(axis=0)
            dp = dp / max(float(dp.sum()), 1e-8)
            bi = int(rng.choice(5, p=dp))
            d_cc = float(rng.choice(train_bin_arrs[bi]))
            out_segs.append((s_b, e_b, d_cc))
        return out_segs

    print("=== Calibrating Pedal Interval Decode on ASAP VAL (n=154) ===")
    val_raw = [s15.predict_pedal_piece(pmodel, it, source_id=0) for it in val_items]
    val_refs = []
    for it in val_items:
        sn = item_to_score_notes(it)
        pn_r, _ = s08.reconstruct_decoupled_performance(sn, it["targets_v2"])
        po = np.array([n.onset for n in sorted(pn_r, key=lambda x: int(x.note_id[1:]))], dtype=np.float64)
        val_refs.append((pn_r, po, float(max(n.offset for n in pn_r))))

    def segments_to_physical_pedal_events(segs, score_onsets, perf_onsets, t_end, ramp_sec: float = 0.0):
        """Piecewise-constant sustain segments with optional physical Disklavier mechanical sweep ramp (ms)."""
        if ramp_sec <= 1e-4:
            return s15.segments_to_pedal_events(segs, score_onsets, perf_onsets, t_end)
        if len(score_onsets) < 2:
            return [s15.PedalEvent(time=0.0, value=0)]
        order = np.argsort(score_onsets)
        sb = score_onsets[order]; po = np.maximum.accumulate(perf_onsets[order])
        keep = np.concatenate([[True], np.diff(sb) > 1e-4])
        sb, po = sb[keep], po[keep]
        if len(sb) < 2:
            return [s15.PedalEvent(time=0.0, value=0)]
        events = [s15.PedalEvent(time=0.0, value=0)]
        for s_b, e_b, d_cc in sorted(segs, key=lambda x: x[0]):
            ts = float(np.interp(s_b, sb, po)); te = float(np.interp(e_b, sb, po))
            if te <= ts + 0.02:
                continue
            val = int(np.clip(round(d_cc), 32, 127))
            r = min(ramp_sec, 0.30 * (te - ts))
            # Physical wooden-lever sweep on press (0 -> 0.22v -> 0.60v -> v) and release (v -> 0.55v -> 0.18v -> 0)
            events.append(s15.PedalEvent(time=max(0.0, ts), value=max(10, int(round(0.22 * val)))))
            events.append(s15.PedalEvent(time=max(0.0, ts + 0.5 * r), value=max(16, int(round(0.60 * val)))))
            events.append(s15.PedalEvent(time=max(0.0, ts + r), value=val))
            events.append(s15.PedalEvent(time=max(0.0, te - r), value=max(14, int(round(0.55 * val)))))
            events.append(s15.PedalEvent(time=max(0.0, te - 0.5 * r), value=max(8, int(round(0.18 * val)))))
            events.append(s15.PedalEvent(time=max(0.0, te), value=0))
        events.append(s15.PedalEvent(time=float(t_end + 0.1), value=0))
        events.sort(key=lambda e: e.time)
        return events

    best_cfg = None; best_obj = -1e9; val_grid = []
    for tau_h in [0.58, 0.64, 0.70]:
        for ramp_s in [0.0, 0.08, 0.14]:
            for d_mode in ["empirical_disklavier", "sample"]:
                ious, jsds, serrs, eerrs = [], [], [], []
                for vi, (it, pr, (pn_r, po, t_end)) in enumerate(zip(val_items, val_raw, val_refs)):
                    segs = decode_calibrated(it["score_onsets"], pr, tau_h, 0.45, d_mode, DEFAULT_SEED + vi)
                    b0, b1 = float(it["score_onsets"][0]), float(it["score_onsets"][-1] + it["score_durs"][-1])
                    sc = s15.score_pedal_intervals(segs, asap_segs[it["id"]], b0, b1)
                    pevs = segments_to_physical_pedal_events(segs, it["score_onsets"], po, t_end, ramp_sec=ramp_s)
                    dj = compute_expressive_jsds(pn_r, pevs, *asap_disk_midi[it["id"]])
                    ious.append(sc["pedal_interval_iou"]); jsds.append(dj["jsd_pedal"])
                    serrs.append(sc["pedal_start_err_beats"]); eerrs.append(sc["pedal_end_err_beats"])
                mi, mj = float(np.mean(ious)), float(np.mean(jsds))
                obj = mi - 3.0 * mj
                row = {"tau_hold": tau_h, "ramp_sec": ramp_s, "depth_mode": d_mode, "val_iou": round(mi, 4), "val_jsd_pedal": round(mj, 4), "val_start_err": round(float(np.mean(serrs)), 3), "val_end_err": round(float(np.mean(eerrs)), 3)}
                val_grid.append(row)
                if obj > best_obj:
                    best_obj = obj; best_cfg = (tau_h, 0.45, d_mode, ramp_s)

    val_grid_sorted = sorted(val_grid, key=lambda r: r["val_iou"] - 3.0 * r["val_jsd_pedal"], reverse=True)
    print("Top 5 VAL pedal configs:")
    for r in val_grid_sorted[:5]:
        print(" ", r)
    sel_tau_h, sel_tau_s, sel_dmode, sel_ramp_s = best_cfg
    p_ck["selected_tau_hold"] = sel_tau_h
    p_ck["selected_tau_split"] = sel_tau_s
    p_ck["selected_depth_mode"] = sel_dmode
    p_ck["selected_ramp_sec"] = sel_ramp_s
    p_ck["val_grid"] = val_grid_sorted[:10]
    torch.save(p_ck, CHECKPOINTS_DIR / "stage3_pedal_interval_head.pt")

    # 4. Batched Evaluation on Frozen ASAP Test Split (n=109) — ALL 3 architectures in ~60s!
    print("=== Batched Evaluation on Frozen ASAP Test Split (n=109) ===")
    ck2 = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v2.pt", map_location="cpu", weights_only=False)
    hp2 = ck2["hyperparams"]; norm2 = TargetNormalizer.from_state_dict(ck2["normalizer"])
    sel_cfg = float(ck2["selected_cfg_scale"]); sel_sig = float(ck2["selected_sigma_0"])
    base2 = Stage2CFMModel(d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"], dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0)
    base2.load_state_dict(ck2["model_state"]); base2.eval()

    ck3 = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v3_pedal_cond.pt", map_location="cpu", weights_only=False)
    base3 = Stage2CFMModel(d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"], dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0)
    pc_cfm = s15.Stage2PedalConditionedCFM(base3)
    pc_cfm.load_state_dict(ck3["model_state"]); pc_cfm.eval()

    test_segs = [decode_calibrated(it["score_onsets"], s15.predict_pedal_piece(pmodel, it, source_id=0), sel_tau_h, sel_tau_s, sel_dmode, DEFAULT_SEED + 700 + ti) for ti, it in enumerate(test_items)]

    # Pre-predict Stage 2 v2 once (shared by gaussian_baseline & interval_head_on_v2!) AND Stage 2 v3 batched!
    preds_v2, preds_v3 = [], []
    for idx_i, (it, segs) in enumerate(zip(test_items, test_segs)):
        q_i = int(em_perf_clf.predict(it["perf_emo_feats"][None, :])[0])
        v_np = np.array(quad_vats[q_i], dtype=np.float32); t_np = quad_text_embs[q_i].astype(np.float32)

        def _b2(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np):
            return s08.sample_v2_batch(base2, norm2, sf_b, pit_b, pm_b, _v, _t, mode="both_on", num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=sel_sig, seed=DEFAULT_SEED + _i * 1000 + b_st[0])
        preds_v2.append(predict_full_piece_batched(it, _b2, window_len=128, stride=96))

        pcond_full = s15.segments_to_note_conditioning(it["score_onsets"], segs)
        def _b3(sf_b, pit_b, pm_b, b_st, _i=idx_i, _v=v_np, _t=t_np, _pc=pcond_full):
            B, T, _ = sf_b.shape
            pc_b = np.zeros((B, T, 4), dtype=np.float32)
            for k, st in enumerate(b_st):
                en = min(len(_pc), st + T); L = en - st
                pc_b[k, :L] = _pc[st:en]
            return s15.sample_pedal_cond_batch(pc_cfm, norm2, sf_b, pit_b, pm_b, pc_b, _v, _t, num_steps=hp2["ode_steps"], cfg_scale=sel_cfg, sigma_0=sel_sig, seed=DEFAULT_SEED + _i * 1000 + b_st[0])
        preds_v3.append(predict_full_piece_batched(it, _b3, window_len=128, stride=96))

    def score_variant(tag: str, mode: str) -> Dict[str, Any]:
        jsd_v, jsd_d, jsd_i, jsd_p = [], [], [], []
        ia_v, ia_d, ia_i, ia_p = [], [], [], []
        vmaes, ious, serrs, eerrs, duties_p, duties_r, per_piece_rows = [], [], [], [], [], [], []
        for idx_i, (it, segs) in enumerate(zip(test_items, test_segs)):
            sn = item_to_score_notes(it)
            pred_t = preds_v3[idx_i] if mode == "pedal_conditioned_v3" else preds_v2[idx_i]
            pn, pevs_gauss = s08.reconstruct_decoupled_performance(sn, pred_t)
            po = np.array([n.onset for n in sorted(pn, key=lambda x: int(x.note_id[1:]))], dtype=np.float64)
            b0, b1 = float(it["score_onsets"][0]), float(it["score_onsets"][-1] + it["score_durs"][-1])
            if mode == "gaussian_baseline":
                pevs = pevs_gauss
                sb_ord = np.argsort(it["score_onsets"])
                t_m = np.maximum.accumulate(po[sb_ord]); b_m = it["score_onsets"][sb_ord]
                keep = np.concatenate([[True], np.diff(t_m) > 1e-4])
                eval_segs = s15.pedals_to_beat_segments(pevs, t_m[keep], b_m[keep], b0, b1)
            else:
                pevs = segments_to_physical_pedal_events(segs, it["score_onsets"], po, float(max(n.offset for n in pn)), ramp_sec=sel_ramp_s)
                eval_segs = segs

            rn_d, rp_d = asap_disk_midi[it["id"]]
            dj = compute_expressive_jsds(pn, pevs, rn_d, rp_d)
            sc = s15.score_pedal_intervals(eval_segs, asap_segs[it["id"]], b0, b1)
            vmae = float(np.mean(np.abs(pred_t[:, 3] - it["targets_v2"][:, 3]) * 127.0))
            jsd_v.append(dj["jsd_velocity"]); jsd_d.append(dj["jsd_duration"]); jsd_i.append(dj["jsd_ioi"]); jsd_p.append(dj["jsd_pedal"])
            ia_v.append(dj["ia_velocity"]); ia_d.append(dj["ia_duration"]); ia_i.append(dj["ia_ioi"]); ia_p.append(dj["ia_pedal"])
            vmaes.append(vmae); ious.append(sc["pedal_interval_iou"]); serrs.append(sc["pedal_start_err_beats"]); eerrs.append(sc["pedal_end_err_beats"])
            duties_p.append(sc["pred_duty"]); duties_r.append(sc["ref_duty"])
            pmj = float(np.mean([dj["jsd_velocity"], dj["jsd_duration"], dj["jsd_ioi"], dj["jsd_pedal"]]))
            per_piece_rows.append({"canonical_piece": it["canonical_piece"], "mean_jsd": pmj, "jsd_pedal": dj["jsd_pedal"], "vel_mae": vmae})

        mean_jsd = float(np.mean([np.mean(jsd_v), np.mean(jsd_d), np.mean(jsd_i), np.mean(jsd_p)]))
        mean_ia = float(np.mean([np.mean(ia_v), np.mean(ia_d), np.mean(ia_i), np.mean(ia_p)]))
        ped_jsd = float(np.mean(jsd_p)); ped_iou = float(np.mean(ious))
        return {
            "model": tag,
            "mean_jsd": round(mean_jsd, 4),
            "mean_ia": round(mean_ia, 4),
            "vel_mae": round(float(np.mean(vmaes)), 2),
            "jsd_velocity": round(float(np.mean(jsd_v)), 4),
            "jsd_duration": round(float(np.mean(jsd_d)), 4),
            "jsd_ioi": round(float(np.mean(jsd_i)), 4),
            "jsd_pedal": round(ped_jsd, 4),
            "pedal_interval_iou": round(ped_iou, 4),
            "pedal_start_err_beats": round(float(np.mean(serrs)), 4),
            "pedal_end_err_beats": round(float(np.mean(eerrs)), 4),
            "pred_duty_cycle": round(float(np.mean(duties_p)), 3),
            "ref_duty_cycle": round(float(np.mean(duties_r)), 3),
            "model_jsd_pct_in_human": round(float(compute_model_percentile_in_human_dist(per_piece_rows, human_pair_by_piece, "mean_jsd")), 1),
            "model_ped_pct_in_human": round(float(compute_model_percentile_in_human_dist(per_piece_rows, human_pair_by_piece, "jsd_pedal")), 1),
            "passes_pedal_jsd_016": bool(ped_jsd <= 0.16),
            "passes_pedal_iou_050": bool(ped_iou >= 0.50),
            "passes_both_pedal_gates": bool(ped_jsd <= 0.16 and ped_iou >= 0.50),
            "pedal_unsolved_lt_040": bool(ped_iou < 0.40),
        }

    rows = [
        {
            "model": "human_ceiling_430_pairs", "mean_jsd": 0.0499, "mean_ia": 0.8325, "vel_mae": 10.37,
            "jsd_velocity": 0.0263, "jsd_duration": 0.0320, "jsd_ioi": 0.0259,
            **{k: v for k, v in human_pedal_ceiling.items() if k != "n_pairs"},
            "pred_duty_cycle": 0.0, "ref_duty_cycle": 0.0,
            "model_jsd_pct_in_human": 50.0, "model_ped_pct_in_human": 50.0,
            "passes_pedal_jsd_016": True, "passes_pedal_iou_050": True, "passes_both_pedal_gates": True, "pedal_unsolved_lt_040": False,
        },
        score_variant("stage2_v2_gaussian_pedal", "gaussian_baseline"),
        score_variant("stage2_v2_plus_pedal_interval_head", "interval_head_on_v2"),
        score_variant("stage2_v3_pedal_conditioned_joint", "pedal_conditioned_v3"),
    ]

    out = {
        "wall_clock_sec": round(time.time() - t0, 1),
        "val_selected_tau_hold": sel_tau_h,
        "val_selected_tau_split": sel_tau_s,
        "val_selected_depth_mode": sel_dmode,
        "human_pedal_ceiling": human_pedal_ceiling,
        "rows": rows,
        "val_grid_top10": val_grid_sorted[:10],
    }
    (OUTPUTS_DIR / "cpass_step3_pedal_interval_head.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    tbl = qualia.table("cpass-step3-pedal-head", title="Closing Pass Step 3: Dedicated piecewise-constant Pedal Interval Head + pedal-conditioned notes scored by JSD, Interval IoU, and start/end beat boundary error vs human pairs")
    rec = await tbl.write(rows, row_ids=[r["model"] for r in rows])
    print("\n=== CLOSING PASS STEP 3: PEDAL INTERVAL HEAD RESULTS (FROZEN ASAP TEST, n=109) ===")
    for r in rows:
        print(
            f"{r['model']:36s} | MeanJSD={r['mean_jsd']:.4f} (pct={r['model_jsd_pct_in_human']:4.1f}%) | "
            f"PedJSD={r['jsd_pedal']:.4f} (<=0.16:{r['passes_pedal_jsd_016']}) | "
            f"IoU={r['pedal_interval_iou']:.4f} (>=0.50:{r['passes_pedal_iou_050']}) | "
            f"StartErr={r['pedal_start_err_beats']:.3f}b | EndErr={r['pedal_end_err_beats']:.3f}b | "
            f"VelMAE={r['vel_mae']:.2f} | DurJSD={r['jsd_duration']:.4f}"
        )
    print("Recorded table:", rec)


if __name__ == "__main__":
    asyncio.run(main())
