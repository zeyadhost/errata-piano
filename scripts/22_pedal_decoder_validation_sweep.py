"""Validation-only decoder recalibration diagnosis for pedal intervals.

Builds a no-training cache of interval-head predictions and human reference segments,
then sweeps decoder hyperparameters on the validation split only. This does not train
or evaluate a newly selected setting on the frozen test split.
"""

from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from piano_perf.config import CHECKPOINTS_DIR, DEFAULT_SEED, OUTPUTS_DIR, SPLIT_FILE, seed_everything
from piano_perf.datasets import extract_asap_aligned_performance
from piano_perf.evaluation import load_asap_score_alignment_map
from piano_perf.midi_io import js_divergence_hist, parse_midi_performance

CACHE_PATH = OUTPUTS_DIR / "pedal_decoder_prediction_cache_valtest.pkl"
OUT_PATH = OUTPUTS_DIR / "pedal_decoder_validation_sweep.json"
G: Dict[str, Any] = {}


def load_s15():
    spec15 = importlib.util.spec_from_file_location("s15", ROOT / "scripts" / "15_cpass_step3_pedal_interval_head.py")
    s15 = importlib.util.module_from_spec(spec15)
    spec15.loader.exec_module(s15)
    return s15


def init_worker() -> None:
    torch.set_num_threads(1)
    seed_everything(DEFAULT_SEED)
    s15 = load_s15()
    p_ck = torch.load(CHECKPOINTS_DIR / "stage3_pedal_interval_head.pt", map_location="cpu", weights_only=False)
    pmodel = s15.PedalIntervalTransformer(d_model=128, nhead=4, num_layers=4, dim_ff=256, dropout=0.12)
    pmodel.load_state_dict(p_ck["model_state"])
    pmodel.eval()
    G.update({"s15": s15, "pmodel": pmodel})


def build_one(job: Tuple[str, str, Dict[str, Any]]) -> Dict[str, Any] | None:
    split_name, root_s, row_dict = job
    row = pd.Series(row_dict)
    root = Path(root_s)
    it = extract_asap_aligned_performance(root, row)
    if it is None:
        return None
    s15 = G["s15"]
    pr = s15.predict_pedal_piece(G["pmodel"], it, source_id=0)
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
        "score_onsets": np.asarray(it["score_onsets"], dtype=np.float32),
        "score_durs": np.asarray(it["score_durs"], dtype=np.float32),
        "b0": b0,
        "b1": b1,
        "ref_segs": [(float(a), float(b), float(c)) for a, b, c in ref_segs],
        "hold_prob": np.asarray(pr["hold_prob"], dtype=np.float32),
        "onset_prob": np.asarray(pr["onset_prob"], dtype=np.float32),
        "release_prob": np.asarray(pr["release_prob"], dtype=np.float32),
        "offset_log1p": np.asarray(pr["offset_log1p"], dtype=np.float32),
        "depth_probs": np.asarray(pr["depth_probs"], dtype=np.float32),
    }


def build_cache() -> Dict[str, List[Dict[str, Any]]]:
    if CACHE_PATH.exists():
        with CACHE_PATH.open("rb") as f:
            return pickle.load(f)
    split = json.loads(SPLIT_FILE.read_text())
    asap_root = ROOT / "data" / "raw" / "asap-dataset"
    meta = pd.read_csv(asap_root / "metadata.csv")
    meta_by_id = {str(r["midi_performance"]): r for _i, r in meta.iterrows()}
    jobs = []
    for split_name in ["val", "test"]:
        for path in split["performances"][split_name]:
            row = meta_by_id.get(path)
            if row is not None and float(row.get("robust_note_alignment", 0.0)) == 1.0:
                jobs.append((split_name, str(asap_root), row.to_dict()))
    print(f"building decoder cache for {len(jobs)} aligned performances", flush=True)
    with mp.get_context("fork").Pool(processes=8, initializer=init_worker) as pool:
        rows = [x for x in pool.map(build_one, jobs, chunksize=2) if x is not None]
    out = {"val": [r for r in rows if r["split"] == "val"], "test": [r for r in rows if r["split"] == "test"]}
    for split_name in ["val", "test"]:
        order = {p: i for i, p in enumerate(split["performances"][split_name])}
        out[split_name].sort(key=lambda x: order[x["id"]])
    with CACHE_PATH.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {CACHE_PATH}", flush=True)
    return out


def smooth_hold(hold_prob: np.ndarray) -> np.ndarray:
    hp = hold_prob.astype(np.float64).copy()
    if len(hp) >= 3:
        hp = 0.2 * np.r_[hp[0], hp[:-1]] + 0.6 * hp + 0.2 * np.r_[hp[1:], hp[-1]]
    return hp


def decode_param(
    item: Dict[str, Any],
    tau_hold: float,
    tau_split: float,
    min_split_beats: float,
    active_end_weight: float,
    depth_mode: str,
    seed: int = 0,
) -> List[Tuple[float, float, float]]:
    score_onsets = np.asarray(item["score_onsets"], dtype=np.float64)
    hold_prob = np.asarray(item["hold_prob"], dtype=np.float64)
    onset_prob = np.asarray(item["onset_prob"], dtype=np.float64)
    offset_log1p = np.asarray(item["offset_log1p"], dtype=np.float64)
    depth_probs = np.asarray(item["depth_probs"], dtype=np.float64)
    n = len(score_onsets)
    hp = smooth_hold(hold_prob)
    active = hp >= tau_hold
    bounds: List[Tuple[float, float, int, int]] = []
    i = 0
    min_seg_beats = 0.15
    while i < n:
        if not active[i]:
            i += 1
            continue
        s_i = i
        j = i + 1
        while j < n and active[j]:
            if (score_onsets[j] - score_onsets[s_i]) >= min_split_beats and onset_prob[j] >= tau_split and (
                j + 1 >= n or onset_prob[j] >= onset_prob[j - 1]
            ):
                break
            j += 1
        s_b = float(score_onsets[s_i])
        pred_dur_from_offset = float(np.expm1(np.clip(offset_log1p[s_i], 0.0, 3.5)))
        e_active = float(score_onsets[j - 1]) + 0.20
        if j < n and active[j]:
            e_b = max(s_b + min_seg_beats, float(score_onsets[j]) - 0.10)
        else:
            e_off = s_b + max(min_seg_beats, pred_dur_from_offset)
            e_b = active_end_weight * e_active + (1.0 - active_end_weight) * e_off
        if (e_b - s_b) >= min_seg_beats:
            bounds.append((s_b, e_b, s_i, j - 1))
        i = j

    centers = np.array([44.0, 68.0, 92.0, 112.0, 126.0], dtype=np.float64)
    rng = np.random.default_rng(seed)
    out: List[Tuple[float, float, float]] = []
    for s_b, e_b, s_i, e_i in bounds:
        dp = depth_probs[s_i:e_i + 1].mean(axis=0) if e_i >= s_i else depth_probs.mean(axis=0)
        dp = dp / max(float(dp.sum()), 1e-8)
        if depth_mode == "argmax_center":
            d = float(centers[int(np.argmax(dp))])
        elif depth_mode == "expected_center":
            d = float(np.sum(dp * centers))
        elif depth_mode == "sample_center":
            d = float(centers[int(rng.choice(5, p=dp))])
        else:
            raise ValueError(depth_mode)
        out.append((s_b, e_b, d))
    return out


def weighted_hist(samples: List[Tuple[float, float]]) -> np.ndarray:
    # samples are (value, weight); bins fixed externally by caller in weighted_jsd
    raise NotImplementedError


def weighted_hist_jsd(a: List[Tuple[float, float]], b: List[Tuple[float, float]], bins: np.ndarray) -> float:
    def wh(x):
        h = np.zeros(len(bins) - 1, dtype=np.float64)
        for v, w in x:
            bi = int(np.searchsorted(bins, v, side="right") - 1)
            if 0 <= bi < len(h):
                h[bi] += max(0.0, float(w))
        s = h.sum()
        return h / s if s > 0 else h
    p, q = wh(a), wh(b)
    if p.sum() == 0 and q.sum() == 0:
        return 0.0
    m = 0.5 * (p + q)
    def kl(x, y):
        mask = (x > 0) & (y > 0)
        return float(np.sum(x[mask] * np.log(x[mask] / y[mask])))
    return float(np.sqrt(max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))))


def score_item(item: Dict[str, Any], pred: List[Tuple[float, float, float]], dwell_bins: np.ndarray, depth_bins: np.ndarray) -> Dict[str, float]:
    s15 = load_s15()
    ref = item["ref_segs"]
    interval = s15.score_pedal_intervals(pred, ref, item["b0"], item["b1"])
    pdwell = np.clip(np.array([e - s for s, e, _ in pred], dtype=np.float64), 0, 32)
    rdwell = np.clip(np.array([e - s for s, e, _ in ref], dtype=np.float64), 0, 32)
    dwell = 0.0 if len(pdwell) == 0 and len(rdwell) == 0 else float(js_divergence_hist(pdwell, rdwell, dwell_bins))
    pdw = [(d, max(0.0, e - s)) for s, e, d in pred if d >= 32.0]
    rdw = [(d, max(0.0, e - s)) for s, e, d in ref if d >= 32.0]
    depth = weighted_hist_jsd(pdw, rdw, depth_bins)
    return {
        "iou": float(interval["pedal_interval_iou"]),
        "start_err": float(interval["pedal_start_err_beats"]),
        "end_err": float(interval["pedal_end_err_beats"]),
        "dwell_jsd": dwell,
        "depth_jsd": depth,
        "n_pred": float(len(pred)),
        "n_ref": float(len(ref)),
    }


def human_floors(items: List[Dict[str, Any]], dwell_bins: np.ndarray, depth_bins: np.ndarray) -> Dict[str, float]:
    by_piece: Dict[str, List[Dict[str, Any]]] = {}
    for x in items:
        by_piece.setdefault(x["canonical_piece"], []).append(x)
    vals = {"dwell": [], "depth": [], "iou": []}
    s15 = load_s15()
    for grp in by_piece.values():
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                a, b = grp[i], grp[j]
                sa, sb = a["ref_segs"], b["ref_segs"]
                da = np.clip([e - s for s, e, _ in sa], 0, 32)
                db = np.clip([e - s for s, e, _ in sb], 0, 32)
                vals["dwell"].append(float(js_divergence_hist(da, db, dwell_bins)))
                wa = [(d, max(0.0, e - s)) for s, e, d in sa if d >= 32]
                wb = [(d, max(0.0, e - s)) for s, e, d in sb if d >= 32]
                vals["depth"].append(weighted_hist_jsd(wa, wb, depth_bins))
                b0, b1 = max(a["b0"], b["b0"]), max(a["b1"], b["b1"])
                vals["iou"].append(float(s15.score_pedal_intervals(sa, sb, b0, b1)["pedal_interval_iou"]))
    return {k: float(np.mean(v)) if v else float("nan") for k, v in vals.items()}


def main() -> None:
    t0 = time.time()
    cache = build_cache()
    val = cache["val"]
    print(f"val cache items: {len(val)}", flush=True)
    dwell_bins = np.concatenate([[0.0], np.geomspace(0.05, 32.0, 20)])
    depth_bins = np.linspace(32.0, 128.0, 21)
    floors = human_floors(val, dwell_bins, depth_bins)

    configs = []
    for depth_mode in ["argmax_center", "expected_center", "sample_center"]:
        for tau_hold in [0.58, 0.64, 0.70]:
            for tau_split in [0.45, 0.50, 0.55, 0.60, 0.70, 1.10]:
                for min_split in [0.75, 1.25, 1.75]:
                    configs.append({
                        "depth_mode": depth_mode,
                        "tau_hold": tau_hold,
                        "tau_split": tau_split,
                        "min_split_beats": min_split,
                        "active_end_weight": 0.75,
                    })
    # Refine the end-weight only at the current published split/hold setting and at a stricter split setting.
    for tau_split in [0.45, 0.60, 1.10]:
        for w in [0.0, 0.25, 0.5, 1.0]:
            configs.append({
                "depth_mode": "expected_center",
                "tau_hold": 0.64,
                "tau_split": tau_split,
                "min_split_beats": 0.75,
                "active_end_weight": w,
            })

    rows = []
    for ci, cfg in enumerate(configs):
        per = []
        for ii, item in enumerate(val):
            pred = decode_param(item, cfg["tau_hold"], cfg["tau_split"], cfg["min_split_beats"], cfg["active_end_weight"], cfg["depth_mode"], DEFAULT_SEED + 100000 + ci * 1000 + ii)
            per.append(score_item(item, pred, dwell_bins, depth_bins))
        row = dict(cfg)
        for k in ["iou", "start_err", "end_err", "dwell_jsd", "depth_jsd", "n_pred"]:
            row[k] = float(np.mean([x[k] for x in per]))
        row["dwell_ratio_to_human"] = row["dwell_jsd"] / floors["dwell"]
        row["depth_ratio_to_human"] = row["depth_jsd"] / floors["depth"]
        row["n_pred_mean"] = row.pop("n_pred")
        rows.append(row)
        if ci % 25 == 0:
            print(f"swept {ci + 1}/{len(configs)}", flush=True)

    baseline = [r for r in rows if r["depth_mode"] == "argmax_center" and r["tau_hold"] == 0.64 and r["tau_split"] == 0.45 and r["min_split_beats"] == 0.75 and r["active_end_weight"] == 0.75][0]
    # Approximate published empirical-depth baseline is not represented exactly here; argmax is the deterministic control.
    rows_sorted_dwell = sorted(rows, key=lambda r: (r["dwell_jsd"], -r["iou"]))
    rows_sorted_joint = sorted(rows, key=lambda r: r["dwell_ratio_to_human"] + r["depth_ratio_to_human"] - 0.25 * r["iou"])
    out = {
        "wall_clock_sec": round(time.time() - t0, 2),
        "provenance": {
            "script": "scripts/22_pedal_decoder_validation_sweep.py",
            "selection_split": "harness/asap_split_v1.json validation only",
            "cache": str(CACHE_PATH),
            "depth_metric_approximation": "active depth weighted by segment duration in score beats; final frozen-test numbers must use the published 10Hz performance-time metric",
            "seed": DEFAULT_SEED,
        },
        "human_floors_validation": floors,
        "baseline_deterministic_argmax_current_decode": baseline,
        "n_configs": len(rows),
        "top_by_dwell": rows_sorted_dwell[:15],
        "top_by_joint": rows_sorted_joint[:15],
        "all_rows": rows,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"floors": floors, "baseline": baseline, "top_by_dwell": rows_sorted_dwell[:5], "top_by_joint": rows_sorted_joint[:5]}, indent=2), flush=True)
    print(f"wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
