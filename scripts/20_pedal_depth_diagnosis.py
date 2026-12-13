"""No-training pedal diagnosis for the published Stage2-CFM + pedal interval head.

Frozen split: harness/asap_split_v1.json. This script only runs inference and measurement.
It writes outputs/pedal_depth_diagnosis.json.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import multiprocessing as mp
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

from piano_perf.config import CHECKPOINTS_DIR, DATA_PROCESSED, DEFAULT_SEED, OUTPUTS_DIR, SPLIT_FILE, seed_everything
from piano_perf.datasets import extract_asap_aligned_performance
from piano_perf.evaluation import item_to_score_notes, load_asap_score_alignment_map, predict_full_piece_batched
from piano_perf.midi_io import (
    compute_expressive_jsds,
    extract_performance_distributions,
    js_divergence_hist,
    parse_midi_performance,
)
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer


def load_script_modules():
    spec8 = importlib.util.spec_from_file_location("s08", ROOT / "scripts" / "08_step2_3_duration_and_data_policy.py")
    s08 = importlib.util.module_from_spec(spec8)
    spec8.loader.exec_module(s08)
    spec15 = importlib.util.spec_from_file_location("s15", ROOT / "scripts" / "15_cpass_step3_pedal_interval_head.py")
    s15 = importlib.util.module_from_spec(spec15)
    spec15.loader.exec_module(s15)
    return s08, s15


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_item_job(job: Tuple[str, Dict[str, Any]]) -> Dict[str, Any] | None:
    root_s, row_dict = job
    row = pd.Series(row_dict)
    return extract_asap_aligned_performance(Path(root_s), row)


def train_depth_job(job: Tuple[str, str, str]) -> List[float]:
    root_s, _midi_path, pf_rel = job
    s08, s15 = load_script_modules()
    try:
        root = Path(root_s)
        am = load_asap_score_alignment_map(root, pf_rel)
        if len(am["matched"]) < 8:
            return []
        t_arr, b_arr = s15.build_time_to_beat_map(am)
        midi_path = root / _midi_path
        _notes, pedals, _dur = parse_midi_performance(midi_path)
        beats = [float(d["onset_beat"]) for d in am["matched"].values()]
        b0, b1 = min(beats), max(beats) + 1.0
        return [float(d) for _s, _e, d in s15.pedals_to_beat_segments(pedals, t_arr, b_arr, b0, b1)]
    except Exception:
        return []


G: Dict[str, Any] = {}


def init_analysis_worker(train_bin_values: List[List[float]]) -> None:
    torch.set_num_threads(1)
    seed_everything(DEFAULT_SEED)
    s08, s15 = load_script_modules()
    ck2 = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v2.pt", map_location="cpu", weights_only=False)
    hp2 = ck2["hyperparams"]
    base = Stage2CFMModel(
        d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"],
        dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True,
        use_text_emb=True, cond_dropout_prob=0.0,
    )
    base.load_state_dict(ck2["model_state"])
    base.eval()
    norm = TargetNormalizer.from_state_dict(ck2["normalizer"])

    p_ck = torch.load(CHECKPOINTS_DIR / "stage3_pedal_interval_head.pt", map_location="cpu", weights_only=False)
    pmodel = s15.PedalIntervalTransformer(d_model=128, nhead=4, num_layers=4, dim_ff=256, dropout=0.12)
    pmodel.load_state_dict(p_ck["model_state"])
    pmodel.eval()
    G.update({
        "s08": s08, "s15": s15, "base": base, "norm": norm, "ck2": ck2, "hp2": hp2,
        "pmodel": pmodel, "p_ck": p_ck,
        "train_bin_arrs": [np.array(x if len(x) >= 5 else [s15.DEPTH_BIN_CENTERS[i]], dtype=np.float32) for i, x in enumerate(train_bin_values)],
    })


def hist_norm(samples: np.ndarray, bins: np.ndarray) -> List[float]:
    x = np.asarray(samples, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [0.0] * (len(bins) - 1)
    h, _ = np.histogram(x, bins=bins)
    h = h.astype(np.float64)
    s = float(h.sum())
    return (h / s if s > 0 else h).round(8).tolist()


def active_samples(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x[x >= 32.0]


def active_depth_jsd(pred_x: np.ndarray, ref_x: np.ndarray, depth_bins: np.ndarray) -> float:
    pa, ra = active_samples(pred_x), active_samples(ref_x)
    if len(pa) == 0 and len(ra) == 0:
        return 0.0
    return float(js_divergence_hist(pa, ra, depth_bins))


def dwell_durations(segs: List[Tuple[float, float, float]]) -> np.ndarray:
    return np.array([max(0.0, float(e - s)) for s, e, _d in segs], dtype=np.float64)


def collapse_fraction(x: np.ndarray) -> Tuple[float, float]:
    xa = active_samples(x)
    if len(xa) == 0:
        return float("nan"), float("nan")
    mu = float(np.mean(xa))
    return float(np.mean(np.abs(xa - mu) <= 5.0)), mu


def empirical_decode(score_onsets: np.ndarray, pr: Dict[str, np.ndarray], seed: int) -> List[Tuple[float, float, float]]:
    s15 = G["s15"]
    p_ck = G["p_ck"]
    tau_h = float(p_ck.get("selected_tau_hold", 0.64))
    tau_s = float(p_ck.get("selected_tau_split", 0.45))
    mode = str(p_ck.get("selected_depth_mode", "empirical_disklavier"))
    base_segs = s15.decode_pedal_segments(
        score_onsets, pr["hold_prob"], pr["onset_prob"], pr["release_prob"], pr["offset_log1p"], pr["depth_probs"],
        tau_hold=tau_h, tau_split=tau_s, depth_mode="argmax", rng_seed=seed,
    )
    if mode != "empirical_disklavier":
        return s15.decode_pedal_segments(
            score_onsets, pr["hold_prob"], pr["onset_prob"], pr["release_prob"], pr["offset_log1p"], pr["depth_probs"],
            tau_hold=tau_h, tau_split=tau_s, depth_mode=mode, rng_seed=seed,
        )
    rng = np.random.default_rng(seed)
    out = []
    for s_b, e_b, _ in base_segs:
        m = (score_onsets >= s_b - 0.05) & (score_onsets <= e_b + 0.05)
        dp = pr["depth_probs"][m].mean(axis=0) if np.any(m) else pr["depth_probs"].mean(axis=0)
        dp = dp / max(float(dp.sum()), 1e-8)
        bi = int(rng.choice(5, p=dp))
        d_cc = float(rng.choice(G["train_bin_arrs"][bi]))
        out.append((s_b, e_b, d_cc))
    return out


def analyze_piece(job: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
    idx, it = job
    s08, s15 = G["s08"], G["s15"]
    ck2, hp2 = G["ck2"], G["hp2"]
    v_np = np.zeros(3, dtype=np.float32)
    t_np = np.zeros(384, dtype=np.float32)

    def _batch(sf_b, pit_b, pm_b, b_st, _i=idx):
        return s08.sample_v2_batch(
            G["base"], G["norm"], sf_b, pit_b, pm_b, v_np, t_np, mode="both_on",
            num_steps=int(hp2.get("ode_steps", 12)), cfg_scale=float(ck2["selected_cfg_scale"]),
            sigma_0=float(ck2["selected_sigma_0"]), seed=DEFAULT_SEED + _i * 1000 + int(b_st[0]),
        )

    pred_t = predict_full_piece_batched(it, _batch, window_len=128, stride=96)
    sn = item_to_score_notes(it)
    pn, _gauss_pevs = s08.reconstruct_decoupled_performance(sn, pred_t)
    po = np.array([n.onset for n in sorted(pn, key=lambda x: int(x.note_id[1:]))], dtype=np.float64)

    pr = s15.predict_pedal_piece(G["pmodel"], it, source_id=0)
    pred_segs = empirical_decode(it["score_onsets"], pr, DEFAULT_SEED + 700 + idx)
    t_end = float(max(n.offset for n in pn))
    pevs = s15.segments_to_pedal_events(pred_segs, it["score_onsets"], po, t_end)

    rn, rp, _rdur = parse_midi_performance(it["midi_performance_path"])
    asap_root = ROOT / "data" / "raw" / "asap-dataset"
    meta_row = G["meta_by_id"][it["id"]]
    am = load_asap_score_alignment_map(asap_root, str(meta_row["parangonada_data_folder"]))
    t_arr, b_arr = s15.build_time_to_beat_map(am)
    b0 = float(it["score_onsets"][0])
    b1 = float(it["score_onsets"][-1] + it["score_durs"][-1])
    ref_segs = s15.pedals_to_beat_segments(rp, t_arr, b_arr, b0, b1)

    expressive = compute_expressive_jsds(pn, pevs, rn, rp)
    interval = s15.score_pedal_intervals(pred_segs, ref_segs, b0, b1)
    pdist = extract_performance_distributions(pn, pevs)
    rdist = extract_performance_distributions(rn, rp)
    px = np.asarray(pdist["pedal"], dtype=np.float64)
    rx = np.asarray(rdist["pedal"], dtype=np.float64)

    dwell_bins = np.concatenate([[0.0], np.geomspace(0.05, 32.0, 20)])
    pdwell = np.clip(dwell_durations(pred_segs), 0.0, 32.0)
    rdwell = np.clip(dwell_durations(ref_segs), 0.0, 32.0)
    if len(pdwell) == 0 and len(rdwell) == 0:
        dwell_jsd = 0.0
    else:
        dwell_jsd = float(js_divergence_hist(pdwell, rdwell, dwell_bins))

    pcfrac, pmean = collapse_fraction(px)
    rcfrac, rmean = collapse_fraction(rx)
    return {
        "idx": idx,
        "id": it["id"],
        "canonical_piece": it["canonical_piece"],
        "expressive": {k: float(v) for k, v in expressive.items()},
        "interval": {k: float(v) for k, v in interval.items()},
        "pred_pedal_samples": px.astype(np.float32).tolist(),
        "ref_pedal_samples": rx.astype(np.float32).tolist(),
        "pred_active_depth_mean": pmean,
        "ref_active_depth_mean": rmean,
        "pred_half_frac": float(np.mean((px >= 32.0) & (px <= 119.0))) if len(px) else float("nan"),
        "ref_half_frac": float(np.mean((rx >= 32.0) & (rx <= 119.0))) if len(rx) else float("nan"),
        "pred_collapse_frac": pcfrac,
        "ref_collapse_frac": rcfrac,
        "pred_dwell_beats": pdwell.astype(np.float32).tolist(),
        "ref_dwell_beats": rdwell.astype(np.float32).tolist(),
        "depth_jsd": active_depth_jsd(px, rx, np.linspace(32.0, 128.0, 21)),
        "dwell_jsd": dwell_jsd,
        "n_pred_segs": len(pred_segs),
        "n_ref_segs": len(ref_segs),
        "pred_ref_ratio_dwell_count": float(len(pred_segs) / max(len(ref_segs), 1)),
    }


def main() -> None:
    t0 = time.time()
    seed_everything(DEFAULT_SEED)
    torch.set_num_threads(4)
    s08, s15 = load_script_modules()
    split = json.loads(SPLIT_FILE.read_text())
    asap_root = ROOT / "data" / "raw" / "asap-dataset"
    meta = pd.read_csv(asap_root / "metadata.csv")
    meta_by_id = {str(r["midi_performance"]): r for _i, r in meta.iterrows()}

    # Extract only frozen-test aligned performances; robust filtering is part of the published extraction contract.
    jobs = []
    for path in split["performances"]["test"]:
        row = meta_by_id.get(path)
        if row is not None and float(row.get("robust_note_alignment", 0.0)) == 1.0:
            jobs.append((str(asap_root), row.to_dict()))
    print(f"extracting {len(jobs)} frozen-test performances", flush=True)
    with mp.get_context("fork").Pool(processes=8) as pool:
        items_raw = pool.map(extract_item_job, jobs, chunksize=4)
    items = [x for x in items_raw if x is not None]
    order = {p: i for i, p in enumerate(split["performances"]["test"])}
    items.sort(key=lambda x: order[x["id"]])
    print(f"extracted frozen-test items: {len(items)}", flush=True)

    # Train-only empirical depth distribution used by the published calibrated decoder.
    train_jobs = []
    for path in split["performances"]["train"]:
        row = meta_by_id.get(path)
        if row is not None and float(row.get("robust_note_alignment", 0.0)) == 1.0 and pd.notna(row.get("parangonada_data_folder")):
            train_jobs.append((str(asap_root), path, str(row["parangonada_data_folder"])))
    print(f"measuring train-only empirical pedal depths: {len(train_jobs)} performances", flush=True)
    with mp.get_context("fork").Pool(processes=8) as pool:
        depth_lists = pool.map(train_depth_job, train_jobs, chunksize=8)
    train_depths = [d for xs in depth_lists for d in xs]
    train_bin_values: List[List[float]] = [[] for _ in range(5)]
    for d_cc in train_depths:
        bi = int(np.clip(np.digitize(d_cc, s15.DEPTH_BIN_EDGES) - 1, 0, 4))
        train_bin_values[bi].append(float(d_cc))
    print("train empirical depth bin counts:", [len(x) for x in train_bin_values], flush=True)

    G["meta_by_id"] = meta_by_id
    with mp.get_context("fork").Pool(processes=8, initializer=init_analysis_worker, initargs=(train_bin_values,)) as pool:
        rows_unsorted = pool.map(analyze_piece, list(enumerate(items)), chunksize=1)
    rows = sorted(rows_unsorted, key=lambda r: r["idx"])

    ped_bins = np.linspace(0.0, 128.0, 21)
    depth_bins = np.linspace(32.0, 128.0, 21)
    dwell_bins = np.concatenate([[0.0], np.geomspace(0.05, 32.0, 20)])

    all_px = np.concatenate([np.asarray(r["pred_pedal_samples"], dtype=np.float64) for r in rows])
    all_rx = np.concatenate([np.asarray(r["ref_pedal_samples"], dtype=np.float64) for r in rows])
    all_pd = np.concatenate([np.asarray(r["pred_dwell_beats"], dtype=np.float64) for r in rows if len(r["pred_dwell_beats"])])
    all_rd = np.concatenate([np.asarray(r["ref_dwell_beats"], dtype=np.float64) for r in rows if len(r["ref_dwell_beats"])])

    # Human-human reference pairs inside the same frozen test pieces, measured with the same extraction.
    human_pairs = []
    by_piece: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_piece.setdefault(r["canonical_piece"], []).append(r)
    for cp, grp in sorted(by_piece.items()):
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                a, b = grp[i], grp[j]
                human_pairs.append({
                    "piece": cp,
                    "depth_jsd": active_depth_jsd(np.asarray(a["ref_pedal_samples"]), np.asarray(b["ref_pedal_samples"]), depth_bins),
                    "dwell_jsd": float(js_divergence_hist(np.asarray(a["ref_dwell_beats"]), np.asarray(b["ref_dwell_beats"]), dwell_bins)) if len(a["ref_dwell_beats"]) and len(b["ref_dwell_beats"]) else 1.0,
                    "jsd_pedal": float(js_divergence_hist(np.asarray(a["ref_pedal_samples"]), np.asarray(b["ref_pedal_samples"]), ped_bins)),
                })

    def mean_key(k: str) -> float:
        return float(np.nanmean([r[k] for r in rows]))

    def active_rate(samples_key: str, lo: float, hi: float) -> float:
        vals = []
        for r in rows:
            x = np.asarray(r[samples_key], dtype=np.float64)
            xa = x[x >= 32.0]
            if len(xa):
                vals.append(float(np.mean((xa >= lo) & (xa <= hi))))
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "n_test_items": len(rows),
        "n_test_pieces": len(by_piece),
        "existing_pedal_jsd_mean": float(np.mean([r["expressive"]["jsd_pedal"] for r in rows])),
        "depth_jsd_mean": mean_key("depth_jsd"),
        "dwell_jsd_mean": mean_key("dwell_jsd"),
        "pedal_interval_iou_mean": float(np.mean([r["interval"]["pedal_interval_iou"] for r in rows])),
        "pedal_start_err_beats_mean": float(np.mean([r["interval"]["pedal_start_err_beats"] for r in rows])),
        "pedal_end_err_beats_mean": float(np.mean([r["interval"]["pedal_end_err_beats"] for r in rows])),
        "pred_half_range_fraction_mean": mean_key("pred_half_frac"),
        "ref_half_range_fraction_mean": mean_key("ref_half_frac"),
        "pred_mean_collapse_fraction_mean": mean_key("pred_collapse_frac"),
        "ref_mean_collapse_fraction_mean": mean_key("ref_collapse_frac"),
        "pred_mean_collapse_fraction_median": float(np.nanmedian([r["pred_collapse_frac"] for r in rows])),
        "ref_mean_collapse_fraction_median": float(np.nanmedian([r["ref_collapse_frac"] for r in rows])),
        "n_pred_zero_pedal_segments": int(sum(r["n_pred_segs"] == 0 for r in rows)),
        "n_ref_zero_pedal_segments": int(sum(r["n_ref_segs"] == 0 for r in rows)),
        "pred_active_full120_fraction_mean": active_rate("pred_pedal_samples", 120.0, 127.0),
        "ref_active_full120_fraction_mean": active_rate("ref_pedal_samples", 120.0, 127.0),
        "pred_active_half32_119_fraction_mean": active_rate("pred_pedal_samples", 32.0, 119.0),
        "ref_active_half32_119_fraction_mean": active_rate("ref_pedal_samples", 32.0, 119.0),
        "pred_active_depth_mean_of_means": float(np.nanmean([r["pred_active_depth_mean"] for r in rows])),
        "ref_active_depth_mean_of_means": float(np.nanmean([r["ref_active_depth_mean"] for r in rows])),
        "pred_duty_cycle_mean": float(np.mean([r["interval"]["pred_duty"] for r in rows])),
        "ref_duty_cycle_mean": float(np.mean([r["interval"]["ref_duty"] for r in rows])),
        "pred_segments_mean": float(np.mean([r["n_pred_segs"] for r in rows])),
        "ref_segments_mean": float(np.mean([r["n_ref_segs"] for r in rows])),
    }
    valid_depth_rows = [r for r in rows if np.isfinite(r["pred_active_depth_mean"]) and np.isfinite(r["ref_active_depth_mean"])]
    if valid_depth_rows:
        pmd = np.array([r["pred_active_depth_mean"] for r in valid_depth_rows], dtype=np.float64)
        rmd = np.array([r["ref_active_depth_mean"] for r in valid_depth_rows], dtype=np.float64)
        summary.update({
            "active_depth_mean_pred_minus_ref": float(np.mean(pmd - rmd)),
            "active_depth_mean_abs_error": float(np.mean(np.abs(pmd - rmd))),
            "active_depth_mean_piece_correlation": float(np.corrcoef(pmd, rmd)[0, 1]) if len(pmd) > 2 else float("nan"),
            "active_depth_mean_valid_n": int(len(pmd)),
        })
    pooled = {
        "pedal_value_hist_bins": ped_bins.round(6).tolist(),
        "pred_pedal_value_hist": hist_norm(all_px, ped_bins),
        "ref_pedal_value_hist": hist_norm(all_rx, ped_bins),
        "depth_hist_bins": depth_bins.round(6).tolist(),
        "pred_active_depth_hist": hist_norm(active_samples(all_px), depth_bins),
        "ref_active_depth_hist": hist_norm(active_samples(all_rx), depth_bins),
        "dwell_hist_bins_beats": dwell_bins.round(6).tolist(),
        "pred_dwell_hist": hist_norm(np.clip(all_pd, 0.0, 32.0), dwell_bins),
        "ref_dwell_hist": hist_norm(np.clip(all_rd, 0.0, 32.0), dwell_bins),
        "pooled_depth_jsd": active_depth_jsd(all_px, all_rx, depth_bins),
        "pooled_dwell_jsd": float(js_divergence_hist(np.clip(all_pd, 0.0, 32.0), np.clip(all_rd, 0.0, 32.0), dwell_bins)),
        "pooled_pedal_jsd": float(js_divergence_hist(all_px, all_rx, ped_bins)),
    }
    human = {
        "n_pairs": len(human_pairs),
        "depth_jsd_mean": float(np.mean([x["depth_jsd"] for x in human_pairs])) if human_pairs else float("nan"),
        "dwell_jsd_mean": float(np.mean([x["dwell_jsd"] for x in human_pairs])) if human_pairs else float("nan"),
        "pedal_jsd_mean": float(np.mean([x["jsd_pedal"] for x in human_pairs])) if human_pairs else float("nan"),
    }

    ck2_path = CHECKPOINTS_DIR / "stage2_cfm_v2.pt"
    p_path = CHECKPOINTS_DIR / "stage3_pedal_interval_head.pt"
    ck2 = torch.load(ck2_path, map_location="cpu", weights_only=False)
    p_ck = torch.load(p_path, map_location="cpu", weights_only=False)
    provenance = {
        "script": "scripts/20_pedal_depth_diagnosis.py",
        "split": "harness/asap_split_v1.json frozen ASAP test; pieces disjoint from train/val",
        "split_sha256": split.get("sha256"),
        "stage2_checkpoint": "checkpoints/stage2_cfm_v2.pt",
        "stage2_sha256": sha256_file(ck2_path),
        "pedal_head_checkpoint": "checkpoints/stage3_pedal_interval_head.pt",
        "pedal_head_sha256": sha256_file(p_path),
        "cfg_scale": float(ck2["selected_cfg_scale"]),
        "sigma_0": float(ck2["selected_sigma_0"]),
        "ode_steps": int(ck2["hyperparams"].get("ode_steps", 12)),
        "window_len": 128,
        "stride": 96,
        "seed_rule": "stage2 seed=42+piece_index*1000+window_start; pedal decode seed=42+700+piece_index",
        "emotion_conditioning": "neutral VAT [0,0,0] and zero 384D text embedding; no emotion model trained or inferred",
        "pedal_decode": {
            "tau_hold": float(p_ck.get("selected_tau_hold", 0.64)),
            "tau_split": float(p_ck.get("selected_tau_split", 0.45)),
            "depth_mode": str(p_ck.get("selected_depth_mode", "empirical_disklavier")),
            "ramp_sec": float(p_ck.get("selected_ramp_sec", 0.0)),
            "empirical_depth_source": "ASAP train split only",
            "train_depth_bin_counts": [len(x) for x in train_bin_values],
        },
        "metric_definitions": {
            "pedal_jsd": "existing 20-bin JSD over 10Hz sampled CC64 in [0,128), per-piece mean",
            "depth_jsd": "20-bin JSD over active samples only, CC64 >=32, bins [32,128), per-piece mean unless pooled row named",
            "dwell_jsd": "20-bin JSD over active pedal interval durations in score beats, clipped to 32 beats, bins geomspace(0.05,32)",
            "half_range_fraction": "fraction of all 10Hz predicted samples with 32 <= CC64 <= 119",
            "mean_collapse_fraction": "fraction of active samples within +/-5 CC64 of that piece's active-sample conditional mean",
        },
    }

    out = {
        "wall_clock_sec": round(time.time() - t0, 2),
        "provenance": provenance,
        "summary": summary,
        "human_reference_pairs": human,
        "pooled": pooled,
        "per_piece": [
            {k: v for k, v in r.items() if k not in {"pred_pedal_samples", "ref_pedal_samples"}}
            for r in rows
        ],
    }
    def clean_json(obj):
        if isinstance(obj, dict):
            return {k: clean_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean_json(v) for v in obj]
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        return obj

    out = clean_json(out)
    out_path = OUTPUTS_DIR / "pedal_depth_diagnosis.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"summary": summary, "human_reference_pairs": human, "pooled_depth_jsd": pooled["pooled_depth_jsd"], "pooled_dwell_jsd": pooled["pooled_dwell_jsd"]}, indent=2), flush=True)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
