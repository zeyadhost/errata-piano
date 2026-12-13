"""Frozen-test evaluation for the experimental explicit pedal segment head.

Uses validation-selected decode settings, the published Stage 2 timing/velocity checkpoint,
and the same frozen ASAP test split and pedal metric definitions as the diagnosis.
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from piano_perf.config import CHECKPOINTS_DIR, DEFAULT_SEED, OUTPUTS_DIR, SPLIT_FILE, seed_everything
from piano_perf.evaluation import item_to_score_notes, predict_full_piece_batched
from piano_perf.midi_io import NoteEvent, PedalEvent, compute_expressive_jsds, extract_performance_distributions, js_divergence_hist, parse_midi_performance
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer

STAGE2_CACHE = OUTPUTS_DIR / "stage2_test_performance_cache.pkl"
OUT_PATH = OUTPUTS_DIR / "pedal_segment_test_eval.json"
G: Dict[str, Any] = {}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def init_stage2_worker() -> None:
    torch.set_num_threads(1)
    seed_everything(DEFAULT_SEED)
    s08 = load_module("s08", ROOT / "scripts" / "08_step2_3_duration_and_data_policy.py")
    ck2 = torch.load(CHECKPOINTS_DIR / "stage2_cfm_v2.pt", map_location="cpu", weights_only=False)
    hp2 = ck2["hyperparams"]
    base = Stage2CFMModel(d_model=hp2["d_model"], nhead=hp2["nhead"], num_layers=hp2["num_layers"], dim_ff=hp2["dim_ff"], dropout=hp2["dropout"], use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.0)
    base.load_state_dict(ck2["model_state"])
    base.eval()
    norm = TargetNormalizer.from_state_dict(ck2["normalizer"])
    G.update({"s08": s08, "base": base, "norm": norm, "ck2": ck2, "hp2": hp2})


def stage2_one(job: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
    idx, it = job
    s08 = G["s08"]; ck2 = G["ck2"]; hp2 = G["hp2"]
    v_np = np.zeros(3, dtype=np.float32)
    t_np = np.zeros(384, dtype=np.float32)
    def _batch(sf_b, pit_b, pm_b, b_st, _i=idx):
        return s08.sample_v2_batch(G["base"], G["norm"], sf_b, pit_b, pm_b, v_np, t_np, mode="both_on", num_steps=int(hp2.get("ode_steps", 12)), cfg_scale=float(ck2["selected_cfg_scale"]), sigma_0=float(ck2["selected_sigma_0"]), seed=DEFAULT_SEED + _i * 1000 + int(b_st[0]))
    pred_t = predict_full_piece_batched(it, _batch, window_len=128, stride=96)
    sn = item_to_score_notes(it)
    pn, _ = s08.reconstruct_decoupled_performance(sn, pred_t)
    pn_sorted = sorted(pn, key=lambda x: int(x.note_id[1:]))
    po = np.array([n.onset for n in pn_sorted], dtype=np.float64)
    rn, rp, _ = parse_midi_performance(it["midi_performance_path"]) if "midi_performance_path" in it else (None, None, None)
    return {
        "idx": idx,
        "id": it["id"],
        "notes": [(int(n.pitch), float(n.onset), float(n.offset), int(n.velocity), str(n.note_id)) for n in pn],
        "perf_onsets_sorted_by_score_index": po.astype(np.float32),
        "t_end": float(max(n.offset for n in pn)),
        "ref_notes": [(int(n.pitch), float(n.onset), float(n.offset), int(n.velocity), str(n.note_id)) for n in rn] if rn is not None else None,
        "ref_pedals": [(float(p.time), int(p.value)) for p in rp] if rp is not None else None,
    }


def build_stage2_cache(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if STAGE2_CACHE.exists():
        with STAGE2_CACHE.open("rb") as f: return pickle.load(f)
    # The item cache currently used by the representation script does not carry MIDI paths.
    # Reattach them from ASAP metadata before generation.
    import pandas as pd
    asap_root = ROOT / "data" / "raw" / "asap-dataset"
    meta = pd.read_csv(asap_root / "metadata.csv")
    path_by_id = {str(r["midi_performance"]): str(asap_root / str(r["midi_performance"])) for _i, r in meta.iterrows()}
    jobs = []
    for i, x in enumerate(items):
        y = dict(x)
        y["midi_performance_path"] = path_by_id[x["id"]]
        jobs.append((i, y))
    print(f"building stage2 frozen-test performance cache for {len(jobs)} items", flush=True)
    with mp.get_context("fork").Pool(processes=8, initializer=init_stage2_worker) as pool:
        rows = pool.map(stage2_one, jobs, chunksize=1)
    rows.sort(key=lambda x: x["idx"])
    with STAGE2_CACHE.open("wb") as f: pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {STAGE2_CACHE}", flush=True)
    return rows


def note_list(rows: List[Tuple[int, float, float, int, str]]) -> List[NoteEvent]:
    return [NoteEvent(pitch=p, onset=o, offset=off, velocity=v, note_id=nid) for p, o, off, v, nid in rows]


def active_samples(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)[np.asarray(x, dtype=np.float64) >= 32.0]


def active_depth_jsd(px: np.ndarray, rx: np.ndarray, bins: np.ndarray) -> float:
    pa, ra = active_samples(px), active_samples(rx)
    if len(pa) == 0 and len(ra) == 0: return 0.0
    return float(js_divergence_hist(pa, ra, bins))


def dwells(segs):
    return np.array([max(0.0, e - s) for s, e, _ in segs], dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json", required=True, help="validation-selected decode config as a JSON string")
    ap.add_argument("--pedal-checkpoint", default="stage3_pedal_segment_head_v1.pt")
    args = ap.parse_args()
    cfg = json.loads(args.config_json)
    t0 = time.time(); seed_everything(DEFAULT_SEED)
    with open(OUTPUTS_DIR / "asap_pedal_segment_item_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    test_items = cache["test"]
    stage2_rows = build_stage2_cache(test_items)

    s15 = load_module("s15", ROOT / "scripts" / "15_cpass_step3_pedal_interval_head.py")
    s23 = load_module("s23", ROOT / "scripts" / "23_pedal_segment_representation.py")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = s23.PedalSegmentTransformer().to(device)
    ck = torch.load(CHECKPOINTS_DIR / args.pedal_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"]); model.eval()

    depth_bins = np.linspace(32.0, 128.0, 21)
    dwell_bins = np.concatenate([[0.0], np.geomspace(0.05, 32.0, 20)])
    rows = []
    for idx, (it, s2) in enumerate(zip(test_items, stage2_rows)):
        pr = s23.predict_piece(model, it, device)
        segs = s23.decode_segments(it, pr, cfg, DEFAULT_SEED + 12000 + idx)
        pn = note_list(s2["notes"])
        po = np.asarray(s2["perf_onsets_sorted_by_score_index"], dtype=np.float64)
        pevs = s15.segments_to_pedal_events(segs, it["score_onsets"], po, float(s2["t_end"]))
        rn = note_list(s2["ref_notes"])
        rp = [PedalEvent(time=float(t), value=int(v)) for t, v in s2["ref_pedals"]]
        pdist = extract_performance_distributions(pn, pevs)
        rdist = extract_performance_distributions(rn, rp)
        px = np.asarray(pdist["pedal"], dtype=np.float64); rx = np.asarray(rdist["pedal"], dtype=np.float64)
        interval = s15.score_pedal_intervals(segs, it["ref_segs"], it["b0"], it["b1"])
        pdw = np.clip(dwells(segs), 0, 32); rdw = np.clip(dwells(it["ref_segs"]), 0, 32)
        rows.append({
            "idx": idx, "id": it["id"], "canonical_piece": it["canonical_piece"],
            "active_depth_jsd": active_depth_jsd(px, rx, depth_bins),
            "dwell_jsd": float(js_divergence_hist(pdw, rdw, dwell_bins)) if len(pdw) or len(rdw) else 0.0,
            "pedal_interval_iou": float(interval["pedal_interval_iou"]),
            "pedal_start_err_beats": float(interval["pedal_start_err_beats"]),
            "pedal_end_err_beats": float(interval["pedal_end_err_beats"]),
            "pooled_pedal_jsd": compute_expressive_jsds(pn, pevs, rn, rp)["jsd_pedal"],
            "n_pred_segments": len(segs), "n_ref_segments": len(it["ref_segs"]),
            "pred_lengths": pdw.astype(float).tolist(), "ref_lengths": rdw.astype(float).tolist(),
        })

    # Human-pair floors recomputed from frozen-test references with the same metric definitions.
    by_piece: Dict[str, List[int]] = {}
    for i, it in enumerate(test_items): by_piece.setdefault(it["canonical_piece"], []).append(i)
    h_depth, h_dwell, h_iou, h_pedal = [], [], [], []
    for inds in by_piece.values():
        for a_i in range(len(inds)):
            for b_i in range(a_i + 1, len(inds)):
                ia, ib = inds[a_i], inds[b_i]
                ita, itb = test_items[ia], test_items[ib]
                ra = extract_performance_distributions(note_list(stage2_rows[ia]["ref_notes"]), [PedalEvent(time=float(t), value=int(v)) for t, v in stage2_rows[ia]["ref_pedals"]])["pedal"]
                rb = extract_performance_distributions(note_list(stage2_rows[ib]["ref_notes"]), [PedalEvent(time=float(t), value=int(v)) for t, v in stage2_rows[ib]["ref_pedals"]])["pedal"]
                h_depth.append(active_depth_jsd(np.asarray(ra), np.asarray(rb), depth_bins))
                da = np.clip(dwells(ita["ref_segs"]), 0, 32); db = np.clip(dwells(itb["ref_segs"]), 0, 32)
                h_dwell.append(float(js_divergence_hist(da, db, dwell_bins)))
                b0 = min(ita["b0"], itb["b0"]); b1 = max(ita["b1"], itb["b1"])
                sc = s15.score_pedal_intervals(ita["ref_segs"], itb["ref_segs"], b0, b1)
                h_iou.append(float(sc["pedal_interval_iou"]))
                h_pedal.append(compute_expressive_jsds(note_list(stage2_rows[ia]["ref_notes"]), [PedalEvent(time=float(t), value=int(v)) for t, v in stage2_rows[ia]["ref_pedals"]], note_list(stage2_rows[ib]["ref_notes"]), [PedalEvent(time=float(t), value=int(v)) for t, v in stage2_rows[ib]["ref_pedals"]])["jsd_pedal"])
    summary = {
        "active_depth_jsd_mean": float(np.mean([r["active_depth_jsd"] for r in rows])),
        "dwell_jsd_mean": float(np.mean([r["dwell_jsd"] for r in rows])),
        "pedal_interval_iou_mean": float(np.mean([r["pedal_interval_iou"] for r in rows])),
        "pedal_start_err_beats_mean": float(np.mean([r["pedal_start_err_beats"] for r in rows])),
        "pedal_end_err_beats_mean": float(np.mean([r["pedal_end_err_beats"] for r in rows])),
        "pooled_pedal_jsd_mean": float(np.mean([r["pooled_pedal_jsd"] for r in rows])),
        "n_pred_segments_mean": float(np.mean([r["n_pred_segments"] for r in rows])),
        "n_ref_segments_mean": float(np.mean([r["n_ref_segments"] for r in rows])),
    }
    human = {"n_pairs": len(h_iou), "active_depth_jsd_mean": float(np.mean(h_depth)), "dwell_jsd_mean": float(np.mean(h_dwell)), "pedal_interval_iou_mean": float(np.mean(h_iou)), "pooled_pedal_jsd_mean": float(np.mean(h_pedal))}
    out = {"wall_clock_sec": round(time.time() - t0, 2), "provenance": {"script": "scripts/24_evaluate_pedal_segment_test.py", "split": "harness/asap_split_v1.json frozen ASAP test", "split_sha256": json.loads(SPLIT_FILE.read_text()).get("sha256"), "stage2_checkpoint": "checkpoints/stage2_cfm_v2.pt", "pedal_checkpoint": "checkpoints/" + args.pedal_checkpoint, "decode_config": cfg, "seed_rule": "stage2 seed=42+piece_index*1000+window_start; pedal decode seed=42+12000+piece_index", "conditioning": "neutral VAT [0,0,0], zero 384D text embedding, same as diagnosis harness"}, "summary": summary, "human_pair_floor": human, "rows": rows}
    OUT_PATH.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"summary": summary, "human_pair_floor": human}, indent=2), flush=True)
    print(f"wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
