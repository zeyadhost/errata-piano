"""Verify paired validation reconstructions and freeze a single deployable checkpoint."""
import argparse
import importlib
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from frozen_eval_metrics import ROOT, dwell_jsd, s08, s37, s39
from piano_perf.evaluation import item_to_score_notes
from piano_perf.midi_io import extract_performance_distributions, js_divergence_hist
from piano_perf.models.calibration import calibrate

fit = importlib.import_module("54_fit_calibration")
decoder = fit.decoder
OUT = ROOT / "outputs"
LOCK = OUT / "calibration_selection.json"
CHECKPOINT = ROOT / "checkpoints/errata-14m-calibrated.pt"
BINS = {"velocity": fit.LEVEL_BINS, "ioi": fit.IOI_BINS, "duration": fit.DUR_BINS, "pedal": fit.LEVEL_BINS}


def stage(name):
    return json.loads((OUT / f"calibration_{name}.json").read_text())


def config_from_trials():
    config = {}
    velocity = stage("velocity")
    # Reserve MAE headroom once JSD improves by 0.005.
    candidates = [t for t in velocity["trials"]
                  if t["jsd_velocity"] <= velocity["baseline"]["jsd_velocity"] - .005
                  and t["mae"] <= velocity["baseline"]["mae"] - 1.2]
    if not candidates:
        raise ValueError("No velocity candidate passed both gates")
    chosen = min(candidates, key=lambda t: t["mae"])
    config["velocity"] = {k: chosen[k] for k in ["mix", "spread", "bias"]}
    for name, fields in [("tempo", ["pivot", "expansion"]), ("pedal", ["low", "high"]),
                         ("character", ["bias", "weights"]), ("onsets", ["attack_scale", "chord_scale"])]:
        result = stage(name)
        if result["accepted"]:
            config[name] = {k: result["best"][k] for k in fields}
    return config


def measures(item, notes, pred):
    pn, pp = s08.reconstruct_decoupled_performance(notes, pred)
    data = extract_performance_distributions(pn, pp)
    ref = item["ref"]
    row = {"jsd_" + k: js_divergence_hist(data[k], ref[k], bins) for k, bins in BINS.items()}
    row["mean_jsd"] = np.mean(list(row.values()))
    row["vel_mae"] = float(np.mean(np.abs(pred[:, 3] - item["targets_v2"][:, 3]) * 127))
    row["active_depth_jsd"] = fit.pedal_scores(data["pedal"], ref["pedal"])[1]
    row["dwell_jsd"] = dwell_jsd(s39.generated_beat_segments(item, pred), item["ref_segs"])
    return row, pp


def switches(events, threshold):
    active = False
    result = []
    for event in events:
        if (event.value >= threshold) != active:
            result.append(event.time)
            active = not active
    return result


def pair(job):
    item, config = job
    notes = item_to_score_notes(item)
    pred = calibrate(item["base"], item["ode"], item["score_onsets"], item["score_feats"], item["vat"], config)
    base, _ = measures(item, notes, item["base"])
    row, pp = measures(item, notes, pred)
    before = pred.copy()
    before[:, 4] = item["base"][:, 4]
    _, original = s08.reconstruct_decoupled_performance(notes, before)
    for threshold in (32, 64):
        if switches(original, threshold) != switches(pp, threshold):
            raise ValueError(f"Switches changed for {item['id']} at {threshold}")
    return base, row


def validate(config):
    val = decoder.read_cache("val_pred")
    with ProcessPoolExecutor(6) as pool:
        pairs = list(pool.map(pair, [(item, config) for item in val]))
    base, candidate = [{k: np.mean([r[k] for r in rows]) for k in rows[0]}
                       for rows in zip(*pairs)]
    print("baseline", base, "candidate", candidate, flush=True)
    if (candidate["vel_mae"] > 13 or base["vel_mae"] - candidate["vel_mae"] < 1.2
            or base["mean_jsd"] - candidate["mean_jsd"] < .003
            or base["jsd_ioi"] - candidate["jsd_ioi"] < .005
            or base["jsd_pedal"] - candidate["jsd_pedal"] < .005
            or any(candidate[k] - base[k] > .005 for k in base)):
        raise ValueError("Combined candidate missed validation gates")
    by_piece = {}
    for item, (before, after) in zip(val, pairs, strict=True):
        by_piece.setdefault(item["canonical_piece"], []).append({k: after[k] - before[k] for k in base})
    deltas = {piece: {k: np.mean([r[k] for r in rows]) for k in base}
              for piece, rows in by_piece.items()}
    depth = np.array([deltas[p]["active_depth_jsd"] for p in sorted(deltas)])
    draws = np.random.default_rng(42).choice(depth, size=(5000, len(depth)))
    upper = np.percentile(draws.mean(axis=1), 95)
    if depth.mean() > .005 or upper > .005:
        raise ValueError("Active depth regressed under equal piece weighting")
    return {"baseline": base, "candidate": candidate, "switch_check_performances": len(val),
            "piece_active_delta_p95": upper,
            "piece_deltas": deltas}


def freeze(config, validation):
    decoder.check_weights()
    ckpt = torch.load(decoder.BACKBONE, map_location="cpu", weights_only=False)
    ckpt["articulation"] = torch.load(decoder.HEAD, map_location="cpu", weights_only=False)
    ckpt["calibration"] = config
    with s37.EMOPIA_CLF.open("rb") as stream:
        em = pickle.load(stream)
    ckpt["quadrant_embeddings"] = [em["quad_text_embs_all"][q][0].tolist() for q in range(4)]
    torch.save(ckpt, CHECKPOINT)
    sha = decoder.stage3.sha256_file
    record = {
        "sha256": sha(CHECKPOINT), "split_sha256": sha(s37.SPLIT_FILE),
        "backbone_sha256": sha(decoder.BACKBONE), "head_sha256": sha(decoder.HEAD),
        "condition_cache_sha256": sha(s37.EMOPIA_CLF),
        "config": config, "validation": validation,
        "decode": [json.loads((decoder.CACHE / f"{split}_decode.json").read_text()) for split in ["train", "val"]],
    }
    with LOCK.open("x") as stream:
        stream.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(record["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze and (LOCK.exists() or CHECKPOINT.exists()):
        raise SystemExit("Selection already locked")
    config = config_from_trials()
    validation = validate(config)
    if args.freeze:
        freeze(config, validation)
