"""Run the locked two-branch decoder once, then score the single composed performance."""
import argparse
import importlib
import json
import multiprocessing
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import frozen_eval_metrics as metrics
from piano_perf.models.calibration import calibrate
from select_calibration import CHECKPOINT, LOCK

decoder = importlib.import_module("53_calibration_decode")
ROOT = metrics.ROOT
RESULT = ROOT / "outputs/calibration_frozen.json"
MARGINALS = ["jsd_velocity", "jsd_duration", "jsd_ioi", "jsd_pedal"]


def evaluate():
    selection = json.loads(LOCK.read_text())
    digest = decoder.stage3.sha256_file(CHECKPOINT)
    if digest != selection["sha256"]:
        raise ValueError("The weights differ from the validation selection")
    if decoder.stage3.sha256_file(metrics.s37.SPLIT_FILE) != selection["split_sha256"]:
        raise ValueError("The split differs from the validation run")
    if decoder.stage3.sha256_file(metrics.s37.EMOPIA_CLF) != selection["condition_cache_sha256"]:
        raise ValueError("Emotion condition cache changed since selection")
    ckpt, model, norm = metrics.s37.load_model(CHECKPOINT)
    items = decoder.read_cache("test")
    manifest = json.loads(metrics.s37.SPLIT_FILE.read_text())
    ids = [i["id"] for i in items]
    pieces = {i["canonical_piece"] for i in items}
    published = json.loads((ROOT / "outputs/quality14m30stage4_error_realism.json").read_text())
    expected = [r["id"] for r in published["per_piece"]]
    if (ids != expected or len(ids) != 109 or len(pieces) != 26
            or not pieces <= set(manifest["pieces"]["test"])):
        raise ValueError("Unexpected frozen population")
    cache = decoder.CACHE / f"{digest}.pkl"
    if not cache.exists():
        # Reserve the pass before GPU work. A scoring interruption can reuse the saved predictions.
        with cache.with_suffix(".started").open("x") as stream:
            stream.write(digest)
        start = time.monotonic()
        decoder.decode(items, model, norm, ckpt["articulation"])
        predictions = [calibrate(i["base"], i["ode"], i["score_onsets"], i["score_feats"],
                                 i["vat"], ckpt["calibration"]) for i in items]
        seconds = time.monotonic() - start
        with cache.with_suffix(".tmp").open("wb") as stream:
            pickle.dump((ids, predictions, seconds), stream, protocol=5)
        cache.with_suffix(".tmp").replace(cache)
    with cache.open("rb") as stream:
        cached_ids, predictions, seconds = pickle.load(stream)
    if ids != cached_ids or len(predictions) != len(ids):
        raise ValueError("Mismatched prediction cache")
    refs = [{k: i[k] for k in ["b0", "b1", "ref_segs"]} for i in items]
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
        summary, rows = metrics.metric_rows(items, refs, predictions, pool)
    for item, pred, row in zip(items, predictions, rows, strict=True):
        row["vel_mae"] = float(np.mean(np.abs(pred[:, 3] - item["targets_v2"][:, 3]) * 127))
        row["mean_jsd"] = float(np.mean([row[k] for k in MARGINALS]))
    summary["vel_mae"] = float(np.mean([r["vel_mae"] for r in rows]))
    summary["mean_ia"] = float(np.mean([r["mean_ia"] for r in rows]))
    baseline = json.loads((ROOT / "outputs/quality14m30stage3_eval.json").read_text())["metrics"]
    regressions = {k: summary[k] - baseline[k] for k in [*MARGINALS, "active_depth_jsd", "dwell_jsd"]}
    result = {
        "sha256": digest, "split_sha256": selection["split_sha256"],
        "performances": len(items), "pieces": len(pieces), "frozen_test_passes": 1,
        "decode_seconds": seconds, "metrics": summary, "marginal_deltas": regressions,
        "expressive_distance_pass": summary["vel_mae"] <= 13 and summary["mean_jsd"] <= 0.119,
        "release_pass": (summary["mean_jsd"] <= 0.0887 and summary["vel_mae"] <= 13
                         and max(regressions.values()) <= 0.005),
        "per_performance": rows,
    }
    output = json.dumps(result, indent=2, allow_nan=False)
    with RESULT.open("x") as stream:
        stream.write(output + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if RESULT.exists():
        raise SystemExit("Frozen evaluation already recorded")
    evaluate()
