"""Rebuild real-capture alignment caches one partition at a time, in frozen order."""
import argparse
import importlib
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from frozen_eval_metrics import ROOT, load_module, s08, s37
from piano_perf.datasets import extract_asap_aligned_performance
from piano_perf.emotion import extract_performance_emotion_features
from piano_perf.midi_io import extract_performance_distributions, parse_midi_performance

segments = load_module("segments", ROOT / "scripts/23_pedal_segment_representation.py")
ASAP = s37.DATA_RAW / "asap-dataset"
CACHE = s37.DATA_RAW / "calibration"


def extract(job):
    split, row = job
    folder = str(row["parangonada_data_folder"])
    if split in ("val", "test"):
        item = segments.extract_one((split, str(ASAP), row))
        if item is None:
            return None
        item["midi_performance_path"] = str(ASAP / item["id"])
        s37.fill_v1_pedal_target(item, str(ASAP), folder)
    else:
        item = extract_asap_aligned_performance(ASAP, pd.Series(row))
        if item is None:
            return None
    _, targets = s08.extract_decoupled_asap_item((item, str(ASAP), folder))
    notes, pedals, _ = parse_midi_performance(item["midi_performance_path"])
    features, _ = extract_performance_emotion_features(notes, pedals)
    result = {k: item[k] for k in ("id", "canonical_piece", "midi_performance_path", "score_feats")}
    result["pitches"] = np.asarray(item["pitches"], dtype=np.int64)
    for key in ("score_onsets", "score_durs"):
        # Match the two casts in the original scripts 23 and 37.
        result[key] = np.asarray(item[key], dtype=np.float32).astype(np.float64)
    result["targets_v2"] = targets.astype(np.float32)
    result["perf_emo_feats"] = features.astype(np.float32)
    if split in ("val", "test"):
        result.update({k: item[k] for k in ("b0", "b1", "ref_segs")})
    if split != "test":
        result["ref"] = extract_performance_distributions(notes, pedals)
    return result


def prepare(split):
    manifest = json.loads(s37.SPLIT_FILE.read_text())
    meta = pd.read_csv(ASAP / "metadata.csv")
    rows = {r["midi_performance"]: r for r in meta.to_dict("records")}
    jobs = [(split, rows[path]) for path in manifest["performances"][split]
            if rows[path]["robust_note_alignment"] == 1.0]
    with ProcessPoolExecutor(max_workers=8) as pool:
        samples = [x for x in tqdm(pool.map(extract, jobs), total=len(jobs)) if x is not None]
    pieces = {x["canonical_piece"] for x in samples}
    if not pieces.issubset(manifest["pieces"][split]):
        raise ValueError("Canonical piece outside requested split")
    print(split, len(samples), "performances", len(pieces), "pieces")
    CACHE.mkdir(exist_ok=True)
    with (CACHE / f"{split}.pkl").open("wb") as stream:
        pickle.dump(samples, stream, protocol=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "val", "test", "emotion"])
    args = parser.parse_args()
    if args.split == "emotion":
        # ProcessPoolExecutor needs worker functions in an importable module.
        importlib.import_module("37_stage2_t4_scaleup").prepare_emopia()
    else:
        prepare(args.split)
