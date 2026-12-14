"""Decode the two inputs to the calibration layer with the published window and seed rules."""
import argparse
import json
import pickle
import time

import numpy as np
import torch

from frozen_eval_metrics import ROOT, load_module, s37

stage3 = load_module("stage3", ROOT / "scripts/50_stage3_articulation_duration_head.py")
CACHE = s37.DATA_RAW / "calibration"
BACKBONE = ROOT / "checkpoints/errata-14m.pt"
HEAD = ROOT / "checkpoints/articulation_head.pt"


def check_weights():
    published = json.loads((ROOT / "outputs/quality14m30stage3_eval.json").read_text())
    for path, key in [(BACKBONE, "backbone_sha256"), (HEAD, "head_sha256")]:
        if stage3.sha256_file(path) != published[key]:
            raise ValueError(f"Unexpected weight hash for {path}")


def read_cache(name):
    with (CACHE / f"{name}.pkl").open("rb") as stream:
        return pickle.load(stream)


@torch.no_grad()
def decode(items, model, normalizer, head, include_ode=True):
    with s37.EMOPIA_CLF.open("rb") as stream:
        em = pickle.load(stream)
    condition = em["perf_clf"], em["quad_vats"], em["quad_text_embs_all"]
    for item in items:
        q = int(em["perf_clf"].predict(item["perf_emo_feats"][None, :])[0])
        item["vat"] = np.asarray(em["quad_vats"][q], dtype=np.float32)
    raw = s37.predict_split_gpu(model, normalizer, items, *condition)
    corrected, _ = stage3.compose_test(head, items, raw)
    for item, base in zip(items, corrected, strict=True):
        item["base"] = base
    if include_ode:
        mean = s37.predict_split_gpu(model, normalizer, items, *condition, sigma_0=0.0)
        for item, ode in zip(items, mean, strict=True):
            item["ode"] = ode
    return raw


def generate(split):
    check_weights()
    items = read_cache(split)
    start = time.monotonic()
    _, model, normalizer = s37.load_model(BACKBONE)
    head = torch.load(HEAD, map_location="cpu", weights_only=False)
    raw = decode(items, model, normalizer, head, include_ode=split == "val")
    elapsed = time.monotonic() - start
    refs = [item["ref"]["duration"] for item in items]
    metrics = {
        "split": split, "count": len(items), "pieces": len({x["canonical_piece"] for x in items}),
        "decode_seconds": elapsed, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "duration_jsd_raw": np.mean(stage3.duration_jsd_rows(items, raw, refs)),
        "duration_jsd_head": np.mean(stage3.duration_jsd_rows(items, [x["base"] for x in items], refs)),
    }
    print(metrics)
    (CACHE / f"{split}_decode.json").write_text(json.dumps(metrics, indent=2))
    with (CACHE / f"{split}_pred.pkl").open("wb") as stream:
        pickle.dump(items, stream, protocol=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "val"])
    generate(parser.parse_args().split)
