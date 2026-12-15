"""Run from the errata-piano root after installing the repo dependencies and CUDA PyTorch.

Expected data/raw paths: asap-dataset/ at 4097b457, emopia/EMOPIA_1.0/{midis,label.csv}.
Place the released duration-W1 errata-14m.pt in checkpoints/.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/velocity_validation.py
Only ASAP train and validation performances are loaded. Conditioning follows script 50:
the performance-derived quadrant chooses VAT and the first MiniLM prompt.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from tqdm import tqdm

sys.path.insert(0, str(Path.cwd()))
s37 = import_module("scripts.37_stage2_t4_scaleup")
from piano_perf.datasets import extract_asap_aligned_performance

ASAP = s37.DATA_RAW / "asap-dataset"
SPLITS = ("train", "val")
SHA = "2bc8d7624428c70db542e90538aa0c49d746c9d3aabdbc0156a1dafd4e537430"


def extract(row):
    if float(row["robust_note_alignment"]) != 1.0:
        raise ValueError(row["midi_performance"])
    item = extract_asap_aligned_performance(ASAP, pd.Series(row))
    if item is None:
        return None
    notes, pedals, _ = s37.parse_midi_performance(item["midi_performance_path"])
    perf, _ = s37.extract_performance_emotion_features(notes, pedals)
    # v1 and v2 share the same matched velocity channel, including clipping.
    return dict(id=item["id"], canonical_piece=item["canonical_piece"],
                pitches=item["pitches"].astype(np.int64), score_feats=item["score_feats"],
                perf_emo_feats=perf.astype(np.float32), aligned=item["targets"][:, 3].copy(),
                disk=np.array([note.velocity for note in notes], dtype=np.float64))


def prepare(workers):
    manifest = json.loads(s37.SPLIT_FILE.read_text())["performances"]
    meta = pd.read_csv(ASAP / "metadata.csv")
    rows = {r["midi_performance"]: r for r in meta.to_dict("records")}
    data = {}
    missing = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in SPLITS:
            ids = manifest[split]
            jobs = [rows[name] for name in ids]
            items = list(tqdm(pool.map(extract, jobs), total=len(jobs), desc=split))
            missing[split] = [name for name, item in zip(ids, items) if item is None]
            data[split] = [it for it in items if it is not None]
            expected = {"train": 555, "val": 154}[split]
            if len(data[split]) != expected:
                raise ValueError((split, len(data[split]), missing[split]))
    if set(x["canonical_piece"] for x in data["train"]) & set(x["canonical_piece"] for x in data["val"]):
        raise ValueError("ASAP piece overlap")
    return data, missing


def decode(data):
    with s37.EMOPIA_CLF.open("rb") as f:
        em = pickle.load(f)
    if s37.sha256_file(s37.CKPT_OUT) != SHA:
        raise ValueError("Unexpected backbone")
    _, model, norm = s37.load_model(s37.CKPT_OUT)
    start = time.monotonic()
    for split in SPLITS:
        items = data[split]
        for item in items:
            item["q"] = int(em["perf_clf"].predict(item["perf_emo_feats"][None, :])[0])
        for name, sigma in (("stochastic", 1.0), ("ode", 0.0)):
            print(f"{split}: sigma={sigma}", flush=True)
            # Script 37 implements script 50's 128/96 windowing, max batch 32,
            # seed 42 + filtered split index * 1000 + batch's first window start.
            preds = s37.predict_split_gpu(model, norm, items, em["perf_clf"], em["quad_vats"],
                                          em["quad_text_embs_all"], sigma_0=sigma,
                                          cfg_scale=1.6, num_steps=12)
            for item, pred in zip(items, preds, strict=True):
                if len(pred) != len(item["aligned"]) or not np.isfinite(pred).all():
                    raise ValueError(item["id"])
                item[name] = pred[:, 3].copy()
        for item in items:
            del item["score_feats"], item["pitches"]
    return time.monotonic() - start


def features(stochastic, ode, q):
    """Generated channel statistics in MIDI units and one-hot quadrant."""
    return np.array([stochastic.mean() * 127, stochastic.std() * 127,
                     ode.mean() * 127, ode.std() * 127, *np.eye(4)[q]], dtype=np.float64)


def fit(train):
    """Estimate piece-level distribution moments from the train performances only."""
    x = np.stack([features(it["stochastic"], it["ode"], it["q"]) for it in train])
    y = np.array([[it["disk"].mean(), it["disk"].std()] for it in train])
    scale = x.std(axis=0).clip(min=1e-6)
    model = Ridge(alpha=25).fit(x / scale, y)
    return {"coef": (model.coef_ / scale).tolist(), "bias": model.intercept_.tolist()}


def calibrate(stochastic, ode, q, config, fit_params):
    """Input and output are 1-D normalized velocity arrays in matched score order."""
    mode = config["mode"]
    if mode == "stochastic":
        return stochastic.copy()
    if mode == "ode":
        return ode.copy()
    if mode == "linear":
        return (1 - config["mix"]) * stochastic + config["mix"] * ode

    # A stable sort keeps tied ODE outputs reproducible. Reassignment alone
    # preserves every velocity value in the stochastic draw.
    ranked = np.empty_like(stochastic)
    ranked[np.argsort(ode, kind="stable")] = np.sort(stochastic)
    if mode == "partial":
        return (1 - config["mix"]) * stochastic + config["mix"] * ranked
    if mode == "blend":
        return (1 - config["mix"]) * ranked + config["mix"] * ode
    if mode == "rank":
        return ranked
    if mode != "moments":
        raise ValueError(mode)
    original = np.array([stochastic.mean(), stochastic.std()], dtype=np.float64) * 127
    predicted = np.array(fit_params["coef"]) @ features(stochastic, ode, q) + fit_params["bias"]
    center, spread = original + config["strength"] * (predicted - original)
    template = ranked if config["shape"] == "rank" else ode
    z = (template - template.mean()) / max(float(template.std()), 1e-6)
    adjusted = center + max(1.0, spread) * config["scale"] * z
    return np.clip(adjusted / 127, 0.05, 1.0).astype(np.float32)


def candidates():
    for mode in ("stochastic", "ode", "rank"):
        yield {"mode": mode}
    for mode in ("linear", "partial", "blend"):
        for mix in (0.25, 0.5, 0.75, 0.9):
            yield {"mode": mode, "mix": mix}
    for shape in ("rank", "ode"):
        for strength in (0.0, 0.5, 1.0):
            for scale in (0.8, 0.85, 0.90, 0.95, 1.0, 1.05):
                yield {"mode": "moments", "shape": shape, "strength": strength, "scale": scale}


def score(items, config, params):
    rows = []
    bins = np.linspace(0, 128, 21)
    for it in items:
        pred = calibrate(it["stochastic"], it["ode"], it["q"], config, params)
        ref = it["aligned"]
        rendered = np.clip(np.round(pred * 127), 8, 127)
        rows.append(dict(id=it["id"], piece=it["canonical_piece"], q=it["q"],
                         notes=len(ref), mae=float(np.mean(np.abs(pred - ref) * 127)),
                         jsd=s37.js_divergence_hist(rendered, it["disk"], bins),
                         r=s37.s13.safe_pearson(pred * 127, ref * 127)))
    table = pd.DataFrame(rows)
    result = dict(config=config, mae=float(table.mae.mean()), jsd=float(table.jsd.mean()),
                  r=float(table.groupby("piece").r.mean().mean()))
    return result, rows


def compare(data):
    params = fit(data["train"])
    trials = []
    for config in candidates():
        trial, _ = score(data["val"], config, params)
        base = trials[0] if trials else trial
        gain = base["mae"] - trial["mae"]
        delta = trial["jsd"] - base["jsd"]
        trial.update(mae_drop=gain, jsd_change=delta, passes=gain >= 1.2 and delta <= 0.005)
        trials.append(trial)
    assert trials[2]["jsd_change"] == 0
    eligible = [t for t in trials if t["passes"]]
    within_goal = [t for t in eligible if t["mae"] <= 13]
    selected = None
    if within_goal:
        selected = min(within_goal, key=lambda t: t["jsd"])
    elif eligible:
        selected = min(eligible, key=lambda t: t["mae"])
    lowest_mae = min((t for t in trials if t["jsd_change"] <= -0.005),
                     key=lambda t: t["mae"], default=None)
    shortlist = dict(stochastic=trials[0], ode=trials[1], rank=trials[2])
    if selected:
        shortlist["selected"] = selected
    if lowest_mae:
        shortlist["lowest_mae_jsd_gain_ge_005"] = lowest_mae
    train = {}
    for name, trial in shortlist.items():
        train[name], _ = score(data["train"], trial["config"], params)
    return dict(fit_params=params, train=train, validation=trials, selected=selected,
                lowest_mae_jsd_gain_ge_005=lowest_mae)


def report(data, missing, elapsed, output):
    counts = {}
    for split, items in data.items():
        counts[split] = dict(performances=len(items), pieces=len({i["canonical_piece"] for i in items}),
                             matched_notes=sum(len(i["aligned"]) for i in items),
                             quadrants=np.bincount([i["q"] for i in items], minlength=4).tolist())
    result = {
        "backbone_sha256": SHA,
        "manifest_sha256": s37.sha256_file(s37.SPLIT_FILE),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "decode_seconds": elapsed, "counts": counts, "missing_alignment": missing,
        "conditioning": "EMOPIA script 37, reference-derived quadrant, VAT and first text prompt",
        "sampler": "script 37, cfg 1.6, 12 steps, sigma 1/0, seed 42 + 1000 * filtered split index + first batch window start",
        "metrics": "MAE on aligned float velocities x127, velocity JSD on rendered vs full disk MIDI (20 bins), both averaged by performance. Pearson r averaged by canonical piece.",
        "selection": "Require MAE drop >=1.2 and JSD change <=0.005. Minimize velocity JSD among passing MAE <=13, otherwise minimize MAE among passing candidates.",
        "fit": "Ridge alpha 25, train only, model mean/std in MIDI units of stochastic then ODE, one-hot quadrants 0-3, predict disk velocity mean/std",
        **compare(data),
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["validation"][:3] + [result["selected"],
                     result["lowest_mae_jsd_gain_ge_005"]], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("velocity_validation.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for script 37")
    s37.prepare_emopia(args.workers)
    data, missing = prepare(args.workers)
    elapsed = decode(data)
    report(data, missing, elapsed, args.output)


if __name__ == "__main__":
    main()
