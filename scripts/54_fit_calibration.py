"""Fit on ASAP train and select on validation. No test data is read here."""
import argparse
import importlib
import itertools
import json
import time
from collections import Counter

import numpy as np
from sklearn.linear_model import Ridge

from frozen_eval_metrics import ROOT, s08
from piano_perf.evaluation import item_to_score_notes
from piano_perf.midi_io import PedalEvent, extract_performance_distributions, js_divergence_hist
from piano_perf.models.calibration import (
    bar_grid, character_features, depth_map, emitted_depths, onset_components, rank_velocity, tempo_shift,
)

decoder = importlib.import_module("53_calibration_decode")
IOI_BINS = np.concatenate([[0.0], np.geomspace(0.005, 4.0, 20)])
DUR_BINS = decoder.stage3.DUR_BINS
LEVEL_BINS = np.linspace(0, 128, 21)


def write_results(name, result):
    path = ROOT / "outputs" / f"calibration_{name}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def onset_trial(data, attack_scale, chord_scale):
    scores = []
    for times, spb, attack, chord, ref in data:
        dev = np.clip(attack_scale * attack + chord_scale * chord, -0.45, 0.45).astype(np.float32)
        onsets = np.maximum(0, times + dev * spb)
        ioi = np.clip(np.diff(np.sort(onsets)), 0, 4)
        scores.append(js_divergence_hist(ioi, ref, IOI_BINS))
    return {"attack_scale": attack_scale, "chord_scale": chord_scale, "jsd_ioi": np.mean(scores)}


def fit_onsets(val):
    data = []
    for item in val:
        pred = item["base"]
        attack, chord = onset_components(item["score_onsets"], pred[:, 1])
        data.append((*bar_grid(item["score_onsets"], pred), attack, chord, item["ref"]["ioi"]))
    scales = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2]
    baseline = onset_trial(data, 1.0, 1.0)
    trials = [onset_trial(data, a, c) for a, c in itertools.product(scales, repeat=2)]
    best = min(trials, key=lambda r: r["jsd_ioi"])
    gain = baseline["jsd_ioi"] - best["jsd_ioi"]
    print("onset", baseline, best, gain)
    return {"baseline": baseline, "best": best, "gain": gain,
            "accepted": bool(gain >= 0.005), "trials": trials}


def duration_data(items):
    x = np.stack([character_features(i["score_feats"], i["vat"]) for i in items])
    pairs = []
    for item in items:
        pred = item["base"]
        _, spb = bar_grid(item["score_onsets"], pred)
        seconds = np.maximum(0.05, item["score_durs"]) * np.exp(pred[:, 2].astype(float)) * spb
        pairs.append((seconds, item["ref"]["duration"]))
    return x, pairs


def duration_score(pairs, shifts):
    return np.mean([js_divergence_hist(np.clip(seconds * np.exp(shift), 0.02, 6), ref, DUR_BINS)
                    for (seconds, ref), shift in zip(pairs, shifts, strict=True)])


def fit_character(train, val):
    x, pairs = duration_data(train)
    v, refs = duration_data(val)
    y = np.array([np.log(ref).mean() - np.log(np.clip(sec, 0.02, 6)).mean() for sec, ref in pairs])
    scale = np.maximum(x.std(axis=0), 1e-6)
    baseline = duration_score(refs, np.zeros(len(val)))
    trials = []
    for alpha in [10, 100, 1000, 10000]:
        model = Ridge(alpha=alpha).fit((x - x.mean(axis=0)) / scale, y)
        coef = model.coef_ / scale
        intercept = model.intercept_ - x.mean(axis=0) @ coef
        for strength in [0.25, 0.5, 0.75, 1.0]:
            shifts = np.clip(strength * (v @ coef + intercept), -0.35, 0.35)
            trials.append({"alpha": alpha, "strength": strength,
                           "jsd_duration": duration_score(refs, shifts),
                           "weights": (strength * coef).tolist(), "bias": strength * intercept})
    best = min(trials, key=lambda r: r["jsd_duration"])
    gain = baseline - best["jsd_duration"]
    print("duration", baseline, best["jsd_duration"], gain)
    return {"baseline": baseline, "best": best, "gain": gain, "accepted": bool(gain >= 0.003),
            "trials": [{k: t[k] for k in ("alpha", "strength", "jsd_duration")} for t in trials]}


def fit_tempo(val):
    data = []
    for item in val:
        base = item["base"]
        times, spb = bar_grid(item["score_onsets"], base)
        onsets = np.maximum(0., times + base[:, 1] * spb)
        durations = np.maximum(0.05, item["score_durs"]) * np.exp(base[:, 2].astype(float)) * spb
        data.append((base[:, 0], np.diff(np.sort(onsets)), durations, item["ref"]))
    trials = []
    for expansion, pivot in itertools.product([0., .1, .2, .3, .4, .5, .6, .8], [.35, .4, .45, .5, .55, .6]):
        scores = []
        for tempo, ioi, duration, ref in data:
            factor = np.exp(tempo_shift(tempo, pivot, expansion))
            scores.append([js_divergence_hist(np.minimum(ioi * factor, 4), ref["ioi"], IOI_BINS),
                           js_divergence_hist(np.clip(duration * factor, .02, 6), ref["duration"], DUR_BINS)])
        ioi_score, dur_score = np.mean(scores, axis=0)
        trials.append({"expansion": expansion, "pivot": pivot, "jsd_ioi": ioi_score, "jsd_duration": dur_score})
    baseline = trials[0]
    best = min(trials, key=lambda r: r["jsd_ioi"] + r["jsd_duration"])
    gain = baseline["jsd_ioi"] - best["jsd_ioi"]
    print("tempo", baseline, best, gain)
    return {"baseline": baseline, "best": best, "gain": gain, "accepted": bool(gain >= .005), "trials": trials}


def velocity_trial(val, **params):
    errors, scores = [], []
    for item in val:
        ode = item["ode"][:, 3]
        pred = rank_velocity(item["base"][:, 3], ode, **params) if params else ode
        errors.append(np.mean(np.abs(pred - item["targets_v2"][:, 3]) * 127))
        midi = np.clip(np.round(pred * 127), 8, 127)
        scores.append(js_divergence_hist(midi, item["ref"]["velocity"], LEVEL_BINS))
    return {**params, "mae": float(np.mean(errors)), "jsd_velocity": np.mean(scores)}


def fit_velocity(val):
    baseline = velocity_trial(val, mix=0., spread=1., bias=0)
    trials = [velocity_trial(val, mix=m, spread=s, bias=b)
              for m, s, b in itertools.product([0.5, 0.75, 1.], [0.8, 0.85, 0.9, 0.95, 1., 1.05, 1.1, 1.15, 1.2], range(-3, 4))]
    eligible = [r for r in trials if r["jsd_velocity"] <= baseline["jsd_velocity"] + 0.005
                and r["mae"] <= baseline["mae"] - 1.2]
    best = min(eligible, key=lambda r: (r["jsd_velocity"], r["mae"]), default=baseline)
    lowest = min(trials, key=lambda r: r["mae"])
    gain = baseline["mae"] - best["mae"]
    print("velocity", baseline, best, gain)
    return {"baseline": baseline, "ode": velocity_trial(val), "best": best, "lowest_mae": lowest, "gain": gain,
            "accepted": gain >= 1.2, "trials": trials}


def pedal_scores(p, r):
    return (js_divergence_hist(p, r, LEVEL_BINS),
            js_divergence_hist(p[p >= 32], r[r >= 32], np.linspace(32, 128, 21)))


def remapped_pedal_samples(notes, pedals, mapped):
    # The last event is the renderer's unconditional release. Filter changes
    # before sampling, since even a short event between grid points can matter.
    levels = np.array([mapped[p.value] for p in pedals[:-1]]) / 127
    held = emitted_depths(levels, range(len(levels)))
    events = [PedalEvent(time=p.time, value=int(v)) for p, v in zip(pedals[:-1], held, strict=True)]
    events.append(pedals[-1])
    return extract_performance_distributions(notes, events)["pedal"]


def fit_pedal(val):
    data = []
    before = []
    for item in val:
        notes, pedals = s08.reconstruct_decoupled_performance(item_to_score_notes(item), item["base"])
        samples = extract_performance_distributions(notes, pedals)["pedal"]
        reference = item["ref"]["pedal"]
        before.append(pedal_scores(samples, reference))
        data.append((notes, pedals, reference))
    counts = Counter(i["canonical_piece"] for i in val)
    weights = [1 / counts[i["canonical_piece"]] for i in val]
    baseline, depth = np.mean(before, axis=0)
    piece_baseline, piece_depth = np.average(before, axis=0, weights=weights)
    trials = []
    pieces = sorted(counts)
    groups = [[j for j, i in enumerate(val) if i["canonical_piece"] == p] for p in pieces]
    draws = np.random.default_rng(42).integers(len(pieces), size=(5000, len(pieces)))
    for low, high in itertools.product([1., 1.5, 2., 3., 4., 6.], [None, 1., 1.1, 1.2, 1.4, 1.6, 1.8, 2.]):
        mapped = depth_map(np.arange(128), low, high)
        scores = [pedal_scores(remapped_pedal_samples(notes, pedals, mapped), ref)
                  for notes, pedals, ref in data]
        jsd, active = np.mean(scores, axis=0)
        by_piece, active_piece = np.average(scores, axis=0, weights=weights)
        delta = np.asarray(scores)[:, 1] - np.asarray(before)[:, 1]
        piece_delta = np.array([delta[group].mean() for group in groups])
        upper = np.percentile(piece_delta[draws].mean(axis=1), 95)
        trials.append({"low": low, "high": high, "jsd_pedal": jsd, "active_depth_jsd": active,
                       "piece_active_delta_p95": upper,
                       "piece_jsd_pedal": by_piece, "piece_active_depth_jsd": active_piece})
    eligible = [t for t in trials if t["active_depth_jsd"] <= depth + .005
                and t["piece_active_depth_jsd"] <= piece_depth + .005
                and t["piece_active_delta_p95"] <= .005]
    best = min(eligible, key=lambda t: t["jsd_pedal"] + t["active_depth_jsd"]
               + t["piece_jsd_pedal"] + t["piece_active_depth_jsd"], default=None)
    gain = baseline - best["jsd_pedal"] if best else 0.
    print("pedal", baseline, depth, best, gain)
    return {"baseline": baseline, "baseline_depth": depth, "best": best, "gain": gain,
            "piece_baseline": piece_baseline, "piece_baseline_depth": piece_depth,
            "accepted": bool(gain >= .005), "trials": trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["character", "onsets", "velocity", "tempo", "pedal"])
    args = parser.parse_args()
    start = time.monotonic()
    val = decoder.read_cache("val_pred")
    if args.stage == "character":
        result = fit_character(decoder.read_cache("train_pred"), val)
    elif args.stage == "velocity":
        result = fit_velocity(val)
    elif args.stage == "tempo":
        result = fit_tempo(val)
    elif args.stage == "pedal":
        result = fit_pedal(val)
    else:
        result = fit_onsets(val)
    result["cpu_wall_seconds"] = time.monotonic() - start
    write_results(args.stage, result)
