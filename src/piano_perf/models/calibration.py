"""Piece-level calibration for the duration-W1 performance model."""
import numpy as np


def character_features(score_feats, vat):
    """Summarize rhythm, voicing and register without the sampled performance."""
    columns = score_feats[:, [0, 4, 5, 9, 10, 12, 13, 14, 15, 16]].astype(np.float64)
    return np.concatenate([vat, columns.mean(axis=0), columns.std(axis=0)])


def onset_components(score_onsets, deviations):
    """Decompose beat deviations into attack motion and within-chord spread."""
    groups = np.cumsum(np.r_[False, np.diff(score_onsets) > 0.03])
    means = np.bincount(groups, weights=deviations) / np.bincount(groups)
    attack = means[groups]
    return attack, deviations - attack


def calibrate_onsets(score_onsets, deviations, attack_scale, chord_scale):
    attack, spread = onset_components(score_onsets, deviations)
    return np.clip(attack_scale * attack + chord_scale * spread, -0.45, 0.45)


def rank_velocity(sample, ode, mix, spread, bias):
    """Preserve the sampled quantiles while borrowing note ordering from the mean flow."""
    order = np.argsort(mix * ode + (1 - mix) * sample, kind="stable")
    velocity = np.empty_like(sample)
    velocity[order] = np.sort(sample)
    if spread == 1 and bias == 0:
        return velocity
    center = velocity.mean()
    return np.clip(center + spread * (velocity - center) + bias / 127, 0.05, 1.0)


def tempo_shift(log_spb, pivot, expansion):
    return np.clip(expansion * (float(log_spb.mean()) - np.log(pivot)), -0.35, 0.35)


def bar_grid(beats, pred):
    """Vectorized equivalent of the bar integration in script 08."""
    bars = np.floor((beats - beats[0] + 1e-6) / 4).astype(int)
    unique, inverse = np.unique(bars, return_inverse=True)
    tempo = np.array([float(pred[bars == bar, 0].mean()) for bar in unique])
    if len(tempo) >= 3:
        tempo = np.convolve(np.pad(tempo, 1, mode="edge"), [0.2, 0.6, 0.2], mode="valid")
    spb = np.exp(np.clip(tempo[inverse], -1.85, 1.25))
    steps = np.maximum(0, np.diff(beats)) * (0.5 * (spb[1:] + spb[:-1]))
    return np.r_[0, steps.cumsum()], spb


def emitted_depths(levels, order):
    """Replay the renderer's four-count change threshold before remapping CC64."""
    cc = np.clip(np.round(levels * 127), 0, 127).astype(int)
    last = -1
    for idx in order:
        if last < 0 or abs(cc[idx] - last) >= 4:
            last = cc[idx]
        cc[idx] = last
    return cc


def depth_map(cc, low, high):
    # Keep a four-count gap across both the benchmark and MIDI switch thresholds.
    soft = np.clip(32 + (cc - 32) * low, 0, 28)
    if high is None:
        return np.round(np.where(cc < 32, soft, cc))
    half = np.minimum(cc, 60)
    deep = np.minimum(64 + (cc - 64) * high, 127)
    return np.round(np.where(cc < 32, soft, np.where(cc < 64, half, deep)))


def calibrate(base, ode, score_onsets, score_feats, vat, config):
    """Apply the frozen calibration after articulation, before reconstructing MIDI."""
    pred = base.copy()
    if config.get("character"):
        character = config["character"]
        shift = character_features(score_feats, vat) @ character["weights"] + character["bias"]
        pred[:, 0] = np.clip(pred[:, 0] + np.clip(shift, -0.35, 0.35), -1.85, 1.25)
    if config.get("tempo"):
        pred[:, 0] = np.clip(pred[:, 0] + tempo_shift(pred[:, 0], **config["tempo"]), -1.85, 1.25)
    if config.get("onsets"):
        pred[:, 1] = calibrate_onsets(score_onsets, pred[:, 1], **config["onsets"])
    pred[:, 3] = rank_velocity(pred[:, 3], ode[:, 3], **config["velocity"])
    if config.get("pedal"):
        times, spb = bar_grid(score_onsets, pred)
        order = np.argsort(np.maximum(0, times + spb * pred[:, 1]))
        cc = emitted_depths(pred[:, 4], order)
        pred[:, 4] = depth_map(cc, **config["pedal"]) / 127.
    return pred
