"""Step 6: Render the 5 deliverable MIDI takes (3 emotion variants of 1 test score + 2 with visible mistakes)
and generate publication-quality figures styled consistently via qualia.style() + qualia.save_figure().
"""

from __future__ import annotations

import json
import pickle
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import (
    CHECKPOINTS_DIR,
    DATA_PROCESSED,
    DEFAULT_SEED,
    ERROR_TYPES,
    FIGURES_DIR,
    OUTPUTS_DIR,
    ensure_dirs,
    get_stage_palette,
    seed_everything,
)
from piano_perf.emotion import CachedSentenceEncoder, extract_performance_emotion_features
from piano_perf.evaluation import predict_full_piece_batched
from piano_perf.midi_io import NoteEvent, targets_to_performance, write_performance_midi
from piano_perf.models.stage2_cfm import Stage2CFMModel, TargetNormalizer
from piano_perf.models.stage3_affect import Stage3AffectCFMModel
from piano_perf.models.stage4_imperfection import StochasticImperfectionChannel
from piano_perf.models.stage5_lora import inject_lora


def load_final_model():
    ckpt = torch.load(CHECKPOINTS_DIR / "stage5_self_evolution.pt", map_location="cpu", weights_only=False)
    s2_hp = ckpt["s2_hyperparams"]
    s3_hp = ckpt["s3_hyperparams"]
    normalizer = TargetNormalizer.from_state_dict(ckpt["normalizer"])
    performer_vocab = ckpt["performer_vocab"]
    affect_retained = bool(ckpt.get("affect_retained", True))
    sigma_0 = float(ckpt.get("sigma_0", 0.85))

    cfm = Stage2CFMModel(
        d_model=s2_hp["d_model"], nhead=s2_hp["nhead"], num_layers=s2_hp["num_layers"],
        dim_ff=s2_hp["dim_ff"], dropout=s2_hp["dropout"],
        use_emotion_vec=True, use_text_emb=True, cond_dropout_prob=0.15,
    )
    inject_lora(cfm, r=ckpt["hyperparams"]["lora_r"], alpha=ckpt["hyperparams"]["lora_alpha"], dropout=ckpt["hyperparams"]["lora_dropout"])
    model = Stage3AffectCFMModel(
        cfm_backbone=cfm, num_performers=len(performer_vocab),
        affect_dim=s3_hp["affect_dim"], phrase_len=s3_hp["phrase_len"],
    )
    model.load_state_dict(ckpt["base_model_state"])
    model.eval()
    return model, normalizer, performer_vocab, affect_retained, sigma_0


def render_piece_with_emotion(
    model: Stage3AffectCFMModel,
    normalizer: TargetNormalizer,
    affect_retained: bool,
    sigma_0: float,
    item: Dict[str, Any],
    vat_vec: np.ndarray,
    text_emb: np.ndarray,
    seed: int = DEFAULT_SEED,
    max_notes: int = 360,
) -> tuple:
    n = min(len(item["pitches"]), max_notes)
    sub = {
        "score_feats": item["score_feats"][:n],
        "pitches": item["pitches"][:n],
        "score_onsets": item["score_onsets"][:n],
        "score_durs": item["score_durs"][:n],
        "difficulty": {k: v[:n] for k, v in item["difficulty"].items()},
    }
    v_np = vat_vec.astype(np.float32)
    t_np = text_emb.astype(np.float32)

    def _batch(sf_b, pit_b, pm_b, b_starts):
        bs = sf_b.shape[0]
        gen = torch.Generator().manual_seed(seed + b_starts[0])
        noise = torch.randn((bs, sf_b.shape[1], 5), generator=gen) * sigma_0
        z, _, _ = model.sample(
            torch.from_numpy(sf_b), torch.from_numpy(pit_b),
            torch.from_numpy(np.repeat(v_np[None, :], bs, axis=0)),
            torch.from_numpy(np.repeat(t_np[None, :], bs, axis=0)),
            torch.zeros(bs, dtype=torch.long),
            pad_mask=torch.from_numpy(pm_b), disable_affect=not affect_retained,
            num_steps=16, cfg_scale=2.0, noise=noise,
        )
        return normalizer.denormalize(z.cpu().numpy())

    y_hat = predict_full_piece_batched(sub, _batch, window_len=128, stride=96)
    s_notes = [
        NoteEvent(pitch=int(p), onset=float(o), offset=float(o + max(0.05, d)), note_id=f"s{i}")
        for i, (p, o, d) in enumerate(zip(sub["pitches"], sub["score_onsets"], sub["score_durs"]))
    ]
    notes, pedals = targets_to_performance(s_notes, y_hat)
    return notes, pedals, y_hat, sub


def save_both(fig: plt.Figure, stem: str) -> None:
    qualia.style(fig)
    qualia.save_figure(fig, str(FIGURES_DIR / f"{stem}.svg"))
    fig.savefig(str(FIGURES_DIR / f"{stem}.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    seed_everything(DEFAULT_SEED)
    ensure_dirs()
    takes_dir = OUTPUTS_DIR / "rendered_takes"
    takes_dir.mkdir(parents=True, exist_ok=True)

    with open(DATA_PROCESSED / "aligned_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(DATA_PROCESSED / "emopia_classifiers_song_split.pkl", "rb") as f:
        em_pkg = pickle.load(f)
    em_perf_clf = em_pkg["perf_clf"]
    quad_vats = em_pkg["quad_vats"]
    quad_texts = em_pkg["quad_texts"]
    text_enc = CachedSentenceEncoder(DATA_PROCESSED / "minilm_cache.json")

    model, normalizer, pvocab, affect_retained, sigma_0 = load_final_model()
    channel = StochasticImperfectionChannel.load(OUTPUTS_DIR / "stage4_imperfection_params.json")

    test_items = bundle["asap_test"]
    unique_test = []
    seen = set()
    for it in test_items:
        if it["canonical_piece"] not in seen and len(it["pitches"]) >= 320:
            seen.add(it["canonical_piece"])
            unique_test.append(it)
    unique_test.sort(key=lambda x: (0 if x["composer"] in ("Chopin", "Beethoven", "Schubert", "Schumann", "Debussy") else 1, -float(np.mean(x["difficulty"]["density"]))))
    piece_emo = unique_test[0]
    piece_err1 = unique_test[min(1, len(unique_test) - 1)]
    piece_err2 = unique_test[min(2, len(unique_test) - 1)]

    # 3 distinct EMOPIA quadrant emotion variants of ONE held-out ASAP test score (Q1 joyful, Q2 stormy, Q3 melancholic)
    emotion_specs = [
        ("take1_emotion_Q1_joyful_bright", 0, np.array(quad_vats[0], dtype=np.float32), quad_texts[0][0]),
        ("take2_emotion_Q3_melancholic_slow", 2, np.array(quad_vats[2], dtype=np.float32), quad_texts[2][0]),
        ("take3_emotion_Q2_stormy_agitated", 1, np.array(quad_vats[1], dtype=np.float32), quad_texts[1][0]),
    ]

    takes_manifest: List[Dict[str, Any]] = []
    rendered_emo_data: Dict[str, Any] = {}

    for name, q_req, vat, prompt in emotion_specs:
        t_emb = text_enc.encode([prompt])[0]
        notes, pedals, y_hat, sub = render_piece_with_emotion(
            model, normalizer, affect_retained, sigma_0, piece_emo, vat, t_emb, seed=DEFAULT_SEED, max_notes=360
        )
        midi_path = write_performance_midi(notes, pedals, takes_dir / f"{name}.mid")
        pf, _ = extract_performance_emotion_features(notes, pedals)
        pred_q = int(em_perf_clf.predict(pf[None, :])[0])
        dur_sec = max(n.offset for n in notes) if notes else 0.0
        rendered_emo_data[name] = {"notes": notes, "pedals": pedals, "y_hat": y_hat, "q_req": q_req, "q_pred": pred_q}
        takes_manifest.append(
            {
                "take_name": name,
                "category": "emotion_variant",
                "file": str(midi_path.relative_to(Path(__file__).resolve().parents[1])),
                "composer": piece_emo["composer"],
                "title": piece_emo["title"],
                "canonical_piece": piece_emo["canonical_piece"],
                "requested_quadrant": f"Q{q_req+1}",
                "emopia_classifier_pred_quadrant": f"Q{pred_q+1}",
                "requested_vat": [round(float(x), 2) for x in vat],
                "text_prompt": prompt,
                "n_notes": len(notes),
                "duration_sec": round(dur_sec, 2),
                "mean_velocity": round(float(np.mean([n.velocity for n in notes])), 2),
                "mean_pedal_cc64": round(float(np.mean(y_hat[:, 4]) * 127.0), 2),
            }
        )

    # Two rendered takes with visible mistakes from Stage 4 unminimized stochastic error channel
    mistake_specs = [
        ("take4_mistakes_calibrated_human_rate", piece_err1, 1.0, DEFAULT_SEED + 11),
        ("take5_mistakes_high_difficulty_practice", piece_err2, 1.6, DEFAULT_SEED + 29),
    ]
    take4_plot_data = None

    for name, piece, r_scale, m_seed in mistake_specs:
        q_p = int(em_perf_clf.predict(piece["perf_emo_feats"][None, :])[0])
        v_p = np.array(quad_vats[q_p], dtype=np.float32)
        t_p = text_enc.encode([quad_texts[q_p][0]])[0]
        clean_notes, clean_pedals, y_clean, sub = render_piece_with_emotion(
            model, normalizer, affect_retained, sigma_0, piece, v_p, t_p, seed=m_seed, max_notes=360
        )
        m_notes, m_pedals, m_events = channel.apply(clean_notes, clean_pedals, sub["difficulty"], seed=m_seed, rate_scale=r_scale)
        midi_path = write_performance_midi(m_notes, m_pedals, takes_dir / f"{name}.mid")
        ann_path = takes_dir / f"{name}_annotations.json"
        ann_path.write_text(json.dumps([asdict(e) for e in m_events], indent=2), encoding="utf-8")
        type_counts = {t: sum(1 for e in m_events if e.error_type == t) for t in ERROR_TYPES}
        if name == "take4_mistakes_calibrated_human_rate":
            take4_plot_data = {"clean_notes": clean_notes, "mistake_notes": m_notes, "events": m_events, "piece": piece}
        takes_manifest.append(
            {
                "take_name": name,
                "category": "visible_mistakes",
                "file": str(midi_path.relative_to(Path(__file__).resolve().parents[1])),
                "annotations_file": str(ann_path.relative_to(Path(__file__).resolve().parents[1])),
                "composer": piece["composer"],
                "title": piece["title"],
                "canonical_piece": piece["canonical_piece"],
                "rate_scale": r_scale,
                "n_clean_notes": len(clean_notes),
                "n_rendered_notes": len(m_notes),
                "n_mistakes": len(m_events),
                "error_rate_per_100": round(100.0 * len(m_events) / max(len(clean_notes), 1), 2),
                "mistake_type_counts": type_counts,
                "duration_sec": round(max(n.offset for n in m_notes), 2) if m_notes else 0.0,
            }
        )

    (takes_dir / "takes_manifest.json").write_text(json.dumps(takes_manifest, indent=2), encoding="utf-8")
    print("Rendered 5 deliverable MIDI takes:", json.dumps(takes_manifest, indent=2))

    # =========================================================================
    # 2. Generate Publication Figures (Consistent Semantic Palette + qualia.style)
    # =========================================================================
    pal = get_stage_palette()
    href = json.loads((OUTPUTS_DIR / "human_inter_performer_ref.json").read_text())
    s1_sm = json.loads((OUTPUTS_DIR / "stage1_results.json").read_text())["test_metrics"]
    s1_8k = json.loads((OUTPUTS_DIR / "stage1_8k_results.json").read_text())["test_metrics"]
    s2 = json.loads((OUTPUTS_DIR / "stage2_results.json").read_text())
    s3 = json.loads((OUTPUTS_DIR / "stage3_results.json").read_text())
    s4 = json.loads((OUTPUTS_DIR / "stage4_results.json").read_text())
    s5 = json.loads((OUTPUTS_DIR / "stage5_results.json").read_text())

    s2m = s2["ablations"]["stage2_cfm_both_on"]["test_metrics"]
    s3m = s3["test_metrics_affect_on"]
    s4m = s4["test_metrics"]
    s5r = s5["rounds"][-1]

    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2, "axes.labelsize": 9.2})

    # --- Figure 1: Expressive Fidelity Across Stages 1-5 vs Human Reference & Targets ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    labels = ["Human\nRef", "S1\n(685)", "S1\n(8k+)", "S2 CFM\n(Both On)", "S3\nAffect", "S4\nImperf.", "S5\nLoRA R3"]
    cols = [pal["human"], pal["ablation_no_emo"], pal["stage1"], pal["stage2"], pal["stage3"], pal["stage4"], pal["stage5"]]
    vmaes = [href["vel_mae"], s1_sm["vel_mae"], s1_8k["vel_mae"], s2m["vel_mae"], s3m["vel_mae"], s4m["vel_mae"], s5r["test_vel_mae"]]
    jsds = [href["mean_jsd"], s1_sm["mean_jsd"], s1_8k["mean_jsd"], s2m["mean_jsd"], s3m["mean_jsd"], s4m["mean_jsd"], s5r["test_mean_jsd"]]

    x = np.arange(len(labels))
    b1 = ax1.bar(x, vmaes, width=0.60, color=cols)
    ax1.axhline(13.0, color=pal["stage4"], linestyle="--", linewidth=1.1, label="Target <= 13.0")
    for b, v in zip(b1, vmaes):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Velocity MAE (MIDI units, 0–127)")
    ax1.set_ylim(0, max(vmaes) * 1.24)
    ax1.set_title("Per-Note Velocity MAE vs Human Floor")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.0)
    ax1.grid(axis="y", alpha=0.25)

    b2 = ax2.bar(x, jsds, width=0.60, color=cols)
    ax2.axhline(0.119, color=pal["stage4"], linestyle="--", linewidth=1.1, label="Target <= 0.119 (2.2× floor)")
    for b, v in zip(b2, jsds):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Mean 20-Bin JS Divergence (bits)")
    ax2.set_ylim(0, max(jsds) * 1.24)
    ax2.set_title("Mean Expressive JSD (Velocity, Duration, IOI, Pedal)")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.0)
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("Score-Anchored Expressive Distance Across Stages 1–5 (Frozen ASAP Test Split, n=109)", fontsize=11.0)
    save_both(fig, "fig1_stage_progression")

    # --- Figure 2: Stage 2 Single-Checkpoint Emotion Ablations (95% CI) + Stage 3 Affect ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    ab_order = [
        ("Both On\n(Q+Text)", s2["ablations"]["stage2_cfm_both_on"]["emotion_separation"], pal["stage2"]),
        ("Text Off\n(Q Only)", s2["ablations"]["stage2_cfm_text_off"]["emotion_separation"], pal["ablation_no_text"]),
        ("Emo Off\n(Text Only)", s2["ablations"]["stage2_cfm_emotion_off"]["emotion_separation"], pal["ablation_no_emo"]),
        ("Both Off\n(Uncond.)", s2["ablations"]["stage2_cfm_both_off"]["emotion_separation"], pal["human"]),
    ]
    xa = np.arange(len(ab_order))
    acc_v = [a[1]["emopia_perf_4q_acc"] for a in ab_order]
    lo_e = [a[1]["emopia_perf_4q_acc"] - a[1]["emopia_perf_4q_ci95"][0] for a in ab_order]
    hi_e = [a[1]["emopia_perf_4q_ci95"][1] - a[1]["emopia_perf_4q_acc"] for a in ab_order]
    ar_v = [a[1]["arousal_binary_acc"] for a in ab_order]
    va_v = [a[1]["valence_binary_acc"] for a in ab_order]

    w = 0.25
    ax1.bar(xa - w, acc_v, width=w, yerr=[lo_e, hi_e], capsize=3, color=pal["stage2"], label="4Q Accuracy (95% CI)")
    ax1.bar(xa, ar_v, width=w, color=pal["stage1"], label="Arousal Acc")
    ax1.bar(xa + w, va_v, width=w, color=pal["stage3"], label="Valence Acc")
    ax1.axhline(0.25, color=pal["human"], linestyle="--", linewidth=1.0, label="4Q Chance (0.25)")
    ax1.set_xticks(xa); ax1.set_xticklabels([a[0] for a in ab_order], fontsize=8.3)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("EMOPIA Classifier Accuracy")
    ax1.set_title("Stage 2 Inference Ablations (52 Takes/Quadrant, Single Ckpt)")
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.6)
    ax1.grid(axis="y", alpha=0.25)

    aa = s3["affect_analysis"]
    c_lbl = ["Same-ID\nAffect Cos", "Diff-ID\nAffect Cos", "Same-ID\nOut Cos", "Diff-ID\nOut Cos", "10-Way\nLOPO Acc"]
    c_val = [aa["same_performer_affect_cosine"], aa["diff_performer_affect_cosine"], aa["same_performer_output_cosine"], aa["diff_performer_output_cosine"], aa["lopo_performer_id_acc_10way"]]
    c_col = [pal["stage3"], pal["human"], pal["stage3"], pal["human"], pal["stage5"]]
    xc = np.arange(len(c_lbl))
    b_a = ax2.bar(xc, c_val, width=0.55, color=c_col)
    ax2.axhline(0.0, color=pal["human"], linewidth=0.8)
    ax2.axhline(0.10, color=pal["stage5"], linestyle=":", linewidth=1.0, label="10-way chance (0.10)")
    for b, v in zip(b_a, c_val):
        ax2.text(b.get_x() + b.get_width() / 2, v + (0.03 if v >= 0 else -0.07), f"{v:.2f}", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(xc); ax2.set_xticklabels(c_lbl, fontsize=8.2)
    ax2.set_ylim(min(-0.2, min(c_val) - 0.15), 1.12)
    ax2.set_ylabel("Cosine Similarity / Accuracy")
    ax2.set_title(f"Stage 3 Affect Identity & Removal (|ΔVel|={aa['removal_mean_abs_vel_delta_midi']:.2f} MIDI)")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.0)
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("EMOPIA-Grounded Emotion Control (Stage 2) and Recurrent Affect State (Stage 3)", fontsize=11.0)
    save_both(fig, "fig2_emotion_and_affect")

    # --- Figure 3: Stage 4 Morsi (2024) Imperfection Realism vs Human 5th-95th Percentile ---
    er = s4["error_realism"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)
    y_pos = np.arange(len(ERROR_TYPES))
    h_sh = [er["human_test_type_mix"][t] * 100.0 for t in ERROR_TYPES]
    m_sh = [er["model_type_mix"][t] * 100.0 for t in ERROR_TYPES]
    bh = 0.36
    ax1.barh(y_pos - bh / 2, h_sh, height=bh, color=pal["human"], label="Human (ASAP Test)")
    ax1.barh(y_pos + bh / 2, m_sh, height=bh, color=pal["stage4"], label="Stage 4 Model")
    ax1.set_yticks(y_pos); ax1.set_yticklabels([t.replace("_", " ").title() for t in ERROR_TYPES])
    ax1.invert_yaxis(); ax1.set_xlabel("Share of Total Mistakes (%)")
    ax1.set_xlim(0, max(max(h_sh), max(m_sh)) * 1.25)
    ax1.set_title(f"Morsi (2024) 7-Class Error Mix (JSD={er['type_mix_jsd']:.3f})")
    ax1.legend(frameon=False, loc="lower right", fontsize=8.2)
    ax1.grid(axis="x", alpha=0.25)

    dc = er["difficulty_conditioning"]
    hr, mr = er["human_test_error_rate_per_100"], er["model_error_rate_per_100"]
    hrec_b, mrec_b = er["human_test_recovery_time_beats"], er["model_recovery_time_beats"]
    ax2.errorbar([hr["median"]], [0.18], xerr=[[hr["median"] - hr["p05"]], [hr["p95"] - hr["median"]]], fmt="o", color=pal["human"], capsize=5, linewidth=2.2, label="Human p05–p95 (Median)")
    ax2.errorbar([mr["median"]], [-0.18], xerr=[[mr["median"] - mr["p05"]], [mr["p95"] - mr["median"]]], fmt="s", color=pal["stage4"], capsize=5, linewidth=2.2, label="Stage 4 p05–p95 (Median)")
    ax2.scatter([dc["easy_q25_error_rate_per_100"]], [1.0], color=pal["stage1"], s=65, marker="^", zorder=5, label=f"Easy Q25 ({dc['easy_q25_error_rate_per_100']:.2f}/100)")
    ax2.scatter([dc["hard_q75_error_rate_per_100"]], [1.0], color=pal["stage4"], s=65, marker="D", zorder=5, label=f"Hard Q75 ({dc['hard_q75_error_rate_per_100']:.2f}/100)")
    ax2.plot([dc["easy_q25_error_rate_per_100"], dc["hard_q75_error_rate_per_100"]], [1.0, 1.0], color=pal["neutral"], linewidth=1.6, zorder=4)
    ax2.set_yticks([0, 1]); ax2.set_yticklabels(["Overall Error Rate\n(per 100 notes)", f"Difficulty Split\n(Hard/Easy={dc['hard_to_easy_ratio']:.2f}×)"])
    ax2.set_ylim(-0.65, 1.65); ax2.set_xlim(0, max(hr["p95"], mr["p95"], dc["hard_q75_error_rate_per_100"]) * 1.18)
    ax2.set_xlabel("Errors per 100 Score Notes")
    ax2.set_title(f"Rate vs Human p05–p95 | Recovery: {mrec_b['median']:.2f} beats (Human {hrec_b['p05']:.2f}–{hrec_b['p95']:.2f})")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.6)
    ax2.grid(axis="x", alpha=0.25)
    fig.suptitle("Stage 4 Unminimized Stochastic Imperfection Channel Evaluation (ASAP Test)", fontsize=11.0)
    save_both(fig, "fig3_morsi_error_realism")

    # --- Figure 4: Stage 5 Self-Evolution + 3 Emotion Variants Velocity Contours ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)
    rounds = s5["rounds"]
    rn = [r["round"] for r in rounds]
    ax1.plot(rn, [r["test_composite_score"] for r in rounds], marker="o", linewidth=2.2, color=pal["stage5"], label="ASAP Test Composite (↑)")
    ax1.plot(rn, [r["test_mean_ia"] for r in rounds], marker="s", linewidth=1.8, linestyle="--", color=pal["stage2"], label="ASAP Test 20-Bin Mean IA (↑)")
    ax1.plot(rn, [r["forgetting_composite"] for r in rounds], marker="^", linewidth=1.8, linestyle=":", color=pal["stage3"], label="Held-Out Anchor Composite")
    for r_i, cs in zip(rn, [r["test_composite_score"] for r in rounds]):
        ax1.annotate(f"{cs:.3f}", (r_i, cs), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0)
    ax1.set_xticks(rn); ax1.set_xticklabels([f"Round {r}" for r in rn])
    ax1.set_ylim(0.0, 1.0); ax1.set_ylabel("Score (0–1, higher is better)")
    ax1.set_title(f"Stage 5 LoRA Self-Evolution (8% Replay, Forgetting={rounds[-1]['forgetting_pct']:+.2f}%)")
    ax1.legend(frameon=False, loc="lower right", fontsize=7.8)
    ax1.grid(alpha=0.25)

    n_show = 100
    idx_x = np.arange(n_show)
    emo_p = [
        ("take1_emotion_Q1_joyful_bright", "Q1 Joyful/Bright", pal["stage2"], "-"),
        ("take2_emotion_Q3_melancholic_slow", "Q3 Melancholic/Slow", pal["stage1"], "--"),
        ("take3_emotion_Q2_stormy_agitated", "Q2 Stormy/Agitated", pal["stage4"], "-."),
    ]
    for k_name, lbl, col, ls in emo_p:
        vc = rendered_emo_data[k_name]["y_hat"][:n_show, 3] * 127.0
        sm = np.convolve(np.pad(vc, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
        ax2.plot(idx_x, sm, color=col, linestyle=ls, linewidth=1.9, label=f"{lbl} (μ={vc.mean():.0f})")
    ax2.set_xlabel("Score Note Index (First 100 Notes of Same Test Score)")
    ax2.set_ylabel("Rendered Velocity (MIDI 0–127)")
    ax2.set_ylim(0, 127)
    ax2.set_title(f"3 Emotion Variants: {piece_emo['composer']} — {piece_emo['title'][:28]}")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.8)
    ax2.grid(alpha=0.25)
    fig.suptitle("Stage 5 Self-Evolution Progress and Counterfactual Emotion Rendering", fontsize=11.0)
    save_both(fig, "fig4_self_evolution_and_takes")

    # --- Figure 5: Take 4 Piano Roll with Highlighted Morsi (2024) Mistakes ---
    if take4_plot_data is not None:
        fig, ax = plt.subplots(figsize=(9.5, 3.8), constrained_layout=True)
        mn = take4_plot_data["mistake_notes"]
        evs = take4_plot_data["events"]
        t_c = float(np.median([e.time_sec for e in evs[:12]])) if evs else 7.0
        t0_w, t1_w = max(0.0, t_c - 7.0), max(0.0, t_c - 7.0) + 18.0
        for n in mn:
            if t0_w <= n.onset <= t1_w:
                ax.plot([n.onset, n.offset], [n.pitch, n.pitch], color=pal["stage1"], alpha=0.65, linewidth=2.2)
        plotted = set()
        t_mk = {"wrong_note": ("x", pal["stage4"]), "wrong_octave": ("D", pal["stage5"]), "missed_note": ("o", pal["human"]), "extra_note": ("+", pal["stage2"]), "timing_slip": ("^", pal["stage3"]), "dynamic_slip": ("v", pal["ablation_no_emo"]), "pedal_blur": ("s", pal["neutral"])}
        for e in evs:
            if t0_w <= e.time_sec <= t1_w:
                mk, col = t_mk.get(e.error_type, ("o", pal["stage4"]))
                lbl = e.error_type.replace("_", " ") if e.error_type not in plotted else None
                plotted.add(e.error_type)
                ax.scatter([e.time_sec], [e.pitch_new if e.pitch_new is not None else e.pitch_orig], marker=mk, color=col, s=55, zorder=6, label=lbl)
        ax.set_xlim(t0_w, t1_w); ax.set_xlabel("Performance Time (seconds)"); ax.set_ylabel("MIDI Pitch")
        ax.set_title(f"Take 4 Piano Roll with Morsi (2024) Mistakes ({take4_plot_data['piece']['composer']} — {take4_plot_data['piece']['title'][:32]})")
        if plotted:
            ax.legend(frameon=False, ncol=min(4, len(plotted)), loc="lower right", fontsize=8.5)
        ax.grid(alpha=0.25)
        save_both(fig, "fig5_take4_mistakes_pianoroll")

    print("All figures rendered cleanly to figures/.")


if __name__ == "__main__":
    main()
