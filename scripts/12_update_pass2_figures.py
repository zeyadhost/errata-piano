"""Pass Two Figure Refresh: updates Fig 1, Fig 3, and Fig 4 in-place with Pass-Two verified numbers
and generates Fig 6 (Pass-Two 3-way real-capture data policy + decoupled duration breakdown).
All styled consistently via qualia.style() + qualia.save_figure().
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qualia
from piano_perf.config import ERROR_TYPES, FIGURES_DIR, OUTPUTS_DIR, get_stage_palette


def save_both(fig: plt.Figure, stem: str) -> None:
    qualia.style(fig)
    qualia.save_figure(fig, str(FIGURES_DIR / f"{stem}.svg"))
    fig.savefig(str(FIGURES_DIR / f"{stem}.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    pal = get_stage_palette()
    href = json.loads((OUTPUTS_DIR / "human_inter_performer_ref.json").read_text())
    s1_sm = json.loads((OUTPUTS_DIR / "stage1_results.json").read_text())["test_metrics"]
    s1_8k = json.loads((OUTPUTS_DIR / "stage1_8k_results.json").read_text())["test_metrics"]
    s2_p1 = json.loads((OUTPUTS_DIR / "stage2_results.json").read_text())["ablations"]["stage2_cfm_both_on"]["test_metrics"]
    s2_p2 = json.loads((OUTPUTS_DIR / "step2_3_duration_and_data_policy.json").read_text())
    s3_p1 = json.loads((OUTPUTS_DIR / "stage3_results.json").read_text())["test_metrics_affect_on"]
    s4_v2 = json.loads((OUTPUTS_DIR / "stage4_v2_results.json").read_text())
    s5_v2 = json.loads((OUTPUTS_DIR / "stage5_v2_results.json").read_text())["v2_pairwise_fix_attempt"]

    p2_main = s2_p2["data_policy_3way"]["s2_v2_asap_maestro"]["test_metrics"]
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 10.0, "axes.labelsize": 9.0})

    # --- Figure 1 (updated in place): Pass One vs Pass Two Expressive Progression (Clearing 0.119 JSD!) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)
    labels = ["Human\nRef", "S1\n(685)", "S1\n(8.6k)", "S2 P1\n(Coupled)", "S2 P2\n(ASAP+MAE)", "S3\nAffect", "S4 v2\nImperf."]
    cols = [pal["human"], pal["ablation_no_emo"], pal["stage1"], pal["ablation_no_text"], pal["stage2"], pal["stage3"], pal["stage4"]]
    vmaes = [href["vel_mae"], s1_sm["vel_mae"], s1_8k["vel_mae"], s2_p1["vel_mae"], p2_main["vel_mae"], s3_p1["vel_mae"], s4_v2["vel_mae"]]
    jsds = [href["mean_jsd"], s1_sm["mean_jsd"], s1_8k["mean_jsd"], s2_p1["mean_jsd"], p2_main["mean_jsd"], s3_p1["mean_jsd"], s4_v2["mean_jsd"]]

    x = np.arange(len(labels))
    b1 = ax1.bar(x, vmaes, width=0.60, color=cols)
    ax1.axhline(13.0, color=pal["stage4"], linestyle="--", linewidth=1.1, label="Target <= 13.0")
    for b, v in zip(b1, vmaes):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=7.9)
    ax1.set_ylabel("Velocity MAE (MIDI units, 0–127)")
    ax1.set_ylim(0, max(vmaes) * 1.24)
    ax1.set_title("Per-Note Velocity MAE vs Human Floor")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.0)
    ax1.grid(axis="y", alpha=0.25)

    b2 = ax2.bar(x, jsds, width=0.60, color=cols)
    ax2.axhline(0.119, color=pal["stage4"], linestyle="--", linewidth=1.1, label="Target <= 0.119 (2.2× floor)")
    for b, v in zip(b2, jsds):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=7.9)
    ax2.set_ylabel("Mean 20-Bin JS Divergence (bits)")
    ax2.set_ylim(0, max(jsds) * 1.24)
    ax2.set_title("Mean Expressive JSD (Pass Two Clears <= 0.119)")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.0)
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("Expressive Distance Across Stages on Frozen ASAP Test Split (n=109, 26 Pieces)", fontsize=10.8)
    save_both(fig, "fig1_stage_progression")

    # --- Figure 3 (updated in place): Tuned Stage 4 v2 Morsi (2024) Error Realism (wrong_octave 0.37%!) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)
    y_pos = np.arange(len(ERROR_TYPES))
    h_sh = [s4_v2["human_test_type_mix"][t] * 100.0 for t in ERROR_TYPES]
    m_sh = [s4_v2["model_type_mix"][t] * 100.0 for t in ERROR_TYPES]
    bh = 0.36
    ax1.barh(y_pos - bh / 2, h_sh, height=bh, color=pal["human"], label="Human (ASAP Test)")
    ax1.barh(y_pos + bh / 2, m_sh, height=bh, color=pal["stage4"], label="Stage 4 v2 (Tuned)")
    ax1.set_yticks(y_pos); ax1.set_yticklabels([t.replace("_", " ").title() for t in ERROR_TYPES])
    ax1.invert_yaxis(); ax1.set_xlabel("Share of Total Mistakes (%)")
    ax1.set_xlim(0, max(max(h_sh), max(m_sh)) * 1.25)
    ax1.set_title(f"Morsi (2024) 7-Class Mix (JSD={s4_v2['type_mix_jsd']:.4f}, Wrong Oct={s4_v2['wrong_octave_after_pct']:.2f}%)")
    ax1.legend(frameon=False, loc="lower right", fontsize=8.0)
    ax1.grid(axis="x", alpha=0.25)

    h_lo, h_hi = s4_v2["human_error_rate_p05_p95"]
    hr_med = 7.632
    mr_med = s4_v2["model_error_rate_median"]
    hrec_lo, hrec_hi = s4_v2["human_recovery_beats_p05_p95"]
    hrec_med = s4_v2["human_recovery_beats_median"]
    mrec_med = s4_v2["model_recovery_beats_median"]

    ax2.errorbar([hr_med], [0.18], xerr=[[hr_med - h_lo], [h_hi - hr_med]], fmt="o", color=pal["human"], capsize=5, linewidth=2.2, label="Human p05–p95 (Median)")
    ax2.scatter([mr_med], [-0.18], color=pal["stage4"], s=65, marker="s", zorder=5, label=f"Stage 4 v2 ({mr_med:.2f}/100, {s4_v2['model_error_rate_pct_in_human']:.0f}th pct)")
    ax2.errorbar([hrec_med * 10], [1.18], xerr=[[(hrec_med - hrec_lo) * 10], [(hrec_hi - hrec_med) * 10]], fmt="o", color=pal["human"], capsize=5, linewidth=2.2)
    ax2.scatter([mrec_med * 10], [0.82], color=pal["stage2"], s=65, marker="D", zorder=5, label=f"Recovery×10 ({mrec_med:.2f} b, {s4_v2['model_recovery_beats_pct_in_human']:.0f}th pct)")
    ax2.set_yticks([0, 1]); ax2.set_yticklabels(["Error Rate\n(per 100 notes)", "Recovery Time\n(0.1-beat units)"])
    ax2.set_ylim(-0.65, 1.65); ax2.set_xlim(0, max(h_hi, hrec_hi * 10) * 1.15)
    ax2.set_xlabel("Value (Human p05–p95 Band & Model Percentile)")
    ax2.set_title(f"Human Percentile Alignment | Hard/Easy Ratio = {s4_v2['hard_to_easy_ratio']:.2f}×")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.8)
    ax2.grid(axis="x", alpha=0.25)
    fig.suptitle("Stage 4 v2 Unminimized Morsi (2024) Imperfection Realism (ASAP Test, n=109)", fontsize=10.8)
    save_both(fig, "fig3_morsi_error_realism")

    # --- Figure 4 (updated in place): Stage 5 Negative Result (Pass 1 vs Pass 2 Pairwise LoRA + Early Stopping) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)
    r_v2 = s5_v2["rounds"]
    rn = [r["round"] for r in r_v2]
    p1_comp = [0.7659, 0.7634, 0.7642, 0.7609]
    ax1.plot(rn, [r["val_composite"] for r in r_v2], marker="o", linewidth=2.2, color=pal["stage2"], label="Pass-2 Val Composite (Early-Stop -> R0)")
    ax1.plot(rn, [r["test_composite"] for r in r_v2], marker="s", linewidth=2.0, linestyle="--", color=pal["stage5"], label="Pass-2 Test Composite (1,100 Rej.)")
    ax1.plot(rn, p1_comp, marker="^", linewidth=1.6, linestyle=":", color=pal["human"], label="Pass-1 Test Composite (72 Rej./rnd)")
    ax1.set_xticks(rn); ax1.set_xticklabels([f"Round {r}" for r in rn])
    ax1.set_ylim(0.0, 1.0); ax1.set_ylabel("Composite Score (0–1)")
    ax1.set_title("Rejection-Based Self-Evolution Composite Falls Every Round")
    ax1.legend(frameon=False, loc="lower left", fontsize=7.8)
    ax1.grid(alpha=0.25)

    ax2.plot(rn, [r["test_mean_jsd"] for r in r_v2], marker="o", linewidth=2.2, color=pal["stage4"], label="Test Mean JSD (↑ worsens)")
    ax2.plot(rn, [r["test_jsd_duration"] for r in r_v2], marker="s", linewidth=1.8, linestyle="--", color=pal["stage1"], label="Test Duration JSD (↑ worsens)")
    ax2.axhline(0.119, color=pal["human"], linestyle=":", linewidth=1.1, label="JSD Target (0.119)")
    for ri, fgt in zip(rn, [r["forgetting_pct_signed"] for r in r_v2]):
        ax2.annotate(f"fgt {fgt:+.2f}%", (ri, r_v2[ri]["test_mean_jsd"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.6)
    ax2.set_xticks(rn); ax2.set_xticklabels([f"Round {r}" for r in rn])
    ax2.set_xlim(-0.35, 3.35)
    ax2.set_ylim(0.0, 0.20); ax2.set_ylabel("20-Bin JS Divergence (bits)")
    ax2.set_title("JSD Drift & Signed Forgetting (n=20 Held-Out Val Pieces)")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.8)
    ax2.grid(alpha=0.25)
    fig.suptitle("Stage 5 Negative Result: Rejection-Based Self-Evolution Does Not Work at This Scale", fontsize=10.6)
    save_both(fig, "fig4_self_evolution_and_takes")

    # --- NEW Figure 6: Pass Two Steps 2 & 3 Breakdown (Per-Dimension JSD Before/After + 3-Way Data Policy) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)
    dims = ["Velocity", "Duration", "IOI", "Pedal", "Mean"]
    h_d = [href["jsd_velocity"], href["jsd_duration"], href["jsd_ioi"], href["jsd_pedal"], href["mean_jsd"]]
    p1_d = [s2_p1["jsd_velocity"], s2_p1["jsd_duration"], s2_p1["jsd_ioi"], s2_p1["jsd_pedal"], s2_p1["mean_jsd"]]
    p2_d = [p2_main["jsd_velocity"], p2_main["jsd_duration"], p2_main["jsd_ioi"], p2_main["jsd_pedal"], p2_main["mean_jsd"]]
    xd = np.arange(len(dims)); w = 0.26
    ax1.bar(xd - w, h_d, width=w, color=pal["human"], label="Human Floor (144 pairs)")
    ax1.bar(xd, p1_d, width=w, color=pal["ablation_no_text"], label="Pass 1 Coupled (ppart dur)")
    ax1.bar(xd + w, p2_d, width=w, color=pal["stage2"], label="Pass 2 Decoupled (ASAP+MAE)")
    ax1.axhline(0.119, color=pal["stage4"], linestyle="--", linewidth=1.0, label="Mean JSD Gate (0.119)")
    ax1.set_xticks(xd); ax1.set_xticklabels(dims, fontsize=8.4)
    ax1.set_ylim(0, 0.34); ax1.set_ylabel("20-Bin JS Divergence (bits)")
    ax1.set_title("Per-Dimension JSD: Duration Cut 57.3%, Pedal Bottleneck Remains")
    ax1.legend(frameon=False, ncol=2, loc="upper center", fontsize=7.3)
    ax1.grid(axis="y", alpha=0.25)

    r3 = [
        ("ASAP Only\n(555)", s2_p2["data_policy_3way"]["s2_v2_asap_only"]["summary"], pal["stage1"]),
        ("ASAP+MAESTRO\n(1,377 Primary)", s2_p2["data_policy_3way"]["s2_v2_asap_maestro"]["summary"], pal["stage2"]),
        ("+PianoCoRe\n(Notes Only)", s2_p2["data_policy_3way"]["s2_v2_asap_maestro_pc_notes"]["summary"], pal["stage3"]),
    ]
    xr = np.arange(len(r3)); w2 = 0.25
    ax2.bar(xr - w2, [r[1]["val_mean_jsd"] for r in r3], width=w2, color=pal["ablation_no_emo"], label="ASAP Val Mean JSD")
    ax2.bar(xr, [r[1]["test_mean_jsd"] for r in r3], width=w2, color=pal["stage2"], label="ASAP Test Mean JSD")
    ax2.bar(xr + w2, [r[1]["test_jsd_duration"] for r in r3], width=w2, color=pal["stage5"], label="ASAP Test Duration JSD")
    ax2.axhline(0.119, color=pal["stage4"], linestyle="--", linewidth=1.0, label="Mean Gate (0.119)")
    ax2.axhline(0.080, color=pal["stage5"], linestyle=":", linewidth=1.0, label="Dur Gate (0.080)")
    ax2.set_xticks(xr); ax2.set_xticklabels([r[0] for r in r3], fontsize=8.2)
    ax2.set_ylim(0, 0.165); ax2.set_ylabel("20-Bin JS Divergence (bits)")
    ax2.set_title("Step 2 3-Way Data Policy (All at Val-Selected cfg=1.60)")
    ax2.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.2)
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("Pass Two Steps 2 & 3: Real-Capture Data Policy and Decoupled Beat-Unit Duration", fontsize=10.8)
    save_both(fig, "fig6_pass2_duration_and_data_policy")

    print("Pass Two figures regenerated cleanly.")


if __name__ == "__main__":
    main()
