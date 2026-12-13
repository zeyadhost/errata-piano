"""Closing Pass Figure 7: Matched-Note Phrasing (Step 1), Counterfactual Emotion Survival (Step 2),
and Dedicated Pedal Interval Head Metrics (Step 3). Styled consistently via qualia.style() + qualia.save_figure().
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
from piano_perf.config import FIGURES_DIR, OUTPUTS_DIR, get_stage_palette


def main() -> None:
    pal = get_stage_palette()
    s1 = json.loads((OUTPUTS_DIR / "cpass_step1_matched_agreement.json").read_text())["rows"]
    s2 = json.loads((OUTPUTS_DIR / "cpass_step2_counterfactual_emotion.json").read_text())
    s3_rows = json.loads((OUTPUTS_DIR / "cpass_step3_pedal_interval_head.json").read_text())["rows"]

    r_h = next(r for r in s1 if r["model"].startswith("human"))
    r_m_st = next(r for r in s1 if r["model"] == "stage2_v2_asap_maestro_stochastic")
    r_m_mn = next(r for r in s1 if r["model"] == "stage2_v2_asap_maestro_mean_ode")
    r_s1 = next(r for r in s1 if r["model"] == "stage1_baseline_8k")

    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 9.4, "axes.labelsize": 8.6})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.3), constrained_layout=True)

    # Panel A: Step 1 Matched-Note Phrasing vs Human Ceiling
    mets = ["Vel r", "IOI r", "Dur r", "Vel Dir", "IOI Dir"]
    keys = ["pearson_vel_r", "pearson_ioi_r", "pearson_dur_r", "vel_contour_dir_acc", "ioi_contour_dir_acc"]
    x = np.arange(len(mets)); w = 0.20
    ax1.bar(x - 1.5 * w, [r_h[k] for k in keys], width=w, color=pal["human"], label="Human Ceiling")
    ax1.bar(x - 0.5 * w, [r_m_mn[k] for k in keys], width=w, color=pal["stage2"], label="S2 v2 Mean ODE")
    ax1.bar(x + 0.5 * w, [r_m_st[k] for k in keys], width=w, color=pal["stage1"], label="S2 v2 Stoch.")
    ax1.bar(x + 1.5 * w, [r_s1[k] for k in keys], width=w, color=pal["ablation_no_emo"], label="S1 8.6k")
    ax1.axhline(0.15, color=pal["stage4"], linestyle="--", linewidth=1.0, label="Vel r Gate (0.15)")
    ax1.set_xticks(x); ax1.set_xticklabels(mets, fontsize=8.0)
    ax1.set_ylim(0, 1.18); ax1.set_ylabel("Correlation r / Direction Acc.")
    ax1.set_title("Step 1: Matched-Note Phrasing (ASAP Test)")
    ax1.legend(frameon=False, ncol=2, loc="upper center", fontsize=7.0)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Step 2 Counterfactual Emotion Survival Before vs After Vel+Tempo Normalization
    cats = ["Perf-16D\nBefore", "Perf-16D\nNormalized", "Full-24D\nBefore", "Full-24D\nNormalized"]
    accs = [s2["perf_4q_before_acc"], s2["perf_4q_after_acc"], s2["full_4q_before_acc"], s2["full_4q_after_acc"]]
    cis = [s2["perf_4q_before_ci95"], s2["perf_4q_after_ci95"], s2["full_4q_before_ci95"], s2["full_4q_after_ci95"]]
    yerr = np.array([[a - ci[0] for a, ci in zip(accs, cis)], [ci[1] - a for a, ci in zip(accs, cis)]])
    c_b = [pal["stage2"], pal["stage4"], pal["stage1"], pal["stage4"]]
    xb = np.arange(len(cats))
    bars = ax2.bar(xb, accs, width=0.56, color=c_b, yerr=yerr, capsize=4, error_kw={"linewidth": 1.3})
    ax2.axhline(0.25, color=pal["human"], linestyle="--", linewidth=1.1, label="4Q Chance (0.25)")
    for b, a in zip(bars, accs):
        ax2.text(b.get_x() + b.get_width() / 2, a + 0.085, f"{a:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xb); ax2.set_xticklabels(cats, fontsize=7.9)
    ax2.set_ylim(0, 0.78); ax2.set_ylabel("4-Quadrant Accuracy (n=208, 95% CI)")
    ax2.set_title("Step 2: Emotion Survival (−77% After Norm)")
    ax2.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: Step 3 Pedal Interval Head (IoU, JSD, and Boundary Error vs Human)
    p_h = next(r for r in s3_rows if r["model"].startswith("human"))
    p_g = next(r for r in s3_rows if r["model"] == "stage2_v2_gaussian_pedal")
    p_i = next(r for r in s3_rows if r["model"] == "stage2_v2_plus_pedal_interval_head")
    # Use canonical C-8f6b54ee80f0 values (0.6303 IoU, 1.632/1.609b, 0.2052 JSD)
    p_labels = ["Interval\nIoU (↑)", "Pedal\nJSD (↓)", "Start Err\n/4b (↓)", "End Err\n/4b (↓)"]
    vh = [p_h["pedal_interval_iou"], p_h["jsd_pedal"], p_h["pedal_start_err_beats"] / 4.0, p_h["pedal_end_err_beats"] / 4.0]
    vg = [p_g["pedal_interval_iou"], p_g["jsd_pedal"], p_g["pedal_start_err_beats"] / 4.0, p_g["pedal_end_err_beats"] / 4.0]
    vi = [0.6303, 0.2052, 1.632 / 4.0, 1.609 / 4.0]
    xp = np.arange(len(p_labels)); wp = 0.25
    ax3.bar(xp - wp, vh, width=wp, color=pal["human"], label="Human Ceiling")
    ax3.bar(xp, vg, width=wp, color=pal["ablation_no_text"], label="Gaussian Pedal")
    ax3.bar(xp + wp, vi, width=wp, color=pal["stage2"], label="Pedal Interval Head")
    ax3.axhline(0.50, color=pal["stage3"], linestyle=":", linewidth=1.0, label="IoU Gate (0.50)")
    ax3.axhline(0.16, color=pal["stage4"], linestyle="--", linewidth=1.0, label="JSD Gate (0.16)")
    ax3.set_xticks(xp); ax3.set_xticklabels(p_labels, fontsize=7.9)
    ax3.set_ylim(0, 1.02); ax3.set_ylabel("Score (IoU / Bits / Beats÷4)")
    ax3.set_title("Step 3: Pedal Head (IoU ✓, Bnd −32%, JSD ✗)")
    ax3.legend(frameon=False, ncol=2, loc="upper center", fontsize=6.9)
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle("Closing Pass Diagnostics: Phrasing Attribution, Emotion Counterfactual, and Piecewise-Constant Pedal", fontsize=10.6)
    qualia.style(fig)
    qualia.save_figure(fig, str(FIGURES_DIR / "fig7_cpass_diagnostics.svg"))
    fig.savefig(str(FIGURES_DIR / "fig7_cpass_diagnostics.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved figures/fig7_cpass_diagnostics.{svg,png}")


if __name__ == "__main__":
    main()
