"""Render all 4 Extended Data Figures (v6) in unified Binz-inspired Nature minimalist style.

  - Extended Data Fig. 1: Dynamic behavioural modes improve held-out Stage-1 prediction (K=1..6, selected K, OOF prob)
  - Extended Data Fig. 2: Subordinate planning role is robust to mode count (selected-K vs K=5) and reflects sensitivity
    rather than signal strength (incorporating the E = A x G signal-vs-sensitivity decomposition!)
  - Extended Data Fig. 3: Per-model internal representation reorganization across all four strategies (No-CoT, Before, After)
  - Extended Data Fig. 4: Decoded planning information depends on correct trial alignment (aligned vs circular shift)
    + cross-model ΔCVLL (nats/100 trials) continuity check

All values strictly derived from frozen paper/source_data/.
Outputs PDF + Illustrator-editable SVG + 300-DPI PNG preview into OUT_DIR.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style_v6 import (
    apply_v6_style,
    panel_letter,
    PLUM,
    ROSE,
    SLATE,
    GREY_FILL,
    GREY_MID,
    INK,
    INK_MID,
    STRAT_COLORS,
    MODEL_ORDER,
    MODEL_SHORT,
    MODEL_COMPACT,
    MODEL_COLORS,
    MODEL_MARKERS,
)

from _paths import OUT_DIR, REPO_ROOT as ROOT, SOURCE_DATA_DIR
ED_DIR = SOURCE_DATA_DIR / "nmi_extended_data"
FIG2_DIR = SOURCE_DATA_DIR / "nmi_figures/fig2_model_v2_dominance_20260902"
FIG5_DIR = SOURCE_DATA_DIR / "nmi_figures/fig5_v5"
OUT_VEC = OUT_DIR
OUT_PNG_DIR = OUT_DIR


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT_VEC.mkdir(parents=True, exist_ok=True)
    OUT_PNG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_VEC / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_VEC / f"{stem}.svg", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PNG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {stem}")


def render_ed1() -> None:
    d = ED_DIR / "ed1_model_selection_v1"
    pa = pd.read_csv(d / "panel_a_inner_cv_gain.csv")
    pb = pd.read_csv(d / "panel_b_selected_k.csv")
    pc = pd.read_csv(d / "panel_c_outer_prediction.csv")

    fig = plt.figure(figsize=(7.20, 4.35))
    # Row 1: 4 model curves for Panel a (generous gap for independent y-scales!)
    w_a, gap_a, x0_a = 0.178, 0.062, 0.082
    axes_a = [fig.add_axes([x0_a + i * (w_a + gap_a), 0.565, w_a, 0.305]) for i in range(4)]

    # Row 2: b (selected K per model) + c (outer-fold choice probability)
    ax_b = fig.add_axes([0.082, 0.115, 0.395, 0.305])
    ax_c = fig.add_axes([0.585, 0.115, 0.395, 0.305])

    panel_letter(fig, 0.012, 0.955, "a")
    panel_letter(fig, 0.012, 0.468, "b")
    panel_letter(fig, 0.512, 0.468, "c")

    for i, mk in enumerate(MODEL_ORDER):
        ax = axes_a[i]
        ax.axhline(0.0, color="#D8DCE2", lw=0.75, ls=":", zorder=1)
        for cond, col, ls, lbl in [("nocot", GREY_MID, "--", "No-CoT"), ("cot", PLUM, "-", "CoT")]:
            sub = pa[(pa["model_key"] == mk) & (pa["condition"] == cond)].sort_values("k")
            y = sub["mean_gain_nats_per_trial"].values * 100.0
            ylo = sub["min_gain_nats_per_trial"].values * 100.0
            yhi = sub["max_gain_nats_per_trial"].values * 100.0
            ax.fill_between(sub["k"].values, ylo, yhi, color=col, alpha=0.14, zorder=2)
            ax.plot(sub["k"].values, y, color=col, ls=ls, lw=1.7, marker="o", ms=3.2, label=lbl, zorder=3)
        ax.set_title(MODEL_SHORT[mk], fontsize=7.0, color=INK, pad=5)
        ax.set_xticks([1, 2, 3, 4, 5, 6])
        ax.set_xlabel("Modes (K)")
        if i == 0:
            ax.set_ylabel("Inner-CV gain\n(nats / 100 trials)")

    fig.legend(
        handles=[
            plt.Line2D([0], [0], color=GREY_MID, ls="--", lw=1.5, marker="o", ms=3.4, label="No-CoT"),
            plt.Line2D([0], [0], color=PLUM, ls="-", lw=1.7, marker="o", ms=3.4, label="CoT"),
        ],
        loc="upper right", bbox_to_anchor=(0.985, 0.962), ncol=2, handlelength=1.4, fontsize=6.9,
    )

    # Panel b: Selected K across 5 outer folds (full model)
    pb_full = pb[pb["candidate"] == "full"]
    x = np.arange(4)
    w = 0.34
    for cond, dx, col, lbl in [("nocot", -w / 2, GREY_FILL, "No-CoT"), ("cot", +w / 2, PLUM, "CoT")]:
        means = [pb_full[(pb_full["model_key"] == mk) & (pb_full["condition"] == cond)]["selected_k"].mean() for mk in MODEL_ORDER]
        ax_b.bar(x + dx, means, width=w * 0.88, color=col, edgecolor="none", label=lbl, zorder=2)
        for xi, mk in enumerate(MODEL_ORDER):
            ks = pb_full[(pb_full["model_key"] == mk) & (pb_full["condition"] == cond)]["selected_k"].values
            offs = np.linspace(-0.07, 0.07, len(ks))
            ax_b.scatter(xi + dx + offs, ks, s=11, facecolors="white", edgecolors=INK, linewidths=0.65, zorder=4)

    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([MODEL_COMPACT[m] for m in MODEL_ORDER], fontsize=7.0)
    ax_b.set_ylim(0, 6.8)
    ax_b.set_yticks([1, 2, 3, 4, 5, 6])
    ax_b.set_ylabel("Selected modes (K)")

    # Panel c: Outer-fold geometric mean choice probability
    pc_oof = pc[pc["summary_level"] == "pooled_oof"]
    pc_folds = pc[pc["summary_level"] == "outer_fold"]
    for cond, dx, col, lbl in [("nocot", -w / 2, GREY_FILL, "No-CoT"), ("cot", +w / 2, PLUM, "CoT")]:
        vals = [pc_oof[(pc_oof["model_key"] == mk) & (pc_oof["condition"] == cond)]["geometric_mean_probability_observed_choice"].iloc[0] * 100.0 for mk in MODEL_ORDER]
        ax_c.bar(x + dx, vals, width=w * 0.88, color=col, edgecolor="none", label=lbl, zorder=2)
        for xi, mk in enumerate(MODEL_ORDER):
            fvals = pc_folds[(pc_folds["model_key"] == mk) & (pc_folds["condition"] == cond)]["geometric_mean_probability_observed_choice"].values * 100.0
            offs = np.linspace(-0.07, 0.07, len(fvals))
            ax_c.scatter(xi + dx + offs, fvals, s=11, facecolors="white", edgecolors=INK, linewidths=0.65, zorder=4)

    ax_c.axhline(50.0, color=INK_MID, lw=0.75, ls="--", zorder=1)
    ax_c.set_xlim(-0.55, 3.55)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([MODEL_COMPACT[m] for m in MODEL_ORDER], fontsize=7.0)
    ax_c.set_ylim(40, 102)
    ax_c.set_yticks([50, 75, 100])
    ax_c.set_yticklabels(["50%", "75%", "100%"])
    ax_c.set_ylabel("Held-out choice prob.")

    save_all(fig, "ExtendedDataFigure1")


def render_ed2() -> None:
    d = ED_DIR / "ed2_k_robustness_v1"
    pa = pd.read_csv(d / "panel_a_planning_influence.csv")
    pb = pd.read_csv(d / "panel_b_top_two_frequency.csv")
    ds = pd.read_csv(FIG2_DIR / "figure2v2_decomposition_summary.csv")

    fig = plt.figure(figsize=(7.20, 2.95))
    ax_a = fig.add_axes([0.072, 0.215, 0.240, 0.630])
    ax_b = fig.add_axes([0.382, 0.215, 0.240, 0.630])
    ax_c1 = fig.add_axes([0.700, 0.215, 0.115, 0.630])
    ax_c2 = fig.add_axes([0.865, 0.215, 0.115, 0.630])

    panel_letter(fig, 0.008, 0.945, "a")
    panel_letter(fig, 0.318, 0.945, "b")
    panel_letter(fig, 0.642, 0.945, "c")

    rows = ["equal_model_mean"] + MODEL_ORDER
    xl = ["All", "Q3", "G4", "GLM", "Q3.5"]
    x = np.arange(5)
    w = 0.36

    # Panel a: Planning influence selected-K vs fixed K=5
    for topo, dx, col, lbl in [("fixed_k5", -w / 2, GREY_FILL, "Fixed K=5"), ("selected_k", +w / 2, PLUM, "Selected K")]:
        vals = [pa[(pa["topology"] == topo) & (pa["model_key"] == mk)]["estimate"].iloc[0] for mk in rows]
        ax_a.bar(x + dx, vals, width=w * 0.90, color=col, edgecolor="none", label=lbl, zorder=2)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=2, handlelength=0.85, columnspacing=0.6, fontsize=6.2)
    ax_a.set_xlim(-0.55, 4.55)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(xl, fontsize=6.7)
    ax_a.get_xticklabels()[0].set_fontweight("bold")
    ax_a.set_ylim(0, 0.60)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax_a.set_ylabel("Planning influence")

    # Panel b: Top-two rank frequency selected-K vs fixed K=5
    for topo, dx, col in [("fixed_k5", -w / 2, GREY_FILL), ("selected_k", +w / 2, PLUM)]:
        vals = [pb[(pb["topology"] == topo) & (pb["model_key"] == mk)]["estimate"].iloc[0] * 100.0 for mk in rows]
        ax_b.bar(x + dx, vals, width=w * 0.90, color=col, edgecolor="none", zorder=2)
    ax_b.set_xlim(-0.55, 4.55)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(xl, fontsize=6.7)
    ax_b.get_xticklabels()[0].set_fontweight("bold")
    ax_b.set_ylim(0, 82)
    ax_b.set_yticks([0, 25, 50, 75])
    ax_b.set_yticklabels(["0%", "25%", "50%", "75%"])
    ax_b.set_ylabel("Ranks 1–2 frequency")

    # Panel c (c1 Signal strength + c2 Decision sensitivity — E = A x G decomposition!)
    eq_d = ds[ds["scope"] == "equal_model"]
    strats = ["mfr", "mbr"]
    xc = np.array([0, 1])
    wc = 0.34
    for ax_sub, met, ylbl, ylim_s, yticks_s in [
        (ax_c1, "advice_strength", "Signal strength", (0, 0.32), [0.0, 0.1, 0.2, 0.3]),
        (ax_c2, "advice_weighted_gain", "Sensitivity", (0, 7.6), [0, 2, 4, 6]),
    ]:
        for cond, dx, col, lbl in [("nocot", -wc / 2, GREY_FILL, "No-CoT"), ("cot", +wc / 2, None, "CoT")]:
            for xi, cid in enumerate(strats):
                r = eq_d[(eq_d["controller_id"] == cid) & (eq_d["metric"] == met) & (eq_d["condition"] == cond)].iloc[0]
                c_bar = col if col is not None else STRAT_COLORS[cid]
                ax_sub.bar(xi + dx, r["estimate"], width=wc * 0.90, color=c_bar, edgecolor="none", zorder=2)
                ax_sub.errorbar(xi + dx, r["estimate"], yerr=[[r["estimate"] - r["ci_lower"]], [r["ci_upper"] - r["estimate"]]],
                                fmt="none", ecolor=INK, elinewidth=0.8, capsize=0, zorder=3)
        ax_sub.set_xlim(-0.55, 1.55)
        ax_sub.set_xticks(xc)
        ax_sub.set_xticklabels(["Rec.\noutc.", "Plan"], fontsize=6.4)
        ax_sub.get_xticklabels()[1].set_color(PLUM)
        ax_sub.get_xticklabels()[1].set_fontweight("bold")
        ax_sub.set_ylim(*ylim_s)
        ax_sub.set_yticks(yticks_s)
        ax_sub.set_ylabel(ylbl, fontsize=7.2)

    save_all(fig, "ExtendedDataFigure2")


def render_ed3() -> None:
    df = pd.read_csv(ED_DIR / "ed3_representation_reorganization_v1/panel_controller_decoding.csv")
    fig = plt.figure(figsize=(7.20, 2.95))

    targets = [
        ("advice_mbr", "Planning"),
        ("advice_mfr", "Recent-outcome"),
        ("advice_mbc", "State history"),
        ("advice_mfc", "Action repetition"),
    ]
    w_p, gap_p, x0_p = 0.200, 0.032, 0.080
    axes = [fig.add_axes([x0_p + i * (w_p + gap_p), 0.200, w_p, 0.565]) for i in range(4)]

    ckpts = ["nocot_assistant", "cot_assistant", "cot_think_end"]
    x_ck = np.arange(3)

    for i, (t_key, t_title) in enumerate(targets):
        ax = axes[i]
        panel_letter(fig, x0_p + i * (w_p + gap_p) - 0.030, 0.875, chr(ord("a") + i))
        ax.axhline(0.0, color="#D8DCE2", lw=0.7, ls=":", zorder=1)

        # Individual models (thin subtle lines)
        for mk in MODEL_ORDER:
            sub = df[(df["target"] == t_key) & (df["model_key"] == mk)]
            ys = [sub[sub["checkpoint_key"] == ck]["estimate"].iloc[0] * 100.0 for ck in ckpts]
            ax.plot(x_ck, ys, color=MODEL_COLORS[mk], lw=1.1, alpha=0.65, marker=MODEL_MARKERS[mk], ms=3.4, zorder=2, label=MODEL_COMPACT[mk] if i == 0 else None)

        # Bold equal-model mean
        sub_m = df[(df["target"] == t_key) & (df["model_key"] == "equal_model_mean")]
        ym = [sub_m[sub_m["checkpoint_key"] == ck]["estimate"].iloc[0] * 100.0 for ck in ckpts]
        ylo = [ym[j] - sub_m[sub_m["checkpoint_key"] == ck]["ci_low"].iloc[0] * 100.0 for j, ck in enumerate(ckpts)]
        yhi = [sub_m[sub_m["checkpoint_key"] == ck]["ci_high"].iloc[0] * 100.0 - ym[j] for j, ck in enumerate(ckpts)]
        ax.errorbar(x_ck, ym, yerr=[ylo, yhi], fmt="-o", color=INK, mfc=INK, mec="white", lw=2.0, ms=4.6, elinewidth=1.0, capsize=0, zorder=4, label="Overall" if i == 0 else None)

        ax.set_title(t_title, fontsize=7.2, color=INK, pad=6)
        ax.set_xlim(-0.3, 2.3)
        ax.set_xticks(x_ck)
        ax.set_xticklabels(["No-\nCoT", "Pre-\nCoT", "Post-\nCoT"], fontsize=6.4)
        ax.set_ylim(-5, 102)
        ax.set_yticks([0, 25, 50, 75, 100])
        if i == 0:
            ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
            ax.set_ylabel("Decodable variance")
        else:
            ax.set_yticklabels([])

    fig.legend(loc="upper center", bbox_to_anchor=(0.54, 0.995), ncol=5, handlelength=1.1, columnspacing=0.9, fontsize=6.4)
    save_all(fig, "ExtendedDataFigure3")


def render_ed4() -> None:
    d = ED_DIR / "ed4_trial_alignment_v1"
    pa = pd.read_csv(d / "panel_a_checkpoint_alignment.csv")
    pb = pd.read_csv(d / "panel_b_reasoning_alignment.csv")
    pc = pd.read_csv(FIG5_DIR / "panel_c_representation_behavior.csv")

    fig = plt.figure(figsize=(7.20, 2.95))
    ax_a = fig.add_axes([0.075, 0.215, 0.240, 0.620])
    ax_b = fig.add_axes([0.395, 0.215, 0.245, 0.620])
    ax_c = fig.add_axes([0.725, 0.215, 0.255, 0.620])

    panel_letter(fig, 0.010, 0.945, "a")
    panel_letter(fig, 0.330, 0.945, "b")
    panel_letter(fig, 0.660, 0.945, "c")

    # Panel a: Equal-model checkpoint alignment (aligned vs circular-shifted control)
    eq_a = pa[pa["model_key"] == "equal_model_mean"]
    ckpts = ["nocot_assistant", "cot_assistant", "cot_think_end"]
    x_a = np.arange(3)
    w = 0.35
    ax_a.axhline(0.0, color=INK, lw=0.75, ls="--", zorder=1)
    for al, dx, col, lbl in [("none", -w / 2, PLUM, "Aligned"), ("circular_shift_residual", +w / 2, GREY_FILL, "Shifted ctrl")]:
        vals, lo, hi = [], [], []
        for ck in ckpts:
            r = eq_a[(eq_a["checkpoint_key"] == ck) & (eq_a["alignment"] == al)].iloc[0]
            v = r["estimate"] * 100.0
            vals.append(v)
            lo.append(v - r["ci_low"] * 100.0)
            hi.append(r["ci_high"] * 100.0 - v)
        ax_a.bar(x_a + dx, vals, width=w * 0.90, color=col, edgecolor="none", label=lbl, zorder=2)
        ax_a.errorbar(x_a + dx, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.85, capsize=0, zorder=3)

    ax_a.legend(loc="upper left", bbox_to_anchor=(0.0, 1.15), ncol=2, handlelength=0.85, columnspacing=0.6, fontsize=6.2)
    ax_a.set_xlim(-0.55, 2.55)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(["No-CoT", "Pre-CoT", "Post-CoT"], fontsize=6.7)
    ax_a.set_ylim(-2.5, 6.2)
    ax_a.set_yticks([-2, 0, 2, 4, 6])
    ax_a.set_yticklabels(["-2%", "0%", "2%", "4%", "6%"])
    ax_a.set_ylabel("Planning info")

    # Panel b: CoT reasoning increment per model (aligned vs circular-shifted control)
    rows = ["equal_model_mean"] + MODEL_ORDER
    xl = ["All", "Q3", "G4", "GLM", "Q3.5"]
    x_b = np.arange(5)
    ax_b.axhline(0.0, color=INK, lw=0.75, ls="--", zorder=1)
    for al, dx, col in [("none", -w / 2, PLUM), ("circular_shift_residual", +w / 2, GREY_FILL)]:
        vals, lo, hi = [], [], []
        for mk in rows:
            r = pb[(pb["model_key"] == mk) & (pb["alignment"] == al)].iloc[0]
            v = r["estimate"] * 100.0
            vals.append(v)
            lo.append(v - r["ci_low"] * 100.0)
            hi.append(r["ci_high"] * 100.0 - v)
        ax_b.bar(x_b + dx, vals, width=w * 0.90, color=col, edgecolor="none", zorder=2)
        ax_b.errorbar(x_b + dx, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.85, capsize=0, zorder=3)

    ax_b.set_xlim(-0.55, 4.55)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(xl, fontsize=6.7)
    ax_b.get_xticklabels()[0].set_fontweight("bold")
    ax_b.set_ylim(-1.2, 11.2)
    ax_b.set_yticks([0, 4, 8])
    ax_b.set_yticklabels(["0%", "4%", "8%"])
    ax_b.set_ylabel("CoT increment")

    # Panel c: Continuity check — Internal planning info (%) vs Held-out ΔCVLL (nats per 100 trials)
    ax_c.axhline(0.0, color="#D8DCE2", lw=0.7, ls=":", zorder=1)
    ax_c.axvline(0.0, color="#D8DCE2", lw=0.7, ls=":", zorder=1)
    lbl_pos = {
        "gemma4_12b": (0.20, 8.60, "left", "center"),
        "qwen3_14b": (-0.24, 1.35, "left", "bottom"),
        "glm47_flash": (0.18, 0.65, "left", "bottom"),
        "qwen35_35b_a3b": (0.84, 3.25, "center", "bottom"),
    }
    for mk in MODEL_ORDER:
        r = pc[pc["model_key"] == mk].iloc[0]
        x = r["behavior_nats_per_100_trials"]
        x_lo, x_hi = r["behavior_ci_low_nats_per_100_trials"], r["behavior_ci_high_nats_per_100_trials"]
        y = r["estimate_percent_target_variance"]
        y_lo, y_hi = r["ci_low_percent_target_variance"], r["ci_high_percent_target_variance"]
        col = MODEL_COLORS[mk]
        ax_c.errorbar(x, y, xerr=[[x - x_lo], [x_hi - x]], yerr=[[y - y_lo], [y_hi - y]],
                      fmt=MODEL_MARKERS[mk], color=col, mfc=col, mec="white", mew=0.75,
                      ms=5.8, elinewidth=1.0, capsize=0, zorder=4)
        lx, ly, ha, va = lbl_pos[mk]
        ax_c.text(lx, ly, MODEL_COMPACT[mk], ha=ha, va=va, fontsize=6.2, fontweight="bold", color=col)

    ax_c.set_xlim(-0.28, 1.18)
    ax_c.set_xticks([0.0, 0.4, 0.8])
    ax_c.set_xlabel("Held-out ΔCVLL (nats / 100)")
    ax_c.set_ylim(-1.2, 11.2)
    ax_c.set_yticks([0, 4, 8])
    ax_c.set_yticklabels(["0%", "4%", "8%"])
    ax_c.set_ylabel("Added planning info")

    save_all(fig, "ExtendedDataFigure4")


def main() -> None:
    apply_v6_style()
    render_ed1()
    render_ed2()
    render_ed3()
    render_ed4()


if __name__ == "__main__":
    main()
