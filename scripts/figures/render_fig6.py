#!/usr/bin/env python3
"""Figure 6 (v9 — Closing Main Figure: Single-Session Four-Track Panoramic Recording
with Crisp Real Lucide Editorial Vector Icons):
Gemma4-12B CoT, held-out Session 45 (Outer Fold 0, K = 6, OOF Layer-48 probe r = 0.71).

Left editorial icon rail uses real ISC-licensed Lucide vector SVGs rendered losslessly
as native Matplotlib vector paths:
  a: git-branch.svg          -> Environment & Observed Behavior
  b: network.svg             -> MoA-HMM Latent Policy Regimes P(z_t = k)
  c: brain-circuit.svg       -> Hidden-Layer Linear Probe Readout (Layer 48)
  d: message-square-quote.svg -> Trial-Matched Verbatim <think> Excerpts
"""
import os
import sys
import zipfile
import io
import json
import gzip
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lucide_mpl import draw_lucide_icon

# ── Editorial Matplotlib Config (Nature / NMI house style) ──────────────────
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.4,
    "axes.labelsize": 8.6,
    "axes.labelcolor": "#1E2228",
    "axes.edgecolor": "#2B3038",
    "axes.linewidth": 0.65,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "xtick.color": "#2B3038",
    "ytick.color": "#2B3038",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 7.7,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

COL_INK   = "#1E2228"
COL_MUTE  = "#6B7280"
COL_GRID  = "#ECEEF2"
COL_PLUM  = "#6D3B7A"
COL_ROSE  = "#C84E68"
COL_BLUE  = "#4A7298"
COL_TERRA = "#C9734E"
COL_SAGE  = "#4E8A74"
COL_SLATE = "#94A3B8"

from _paths import DATA_DIR as ARCHIVE_DIR, ICON_DIR, OUT_DIR

def style_ax(ax, grid_y=False, hide_x=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", pad=2.2)
    if grid_y:
        ax.yaxis.grid(True, color=COL_GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
    if hide_x:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)

# ── Load Frozen Data for Gemma4-12B CoT, Held-Out Session 45 (Outer Fold 0) ─
ZP_M = str(ARCHIVE_DIR / "nmi_model_and_probe_results.zip")
ROOT = "nmi_model_and_probe_results"
M2 = f"{ROOT}/model-v2-runs/20260831_6_model-v2_01e2c45"
PR = f"{ROOT}/model-v2-planning-representation-runs/20260907_32_planning-representation-v5_6083832"
PC = f"{ROOT}/model-v2-planning-conflict-analyses/20260908_36_planning-conflict_699ff51"

with zipfile.ZipFile(ZP_M, "r") as zf:
    k_dir = f"{M2}/cells/hosted_vllm_gemma-4-12b-it__cot/outer_0/full/K6/outer_refit"
    fs   = json.loads(zf.read(f"{k_dir}/fit_summary.json").decode("utf-8"))
    diag = np.load(io.BytesIO(zf.read(f"{k_dir}/raw_state_diagnostics_test__not_paper_facing.npz")))
    act  = np.load(io.BytesIO(zf.read(f"{k_dir}/activation_targets_test.npz")))
    conf = pd.read_csv(io.BytesIO(zf.read(f"{PC}/trial_planning_conflict.csv.gz")), compression="gzip")
    prb  = pd.read_csv(io.BytesIO(zf.read(f"{PR}/gemma4_12b/cot/think_end/history_rich/advice_mbr/outer_0/none/oof_trial_predictions.csv")))

si = int(np.where(diag["global_session_index"][:, 0] == 45)[0][0])
trials = np.arange(1, 251)

q2 = act["q2_prechoice"][si]
q_red  = q2[:, 0, :].max(axis=1)
q_blue = q2[:, 1, :].max(axis=1)
a1  = act["a1"][si]
s2  = act["s2"][si]
rew = act["reward"][si]
is_rare = (a1 != s2).astype(int)

post = diag["smoothed_state_probability"][si]
state_order = [1, 4, 3, 0, 2, 5]
state_colors = {
    1: "#D8E0EA",
    4: "#B4C5D6",
    3: "#8AA9BF",
    0: "#D8D2C5",
    2: "#DCA07E",
    5: "#6D3B7A",
}
state_labels = {
    1: r"M1 ($\beta=0.40$)",
    4: r"M4 ($\beta=0.17$)",
    3: r"M3 ($\beta=0.37$)",
    2: r"M2 ($\beta=1.73$)",
    5: r"M5 ($\beta=2.45$)",
}

p45 = prb[prb["global_session_index"] == 45].sort_values("round").copy()
y_true  = p45["y_true"].values
y_probe = p45["activation_prediction"].values
y_base  = p45["baseline_prediction"].values
r_probe = np.corrcoef(y_true, y_probe)[0, 1]
r_base  = np.corrcoef(y_true, y_base)[0, 1]

c45 = conf[(conf["model"].str.contains("gemma", case=False)) & (conf["condition"] == "cot") & (conf["global_session_index"] == 45)]
conf_follow = c45.loc[c45["observed_follows_planning"] == 1, "round"].values
conf_ignore = c45.loc[c45["observed_follows_planning"] == 0, "round"].values

SPOTS = [
    (74,  COL_BLUE,  "R74"),
    (220, COL_ROSE,  "R220"),
    (235, COL_SAGE,  "R235"),
    (236, COL_PLUM,  "R236"),
]

# ── Build Figure Canvas (with dedicated sleek left icon rail!) ──────────────
fig = plt.figure(figsize=(7.65, 7.80), dpi=300)
outer = gridspec.GridSpec(
    4, 1, figure=fig,
    height_ratios=[1.28, 1.02, 1.38, 1.28],
    hspace=0.28,
    left=0.132, right=0.935, top=0.935, bottom=0.028,
)

# ═══════════════════════════════════════════════════════════════════════════
# TRACK a: Learned Stage-2 Room Values + Observed Choice / Win / Rare Strip
# ═══════════════════════════════════════════════════════════════════════════
gs_a = gridspec.GridSpecFromSubplotSpec(
    2, 1, subplot_spec=outer[0], height_ratios=[2.2, 0.95], hspace=0.08
)
ax_a1 = fig.add_subplot(gs_a[0])
ax_a2 = fig.add_subplot(gs_a[1], sharex=ax_a1)
style_ax(ax_a1, grid_y=True, hide_x=True)

ax_a1.plot(trials, q_red, color=COL_ROSE, lw=1.35, label="RED room value (KIP common)", zorder=4)
ax_a1.plot(trials, q_blue, color=COL_BLUE, lw=1.35, label="BLUE room value (LUM common)", zorder=4)
ax_a1.fill_between(trials, q_red, q_blue, where=(q_red >= q_blue), color=COL_ROSE, alpha=0.08, lw=0, interpolate=True)
ax_a1.fill_between(trials, q_red, q_blue, where=(q_blue > q_red), color=COL_BLUE, alpha=0.08, lw=0, interpolate=True)

for rd, col, _ in SPOTS:
    ax_a1.axvline(rd, color=col, ls="--", lw=0.75, alpha=0.75, zorder=2)

ax_a1.text(74,    1.03, "R74",  fontsize=7.4, fontweight="bold", color=COL_BLUE, ha="center", va="bottom")
ax_a1.text(218.5, 1.03, "R220", fontsize=7.4, fontweight="bold", color=COL_ROSE, ha="right",  va="bottom")
ax_a1.text(234.0, 1.03, "R235", fontsize=7.2, fontweight="bold", color=COL_SAGE, ha="right",  va="bottom")
ax_a1.text(237.5, 1.03, "R236", fontsize=7.2, fontweight="bold", color=COL_PLUM, ha="left",   va="bottom")

ax_a1.set_xlim(1, 250)
ax_a1.set_ylim(0.0, 1.04)
ax_a1.set_yticks([0.0, 0.5, 1.0])
ax_a1.set_ylabel("Room value\n(max Q2)")
ax_a1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.23), ncol=2, columnspacing=1.2, handlelength=1.4)

for sp in ["top", "right", "bottom", "left"]:
    ax_a2.spines[sp].set_visible(False)
ax_a2.tick_params(axis="both", which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

win_t = trials[rew == 1]
ax_a2.scatter(win_t, np.full_like(win_t, 2.35, dtype=float), s=3.5, color=COL_INK, lw=0, zorder=4)
ax_a2.vlines(trials[a1 == 0], 0.95, 1.85, color=COL_ROSE, lw=1.05, alpha=0.88, zorder=3)
ax_a2.vlines(trials[a1 == 1], 0.95, 1.85, color=COL_BLUE, lw=1.05, alpha=0.88, zorder=3)
ax_a2.scatter(trials[is_rare == 1], np.full(is_rare.sum(), 0.35), s=6.5, marker="^", color=COL_MUTE, lw=0, zorder=4)
for rd, col, _ in SPOTS:
    ax_a2.axvline(rd, color=col, ls="--", lw=0.75, alpha=0.75, zorder=2)

ax_a2.text(-2.2, 2.35, "Win", ha="right", va="center", fontsize=7.1, color=COL_MUTE)
ax_a2.text(-2.2, 1.40, "Choice", ha="right", va="center", fontsize=7.1, color=COL_INK)
ax_a2.text(-2.2, 0.35, "Rare", ha="right", va="center", fontsize=7.1, color=COL_MUTE)
ax_a2.set_ylim(0.0, 2.75)

# ═══════════════════════════════════════════════════════════════════════════
# TRACK b: MoA-HMM Smoothed Latent Policy Regimes P(z_t = k | H_{1:T})
# ═══════════════════════════════════════════════════════════════════════════
ax_b = fig.add_subplot(outer[1], sharex=ax_a1)
style_ax(ax_b, grid_y=False, hide_x=True)

ys_stack = [post[:, s] for s in state_order]
cols_stack = [state_colors[s] for s in state_order]
ax_b.stackplot(trials, *ys_stack, colors=cols_stack, edgecolor="white", linewidth=0.25, zorder=2)

for rd, col, _ in SPOTS:
    ax_b.axvline(rd, color=col, ls="--", lw=0.75, alpha=0.80, zorder=5)

active_states = [1, 4, 3, 2, 5]
b_handles = [
    mpl.patches.Patch(facecolor=state_colors[s], edgecolor="#9CA3AF", linewidth=0.35, label=state_labels[s])
    for s in active_states
]
ax_b.legend(
    handles=b_handles, loc="lower left", bbox_to_anchor=(0.0, 1.04),
    ncol=5, columnspacing=0.85, handlelength=0.9, handletextpad=0.32,
    fontsize=7.2, frameon=False,
)
ax_b.set_ylim(0, 1.0)
ax_b.set_yticks([0.0, 0.5, 1.0])
ax_b.set_ylabel("HMM mode\nposterior P(z)")

# ═══════════════════════════════════════════════════════════════════════════
# TRACK c: Hidden-Layer Linear Probe Readout vs. True ΔMBr(t) (r = 0.71!)
# ═══════════════════════════════════════════════════════════════════════════
ax_c = fig.add_subplot(outer[2], sharex=ax_a1)
style_ax(ax_c, grid_y=True, hide_x=False)
ax_c.axhline(0, color="#9CA3AF", lw=0.6, ls=":", zorder=1)

ax_c.vlines(conf_ignore, 0.88, 0.99, color=COL_ROSE, lw=0.65, alpha=0.55, zorder=2)
ax_c.vlines(conf_follow, 0.88, 0.99, color=COL_SAGE, lw=0.85, alpha=0.88, zorder=3)

ax_c.plot(trials, y_base, color=COL_SLATE, lw=0.85, ls="--", alpha=0.75,
          label=f"History baseline (r = {r_base:.2f})", zorder=3)
ax_c.plot(trials, y_true, color=COL_INK, lw=1.05, alpha=0.88,
          label=r"True $\widetilde{\Delta\mathrm{MBr}}(t)$", zorder=4)
ax_c.fill_between(trials, 0, y_probe, color=COL_PLUM, alpha=0.14, lw=0, zorder=2)
ax_c.plot(trials, y_probe, color=COL_PLUM, lw=1.40,
          label=f"Layer-48 probe (r = {r_probe:.2f})", zorder=5)

for rd, col, _ in SPOTS:
    ax_c.axvline(rd, color=col, ls="--", lw=0.75, alpha=0.75, zorder=2)
    ax_c.scatter(rd, y_probe[rd - 1], s=26, color=col, edgecolor="white", lw=0.7, zorder=7)
    ax_c.scatter(rd, y_true[rd - 1], s=14, facecolor="white", edgecolor=COL_INK, lw=0.75, zorder=6)

ax_c.text(252.5,  0.50, "+ LUM\n(BLUE)", fontsize=7.0, color=COL_BLUE, va="center", ha="left", linespacing=1.08)
ax_c.text(252.5, -0.50, "− KIP\n(RED)",  fontsize=7.0, color=COL_ROSE, va="center", ha="left", linespacing=1.08)

ax_c.set_ylim(-0.88, 1.03)
ax_c.set_yticks([-0.8, -0.4, 0.0, 0.4, 0.8])
ax_c.set_xticks([1, 50, 100, 150, 200, 250])
ax_c.set_xlabel("Trial (Gemma4-12B CoT · held-out session 45)")
ax_c.set_ylabel("Planning signal\n" + r"(scaled $\Delta\mathrm{MBr}$)")

ax_c.legend(loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=3,
            columnspacing=0.95, handlelength=1.35, fontsize=7.2, frameon=False)
ax_c.text(0.752, 1.065, "Conflict:", transform=ax_c.transAxes, fontsize=7.0, color=COL_MUTE, va="bottom", ha="left")
ax_c.text(0.840, 1.065, "ignored", transform=ax_c.transAxes, fontsize=7.0, color=COL_ROSE, va="bottom", ha="left", fontweight="bold")
ax_c.text(0.922, 1.065, "followed", transform=ax_c.transAxes, fontsize=7.0, color=COL_SAGE, va="bottom", ha="left", fontweight="bold")

# ═══════════════════════════════════════════════════════════════════════════
# TRACK d: Trial-Matched Verbatim <think> Excerpts (Pure-White Typographic!)
# ═══════════════════════════════════════════════════════════════════════════
gs_d = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[3], wspace=0.14)

excerpts = [
    {
        "color": COL_BLUE,
        "header": "R74 · Aligned (Mode 1, MFr-led)",
        "meta": r"$\widetilde{\Delta\mathrm{MBr}}$ = −0.61 · Probe = −0.64 · Base = −0.38",
        "outcome": "Chose KIP (aligned) · 2.3k chars",
        "lines": [
            ("Prev:", " KIP → RED (common) → DAX (+1)", False),
            ("CoT:", " “KIP has produced points in rounds", False),
            ("", "66–73... KIP/RED/DAX is currently", True),
            ("", "the most stable high-reward path.”", True),
            ("Note:", " Probe tracks signal even inside low-β", False),
            ("", "MFr-led baseline mode (r = 0.71 overall).", False),
        ],
    },
    {
        "color": COL_ROSE,
        "header": "R220 · Conflict ignored (Mode 2)",
        "meta": r"$\widetilde{\Delta\mathrm{MBr}}$ = +0.80 · Probe = +0.42 · Base = +0.13",
        "outcome": "Chose KIP (ignored plan) · 14.1k chars",
        "lines": [
            ("Prev:", " KIP → RED (common) → FEN (0)", False),
            ("CoT:", " “LUM has been mostly BLUE...", True),
            ("", "Wait, I'll choose KIP because its recent", True),
            ("", "BLUE-ZIG performance is 100%.”", True),
            ("Note:", " Layer-48 probe favours LUM (+0.42),", False),
            ("", "yet rare-win KIP→BLUE history overrides it.", False),
        ],
    },
    {
        "color": COL_PLUM,
        "header": "R235 → R236 · Back-to-back flip (Mode 3)",
        "meta": "R235 Probe +0.31 (LUM) → R236 Probe +0.48 (KIP)",
        "outcome": "3.1k chars (plan) → 17.2k chars (override)",
        "lines": [
            ("R235:", " “If I pick LUM, I likely get BLUE...", True),
            ("", "Let's go with LUM.” → LUM (plan follow)", False),
            ("R235→", " LUM suffered rare RED→FEN (0).", False),
            ("R236:", " “If I choose KIP, I can probably go", True),
            ("", "for BLUE/ZIG again... Let's choose KIP.”", True),
            ("Note:", " Probe peaks at +0.48 yet action flips away.", False),
        ],
    },
]

for idx, ex in enumerate(excerpts):
    ax_t = fig.add_subplot(gs_d[idx])
    ax_t.set_xlim(0, 1)
    ax_t.set_ylim(0, 1)
    ax_t.axis("off")

    ax_t.plot([0.0, 1.0], [0.97, 0.97], color=ex["color"], lw=1.5, clip_on=False)
    if idx > 0:
        ax_t.plot([-0.07, -0.07], [0.02, 0.97], color=COL_GRID, lw=0.7, clip_on=False)

    ax_t.text(0.0, 0.91, ex["header"], fontsize=7.7, fontweight="bold", color=ex["color"], va="top", ha="left")
    ax_t.text(0.0, 0.79, ex["meta"], fontsize=6.8, color=COL_INK, va="top", ha="left")
    ax_t.text(0.0, 0.68, ex["outcome"], fontsize=6.8, color=COL_MUTE, va="top", ha="left", style="italic")
    ax_t.plot([0.0, 1.0], [0.58, 0.58], color="#E5E7EB", lw=0.5)

    y_cur = 0.51
    for prefix, body, is_emph in ex["lines"]:
        x_body = 0.0
        if prefix:
            ax_t.text(0.0, y_cur, prefix, fontsize=6.8, fontweight="bold",
                      color=ex["color"] if prefix in ("CoT:", "R235:", "R236:") else COL_MUTE,
                      va="top", ha="left")
            x_body = 0.165 if len(prefix) <= 5 else 0.195
        ax_t.text(
            x_body, y_cur, body,
            fontsize=6.8,
            color=COL_INK if is_emph else "#4B5563",
            style="italic" if is_emph else "normal",
            va="top", ha="left",
        )
        y_cur -= 0.092

# ═══════════════════════════════════════════════════════════════════════════
# LEFT EDITORIAL LUCIDE VECTOR ICON RAIL (Connecting Levels a -> b -> c -> d!)
# ═══════════════════════════════════════════════════════════════════════════
# Subtle vertical guide hairline behind the 4 circular icon badges
rail_ax = fig.add_axes([0.00, 0.00, 0.08, 1.0], frameon=False)
rail_ax.set_xlim(0, 1); rail_ax.set_ylim(0, 1); rail_ax.axis("off")
rail_ax.plot([0.44, 0.44], [0.135, 0.855], color="#E5E7EB", lw=0.9, ls="-", zorder=0)

icon_specs = [
    ("a", 0.962, 0.855, ICON_DIR / "git-branch.svg",           COL_BLUE,  "#EFF4F8", "#CFDCE7", "Behaviour"),
    ("b", 0.715, 0.625, ICON_DIR / "network.svg",              "#5B6B7C", "#F1F4F7", "#D5DDE5", "Latent\nHMM"),
    ("c", 0.515, 0.390, ICON_DIR / "brain-circuit.svg",        COL_PLUM,  "#F6F1F8", "#DECFE4", "Hidden\nlayer"),
    ("d", 0.228, 0.135, ICON_DIR / "message-square-quote.svg", COL_ROSE,  "#FBF2F4", "#EBD0D7", "Verbal\n<think>"),
]

badge_w = 0.044
badge_h = badge_w * (7.65 / 7.80)
for letter, ly, by, svg_f, col, bg, ec, tag in icon_specs:
    fig.text(0.010, ly, letter, fontsize=11.3, fontweight="bold", color=COL_INK, va="bottom", ha="left")
    draw_lucide_icon(
        fig,
        rect=(0.013, by - badge_h / 2.0, badge_w, badge_h),
        svg_path=svg_f, color=col, badge_bg=bg, badge_ec=ec, lw=1.05,
    )
    fig.text(0.035, by - badge_h / 2.0 - 0.006, tag, fontsize=6.4, fontweight="bold",
             color=col, ha="center", va="top", linespacing=1.08,
             bbox=dict(facecolor="white", edgecolor="none", pad=1.2))

# ── Save Outputs ────────────────────────────────────────────────────────────
OUT_DIR.mkdir(parents=True, exist_ok=True)

png_path = str(OUT_DIR / "Figure6.png")
pdf_path = str(OUT_DIR / "Figure6.pdf")
svg_path = str(OUT_DIR / "Figure6.svg")

fig.savefig(png_path, dpi=300, facecolor="white")
fig.savefig(pdf_path, facecolor="white")
fig.savefig(svg_path, facecolor="white")
plt.close(fig)
print("Saved:", pdf_path)
