"""Figure 1 (v8 — Nature Editorial Edition):
- Panel a: Crisp two-step decision task schematic with tactile +1 / 0 outcome tokens.
- Panel b: Zero-box, hairline-separated 2x2 iconic strategy pathway diagrams (zero overlap!).
- Panel c: Non-stationary Stage-2 reward drifts (frozen CSV).
- Panel d: 4-model CoT vs No-CoT reward-rate learning trajectories (frozen CSV).
- Panel e: Clean typographic prompt-to-response protocol + study scale strip (no clunky PPT cards).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_v6 import (
    apply_v6_style,
    panel_letter,
    PLUM,
    PLUM_LIGHT,
    PLUM_PALE,
    ROSE,
    ROSE_PALE,
    SLATE,
    SLATE_PALE,
    SAND,
    GREY_FILL,
    GREY_MID,
    INK,
    INK_MID,
    MODEL_ORDER,
    MODEL_RAW_TO_KEY,
    MODEL_SHORT,
    MODEL_COLORS,
)

ROSE_LIGHT = "#E69AA8"

from _paths import OUT_DIR, REPO_ROOT as ROOT, SOURCE_DATA_DIR
DATA_DIR = SOURCE_DATA_DIR / "nmi_figures/fig1_reward_displays"
OUT_PDF = OUT_DIR / "Figure1.pdf"
OUT_SVG = OUT_DIR / "Figure1.svg"
OUT_PNG = OUT_DIR / "Figure1.png"


def rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str = "none",
    lw: float = 0.85,
    r: float = 0.14,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    ax.add_patch(
        patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
    )


def draw_clean_pathway_cell(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    mode: str,
    accent: str,
    title: str,
    subtitle: str,
) -> None:
    """Draw a borderless, ultra-clean iconic mini-pathway with ZERO overlapping elements."""
    # Colored dot + bold title at top-left of cell
    ax.add_patch(patches.Circle((x0 + 0.16, y0 + h - 0.24), radius=0.09, facecolor=accent, edgecolor="none", zorder=5))
    ax.text(x0 + 0.34, y0 + h - 0.24, title, ha="left", va="center", fontsize=6.9, fontweight="bold", color=INK, zorder=5)

    # Spacious 3-tier node geometry on left-center of cell (generous vertical gaps!)
    kx = x0 + 1.55
    ky = y0 + h - (0.98 if mode == "mfc" else 0.78)
    lx, ly = x0 + 3.65, ky
    ax_s, ay_s = x0 + 1.55, y0 + 1.30
    bx_s, by_s = x0 + 3.65, y0 + 1.30
    rx, ry = x0 + 1.55, y0 + 0.42

    muted_fc = "#F5F6F8"
    muted_ec = "#D4D8DF"
    muted_tx = "#A3ABB7"

    # Faint reference stems (drawn ONLY where no active arrow overlaps)
    if mode not in ("mbr", "mbc"):
        ax.plot([kx, ax_s], [ky - 0.21, ay_s + 0.21], color=muted_ec, lw=0.75, zorder=2)
    ax.plot([lx, bx_s], [ly - 0.21, by_s + 0.21], color=muted_ec, lw=0.75, zorder=2)

    # KIP pill (chosen action)
    rbox(ax, kx - 0.52, ky - 0.20, 1.04, 0.40, accent, "none", lw=0, r=0.09, zorder=4)
    ax.text(kx, ky, "KIP", ha="center", va="center", fontsize=6.1, fontweight="bold", color="white", zorder=5)

    # LUM pill (unselected reference)
    rbox(ax, lx - 0.50, ly - 0.20, 1.00, 0.40, muted_fc, muted_ec, lw=0.65, r=0.09, zorder=4)
    ax.text(lx, ly, "LUM", ha="center", va="center", fontsize=5.8, color=muted_tx, zorder=5)

    # State A box
    sa_lit = mode in ("mbr", "mbc")
    rbox(ax, ax_s - 0.62, ay_s - 0.20, 1.24, 0.40, "white" if sa_lit else muted_fc,
         accent if sa_lit else muted_ec, lw=1.15 if sa_lit else 0.65, r=0.09, zorder=4)
    ax.text(ax_s, ay_s, "State A", ha="center", va="center", fontsize=5.9,
            fontweight="bold" if sa_lit else "normal", color=accent if sa_lit else muted_tx, zorder=5)

    # State B box
    rbox(ax, bx_s - 0.60, by_s - 0.20, 1.20, 0.40, muted_fc, muted_ec, lw=0.65, r=0.09, zorder=4)
    ax.text(bx_s, by_s, "State B", ha="center", va="center", fontsize=5.7, color=muted_tx, zorder=5)

    # Reward +1 token
    rew_lit = mode in ("mbr", "mfr")
    ax.add_patch(patches.Circle((rx, ry), radius=0.20, facecolor=accent if rew_lit else muted_fc,
                                edgecolor=accent if rew_lit else muted_ec, lw=0.8, zorder=4))
    ax.text(rx, ry, "+1", ha="center", va="center", fontsize=5.6, fontweight="bold",
            color="white" if rew_lit else muted_tx, zorder=5)

    # ACTIVE CAUSAL ARROWS (guaranteed wide open whitespace — ZERO overlap!)
    if mode == "mbr":
        # KIP -> State A (down) & +1 -> State A (up)
        ax.annotate("", xy=(ax_s, ay_s + 0.22), xytext=(kx, ky - 0.22),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.17", color=accent, lw=1.65), zorder=5)
        ax.annotate("", xy=(ax_s, ay_s - 0.22), xytext=(rx, ry + 0.22),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.17", color=accent, lw=1.55), zorder=5)
        ax.text(kx + 0.22, 0.5 * (ky + ay_s), "70%", ha="left", va="center", fontsize=5.8, fontweight="bold", color=accent, zorder=5)
    elif mode == "mfr":
        # Wide graceful left-hand arc completely outside State A!
        ax.annotate("", xy=(kx - 0.56, ky - 0.02), xytext=(rx - 0.22, ry + 0.02),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.36,head_width=0.18", color=accent, lw=1.7,
                                    connectionstyle="arc3,rad=-0.52"), zorder=6)
        ax.text(x0 + 0.05, ay_s, "bypass", ha="left", va="center", fontsize=5.4, style="italic", color=accent, zorder=6)
    elif mode == "mbc":
        # Upward arrow State A -> KIP
        ax.annotate("", xy=(kx, ky - 0.22), xytext=(ax_s, ay_s + 0.22),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.17", color=accent, lw=1.65), zorder=5)
        ax.text(kx + 0.22, 0.5 * (ky + ay_s), "visited", ha="left", va="center", fontsize=5.7, fontweight="bold", color=accent, zorder=5)
    elif mode == "mfc":
        # Clean top-left self-return arc arching gracefully ABOVE KIP (never squashed!)
        ax.annotate("", xy=(kx + 0.36, ky + 0.22), xytext=(kx - 0.36, ky + 0.22),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color=accent, lw=1.6,
                                    connectionstyle="arc3,rad=-0.78"), zorder=6)
        ax.text(kx + 0.62, ky + 0.36, "repeat", ha="left", va="center", fontsize=5.6, fontweight="bold", color=accent, zorder=6)

    # Crisp bottom tagline omitted? Keep ultra-short 2-3 word cue or clean blank?
    # Pure Nature minimalism: keep diagram self-explanatory with zero sentence clutter!


def main() -> None:
    apply_v6_style()

    sched = pd.read_csv(DATA_DIR / "reward_schedule.csv")
    rates = pd.read_csv(DATA_DIR / "reward_rate_by_model_condition_trial.csv")

    fig = plt.figure(figsize=(7.25, 6.10))

    ax_a = fig.add_axes([0.025, 0.560, 0.435, 0.375])
    ax_b = fig.add_axes([0.485, 0.555, 0.495, 0.385])

    ax_c = fig.add_axes([0.082, 0.252, 0.380, 0.208])
    w_d, h_d = 0.195, 0.084
    gx_d, gy_d = 0.042, 0.036
    axes_d = [
        fig.add_axes([0.545, 0.252 + h_d + gy_d, w_d, h_d]),
        fig.add_axes([0.545 + w_d + gx_d, 0.252 + h_d + gy_d, w_d, h_d]),
        fig.add_axes([0.545, 0.252, w_d, h_d]),
        fig.add_axes([0.545 + w_d + gx_d, 0.252, w_d, h_d]),
    ]

    ax_e = fig.add_axes([0.025, 0.025, 0.955, 0.140])

    panel_letter(fig, 0.010, 0.968, "a")
    panel_letter(fig, 0.470, 0.968, "b")
    panel_letter(fig, 0.010, 0.496, "c")
    panel_letter(fig, 0.470, 0.496, "d")
    panel_letter(fig, 0.010, 0.180, "e")

    # =========================================================================
    # PANEL A: Crisp Two-Step Decision World
    # =========================================================================
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 7.1)
    ax_a.axis("off")

    ax_a.text(0.25, 6.08, "Stage 1", fontsize=6.4, color=INK_MID, va="center")
    ax_a.text(0.25, 2.75, "Stage 2", fontsize=6.4, color=INK_MID, va="center")
    ax_a.text(0.25, 0.58, "Outcome", fontsize=6.4, color=INK_MID, va="center")

    rbox(ax_a, 2.05, 5.58, 2.25, 0.98, PLUM_PALE, PLUM, lw=1.3, r=0.14)
    ax_a.text(3.175, 6.07, "KIP", ha="center", va="center", fontsize=8.4, fontweight="bold", color=PLUM)

    rbox(ax_a, 6.30, 5.58, 2.25, 0.98, ROSE_PALE, ROSE, lw=1.3, r=0.14)
    ax_a.text(7.425, 6.07, "LUM", ha="center", va="center", fontsize=8.4, fontweight="bold", color=ROSE)

    ax_a.annotate("", xy=(3.175, 3.82), xytext=(3.175, 5.52),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=PLUM, lw=2.1))
    ax_a.annotate("", xy=(7.425, 3.82), xytext=(7.425, 5.52),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=ROSE, lw=2.1))
    ax_a.annotate("", xy=(7.02, 3.82), xytext=(3.60, 5.52),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.17", color=PLUM, lw=1.05, ls="--", alpha=0.65))
    ax_a.annotate("", xy=(3.58, 3.82), xytext=(7.00, 5.52),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.17", color=ROSE, lw=1.05, ls="--", alpha=0.65))

    ax_a.text(2.96, 4.74, "70%\ncommon", ha="right", va="center", fontsize=6.3, fontweight="bold", color=PLUM)
    ax_a.text(7.64, 4.74, "70%\ncommon", ha="left", va="center", fontsize=6.3, fontweight="bold", color=ROSE)
    ax_a.text(5.30, 4.94, "30% rare", ha="center", va="center", fontsize=6.1, color=INK_MID,
              bbox=dict(facecolor="white", edgecolor="none", pad=0.6))

    rbox(ax_a, 1.35, 1.88, 3.70, 1.88, "white", PLUM, lw=1.15, r=0.14)
    ax_a.text(3.20, 3.44, "State A (RED)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK)
    rbox(ax_a, 1.62, 2.12, 1.46, 0.86, PLUM, "none", lw=0, r=0.12)
    ax_a.text(2.35, 2.55, "DAX", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
    rbox(ax_a, 3.34, 2.12, 1.46, 0.86, PLUM_LIGHT, "none", lw=0, r=0.12)
    ax_a.text(4.07, 2.55, "FEN", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")

    rbox(ax_a, 5.55, 1.88, 3.70, 1.88, "white", ROSE, lw=1.15, r=0.14)
    ax_a.text(7.40, 3.44, "State B (BLUE)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK)
    rbox(ax_a, 5.82, 2.12, 1.46, 0.86, ROSE, "none", lw=0, r=0.12)
    ax_a.text(6.55, 2.55, "MOP", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
    rbox(ax_a, 7.54, 2.12, 1.46, 0.86, ROSE_LIGHT, "none", lw=0, r=0.12)
    ax_a.text(8.27, 2.55, "ZIG", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")

    for cx, col in [(2.35, PLUM), (4.07, PLUM_LIGHT), (6.55, ROSE), (8.27, ROSE_LIGHT)]:
        ax_a.plot([cx, cx - 0.34], [1.86, 0.90], color=SLATE, lw=0.85, zorder=2)
        ax_a.plot([cx, cx + 0.34], [1.86, 0.90], color=GREY_FILL, lw=0.85, ls="--", zorder=2)
        ax_a.add_patch(patches.Circle((cx - 0.34, 0.58), radius=0.28, facecolor=col, edgecolor="none", zorder=4))
        ax_a.text(cx - 0.34, 0.58, "+1", ha="center", va="center", fontsize=5.8, fontweight="bold", color="white", zorder=5)
        ax_a.add_patch(patches.Circle((cx + 0.34, 0.58), radius=0.28, facecolor="#F3F4F6", edgecolor=GREY_FILL, lw=0.8, zorder=4))
        ax_a.text(cx + 0.34, 0.58, "0", ha="center", va="center", fontsize=5.8, color=INK_MID, zorder=5)

    # =========================================================================
    # PANEL B: Borderless 2x2 Iconic Strategy Pathways (ZERO PPT Boxes!)
    # =========================================================================
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 7.1)
    ax_b.axis("off")

    # Subtle hairline crosshairs dividing the 4 cells (classic Nature editorial grid!)
    ax_b.plot([5.00, 5.00], [0.25, 6.75], color="#E4E7EC", lw=0.85, zorder=1)
    ax_b.plot([0.10, 9.90], [3.50, 3.50], color="#E4E7EC", lw=0.85, zorder=1)

    draw_clean_pathway_cell(ax_b, 0.10, 3.62, 4.75, 3.10, "mbr", PLUM, "Planning (MBr)", "Transition × Stage-2 value")
    draw_clean_pathway_cell(ax_b, 5.15, 3.62, 4.75, 3.10, "mfr", ROSE, "Recent-outcome (MFr)", "Direct reward credit")
    draw_clean_pathway_cell(ax_b, 0.10, 0.25, 4.75, 3.10, "mbc", "#8A6D46", "State history (MBc)", "Return to recent state")
    draw_clean_pathway_cell(ax_b, 5.15, 0.25, 4.75, 3.10, "mfc", SLATE, "Action repetition (MFc)", "Repeat prior Stage-1")

    # =========================================================================
    # PANEL C: Non-Stationary Reward Schedule
    # =========================================================================
    for opt, col, ls, lw in [("DAX", PLUM, "-", 1.35), ("FEN", PLUM_LIGHT, "--", 1.15), ("MOP", ROSE, "-", 1.35), ("ZIG", ROSE_LIGHT, "--", 1.15)]:
        sub = sched[sched["option"] == opt].sort_values("trial")
        ax_c.plot(sub["trial"], sub["reward_probability"], color=col, ls=ls, lw=lw, label=opt)
    ax_c.set_xlim(1, 250)
    ax_c.set_xticks([1, 125, 250])
    ax_c.set_ylim(0.18, 0.82)
    ax_c.set_yticks([0.25, 0.50, 0.75])
    ax_c.set_xlabel("Trial")
    ax_c.set_ylabel("Reward prob.")
    ax_c.legend(loc="upper right", bbox_to_anchor=(1.02, 1.24), ncol=4, handlelength=1.1, columnspacing=0.65, handletextpad=0.3, fontsize=6.5)

    # =========================================================================
    # PANEL D: 4-Model Reward-Rate Trajectories
    # =========================================================================
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes_d[i]
        sub = rates[rates["model_key"] == mk]
        s_no = sub[sub["condition"] == "nocot"].sort_values("trial")
        s_co = sub[sub["condition"] == "cot"].sort_values("trial")
        ax.plot(s_no["trial"], s_no["reward_probability_smoothed"], color=GREY_MID, lw=1.0, ls="--")
        ax.plot(s_co["trial"], s_co["reward_probability_smoothed"], color=MODEL_COLORS[mk], lw=1.35)
        ax.set_title(MODEL_SHORT[mk], fontsize=6.8, fontweight="bold", color=INK, pad=2)
        ax.set_xlim(1, 250)
        ax.set_xticks([1, 125, 250])
        ax.set_ylim(0.35, 0.72)
        ax.set_yticks([0.4, 0.6])
        if i < 2:
            ax.set_xticklabels([])
        if i % 2 == 1:
            ax.set_yticklabels([])
        if i == 0:
            ax.set_ylabel("Reward rate", labelpad=4)
            ax.yaxis.set_label_coords(-0.24, -0.15)
        if i == 2:
            ax.set_xlabel("Trial")
            ax.xaxis.set_label_coords(1.10, -0.45)

    leg_d = [
        plt.Line2D([0], [0], color=GREY_MID, lw=1.0, ls="--", label="No-CoT"),
        plt.Line2D([0], [0], color=MODEL_COLORS["qwen3_14b"], lw=1.35, label="CoT"),
    ]
    fig.legend(handles=leg_d, loc="upper right", bbox_to_anchor=(0.985, 0.502), ncol=2, handlelength=1.3, columnspacing=0.8, fontsize=6.5)

    # =========================================================================
    # PANEL E: Clean Editorial Protocol Strip (Hairlines + Left Accent Bars — NO PPT Cards!)
    # =========================================================================
    ax_e.set_xlim(0, 10)
    ax_e.set_ylim(0, 1.85)
    ax_e.axis("off")

    # Left: Sleek monospaced-feel prompt block with subtle left rule
    ax_e.add_patch(patches.Rectangle((0.02, 0.22), 4.45, 1.38, facecolor="#F7F8FA", edgecolor="#E2E6EC", lw=0.75, zorder=2))
    ax_e.add_patch(patches.Rectangle((0.02, 0.22), 0.08, 1.38, facecolor=INK, edgecolor="none", zorder=3))
    ax_e.text(0.24, 1.46, "Prompt", fontsize=6.6, fontweight="bold", color=INK, va="top", zorder=4)
    ax_e.text(
        0.24, 1.12,
        "Round 48: You chose LUM. You arrived in the RED room.\n"
        "You chose DAX. Outcome: 1 point. Total points so far: 26.\n"
        "Round 49 / 250, Step 1: Choose one launch code: KIP or LUM.",
        fontsize=5.6, color=INK_MID, va="top", linespacing=1.36, zorder=4,
    )

    # Clean thin architectural fork arrows
    ax_e.annotate("", xy=(5.08, 1.24), xytext=(4.52, 0.96),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color=GREY_MID, lw=1.1))
    ax_e.annotate("", xy=(5.08, 0.56), xytext=(4.52, 0.84),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color=PLUM, lw=1.3))

    # Right top track: No-CoT
    ax_e.add_patch(patches.Rectangle((5.15, 0.96), 4.80, 0.60, facecolor="#FAFBFD", edgecolor="#E4E7EC", lw=0.7, zorder=2))
    ax_e.add_patch(patches.Rectangle((5.15, 0.96), 0.08, 0.60, facecolor=SLATE, edgecolor="none", zorder=3))
    ax_e.text(5.36, 1.26, "No-CoT", fontsize=6.6, fontweight="bold", color=SLATE, va="center")
    ax_e.text(6.32, 1.26, "Direct action  →  KIP / LUM", fontsize=6.1, color=INK, va="center")

    # Right bottom track: CoT
    ax_e.add_patch(patches.Rectangle((5.15, 0.24), 4.80, 0.60, facecolor="#FAF7FC", edgecolor="#DFD2E6", lw=0.75, zorder=2))
    ax_e.add_patch(patches.Rectangle((5.15, 0.24), 0.08, 0.60, facecolor=PLUM, edgecolor="none", zorder=3))
    ax_e.text(5.36, 0.54, "CoT", fontsize=6.6, fontweight="bold", color=PLUM, va="center")
    ax_e.text(6.32, 0.54, "<think> … </think>  →  KIP / LUM", fontsize=6.1, fontweight="bold", color=INK, va="center")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved: {OUT_PDF}, {OUT_SVG}, {OUT_PNG}")


if __name__ == "__main__":
    main()
