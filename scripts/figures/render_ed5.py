"""Extended Data Figure 5 (v8 — Non-Overlapping CoT Deliberation Dynamics Across 50,000 Calls):
Cleanly complements Main Figure 6 with ZERO repeated panels!
- Panel a (top-left): CoT reasoning length trajectories across Trials 1-250 (median & IQR, 50k calls).
- Panel b (top-right): Self-correction / reconsideration pivot counts across Trials 1-250 (median & IQR).
- Panel c (bottom): Rare-transition-rewarded stay probability stratified by within-model CoT
  length quartiles (Q1 shortest -> Q4 longest) across all four model families, confirming that
  even the longest reasoning traces remain dominated by non-planning stay behaviour.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_v6 import (
    apply_v6_style,
    panel_letter,
    PLUM,
    ROSE,
    INK,
    INK_MID,
    MODEL_ORDER,
    MODEL_SHORT,
    MODEL_COLORS,
    MODEL_MARKERS,
)

from _paths import DERIVED_DIR, OUT_DIR, REPO_ROOT as ROOT
AUDIT_PATH = DERIVED_DIR / "cot_verbal_audit_50k.csv.gz"
OUT_PDF = OUT_DIR / "ExtendedDataFigure5.pdf"
OUT_SVG = OUT_DIR / "ExtendedDataFigure5.svg"
OUT_PNG = OUT_DIR / "ExtendedDataFigure5.png"


def main() -> None:
    apply_v6_style()

    aud = pd.read_csv(AUDIT_PATH)
    aud["bin"] = ((aud["round"] - 1) // 10) * 10 + 5.5

    fig = plt.figure(figsize=(7.25, 4.95))

    ax_a = fig.add_axes([0.088, 0.565, 0.395, 0.355])
    ax_b = fig.add_axes([0.580, 0.565, 0.395, 0.355])
    ax_c = fig.add_axes([0.088, 0.110, 0.888, 0.330])

    panel_letter(fig, 0.010, 0.958, "a")
    panel_letter(fig, 0.505, 0.958, "b")
    panel_letter(fig, 0.010, 0.478, "c")

    # =========================================================================
    # PANEL A: CoT Reasoning Length Trajectory (Trials 1-250, Median & IQR)
    # =========================================================================
    for mk in MODEL_ORDER:
        sub = aud[aud["model"] == mk]
        g = sub.groupby("bin")["chars"].agg(
            q25=lambda s: np.percentile(s, 25) / 1000.0,
            med=lambda s: np.median(s) / 1000.0,
            q75=lambda s: np.percentile(s, 75) / 1000.0,
        ).reset_index()
        col = MODEL_COLORS[mk]
        ax_a.fill_between(g["bin"], g["q25"], g["q75"], color=col, alpha=0.14, zorder=2)
        ax_a.plot(g["bin"], g["med"], color=col, lw=1.65, label=MODEL_SHORT[mk], zorder=4)

    ax_a.set_xlim(1, 250); ax_a.set_xticks([1, 125, 250])
    ax_a.set_ylim(0, 26); ax_a.set_yticks([0, 10, 20])
    ax_a.set_xlabel("Trial"); ax_a.set_ylabel("CoT length (k chars)")
    ax_a.legend(loc="upper left", ncol=2, handlelength=1.1, columnspacing=0.7, fontsize=6.0)

    # =========================================================================
    # PANEL B: Reconsideration / Hesitation Pivots per Trial (Trials 1-250)
    # =========================================================================
    for mk in MODEL_ORDER:
        sub = aud[aud["model"] == mk]
        g = sub.groupby("bin")["n_hesit"].agg(
            q25=lambda s: np.percentile(s, 25),
            med=lambda s: np.median(s),
            q75=lambda s: np.percentile(s, 75),
        ).reset_index()
        col = MODEL_COLORS[mk]
        ax_b.fill_between(g["bin"], g["q25"], g["q75"], color=col, alpha=0.14, zorder=2)
        ax_b.plot(g["bin"], g["med"], color=col, lw=1.65, zorder=4)

    ax_b.set_xlim(1, 250); ax_b.set_xticks([1, 125, 250])
    ax_b.set_ylim(0, 30); ax_b.set_yticks([0, 10, 20, 30])
    ax_b.set_xlabel("Trial"); ax_b.set_ylabel("Reconsideration pivots")

    # =========================================================================
    # PANEL C: Rare-Win Stay Rate by Within-Model CoT Length Quartile (Q1 -> Q4)
    # =========================================================================
    ax_c.axhline(50.0, color=INK_MID, lw=0.8, ls="--", zorder=1)
    rw = aud[(aud["prev_tr"] == "rare") & (aud["prev_rew"] == 1)].copy()
    qs = np.arange(4)

    for mk in MODEL_ORDER:
        sub = rw[rw["model"] == mk].copy()
        sub["q"] = pd.qcut(sub["chars"], 4, labels=[0, 1, 2, 3]).astype(int)
        means, errs = [], []
        for qi in range(4):
            vals = sub[sub["q"] == qi]["stay"].values * 100.0
            means.append(vals.mean())
            errs.append(1.96 * vals.std(ddof=1) / np.sqrt(len(vals)))
        col = MODEL_COLORS[mk]
        ax_c.errorbar(qs + (MODEL_ORDER.index(mk) - 1.5) * 0.06, means, yerr=errs,
                      fmt=MODEL_MARKERS[mk] + "-", color=col, mfc=col, mec="white", mew=0.5,
                      ms=5.2, lw=1.55, elinewidth=0.9, capsize=0, label=MODEL_SHORT[mk], zorder=4)

    ax_c.set_xlim(-0.45, 3.45)
    ax_c.set_xticks(qs)
    ax_c.set_xticklabels(["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"], fontsize=6.8)
    ax_c.set_ylim(35, 100)
    ax_c.set_yticks([40, 60, 80, 100])
    ax_c.set_yticklabels(["40%", "60%", "80%", "100%"])
    ax_c.set_xlabel("Within-model CoT length quartile")
    ax_c.set_ylabel("Rare-win stay rate")
    ax_c.legend(loc="lower left", ncol=4, handlelength=1.2, columnspacing=0.9, fontsize=6.3)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved: {OUT_PDF}, {OUT_SVG}, {OUT_PNG}")


if __name__ == "__main__":
    main()
