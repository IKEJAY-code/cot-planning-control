#!/usr/bin/env python3
"""Figure 5 (v9 — Hand-Crafted 7-Panel Asymmetric Nature Bento Mosaic):
Hidden-Layer Planning Representations Emerge After CoT, Persist Across Behavioral Regimes,
Yet Remain Selectively Gated Under Conflict.

Row 1 (y = 0.735..0.950):
  a (27% width): 3D-isometric Transformer residual-stream layer slabs
  b (55% width, hero): 175-Layer × 3-Checkpoint Probing Heatmap Raster (525 probes)
Row 2 (y = 0.460..0.635):
  c (full width): 4-Model continuous depth trajectories with shaded CoT gain
Row 3 (y = 0.068..0.370 — Asymmetric 4-column Bento!):
  d (16% width, snug): All-4-signal reorganization slopegraph (Before -> After CoT)
  e (16% width, snug): CoT planning increment bars (Timing vs History baseline)
  f (17% width, snug): Representation vs conflict-flip dissociation scatter
  g (31% width, hero 2x2): Gemma4 Layer-48 2D Hexbin Density Matrix (Low/High β_MBr
                           persistence r=0.52/0.52 & Conflict follow r=0.32 vs ignore r=0.00)
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    MODEL_RAW_TO_KEY,
    MODEL_SHORT,
    MODEL_COMPACT,
    MODEL_COLORS,
    MODEL_MARKERS,
)

from _paths import DATA_DIR as ARCHIVE_DIR, DERIVED_DIR, OUT_DIR, REPO_ROOT as ROOT, SOURCE_DATA_DIR
DATA_DIR = SOURCE_DATA_DIR / "nmi_figures/fig5_v5"
FIG3_DIR = SOURCE_DATA_DIR / "nmi_figures/fig3_planning_conflict_issue36"
OUT_PDF = OUT_DIR / "Figure5.pdf"
OUT_SVG = OUT_DIR / "Figure5.svg"
OUT_PNG = OUT_DIR / "Figure5.png"

COL_SAGE = "#4E8A74"
COL_GRID = "#ECEEF2"
CMAP_HEX = LinearSegmentedColormap.from_list(
    "hex_plum", [(0.0, "#F9F8FB"), (0.20, "#E3D6EC"), (0.55, "#9A6DB0"), (1.0, "#431854")], N=256
)
CMAP_HEX_ROSE = LinearSegmentedColormap.from_list(
    "hex_rose", [(0.0, "#FBF8F9"), (0.20, "#F1D2DA"), (0.55, "#CE5A75"), (1.0, "#781A33")], N=256
)


def draw_iso_plate(ax, cx, y, w, skew, dy, fc, ec, lw=0.6, alpha=0.92, zorder=3):
    pts = [(cx - w / 2.0, y), (cx + w / 2.0 - skew, y), (cx + w / 2.0, y + dy), (cx - w / 2.0 + skew, y + dy)]
    ax.add_patch(patches.Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, alpha=alpha, zorder=zorder))


def main() -> None:
    apply_v6_style()
    mpl.rcParams.update({
        "axes.linewidth": 0.62,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
    })

    pa = pd.read_csv(DATA_DIR / "panel_a_layer_profiles.csv")
    pb = pd.read_csv(DATA_DIR / "panel_b_reasoning_increment.csv")
    ec = pd.read_csv(DATA_DIR / "extended_controller_decoding.csv")
    f3d = pd.read_csv(FIG3_DIR / "panel_d_predicted_decisions.csv")
    f3d["mkey"] = f3d["model"].map(MODEL_RAW_TO_KEY)

    # Load Gemma4-12B OOF probe predictions + HMM β_MBr + conflict outcomes for Panel g
    tdf = pd.read_csv(DERIVED_DIR / "moa_hmm_trial_dynamics_100k.csv.gz")
    ZP = ARCHIVE_DIR / "nmi_model_and_probe_results.zip"
    PR = "nmi_model_and_probe_results/model-v2-planning-representation-runs/20260907_32_planning-representation-v5_6083832"
    PC = "nmi_model_and_probe_results/model-v2-planning-conflict-analyses/20260908_36_planning-conflict_699ff51"
    with zipfile.ZipFile(ZP, "r") as zf:
        g4_p = pd.concat([
            pd.read_csv(io.BytesIO(zf.read(f"{PR}/gemma4_12b/cot/think_end/history_rich/advice_mbr/outer_{f}/none/oof_trial_predictions.csv")))
            for f in range(5)
        ], ignore_index=True)
        conf_df = pd.read_csv(io.BytesIO(zf.read(f"{PC}/trial_planning_conflict.csv.gz")), compression="gzip")

    g4_cot = tdf[(tdf["cond"] == "cot") & (tdf["mkey"] == "gemma4_12b")][["sess", "round", "post_beta_mbr"]].copy()
    g4_conf = conf_df[(conf_df["model"].str.contains("gemma", case=False)) & (conf_df["condition"] == "cot") & (conf_df["topology"] == "selected_k")]
    g4_all = g4_p.merge(
        g4_cot, left_on=["global_session_index", "round"], right_on=["sess", "round"], how="inner"
    ).merge(
        g4_conf[["global_session_index", "round", "mbr_non_mbr_relation", "observed_follows_planning"]],
        on=["global_session_index", "round"], how="left",
    )
    g4_all["is_conflict"] = (g4_all["mbr_non_mbr_relation"] == "conflict").astype(int)

    plum_cmap = LinearSegmentedColormap.from_list(
        "nature_plum", ["#F8F9FB", "#EFEAF3", "#CFBBD9", "#9D6DB0", "#693B75", "#431F4E"]
    )

    fig = plt.figure(figsize=(7.80, 6.80), dpi=300)

    # ── Hand-Crafted 7-Panel Asymmetric Bento Coordinates ───────────────────
    # Row 1: a (29% schematic) + b (175-layer probing heatmap raster)
    ax_s = fig.add_axes([0.018, 0.745, 0.285, 0.220])
    hm_x0, hm_w, hm_h, hm_gap, hm_y_top = 0.435, 0.475, 0.041, 0.014, 0.908
    axes_hm = [fig.add_axes([hm_x0, hm_y_top - i * (hm_h + hm_gap), hm_w, hm_h]) for i in range(4)]
    cax = fig.add_axes([0.922, hm_y_top - 3 * (hm_h + hm_gap), 0.013, 4 * hm_h + 3 * hm_gap])

    # Row 2: c (4-model continuous depth curves)
    w_c, gap_c, x0_c = 0.205, 0.028, 0.072
    axes_c = [fig.add_axes([x0_c + i * (w_c + gap_c), 0.455, w_c, 0.175]) for i in range(4)]

    # Row 3: Asymmetric 4-column bento (d snug 15%, e snug 15%, f snug 16%, g hero 2x2 hexbin 29%!)
    ax_d = fig.add_axes([0.068, 0.072, 0.145, 0.275])
    ax_e = fig.add_axes([0.285, 0.072, 0.142, 0.275])
    ax_f = fig.add_axes([0.488, 0.072, 0.155, 0.275])
    # 2x2 Hexbin grid for Panel g on bottom-right!
    gx0, gy0, gw, gh, gdx, gdy = 0.715, 0.072, 0.120, 0.128, 0.018, 0.022
    axes_g = [
        [fig.add_axes([gx0,            gy0 + gh + gdy, gw, gh]), fig.add_axes([gx0 + gw + gdx, gy0 + gh + gdy, gw, gh])],
        [fig.add_axes([gx0,            gy0,            gw, gh]), fig.add_axes([gx0 + gw + gdx, gy0,            gw, gh])],
    ]

    panel_letter(fig, 0.008, 0.974, "a")
    panel_letter(fig, 0.332, 0.974, "b")
    panel_letter(fig, 0.008, 0.672, "c")
    panel_letter(fig, 0.008, 0.382, "d")
    panel_letter(fig, 0.228, 0.382, "e")
    panel_letter(fig, 0.440, 0.382, "f")
    panel_letter(fig, 0.662, 0.382, "g")

    # =========================================================================
    # PANEL a: 3D-Isometric Transformer Layer-Slab Schematic
    # =========================================================================
    ax_s.set_xlim(0, 5.2); ax_s.set_ylim(0.25, 4.15); ax_s.axis("off")
    y_rail = 0.90
    ax_s.plot([0.15, 4.95], [y_rail, y_rail], color=INK, lw=0.9, zorder=2)
    for tx in [0.15, 1.65, 3.80, 4.95]:
        ax_s.plot([tx, tx], [y_rail - 0.12, y_rail + 0.12], color=INK, lw=0.85, zorder=3)
    ax_s.text(0.90, y_rail - 0.24, "History", ha="center", va="top", fontsize=7.2, color=INK_MID)
    ax_s.text(2.72, y_rail - 0.24, "CoT", ha="center", va="top", fontsize=7.4, fontweight="bold", color=PLUM)
    ax_s.text(4.38, y_rail - 0.24, "Action", ha="center", va="top", fontsize=7.2, fontweight="bold", color=INK)
    ax_s.plot([1.65, 3.80], [y_rail, y_rail], color=PLUM, lw=2.1, zorder=4)

    for k in range(6):
        yk = 1.42 + k * 0.34
        draw_iso_plate(ax_s, 1.65, yk, w=1.42, skew=0.28, dy=0.20, fc="#E5E9EF" if k < 4 else "#94A1B2", ec=SLATE, zorder=3 + k)
    ax_s.annotate("", xy=(1.65, 3.56), xytext=(1.65, y_rail + 0.05),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.13", color=SLATE, lw=1.0), zorder=12)
    ax_s.text(1.65, 3.68, "Before", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=SLATE)

    plum_steps = ["#F5F0F8", "#E9DCF0", "#D3B8E0", "#B082C4", "#864D96", PLUM]
    for k in range(6):
        yk = 1.42 + k * 0.34
        draw_iso_plate(ax_s, 3.80, yk, w=1.42, skew=0.28, dy=0.20, fc=plum_steps[k], ec=PLUM, lw=0.62, zorder=3 + k)
    ax_s.annotate("", xy=(3.80, 3.56), xytext=(3.80, y_rail + 0.05),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.13", color=PLUM, lw=1.2), zorder=12)
    ax_s.text(3.80, 3.68, "After", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PLUM)

    ax_s.annotate("", xy=(0.55, 3.36), xytext=(0.55, 1.44),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11", color=GREY_MID, lw=0.8))
    ax_s.text(0.40, 2.40, "Depth", ha="right", va="center", fontsize=6.9, color=INK_MID, rotation=90)

    # =========================================================================
    # PANEL b: 175-Layer Probing Heatmap Raster
    # =========================================================================
    hm_order = ["gemma4_12b", "qwen35_35b_a3b", "qwen3_14b", "glm47_flash"]
    n_grid = 48
    grid_x = np.linspace(0.0, 1.0, n_grid)
    im_ref = None
    for idx_m, mk in enumerate(hm_order):
        ax_h = axes_hm[idx_m]
        sub = pa[pa["model_key"] == mk]
        mat = np.zeros((3, n_grid))
        for r_i, (cond, ckpt) in enumerate([("nocot", "assistant"), ("cot", "assistant"), ("cot", "think_end")]):
            s_c = sub[(sub["condition"] == cond) & (sub["checkpoint"] == ckpt)].sort_values("normalized_depth")
            mat[r_i, :] = np.interp(grid_x, s_c["normalized_depth"].values, s_c["corrected_percent_target_variance"].values)
        im_ref = ax_h.imshow(mat, aspect="auto", cmap=plum_cmap, vmin=0.0, vmax=28.0, interpolation="nearest")
        ax_h.axhline(0.5, color="white", lw=0.7); ax_h.axhline(1.5, color="white", lw=0.7)
        for sp in ["top", "right", "left", "bottom"]:
            ax_h.spines[sp].set_visible(True); ax_h.spines[sp].set_color("#D8DCE2"); ax_h.spines[sp].set_linewidth(0.5)
        ax_h.set_yticks([0, 1, 2]); ax_h.set_yticklabels(["No-CoT", "Before", "After"], fontsize=6.3, color=INK_MID)
        ax_h.tick_params(axis="y", length=0, pad=2.2)
        ax_h.text(-0.145, 0.5, MODEL_COMPACT[mk], transform=ax_h.transAxes, ha="right", va="center", fontsize=7.3, fontweight="bold", color=INK)
        if idx_m < 3:
            ax_h.set_xticks([])
        else:
            ax_h.set_xticks([0, (n_grid - 1) / 2.0, n_grid - 1]); ax_h.set_xticklabels(["0", "0.5", "1"], fontsize=7.3)
            ax_h.set_xlabel("Relative depth", fontsize=7.9, labelpad=2)

    cbar = fig.colorbar(im_ref, cax=cax)
    cbar.outline.set_edgecolor("#D8DCE2"); cbar.outline.set_linewidth(0.5)
    cbar.set_ticks([0, 10, 20, 28]); cbar.set_ticklabels(["0%", "10%", "20%", "28%"])
    cbar.set_label("Planning info", fontsize=7.6, color=INK, labelpad=2.5)
    cbar.ax.tick_params(labelsize=6.8, length=1.8, pad=1.8)

    # =========================================================================
    # PANEL c: 4-Model Continuous Depth Trajectories
    # =========================================================================
    for i, mk in enumerate(MODEL_ORDER):
        ax = axes_c[i]
        ax.axhline(0.0, color="#D8DCE2", lw=0.65, ls=":", zorder=1)
        sub = pa[pa["model_key"] == mk]
        d_no = sub[(sub["condition"] == "nocot") & (sub["checkpoint"] == "assistant")].sort_values("normalized_depth")
        d_be = sub[(sub["condition"] == "cot") & (sub["checkpoint"] == "assistant")].sort_values("normalized_depth")
        d_af = sub[(sub["condition"] == "cot") & (sub["checkpoint"] == "think_end")].sort_values("normalized_depth")
        if len(d_be) == len(d_af):
            ax.fill_between(d_af["normalized_depth"].values, d_be["corrected_percent_target_variance"].values,
                            d_af["corrected_percent_target_variance"].values,
                            where=(d_af["corrected_percent_target_variance"].values >= d_be["corrected_percent_target_variance"].values),
                            color=PLUM, alpha=0.14, interpolate=True, zorder=2)
        ax.plot(d_no["normalized_depth"], d_no["corrected_percent_target_variance"], color=GREY_MID, lw=1.05, ls="--", zorder=3)
        ax.plot(d_be["normalized_depth"], d_be["corrected_percent_target_variance"], color=SLATE, lw=1.25, zorder=4)
        ax.plot(d_af["normalized_depth"], d_af["corrected_percent_target_variance"], color=PLUM, lw=1.8, zorder=5)
        ax.set_title(MODEL_SHORT[mk], fontsize=8.1, color=INK, pad=3.0)
        ax.set_xlim(0.0, 1.0); ax.set_xticks([0.0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1"], fontsize=7.3)
        ax.set_ylim(-2.0, 32.0); ax.set_yticks([0, 15, 30])
        if i == 0:
            ax.set_yticklabels(["0%", "15%", "30%"], fontsize=7.3); ax.set_ylabel("Planning info", fontsize=7.9)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Relative depth", fontsize=7.6, labelpad=2)

    leg_c = [
        plt.Line2D([0], [0], color=GREY_MID, lw=1.05, ls="--", label="No-CoT"),
        plt.Line2D([0], [0], color=SLATE, lw=1.25, label="Before CoT"),
        plt.Line2D([0], [0], color=PLUM, lw=1.8, label="After CoT"),
    ]
    fig.legend(handles=leg_c, loc="upper right", bbox_to_anchor=(0.980, 0.684), ncol=3, handlelength=1.3, columnspacing=1.0, fontsize=7.6)

    # =========================================================================
    # PANEL d (Snug): All-4-Signal Reorganization Slopegraph
    # =========================================================================
    eq_ec = ec[(ec["model_key"] == "equal_model_mean") & (ec["condition"] == "cot")]
    t_map = [("advice_mbc", "mbc", "State"), ("advice_mfc", "mfc", "Act. rep."),
             ("advice_mfr", "mfr", "Outcome"), ("advice_mbr", "mbr", "Plan")]
    nudges = {"mfr": 2.6, "mfc": -2.8, "mbr": 4.0, "mbc": -4.0}
    for t_key, cid, slbl in t_map:
        v_be = eq_ec[(eq_ec["target"] == t_key) & (eq_ec["checkpoint"] == "assistant")]["estimate_percent_target_variance"].iloc[0]
        v_af = eq_ec[(eq_ec["target"] == t_key) & (eq_ec["checkpoint"] == "think_end")]["estimate_percent_target_variance"].iloc[0]
        col = STRAT_COLORS[cid]
        ax_d.plot([0.0, 1.0], [v_be, v_af], color=col, lw=2.0 if cid == "mbr" else 1.3, zorder=5 if cid == "mbr" else 3)
        ax_d.scatter([0.0], [v_be], s=17, facecolors="white", edgecolors=col, linewidths=1.1, zorder=6)
        ax_d.scatter([1.0], [v_af], s=20 if cid == "mbr" else 17, facecolors=col, edgecolors="white", linewidths=0.45, zorder=6)
        ax_d.text(1.08, v_af + nudges[cid], slbl, ha="left", va="center",
                  fontsize=6.9, fontweight="bold" if cid == "mbr" else "normal", color=col)
    ax_d.set_xlim(-0.22, 1.90); ax_d.set_xticks([0.0, 1.0]); ax_d.set_xticklabels(["Before", "After"], fontsize=7.2)
    ax_d.set_xlabel("CoT reasoning", fontsize=7.7, labelpad=2); ax_d.set_ylim(0, 86); ax_d.set_yticks([0, 40, 80])
    ax_d.set_yticklabels(["0%", "40%", "80%"], fontsize=7.2); ax_d.set_ylabel("Decodable var.", fontsize=7.8)

    # =========================================================================
    # PANEL e (Snug): CoT Planning Increment Bars
    # =========================================================================
    rows_e = ["equal_model_mean", "gemma4_12b", "qwen35_35b_a3b", "glm47_flash", "qwen3_14b"]
    y_e = np.arange(len(rows_e))[::-1]
    bh = 0.34
    ax_e.axvline(0.0, color=INK, lw=0.7, ls="--", zorder=1)
    for prof, dy, col, lbl in [("technical_temporal", +bh / 2, GREY_FILL, "Timing"), ("history_rich", -bh / 2, PLUM, "History")]:
        vals, lo, hi = [], [], []
        for rk in rows_e:
            r = pb[(pb["model_key"] == rk) & (pb["baseline_profile"] == prof)].iloc[0]
            v = r["estimate_percent_target_variance"]
            vals.append(v); lo.append(max(0.0, v - r["ci_low_percent_target_variance"])); hi.append(max(0.0, r["ci_high_percent_target_variance"] - v))
        ax_e.barh(y_e + dy, vals, height=bh * 0.90, color=col, edgecolor="none", label=lbl, zorder=2)
        ax_e.errorbar(vals, y_e + dy, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.75, capsize=0, zorder=3)
    ax_e.set_yticks(y_e)
    ax_e.set_yticklabels(["All" if r == "equal_model_mean" else MODEL_COMPACT[r].split("-")[0] for r in rows_e], fontsize=7.2)
    ax_e.get_yticklabels()[0].set_fontweight("bold")
    ax_e.set_xlim(-1.0, 13.0); ax_e.set_xticks([0, 6, 12]); ax_e.set_xticklabels(["0%", "6%", "12%"], fontsize=7.2)
    ax_e.set_xlabel("Added plan info", fontsize=7.7, labelpad=2)
    ax_e.legend(loc="lower right", bbox_to_anchor=(1.04, 0.0), handlelength=0.8, fontsize=6.7)

    # =========================================================================
    # PANEL f (Snug): Representation vs Conflict-Action Dissociation
    # =========================================================================
    ax_f.axhline(0.0, color="#D8DCE2", lw=0.65, ls=":", zorder=1)
    lbl_pos = {"qwen3_14b": (0.0, 1.05, "center", "bottom"), "gemma4_12b": (0.85, 0.0, "left", "center"),
               "glm47_flash": (0.0, 0.95, "center", "bottom"), "qwen35_35b_a3b": (-0.25, 1.05, "center", "bottom")}
    for mk in MODEL_ORDER:
        rf = f3d[(f3d["mkey"] == mk) & (f3d["estimand"] == "planning_takeover_rate")].iloc[0]
        ri = pb[(pb["model_key"] == mk) & (pb["baseline_profile"] == "history_rich")].iloc[0]
        xv = rf["estimate"] * 100.0
        xlo, xhi = max(0.0, xv - rf["ci_low"] * 100.0), max(0.0, rf["ci_high"] * 100.0 - xv)
        yv = ri["estimate_percent_target_variance"]
        ylo, yhi = max(0.0, yv - ri["ci_low_percent_target_variance"]), max(0.0, ri["ci_high_percent_target_variance"] - yv)
        col = MODEL_COLORS[mk]
        ax_f.errorbar(xv, yv, xerr=[[xlo], [xhi]], yerr=[[ylo], [yhi]], fmt=MODEL_MARKERS[mk],
                      color=col, mfc=col, mec="white", mew=0.55, ms=5.0 if mk == "qwen35_35b_a3b" else 4.5,
                      elinewidth=0.85, capsize=0, zorder=4)
        dx, dy, ha, va = lbl_pos[mk]
        ax_f.text(xv + dx, yv + dy, MODEL_COMPACT[mk].split("-")[0], ha=ha, va=va, fontsize=7.1, fontweight="bold", color=col)
    ax_f.set_xlim(0.0, 11.2); ax_f.set_xticks([2, 6, 10]); ax_f.set_xticklabels(["2%", "6%", "10%"], fontsize=7.2)
    ax_f.set_ylim(-1.2, 11.2); ax_f.set_yticks([0, 4, 8]); ax_f.set_yticklabels(["0%", "4%", "8%"], fontsize=7.2)
    ax_f.set_xlabel("Conflict flips", fontsize=7.7, labelpad=2); ax_f.set_ylabel("Added plan info", fontsize=7.7, labelpad=1.5)

    # =========================================================================
    # PANEL g (Hero 2x2 Bento!): Gemma4 Layer-48 Probe Persistence & Conflict Gating
    # =========================================================================
    q33, q67 = g4_all["post_beta_mbr"].quantile([0.33, 0.67])
    sub_specs = [
        (0, 0, g4_all[g4_all["post_beta_mbr"] <= q33], r"Low-$\beta_{\mathrm{MBr}}$", CMAP_HEX, PLUM),
        (0, 1, g4_all[g4_all["post_beta_mbr"] >= q67], r"High-$\beta_{\mathrm{MBr}}$", CMAP_HEX, PLUM),
        (1, 0, g4_all[(g4_all["is_conflict"] == 1) & (g4_all["observed_follows_planning"] == 1)], "Conf.: follow", CMAP_HEX, COL_SAGE),
        (1, 1, g4_all[(g4_all["is_conflict"] == 1) & (g4_all["observed_follows_planning"] == 0)], "Conf.: ignore", CMAP_HEX_ROSE, ROSE),
    ]
    for r_i, c_i, sub, tag, cmap_h, line_col in sub_specs:
        ax_s2 = axes_g[r_i][c_i]
        yt, yp = sub["y_true"].values, sub["activation_prediction"].values
        r_val = np.corrcoef(yt, yp)[0, 1]
        r_clean = 0.0 if abs(r_val) < 0.005 else r_val
        ax_s2.axhline(0, color=COL_GRID, lw=0.55, zorder=0)
        ax_s2.axvline(0, color=COL_GRID, lw=0.55, zorder=0)
        ax_s2.plot([-0.9, 0.9], [-0.9, 0.9], color="#D1D5DB", ls=":", lw=0.6, zorder=1)
        ax_s2.hexbin(yt, yp, gridsize=18, extent=[-0.95, 0.95, -0.75, 0.75],
                     cmap=cmap_h, mincnt=1, bins="log", linewidths=0.08, zorder=2)
        sl, ic = np.polyfit(yt, yp, 1)
        xl = np.array([-0.85, 0.85])
        ax_s2.plot(xl, sl * xl + ic, color=line_col, lw=1.25, zorder=4)
        ax_s2.text(0.04, 0.95, tag, transform=ax_s2.transAxes, fontsize=6.6, fontweight="bold", color=INK, ha="left", va="top")
        ax_s2.text(0.96, 0.06, f"r={r_clean:.2f}", transform=ax_s2.transAxes, fontsize=6.7, fontweight="bold", color=line_col, ha="right", va="bottom")
        ax_s2.set_xlim(-0.95, 0.95); ax_s2.set_ylim(-0.75, 0.75)
        ax_s2.set_xticks([-0.8, 0.0, 0.8]); ax_s2.set_yticks([-0.6, 0.0, 0.6])
        ax_s2.tick_params(labelsize=6.6, length=1.8, pad=1.5)
        if r_i == 0:
            ax_s2.set_xticklabels([])
        else:
            ax_s2.set_xlabel(r"Scaled $\Delta\mathrm{MBr}$", fontsize=7.2, labelpad=1.5)
        if c_i == 1:
            ax_s2.set_yticklabels([])
        else:
            ax_s2.set_ylabel("Probe", fontsize=7.2, labelpad=1.5)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
