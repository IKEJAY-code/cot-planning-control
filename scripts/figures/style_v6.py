"""Shared Binz-inspired Nature minimalist design system (v6).

Principles distilled directly from Binz et al. (Nature 2025) & Du et al. (NMI 2025):
- Pure white canvas, crisp L-shaped black axes, outward ticks, ZERO gridlines
- ZERO floating percentage numbers stamped onto bars/points, ZERO slogan boxes
- ONLY bold lowercase panel letters (a, b, c, ...) + clean axis labels
- Cohesive serene palette: Deep Royal Plum (#693B75), Dusty Rose (#D46A7E), Cool Silver-Grey (#C5CAD2 / #848B96)
- True vector text embedding (pdf.fonttype=42, svg.fonttype='none') so every SVG/PDF opens
  100% editable in Adobe Illustrator, Figma, or Inkscape.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# Core Binz-inspired serene Nature palette
PLUM = "#693B75"          # CoT / Planning primary hero accent
PLUM_LIGHT = "#A882B3"    # Soft lavender tint
PLUM_PALE = "#EFE8F1"     # Whisper plum fill
ROSE = "#D46A7E"          # Recent-outcome / secondary contrast
ROSE_PALE = "#F9EBEE"     # Whisper rose fill
SLATE = "#6D7A8C"         # Action repetition / cool slate
SLATE_PALE = "#EEF1F5"    # Whisper slate fill
SAND = "#D1C2A8"          # Reached-state history / parchment stone
GREY_FILL = "#C5CAD2"     # No-CoT solid bar fill
GREY_MID = "#848B96"      # No-CoT lines / contours
MIST = "#EAECEF"          # Quiet waffle background
INK = "#16181C"           # Crisp dark ink
INK_MID = "#525A65"       # Secondary ink

STRAT_COLORS = {
    "mbr": PLUM,
    "mfr": ROSE,
    "mfc": SLATE,
    "mbc": SAND,
}

STRAT_LABELS = {
    "mbr": "Planning",
    "mfr": "Recent-outcome",
    "mfc": "Action repetition",
    "mbc": "State history",
}

MODEL_ORDER = ["qwen3_14b", "gemma4_12b", "glm47_flash", "qwen35_35b_a3b"]
MODEL_RAW_TO_KEY = {
    "hosted_vllm/qwen3-14b": "qwen3_14b",
    "hosted_vllm/gemma-4-12b-it": "gemma4_12b",
    "hosted_vllm/glm-4.7-flash": "glm47_flash",
    "hosted_vllm/qwen3.5-35b-a3b": "qwen35_35b_a3b",
    "equal_model_mean": "equal_model",
    "equal_model": "equal_model",
}
MODEL_SHORT = {
    "qwen3_14b": "Qwen3-14B",
    "gemma4_12b": "Gemma4-12B",
    "glm47_flash": "GLM-4.7-Flash",
    "qwen35_35b_a3b": "Qwen3.5-35B",
    "equal_model": "Overall",
}
MODEL_COMPACT = {
    "qwen3_14b": "Q3-14B",
    "gemma4_12b": "G4-12B",
    "glm47_flash": "GLM-4.7",
    "qwen35_35b_a3b": "Q3.5-35B",
    "equal_model": "Overall",
}
MODEL_COLORS = {
    "qwen3_14b": "#4A6E8C",       # Muted Steel Blue
    "gemma4_12b": "#C97555",      # Muted Terracotta Rose
    "glm47_flash": "#5A856B",     # Muted Botanical Sage
    "qwen35_35b_a3b": PLUM,       # Deep Royal Plum
    "equal_model": INK,
}
MODEL_MARKERS = {
    "qwen3_14b": "o",
    "gemma4_12b": "s",
    "glm47_flash": "^",
    "qwen35_35b_a3b": "D",
}


def apply_v6_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.78,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "axes.labelsize": 8.0,
        "legend.frameon": False,
        "legend.fontsize": 7.1,
        "text.color": INK,
    })


def panel_letter(fig: plt.Figure, x: float, y: float, letter: str) -> None:
    fig.text(x, y, letter, fontsize=11.0, fontweight="bold", color=INK, va="top", ha="left")
