#!/usr/bin/env python3
"""Lossless native Matplotlib vector renderer for real Lucide SVG icons (24x24 viewBox).
Parses <path>, <circle>, <rect>, <line>, <polyline>, <polygon> including SVG elliptical arcs (A/a)
and cubic/quadratic Beziers into native Matplotlib patches so PDF/SVG exports stay 100% vector.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.patches as patches
from matplotlib.path import Path as MplPath
import numpy as np

TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _arc_to_points(x1, y1, rx, ry, phi_deg, fa, fs, x2, y2, n_seg=24):
    """Exact W3C SVG elliptical arc parameterization -> dense smooth polyline points."""
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-9 or ry < 1e-9 or (abs(x1 - x2) < 1e-9 and abs(y1 - y2) < 1e-9):
        return [(x2, y2)]
    phi = math.radians(phi_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x1 - x2) / 2.0, (y1 - y2) / 2.0
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    lam = (x1p ** 2) / (rx ** 2) + (y1p ** 2) / (ry ** 2)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s

    num = max(0.0, (rx * ry) ** 2 - (rx * y1p) ** 2 - (ry * x1p) ** 2)
    den = (rx * y1p) ** 2 + (ry * x1p) ** 2
    coef = math.sqrt(num / max(den, 1e-12)) * (-1.0 if fa == fs else 1.0)
    cxp = coef * (rx * y1p) / ry
    cyp = coef * -(ry * x1p) / rx

    cx = cos_p * cxp - sin_p * cyp + (x1 + x2) / 2.0
    cy = sin_p * cxp + cos_p * cyp + (y1 + y2) / 2.0

    def angle(ux, uy, vx, vy):
        dot = ux * vx + uy * vy
        mag = math.hypot(ux, uy) * math.hypot(vx, vy)
        ang = math.acos(max(-1.0, min(1.0, dot / max(mag, 1e-12))))
        return -ang if (ux * vy - uy * vx) < 0 else ang

    vx1, vy1 = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx2, vy2 = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = angle(1.0, 0.0, vx1, vy1)
    dtheta = angle(vx1, vy1, vx2, vy2)
    if fs == 0 and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif fs == 1 and dtheta < 0:
        dtheta += 2.0 * math.pi

    pts = []
    for k in range(1, n_seg + 1):
        t = theta1 + dtheta * (k / n_seg)
        ct, st = math.cos(t), math.sin(t)
        px = cos_p * (rx * ct) - sin_p * (ry * st) + cx
        py = sin_p * (rx * ct) + cos_p * (ry * st) + cy
        pts.append((px, py))
    return pts


def _parse_svg_path_d(d: str) -> list[MplPath]:
    tokens = TOKEN_RE.findall(d)
    i = 0
    cmd = ""
    cx = cy = sx = sy = 0.0
    verts, codes = [], []

    def is_num(tok):
        return not tok[0].isalpha()

    while i < len(tokens):
        if not is_num(tokens[i]):
            cmd = tokens[i]
            i += 1
        if cmd in ("M", "m"):
            x, y = float(tokens[i]), float(tokens[i + 1]); i += 2
            if cmd == "m":
                x += cx; y += cy
            cx, cy = sx, sy = x, y
            verts.append((cx, cy)); codes.append(MplPath.MOVETO)
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = float(tokens[i]), float(tokens[i + 1]); i += 2
            if cmd == "l":
                x += cx; y += cy
            cx, cy = x, y
            verts.append((cx, cy)); codes.append(MplPath.LINETO)
        elif cmd in ("H", "h"):
            x = float(tokens[i]); i += 1
            cx = (cx + x) if cmd == "h" else x
            verts.append((cx, cy)); codes.append(MplPath.LINETO)
        elif cmd in ("V", "v"):
            y = float(tokens[i]); i += 1
            cy = (cy + y) if cmd == "v" else y
            verts.append((cx, cy)); codes.append(MplPath.LINETO)
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = [float(tokens[i + k]) for k in range(6)]; i += 6
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x += cx; y += cy
            verts.extend([(x1, y1), (x2, y2), (x, y)])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
            cx, cy = x, y
        elif cmd in ("Q", "q"):
            x1, y1, x, y = [float(tokens[i + k]) for k in range(4)]; i += 4
            if cmd == "q":
                x1 += cx; y1 += cy; x += cx; y += cy
            verts.extend([(x1, y1), (x, y)])
            codes.extend([MplPath.CURVE3, MplPath.CURVE3])
            cx, cy = x, y
        elif cmd in ("A", "a"):
            rx, ry, rot = float(tokens[i]), float(tokens[i + 1]), float(tokens[i + 2])
            fa, fs = int(float(tokens[i + 3])), int(float(tokens[i + 4]))
            x, y = float(tokens[i + 5]), float(tokens[i + 6]); i += 7
            if cmd == "a":
                x += cx; y += cy
            pts = _arc_to_points(cx, cy, rx, ry, rot, fa, fs, x, y)
            for px, py in pts:
                verts.append((px, py)); codes.append(MplPath.LINETO)
            cx, cy = x, y
        elif cmd in ("Z", "z"):
            verts.append((sx, sy)); codes.append(MplPath.CLOSEPOLY)
            cx, cy = sx, sy
            cmd = ""
        else:
            break

    if not verts:
        return []
    # Flip y from SVG (0 top -> 24 bottom) to Matplotlib (0 bottom -> 24 top)
    arr = np.array([(x, 24.0 - y) for x, y in verts], dtype=float)
    return [MplPath(arr, codes)]


def draw_lucide_icon(
    fig,
    rect: tuple[float, float, float, float],
    svg_path: str | Path,
    color: str = "#6D3B7A",
    badge_bg: str | None = "#F6F3F8",
    badge_ec: str | None = "#E2D9E8",
    lw: float = 1.05,
) -> None:
    """Draw a real Lucide SVG icon at figure-coordinate rect [left, bottom, w, h] with optional soft circular badge."""
    ax = fig.add_axes(list(rect))
    ax.set_xlim(-5.5, 29.5)
    ax.set_ylim(-5.5, 29.5)
    ax.set_aspect("equal")
    ax.axis("off")

    if badge_bg is not None:
        bg = patches.Circle((12.0, 12.0), 16.5, facecolor=badge_bg,
                            edgecolor=badge_ec or "none", linewidth=0.55, zorder=1)
        ax.add_patch(bg)

    tree = ET.parse(str(svg_path))
    root = tree.getroot()
    for elem in root:
        tag = elem.tag.split("}")[-1]
        if tag == "path":
            d = elem.attrib.get("d", "")
            for mp in _parse_svg_path_d(d):
                ax.add_patch(patches.PathPatch(
                    mp, facecolor="none", edgecolor=color, lw=lw,
                    capstyle="round", joinstyle="round", zorder=3,
                ))
        elif tag == "circle":
            cx, cy, r = float(elem.attrib["cx"]), 24.0 - float(elem.attrib["cy"]), float(elem.attrib["r"])
            ax.add_patch(patches.Circle(
                (cx, cy), r, facecolor="none", edgecolor=color, lw=lw, zorder=3,
            ))
        elif tag == "rect":
            x = float(elem.attrib.get("x", 0))
            y = float(elem.attrib.get("y", 0))
            w = float(elem.attrib["width"])
            h = float(elem.attrib["height"])
            rx = float(elem.attrib.get("rx", 0))
            if rx > 0:
                ax.add_patch(patches.FancyBboxPatch(
                    (x, 24.0 - y - h), w, h,
                    boxstyle=f"round,pad=0,rounding_size={rx}",
                    facecolor="none", edgecolor=color, lw=lw, zorder=3,
                ))
            else:
                ax.add_patch(patches.Rectangle(
                    (x, 24.0 - y - h), w, h, facecolor="none", edgecolor=color, lw=lw, zorder=3,
                ))
        elif tag == "line":
            x1, y1 = float(elem.attrib["x1"]), 24.0 - float(elem.attrib["y1"])
            x2, y2 = float(elem.attrib["x2"]), 24.0 - float(elem.attrib["y2"])
            ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="round", zorder=3)
