#!/usr/bin/env python3
"""Render results/vecdot-bw.svg: bandwidth vs working set, and the n_out cliff.

Panel A uses the diagonal cells (p == i) plus the 1-D dot sizes and the
16 Mi-element c1 cells, so each series is monotone in working-set size.
"""

import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
frames = [pd.read_csv(ROOT / "results" / "sweep.csv")]
for extra in (ROOT / "results" / "sweep-extra.csv", ROOT / "results" / "sweep-cliff.csv"):
    if extra.exists():
        frames.append(pd.read_csv(extra))
df = pd.concat(frames, ignore_index=True)
df = df[df["impl"] != "vecdot_refused"]
df["median_ms"] = pd.to_numeric(df["median_ms"], errors="coerce")
med = (
    df.dropna(subset=["median_ms"])
    .groupby(["case", "dtype", "p", "i", "t", "impl"])
    .agg(ms=("median_ms", "median"), bytes=("bytes", "first"))
    .reset_index()
)
med["gbps"] = med["bytes"] / (med["ms"] * 1e-3) / 1e9
med["mb"] = med["bytes"] / 1e6

W, H = 1420, 680
COL = {"c1": "#1f6feb", "c3": "#d1541f", "dot1d": "#2f8f46"}
PLAN = "#555555"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def pts(case, imp, diagonal=False, p_min=0):
    s = med[(med.case == case) & (med.dtype == "f64") & (med.impl == imp)]
    if diagonal:
        s = s[s.p == s.i]
    s = s[s.p >= p_min]
    return sorted(zip(s.mb, s.gbps))


def poly(points, xf, yf, color, width, dash=None):
    d = " ".join(f"{xf(x):.1f},{yf(y):.1f}" for x, y in points)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da} stroke-linejoin="round"/>'


def dots(points, xf, yf, color, r=4.0):
    return "".join(f'<circle cx="{xf(x):.1f}" cy="{yf(y):.1f}" r="{r}" fill="{color}"/>' for x, y in points)


def text(x, y, s, size=13, anchor="start", color="#333", weight="normal"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="DejaVu Sans, Arial, sans-serif" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{esc(s)}</text>'


svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
svg.append(f'<rect width="{W}" height="{H}" fill="white"/>')

# ---------------------------------------------------------------- panel A
ax0, ax1, ay0, ay1 = 80, 700, 64, 500
x_lo, x_hi, y_hi = 1.0, 400.0, 1400.0


def ax(x):
    return ax0 + (math.log10(max(x, x_lo)) - math.log10(x_lo)) / (math.log10(x_hi) - math.log10(x_lo)) * (ax1 - ax0)


def ay(y):
    return ay1 - y / y_hi * (ay1 - ay0)


svg.append(f'<rect x="{ax0}" y="{ay0}" width="{ax1-ax0}" height="{ay1-ay0}" fill="#fbfbfb" stroke="#bbb"/>')
svg.append(f'<rect x="{ax0}" y="{ay0}" width="{ax(32)-ax0:.1f}" height="{ay1-ay0}" fill="#eef3fb"/>')
svg.append(text(ax(1.1), ay0 + 16, "L2-resident (< 32 MB)", 11, "start", "#4a6fa5"))
svg.append(text(ax(32) + 10, ay0 + 16, "DRAM-bound", 11, "start", "#4a6fa5"))
for gb in [0, 250, 500, 750, 1000, 1250]:
    y = ay(gb)
    svg.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" stroke="#e6e6e6"/>')
    svg.append(text(ax0 - 10, y + 4, str(gb), 12, "end", "#555"))
for mb in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    x = ax(mb)
    svg.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay1}" stroke="#eeeeee"/>')
    svg.append(text(x, ay1 + 18, str(mb), 12, "middle", "#555"))
svg.append(text((ax0 + ax1) / 2, ay1 + 40, "ideal traffic (MB, log scale)", 13, "middle"))
svg.append(f'<text x="24" y="{(ay0+ay1)/2:.0f}" font-family="DejaVu Sans, Arial, sans-serif" font-size="13" fill="#333" text-anchor="middle" transform="rotate(-90 24 {(ay0+ay1)/2:.0f})">effective GB/s (ideal bytes)</text>')
svg.append(text(ax0, ay0 - 16, "a. bandwidth vs working set (f64, diagonal p = i)", 15, "start", "#111", "bold"))

for yv, dash in [(350, "6 4"), (338, "2 3")]:
    y = ay(yv)
    svg.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax1}" y2="{y:.1f}" stroke="#999" stroke-width="1.2" stroke-dasharray="{dash}"/>')

series = [
    ("c1", "plan", False, "#1f6feb", None),
    ("c1", "vecdot_from", False, "#1f6feb", "6 4"),
    ("c3", "plan", False, "#d1541f", None),
    ("c3", "vecdot_from", False, "#d1541f", "6 4"),
    ("dot1d", "plan", False, "#2f8f46", None),
    ("dot1d", "vecdot_from", False, "#2f8f46", "6 4"),
]
handles = []
for case, imp, diag, color, dash in series:
    p = pts(case, imp)
    if case in ("c1", "c3"):
        p = pts(case, imp, diagonal=True)
        if case == "c1":
            p += pts("c1x", imp, p_min=64)
    svg.append(poly(p, ax, ay, color, 2.0, dash))
    svg.append(dots(p, ax, ay, color, 3.4))
    handles.append((case, imp, color, dash))

svg.append(text(ax(20), ay(72), "dot: hand 24 GB/s (one block)", 11, "start", "#2f8f46"))
svg.append(text(ax(1.06), ay(1215), "cache-resident: up to 1.34 TB/s", 11, "start", "#7a7a7a"))


# ---------------------------------------------------------------- panel B
bx0, bx1, by0, by1 = 830, 1380, 64, 500


def bx(n):
    return bx0 + math.log2(n) / 6.0 * (bx1 - bx0)


def by(v):
    return by1 - v / 400.0 * (by1 - by0)


svg.append(f'<rect x="{bx0}" y="{by0}" width="{bx1-bx0}" height="{by1-by0}" fill="#fbfbfb" stroke="#bbb"/>')
for gb in [0, 100, 200, 300, 400]:
    y = by(gb)
    svg.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx1}" y2="{y:.1f}" stroke="#e6e6e6"/>')
    svg.append(text(bx0 - 10, y + 4, str(gb), 12, "end", "#555"))
for n in [1, 2, 4, 8, 16, 32, 64]:
    x = bx(n)
    svg.append(f'<line x1="{x:.1f}" y1="{by0}" x2="{x:.1f}" y2="{by1}" stroke="#eeeeee"/>')
    svg.append(text(x, by1 + 18, str(n), 12, "middle", "#555"))
svg.append(text((bx0 + bx1) / 2, by1 + 40, "n_out (output elements, log scale)", 13, "middle"))
svg.append(text(bx0, by0 - 16, "b. c1 at fixed 16 Mi elements (268 MB f64): the output-tied grid", 15, "start", "#111", "bold"))

pp, hh = [], []
for n in [1, 2, 4, 8, 16, 32, 64]:
    i = (1 << 24) // n
    s = med[(med.case == "c1x") & (med.dtype == "f64") & (med.p == n) & (med.i == i) & (med.impl == "plan")]
    h = med[(med.case == "c1x") & (med.dtype == "f64") & (med.p == n) & (med.i == i) & (med.impl == "vecdot_from")]
    if len(s) and len(h):
        pp.append((n, s.iloc[0].gbps))
        hh.append((n, h.iloc[0].gbps))
svg.append(poly(pp, bx, by, PLAN, 2.0))
svg.append(poly(hh, bx, by, "#1f6feb", 2.0, "6 4"))
svg.append(dots(pp, bx, by, PLAN, 3.6))
svg.append(dots(hh, bx, by, "#1f6feb", 3.6))

svg.append(text(bx0 + 16, by0 + 20, "hand vecdot_from: 24 → 356 GB/s", 12, "start", "#1f6feb"))
svg.append(text(bx0 + 16, by0 + 40, "cuTENSOR plan: 349 → 357 GB/s", 12, "start", PLAN))
svg.append(text(bx(1.0), by1 - 6, "1 block", 11, "start", "#888"))
svg.append(text(bx(8) - 8, by1 - 6, "8 blocks", 11, "start", "#888"))
svg.append(text(bx(32) - 8, by1 - 6, "32+ blocks", 11, "start", "#888"))

# ---------------------------------------------------------------- legend
ly = 600
lx = ax0
svg.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+30}" y2="{ly}" stroke="{PLAN}" stroke-width="2.2"/>')
svg.append(text(lx + 38, ly + 5, "plan (held cuTENSOR plan)", 12))
svg.append(f'<line x1="{lx}" y1="{ly+22}" x2="{lx+30}" y2="{ly+22}" stroke="{PLAN}" stroke-width="2.2" stroke-dasharray="6 4"/>')
svg.append(text(lx + 38, ly + 27, "hand vecdot_from", 12))
for k, (label, color) in enumerate([("c1  pi,pi->p", COL["c1"]), ("c3  pi,pi->i", COL["c3"]), ("dot  i,i->", COL["dot1d"])]):
    x = lx + 300 + k * 150
    svg.append(f'<rect x="{x}" y="{ly-6}" width="12" height="12" fill="{color}"/>')
    svg.append(text(x + 18, ly + 4, label, 12))
svg.append(f'<line x1="{lx}" y1="{ly+44}" x2="{lx+30}" y2="{ly+44}" stroke="#999" stroke-width="1.2" stroke-dasharray="6 4"/>')
svg.append(text(lx + 38, ly + 49, "DRAM roof, read-2 (350)", 12))
svg.append(f'<line x1="{lx+300}" y1="{ly+44}" x2="{lx+330}" y2="{ly+44}" stroke="#999" stroke-width="1.2" stroke-dasharray="2 3"/>')
svg.append(text(lx + 338, ly + 49, "DRAM roof, 2R1W (338)", 12))

svg.append("</svg>")
out = ROOT / "results" / "vecdot-bw.svg"
out.write_text("\n".join(svg) + "\n")
print(f"wrote {out}")
