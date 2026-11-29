#!/usr/bin/env python3
"""Print the compact report tables (markdown) used in README.md."""

from pathlib import Path

import numpy as np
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
    .agg(ms=("median_ms", "median"), bytes=("bytes", "first"), err=("err", "max"))
    .reset_index()
)
med["gbps"] = med["bytes"] / (med["ms"] * 1e-3) / 1e9

IMPS = ["einsum", "einsum_out", "plan", "vecdot", "vecdot_from", "vecdot_copy"]
NAMES = {
    "einsum": "einsum(alloc)",
    "einsum_out": "einsum(out)",
    "plan": "plan",
    "vecdot": "vecdot(alloc)",
    "vecdot_from": "vecdot_from",
    "vecdot_copy": "copy+vecdot",
}


def val(case, dtype, p, i, imp, field="gbps"):
    s = med[(med.case == case) & (med.dtype == dtype) & (med.p == p) & (med.i == i) & (med.impl == imp)]
    if not len(s):
        return None
    r = s.iloc[0]
    return r[field]


def show(case, dtype, p, i, imp):
    g = val(case, dtype, p, i, imp)
    if g is None:
        return "—"
    return f"{g:.0f} ({val(case, dtype, p, i, imp, 'ms'):.3f})"


def block(title, p, i):
    out = [f"## {title} (p={p}, i={i})", ""]
    for dtype in ["f64", "f32"]:
        cases = ["c1", "c3", "c4", "c4v", "c2", "c2b"]
        present = [im for im in IMPS if any(not med[(med.case == c) & (med.dtype == dtype) & (med.p == p) & (med.i == i) & (med.impl == im)].empty for c in cases)]
        out.append(f"**{dtype}** — GB/s (ms)")
        out.append("| case | " + " | ".join(NAMES[im] for im in present) + " |")
        out.append("|---|" + "|".join(["---"] * len(present)) + "|")
        for c in cases:
            row = [show(c, dtype, p, i, im) for im in present]
            out.append(f"| {c} | " + " | ".join(row) + " |")
        out.append("")
    return out


lines = []
lines += block("DRAM-bound diagonal", 2048, 2048)
lines += block("L2/mid diagonal", 1024, 1024)
lines += block("Small diagonal", 256, 256)

# n_out-starved cells
lines += ["## n_out-starved cells", ""]
lines.append("| case | dtype | p | i | bytes | plan | vecdot_from |")
lines.append("|---|---|---|---|---|---|---|")
rows = [
    ("dot1d", 1 << 16, 0),
    ("dot1d", 1 << 18, 0),
    ("dot1d", 1 << 20, 0),
    ("dot1d", 1 << 22, 0),
    ("dot1d", 1 << 23, 0),
    ("dot1d", 1 << 24, 0),
    ("c1x", 64, 262144),
    ("c1x", 512, 32768),
    ("c1x", 32768, 512),
    ("c1x", 262144, 64),
    ("full", 2048, 2048),
]
for dtype in ["f64", "f32"]:
    for case, p, i in rows:
        b = val(case, dtype, p, i, "plan", "bytes")
        if b is None:
            continue
        lines.append(
            f"| {case} | {dtype} | {p} | {i} | {b/1e6:.0f} MB | {show(case, dtype, p, i, 'plan')} | {show(case, dtype, p, i, 'vecdot_from')} |"
        )
lines.append("")
lines.append("For `full`, `p=i=2048` and the output is rank 0 (one output).")
lines.append("")

# n_out cliff
lines += ["## n_out cliff (c1, n = 16 Mi elements, DRAM)", ""]
lines.append("| n_out | dtype | plan GB/s | vecdot_from GB/s | plan ms | vecdot_from ms | ratio |")
lines.append("|---|---|---|---|---|---|---|")
for dtype in ["f64", "f32"]:
    for p in [1, 2, 4, 8, 16, 32, 64]:
        i = (1 << 24) // p
        a = val("c1x", dtype, p, i, "plan")
        b = val("c1x", dtype, p, i, "vecdot_from")
        if a is None or b is None:
            continue
        lines.append(
            f"| {p} | {dtype} | {a:.0f} | {b:.0f} | {val('c1x',dtype,p,i,'plan','ms'):.3f} | {val('c1x',dtype,p,i,'vecdot_from','ms'):.3f} | {b/a:.2f}× |"
        )
lines.append("")

# overhead
lines += ["## Engine front-end (p=i=256 and 2048)", ""]
lines.append("| case | dtype | p | einsum | einsum_out | plan | cold_einsum | plan_build |")
lines.append("|---|---|---|---|---|---|---|---|")
for dtype in ["f64", "f32"]:
    for case, p in [("c1", 256), ("c1", 2048), ("c2", 256), ("c2", 2048)]:
        i = p
        cold = med[(med.case == case) & (med.dtype == dtype) & (med.p == p) & (med.i == i) & (med.impl == "cold_einsum")]
        build = med[(med.case == case) & (med.dtype == dtype) & (med.p == p) & (med.i == i) & (med.impl == "plan_build")]
        c = f"{cold.iloc[0].ms:.3f}" if len(cold) else "—"
        bb = f"{build.iloc[0].ms:.3f}" if len(build) else "—"
        lines.append(
            f"| {case} | {dtype} | {p} | {show(case,dtype,p,i,'einsum')} | {show(case,dtype,p,i,'einsum_out')} | {show(case,dtype,p,i,'plan')} | {c} | {bb} |"
        )
lines.append("")

# roofs
lines += ["## Roofs", ""]
lines.append("| cell | dtype | GB/s | ms | ideal bytes |")
lines.append("|---|---|---|---|---|")
for case, n in [("dot1d", 1 << 20), ("dot1d", 1 << 23), ("dot1d", 1 << 24)]:
    for dtype in ["f64", "f32"]:
        b = val(case, dtype, n, 0, "plan", "bytes")
        if b is None:
            continue
        lines.append(f"| dot1d n={n} | {dtype} | {val(case,dtype,n,0,'plan'):.0f} | {val(case,dtype,n,0,'plan','ms'):.3f} | {b/1e6:.0f} MB |")
for dtype in ["f64", "f32"]:
    lines.append(
        f"| triad 2048² | {dtype} | {val('triad',dtype,2048*2048,0,'add_out'):.0f} | {val('triad',dtype,2048*2048,0,'add_out','ms'):.3f} | {val('triad',dtype,2048*2048,0,'add_out','bytes')/1e6:.0f} MB |"
    )
lines.append("")

# ratios at DRAM
lines += ["## hand vs cuTENSOR at p=i=2048", ""]
lines.append("| case | dtype | plan GB/s | vecdot_from GB/s | ratio |")
lines.append("|---|---|---|---|---|")
for dtype in ["f64", "f32"]:
    for case in ["c1", "c3", "c4v", "c4"]:
        p = 2048
        hand = "vecdot_copy" if case == "c4" else "vecdot_from"
        a = val(case, dtype, p, p, "plan")
        b = val(case, dtype, p, p, hand)
        if a is None or b is None:
            continue
        lines.append(f"| {case} | {dtype} | {a:.0f} | {b:.0f} | {b/a:.2f}× |")
lines.append("")

out = ROOT / "results" / "report-tables.md"
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
