#!/usr/bin/env python3
"""Turn results/sweep.csv into the report tables (results/tables.md).

Values are quoted as `GB/s (ms)`; GB/s is effective bandwidth on the ideal
traffic (A + B + D bytes). Per-cell medians are the median across trials.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "results" / "sweep.csv"
CSV_EXTRA = ROOT / "results" / "sweep-extra.csv"

GB = 1e9


def load():
    frames = [pd.read_csv(CSV)]
    for extra in (CSV_EXTRA, ROOT / "results" / "sweep-cliff.csv"):
        if extra.exists():
            frames.append(pd.read_csv(extra))
    df = pd.concat(frames, ignore_index=True)
    # refused layouts carry no samples
    df = df[df["impl"] != "vecdot_refused"].copy()
    df["median_ms"] = pd.to_numeric(df["median_ms"], errors="coerce")
    df = df.dropna(subset=["median_ms"])
    med = (
        df.groupby(["case", "dtype", "p", "i", "t", "impl"])
        .agg(ms=("median_ms", "median"), lo=("median_ms", "min"), hi=("median_ms", "max"), bytes=("bytes", "first"), err=("err", "max"))
        .reset_index()
    )
    med["gbps"] = med["bytes"] / (med["ms"] * 1e-3) / GB
    med["spread"] = med["hi"] / med["lo"] - 1.0
    return df, med


def cell(row, col="gbps"):
    if row is None or (isinstance(row, float) and np.isnan(row)):
        return "—"
    if col == "gbps":
        return f"{row.gbps:5.0f} ({row.ms:7.3f})"
    return f"{row.ms:7.3f}"


def table(med, case, dtype, pvals, iv, impls):
    sub = med[(med.case == case) & (med.dtype == dtype)]
    if sub.empty:
        return []
    lines = []
    head = "| p \\ i | " + " | ".join(f"{im} " for im in impls) + "|"
    lines.append(head)
    lines.append("|---|" + "|".join(["---"] * len(impls)) + "|")
    for p in pvals:
        cells = []
        for im in impls:
            r = sub[(sub.p == p) & (sub.i == iv) & (sub.impl == im)]
            cells.append(cell(r.iloc[0]) if len(r) else "—")
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    return lines


def full_grid(med, case, dtype, impls):
    """One table per impl: rows p, columns i."""
    sub = med[(med.case == case) & (med.dtype == dtype)]
    if sub.empty:
        return []
    pvals = sorted(sub.p.unique())
    ivals = sorted(sub.i.unique())
    out = []
    for im in impls:
        s = sub[sub.impl == im]
        if s.empty:
            continue
        out.append(f"**{case} {dtype} {im}** (GB/s)")
        out.append("| p \\ i | " + " | ".join(str(i) for i in ivals) + " |")
        out.append("|---|" + "|".join(["---"] * len(ivals)) + "|")
        for p in pvals:
            row = []
            for i in ivals:
                r = s[(s.p == p) & (s.i == i)]
                row.append(f"{r.iloc[0].gbps:.0f}" if len(r) else "—")
            out.append(f"| {p} | " + " | ".join(row) + " |")
        out.append("")
    return out


def main():
    if not CSV.exists():
        sys.exit(f"missing {CSV}")
    raw, med = load()
    lines = ["# vecdot / cuTENSOR micro-benchmark tables", ""]

    # --- validation -------------------------------------------------------------
    lines += ["## Validation (worst normalized error, max over cells)", ""]
    bad = raw.groupby(["case", "dtype", "impl"]).err.max().reset_index()
    lines.append("| case | dtype | impl | worst err |")
    lines.append("|---|---|---|---|")
    for _, r in bad.iterrows():
        lines.append(f"| {r.case} | {r['dtype']} | {r.impl} | {r.err:.2e} |")
    refused = pd.read_csv(CSV)
    ref = refused[refused.impl == "vecdot_refused"]
    if len(ref):
        lines += ["", "Hand-kernel refusals:", ""]
        for _, r in ref.iterrows():
            lines.append(f"- `{r.case}` {r['dtype']} p={r.p} i={r.i}: refused (`pi,ip->p` with b stored (i,p))")
    lines.append("")

    # --- roofs ------------------------------------------------------------------
    lines += ["## Roofs", ""]
    lines.append("| cell | dtype | GB/s | ms | traffic |")
    lines.append("|---|---|---|---|---|")
    for case in ["dot1d", "triad"]:
        for dtype in ["f64", "f32"]:
            s = med[(med.case == case) & (med.dtype == dtype) & (med.impl.isin(["plan", "add_out"]))]
            for _, r in s.iterrows():
                shape = f"n={r.p}" if case == "dot1d" else f"{int(np.sqrt(r.p))}²"
                lines.append(f"| {case} {shape} | {dtype} | {r.gbps:.0f} | {r.ms:.3f} | {r.bytes/1e6:.0f} MB |")
    lines.append("")

    # --- diagonal table per case ------------------------------------------------
    diag = [256, 512, 1024, 2048]
    impls_all = ["einsum", "einsum_out", "plan", "vecdot", "vecdot_from", "vecdot_copy"]
    for case in ["c1", "c3", "c4", "c4v", "c2", "c2b"]:
        for dtype in ["f64", "f32"]:
            ims = [im for im in impls_all if not med[(med.case == case) & (med.dtype == dtype) & (med.impl == im)].empty]
            if not ims:
                continue
            lines.append(f"## {case} ({dtype}) — diagonal p=i")
            lines.append("")
            lines.append("| p | " + " | ".join(ims) + " |")
            lines.append("|---|" + "|".join(["---"] * len(ims)) + "|")
            for p in diag:
                row = []
                for im in ims:
                    s = med[(med.case == case) & (med.dtype == dtype) & (med.p == p) & (med.i == p) & (med.impl == im)]
                    row.append(cell(s.iloc[0]) if len(s) else "—")
                lines.append(f"| {p} | " + " | ".join(row) + " |")
            lines.append("")

    # --- full grid --------------------------------------------------------------
    lines += ["## Full grids (GB/s on ideal bytes)", ""]
    for case in ["c1", "c3", "c4", "c4v", "c2", "c2b"]:
        for dtype in ["f64", "f32"]:
            ims = [im for im in impls_all if not med[(med.case == case) & (med.dtype == dtype) & (med.impl == im)].empty]
            lines += full_grid(med, case, dtype, ims)
    lines += ["## dot1d", ""]
    for dtype in ["f64", "f32"]:
        ims = ["einsum", "einsum_out", "plan", "vecdot", "vecdot_from"]
        lines.append(f"| n | " + " | ".join(ims) + " |")
        lines.append("|---|" + "|".join(["---"] * len(ims)) + "|")
        for p in sorted(med[med.case == "dot1d"].p.unique()):
            row = []
            for im in ims:
                s = med[(med.case == "dot1d") & (med.dtype == dtype) & (med.p == p) & (med.impl == im)]
                row.append(cell(s.iloc[0]) if len(s) else "—")
            lines.append(f"| {p} | " + " | ".join(row) + " |")
        lines.append("")

    # --- extra cells ------------------------------------------------------------
    lines += ["## Extra cells (n_out-starved shapes)", ""]
    for case in ["c1x", "full"]:
        for dtype in ["f64", "f32"]:
            sub = med[(med.case == case) & (med.dtype == dtype)]
            if sub.empty:
                continue
            ims = [im for im in ["einsum", "einsum_out", "plan", "vecdot", "vecdot_from", "vecdot_copy"] if not sub[sub.impl == im].empty]
            lines.append(f"**{case} {dtype}** GB/s (ms)")
            lines.append("| p | i | " + " | ".join(ims) + " |")
            lines.append("|---|---|" + "|".join(["---"] * len(ims)) + "|")
            for (p, i), s2 in sub.groupby(["p", "i"]):
                row = []
                for im in ims:
                    r = s2[s2.impl == im]
                    row.append(cell(r.iloc[0]) if len(r) else "—")
                lines.append(f"| {p} | {i} | " + " | ".join(row) + " |")
            lines.append("")

    # --- front-end overhead -----------------------------------------------------
    lines += ["## One-time costs (ms)", ""]
    lines.append("| case | dtype | p | i | cold_einsum | plan_build |")
    lines.append("|---|---|---|---|---|---|")
    for (case, dtype, p, i), s in med.groupby(["case", "dtype", "p", "i"]):
        cold = s[s.impl == "cold_einsum"]
        build = s[s.impl == "plan_build"]
        if not len(cold) and not len(build):
            continue
        c = f"{cold.iloc[0].ms:.3f}" if len(cold) else "—"
        b = f"{build.iloc[0].ms:.3f}" if len(build) else "—"
        lines.append(f"| {case} | {dtype} | {p} | {i} | {c} | {b} |")
    lines.append("")

    # --- spread -----------------------------------------------------------------
    lines += ["## Measurement spread (max/min - 1.0 per cell across trials)", ""]
    g = med.groupby(["dtype", "impl"]).spread.median().reset_index()
    lines.append("| dtype | impl | median spread |")
    lines.append("|---|---|---|")
    for _, r in g.iterrows():
        lines.append(f"| {r['dtype']} | {r.impl} | {100*r.spread:.1f}% |")
    lines.append("")

    out = ROOT / "results" / "tables.md"
    out.write_text("\n".join(lines) + "\n")
    med.to_csv(ROOT / "results" / "medians.csv", index=False)
    print(f"wrote {out} ({len(lines)} lines) and results/medians.csv")


if __name__ == "__main__":
    main()
