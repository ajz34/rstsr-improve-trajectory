#!/usr/bin/env python3
"""Merge the raw benchmark csv files into summary.csv and markdown tables."""

import csv
import glob
import os
import statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("RED_RAW", os.path.join(HERE, "results", "raw"))
OUT = os.environ.get("RED_OUT", os.path.join(HERE, "results"))

IMPL_ORDER = ["torch", "cupy_cub", "cupy_generic", "rstsr"]
CASE_ORDER = [
    "sum_full",
    "sum_ax1_c2d",
    "sum_ax0_c2d",
    "sum_ax1_f2d",
    "sum_ax0_f2d",
    "sum_ax1_c3d",
    "sum_ax1_f3d",
    "sum_ax1_c3d_copy",
    "sum_ax1_stride2",
    "sum_ax1_stride2_copy",
    "sum_ax0_c2d_short",
    "sum_ax1_c2d_short",
    "mean_ax1_c2d",
    "var_ax1_c2d",
    "var_ax0_c2d",
    "argmax_ax1_c2d",
    "argmax_ax0_c2d",
    "count_nonzero_ax1_c2d",
    "any_ax1_c2d",
    "sum_ax1_small",
]


def read_rows():
    rows = []
    for path in sorted(glob.glob(os.path.join(RAW, "*.csv"))):
        with open(path) as fh:
            for r in csv.DictReader(fh):
                r["median_ms"] = float(r["median_ms"])
                r["ideal_bytes"] = int(r["ideal_bytes"])
                r["actual_bytes"] = int(r["actual_bytes"])
                r["trial"] = int(r["trial"])
                r["src"] = os.path.basename(path)
                rows.append(r)
    return rows


def main():
    rows = read_rows()
    # median across trials per (impl, case, dtype)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["impl"], r["case"], r["dtype"])].append(r)

    cells = {}
    meta = {}
    for key, rs in groups.items():
        ok = [r["median_ms"] for r in rs if r["err"] == "" and r["median_ms"] == r["median_ms"]]
        err = next((r["err"] for r in rs if r["err"]), "")
        if ok:
            cells[key] = statistics.median(ok)
        else:
            cells[key] = float("nan")
        meta[key] = (rs[0], err)

    # summary.csv, one row per (impl, case, dtype)
    lines = ["impl,case,op,dtype,order,shape,axis,median_ms,ideal_bytes,actual_bytes,eff_gbps,act_gbps,err"]
    for key in sorted(cells, key=lambda k: (k[0], k[2], CASE_ORDER.index(k[1]) if k[1] in CASE_ORDER else 99)):
        impl, case, dtype = key
        r, err = meta[key]
        ms = cells[key]
        ib, ab = r["ideal_bytes"], r["actual_bytes"]
        eff = ib / (ms * 1e6) if ms == ms else float("nan")
        act = ab / (ms * 1e6) if ms == ms else float("nan")
        lines.append(
            f"{impl},{case},{r['op']},{dtype},{r['order']},{r['shape']},{r['axis']},"
            f"{ms:.6f},{ib},{ab},{eff:.1f},{act:.1f},{err.replace(',', ';')}"
        )
    with open(os.path.join(OUT, "summary.csv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    def cell(impl, case, dtype, show_gbps=True):
        k = (impl, case, dtype)
        if k not in cells:
            return "-"
        ms = cells[k]
        if ms != ms:
            return "refused"
        r, _ = meta[k]
        if show_gbps:
            return f"{ms:.3f} ({r['ideal_bytes'] / (ms * 1e6):.0f})"
        return f"{ms:.3f}"

    def table(dtype, impls, cases, show_gbps=True):
        head = "| case | " + " | ".join(impls) + " |"
        sep = "|---" * (len(impls) + 1) + "|"
        out = [head, sep]
        for c in cases:
            row = [f"`{c}`"] + [cell(i, c, dtype, show_gbps) for i in impls]
            out.append("| " + " | ".join(row) + " |")
        return "\n".join(out)

    main_cases = [c for c in CASE_ORDER if not c.endswith("_copy")]
    copy_cases = [c for c in CASE_ORDER if c.endswith("_copy")]

    md = []
    md.append("# Reduction benchmark summary\n")
    md.append("Cells are **median wall time in ms (effective GB/s on ideal traffic)**. "
              "Effective GB/s uses the ideal byte count, so a two-pass var/std shows half its real bandwidth; "
              "`actual_bytes` in `summary.csv` carries the real traffic.\n")
    for dtype in ("f64", "f32"):
        md.append(f"## {dtype}\n")
        md.append(table(dtype, IMPL_ORDER, main_cases) + "\n")
        if copy_cases:
            md.append(f"### {dtype}: refusal workarounds (rstsr only)\n")
            md.append(table(dtype, ["rstsr"], copy_cases) + "\n")

    # ratios vs torch for served cases
    for dtype in ("f64", "f32"):
        md.append(f"## rstsr / torch ratio ({dtype}, ms; <1 is faster)\n")
        md.append("| case | torch ms | rstsr ms | ratio |")
        md.append("|---|---|---|---|")
        for c in main_cases:
            t = cells.get(("torch", c, dtype), float("nan"))
            sv = cells.get(("rstsr", c, dtype), float("nan"))
            if t == t and sv == sv:
                md.append(f"| `{c}` | {t:.3f} | {sv:.3f} | {sv / t:.2f} |")
        md.append("")
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
