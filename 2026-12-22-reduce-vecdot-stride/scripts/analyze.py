#!/usr/bin/env python3
"""Aggregate raw benchmark CSVs into summary, comparison and markdown tables.

Reads:
    {prefix}_torch.csv, {prefix}_rstsr.csv          raw per-trial rows
    {prefix}_torch.checksum.csv, ...                optional checksum rows
Writes:
    {prefix}_summary.csv      aggregated per (section, lib, case, op, dtype, impl)
    {prefix}_comparison.csv   joined torch vs rstsr per (section, case, op, dtype)
    {prefix}_tables.md        markdown tables for notes/
    {prefix}_checksums.md     checksum comparison (if both checksum files exist)

Conventions (documented in notes/baseline.md):
  * headline time = median across trials of the per-trial median wall time;
  * torch primary impl: vecdot -> torch_mul_sum (natural logical alignment), with
    torch_vecdot (contract-last, as torch.linalg.vecdot forces) reported alongside;
    reductions -> torch (async tensor), full reductions also torch_item (sync);
    roofs -> torch;
  * "actual_bytes" is the expected DRAM traffic; "ideal_bytes" is the minimum
    traffic of a single-pass fused kernel; see bench_py/common.py;
  * roof reference: torch copy_inplace for composite torch vecdot, torch read_sum
    for reductions and rstsr vecdot, measured at 256 MiB/array for HBM-sized
    working sets and 32 MiB/array for L3-sized working sets (<= 64 MiB).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import statistics
import sys
from collections import defaultdict
from typing import Optional

ROOF_OPS = ["copy_inplace", "clone", "add_inplace", "add_alloc", "fill", "read_sum"]
FULL_OPS = {"d1_full", "c2d_full", "f2d_full", "gapped_full", "bc_full"}
L3_BYTES = 64 * 1024 * 1024


def float_or_nan(s: str) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def read_rows(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def section_of(op: str) -> str:
    if op == "vecdot":
        return "vecdot"
    if op in ROOF_OPS:
        return "roofs"
    return "reduction"


def load_cases(cases_dir: str):
    def lines(name):
        p = os.path.join(cases_dir, name)
        with open(p, encoding="utf-8") as fh:
            return [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]

    vecdot_expr = {ln.split("|")[0].strip(): ln.split("|")[1].strip() for ln in lines("vecdot.cases")}
    vecdot_ids = list(vecdot_expr)
    red_layouts = []
    red_shapes = {}
    for ln in lines("reduction_layouts.cases"):
        f = [x.strip() for x in ln.split("|")]
        red_layouts.append((f[0], f[3] == "all"))
        n = 1
        for d in f[1].split(","):
            n *= int(d)
        red_shapes[f[0]] = n
    red_ops = lines("reduction_ops.txt")
    roof_ids = []
    for ln in lines("roofs.cases"):
        f = [x.strip() for x in ln.split("|")]
        roof_ids.append((f[0], f[1], int(f[2]), f[3]))
    return vecdot_ids, vecdot_expr, red_layouts, red_shapes, red_ops, roof_ids


def aggregate(rows: list[dict]):
    agg = {}
    for r in rows:
        sec = section_of(r["op"])
        key = (sec, r["lib"], r["case"], r["op"], r["dtype"], r["impl"])
        a = agg.setdefault(
            key,
            {
                "meds": [],
                "mins": [],
                "errs": [],
                "shape_layout": r["shape/layout"],
                "ideal": int(r["ideal_bytes"]),
                "actual": int(r["actual_bytes"]),
                "n_trials": 0,
            },
        )
        a["n_trials"] += 1
        med = float_or_nan(r["median_us"])
        mn = float_or_nan(r["min_us"])
        err = r.get("err", "") or ""
        if err:
            a["errs"].append(err)
        elif not math.isnan(med) and not math.isnan(mn):
            a["meds"].append(med)
            a["mins"].append(mn)
        else:
            a["errs"].append("no timing")
    out = {}
    for key, a in agg.items():
        med = float(statistics.median(a["meds"])) if a["meds"] else None
        mn = float(min(a["mins"])) if a["mins"] else None
        err = ""
        if not a["meds"]:
            err = a["errs"][0] if a["errs"] else "error"
        out[key] = {
            "section": key[0],
            "lib": key[1],
            "case": key[2],
            "op": key[3],
            "dtype": key[4],
            "impl": key[5],
            "shape_layout": a["shape_layout"],
            "ideal_bytes": a["ideal"],
            "actual_bytes": a["actual"],
            "median_us": med,
            "min_us": mn,
            "n_trials": a["n_trials"],
            "n_ok": len(a["meds"]),
            "err": err,
        }
    return out


def gbps(nbytes: int, us: Optional[float]) -> Optional[float]:
    if us is None or us <= 0:
        return None
    return nbytes / (us * 1e-6) / 1e9


def fnum(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "-"
    return f"{x:.{nd}f}"


def short_err(err: str, limit: int = 150) -> str:
    if not err:
        return ""
    # keep the interesting tail of rstsr errors (after the last "Error::")
    t = err
    for marker in ("Error::UnImplemented : ", "Error::InvalidLayout : "):
        if marker in t:
            t = t.split(marker, 1)[1]
    t = t.replace(";", ",").strip()
    if t.startswith("Error { inner:"):
        t = t[len("Error { inner:") :].strip()
    return t[:limit]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="results/baseline")
    ap.add_argument("--cases-dir", default="cases")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    prefix = args.prefix
    title = args.title or os.path.basename(prefix)
    vecdot_ids, vecdot_expr, red_layouts, red_shapes, red_ops, roof_ids = load_cases(args.cases_dir)

    torch_rows = read_rows(f"{prefix}_torch.csv")
    rstsr_rows = read_rows(f"{prefix}_rstsr.csv")
    if not torch_rows and not rstsr_rows:
        sys.exit(f"no CSV data for prefix {prefix}")
    agg = aggregate(torch_rows + rstsr_rows)

    # ---------- roof table (torch is the reference; rstsr for cross-check) ----------
    roofs = {}  # (lib, op, dtype, size) -> gbps
    roof_us = {}
    for (sec, lib, case, op, dt, imp), a in agg.items():
        if sec != "roofs":
            continue
        m = re.search(r"n=(\d+)MiB", a["shape_layout"])
        size = int(m.group(1)) if m else None
        g = gbps(a["actual_bytes"], a["median_us"])
        roofs[(lib, op, dt, size)] = g
        roof_us[(lib, op, dt, size)] = a["median_us"]
    ref_roof = {(k[1], k[2], k[3]): v for k, v in roofs.items() if k[0] == "torch"}

    def pick_roof(lib: str, sec: str, op: str, dt: str, ideal: int, actual: int):
        """Return (roof_op, size, gbps) used as the % roof reference."""
        ws = max(ideal, actual)
        l3 = ws <= L3_BYTES
        if sec == "roofs":
            rop = op
            size = 256 if not l3 else 32
            # add-like L3 working sets: 3 x 32 MiB > 64 MiB -> use 16 MiB
            if l3 and rop in ("add_inplace", "add_alloc") and ws > 48 * 1024 * 1024:
                size = 16
        elif sec == "vecdot" and lib == "torch":
            rop = "copy_inplace"
            size = 256 if not l3 else 32
        else:
            rop = "read_sum"
            size = 256 if not l3 else 32
        return rop, size, ref_roof.get((rop, dt, size))

    # ---------- summary CSV ----------
    summary_cols = [
        "section", "lib", "case", "op", "dtype", "impl", "shape/layout", "median_us", "min_us",
        "n_trials", "n_ok", "ideal_bytes", "actual_bytes", "ideal_gbs", "actual_gbs", "roof_op",
        "roof_size_mib", "roof_gbs", "pct_roof", "err",
    ]
    with open(f"{prefix}_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(summary_cols)
        for key in sorted(agg, key=lambda k: (k[0], k[4], k[2], k[3], k[5])):
            a = agg[key]
            rop, rsize, rg = pick_roof(a["lib"], a["section"], a["op"], a["dtype"], a["ideal_bytes"], a["actual_bytes"])
            ig = gbps(a["ideal_bytes"], a["median_us"])
            ag = gbps(a["actual_bytes"], a["median_us"])
            pr = (ag / rg * 100.0) if (ag is not None and rg) else None
            w.writerow([
                a["section"], a["lib"], a["case"], a["op"], a["dtype"], a["impl"], a["shape_layout"],
                fnum(a["median_us"], 3), fnum(a["min_us"], 3), a["n_trials"], a["n_ok"],
                a["ideal_bytes"], a["actual_bytes"], fnum(ig, 1), fnum(ag, 1), rop,
                rsize if rsize else "", fnum(rg, 1), fnum(pr, 1), a["err"],
            ])

    # ---------- comparison rows ----------
    comp = []

    def get(sec, lib, case, op, dt, imp):
        return agg.get((sec, lib, case, op, dt, imp))

    def cmp_row(sec, case, op, dt, torch_impl, torch_alt_impl=None, note="", best_from_alt=True):
        t = get(sec, "torch", case, op, dt, torch_impl)
        ta = get(sec, "torch", case, op, dt, torch_alt_impl) if torch_alt_impl else None
        r = get(sec, "rstsr", case, op, dt, "rstsr")
        if best_from_alt:
            # torch best among available ok variants (primary + alternate)
            cands = [x["median_us"] for x in (t, ta) if x is not None and x["median_us"] is not None]
            tbest = min(cands) if cands else None
            # choose the alt impl name with the best time
            tbest_impl = None
            tbest_row = None
            for impl, row in ((torch_impl, t), (torch_alt_impl, ta)):
                if row is not None and row["median_us"] is not None:
                    if tbest is None or row["median_us"] <= tbest:
                        tbest = row["median_us"]
                        tbest_impl = impl
                        tbest_row = row
        else:
            # headline is the primary reference (full reductions: torch_item, i.e.
            # sync-to-scalar like rstsr's *_all_f); the async torch row is kept
            # as the alternate column only.
            tbest = t["median_us"] if t is not None else None
            tbest_impl = torch_impl if tbest is not None else None
            tbest_row = t
        trow = tbest_row or t or ta
        t_med = t["median_us"] if t is not None else None
        ta_med = ta["median_us"] if ta is not None else None
        r_med = r["median_us"] if r is not None else None
        ratio = (r_med / tbest) if (r_med is not None and tbest) else None
        ratio_primary = (r_med / t_med) if (r_med is not None and t_med) else None
        ideal = (r or t or ta)["ideal_bytes"]
        actual_t = (t or ta)["actual_bytes"] if (t or ta) else None
        actual_r = r["actual_bytes"] if r else None
        if sec == "roofs":
            m = re.search(r"n=(\d+)MiB", (r or t or ta)["shape_layout"])
            rsize = int(m.group(1)) if m else 256
            rop = op
            rg = ref_roof.get((op, dt, rsize))
            rop_t, rsize_t, rg_t = rop, rsize, rg
        else:
            rop, rsize, rg = pick_roof("rstsr", sec, op, dt, ideal, actual_r or ideal)
            rop_t, rsize_t, rg_t = pick_roof("torch", sec, op, dt, ideal, actual_t or ideal)
        r_ig = gbps(ideal, r_med)
        r_ag = gbps(actual_r or ideal, r_med)
        t_ig = gbps(ideal, tbest)
        t_ag = gbps(actual_t or ideal, tbest)
        r_pct = (r_ag / rg * 100.0) if (r_ag is not None and rg) else None
        t_pct = (t_ag / rg_t * 100.0) if (t_ag is not None and rg_t) else None
        err_t = (trow["err"] if trow else "") or (t["err"] if t else "") or (ta["err"] if ta else "")
        err_r = r["err"] if r else "MISSING"
        status = "ok"
        if err_r:
            status = "rstsr_err"
        elif err_t:
            status = "torch_err"
        comp.append({
            "section": sec,
            "case": case,
            "op": op,
            "dtype": dt,
            "shape/layout": (r or t or ta)["shape_layout"],
            "torch_primary_impl": torch_impl,
            "torch_primary_us": t_med,
            "torch_alt_impl": torch_alt_impl or "",
            "torch_alt_us": ta_med,
            "torch_best_impl": tbest_impl or "",
            "torch_best_us": tbest,
            "rstsr_us": r_med,
            "ratio_rstsr_over_torch_best": ratio,
            "ratio_rstsr_over_torch_primary": ratio_primary,
            "ideal_bytes": ideal,
            "actual_bytes_torch": actual_t,
            "actual_bytes_rstsr": actual_r,
            "torch_ideal_gbs": t_ig,
            "torch_actual_gbs": t_ag,
            "rstsr_ideal_gbs": r_ig,
            "rstsr_actual_gbs": r_ag,
            "ref_roof_op_rstsr": rop,
            "ref_roof_gbs_rstsr": rg,
            "rstsr_pct_roof": r_pct,
            "ref_roof_op_torch": rop_t,
            "ref_roof_gbs_torch": rg_t,
            "torch_pct_roof": t_pct,
            "status": status,
            "note": note,
            "torch_err": err_t,
            "rstsr_err": err_r,
        })

    for dt in ("f64", "f32"):
        for cid in vecdot_ids:
            cmp_row("vecdot", cid, "vecdot", dt, "torch_mul_sum", "torch_vecdot")
        for lid, is_full in red_layouts:
            for op in red_ops:
                cid = f"{op}_{lid}"
                if is_full:
                    cmp_row("reduction", cid, op, dt, "torch_item", "torch", best_from_alt=False)
                else:
                    cmp_row("reduction", cid, op, dt, "torch", None)
        for rid, rop, size, res in roof_ids:
            cmp_row("roofs", rid, rop, dt, "torch", None)

    comp_cols = list(comp[0].keys())
    with open(f"{prefix}_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=comp_cols)
        w.writeheader()
        for c in comp:
            w.writerow(c)

    # ---------- markdown tables ----------
    md = []
    md.append(f"# Benchmark tables: {title}\n")
    md.append("Generated by `scripts/analyze.py` from `{prefix}_{torch,rstsr}.csv`. "
              "Times are medians across trials of the per-trial median wall time. "
              "`ideal` = minimum single-pass DRAM traffic; `actual` = expected DRAM traffic of the "
              "measured implementation (torch vecdot materializes the broadcast product; torch "
              "`count_nonzero` adds two int64 temporaries). See `notes/baseline.md` for the full "
              "byte-accounting and timing protocol.\n".replace("{prefix}", prefix))

    md.append("## Bandwidth roofs\n")
    for dt in ("f64", "f32"):
        md.append(f"### {dt} — bandwidth roofs (MiB per array; GB/s = traffic / median time)\n")
        md.append("| op | size MiB | residency | torch µs | torch GB/s | rstsr µs | rstsr GB/s | rstsr/torch |")
        md.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
        for rid, rop, size, res in roof_ids:
            tu = roof_us.get(("torch", rop, dt, size))
            ru = roof_us.get(("rstsr", rop, dt, size))
            tg = roofs.get(("torch", rop, dt, size))
            rg = roofs.get(("rstsr", rop, dt, size))
            ratio = (ru / tu) if (ru and tu) else None
            md.append(f"| {rop} | {size} | {res} | {fnum(tu)} | {fnum(tg, 0)} | {fnum(ru)} | {fnum(rg, 0)} | {fnum(ratio, 2)} |")
        md.append("")
    md.append("Roof notes: 128–256 MiB/array copy/add/sum sustain ≈ 585–620 GB/s on the RX 9070 "
              "(GDDR6, 640 GB/s theoretical); 512 MiB/array suffers ~10–20% long-run droop. "
              "For working sets that fit the 64 MiB L3 (4–32 MiB/array, and the 64 MiB read-sum), "
              "read/fill kernels exceed the GDDR6 roof (L3-resident); small sizes are dominated by "
              "the ~2–4 µs launch floor. Roof rows are measured with explicit f64/f32 buffers.\n")

    # vecdot
    for dt in ("f64", "f32"):
        md.append(f"## Vecdot — {dt}\n")
        md.append("`torch_vecdot` = direct `torch.linalg.vecdot(a_v, b_v, dim=cpos)` on the aligned views "
                  "(no transposition); `torch_mul_sum` = `(a_v * b_v).sum(dim=cpos)`; `torch best` = faster "
                  "of the two. The common axis order keeps the first operand's logical order (views only, no "
                  "copies); the second operand is permuted/padded to align contracted and broadcast axes. "
                  "`ratio` = rstsr / torch best. `ideal GB/s` / `actual GB/s` use the byte model; "
                  "`%roof` compares rstsr actual GB/s with the read-sum roof (HBM 256 MiB or L3 32 MiB).\n")
        md.append("| case | expr | torch vecdot µs | torch mul+sum µs | torch best µs | rstsr µs | ratio | rstsr ideal GB/s | rstsr actual GB/s | %roof | status |")
        md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for c in [x for x in comp if x["section"] == "vecdot" and x["dtype"] == dt]:
            expr = vecdot_expr.get(c["case"], "")
            status = c["status"]
            if c["rstsr_us"] is None:
                status = "rstsr: " + short_err(c["rstsr_err"], 90)
            elif c["torch_best_us"] is None:
                status = "torch: " + short_err(c["torch_err"], 90)
            md.append(
                f"| {c['case']} | `{expr}` | {fnum(c['torch_primary_us'] if c['torch_primary_impl']=='torch_vecdot' else c['torch_alt_us'])} | "
                f"{fnum(c['torch_primary_us'] if c['torch_primary_impl']=='torch_mul_sum' else c['torch_alt_us'])} | "
                f"{fnum(c['torch_best_us'])} | {fnum(c['rstsr_us'])} | {fnum(c['ratio_rstsr_over_torch_best'], 2)} | "
                f"{fnum(c['rstsr_ideal_gbs'], 0)} | {fnum(c['rstsr_actual_gbs'], 0)} | {fnum(c['rstsr_pct_roof'], 0)} | {status} |"
            )
        md.append("")

    # reductions
    for dt in ("f64", "f32"):
        md.append(f"## Reductions — {dt}\n")
        md.append("Cell format: `torch µs / rstsr µs (rstsr/torch)`; for full reductions torch = "
                  "`torch_item` (sync to scalar, matching rstsr's `*_all_f`), while the async `torch` "
                  "row is in the CSV. `REF` = rstsr refused; `N/A` = torch cannot express; `ERR` = other error.\n")
        md.append("| layout | " + " | ".join(red_ops) + " |")
        md.append("| --- | " + " | ".join(["---:"] * len(red_ops)) + " |")
        for lid, is_full in red_layouts:
            cells = []
            for op in red_ops:
                cid = f"{op}_{lid}"
                rows = [x for x in comp if x["section"] == "reduction" and x["case"] == cid and x["dtype"] == dt]
                if not rows:
                    cells.append("-")
                    continue
                c = rows[0]
                t_us = c["torch_best_us"]
                r_us = c["rstsr_us"]
                if r_us is None and t_us is None:
                    cells.append("both ERR")
                elif r_us is None:
                    if c["rstsr_err"] == "MISSING":
                        cells.append("-")
                    elif "does not accept multiple dims" in (c["torch_err"] or ""):
                        cells.append("N/A")
                    else:
                        cells.append("REF")
                elif t_us is None:
                    cells.append("torch ERR")
                else:
                    cells.append(f"{fnum(t_us, 1)} / {fnum(r_us, 1)} ({fnum(c['ratio_rstsr_over_torch_best'], 2)})")
            md.append(f"| {lid} | " + " | ".join(cells) + " |")
        md.append("")

        # bandwidth/roof table for reductions
        md.append(f"### Reductions — {dt}: ideal/actual GB/s and % roof\n")
        md.append("| layout | op | torch µs | rstsr µs | rstsr ideal GB/s | rstsr actual GB/s | %roof | torch actual GB/s | torch %roof |")
        md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for lid, is_full in red_layouts:
            for op in red_ops:
                cid = f"{op}_{lid}"
                rows = [x for x in comp if x["section"] == "reduction" and x["case"] == cid and x["dtype"] == dt]
                if not rows:
                    continue
                c = rows[0]
                if c["rstsr_us"] is None and c["torch_best_us"] is None:
                    continue
                md.append(
                    f"| {lid} | {op} | {fnum(c['torch_best_us'])} | {fnum(c['rstsr_us'])} | "
                    f"{fnum(c['rstsr_ideal_gbs'], 0)} | {fnum(c['rstsr_actual_gbs'], 0)} | {fnum(c['rstsr_pct_roof'], 0)} | "
                    f"{fnum(c['torch_actual_gbs'], 0)} | {fnum(c['torch_pct_roof'], 0)} |"
                )
        md.append("")

    # refusals / errors
    md.append("## Refusals and errors\n")
    md.append("| section | case | dtype | torch | rstsr |")
    md.append("| --- | --- | --- | --- | --- |")
    for c in comp:
        if c["status"] == "ok" or c["status"] == "missing" or c["rstsr_err"] == "MISSING":
            continue
        tt = "ok" if c["torch_best_us"] is not None else short_err(c["torch_err"], 110)
        rr = "ok" if c["rstsr_us"] is not None else short_err(c["rstsr_err"], 160)
        md.append(f"| {c['section']} | {c['case']} | {c['dtype']} | {tt} | {rr} |")
    md.append("")

    # key bandwidth summary for vecdot
    md.append("## Vecdot bandwidth summary (torch composite vs rstsr)\n")
    md.append("| dtype | case | torch best µs | torch actual GB/s | torch %roof | rstsr µs | rstsr ideal GB/s | rstsr actual GB/s | rstsr %roof | ratio |")
    md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dt in ("f64", "f32"):
        for c in [x for x in comp if x["section"] == "vecdot" and x["dtype"] == dt]:
            if c["torch_best_us"] is None and c["rstsr_us"] is None:
                continue
            md.append(
                f"| {dt} | {c['case']} | {fnum(c['torch_best_us'])} | {fnum(c['torch_actual_gbs'], 0)} | "
                f"{fnum(c['torch_pct_roof'], 0)} | {fnum(c['rstsr_us'])} | {fnum(c['rstsr_ideal_gbs'], 0)} | "
                f"{fnum(c['rstsr_actual_gbs'], 0)} | {fnum(c['rstsr_pct_roof'], 0)} | {fnum(c['ratio_rstsr_over_torch_best'], 2)} |"
            )
    md.append("")
    with open(f"{prefix}_tables.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    # ---------- checksums ----------
    ck_t = read_rows(f"{prefix}_torch.checksum.csv")
    ck_r = read_rows(f"{prefix}_rstsr.checksum.csv")
    if ck_t and ck_r:
        for r in ck_t + ck_r:
            if r.get("status", "") == "":
                r["status"] = "ok"
        tmap = {(r["case"], r["op"], r["dtype"], r["impl"]): r for r in ck_t}
        rmap = {(r["case"], r["op"], r["dtype"], r["impl"]): r for r in ck_r}
        int_ops = {"argmax", "count_nonzero"}
        lines = ["# Checksum cross-check\n",
                 "Deterministic shared data (`bench_py/common.py::data_values` == `bench/src/spec.rs::data_f64`); "
                 "weighted checksums `sum(v*w)`, `scale=sum(|v|*w)`. Tolerance on `|s_t - s_r| / max(scale)`: "
                 "`1e-12` for integer-valued ops (`argmax`, `count_nonzero`; weighted sums are f64-rounded), "
                 "`1e-4` for f32 float outputs, `1e-9` for f64; full `sum` checksums are compared against "
                 "`n * 1e-6` (f32) / `n * 1e-12` (f64) to allow for accumulation over n cancelling terms.\n"]
        n_ok = n_bad = n_ref = n_notorch = 0
        bad = []
        for (case, op, dt, imp), r in sorted(rmap.items()):
            t = tmap.get((case, op, dt, "torch_mul_sum" if op == "vecdot" else "torch"))
            if t is None:
                # vecdot multi-axis: only torch_mul_sum; others: single torch impl
                t = tmap.get((case, op, dt, "torch"))
            if r["status"] != "ok" or r["checksum"] == "":
                n_ref += 1
                continue
            if t is None or t["status"] != "ok":
                n_notorch += 1
                continue
            st = float(r["checksum"])
            ss = float(r["scale"])
            tt = float(t["checksum"])
            ts = float(t["scale"])
            scale = max(abs(ss), abs(ts), 1.0)
            diff = abs(st - tt)
            is_full = t.get("out_shape", "") == "()"
            if op in int_ops:
                # integer-valued outputs; weighted sums are f64-rounded
                ok = diff <= 1e-12 * scale
                rel = diff / scale
            elif op == "sum" and is_full:
                # f32/f64 accumulation over n cancelling terms: compare against
                # n*eps*log2(n), not against the small residual sum (true f64 sum
                # of the shared f32 data is 0.50122 for n=16.7M; torch 0.5710,
                # rstsr 0.5085 are both f32-accumulation noise ~1e-8 of sum|v|).
                lid = case[len(op) + 1 :]
                n_terms = red_shapes.get(lid, 1)
                pass_abs = (1e-6 if dt == "f32" else 1e-12) * n_terms
                ok = diff <= pass_abs
                rel = diff / max(pass_abs, 1e-300)
            else:
                tol = 1e-4 if dt == "f32" else 1e-9
                ok = diff <= tol * scale
                rel = diff / scale
            if ok:
                n_ok += 1
            else:
                n_bad += 1
                bad.append((case, op, dt, st, tt, ss, ts, rel))
        lines.append(f"compared: {n_ok + n_bad} ok, {n_bad} mismatched; rstsr refused: {n_ref}; no torch reference: {n_notorch}\n")
        if bad:
            lines.append("| case | op | dtype | rstsr checksum | torch checksum | rel diff |")
            lines.append("| --- | --- | --- | ---: | ---: | ---: |")
            for x in bad:
                lines.append(f"| {x[0]} | {x[1]} | {x[2]} | {x[3]:.9e} | {x[4]:.9e} | {x[7]:.2e} |")
        with open(f"{prefix}_checksums.md", "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"checksums: {n_ok} ok, {n_bad} mismatched, {n_ref} rstsr refused, {n_notorch} no torch ref")

    print(f"wrote {prefix}_summary.csv, {prefix}_comparison.csv, {prefix}_tables.md")


if __name__ == "__main__":
    main()
