#!/usr/bin/env python3
"""Compare two analyzed labels (baseline vs candidate): medians, ratios, refusals.

Usage: compare_labels.py --base results/baseline --cand results/candidate --out results/candidate_vs_baseline.md
"""
import argparse
import csv
import math
from collections import Counter, defaultdict


def load(path):
    rows = list(csv.DictReader(open(path)))
    return {(r["section"], r["case"], r["op"], r["dtype"]): r for r in rows}


def fnum(s):
    if s in ("", None, "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def short(s, n=64):
    s = (s or "").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def gm(vals):
    vals = [v for v in vals if v and v > 0]
    return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/baseline")
    ap.add_argument("--cand", default="results/candidate")
    ap.add_argument("--out", default="results/candidate_vs_baseline.md")
    a = ap.parse_args()
    B = load(a.base + "_comparison.csv")
    C = load(a.cand + "_comparison.csv")
    keys = sorted(C)
    out = ["# Candidate vs baseline (medians, µs)\n"]
    out.append("`torch` = best torch reference; `base`/`cand` = rstsr median; `b/t`, `c/t` = rstsr/torch; "
               "`c/b` = candidate/baseline (lower is better). Only cases where at least one of base/cand is ok.\n")

    for sec in ("vecdot", "reduction"):
        out.append(f"\n## {sec}\n")
        for dt in ("f64", "f32"):
            out.append(f"\n### {sec} — {dt}\n")
            if sec == "vecdot":
                out.append("| case | expr | torch | base | cand | b/t | c/t | c/b | cand ideal GB/s | cand %roof | note |")
                out.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
            else:
                out.append("| layout | op | torch | base | cand | b/t | c/t | c/b | cand ideal GB/s | cand %roof | note |")
                out.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
            for k in keys:
                if k[0] != sec or k[3] != dt:
                    continue
                b, c = B[k], C[k]
                tb, tc = fnum(c["torch_best_us"]), fnum(c["torch_best_us"])
                rb, rc = fnum(b["rstsr_us"]), fnum(c["rstsr_us"])
                if rb is None and rc is None and tb is None:
                    continue
                rt = fnum(c["ratio_rstsr_over_torch_best"])
                rbt = fnum(b["ratio_rstsr_over_torch_best"])
                cb = (rc / rb) if (rc and rb) else None
                def fmt(x, n=1, pct=False):
                    return "-" if x is None else (f"{x*100:.0f}%" if pct else f"{x:.{n}f}")
                note = []
                if rb is None:
                    note.append("new" if rc is not None else "")
                if tb is None and rc is not None:
                    note.append("no torch ref")
                if c["status"] != "ok" and rc is not None:
                    note.append("torch err")
                if rc is None and c["rstsr_err"]:
                    note.append("cand REF: " + short(c["rstsr_err"], 70))
                elif rb is None and b["rstsr_err"]:
                    pass
                if sec == "vecdot":
                    out.append(f"| {k[1]} | {short(c['shape/layout'], 34)} | {fmt(tb)} | {fmt(rb)} | {fmt(rc)} | {fmt(rbt,2)} | {fmt(rt,2)} | {fmt(cb,2)} | {fmt(fnum(c['rstsr_ideal_gbs']),0)} | {fmt(fnum(c['rstsr_pct_roof']),0,True)} | {'; '.join(n for n in note if n)} |")
                else:
                    out.append(f"| {k[1]} | {k[2]} | {fmt(tb)} | {fmt(rb)} | {fmt(rc)} | {fmt(rbt,2)} | {fmt(rt,2)} | {fmt(cb,2)} | {fmt(fnum(c['rstsr_ideal_gbs']),0)} | {fmt(fnum(c['rstsr_pct_roof']),0,True)} | {'; '.join(n for n in note if n)} |")

    # summary
    out.append("\n## Summary\n")
    for sec in ("vecdot", "reduction"):
        for dt in ("f64", "f32"):
            def stats(D, label):
                errs = sum(1 for k, r in D.items() if k[0] == sec and k[3] == dt and r["rstsr_us"] == "")
                ok = [(k, r) for k, r in D.items() if k[0] == sec and k[3] == dt and r["rstsr_us"] != ""]
                rr = [fnum(r["ratio_rstsr_over_torch_best"]) for _, r in ok if fnum(r["ratio_rstsr_over_torch_best"])]
                wins = sum(1 for x in rr if x < 1.0)
                return len(ok), errs, wins, gm(rr)
            nb, eb, wb, gb = stats(B, "base")
            nc, ec, wc, gc = stats(C, "cand")
            out.append(f"- {sec} {dt}: baseline ok {nb} (refused {eb}, faster-than-torch {wb}, geomean ratio {gb:.2f}); candidate ok {nc} (refused {ec}, faster-than-torch {wc}, geomean ratio {gc:.2f})")
    out.append("\n## Candidate regressions vs baseline (>15% slower, both ok)\n")
    for sec in ("vecdot", "reduction"):
        out.append(f"\n### {sec}\n")
        out.append("| case | op | dtype | torch | base | cand | c/b |")
        out.append("| --- | --- | --- | ---: | ---: | ---: | ---: |")
        regs = []
        for k in keys:
            if k[0] != sec:
                continue
            rb, rc = fnum(B[k]["rstsr_us"]), fnum(C[k]["rstsr_us"])
            if rb and rc and rc > 1.15 * rb:
                regs.append((rc / rb, k))
        for r, k in sorted(regs, reverse=True):
            out.append(f"| {k[1]} | {k[2]} | {k[3]} | {fnum(C[k]['torch_best_us']) or 0:.1f} | {fnum(B[k]['rstsr_us']):.1f} | {fnum(C[k]['rstsr_us']):.1f} | {r:.2f} |")
        if not regs:
            out.append("| (none) | | | | | | |")
    with open(a.out, "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
