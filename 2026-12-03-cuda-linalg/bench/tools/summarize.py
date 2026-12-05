#!/usr/bin/env python
"""Tables of one phase-7 run (see run_all.sh): the criterion medians of the
Rust bench, the PyTorch/CuPy references, the CPU column, the derived rates and
the GPU clock per case.

    python tools/summarize.py results/run-2026-12-05 > results/run-2026-12-05/summary.md
"""

import glob
import json
import os
import statistics
import sys

SIZES = (256, 1024, 4096)


def fmt_ms(v):
    """Milliseconds to three significant digits; microseconds below 1 ms."""
    if v is None:
        return "—"
    if v < 1.0:
        return f"{v * 1000:.3g} µs"
    return f"{v:.3g} ms"


def fmt_ratio(v):
    return "—" if v is None else f"{v:.2f}×"


def fmt_rate(flops, ms):
    return "—" if not ms else f"{flops / (ms * 1e-3) / 1e12:.3g} TF"


def load_rust(run):
    """(device, dtype, case) -> stats, from criterion's new/estimates.json."""
    out = {}
    for path in glob.glob(os.path.join(run, "criterion", "**", "new", "estimates.json"), recursive=True):
        d = os.path.dirname(path)
        full = json.load(open(os.path.join(d, "benchmark.json")))["group_id"]
        sample = json.load(open(os.path.join(d, "sample.json")))
        est = json.load(open(path))
        dev, dtype, *case = full.split("/")
        out[(dev, dtype, "/".join(case))] = {
            "median_ms": est["median"]["point_estimate"] / 1e6,
            "mad_ms": est["median_abs_dev"]["point_estimate"] / 1e6,
            "mean_ms": est["mean"]["point_estimate"] / 1e6,
            "calls": int(sum(sample["iters"])),
        }
    return out


def load_refs(run):
    """(source, dtype, case) -> median ms; source = torch | cupy | cupy_ignore."""
    out, versions = {}, {}
    for path in glob.glob(os.path.join(run, "ref-*-*.json")):
        name = os.path.basename(path)[len("ref-"):-len(".json")]
        backend, err = name.split("-", 1)
        data = json.load(open(path))
        if data.get("quick"):
            continue
        versions[backend] = data.get("version")
        source = backend if err == "default" else f"{backend}_{err}"
        for key, st in data["cases"].items():
            dtype, *case = key.split("/")
            out[(source, dtype, "/".join(case))] = st["median_ms"]
    return out, versions


def load_clocks(run):
    """case label -> (SM MHz min/median/max, median power W, max temperature, samples)."""
    markers_path, clocks_path = os.path.join(run, "markers.csv"), os.path.join(run, "clocks.csv")
    if not (os.path.exists(markers_path) and os.path.exists(clocks_path)):
        return {}
    markers = []
    for line in open(markers_path):
        parts = line.strip().split(",", 1)
        if len(parts) == 2:
            markers.append((int(parts[0]), parts[1]))
    markers.sort()
    # consecutive repeats of one label are the same case (one marker per sample)
    deduped = []
    for t, label in markers:
        if not deduped or deduped[-1][1] != label:
            deduped.append((t, label))
    markers = deduped
    samples = []
    for line in open(clocks_path):
        parts = line.strip().split(",")
        if len(parts) >= 6:
            samples.append((int(parts[0]), float(parts[2]), float(parts[3]), float(parts[4])))
    samples.sort()
    out = {}
    for i, (t0, label) in enumerate(markers):
        t1 = markers[i + 1][0] if i + 1 < len(markers) else t0 + 1000
        win = [s for s in samples if t0 <= s[0] < t1]
        if win:
            sm = [s[1] for s in win]
            out[label] = (f"{min(sm):.0f}/{statistics.median(sm):.0f}/{max(sm):.0f}",
                          f"{statistics.median(s[2] for s in win):.0f}",
                          f"{max(s[3] for s in win):.0f}", len(win))
    return out


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("results/run-*"))[-1]
    rust, (refs, versions), clocks = load_rust(run), load_refs(run), load_clocks(run)
    print(f"<!-- tools/summarize.py {run} -->\n")

    def R(dev, dtype, case):
        return rust.get((dev, dtype, case))

    def ref(source, dtype, case):
        return refs.get((source, dtype, case))

    def rust_cell(st):
        return "—" if st is None else f"{fmt_ms(st['median_ms'])} ± {fmt_ms(st['mad_ms'])}"

    # ---------------------------------------------------------------- GPU table
    print("## CUDA against PyTorch and CuPy\n")
    print("Median of the timed calls (Rust: ± the median absolute deviation). PyTorch and CuPy "
          "always allocate the factor or the solution, which the `from a view` column matches.\n")
    print(f"| dtype | case | rstsr in place | rstsr from a view | rstsr off-order view | "
          f"PyTorch {versions.get('torch', '')} | CuPy {versions.get('cupy', '')} | "
          "CuPy `linalg='ignore'` | rstsr / PyTorch |")
    print("|---|---|---|---|---|---|---|---|---|")

    def row(dtype, label, variants, ref_case, compare):
        cells = [rust_cell(R("cuda", dtype, c)) for c in variants]
        t = ref("torch", dtype, ref_case) if ref_case else None
        c1 = ref("cupy", dtype, ref_case) if ref_case else None
        c2 = ref("cupy_ignore", dtype, ref_case) if ref_case else None
        ours = R("cuda", dtype, compare)
        ratio = ours["median_ms"] / t if (ours and t) else None
        print(f"| {dtype} | {label} | " + " | ".join(cells) + f" | {fmt_ms(t)} | {fmt_ms(c1)} | {fmt_ms(c2)} | {fmt_ratio(ratio)} |")

    for dtype in ("f32", "f64"):
        row(dtype, "matmul, n = 4096", ["matmul/n4096", None, None], "matmul/n4096", "matmul/n4096")
        for n in SIZES:
            row(dtype, f"cholesky, n = {n}",
                [f"cholesky/in_place/n{n}", f"cholesky/read_only/n{n}", f"cholesky/off_order/n{n}"],
                f"cholesky/read_only/n{n}", f"cholesky/read_only/n{n}")
        for rhs in (32, 4096):
            row(dtype, f"solve_triangular, n = 4096, {rhs} columns",
                [f"solve_triangular/in_place/n4096/rhs{rhs}", f"solve_triangular/read_only/n4096/rhs{rhs}", None],
                f"solve_triangular/read_only/n4096/rhs{rhs}", f"solve_triangular/read_only/n4096/rhs{rhs}")
        for m in (16, 64):
            row(dtype, f"cho_factor, stack 1000 × {m} × {m}", [f"cho_factor/stack_1000x{m}", None, None],
                f"cho_factor/stack_1000x{m}", f"cho_factor/stack_1000x{m}")

    # ---------------------------------------------------------------- CPU table
    print("\n## CUDA against the CPU OpenBLAS device of the same build\n")
    print("In-place forms (median): the library call plus the entry's own kernels.\n")
    print("| dtype | case | CUDA | CPU OpenBLAS | CPU / CUDA |")
    print("|---|---|---|---|---|")
    order = {"matmul": 0, "cho_factor": 1, "cholesky": 2, "solve_triangular": 3}
    for dtype in ("f32", "f64"):
        for (dev, dt, case) in sorted(rust, key=lambda x: (order.get(x[2].split("/")[0], 9), x[2])):
            if dev != "cuda" or dt != dtype or any(k in case for k in ("read_only", "off_order", "_enqueue", "stack_16x")):
                continue
            g, c = R("cuda", dtype, case), R("cpu", dtype, case)
            if c:
                print(f"| {dtype} | `{case}` | {fmt_ms(g['median_ms'])} | {fmt_ms(c['median_ms'])} | "
                      f"{fmt_ratio(c['median_ms'] / g['median_ms'])} |")

    # ---------------------------------------------------------------- the stack loop
    print("\n## The entry loop over a stack: time per matrix\n")
    print("A stack of 1000 matrices, the call closed by the sync, against the entry's enqueue "
          "time on a stack of 16 (the host cost; the launch queue never fills there).\n")
    print("| dtype | m | call, µs per matrix | enqueue, µs per matrix | beyond the host, µs | PyTorch batched, µs per matrix | loop / batched |")
    print("|---|---|---|---|---|---|---|")
    for dtype in ("f32", "f64"):
        for m in (16, 64):
            a, b = R("cuda", dtype, f"cho_factor/stack_1000x{m}"), R("cuda", dtype, f"cho_factor/stack_16x{m}_enqueue")
            t = ref("torch", dtype, f"cho_factor/stack_1000x{m}")
            if not (a and b):
                continue
            call, host = a["median_ms"] * 1000 / 1000, b["median_ms"] * 1000 / 16
            batched = t * 1000 / 1000 if t else None  # ms per 1000 matrices -> us per matrix
            print(f"| {dtype} | {m} | {call:.1f} | {host:.1f} | {call - host:.1f} | "
                  f"{batched:.3g} | {fmt_ratio(call / batched if batched else None)} |")

    # ---------------------------------------------------------------- rates
    print("\n## Rates from the medians\n")
    print("matmul 2n³, potrf n³/3, trsm 2n²·(columns) flops; the PyTorch column is its "
          "allocating `cholesky` / `solve_triangular`.\n")
    print("| case | CUDA f32 | CUDA f64 | CPU f32 | CPU f64 | PyTorch f32 | PyTorch f64 |")
    print("|---|---|---|---|---|---|---|")
    rate_rows = [("matmul/n4096", 2 * 4096**3)] + [(f"cholesky/in_place/n{n}", n**3 / 3) for n in SIZES] + [
        (f"cho_factor/stack_1000x{m}", 1000 * m**3 / 3) for m in (16, 64)] + [
        (f"solve_triangular/in_place/n4096/rhs{k}", 2 * 4096**2 * k) for k in (32, 4096)]
    for case, flops in rate_rows:
        cells = []
        for dev in ("cuda", "cpu"):
            for dtype in ("f32", "f64"):
                st = R(dev, dtype, case)
                cells.append(fmt_rate(flops, st["median_ms"] if st else None))
        for dtype in ("f32", "f64"):
            cells.append(fmt_rate(flops, ref("torch", dtype, case.replace("in_place", "read_only"))))
        print(f"| `{case}` | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- clocks
    print("\n## GPU clock while a case ran\n")
    print("SM clock min/median/max in MHz, median power, maximum temperature, samples "
          "(one per second).\n")
    print("| case | SM clock | power W | max °C | samples |")
    print("|---|---|---|---|---|")
    for label, (sm, power, temp, n) in sorted(clocks.items()):
        print(f"| `{label}` | {sm} | {power} | {temp} | {n} |")

    calls = sorted(v["calls"] for v in rust.values())
    print(f"\nTimed calls per Rust case: {calls[0]}–{calls[-1]} (100 samples each); PyTorch and CuPy: "
          "20 warm-up calls and 100 timed calls.")


if __name__ == "__main__":
    main()
