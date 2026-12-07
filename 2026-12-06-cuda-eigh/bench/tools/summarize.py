#!/usr/bin/env python
"""Tables of one phase-5 run (see run_all.sh): the criterion medians of the
Rust bench (CUDA and the CPU OpenBLAS device), the PyTorch/CuPy/SciPy
references, the ratios and the GPU clock per case.

    python tools/summarize.py results/run-2026-12-07 > results/run-2026-12-07/summary.md
"""

import glob
import json
import os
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


def fmt_rate(ms_per_call, n):
    """Nominal `4/3 n^3` flops of a full-spectrum eigensolve, in TFLOP/s."""
    if not ms_per_call:
        return "—"
    return f"{4.0 / 3.0 * n ** 3 / (ms_per_call * 1e-3) / 1e12:.3g} TF"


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
    """(source, dtype, case) -> median ms; source = torch | cupy | cupy_ignore | scipy."""
    out, versions = {}, {}
    for path in glob.glob(os.path.join(run, "ref-*-*.json")):
        name = os.path.basename(path)[len("ref-"):-len(".json")]
        backend, err = name.split("-", 1)
        source = backend if err == "default" else f"{backend}_{err}"
        data = json.load(open(path))
        if data.get("quick"):
            continue
        versions[source] = f"{data.get('version')} / {data.get('gpu')}"
        for case, stats in data["cases"].items():
            out[(source, case)] = stats["median_ms"]
    return out, versions


def case_parts(case):
    return case.split("/")


def collect(run):
    rust = load_rust(run)
    refs, versions = load_refs(run)
    return rust, refs, versions


def full_table(run, rust, refs, versions, dtype):
    """eigh/eigvalsh at the three orders, four sources."""
    lines = []
    lines.append(f"### {dtype}: `eigh` / `eigvalsh` on a view (one matrix)\n")
    lines.append("| case | CUDA | CPU OpenBLAS | PyTorch | CuPy | CPU/CUDA | torch/CUDA | CUDA rate |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for op in ("eigh", "eigvalsh"):
        for n in SIZES:
            case = f"{op}/read_only/n{n}"
            cuda = rust.get(("cuda", dtype, case), {}).get("median_ms")
            cpu = rust.get(("cpu", dtype, case), {}).get("median_ms")
            tor = refs.get(("torch", f"{dtype}/{case}"))
            cup = refs.get(("cupy", f"{dtype}/{case}"))
            lines.append(
                f"| `{op}` n = {n} | {fmt_ms(cuda)} | {fmt_ms(cpu)} | {fmt_ms(tor)} | {fmt_ms(cup)} "
                f"| {fmt_ratio(cpu / cuda if cuda else None)} | {fmt_ratio(tor / cuda if cuda else None)} "
                f"| {fmt_rate(cuda, n)} |"
            )
    lines.append("")
    return lines


def c64_table(run, rust, refs, versions):
    dtype = "c64"
    lines = []
    lines.append("### c64: the complex Hermitian case at n = 1024\n")
    lines.append("| case | CUDA | CPU OpenBLAS | PyTorch | CuPy | CPU/CUDA | torch/CUDA |")
    lines.append("|---|---|---|---|---|---|---|")
    for op in ("eigh", "eigvalsh"):
        case = f"{op}/read_only/n1024"
        cuda = rust.get(("cuda", dtype, case), {}).get("median_ms")
        cpu = rust.get(("cpu", dtype, case), {}).get("median_ms")
        tor = refs.get(("torch", f"{dtype}/{case}"))
        cup = refs.get(("cupy", f"{dtype}/{case}"))
        lines.append(
            f"| `{op}` | {fmt_ms(cuda)} | {fmt_ms(cpu)} | {fmt_ms(tor)} | {fmt_ms(cup)} "
            f"| {fmt_ratio(cpu / cuda if cuda else None)} | {fmt_ratio(tor / cuda if cuda else None)} |"
        )
    lines.append("")
    return lines


def stack_table(run, rust, refs, versions, dtype):
    lines = []
    lines.append(f"### {dtype}: 1000-matrix stacks and the per-matrix host cost\n")
    lines.append(
        "| stack | op | CUDA 1000× | CUDA per matrix | CUDA 16-stack enqueue per matrix "
        "| CPU 1000× | CPU per matrix | torch 1000× | cupy 1000× |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m in (16, 64):
        for op in ("eigh", "eigvalsh"):
            case = f"{op}/stack_1000x{m}"
            cuda = rust.get(("cuda", dtype, case), {}).get("median_ms")
            cpu = rust.get(("cpu", dtype, case), {}).get("median_ms")
            enq = rust.get(("cuda", dtype, f"{op}/stack_16x{m}_enqueue"), {}).get("median_ms")
            tor = refs.get(("torch", f"{dtype}/{case}"))
            cup = refs.get(("cupy", f"{dtype}/{case}"))
            lines.append(
                f"| {m}×{m} | `{op}` | {fmt_ms(cuda)} | {fmt_ms(cuda / 1000 if cuda else None)} "
                f"| {fmt_ms(enq / 16 if enq else None)} | {fmt_ms(cpu)} | {fmt_ms(cpu / 1000 if cpu else None)} "
                f"| {fmt_ms(tor)} | {fmt_ms(cup)} |"
            )
    lines.append("")
    return lines


def generalized_table(rust, refs):
    lines = []
    lines.append("### Generalized `eigh((a, b))` at n = 1024 (itype 1)\n")
    lines.append("| dtype | op | CUDA | CPU OpenBLAS | SciPy | CPU/CUDA |")
    lines.append("|---|---|---|---|---|---|")
    for dtype in ("f32", "f64"):
        for op in ("eigh", "eigvalsh"):
            case = f"{op}/generalized/n1024"
            cuda = rust.get(("cuda", dtype, case), {}).get("median_ms")
            cpu = rust.get(("cpu", dtype, case), {}).get("median_ms")
            sci = refs.get(("scipy", f"{dtype}/{case}"))
            lines.append(
                f"| {dtype} | `{op}` | {fmt_ms(cuda)} | {fmt_ms(cpu)} | {fmt_ms(sci)} "
                f"| {fmt_ratio(cpu / cuda if cuda else None)} |"
            )
    lines.append("")
    return lines


def clock_summary(run):
    path = os.path.join(run, "clocks.csv")
    if not os.path.isfile(path):
        return []
    sm = []
    for line in open(path):
        parts = line.strip().split(",")
        if len(parts) < 3:
            continue
        try:
            sm.append(float(parts[2]))
        except ValueError:
            continue
    if not sm:
        return []
    return [f"GPU sm clock over the run: min {min(sm):.0f} / median {sorted(sm)[len(sm) // 2]:.0f} / max {max(sm):.0f} MHz "
            f"({len(sm)} samples; see `clocks.csv`).\n"]


def main(run):
    rust, refs, versions = collect(run)
    out = []
    out.append(f"# Phase-5 run — `{os.path.basename(run)}`\n")
    out.append("Criterion medians (Rust) and median wall time (Python); the Python cases time one call closed "
               "by a synchronize. `—` means the case did not run or the backend cannot express it.\n")
    if versions:
        out.append("Versions:")
        for src, v in sorted(versions.items()):
            out.append(f"- {src}: {v}")
        out.append("")
    out.extend(clock_summary(run))
    for dtype in ("f32", "f64"):
        out.extend(full_table(run, rust, refs, versions, dtype))
    out.extend(c64_table(run, rust, refs, versions))
    for dtype in ("f32", "f64"):
        out.extend(stack_table(run, rust, refs, versions, dtype))
    out.extend(generalized_table(rust, refs))
    sys.stdout.write("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: summarize.py <run-dir>")
    main(sys.argv[1])
