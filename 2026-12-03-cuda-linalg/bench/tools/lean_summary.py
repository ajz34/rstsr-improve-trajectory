#!/usr/bin/env python3
"""The summary of the lean-host-path run (`results/run-2026-12-05-lean`):
the two probes' tables, the stack cases before and after, and the other CUDA
cases before and after (single matrices: no change expected).

    python3 tools/lean_summary.py results/run-2026-12-05-lean > results/run-2026-12-05-lean/summary.md
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import stacks  # noqa: E402


def est(root, group):
    path = os.path.join(root, "criterion", group, "run", "new", "estimates.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        e = json.load(f)["median"]
    return e["point_estimate"], e["confidence_interval"]["lower_bound"], e["confidence_interval"]["upper_bound"]


def full(root, group):
    path = os.path.join(root, "full-criterion", group, "run", "new", "estimates.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        e = json.load(f)["median"]
    return e["point_estimate"]


def unit(ns):
    if ns < 1e4:
        return f"{ns / 1e3:.2f} µs"
    if ns < 1e6:
        return f"{ns / 1e3:.0f} µs"
    if ns < 1e7:
        return f"{ns / 1e6:.2f} ms"
    return f"{ns / 1e6:.1f} ms"


CASES = [
    ("matmul_n4096", "matmul, n = 4096"),
    ("cho_factor_n256", "cho_factor, n = 256, in place"),
    ("cho_factor_n1024", "cho_factor, n = 1024, in place"),
    ("cho_factor_n4096", "cho_factor, n = 4096, in place"),
    ("cholesky_in_place_n256", "cholesky, n = 256, in place"),
    ("cholesky_in_place_n1024", "cholesky, n = 1024, in place"),
    ("cholesky_in_place_n4096", "cholesky, n = 4096, in place"),
    ("cholesky_read_only_n256", "cholesky, n = 256, from a view"),
    ("cholesky_read_only_n1024", "cholesky, n = 1024, from a view"),
    ("cholesky_read_only_n4096", "cholesky, n = 4096, from a view"),
    ("cholesky_off_order_n256", "cholesky, n = 256, off-order view"),
    ("cholesky_off_order_n1024", "cholesky, n = 1024, off-order view"),
    ("cholesky_off_order_n4096", "cholesky, n = 4096, off-order view"),
    ("solve_triangular_in_place_n4096_rhs32", "solve_triangular, n = 4096, 32 columns, in place"),
    ("solve_triangular_in_place_n4096_rhs4096", "solve_triangular, n = 4096, 4096 columns, in place"),
    ("solve_triangular_read_only_n4096_rhs32", "solve_triangular, n = 4096, 32 columns, from a view"),
    ("solve_triangular_read_only_n4096_rhs4096", "solve_triangular, n = 4096, 4096 columns, from a view"),
]


def probe(path):
    if not os.path.exists(path):
        return f"(missing: {path})\n"
    return "".join(line if line.endswith("\n") else line + "\n" for line in open(path))


def main(root):
    out = []
    out.append(f"<!-- tools/lean_summary.py {root} -->\n")
    out.append("## The floor: the bare `cusolverDn<t>potrf` call (`probes/src/bin/p13_potrf_floor.rs`)\n")
    out.append(probe(f"{root}/probes/p13_potrf_floor.txt"))
    out.append("\nHost enqueue: 16 calls behind a sync, the launch queue never fills (median of 200). Device: "
               "200 calls enqueued behind a 4096 × 4096 `potrf` (the blocker), CUDA events around them, "
               "median of 10. The loop is 1000 bare calls closed by a sync (median of 30).\n")
    out.append("\n## Where the entry's host time went (`probes/src/bin/p13b_host_pieces.rs`)\n")
    out.append(probe(f"{root}/probes/p13b_host_pieces.txt"))
    out.append("\nEvery piece is enqueued behind the blocker (the stream is busy, as inside the entry loop): "
               "16 calls per sample, median of 300. On an idle stream the same `cuMemAllocAsync` + "
               "`cuMemFreeAsync` pair costs 7.3 µs.\n")
    out.append("\n## The entry loops over stacks: before and after\n")
    out.append("Medians ± the criterion mean absolute deviation, per matrix. \"enqueue\" is the entry's "
               "enqueue time on a stack of 16 (the host cost per matrix; the launch queue never fills); "
               "the other rows are a stack of 1000 closed by the sync (what a caller pays per matrix). "
               "`solve_triangular` is the control: its loop was not changed.\n")
    out.append("| dtype | case | µs per matrix, before | after | before / after |")
    out.append("|---|---|---|---|---|")
    for dtype in ["f32", "f64"]:
        for fn, case, label in stacks.ORDER:
            for m in [16, 64]:
                before = stacks.median(f"{root}/baseline", dtype, fn, case, m)
                after = stacks.median(f"{root}/lean", dtype, fn, case, m)
                per_matrix = 1000 if "1000" in case else 16
                ratio = "—" if before is None or after is None else f"{before[0] / after[0]:.2f}×"
                name = label.replace("m × m", f"{m} × {m}")
                out.append(f"| {dtype} | {name} | {stacks.fmt(before, per_matrix)} | {stacks.fmt(after, per_matrix)} | {ratio} |")
    out.append("\n## Single matrices: before and after (the whole CUDA case set)\n")
    out.append("Medians; the same binaries as above, the phase-7 protocol.\n")
    out.append("| case | before | after | before / after |")
    out.append("|---|---|---|---|")
    for group, label in CASES:
        b = full(f"{root}/baseline", f"cuda_f32_{group}")
        a = full(f"{root}/lean", f"cuda_f32_{group}")
        b6 = full(f"{root}/baseline", f"cuda_f64_{group}")
        a6 = full(f"{root}/lean", f"cuda_f64_{group}")
        if b is None or a is None:
            continue
        out.append(f"| f32 | {label} | {unit(b)} | {unit(a)} | {b / a:.3f}× |")
        if b6 is not None and a6 is not None:
            out.append(f"| f64 | {label} | {unit(b6)} | {unit(a6)} | {b6 / a6:.3f}× |")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/run-2026-12-05-lean")
