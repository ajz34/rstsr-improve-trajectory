#!/usr/bin/env python3
"""The stack tables of the lean-host-path run: medians (and mean absolute
deviations) of the `stack` cases of two criterion trees side by side.

    python3 tools/stacks.py results/run-2026-12-05-lean > results/run-2026-12-05-lean/stacks.md
"""
import json
import os
import sys

ORDER = [
    ("cho_factor", "stack_1000x{m}", "cho_factor, stack 1000 × m × m, in place"),
    ("cho_factor", "stack_16x{m}_enqueue", "cho_factor, stack 16 × m × m, enqueue only"),
    ("cholesky", "stack_1000x{m}", "cholesky, stack 1000 × m × m, in place"),
    ("cholesky", "stack_16x{m}_enqueue", "cholesky, stack 16 × m × m, enqueue only"),
    ("solve_triangular", "stack_1000x{m}_rhs8", "solve_triangular, stack 1000 × m × m, 8 columns, in place"),
    ("solve_triangular", "stack_16x{m}_rhs8_enqueue", "solve_triangular, stack 16 × m × m, 8 columns, enqueue only"),
]


def median(root, dtype, fn, case, m):
    path = os.path.join(root, "criterion", f"cuda_{dtype}_{fn}_{case.format(m=m)}", "run", "new", "estimates.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        est = json.load(f)["median"]
    return est["point_estimate"] / 1e3, est["confidence_interval"]["lower_bound"] / 1e3, est["confidence_interval"]["upper_bound"] / 1e3


def fmt(v, per_matrix):
    if v is None:
        return "—"
    med, lo, hi = v
    mad = (hi - lo) / 2
    s = f"{med / per_matrix:.2f}" if med / per_matrix < 100 else f"{med / per_matrix:.0f}"
    return f"{s} ± {mad / per_matrix:.2f}"


def main(root):
    print("| dtype | case | µs per matrix, before | after | before / after |")
    print("|---|---|---|---|---|")
    for dtype in ["f32", "f64"]:
        for fn, case, label in ORDER:
            for m in [16, 64]:
                before = median(f"{root}/baseline", dtype, fn, case, m)
                after = median(f"{root}/lean", dtype, fn, case, m)
                per_matrix = 1000 if "1000" in case else 16
                ratio = "—" if before is None or after is None else f"{before[0] / after[0]:.2f}×"
                print(f"| {dtype} | {label.replace('m × m', f'{m} × {m}')} | {fmt(before, per_matrix)} | {fmt(after, per_matrix)} | {ratio} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/run-2026-12-05-lean")
