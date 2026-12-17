#!/usr/bin/env python3
"""CPU GELSD diagnostic for the P1 A7 near-consistent fixtures.

Reads `data/p1-near-consistent.tsv` dumped by `cuda-lstsq-numeric-probe --gate-a`
and compares the GPU projection residual (`res_got`) and direct residual of the
GPU solution (`||b - A x_got||^2`) against SciPy LAPACK `gelsd` on the same
quantized uploaded data, at both the storage precision and f64.
"""

import platform
import sys

import numpy as np
import scipy
from scipy.linalg import lstsq

DTYPES = {
    "f32": np.float32,
    "f64": np.float64,
    "c32": np.complex64,
    "c64": np.complex128,
}


def parse_complex_list(text):
    vals = []
    # pairs are `re,im` tab/space separated; tolerate legacy `re, im` tokens
    toks = text.replace(", ", ",").split()
    for tok in toks:
        re_s, im_s = tok.split(",")
        vals.append(complex(float(re_s), float(im_s)))
    return vals


def parse_float_list(text):
    return [float(t) for t in text.split()]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/p1-near-consistent.tsv"
    rows = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            rows.append(line.split("\t"))
    print("CPU-only host diagnostic (SciPy GELSD); not a Gate A assertion and not a validation of GPU GESVD")
    print(
        f"host={platform.node()} python={platform.python_version()} "
        f"numpy={np.__version__} scipy={scipy.__version__} data={path}"
    )
    print(f"CPU GELSD diagnostic over {len(rows)} near-consistent fixtures from {path}")
    print(
        "dtype\torder\tform\talpha\tcol\tres_true\tres_got\tres_cpu64\tres_cpu_storage"
        "\tres_direct_gpu\tcpu64_bound_ratio"
    )
    worst_cpu_ratio = 0.0
    worst_diff_rows = []
    for cols in rows:
        (
            dt_label,
            order,
            form,
            alpha_s,
            m_s,
            n_s,
            k_s,
            alpha_real_s,
            res_true_s,
            res_got_s,
            x_got_s,
            a_q_s,
            b_q_s,
        ) = cols
        alpha = float(alpha_s)
        m, n, k = int(m_s), int(n_s), int(k_s)
        is_vec = form == "vector"
        dtype = DTYPES[dt_label]
        A_q = np.array(parse_complex_list(a_q_s), dtype=np.complex128).reshape(m, n)
        if is_vec:
            b_q = np.array(parse_complex_list(b_q_s), dtype=np.complex128).reshape(m)
            x_got = np.array(parse_complex_list(x_got_s), dtype=np.complex128).reshape(n)
        else:
            b_q = np.array(parse_complex_list(b_q_s), dtype=np.complex128).reshape(m, k)
            x_got = np.array(parse_complex_list(x_got_s), dtype=np.complex128).reshape(n, k)
        if dt_label in ("f32", "f64"):
            A_q = A_q.real
            b_q = b_q.real
            x_got = x_got.real
        res_true = parse_float_list(res_true_s)
        res_got = parse_float_list(res_got_s)
        eps = np.finfo(np.float32 if dt_label in ("f32", "c32") else np.float64).eps

        # f64 (and storage precision) GELSD solves of the exact quantized data.
        if np.iscomplexobj(A_q):
            A64 = A_q.astype(np.complex128)
            b64 = b_q.astype(np.complex128)
        else:
            A64 = A_q.astype(np.float64)
            b64 = b_q.astype(np.float64)
        x_cpu64, *_ = lstsq(A64, b64, lapack_driver="gelsd", cond=None)
        Ax = A64 @ x_cpu64
        r64 = b64 - Ax
        if is_vec:
            res_cpu64 = [float(np.sum(np.abs(r64) ** 2))]
        else:
            res_cpu64 = [float(np.sum(np.abs(r64[:, j]) ** 2)) for j in range(k)]
        x_st, *_ = lstsq(A_q.astype(dtype), b_q.astype(dtype), lapack_driver="gelsd", cond=None)
        Axs = A_q.astype(dtype) @ x_st.astype(dtype)
        rs = b_q.astype(dtype) - Axs
        if is_vec:
            res_storage = [float(np.sum(np.abs(rs) ** 2))]
        else:
            res_storage = [float(np.sum(np.abs(rs[:, j]) ** 2)) for j in range(k)]
        # direct residual of the GPU solution on the quantized data
        Axg = A64 @ x_got.astype(np.complex128 if np.iscomplexobj(A64) else np.float64)
        rg = b64 - Axg
        if is_vec:
            res_direct_gpu = [float(np.sum(np.abs(rg) ** 2))]
        else:
            res_direct_gpu = [float(np.sum(np.abs(rg[:, j]) ** 2)) for j in range(k)]

        for col in range(k):
            bnorm2 = float(np.sum(np.abs(b64 if is_vec else b64[:, col]) ** 2))
            rt = res_true[col]
            bound = 8.0 * eps * np.sqrt(m) * np.sqrt(bnorm2) * np.sqrt(rt) + 64.0 * m * eps * eps * bnorm2
            cpu_ratio = abs(res_cpu64[col] - rt) / bound if bound > 0 else 0.0
            worst_cpu_ratio = max(worst_cpu_ratio, cpu_ratio)
            if abs(res_got[col] - res_cpu64[col]) > 0:
                worst_diff_rows.append((dt_label, order, form, alpha, col, res_got[col], res_cpu64[col]))
            print(
                f"{dt_label}\t{order}\t{form}\t{alpha:.0e}\t{col}\t{rt:.6e}\t{res_got[col]:.6e}"
                f"\t{res_cpu64[col]:.6e}\t{res_storage[col]:.6e}\t{res_direct_gpu[col]:.6e}\t{cpu_ratio:.3e}"
            )
    print(f"summary: rows={len(rows)} worst_cpu64_vs_oracle_bound_ratio={worst_cpu_ratio:.3e}")
    if worst_diff_rows:
        print(f"summary: {len(worst_diff_rows)} cells have res_got != res_cpu64 (expected: device GESVD vs CPU GELSD)")


if __name__ == "__main__":
    main()
