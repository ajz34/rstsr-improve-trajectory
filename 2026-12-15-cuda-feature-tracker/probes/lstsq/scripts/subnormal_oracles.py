#!/usr/bin/env python3
"""Generate independent CPU-LAPACK oracles for the exact uploaded subnormal fixtures."""

import math
import sys
from pathlib import Path

import numpy as np


def phase(i, j, salt):
    angle = ((i * 5 + j * 7 + salt * 3) % 8) * math.pi / 4
    return complex(math.cos(angle), math.sin(angle))


def fixture(dtype, m, n, kind):
    complex_input = dtype.startswith("c")
    real_dtype = np.float64 if dtype.endswith("64") else np.float32
    input_dtype = np.complex128 if complex_input else np.float64
    upload_dtype = np.complex64 if dtype == "c32" else np.complex128 if dtype == "c64" else real_dtype
    scale = 1e-310 if dtype.endswith("64") else 1e-40
    eps = np.finfo(real_dtype).eps
    r = min(m, n)
    k = 2

    def ph(i, j, salt):
        p = phase(i, j, salt)
        return p if complex_input else 1.0 + 0.0j

    def hadamard(i, j, size):
        return (-1.0 if (i & j).bit_count() & 1 else 1.0) / math.sqrt(size)

    singular = [0.7 + 0.31 * i for i in range(r)]
    if kind == "Deficient":
        singular[-1] = 0.0
    elif kind == "Zero":
        singular = [0.0] * r
    singular = [v * scale for v in singular]
    xstar = []
    for j in range(n):
        for q in range(k):
            re = 0.4 + ((j * 3 + q * 5) % 7) / 9
            im = ((j * 5 + q * 2) % 6) / 11 - 0.2 if complex_input else 0.0
            xstar.append(complex(re, im))
    a = np.zeros((m, n), dtype=input_dtype)
    for i in range(m):
        for j in range(n):
            value = 0.0j
            for ki in range(r):
                p = ph(i, ki, 1) * hadamard(i, ki, m)
                q = ph(j, ki, 2) * hadamard(j, ki, n)
                value += p * q.conjugate() * singular[ki]
            a[i, j] = value if complex_input else value.real
    b = np.zeros((m, k), dtype=input_dtype)
    for i in range(m):
        for q in range(k):
            value = sum(a[i, j] * xstar[j * k + q] for j in range(n))
            for ki in range(r, m):
                amp = scale * (0.13 + 0.07 * ((ki + q) % 3))
                value += ph(i, ki, 3) * hadamard(i, ki, m) * amp
            b[i, q] = value if complex_input else value.real
    a = a.astype(upload_dtype)
    b = b.astype(upload_dtype)
    return a, b, real_dtype, eps, r, k


def oracle(dtype, m, n, kind):
    a, b, real_dtype, eps, r, k = fixture(dtype, m, n, kind)
    a64 = a.astype(np.complex128 if np.iscomplexobj(a) else np.float64)
    b64 = b.astype(np.complex128 if np.iscomplexobj(b) else np.float64)
    emax = 1024 if dtype.endswith("64") else 128

    def exponent(max_abs):
        if not np.isfinite(max_abs) or max_abs <= 0:
            return 0
        lo = math.sqrt(np.finfo(real_dtype).tiny)
        hi = math.sqrt(np.finfo(real_dtype).max)
        if lo <= max_abs <= hi:
            return 0
        return max(-(emax - 1), min(emax - 1, -math.floor(math.log2(max_abs))))

    ka = exponent(float(np.max(np.abs(a64))))
    kb = exponent(float(np.max(np.abs(b64))))
    aa = a64 * math.ldexp(1.0, ka)
    bb = b64 * math.ldexp(1.0, kb)
    u, s, vh = np.linalg.svd(aa, full_matrices=False)
    rank = int(np.count_nonzero(s > eps * max(m, n) * s[0])) if s.size and s[0] > 0 else 0
    z = u.conj().T @ bb
    x = vh[:rank].conj().T @ (z[:rank] / s[:rank, None]) if rank else np.zeros((n, k), dtype=aa.dtype)
    x = x * math.ldexp(1.0, ka - kb)
    residual = []
    if m > n and rank == n:
        rr = (bb - u[:, :rank] @ z[:rank]) * math.ldexp(1.0, -kb)
        residual = np.sum(np.abs(rr) ** 2, axis=0).astype(real_dtype)
    elif m > n:
        residual = np.full(k, np.nan, dtype=real_dtype)
    s = s * math.ldexp(1.0, -ka)
    return rank, s, x, residual


def main():
    output = Path(sys.argv[1])
    lines = ["# dtype,shape,kind,rank,s0,s1,s2,s3,x0re,x0im,...,x7re,x7im,res0,res1"]
    for dtype in ["f32", "f64", "c32", "c64"]:
        for m, n in [(8, 4), (4, 8)]:
            for kind in ["Full", "Deficient", "Zero"]:
                rank, s, x, residual = oracle(dtype, m, n, kind)
                values = [dtype, f"{m}x{n}", kind, str(rank)]
                values += [format(float(v), ".17g") for v in s]
                flat = x.reshape(-1)
                xvalues = flat.view(float) if np.iscomplexobj(flat) else np.column_stack((flat, np.zeros_like(flat))).reshape(-1)
                values += [format(float(v), ".17g") for v in xvalues]
                values += [format(float(v), ".17g") for v in (residual if len(residual) else [np.nan, np.nan])]
                lines.append(",".join(values))
    output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
