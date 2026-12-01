#!/usr/bin/env python3
"""Reduction micro-benchmark for PyTorch / CuPy on the same cases as the Rust bench.

CSV on stdout:
  trial,lib,case,op,dtype,order,shape,axis,impl,median_ms,ideal_bytes,actual_bytes,err

`actual_bytes` is the traffic the implementation is expected to move (CuPy's
two-pass var reads the input twice; nothing else deviates).  `err` is a short
error string for refused cases, empty otherwise.
"""

import argparse
import os
import statistics
import sys
import time

import numpy as np

CASES = [
    # id, op, order, shape, axis
    ("sum_full", "sum", "any", (16 * 1024 * 1024,), None),
    ("sum_ax1_c2d", "sum", "C", (2048, 8192), 1),
    ("sum_ax0_c2d", "sum", "C", (2048, 8192), 0),
    ("sum_ax1_f2d", "sum", "F", (2048, 8192), 1),
    ("sum_ax0_f2d", "sum", "F", (2048, 8192), 0),
    ("sum_ax1_c3d", "sum", "C", (256, 256, 256), 1),
    ("sum_ax1_f3d", "sum", "F", (256, 256, 256), 1),
    ("sum_ax1_stride2", "sum", "S", (1024, 8192), 1),
    ("mean_ax1_c2d", "mean", "C", (2048, 8192), 1),
    ("var_ax1_c2d", "var", "C", (2048, 8192), 1),
    ("var_ax0_c2d", "var", "C", (2048, 8192), 0),
    ("argmax_ax1_c2d", "argmax", "C", (2048, 8192), 1),
    ("argmax_ax0_c2d", "argmax", "C", (2048, 8192), 0),
    ("sum_ax0_c2d_short", "sum", "C", (16, 1048576), 0),
    ("sum_ax1_c2d_short", "sum", "C", (1048576, 16), 1),
    ("sum_ax1_small", "sum", "C", (256, 256), 1),
    ("count_nonzero_ax1_c2d", "count_nonzero", "C", (2048, 8192), 1),
    ("any_ax1_c2d", "any", "C", (2048, 8192), 1),
]

DTYPE = {"f64": np.float64, "f32": np.float32}
ITEMSIZE = {"f64": 8, "f32": 4}


def env_f(name, default):
    return float(os.environ.get(name, default))


def env_i(name, default):
    return int(os.environ.get(name, default))


def host_data(n, seed=1):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, n)


def out_shape(shape, axis, keepdims=False):
    if axis is None:
        return ()
    if isinstance(axis, int):
        axis = (axis,)
    return tuple(d for i, d in enumerate(shape) if i not in axis)


def make_host(case, dtype):
    cid, op, order, shape, axis = case
    n = int(np.prod(shape))
    if order == "S":
        # (2048, 2048, 2); the device-side slice keeps the strided layout
        return host_data(n * 2).reshape(shape + (2,)).astype(DTYPE[dtype], copy=False)
    x = host_data(n).reshape(shape).astype(DTYPE[dtype], copy=False)
    if order == "F":
        x = np.asfortranarray(x)
    return x


def ideal_bytes(case, dtype, out_el):
    cid, op, order, shape, axis = case
    in_el = int(np.prod(shape))
    in_bytes = in_el * (1 if op == "any" else ITEMSIZE[dtype])
    out_bytes = out_el * (8 if op in ("argmax", "count_nonzero") else (1 if op == "any" else ITEMSIZE[dtype]))
    return in_bytes + out_bytes


def actual_bytes(case, dtype, out_el, lib):
    cid, op, order, shape, axis = case
    base = ideal_bytes(case, dtype, out_el)
    if lib == "cupy" and op == "var":
        return int(np.prod(shape)) * ITEMSIZE[dtype] + base
    return base


def run_torch(dtype, budget, repeat, trials, impl):
    import torch

    dev = torch.device("cuda")
    sync = torch.cuda.synchronize
    rows = []

    def to_dev(x):
        t = torch.from_numpy(x)
        t = t.to(dev)
        return t

    for trial in range(trials):
        for case in CASES:
            cid, op, order, shape, axis = case
            host = make_host(case, dtype)
            a = to_dev(host)
            if order == "S":
                a = a[..., 0]
            if op == "any":
                a = a > 0
            oshape = out_shape(shape, axis)
            out_el = int(np.prod(oshape)) if oshape else 1
            if op == "sum":
                f = (lambda a=a: a.sum()) if axis is None else (lambda a=a, ax=axis: a.sum(dim=ax))
            elif op == "mean":
                f = (lambda a=a: a.mean()) if axis is None else (lambda a=a, ax=axis: a.mean(dim=ax))
            elif op == "var":
                f = (lambda a=a: a.var(correction=0)) if axis is None else (
                    lambda a=a, ax=axis: a.var(dim=ax, correction=0)
                )
            elif op == "argmax":
                f = (lambda a=a: a.argmax()) if axis is None else (lambda a=a, ax=axis: a.argmax(dim=ax))
            elif op == "any":
                f = (lambda a=a: a.any()) if axis is None else (lambda a=a, ax=axis: a.any(dim=ax))
            elif op == "count_nonzero":
                f = (lambda a=a: a.count_nonzero()) if axis is None else (
                    lambda a=a, ax=axis: a.count_nonzero(dim=ax)
                )
            else:
                raise AssertionError(op)
            ms = bench(f, sync, budget, repeat)
            rows.append((trial, "torch", cid, op, dtype, order, "x".join(map(str, shape)),
                         "" if axis is None else str(axis), impl, ms,
                         ideal_bytes(case, dtype, out_el),
                         actual_bytes(case, dtype, out_el, "torch"), ""))
    return rows


def run_cupy(dtype, budget, repeat, trials, impl):
    import cupy

    sync = cupy.cuda.Stream.null.synchronize
    rows = []

    for trial in range(trials):
        for case in CASES:
            cid, op, order, shape, axis = case
            host = make_host(case, dtype)
            a = cupy.asarray(host)
            if order == "S":
                a = a[..., 0]
            if op == "any":
                a = a > 0
            oshape = out_shape(shape, axis)
            out_el = int(np.prod(oshape)) if oshape else 1
            if op == "sum":
                f = (lambda a=a: a.sum()) if axis is None else (lambda a=a, ax=axis: a.sum(axis=ax))
            elif op == "mean":
                f = (lambda a=a: a.mean()) if axis is None else (lambda a=a, ax=axis: a.mean(axis=ax))
            elif op == "var":
                f = (lambda a=a: a.var()) if axis is None else (
                    lambda a=a, ax=axis: a.var(axis=ax, ddof=0)
                )
            elif op == "argmax":
                f = (lambda a=a: a.argmax()) if axis is None else (lambda a=a, ax=axis: a.argmax(axis=ax))
            elif op == "any":
                f = (lambda a=a: a.any()) if axis is None else (lambda a=a, ax=axis: a.any(axis=ax))
            elif op == "count_nonzero":
                f = (lambda a=a: cupy.count_nonzero(a)) if axis is None else (
                    lambda a=a, ax=axis: cupy.count_nonzero(a, axis=ax)
                )
            else:
                raise AssertionError(op)
            ms = bench(f, sync, budget, repeat)
            rows.append((trial, "cupy", cid, op, dtype, order, "x".join(map(str, shape)),
                         "" if axis is None else str(axis), impl, ms,
                         ideal_bytes(case, dtype, out_el),
                         actual_bytes(case, dtype, out_el, "cupy"), ""))
    return rows


def bench(f, sync, budget, repeat):
    for _ in range(4):
        f()
    sync()
    t0 = time.perf_counter()
    f()
    sync()
    one = max(time.perf_counter() - t0, 1e-7)
    n_iter = min(max(int(budget / one), 1), 20000)
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _ in range(n_iter):
            f()
        sync()
        samples.append((time.perf_counter() - t0) / n_iter)
    samples.sort()
    return statistics.median(samples) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", choices=["torch", "cupy"], required=True)
    ap.add_argument("--dtype", choices=["f64", "f32"], required=True)
    ap.add_argument("--out", default="-")
    ap.add_argument("--impl", default="native")
    args = ap.parse_args()

    budget = env_f("RED_BENCH_TIME", 0.02)
    repeat = env_i("RED_BENCH_REPEAT", 3)
    trials = env_i("RED_BENCH_TRIALS", 3)

    header = "trial,lib,case,op,dtype,order,shape,axis,impl,median_ms,ideal_bytes,actual_bytes,err"
    fn = run_torch if args.lib == "torch" else run_cupy
    rows = fn(args.dtype, budget, repeat, trials, args.impl)
    lines = [
        f"{t},{lib},{cid},{op},{dt},{order},{shape},{axis},{impl},{ms:.6f},{ib},{ab},{err}"
        for (t, lib, cid, op, dt, order, shape, axis, impl, ms, ib, ab, err) in rows
    ]
    text = "\n".join(lines) + "\n"
    text = header + "\n" + text
    if args.out == "-":
        sys.stdout.write(text)
    else:
        with open(args.out, "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
