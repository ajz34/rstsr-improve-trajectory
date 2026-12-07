#!/usr/bin/env python
"""Reference numbers for the eigensolvers from PyTorch, CuPy or SciPy.

The protocol is that of ``../benches/eigh.rs``: a 3 s warm-up spin, a 0.2 s
clock guard before every case, one calibration call to size the run, warm-up
calls (3 above 0.3 s, else 20), the timed calls (10 above 0.5 s, 15 above
50 ms, 30 above 5 ms, else 100; every case at least 10), each closed by a
device synchronize, the median reported. The case names mirror the Rust ones
(``f64/eigh/read_only/n4096`` ...).

Usage::

    python ref_gpu.py --backend torch --out ../results/run-2026-12-07/ref-torch-default.json
    python ref_gpu.py --backend cupy  --err ignore --out .../ref-cupy-ignore.json
    python ref_gpu.py --backend scipy --out .../ref-scipy.json

Only the read-only forms exist here (PyTorch, CuPy and SciPy allocate the
eigenvectors), which is what the ``read_only`` Rust cases compare with.
PyTorch and CuPy have no generalized ``eigh`` (no ``b`` argument); SciPy has
it, and that is the only reference for the generalized cases.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time

import numpy as np

SPIN_S = 3.0
GUARD_S = 0.2


def unix_ms():
    return int(time.time() * 1000)


class ClockSampler(threading.Thread):
    """One nvidia-smi line per second into a CSV, keyed like the Rust bench."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path = path
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            out = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True).stdout.strip()
            if out and self.path:
                with open(self.path, "a") as f:
                    f.write(f"{unix_ms()},{out}\n")
            self.stop.wait(1.0)


def marker(path, case):
    print(f"[{unix_ms()}] {case}", file=sys.stderr, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(f"{unix_ms()},{case}\n")


def sym_host(n, seed):
    """The Rust fixture: S/8 + n*I with S symmetric uniform in [-0.5, 0.5]."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(-0.5, 0.5, (n, n))
    iu = np.triu_indices(n, 1)
    s[iu[1], iu[0]] = s[iu]
    a = s / 8.0
    a[np.diag_indices(n)] = n
    return a


def herm_host(n, seed):
    """The Rust c64 fixture: the real part of sym_host, antisymmetric imag."""
    re = sym_host(n, seed)
    rng = np.random.default_rng(seed ^ 0x9E3779B97F4A7C15)
    g = rng.uniform(-0.5, 0.5, (n, n)) / 8.0
    im = np.tril(g, -1) - np.tril(g, -1).T
    return re + 1j * im


def timed(fn, sync, quick=False):
    fn()
    sync()
    t0 = time.perf_counter()
    fn()
    sync()
    per_call = time.perf_counter() - t0
    if quick:
        warm, reps = 3, 5
    elif per_call > 0.5:
        warm, reps = 3, 10
    elif per_call > 0.05:
        warm, reps = 3, 15
    elif per_call > 0.005:
        warm, reps = 20, 30
    else:
        warm, reps = 20, 100
    for _ in range(warm):
        fn()
        sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    ts_ms = sorted(1000.0 * t for t in ts)
    med = statistics.median(ts_ms)
    return {
        "median_ms": med,
        "mad_ms": statistics.median([abs(t - med) for t in ts_ms]),
        "min_ms": ts_ms[0],
        "mean_ms": statistics.fmean(ts_ms),
        "n": len(ts_ms),
        "warm": warm,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["torch", "cupy", "scipy"], required=True)
    ap.add_argument("--err", choices=["default", "ignore"], default="default",
                    help="CuPy's linalg error mode (torch always checks asynchronously)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clocks", default=None, help="CSV of the GPU clock samples")
    ap.add_argument("--markers", default=None, help="CSV of the case start markers")
    ap.add_argument("--sizes", default="256,1024,4096")
    ap.add_argument("--quick", action="store_true", help="3 warm-up and 5 timed calls (smoke test)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sampler = ClockSampler(args.clocks)
    sampler.start()

    results = {"backend": args.backend, "cases": {}}
    gpu = False
    if args.backend == "torch":
        import torch
        results["version"] = torch.__version__
        results["gpu"] = torch.cuda.get_device_name(0)
        gpu = True
        to_dev = lambda a: torch.from_numpy(a).cuda()
        sync = torch.cuda.synchronize

        def eigh(a):
            return torch.linalg.eigh(a)

        def eigvalsh(a):
            return torch.linalg.eigvalsh(a)

        def spin(x):
            y = torch.sin(x)
            for _ in range(8):
                y = torch.sin(y)
            return y
    elif args.backend == "cupy":
        import cupy as cp
        import cupyx
        if args.err == "ignore":
            cupyx.seterr(linalg="ignore")
        results["version"] = cp.__version__
        results["gpu"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        gpu = True
        to_dev = cp.asarray
        sync = cp.cuda.runtime.deviceSynchronize

        def eigh(a):
            return cp.linalg.eigh(a)

        def eigvalsh(a):
            return cp.linalg.eigvalsh(a)

        def spin(x):
            y = cp.sin(x)
            for _ in range(8):
                y = cp.sin(y)
            return y
    else:
        import scipy
        import scipy.linalg
        results["version"] = f"scipy {scipy.__version__} / numpy {np.__version__}"
        results["gpu"] = "CPU (scipy.linalg)"
        to_dev = lambda a: a
        sync = lambda: None
        spin = None

        def eigh(a):
            return scipy.linalg.eigh(a)

        def eigvalsh(a):
            return scipy.linalg.eigvalsh(a)

        def eigh_generalized(a, b):
            return scipy.linalg.eigh(a, b)

        def eigvalsh_generalized(a, b):
            return scipy.linalg.eigh(a, b, eigvals_only=True)

    results["err"] = args.err
    results["quick"] = args.quick

    def guard(ms):
        if spin is None:
            return
        x = to_dev(np.full(1 << 20, 0.5))
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < ms / 1000.0:
            spin(x)
            sync()

    def case(name, fn):
        marker(args.markers, f"{args.backend}/{args.err}/{name}")
        guard(GUARD_S * 1000)
        results["cases"][name] = timed(fn, sync, args.quick)
        print(f"{name:52s} {results['cases'][name]['median_ms']:10.4f} ms", flush=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)

    guard(SPIN_S * 1000)
    sizes = [int(s) for s in args.sizes.split(",")]

    if args.backend == "scipy":
        # the generalized pair at 1024, the only reference the plan asks of it
        n = 1024
        for dtype in ("float32", "float64"):
            short = "f32" if dtype == "float32" else "f64"
            a = sym_host(n, 7).astype(dtype)
            b = sym_host(n, 8).astype(dtype)
            case(f"{short}/eigh/generalized/n{n}", lambda: eigh_generalized(a, b))
            case(f"{short}/eigvalsh/generalized/n{n}", lambda: eigvalsh_generalized(a, b))
        sampler.stop.set()
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        return

    for dtype, short in (("float32", "f32"), ("float64", "f64")):
        for m in sizes:
            am = to_dev(sym_host(m, 3).astype(dtype))
            case(f"{short}/eigh/read_only/n{m}", lambda: eigh(am))
            case(f"{short}/eigvalsh/read_only/n{m}", lambda: eigvalsh(am))
            del am
        # the stacks the Rust cases loop over (the references are batched)
        for m in (16, 64):
            host = np.stack([sym_host(m, 5) for _ in range(1000)]).astype(dtype)
            s = to_dev(host)
            case(f"{short}/eigh/stack_1000x{m}", lambda: eigh(s))
            case(f"{short}/eigvalsh/stack_1000x{m}", lambda: eigvalsh(s))
            del s

    # the complex Hermitian case at the one order of the phase-5 plan
    m = 1024
    a = to_dev(herm_host(m, 3))
    case(f"c64/eigh/read_only/n{m}", lambda: eigh(a))
    case(f"c64/eigvalsh/read_only/n{m}", lambda: eigvalsh(a))

    sampler.stop.set()
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
