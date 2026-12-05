#!/usr/bin/env python
"""Reference numbers for phase 7 from PyTorch or CuPy on the same GPU.

The protocol is that of ``../benches/linalg.rs``: a 3 s warm-up spin, a 0.2 s
clock guard before every case, 20 warm-up calls, 100 timed calls (each closed
by a device synchronize), the median reported. The case names mirror the Rust
ones for the tables (``f64/cholesky/read_only/n4096`` ...).

Usage::

    python ref_gpu.py --backend torch --out ../results/ref-torch-2026-12-05.json
    python ref_gpu.py --backend cupy --err ignore --out ../results/ref-cupy-ignore-2026-12-05.json

Only the read-only forms exist here (PyTorch and CuPy allocate the factor and
the solution), which is what the ``read_only`` Rust cases compare with.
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

WARMUP_CALLS = 20
TIMED_CALLS = 100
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


def spd_host(n, seed):
    rng = np.random.default_rng(seed)
    s = rng.uniform(-0.5, 0.5, (n, n))
    s = np.tril(s, -1)
    a = (s + s.T) / np.sqrt(n)
    a[np.diag_indices(n)] = n
    return a


def timed(fn, sync, warm=WARMUP_CALLS, reps=TIMED_CALLS):
    fn()
    sync()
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
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["torch", "cupy"], required=True)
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
    if args.backend == "torch":
        import torch
        results["version"] = torch.__version__
        results["gpu"] = torch.cuda.get_device_name(0)
        xp = torch
        to_dev = lambda a: torch.from_numpy(a).cuda()
        sync = torch.cuda.synchronize

        def matmul(a, b):
            return a @ b

        def cholesky(a):
            return torch.linalg.cholesky(a)

        def solve_triangular(l, b):
            return torch.linalg.solve_triangular(l, b, upper=False)

        def spin(x):
            y = torch.sin(x)
            for _ in range(8):
                y = torch.sin(y)
            return y
    else:
        import cupy as cp
        import cupyx
        import cupyx.scipy.linalg
        if args.err == "ignore":
            cupyx.seterr(linalg="ignore")
        results["version"] = cp.__version__
        results["gpu"] = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        xp = cp
        to_dev = cp.asarray
        sync = cp.cuda.runtime.deviceSynchronize

        def matmul(a, b):
            return a @ b

        def cholesky(a):
            return cp.linalg.cholesky(a)

        def solve_triangular(l, b):
            return cupyx.scipy.linalg.solve_triangular(l, b, lower=True)

        def spin(x):
            y = cp.sin(x)
            for _ in range(8):
                y = cp.sin(y)
            return y
    results["err"] = args.err
    results["quick"] = args.quick

    def guard(ms):
        x = to_dev(np.full(1 << 20, 0.5))
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < ms / 1000.0:
            spin(x)
            sync()

    def case(name, fn):
        marker(args.markers, f"{args.backend}/{args.err}/{name}")
        guard(200)
        results["cases"][name] = timed(fn, sync, **({"warm": 3, "reps": 5} if args.quick else {}))
        print(f"{name:52s} {results['cases'][name]['median_ms']:10.4f} ms", flush=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)

    guard(3000)
    sizes = [int(s) for s in args.sizes.split(",")]
    n = 4096
    for dtype in ("float32", "float64"):
        short = "f32" if dtype == "float32" else "f64"
        a = to_dev(spd_host(n, 1).astype(dtype))
        b = to_dev(spd_host(n, 2).astype(dtype))
        case(f"{short}/matmul/n{n}", lambda: matmul(a, b))

        for m in sizes:
            am = to_dev(spd_host(m, 3).astype(dtype))
            case(f"{short}/cholesky/read_only/n{m}", lambda: cholesky(am))
            if m == n:
                l = cholesky(am)
                for rhs in (32, 4096):
                    bm = to_dev(np.ones((n, rhs), dtype=dtype))
                    case(f"{short}/solve_triangular/read_only/n{n}/rhs{rhs}", lambda: solve_triangular(l, bm))
                del l
            del am

        for m in (16, 64):
            host = np.stack([spd_host(m, 5) for _ in range(1000)]).astype(dtype)
            s = to_dev(host)
            case(f"{short}/cho_factor/stack_1000x{m}", lambda: cholesky(s))
            del s
    sampler.stop.set()
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
