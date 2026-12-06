"""P5 reference timings in the conda env: cupy.linalg.eigh, torch.linalg.eigh and
(OpenBLAS) numpy.linalg.eigh on seed-generated random Hermitian matrices.

Min-of-3 (after one warm-up) wall time of call + synchronize, in ms.
Run: <env python> p5_timing.py
"""
import time

import numpy as np

SINGLE, DOUBLE, CDOUBLE = "f32", "f64", "c64"


def make(rng, n, kind):
    x = rng.standard_normal((n, n))
    if kind == CDOUBLE:
        x = x + 1j * rng.standard_normal((n, n))
    a = (x + x.conj().T) / 2
    if kind == SINGLE:
        a = a.astype(np.float32)
    elif kind == DOUBLE:
        a = a.astype(np.float64)
    else:
        a = a.astype(np.complex128)
    return np.ascontiguousarray(a)


def timeit(f, sync, reps=3):
    f()
    sync()
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        f()
        sync()
        best = min(best, (time.perf_counter() - t) * 1e3)
    return best


def main():
    import cupy as cp
    import torch

    rng = np.random.default_rng(2026)
    print("| dtype | n | cupy.linalg.eigh ms | torch.linalg.eigh ms | numpy (OpenBLAS CPU) ms |")
    print("|---|---|---|---|---|")
    plan = [(SINGLE, [16, 64, 256, 1024, 4096]), (DOUBLE, [16, 64, 256, 1024, 4096]), (CDOUBLE, [1024])]
    # warm-up on the device (context, cuSOLVER/JIT init)
    a = make(rng, 64, DOUBLE)
    cp.linalg.eigh(cp.asarray(a))
    torch.linalg.eigh(torch.as_tensor(a, device="cuda"))
    cp.cuda.Device().synchronize()
    torch.cuda.synchronize()
    for kind, sizes in plan:
        for n in sizes:
            a = make(rng, n, kind)
            ac = cp.asarray(a)
            at = torch.as_tensor(a, device="cuda")
            t_cp = timeit(lambda: cp.linalg.eigh(ac), cp.cuda.Device().synchronize)
            t_torch = timeit(lambda: torch.linalg.eigh(at), torch.cuda.synchronize)
            t_np = timeit(lambda: np.linalg.eigh(a), lambda: None) if n <= 1024 else float("nan")
            print(
                f"| {kind} | {n} | {t_cp:.2f} | {t_torch:.2f} | {t_np:.2f} |"
                if n <= 1024
                else f"| {kind} | {n} | {t_cp:.1f} | {t_torch:.1f} | skipped |"
            )


if __name__ == "__main__":
    main()
