import time, numpy as np, torch
def med(fn, reps=9, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t0))
    return sorted(ts)[len(ts)//2]
def spin():
    x = torch.full((1 << 20,), 0.5, device='cuda', dtype=torch.float64)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 1.5:
        y = torch.sin(x)
        for _ in range(8): y = torch.sin(y)
        torch.cuda.synchronize()
n = 4096
rng = np.random.default_rng(1)
S = rng.uniform(-0.5, 0.5, (n, n)); S = np.tril(S, -1); A1 = ((S + S.T) / 8.0); A1[np.diag_indices(n)] = n
R = rng.uniform(-1, 1, (n, n)); A2 = R @ R.T / n + 0.2 * np.eye(n)
del S, R
for dt in (np.float32, np.float64):
    for name, A in (("diag-dominant S/8+nI", A1), ("Gram RRt/N+0.2I", A2)):
        a = torch.from_numpy(np.ascontiguousarray(A, dtype=dt)).cuda()
        spin()
        t_lo = med(lambda: torch.linalg.cholesky(a, upper=False))
        t_up = med(lambda: torch.linalg.cholesky(a, upper=True))
        print(f"{np.dtype(dt).name}: {name:24s} lower {t_lo:8.2f} ms   upper {t_up:8.2f} ms", flush=True)
        del a
