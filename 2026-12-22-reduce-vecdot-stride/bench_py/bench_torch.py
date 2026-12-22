#!/usr/bin/env python3
"""PyTorch (ROCm) half of the vecdot / reduction / bandwidth-roof harness.

The case matrices live in ``cases/`` at the task root and are shared with the
Rust harness (``bench/``).  See ``common.py`` for the layout recipes, byte
accounting, deterministic data and the timing protocol.

Usage:
    python bench_py/bench_torch.py --section vecdot|reduction|roofs|all \
        --out results/foo.csv [--checksum results/foo.checksum.csv]
        [--cases-dir cases] [--dtype f64,f32] [--time 0.01] [--repeat 3]
        [--trials 3] [--warmup 4] [--filter a,b] [--device cuda:0]
        [--checksum-only]

``--checksum-only`` skips preflight and timing and writes only the checksum
rows for vecdot/reduction (used by ``scripts/quick_check.py``).

Environment overrides (CLI flags win): BENCH_TIME, BENCH_REPEAT,
BENCH_TRIALS, BENCH_WARMUP, BENCH_DTYPE, BENCH_CASES, BENCH_CASES_DIR,
TORCH_DEVICE.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DTYPES = {"f64": torch.float64, "f32": torch.float32}
ITEMSIZE = {"f64": 8, "f32": 4}


# ---------------------------------------------------------------------------
# Deterministic data / layout construction
# ---------------------------------------------------------------------------


def make_base(shape: tuple, dtype: str, device: str) -> torch.Tensor:
    n = C.prod(shape)
    v = C.data_values(n)
    if dtype == "f32":
        v = v.astype(np.float32)
    return torch.from_numpy(v.reshape(shape)).to(device)


def make_view(base: torch.Tensor, shape: tuple, layout: C.Layout) -> torch.Tensor:
    if layout.kind == "C":
        return base
    if layout.kind == "F":
        return base.permute(tuple(reversed(range(len(shape)))))
    if layout.kind == "perm":
        return base.permute(layout.perm)
    if layout.kind == "expand":
        return base.expand(*shape)
    if layout.kind == "step":
        idx = tuple(slice(None, None, 2) if i == layout.axis else slice(None) for i in range(len(shape)))
        return base[idx]
    raise AssertionError(layout)


def make_operand(shape: tuple, layout: C.Layout, dtype: str, device: str) -> torch.Tensor:
    base = make_base(C.base_shape(shape, layout), dtype, device)
    v = make_view(base, shape, layout)
    assert tuple(v.shape) == shape, (shape, v.shape)
    return v


# ---------------------------------------------------------------------------
# Vecdot torch implementations
# ---------------------------------------------------------------------------


def _free_axes(ndim: int, axes: tuple) -> list:
    return [i for i in range(ndim) if i not in axes]


def align_views(a: torch.Tensor, b: torch.Tensor, case: C.VecdotCase):
    """Align both operands to one common axis order using views only (no copy).

    The common order keeps the first operand's logical axis order.  Free axes are
    paired from the right (RowMajor broadcast), contracted axes by their order in
    ``axes_a``/``axes_b``; the second operand is permuted/padded to match and both
    are expanded to the broadcast shape.  Returns ``(a_v, b_v, s_shape, cpos)``
    where ``cpos`` are the contracted axis positions in the common order.
    """
    axes_a, axes_b = case.a_axes, case.b_axes
    free_a = _free_axes(a.dim(), axes_a)
    free_b = _free_axes(b.dim(), axes_b)
    k = len(axes_a)
    # groups: ("c", i) for contracted pair i; ("f", i) for the i-th free pair from the right
    n_f = max(len(free_a), len(free_b))
    group_a = {}
    group_b = {}
    for i, ax in enumerate(axes_a):
        group_a[ax] = ("c", i)
    for i, ax in enumerate(axes_b):
        group_b[ax] = ("c", i)
    for i in range(n_f):
        ia = len(free_a) - 1 - i
        ib = len(free_b) - 1 - i
        if ia >= 0:
            group_a[free_a[ia]] = ("f", i)
        if ib >= 0:
            group_b[free_b[ib]] = ("f", i)
    # common order: b-only free groups (leftmost of b's free list, ascending) first,
    # then a's axes in a's logical order
    order = []
    for ax in free_b[: len(free_b) - min(len(free_a), len(free_b))]:
        order.append(group_b[ax])
    for ax in range(a.dim()):
        order.append(group_a[ax])
    pos = {g: i for i, g in enumerate(order)}
    # common broadcast shape
    s_shape = []
    for g in order:
        if g[0] == "c":
            s_shape.append(case.a_shape[axes_a[g[1]]])
        else:
            da = case.a_shape[free_a[len(free_a) - 1 - g[1]]] if len(free_a) - 1 - g[1] >= 0 else 1
            db = case.b_shape[free_b[len(free_b) - 1 - g[1]]] if len(free_b) - 1 - g[1] >= 0 else 1
            assert da == db or da == 1 or db == 1, (case.id, da, db)
            s_shape.append(max(da, db))
    cpos = [pos[("c", i)] for i in range(k)]

    def to_common(t, ndim, group):
        perm = sorted(range(ndim), key=lambda ax: pos[group[ax]])
        v = t.permute(tuple(perm)) if perm != list(range(ndim)) else t
        have = {pos[group[ax]] for ax in range(ndim)}
        out = v
        for i in range(len(order)):
            if i not in have:
                out = out.unsqueeze(i)
        if tuple(out.shape) != tuple(s_shape):
            out = out.expand(*s_shape)
        return out

    a_v = to_common(a, a.dim(), group_a)
    b_v = to_common(b, b.dim(), group_b)
    return a_v, b_v, tuple(s_shape), cpos


def torch_mul_sum(a: torch.Tensor, b: torch.Tensor, case: C.VecdotCase) -> torch.Tensor:
    a_v, b_v, _, cpos = align_views(a, b, case)
    prod = a_v * b_v
    dim = cpos[0] if len(cpos) == 1 else tuple(cpos)
    return prod.sum(dim=dim)


def torch_linalg_vecdot(a: torch.Tensor, b: torch.Tensor, case: C.VecdotCase) -> torch.Tensor:
    # Direct API call on the aligned views: the contracted axis may sit at any
    # position k as long as both operands share it (torch.linalg.vecdot takes
    # dim=k for both), so no contract-last transposition is needed.
    a_v, b_v, _, cpos = align_views(a, b, case)
    assert len(cpos) == 1
    return torch.linalg.vecdot(a_v, b_v, dim=cpos[0])


# ---------------------------------------------------------------------------
# Reduction torch implementations
# ---------------------------------------------------------------------------


def torch_reduce(a: torch.Tensor, op: str, axes: Optional[tuple], item: bool = False) -> torch.Tensor:
    dim = None if axes is None else (axes[0] if len(axes) == 1 else tuple(axes))
    if op == "sum":
        r = a.sum() if dim is None else a.sum(dim=dim)
    elif op == "mean":
        r = a.mean() if dim is None else a.mean(dim=dim)
    elif op == "var":
        r = a.var(correction=0) if dim is None else a.var(dim=dim, correction=0)
    elif op == "max":
        r = a.amax() if dim is None else a.amax(dim=dim)
    elif op == "argmax":
        if dim is not None and isinstance(dim, tuple):
            raise TypeError("torch.argmax does not accept multiple dims")
        r = a.argmax() if dim is None else a.argmax(dim=dim)
    elif op == "count_nonzero":
        r = a.count_nonzero() if dim is None else a.count_nonzero(dim=dim)
    else:
        raise AssertionError(op)
    return r.item() if item else r


def reduce_out_shape(case: C.ReductionCase) -> tuple:
    return case.out_shape()


# ---------------------------------------------------------------------------
# Roofs
# ---------------------------------------------------------------------------


def make_roof_tensors(case: C.RoofCase, dtype: str, device: str):
    dt = DTYPES[dtype]
    shape = case.shape(ITEMSIZE[dtype])
    x = torch.empty(shape, dtype=dt, device=device).uniform_(-1.0, 1.0)
    if case.op in ("copy_inplace", "add_inplace", "add_alloc", "clone", "fill"):
        y = torch.empty(shape, dtype=dt, device=device).uniform_(-1.0, 1.0)
    else:
        y = None
    z = torch.empty(shape, dtype=dt, device=device).uniform_(-1.0, 1.0) if case.op in ("copy_inplace", "add_inplace", "fill") else None
    return x, y, z


def roof_op(case: C.RoofCase, tensors) -> callable:
    x, y, z = tensors
    if case.op == "copy_inplace":
        return lambda: y.copy_(x)
    if case.op == "clone":
        return lambda: x.clone()
    if case.op == "add_inplace":
        # in-place z += y: two buffers (read z, read y, write z), matching the
        # Rust roof `z += y` and the 3*per byte accounting (add(x, y, out=z)
        # touches three distinct buffers and exceeds L3 at 32 MiB per array).
        return lambda: z.add_(y)
    if case.op == "add_alloc":
        return lambda: x + y
    if case.op == "fill":
        return lambda: z.fill_(0.25)
    if case.op == "read_sum":
        return lambda: x.sum(dim=1)
    raise AssertionError(case.op)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class Writer:
    def __init__(self, path: str):
        self.path = path
        self.fh = None
        if path != "-":
            self.fh = open(path, "w", encoding="utf-8")
            self.fh.write(C.CSV_HEADER + "\n")
            self.fh.flush()
        else:
            print(C.CSV_HEADER)

    def row(self, *args, **kwargs):
        line = C.format_row(*args, **kwargs)
        if self.fh is not None:
            self.fh.write(line + "\n")
            self.fh.flush()
        else:
            print(line)

    def close(self):
        if self.fh is not None:
            self.fh.close()


def run_measure(f, sync, cfg, err_default: str = ""):
    """Measure one implementation; return (median_us, min_us, err)."""
    if err_default:
        return None, None, err_default
    try:
        med, mn = C.bench(f, sync, cfg)
        return med, mn, ""
    except Exception as exc:  # noqa: BLE001
        return None, None, f"{type(exc).__name__}: {exc}"


def checksum_tensor(t: torch.Tensor) -> tuple:
    if isinstance(t, (int, float)):
        arr = np.asarray([float(t)], dtype=np.float64)
    else:
        arr = t.detach().reshape(-1).to(torch.float64).cpu().numpy()
    return C.checksum(arr)


def out_shape_str(shape: tuple) -> str:
    return C.shape_str(shape) if shape else "()"


def run_vecdot(cfg, w: Writer, ck_writer: Optional[Writer]) -> None:
    path = os.path.join(cfg.cases_dir, "vecdot.cases")
    cases = C.parse_vecdot(path)
    device = cfg.device
    idx = device.split(":")[-1] if ":" in device else "0"
    sync = lambda: torch.cuda.synchronize(int(idx))

    for dtype in cfg.dtypes:
        dt = DTYPES[dtype]
        itemsize = ITEMSIZE[dtype]
        for case in cases:
            if not C.selected(cfg, case.id):
                continue
            try:
                a = make_operand(case.a_shape, case.a_layout, dtype, device)
                b = make_operand(case.b_shape, case.b_layout, dtype, device)
            except Exception as exc:  # noqa: BLE001
                for trial in range(cfg.trials):
                    for impl in ("torch_vecdot", "torch_mul_sum"):
                        w.row(
                            trial, "torch", case.id, "vecdot", dtype, case.shape_layout(), impl,
                            None, None, case.ideal_bytes(itemsize), case.actual_bytes(itemsize, "torch"),
                            f"setup: {exc}",
                        )
                continue

            impls = []
            if len(case.a_axes) == 1:
                impls.append(("torch_vecdot", lambda a=a, b=b: torch_linalg_vecdot(a, b, case)))
            impls.append(("torch_mul_sum", lambda a=a, b=b: torch_mul_sum(a, b, case)))

            verify_err = ""
            if len(case.a_axes) == 1 and not cfg.checksum_only:
                try:
                    rv = torch_linalg_vecdot(a, b, case)
                    rm = torch_mul_sum(a, b, case)
                    if tuple(rv.shape) != case.out_shape:
                        verify_err = f"verify: vecdot shape {tuple(rv.shape)} != {case.out_shape}"
                    elif tuple(rm.shape) != case.out_shape:
                        verify_err = f"verify: mul_sum shape {tuple(rm.shape)} != {case.out_shape}"
                    elif not torch.allclose(rv, rm, rtol=1e-5 if dtype == "f32" else 1e-10, atol=1e-6 if dtype == "f32" else 1e-12):
                        verify_err = "verify: torch.linalg.vecdot != (a*b).sum"
                except Exception as exc:  # noqa: BLE001
                    verify_err = f"verify: {type(exc).__name__}: {exc}"

            if not cfg.checksum_only:
                for trial in range(cfg.trials):
                    for impl, f in impls:
                        med, mn, err = run_measure(f, sync, cfg, verify_err)
                        w.row(
                            trial, "torch", case.id, "vecdot", dtype, case.shape_layout(), impl,
                            med, mn, case.ideal_bytes(itemsize), case.actual_bytes(itemsize, "torch"), err,
                        )

            if ck_writer is not None:
                for impl, f in impls:
                    try:
                        r = f()
                        shape = tuple(r.shape)
                        s, scale = checksum_tensor(r)
                        st = "ok" if shape == case.out_shape else f"shape {shape} != {case.out_shape}"
                    except Exception as exc:  # noqa: BLE001
                        shape, s, scale, st = (), 0.0, 0.0, f"{type(exc).__name__}: {exc}"
                    ck_writer.row_ck(case.id, "vecdot", dtype, impl, out_shape_str(shape), s, scale, st)

            del a, b


def run_reduction(cfg, w: Writer, ck_writer: Optional[Writer]) -> None:
    layouts, ops = C.parse_reduction(
        os.path.join(cfg.cases_dir, "reduction_layouts.cases"),
        os.path.join(cfg.cases_dir, "reduction_ops.txt"),
    )
    device = cfg.device
    idx = device.split(":")[-1] if ":" in device else "0"
    sync = lambda: torch.cuda.synchronize(int(idx))

    for dtype in cfg.dtypes:
        itemsize = ITEMSIZE[dtype]
        for layout in layouts:
            if not any(C.selected(cfg, f"{op}_{layout.id}") for op in ops):
                continue
            try:
                a = make_operand(layout.shape, layout.layout, dtype, device)
            except Exception as exc:  # noqa: BLE001
                for op in ops:
                    for trial in range(cfg.trials):
                        w.row(
                            trial, "torch", f"{op}_{layout.id}", op, dtype, layout.shape_layout(), "torch",
                            None, None, layout.ideal_bytes(itemsize, op),
                            layout.actual_bytes(itemsize, op, "torch"), f"setup: {exc}",
                        )
                continue

            for op in ops:
                cid = f"{op}_{layout.id}"
                if not C.selected(cfg, cid):
                    continue
                ideal = layout.ideal_bytes(itemsize, op)
                actual = layout.actual_bytes(itemsize, op, "torch")
                expect_shape = reduce_out_shape(layout)

                # torch (tensor-returning); full reductions additionally get a sync-to-scalar row
                if not cfg.checksum_only:
                    variants = [("torch", lambda a=a, op=op, ax=layout.axes: torch_reduce(a, op, ax, False))]
                    if layout.is_full:
                        variants.append(
                            ("torch_item", lambda a=a, op=op, ax=layout.axes: torch_reduce(a, op, ax, True))
                        )

                    for trial in range(cfg.trials):
                        for impl, f in variants:
                            med, mn, err = run_measure(f, sync, cfg)
                            w.row(trial, "torch", cid, op, dtype, layout.shape_layout(), impl, med, mn, ideal, actual, err)

                if ck_writer is not None:
                    try:
                        r = torch_reduce(a, op, layout.axes, False)
                        st = "ok"
                        shape = tuple(r.shape) if hasattr(r, "shape") else ()
                        if shape != expect_shape:
                            st = f"shape {shape} != {expect_shape}"
                        s, scale = checksum_tensor(r)
                    except Exception as exc:  # noqa: BLE001
                        shape, s, scale, st = (), 0.0, 0.0, f"{type(exc).__name__}: {exc}"
                    ck_writer.row_ck(cid, op, dtype, "torch", out_shape_str(shape), s, scale, st)

            del a


def run_roofs(cfg, w: Writer) -> None:
    cases = C.parse_roofs(os.path.join(cfg.cases_dir, "roofs.cases"))
    device = cfg.device
    idx = device.split(":")[-1] if ":" in device else "0"
    sync = lambda: torch.cuda.synchronize(int(idx))
    for dtype in cfg.dtypes:
        itemsize = ITEMSIZE[dtype]
        for case in cases:
            if not C.selected(cfg, case.id):
                continue
            case_id = case.id
            nbytes = case.bytes(itemsize)
            try:
                tensors = make_roof_tensors(case, dtype, device)
                f = roof_op(case, tensors)
            except Exception as exc:  # noqa: BLE001
                for trial in range(cfg.trials):
                    w.row(trial, "torch", case_id, case.op, dtype, case.shape_layout(dtype), "torch",
                          None, None, nbytes, nbytes, f"setup: {exc}")
                continue
            for trial in range(cfg.trials):
                med, mn, err = run_measure(f, sync, cfg)
                w.row(trial, "torch", case_id, case.op, dtype, case.shape_layout(dtype), "torch",
                      med, mn, nbytes, nbytes, err)
            del tensors, f


class CkWriter:
    """Checksum CSV: case,op,dtype,impl,out_shape,checksum,scale,status."""

    HEADER = "case,op,dtype,impl,out_shape,checksum,scale,status"

    def __init__(self, path: str):
        self.fh = open(path, "w", encoding="utf-8")
        self.fh.write(self.HEADER + "\n")

    def row_ck(self, case, op, dtype, impl, out_shape, s, scale, status):
        st = C.sanitize_err(status)
        self.fh.write(f"{case},{op},{dtype},{impl},{out_shape},{s:.15e},{scale:.15e},{st}\n")

    def close(self):
        self.fh.close()


def preflight_roof(device: str, min_gbps: float) -> float:
    """Measure a 256 MiB/array copy; retry while the GPU looks contended."""
    idx = int(device.split(":")[-1]) if ":" in device else 0
    sync = lambda: torch.cuda.synchronize(idx)
    n = 256 * 1024 * 1024 // 8
    x = torch.empty(n, dtype=torch.float64, device=device).uniform_(-1.0, 1.0)
    y = torch.empty_like(x)
    cfg = C.Cfg(time=0.03, repeat=3, warmup=4, max_iter=2000)
    # sustained 1 s warm-up so memory/graphics clocks are boosted before scoring
    burn_cfg = C.Cfg(time=0.25, repeat=4, warmup=8, max_iter=2000)
    C.bench(lambda: y.copy_(x), sync, burn_cfg)
    for attempt in range(4):
        us, _ = C.bench(lambda: y.copy_(x), sync, cfg)
        gbps = 2 * n * 8 / (us * 1e-6) / 1e9
        print(f"# preflight copy 256MiB/array: {gbps:.0f} GB/s (attempt {attempt + 1})", file=sys.stderr, flush=True)
        if gbps >= min_gbps:
            del x, y
            return gbps
        time.sleep(3.0)
    del x, y
    raise SystemExit(f"preflight bandwidth {gbps:.0f} GB/s < {min_gbps:.0f} GB/s; GPU looks contended")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=["vecdot", "reduction", "roofs", "all"], required=True)
    ap.add_argument("--out", default="-")
    ap.add_argument("--checksum", default=None, help="write checksum CSV to this path")
    ap.add_argument("--cases-dir", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--time", dest="time", type=float, default=None)
    ap.add_argument("--repeat", type=int, default=None)
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--filter", dest="cases", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--preflight-min", type=float, default=None, help="min copy GB/s before measuring (default 450; roofs: skip)")
    ap.add_argument("--checksum-only", action="store_true", help="write checksums only; skip preflight and timing (vecdot/reduction)")
    args = ap.parse_args()

    cfg = C.Cfg.from_args(args)
    if not cfg.device.startswith("cuda"):
        cfg.device = "cuda:0"
    if cfg.checksum_only and args.section == "roofs":
        raise SystemExit("--checksum-only does not apply to the roofs section")
    if args.section != "roofs" and not cfg.checksum_only:
        min_gbps = args.preflight_min if args.preflight_min is not None else float(os.environ.get("BENCH_PREFLIGHT_MIN", "450"))
        preflight_roof(cfg.device, min_gbps)

    w = Writer(args.out)
    ck = CkWriter(args.checksum) if args.checksum else None
    try:
        if args.section in ("vecdot", "all"):
            run_vecdot(cfg, w, ck)
        if args.section in ("reduction", "all"):
            run_reduction(cfg, w, ck)
        if args.section in ("roofs", "all") and not cfg.checksum_only:
            run_roofs(cfg, w)
    finally:
        w.close()
        if ck is not None:
            ck.close()


if __name__ == "__main__":
    main()
