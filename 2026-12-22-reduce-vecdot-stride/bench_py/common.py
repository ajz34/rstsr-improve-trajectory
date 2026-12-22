"""Shared case specification, layout construction, byte accounting and timing.

The case lists live in ``cases/`` at the task root and are parsed by both this
harness (bench_py/) and the Rust harness (bench/).  This module is the Python
half of the contract; keep it in sync with ``bench/src/spec.rs``.

Byte accounting (documented in notes/baseline.md):

* ``ideal_bytes``: minimum DRAM traffic of a perfect fused single-pass kernel:
  the base storage bytes of every input operand that contain at least one
  referenced element (a broadcast base counts once; a step-2 input counts the
  base sectors that must be fetched), plus the output elements that are written.
* ``actual_bytes``: expected DRAM traffic of the measured implementation:
  - single-pass fused kernels (all rstsr entries; torch sum/mean/var/argmax/
    amax): equals ``ideal_bytes``;
  - torch ``count_nonzero``: ``ideal_bytes + 18 * n_logical`` (profiled chain:
    ``ne`` -> bool tensor -> ``copy_`` to int64 -> int64 ``sum``);
  - torch vecdot / ``(a*b).sum``: ``ideal_bytes + 2 * product_bytes`` where the
    product is the materialized dense broadcast product tensor (write + read).
"""

from __future__ import annotations

import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

# ---------------------------------------------------------------------------
# Layout recipes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """One operand/view recipe: C, F, perm:P, expand:ax, step:ax."""

    raw: str
    kind: str  # "C" | "F" | "perm" | "expand" | "step"
    perm: tuple = ()
    axis: int = -1


def parse_layout(text: str) -> Layout:
    t = text.strip()
    if t == "C":
        return Layout("C", "C")
    if t == "F":
        return Layout("F", "F")
    if t.startswith("perm:"):
        p = tuple(int(x) for x in t[len("perm:") :].split(","))
        return Layout(t, "perm", perm=p)
    if t.startswith("expand:"):
        return Layout(t, "expand", axis=int(t[len("expand:") :]))
    if t.startswith("step:"):
        return Layout(t, "step", axis=int(t[len("step:") :]))
    raise ValueError(f"unknown layout recipe {text!r}")


def base_shape(shape: tuple, layout: Layout) -> tuple:
    """Shape of the C-order base storage that backs a logical view."""
    ndim = len(shape)
    if layout.kind == "C":
        return shape
    if layout.kind == "F":
        return shape[::-1]
    if layout.kind == "perm":
        assert sorted(layout.perm) == list(range(ndim)), (shape, layout)
        base = [0] * ndim
        for k, p in enumerate(layout.perm):
            base[p] = shape[k]
        return tuple(base)
    if layout.kind == "expand":
        base = list(shape)
        base[layout.axis] = 1
        return tuple(base)
    if layout.kind == "step":
        base = list(shape)
        base[layout.axis] *= 2
        return tuple(base)
    raise AssertionError(layout)


def operand_unique_bytes(shape: tuple, layout: Layout, itemsize: int) -> int:
    """Unique base-storage bytes touched by the referenced elements.

    Dense and broadcast views touch their whole base.  A step-2 view on the
    fastest axis touches every 32-byte sector of its base (both f32 and f64
    keep at most two referenced elements per 32-byte sector); a step-2 view on
    any other axis selects whole dense rows that are disjoint in memory, so it
    touches only the logical elements.
    """
    if layout.kind != "step":
        n = 1
        for d in base_shape(shape, layout):
            n *= d
        return n * itemsize
    if layout.axis == len(shape) - 1:
        n = 1
        for d in base_shape(shape, layout):
            n *= d
        return n * itemsize
    n = 1
    for d in shape:
        n *= d
    return n * itemsize


def prod(xs: Iterable[int]) -> int:
    out = 1
    for x in xs:
        out *= x
    return out


def shape_str(shape: tuple) -> str:
    return "x".join(str(d) for d in shape)


# ---------------------------------------------------------------------------
# Case records
# ---------------------------------------------------------------------------


@dataclass
class VecdotCase:
    id: str
    expr: str
    a_shape: tuple
    a_layout: Layout
    b_shape: tuple
    b_layout: Layout
    a_axes: tuple
    b_axes: tuple
    out_shape: tuple = ()
    contract_shape: tuple = ()

    def finalize(self) -> "VecdotCase":
        free_a = [i for i in range(len(self.a_shape)) if i not in self.a_axes]
        free_b = [i for i in range(len(self.b_shape)) if i not in self.b_axes]
        assert len(self.a_axes) == len(self.b_axes) and len(self.a_axes) >= 1
        for xa, xb in zip(self.a_axes, self.b_axes):
            assert self.a_shape[xa] == self.b_shape[xb], (self.id, xa, xb)
        self.contract_shape = tuple(self.a_shape[i] for i in self.a_axes)
        la = len(free_a)
        lb = len(free_b)
        ln = max(la, lb)
        sa = [1] * (ln - la) + [self.a_shape[i] for i in free_a]
        sb = [1] * (ln - lb) + [self.b_shape[i] for i in free_b]
        out = []
        for x, y in zip(sa, sb):
            assert x == y or x == 1 or y == 1, (self.id, sa, sb)
            out.append(max(x, y))
        self.out_shape = tuple(out)
        return self

    @property
    def out_elems(self) -> int:
        return prod(self.out_shape)

    @property
    def contract_elems(self) -> int:
        return prod(self.contract_shape)

    @property
    def prod_elems(self) -> int:
        """Logical size of the dense broadcast product tensor a*b."""
        return self.out_elems * self.contract_elems

    def shape_layout(self) -> str:
        ax = ",".join(str(a) for a in self.a_axes) + "|" + ",".join(str(b) for b in self.b_axes)
        return (
            f"a={shape_str(self.a_shape)} {self.a_layout.raw}; "
            f"b={shape_str(self.b_shape)} {self.b_layout.raw}; ax={ax}"
        )

    def ideal_bytes(self, itemsize: int) -> int:
        return (
            operand_unique_bytes(self.a_shape, self.a_layout, itemsize)
            + operand_unique_bytes(self.b_shape, self.b_layout, itemsize)
            + self.out_elems * itemsize
        )

    def actual_bytes(self, itemsize: int, lib: str) -> int:
        ideal = self.ideal_bytes(itemsize)
        if lib == "torch":
            return ideal + 2 * self.prod_elems * itemsize
        return ideal


@dataclass
class ReductionCase:
    id: str
    shape: tuple
    layout: Layout
    axes: Optional[tuple]  # None == full reduction

    @property
    def is_full(self) -> bool:
        return self.axes is None

    def out_shape(self) -> tuple:
        if self.axes is None:
            return ()
        return tuple(d for i, d in enumerate(self.shape) if i not in self.axes)

    def out_elems(self) -> int:
        return prod(self.out_shape())

    def logical_elems(self) -> int:
        return prod(self.shape)

    def shape_layout(self) -> str:
        ax = "all" if self.axes is None else ",".join(str(a) for a in self.axes)
        return f"in={shape_str(self.shape)} {self.layout.raw}; ax={ax}"

    def ideal_bytes(self, itemsize: int, op: str) -> int:
        out_item = 8 if op in ("argmax", "count_nonzero") else itemsize
        return operand_unique_bytes(self.shape, self.layout, itemsize) + self.out_elems() * out_item

    def actual_bytes(self, itemsize: int, op: str, lib: str) -> int:
        ideal = self.ideal_bytes(itemsize, op)
        if lib == "torch" and op == "count_nonzero":
            # ne (bool out) + copy_ (int64 out) + sum (int64 in): 18 bytes/element of temp traffic
            return ideal + 18 * self.logical_elems()
        return ideal


@dataclass
class RoofCase:
    id: str
    op: str
    size_mb: int
    residency: str
    rows: int = 1024

    def elems(self, itemsize: int) -> int:
        n = self.size_mb * 1024 * 1024 // itemsize
        if self.op == "read_sum":
            assert n % self.rows == 0, (self.id, n)
        return n

    def shape(self, itemsize: int) -> tuple:
        n = self.elems(itemsize)
        if self.op == "read_sum":
            return (self.rows, n // self.rows)
        return (n,)

    def shape_layout(self, dtype: str) -> str:
        return f"n={self.size_mb}MiB {dtype}"

    def bytes(self, itemsize: int) -> int:
        n = self.elems(itemsize)
        per = n * itemsize
        if self.op == "copy_inplace" or self.op == "clone":
            return 2 * per
        if self.op == "add_inplace" or self.op == "add_alloc":
            return 3 * per
        if self.op == "fill":
            return per
        if self.op == "read_sum":
            return per + self.rows * itemsize
        raise AssertionError(self.op)


# ---------------------------------------------------------------------------
# Parsers (shared file formats, see cases/*.cases)
# ---------------------------------------------------------------------------


def _lines(path: str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]


def parse_vecdot(path: str) -> list[VecdotCase]:
    cases = []
    for ln in _lines(path):
        f = [x.strip() for x in ln.split("|")]
        assert len(f) == 8, ln
        cid, expr, a_shape, a_lay, b_shape, b_lay, a_ax, b_ax = f
        cases.append(
            VecdotCase(
                cid,
                expr,
                tuple(int(x) for x in a_shape.split(",")),
                parse_layout(a_lay),
                tuple(int(x) for x in b_shape.split(",")),
                parse_layout(b_lay),
                tuple(int(x) for x in a_ax.split(",")),
                tuple(int(x) for x in b_ax.split(",")),
            ).finalize()
        )
    return cases


def parse_reduction(path: str, ops_path: str) -> tuple[list[ReductionCase], list[str]]:
    cases = []
    for ln in _lines(path):
        f = [x.strip() for x in ln.split("|")]
        assert len(f) == 4, ln
        cid, shape, lay, ax = f
        axes = None if ax == "all" else tuple(int(x) for x in ax.split(","))
        cases.append(ReductionCase(cid, tuple(int(x) for x in shape.split(",")), parse_layout(lay), axes))
    ops = _lines(ops_path)
    return cases, ops


def parse_roofs(path: str) -> list[RoofCase]:
    cases = []
    for ln in _lines(path):
        f = [x.strip() for x in ln.split("|")]
        assert len(f) == 4, ln
        cid, op, size_mb, res = f
        cases.append(RoofCase(cid, op, int(size_mb), res))
    return cases


# ---------------------------------------------------------------------------
# Deterministic shared data (same bits in Rust and Python)
# ---------------------------------------------------------------------------

_DATA_MUL = 2654435761
_DATA_MOD = 2147483647  # 2^31 - 1, prime; all i < 2^31 give distinct values


def data_values(n: int):
    """Deterministic f64 values in [-1, 1) shared with bench/src/data.rs.

    v_i = ((i * 2654435761) mod (2^31-1)) / 2^30 - 1.  All values are distinct
    in f64 for n < 2^31; f32 casts may collide (which exercises argmax ties).
    """
    import numpy as np

    idx = np.arange(n, dtype=np.uint64)
    h = (idx * np.uint64(_DATA_MUL)) % np.uint64(_DATA_MOD)
    v = h.astype(np.float64) / float(1 << 30) - 1.0
    return v


def checksum(values):
    """Weighted checksum (sum, scale) over a flat f64/int sequence."""
    import numpy as np

    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0, 0.0
    j = np.arange(arr.size, dtype=np.uint64)
    w = 1.0 + ((j * np.uint64(_DATA_MUL)) % np.uint64(1000)).astype(np.float64) / 1000.0
    return float(np.sum(arr * w)), float(np.sum(np.abs(arr) * w))


# ---------------------------------------------------------------------------
# Timing protocol
# ---------------------------------------------------------------------------


@dataclass
class Cfg:
    time: float = 0.01
    repeat: int = 3
    trials: int = 3
    warmup: int = 4
    max_iter: int = 20000
    dtypes: tuple = ("f64", "f32")
    device: str = "cuda:0"
    cases_dir: str = "cases"
    filter: str = ""
    checksum_only: bool = False

    @classmethod
    def from_args(cls, args):
        env = os.environ

        def pick(attr: str, env_name: str, default, cast):
            v = getattr(args, attr, None)
            if v is None:
                v = env.get(env_name, default)
            return cast(v)

        return cls(
            time=pick("time", "BENCH_TIME", 0.01, float),
            repeat=pick("repeat", "BENCH_REPEAT", 3, int),
            trials=pick("trials", "BENCH_TRIALS", 3, int),
            warmup=pick("warmup", "BENCH_WARMUP", 4, int),
            max_iter=pick("max_iter", "BENCH_MAX_ITER", 20000, int),
            dtypes=tuple(x for x in pick("dtype", "BENCH_DTYPE", "f64,f32", str).split(",") if x),
            device=pick("device", "TORCH_DEVICE", "cuda:0", str),
            cases_dir=pick("cases_dir", "BENCH_CASES_DIR", "cases", str),
            filter=pick("cases", "BENCH_CASES", "", str),
            checksum_only=bool(getattr(args, "checksum_only", False)),
        )


def selected(cfg: Cfg, case_id: str) -> bool:
    if not cfg.filter:
        return True
    return any(part.strip() == case_id or part.strip() in case_id for part in cfg.filter.split(","))


def bench(
    f: Callable[[], object],
    sync: Callable[[], None],
    cfg: Cfg,
) -> tuple[float, float]:
    """Wall time per call (median and min over `repeat` batches of `n_iter`).

    Each batch is one synchronize; `n_iter` is chosen from a single warm call so
    that a batch lasts about `cfg.time` seconds (clamped to `cfg.max_iter`).
    """
    for _ in range(cfg.warmup):
        f()
    sync()
    t0 = time.perf_counter()
    f()
    sync()
    one = max(time.perf_counter() - t0, 1e-7)
    n_iter = max(1, min(int(cfg.time / one), cfg.max_iter))
    samples = []
    for _ in range(cfg.repeat):
        t0 = time.perf_counter()
        for _ in range(n_iter):
            f()
        sync()
        samples.append((time.perf_counter() - t0) / n_iter)
    samples.sort()
    return statistics.median(samples) * 1e6, samples[0] * 1e6


def sanitize_err(text: str, limit: int = 400) -> str:
    t = str(text).replace("\n", " ").replace("\r", " ").replace(",", ";").replace('"', "'")
    t = " ".join(t.split())
    return t[:limit]


CSV_HEADER = (
    "trial,lib,case,op,dtype,shape/layout,impl,median_us,min_us,ideal_bytes,actual_bytes,err"
)


def csv_field(s: str) -> str:
    """Minimal RFC-4180 quoting (shape/layout strings contain commas)."""
    if any(ch in s for ch in (',', '"', '\n', '\r')):
        return '"' + s.replace('"', '""') + '"'
    return s


def format_row(
    trial: int,
    lib: str,
    case: str,
    op: str,
    dtype: str,
    shape_layout: str,
    impl: str,
    median_us: Optional[float],
    min_us: Optional[float],
    ideal_bytes: int,
    actual_bytes: int,
    err: str = "",
) -> str:
    med = "NaN" if median_us is None else f"{median_us:.3f}"
    mn = "NaN" if min_us is None else f"{min_us:.3f}"
    fields = [
        str(trial),
        lib,
        case,
        op,
        dtype,
        shape_layout,
        impl,
        med,
        mn,
        str(ideal_bytes),
        str(actual_bytes),
        sanitize_err(err),
    ]
    return ",".join(csv_field(f) for f in fields)
