#!/usr/bin/env python3
"""Quick value-equivalence check of RSTSR against PyTorch.

This is the fast, correctness-only companion to ``run_all.sh``: it asks the
Rust and PyTorch harnesses for checksum rows only (``--checksum-only``; no
preflight and no timing), then compares every RSTSR result with its PyTorch
reference using the same weighted-checksum tolerances as ``analyze.py``.

Examples:
    python3 scripts/quick_check.py
    RSTSR_BENCH_TARGET_DIR=/home/a/rstsr_pack/rstsr/target \\
        python3 scripts/quick_check.py --torch-device cuda:0 --rust-device 0
    python3 scripts/quick_check.py --from-prefix results/revomech

Exit status is 0 when all expected rows match (the two documented exceptions
below are reported but accepted unless ``--strict`` is given), and 1 on any
unexpected mismatch, refusal, missing row or unexpected missing torch
reference.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TASK_DIR / "bench_py"))
import common as C  # noqa: E402

DTYPES = ("f64", "f32")
INT_OPS = {"argmax", "count_nonzero"}

# Known, documented differences from the benchmark reports.  They are accepted
# by default so the script is a useful regression gate; ``--strict`` fails if
# any of them appears.
KNOWN_TOLERANCE_EXCEPTIONS = {
    ("sum_gapped_ax02", "sum", "f32"): (
        "f32 accumulation order over gapped terms; f64 matches"
    ),
}
KNOWN_NO_TORCH_REF = {
    ("argmax_gapped_ax02", "argmax", "f32"): "torch.argmax does not accept multiple dims",
    ("argmax_gapped_ax02", "argmax", "f64"): "torch.argmax does not accept multiple dims",
}


def selected(filter_text: str, case_id: str) -> bool:
    return C.selected(C.Cfg(filter=filter_text), case_id)


def out_shape_str(shape) -> str:
    return C.shape_str(tuple(shape)) if shape else "()"


def read_checksums(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["status"] = (row.get("status") or "").strip() or "ok"
    return rows


def torch_reference(tmap: dict, case: str, op: str, dtype: str):
    impls = ("torch_mul_sum", "torch") if op == "vecdot" else ("torch",)
    for impl in impls:
        row = tmap.get((case, op, dtype, impl))
        if row is not None and row["status"] == "ok" and row["checksum"]:
            return row
    return None


def compare(
    rstsr_csv: Path,
    torch_csv: Path,
    cases_dir: Path,
    filter_text: str,
    strict: bool,
) -> int:
    vecdot_cases = C.parse_vecdot(str(cases_dir / "vecdot.cases"))
    layouts, ops = C.parse_reduction(
        str(cases_dir / "reduction_layouts.cases"),
        str(cases_dir / "reduction_ops.txt"),
    )
    n_terms = {layout.id: layout.logical_elems() for layout in layouts}

    expected: list[tuple[tuple[str, str, str, str], str, int]] = []
    for case in vecdot_cases:
        if not selected(filter_text, case.id):
            continue
        for dtype in DTYPES:
            expected.append(
                ((case.id, "vecdot", dtype, "rstsr"), out_shape_str(case.out_shape), 0)
            )
    for layout in layouts:
        for op in ops:
            cid = f"{op}_{layout.id}"
            if not selected(filter_text, cid):
                continue
            for dtype in DTYPES:
                expected.append(
                    ((cid, op, dtype, "rstsr"), out_shape_str(layout.out_shape()), n_terms[layout.id])
                )

    rmap = {
        (r["case"], r["op"], r["dtype"], r["impl"]): r
        for r in read_checksums(rstsr_csv)
    }
    tmap = {
        (r["case"], r["op"], r["dtype"], r["impl"]): r
        for r in read_checksums(torch_csv)
    }

    failures: list[str] = []
    known: list[str] = []
    n_compared = n_matched = n_known_exc = n_unexpected = 0
    n_known_noref = n_unexpected_noref = n_refused = n_missing = n_shape = 0

    for (case, op, dtype, _impl), expect_shape, n_term in expected:
        key_id = (case, op, dtype)
        r = rmap.get((case, op, dtype, "rstsr"))
        if r is None:
            n_missing += 1
            failures.append(f"{case} {op} {dtype}: missing RSTSR checksum row")
            continue
        if r["status"] != "ok" or not r["checksum"]:
            n_refused += 1
            failures.append(f"{case} {op} {dtype}: RSTSR status={r['status']!r}")
            continue
        if r["out_shape"] != expect_shape:
            n_shape += 1
            failures.append(
                f"{case} {op} {dtype}: RSTSR out_shape {r['out_shape']!r} != expected {expect_shape!r}"
            )

        t = torch_reference(tmap, case, op, dtype)
        if t is None:
            if key_id in KNOWN_NO_TORCH_REF:
                n_known_noref += 1
                known.append(f"{case} {op} {dtype}: no torch reference ({KNOWN_NO_TORCH_REF[key_id]})")
            else:
                n_unexpected_noref += 1
                failures.append(f"{case} {op} {dtype}: missing or non-ok torch reference")
            continue
        if t["out_shape"] != expect_shape:
            n_shape += 1
            failures.append(
                f"{case} {op} {dtype}: torch out_shape {t['out_shape']!r} != expected {expect_shape!r}"
            )
            continue

        st, ss = float(r["checksum"]), float(r["scale"])
        tt, ts = float(t["checksum"]), float(t["scale"])
        scale = max(abs(ss), abs(ts), 1.0)
        diff = abs(st - tt)
        n_compared += 1
        if op in INT_OPS:
            ok = diff <= 1e-12 * scale
            detail = f"rel={diff / scale:.2e} (tol 1e-12)"
        elif op == "sum" and expect_shape == "()":
            pass_abs = (1e-6 if dtype == "f32" else 1e-12) * max(n_term, 1)
            ok = diff <= pass_abs
            detail = f"abs={diff:.2e} (tol n*eps={pass_abs:.2e})"
        else:
            tol = 1e-4 if dtype == "f32" else 1e-9
            ok = diff <= tol * scale
            detail = f"rel={diff / scale:.2e} (tol {tol:.0e})"

        if ok:
            n_matched += 1
        elif key_id in KNOWN_TOLERANCE_EXCEPTIONS:
            n_known_exc += 1
            known.append(
                f"{case} {op} {dtype}: {detail}; {KNOWN_TOLERANCE_EXCEPTIONS[key_id]}"
            )
        else:
            n_unexpected += 1
            failures.append(f"{case} {op} {dtype}: checksum mismatch {detail}")

    print(f"expected RSTSR rows: {len(expected)}")
    print(
        "compared: {}  matched: {}  known exceptions: {}  unexpected mismatches: {}".format(
            n_compared, n_matched, n_known_exc, n_unexpected
        )
    )
    print(
        "known no-torch-ref: {}  unexpected no-torch-ref: {}  refused: {}  missing: {}  shape mismatches: {}".format(
            n_known_noref, n_unexpected_noref, n_refused, n_missing, n_shape
        )
    )
    for line in known:
        print("  known: " + line)

    accepted = not failures and (not strict or (n_known_exc == 0 and n_known_noref == 0))
    if failures:
        print("\nFAILURES:")
        for line in failures:
            print("  - " + line)
    if strict and (n_known_exc or n_known_noref):
        print("\nstrict: known exceptions / missing references count as failures")
    print("PASS" if accepted else "FAIL")
    return 0 if accepted else 1


def detect_backend() -> str:
    if Path("/opt/rocm/lib").is_dir():
        return "hip"
    if shutil.which("nvidia-smi") or Path("/usr/local/cuda").is_dir():
        return "cuda"
    return "hip"


def find_torch_python(explicit: str | None) -> str:
    candidates = [explicit] if explicit else [
        os.environ.get("BENCH_PYTHON"),
        "/home/a/miniconda3/envs/torch/bin/python",
        "/home/a/miniconda3/envs/rest-torch/bin/python",
        "/home/a/miniconda3/envs/torch-gpu4pyscf/bin/python",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    raise SystemExit("error: no torch python found; pass --torch-python or set BENCH_PYTHON")


def run_logged(cmd: list[str], log: Path, env: dict) -> bool:
    print("+ " + " ".join(cmd), flush=True)
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=TASK_DIR, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        print(f"command failed (exit {proc.returncode}); log: {log}", file=sys.stderr)
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        print("\n".join(lines[-60:]), file=sys.stderr)
        return False
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]:
        print("  " + line)
    return True


def live_checks(args: argparse.Namespace) -> int:
    backend = args.backend or os.environ.get("RSTSR_BENCH_BACKEND") or detect_backend()
    if backend not in ("hip", "cuda"):
        raise SystemExit(f"error: --backend must be hip or cuda (got {backend})")
    if args.torch_device is None:
        args.torch_device = "cuda:1" if backend == "hip" else "cuda:0"
    if args.rust_device is None:
        args.rust_device = "1" if backend == "hip" else "0"
    torch_python = find_torch_python(args.torch_python)

    rstsr_path = args.rstsr_path or os.environ.get("RSTSR_BENCH_PATH") or str(
        TASK_DIR.parent.parent / "rstsr" / "rstsr"
    )
    rstsr_path = str(Path(rstsr_path).resolve())
    if not Path(rstsr_path, "Cargo.toml").is_file():
        raise SystemExit(f"error: no rstsr Cargo.toml at {rstsr_path}")

    env = os.environ.copy()
    path = env.get("PATH", "")
    extra_path = [str(Path.home() / ".cargo" / "bin")]
    if backend == "cuda":
        cuda_home = env.get("CUDA_HOME", "/usr/local/cuda")
        if Path(cuda_home).is_dir():
            env.setdefault("CUDA_HOME", cuda_home)
            env.setdefault("CUDA_PATH", cuda_home)
            extra_path.append(str(Path(cuda_home) / "bin"))
    env["PATH"] = ":".join(extra_path + ([path] if path else []))
    if backend == "hip":
        torch_ld = "/opt/rocm/lib"
    elif Path("/usr/local/cuda/lib64").is_dir():
        torch_ld = "/usr/local/cuda/lib64"
    else:
        torch_ld = ""
    if torch_ld:
        old_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = torch_ld + (":" + old_ld if old_ld else "")

    tmp = Path(tempfile.mkdtemp(prefix="reduce-vecdot-quick-"))
    rstsr_ck = tmp / "rstsr.checksum.csv"
    torch_ck = tmp / "torch.checksum.csv"
    print(f"# backend={backend} torch={args.torch_device} rust={args.rust_device}")
    print(f"# rstsr={rstsr_path} torch_python={torch_python}")

    rust_cmd = [
        str(TASK_DIR / "scripts" / "run_rust_bench.sh"),
        "--rstsr-path",
        rstsr_path,
        "--backend",
        backend,
        "--section",
        "all",
        "--checksum-only",
        "--out",
        str(tmp / "rstsr.timing.csv"),
        "--checksum",
        str(rstsr_ck),
        "--device",
        str(args.rust_device),
    ]
    target_dir = args.target_dir or env.get("RSTSR_BENCH_TARGET_DIR")
    if target_dir:
        rust_cmd += ["--target-dir", str(Path(target_dir).expanduser().resolve())]
    if args.filter:
        rust_cmd += ["--filter", args.filter]

    torch_cmd = [
        torch_python,
        str(TASK_DIR / "bench_py" / "bench_torch.py"),
        "--section",
        "all",
        "--checksum-only",
        "--out",
        str(tmp / "torch.timing.csv"),
        "--checksum",
        str(torch_ck),
        "--device",
        args.torch_device,
    ]
    if args.filter:
        torch_cmd += ["--filter", args.filter]

    ok = run_logged(rust_cmd, tmp / "rstsr.log", env)
    if ok:
        ok = run_logged(torch_cmd, tmp / "torch.log", env)
    if not ok:
        print(f"# artifacts kept at {tmp}")
        return 1

    rc = compare(rstsr_ck, torch_ck, TASK_DIR / "cases", args.filter or "", args.strict)
    if args.keep or rc != 0:
        print(f"# artifacts kept at {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from-prefix", help="compare existing results instead of running: PREFIX_rstsr.checksum.csv / PREFIX_torch.checksum.csv")
    ap.add_argument("--backend", choices=["hip", "cuda"], help="default: auto-detect")
    ap.add_argument("--rstsr-path", help="rstsr checkout or facade dir (default: ../../rstsr/rstsr)")
    ap.add_argument("--target-dir", help="cargo target dir (default: RSTSR_BENCH_TARGET_DIR or run_rust_bench.sh default)")
    ap.add_argument("--torch-python", help="torch python (default: BENCH_PYTHON or auto-detect)")
    ap.add_argument("--torch-device", help="torch device (default: cuda:1 on HIP, cuda:0 on CUDA)")
    ap.add_argument("--rust-device", help="Rust device ordinal (default: 1 on HIP, 0 on CUDA)")
    ap.add_argument("--filter", help="comma-separated case filter (same semantics as the harnesses)")
    ap.add_argument("--strict", action="store_true", help="also fail on the documented known exceptions / no-torch-ref rows")
    ap.add_argument("--keep", action="store_true", help="keep temporary logs/checksum CSVs")
    args = ap.parse_args()

    if args.from_prefix:
        prefix = Path(args.from_prefix)
        if not prefix.is_absolute() and (TASK_DIR / prefix).exists():
            prefix = TASK_DIR / prefix
        rstsr_ck = Path(str(prefix) + "_rstsr.checksum.csv")
        torch_ck = Path(str(prefix) + "_torch.checksum.csv")
        for p in (rstsr_ck, torch_ck):
            if not p.is_file():
                raise SystemExit(f"error: missing {p}")
        print(f"# comparing existing checksum files: {rstsr_ck} and {torch_ck}")
        return compare(rstsr_ck, torch_ck, TASK_DIR / "cases", args.filter or "", args.strict)
    return live_checks(args)


if __name__ == "__main__":
    raise SystemExit(main())
