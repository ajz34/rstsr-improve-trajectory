---
name: cublas-ztrsm-v2-alpha-alignment-sigsegv
description: Measured 2026-12-14 (CUDA 13.4, cuBLAS 13.8, sm_120) — `cublasZtrsm_v2` dispatches into cuBLASLt, whose `movdqa` load of the `Complex<f64>` alpha SIGSEGVs on a Rust-stack 8-byte-aligned reference; pass alpha from 16-byte-aligned storage (`#[repr(C, align(16))]`), and the fault surfaces only in a debug build through the `entry_linalg_cuda` c64 cho_solve/lu_solve tests
metadata:
  type: reference
---

Found while wiring `trsm` to the compute policy (rstsr branch
`261214/cuda-linalg-compute-policy`, commit `692efe3d`): after the wiring,
`entry_linalg_cuda` `func_c64::{cho_solve,lu_solve}` SIGSEGV'd in a debug
build while every `entry_develop` test was green.

- **GDB:** the fault is in `libcublasLt.so.13`, a `movdqa` (16-byte aligned
  SSE load) on the address of the `alpha` argument; the 8-byte-aligned
  address came from `&Complex<f64>` on the Rust stack (`Complex<f64>` has
  8-byte alignment).
- **Why only c64 and only that path:** `cublasZtrsm_v2` (and only the
  `Z` entry) is routed by cuBLAS 13.x into cuBLASLt, which expects the
  16-byte-aligned scalar the cuBLASLt API documents for `Complex<f64>`
  pointers. `cublasDtrsm_v2` (an `f64`, 8 bytes) and the 32-bit entries
  never hit the aligned load; a release build happened to place the
  argument at a 16-byte boundary, so the fault was build-shape-dependent —
  a textbook case of a green `entry_develop` hiding a real defect.
- **Fix:** `trsm.rs` wraps `alpha` in `#[repr(C, align(16))] struct
  AlignedScale<T>(T)` before the FFI call. Keep this in any future typed
  cuBLAS entry that passes a `Complex<f64>` scalar by reference (gemm
  already passes `alpha` from its own aligned storage).
- **Lesson:** when a CUDA library SIGSEGVs on an argument that a plain
  `cargo test --release` tolerates, suspect an alignment contract of the
  library's internal Lt dispatch before suspecting the stream or the
  pointer lifetime; `gdb --args` on the `--test-threads=1` test binary
  with `RSTSR_DEV=1` shows the faulting `.so` and instruction in one run.
- **Harness trap:** a probe written as `examples/probe_*.rs` must be
  removed before `git status` is read as clean — the crate has no
  `examples/` directory, so `cargo run --example` creates one.
