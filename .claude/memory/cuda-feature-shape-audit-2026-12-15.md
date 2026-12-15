---
name: cuda-feature-shape-audit-2026-12-15
description: 2026-12-15 CUDA device feature/shape/stride audit at rstsr a73ec1cd — trait diff, gaps, shape refusals, new vecdot/index_put bugs, living tracker location.
metadata:
  type: project
---

2026-12-15 audit of `rstsr` CUDA device vs `DeviceOpenBLAS` at `main @ a73ec1cd`; deliverable
is `2026-12-15-cuda-feature-tracker/` (README, TRACKER, FEATURE-GAPS, SHAPE-STRIDE,
EXISTING-TRACKERS, EVIDENCE; raw findings 01–05; runtime/compile probes; regenerated trait diff).

- Trait diff: 272 OpenBLAS / 208 CUDA / 166 both / **81 OpenBLAS-only** / 14 CUDA-only.
  81 = **44 real gaps** (27 core + 15 `rt::linalg` + 2 aliases) + 37 non-gaps (26 BLAS driver
  tier + 2 CPU-only + 9 host-closure). CUDA linalg implements 23 of 38 entries; missing 15:
  `eig`, `eigvals`, `lstsq`, `expm`+6 trig/hyperbolic (reachable), `schur`/`logm`/`sqrtm`/
  `fractional_matrix_power`/`funm` (Schur/TRSYL blocked). `eig`/`eigvals` route:
  `cusolverDnXgeev` (CUDA >= 12.6); generalized eig has no `ggev`.
- No current tracker before this dir; `2026-11-24-cuda-status-roadmap` and
  `2026-11-29-cuda-openblas-parity` are pre-merge snapshots; later dirs are subsystem/campaign
  records. Old trait counts 272/171/141/106/2 are obsolete. Current `main` docs also stale:
  `lib.rs:77` lists `allclose` absent, `lib.rs:61-64` take/put claim, `lib.rs:53` tensordot
  "view-only", `tests/README.md:133` ReduceAcc f32/f64 only, CI "216 tests".
- New correctness/behaviour bugs: empty `vecdot` returns uninitialised output (observed `1` vs
  BLAS `0`; `kernels/reduce.rs:194-196` early return; `[2,0]x[2,0]->[2]` InvalidLayout);
  complex `vecdot` admitted by `T: CudaDType` but NVRTC fails (no complex zero/shuffle) and no
  conjugation; `index_put` refuses duplicate indices vs CPU last-write-wins; `vecdot` f16/bf16
  works (100-elem = 200.0 both; half accumulation) — do not claim half vecdot is broken.
- Shape/stride CUDA-only refusals: reductions need one contiguous contracted block (gapped
  refused; >32 keep axes); args need C-order contracted block (2 shared NaN tests runtime-skip);
  vecdot broadcast/non-unit/gapped/enum-mismatch/destination refusals; cross rank-generic >4
  unsquashable axes; cuTENSOR
  negative strides on operands/output + libcutensor required + NoOptimize <=3 operands; naive
  matmul batch rank >16 (integer; singleton axes count). Stacked `trace` works (probe; do not
  claim it is refused). All 23 linalg entries otherwise
  shape/stride-equivalent to BLAS; negative-stride linalg/matmul unverified (`u64` stride pack).
- Stale test exclusions: `test_diff` blocker is `mapv` (integer diff works); same-dtype int
  `clip` works (mixed promotion is the blocker); `test_arithmetic` blocker is mixed-width `pow`;
  trace/vecdot reasons inaccurate. 249 enabled shared tests vs 32 excluded files / 256 tests.
- Baseline re-run: `--lib` 307, `entry_develop` 299, `entry_linalg_cuda` 206 all pass.
- Probes and exact refs live in the tracker directory; re-run `scripts/trait_inventory.py`
  before reusing counts. No `rstsr` files were modified.
