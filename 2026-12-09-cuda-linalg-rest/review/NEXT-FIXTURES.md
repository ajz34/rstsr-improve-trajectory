# Proposed next fixtures (after `f45a94ee` + `d079abcf`)

Head: `261209/cuda-linalg-rest` at `d079abcf` (ahead 2, not pushed, clean tree).
Review record: [`LEAD-AGGREGATE.md`](LEAD-AGGREGATE.md). This file is a proposal, not an edit to
`rstsr`.

## Already covered at this head

- R-1: `test_det_nd_batch_axes` and `test_slogdet_nd_batch_axes` in the shared f64/c64 bodies
  (`[2,3]` batch, both orders, det view + owned). Verified on hardware: 4/4 pass,
  `entry_linalg_cuda` 206 tests.
- F-1: `modes_64f` (classic, `cublasGemmEx`, chain; Lt decline) and `fixedpoint_mantissa_bits`
  (classic/Ex/chain). Verified on hardware: 2/2 pass.
- R-2/R-3: `cargo check -p rstsr --features cuda` without `CUDARC_CUDA_VERSION`, and
  `cargo check -p rstsr-cuda --features cuda-12060` on nvcc 13.4. Both pass.

The four new det/slogdet cells pin the slot mapping. The fixtures below extend that guard and
start on the still-open findings.

## Next fixtures

The aggregate report merged the sub-reviews' IDs into `R-1`..`R-33`; the **original IDs** are the
sub-review IDs (`L-*` lead, `S1-*` driver, `S2-*` shared, `KT-*` kernels/tests, `S4-*` entries).
`F-1` is the post-review fixed-point finding and has no original ID. Full map in the appendix.

Priority: P0 = next, red test that defines a fix; P1 = guard/coverage now; P2 = later backlog.
"Now" = expected result at `d079abcf`; **red** means it fails until the named fix lands.

| ID | P | Fixture | File | Case | Assertion | Finding (R / original) | Now |
|---|---|---|---|---|---|---|---|
| N1 | P0 | `stacked_singular_getrf_reports_its_slot` | `rstsr/crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs` | n=4, batch 4, slot 2 singular (zero row); RowMajor + ColMajor via the existing `stack()` helper | default: `poisoned_f` = (`Lapack GETRF`, **2**, info>0); det/slogdet/inv slot 2 all NaN; slots 0/1/3 match the 2-D call within 1e-12. `linalg_check_info`: `det_f`/`inv_f` error contains `slice 2` and `info =` | **R-6** / L-9, KT-1, S4-5 | **red**: slice 0 |
| N2 | P0 | `stacked_singular_gesv_reports_its_slot` | same file | A `[2,3,4,4]`, b `[2,3,4,2]`, slot (1,1) singular; both orders | default: x slot all NaN; other slots residual `max|Ax-b| < 1e-10`; poison = (`Lapack GESV`, **slot 1**, info>0). Flag: error contains `slice 1` and `info =` | **R-5** / S1-6, S4-2; **R-6** / L-9, KT-1, S4-5 | **red**: RowMajor x = RHS; slice 0 |
| N3 | P0 | `stacked_singular_sysv_reports_its_slot` | same file | symmetric A `[2,3,4,4]` with slot 1 singular; both orders | x slot all NaN; poison (`Lapack SYSV`, **slot 1**); flag names the slice | **R-6** / L-9, KT-1, S4-5 (`sysv` already reports both outputs, S1-6) | **red**: slice 0 |
| N4 | P1 | `test_det_nd_batch_axes_rank3` / slogdet twins | `rstsr/rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/{det,slogdet}.rs` (and c64) | batch `[2,1,3]` and a **permuted** batch view of a `[2,3,n,n]` tensor; both orders | every slot equals the 2-D call; shape is the batch shape; no poison | **R-1** / S4-1 | green |
| N5 | P1 | `zero_size_entries_are_empty` | `rstsr/crates-device/rstsr-cuda/tests/entry_develop/test_linalg_entries.rs` | `[0,3,n,n]`, `[2,0,n,n]`, `[n,n,0]`, n=0 `[0,0]`, batch `[2,3,0,0]` for det/slogdet/inv/ldl/solve_general/solve_symmetric | det 0×0 = 1; slogdet = (1, 0); inv/ldl/solve outputs are empty with the batch shape; no poison; no panic | **R-33** / KT-13 | likely green; some branches untested |
| N6 | P1 | `fixedpoint_routes_agree` | `rstsr/crates-device/rstsr-cuda/tests/entry_develop/test_matmul_modes.rs` | 200×300×180 and a batched `[4,200,300]`; a wide-range data variant (`1e-3..1e3`) | `rel_err(classic, ex) <= 1e-12`; each vs CPU `<= 1e-9`; chain matches classic | **F-1** / — (post-review) | green |
| N7 | P1 | `fixedpoint_shapes` | same file | batched, broadcast b `[1,k,n]`, transposed a/b, non-square; forced classic and Ex; alpha/beta if the entry exposes it | per-shape `rel_err` within 1e-9; forced Lt still errors `no enabled driver is a candidate` | **F-1** / — | green/red |
| N8 | P1 | 12.6-bindings test job (not a new test body) | CI / gate command | `cuda-12060` build, `modes_64f` + `fixedpoint_mantissa_bits` | pre-13.0 path: classic/Ex/chain error contains `fixed-point`; Lt `no enabled driver` | **F-1** / — | green under 12.6 |
| N9 | P2 | `padded_ldvl_driver_geev` | `rstsr/rstsr-blas-traits/src/util/util_eig.rs` (unit module) or `driver_impl/lapack/eig/geev.rs` tests | n=2, `ldvl=3`, 6-element buffers; `driver_geev` with both jobz arms | returns Ok; no panic; the used window is written | **R-4** / S1-4 | **red**: assert `n*ldvl` |
| N10 | P2 | solve oracles + cross-entry | `rstsr/crates-device/rstsr-cuda/tests/linalg_func/func_f64/mod.rs` (and c64), `lu_solve.rs`/`cho_solve.rs` | fill `general_solve_oracle`/`symmetric_solve_oracle`; per-slot `lu_solve` x vs `solve_general`; one wrong-permutation case | allclose 1e-10; a wrong permutation fails | **R-8** / L-5, S2-1, KT-4 | vacuous (None) |
| N11 | P2 | complex reduction large shapes | `rstsr/crates-device/rstsr-cuda/tests/entry_develop/test_reduce_complex.rs` | 64 contracted (U4), 4096 (split + thread combine), 4096 with 2..8 outputs (warp combine), >32 contracted (stage-2); assert `len` | matches CPU `f64`; the split/U4/warp templates compile | **R-9** / KT-5 | 12-element fixture only |
| N12 | P2 | ratchet guards | `rstsr/crates-device/rstsr-cuda/tests/entry_develop/test_statement_parity.rs` | duplicate `PAIRS` entry; a row whose `used` set is empty; add `ref_impl_blas.rs` | duplicate is rejected; an empty comparison fails; the file is covered | **R-7** / L-3, L-4, KT-2, KT-3 | duplicate/vacuous slogdet row passes |

Already landed (for the same mapping):

| R | Original | Commit |
|---|---|---|
| R-1 | S4-1 | `f45a94ee` |
| R-2 | L-1 | `f45a94ee` (default path; `--no-default-features` still needs an explicit version) |
| R-3 | L-2, S1-1 | `f45a94ee` |
| F-1 | — (post-review) | `d079abcf` |

## Recommended order

1. **N1–N3** — these are the user-visible remainder of the failure policy. They fail now, they are
   small, and each maps to one code fix (R-6 `with_slice_index`, R-5 `gesv` output report +
   `solve_stack_enumerated_f`, R-6 for `sysv`). Add them first; then fix until green.
2. **N4–N5** — cheap regression guards for the just-fixed R-1 and the untested empty branches.
3. **N6–N8** — F-1 guards; N6 is the one that would have caught the original "Ex is native" error
   (it compares the two routes, not just each against the CPU). Run N8 in the 12.6 job.
4. N9–N12 as the review backlog allows.

## Notes / decisions

- N1–N3 are device-specific (`tests/entry_develop`), not shared `linalg_func` bodies: the CPU
  raises on a singular factor while the CUDA default policy fills NaN and records, so a shared
  body cannot assert both. N4/N5 are shared where the CPU behavior is the same; N5's empty-branch
  values are CPU-agreeing (det 1, slogdet (1,0)).
- N6's first assertion is deliberately tighter than the emulation tolerance: if `cublasGemmEx`
  silently fell back to native FP64, classic and Ex would disagree at ~1e-9 (the exact/native gap
  seen with cuBLASLt), while two emulated runs agree at ~1e-12.
- N8 is a matrix addition, not a new test: the `#[cfg(not(cublas_fixedpoint_math))]` arm is
  unreachable in the 13.4 test build.
- R-4/R-8 need code (or test-helper) changes before their fixtures can be green; N9/N10 are the
  TDD order.
- The F-1 record in the review README/aggregate still says "working tree, uncommitted"; the code
  is now `d079abcf`. Update the record when convenient.

## Appendix: R-ID ↔ original ID (all 33)

The aggregate's cross-reference; `R-1`..`R-33` are only shorthand for the merged findings.

| R | Original | R | Original |
|---|---|---|---|
| R-1 | S4-1 | R-18 | L-7, S1-11, KT-12 |
| R-2 | L-1 | R-19 | L-8 |
| R-3 | L-2, S1-1 | R-20 | S1-12 |
| R-4 | S1-4 | R-21 | S1-14 |
| R-5 | S1-6, S4-2 | R-22 | S1-15 |
| R-6 | L-9, KT-1, S4-5 | R-23 | S1-16 |
| R-7 | L-3, L-4, KT-2, KT-3 | R-24 | S1-17 |
| R-8 | L-5, S2-1, KT-4 | R-25 | S1-13 |
| R-9 | KT-5 | R-26 | S1-18 |
| R-10 | S1-2 | R-27 | S2-2 |
| R-11 | S1-3 | R-28 | S2-3 |
| R-12 | KT-6, S4-6 | R-29 | S2-4 |
| R-13 | L-6 | R-30 | KT-7 |
| R-14 | L-10, S4-3, S4-4, KT-8, KT-9 | R-31 | KT-10 |
| R-15 | S1-5 | R-32 | KT-11 |
| R-16 | S1-7 | R-33 | KT-13 |
| R-17 | S1-8, S1-9, S1-10 | F-1 | — (post-review) |
