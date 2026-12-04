---
name: blas-builders-need-less-than-the-seal
description: The rstsr-blas-traits builders (TRSM_, POTRF_, ...) are bounded by BlasDriverBaseAPI<T> (which pins Raw = Vec<T>, rayon and ~50 op bounds) but only use ~5 Raw-generic core ops; overwritable_convert[_with_order] and solve_stack_f pin Raw = Vec<T> vestigially — so a CudaBuffer device can share the builders by bound narrowing (non-breaking), revising R10's "whole driver tier unimplementable"
metadata:
  type: project
---

Verified 2026-12-03 at rstsr `678f4fd` (pre-grill discussion in
`2026-12-03-cuda-linalg/DISCUSSION.md` §1.3/§3.4).

- Every builder in `rstsr-blas-traits/src/{blas2,blas3,lapack_*}/` is
  `where B: BlasDriverBaseAPI<T> + XxxDriverAPI<T>`; `BlasDriverBaseAPI`
  (`src/trait_def.rs:14-87`) bundles three different things: storage shape
  (`DeviceAPI<T, Raw = Vec<T>>`, `MaybeUninit`/`blas_int`/`usize`/`bool`
  Raw pins), threading (`DeviceRayonAPI`, `BlasThreadAPI`) and the op bag of
  the whole linalg tier (`OpAbs`, `OpL2Norm`, `OpSign`, `Op_MutA_API<T, Ix2,
  fn(&mut MaybeUninit<T>)>` host closure, ...).
- What `TRSM_::run/internal_run` and `POTRF_::internal_run` actually call on
  `B`: `as_ptr`/`as_mut_ptr`, `get_output_order` (free fn), `flip_trans`
  (already `B: DeviceAPI<T>` + ops), `overwritable_convert[_with_order]`,
  `testify_ld` (core `TensorView`), `map_lapack_info` (free fn). Needed op
  bounds: `DeviceCreationAnyAPI<T>`, `OpAssignAPI<T, Ix2>`,
  `OpAssignArbitaryAPI<T, Ix2, Ix2>`, `OpConjAPI<T, Ix2, TOut = T>`.
- `util/util_tensor.rs::overwritable_convert[_with_order]` pins
  `B: DeviceAPI<T, Raw = Vec<T>>` but only calls `into_contig_f`,
  `to_contig_f`, `f_prefer`, `c_prefer`, `is_ref` — the pin is vestigial.
  Same for `rstsr-linalg-traits/src/stack.rs::solve_stack_f` /
  `solve_stack_enumerated_f` (`Raw = Vec<T>`). `StackLayout`,
  `stack_slice_at[_mut]`, `solve_plan`, `lstsq_plan` are already
  `B: DeviceAPI<T>`.
- `ref_impl_*_f` in `rstsr-linalg-traits/src/ref_impl_blas.rs` are
  `B: LapackDriverAPI<T>` AND call `device.with_blas_num_threads(..)` —
  they stay CPU-only; a GPU device writes its own entry bodies.
- The 38 `LinalgAPI<Inp>` traits (`traits_def.rs`, one `duplicate_item`
  table: `CholeskyAPI`/`cholesky`/`cholesky_f`, ...) are device-generic;
  only the `blas_impl/*.rs` tuple tables name `DeviceBLAS: LapackDriverAPI`.
- Builders always hand the thunk **column-major** (`TRSM_::internal_run`
  asserts `Some(ColMajor)`; `POTRF_` passes `ColMajor` literally), so the
  CPU `lapack` thunks' `RowMajor` bridge branches are dead from the
  builders' view — a column-major-only GPU thunk refuses `RowMajor` instead.
- Consequence: bound narrowing of the adopted builders would be
  non-breaking for the five CPU devices (they satisfy the wider seal) —
  **but the owner rejected sharing (2026-12-03)**: the CPU `*DriverAPI`
  traits are CPU-only and CUDA has its own driver tier (see
  `cuda-linalg-prediscussion`). This file stays as the *fact record* of
  why the lock-out is narrower than R10 said; do not re-propose builder
  sharing. The lapacke-translation skill has **no coverage** for a
  device-side-`info`/workspace-querying thunk, nor for a CUDA recipe
  (gap-notice rule applies).

**Update 2026-12-04 (final shape, owner-directed):** the four `Raw = Vec<T>`
pins are dropped with **no new core functions** — `to_contig.rs` stays
byte-identical. `overwritable_convert[_with_order]` + `TensorMutable{1,2}`
live in `rstsr-core/src/tensor/tensor_mutable.rs` (moved from blas-traits
util, D33) with a **private 12-line bound-free gather**
(`uninit_impl → assign_arbitary_uninit → assume_init_impl`) replacing the old
`into_contig_f` calls; `T: Clone` dropped as well. `get_output_order` moved
to `tensor/manipulation/output_order.rs`; blas-traits `util/` re-exports at
the same paths. The `Raw: Clone` bound of `into_owned_keep_layout` (and the
whole into_owned family, ~60 sites) is **load-bearing**: the borrowed branch
is a buffer-level `C::clone` (`DataCloneAPI` gated on `C: Clone`); a
bound-free replacement would re-gather, breaking the never-re-gathered
contract and leaving holes uninitialized. Verified: consumers compile,
OpenBLAS lapacke 403/403 + driver_impl 132/132, core 201 lib tests.
Patch: `2026-12-03-cuda-linalg/patches/0003-phase1-helper-relocation.diff`.
