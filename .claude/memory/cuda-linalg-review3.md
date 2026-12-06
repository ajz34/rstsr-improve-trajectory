---
name: cuda-linalg-review3
description: "2026-12-06 review round 3 of 261203/cuda-linalg-w1 at 92bc4561 (D62): the tril/triu generic-floor kernel kept the wrong triangle and no test reached it (the view overload makes the input contiguous first — test an in-place kernel through view_mut); owner settled the prelude placement (accepted), O7 (poisoned stays), doc.md (wired as module docs); fixes COMMITTED on his word as `856ae19b`..`4131f5c5` (= `patches/0018`); head `4131f5c5`, nothing pushed."
metadata:
  type: project
---

Review round 3 (two axes: documented standards, spec), every point
re-reviewed; owner's words verbatim in `DECISIONS.md` D62.

- **Defect found and fixed** (uncommitted, `patches/0018` on `92bc4561`):
  `kernels/tri.rs` generic floor (`rstsr_tri_generic`) kept
  `keep_lower ? d >= 0 : d <= 0` with `d = j − i − k` (CPU `tril` keeps
  `d ≤ 0`), and decoded `(i, j)` row-major while `rstsr_iter_offset` walked
  column-major. Fix: the CPU predicate and a decode that follows the walk;
  the `col_major` argument STAYS (it only picks the write pattern — walking
  the axis with the smaller stride keeps the writes dense), now chosen from
  the operand's strides, not the device order. Under the column walk the
  matrix axes are the slowest two: `i + nrow*j = lin / (total / (nrow*ncol))`.
- **Test trap:** `rt::tril((&view, k))` is the `(TensorView, isize)` overload,
  which calls `into_contig_f` first — a strided *view* never reaches the
  generic kernel (one unit stride after the copy). The floor is reached only
  through `(TensorMut, isize)` / `(Tensor, isize)`: `rt::tril((a.i_mut(..),
  k))` on a doubly-strided slice. Make the slice non-square so a wrong decode
  cannot cancel out, and with a batch axis (the column walk's decode counts
  the batch positions). Use a **moderate `k`** too: `tri_extreme_k_matches_cpu`
  clamps `k` to ±n, so its cells are all-or-nothing — they catch an inverted
  predicate but a mis-decode passes (seen in a mutation run).
- **Owner decisions:** `overwritable_convert*` stay in `rstsr_structs` (PR 1
  prelude question closed); `poisoned()` stays as the infallible twin of
  `poisoned_f` (O7 closed); the three `doc.md` are wired
  (`#![doc = include_str!("doc.md")]` as in `matmul`/`einsum`; check with
  `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p rstsr-cuda --features
  docs` — a link to `crate::einsum::tensordot` is ambiguous, function and
  module).
- Other rows: `alloc_trace` counted a refused allocation (`new_f` incremented
  before the fallible steps); the `i32` refusal unit tests were written and then
  **dropped on the owner's word** (D63: `i32::try_from(..)?` tells enough — his
  taste: no verbose unit tests restating a one-line guard); `stacked`/`stack_tensor` live once in the shared
  `linalg_func/mod.rs` (generic `stack_tensor<T>` needs `<DeviceBLAS as
  DeviceRawAPI<T>>::Raw: Clone` and `OpAssignAPI<T, IxD>` for the Cow's
  `into_owned`; never `.into_owned()` right after `asarray` in generic code —
  it drags the CUDA assign bounds in).
  Owner's taste: `t.into_contig(order)` over `to_contig_f(..).unwrap()
  .into_owned()`; `.into_dyn()` right after `asarray` is redundant (its Out
  is `Tensor<T, B, IxD>`); `rt::asarray((&slice, layout, &device))` is a
  zero-copy VIEW for `Raw = Vec<T>` devices only — CUDA has no such overload,
  and a view of golden data must never feed an in-place entry.
- Gate recipe that worked here: `/tmp/ob-lib` recreated from
  `~/miniconda3/pkgs/libopenblas-0.3.30-openmp_hd680484_4` (see
  `blas-lapacke-mkl-test-env`); CUDA runs with `CUDARC_CUDA_VERSION=13020`
  and the ambient `LD_LIBRARY_PATH` (libcutensor is on it). Numbers: CUDA
  `--lib` 174, `entry_develop` 218 (`alloc_trace`), `entry_linalg_cuda` 35,
  `entry_row_cuda` 249; OpenBLAS 403 (`--lib` is 172 after D63).
- **Committed (D64, "Okay. You can make a git commit on this.")** as six
  commits `856ae19b`..`4131f5c5` on `92bc4561`; nothing pushed (push needs
  its own word, fork remote `ajz34`). The skill's `coauthor.sh` prints
  `DeepSeek Harness`; the branch's older commits spell `Deepseek Harness`.
