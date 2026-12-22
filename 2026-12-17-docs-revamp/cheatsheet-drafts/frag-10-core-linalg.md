# frag-10: Core array-API linear algebra (12 rows)

Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. 12 rows across four subgroups. `Ref` is INTERNAL ONLY and
must be stripped from public book tables. Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.10, subgroups 10.1 to 10.4. Design:
[CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). `src:` marks a spot check against current RSTSR source
(`/home/a/rstsr_pack/rstsr`, HEAD `7e88c4fc`, workspace version 0.11.0-alpha.1); `src:` paths are relative to `rstsr-core/src/` unless they
name another crate.

## 10. Core array-API linear algebra

### 10.1 Matrix product and transpose (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `a @ b`, `np.matmul(a, b)` | `&a % &b`, `a.matmul(&b)`, `rt::matmul(&a, &b)` | different: `%` is matmul; stacked operands take the matrix axes from the device default order (last two under `RowMajor`) | core 3.10 / BC-24; src: `tensor/linalg/matmul.rs:133,473,529` |
| GEMM-style accumulate | `rt::matmul_from(&mut c, &a, &b, alpha, beta)`,<br/>`c.matmul_from(&a, &b, alpha, beta)` | RSTSR extra: `c = beta * c + alpha * (a @ b)`; the output comes first | core 3.10 / BC-24; src: `tensor/linalg/matmul.rs:228,606` |
| `np.matmul(a, b, out=c)` | `rt::matmul_with_output(&a, &b, &mut c)`,<br/>`a.matmul_with_output(&b, &mut c)` | different: writes the plain product into a caller buffer; `c` is not read | core 3.10 / BC-24; src: `tensor/linalg/matmul.rs:402,566` |
| `np.linalg.matrix_transpose(a)` | `rt::matrix_transpose(&a)`, `a.matrix_transpose()`,<br/>`a.into_matrix_transpose()` | different: view and consuming forms; swaps the last two axes only, unlike `a.t()` | core 3.10 / BC-24; src: `tensor/linalg/matrix_transpose.rs:107,131,147,161` |

Device note: `Device coverage: some/mixed.` (CUDA/HIP validate the dtype triple at run time with a fixed error precedence, have no batch-rank
cap, do not implement `ext_matmul`, and print a one-time stderr notice when a mixed-dtype product runs on the naive kernel; details in API
docs).

### 10.2 Contractions and trace (6)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.trace(a)` | `a.trace(())`, `rt::trace(&a, None)`,<br/>`rt::trace(&a, (offset, axis1, axis2))` | different: the two summed axes are removed, so 2-D input gives a 0-d tensor; default axes follow the device order, an explicit triple pins them | core 3.10 / BC-24; src: `tensor/linalg/trace.rs:19-27,187,267` |
| `np.trace(a, dtype=...)` | `a.trace_with_dtype::<T>(())` | RSTSR extra: accumulator dtype, cast inside the sum; plain `trace` returns the device accumulation type | core 3.10; src: `tensor/linalg/trace.rs:224-234,291-298,427-440` |
| `np.outer(a, b)`, `np.linalg.outer(a, b)` | `rt::outer(&a, &b)`, `a.outer(&b)` | different: both operands must be 1-D, as in `np.linalg.outer`; top-level `np.outer` flattens instead | core 3.10 / BC-24; src: `tensor/linalg/outer.rs:83,142,250` |
| `np.tensordot(a, b, axes)` | `rt::tensordot(&a, &b, axes)`, `a.tensordot(&b, axes)` | different: a bare `[0, 1]` means the same axes on both sides, a 2-tuple is the `(axes_a, axes_b)` pair, `None`/`()` default to 2 | core 3.10 / BC-24; src: `tensor/linalg/tensordot.rs:138-150,207,333` |
| `np.cross(a, b, axisa, axisb, axisc)` | `rt::cross(&a, &b, axis)`, `a.cross(&b, axis)` | different: one shared axis of size 3, `None`/`()` is the last axis; no per-operand axes and no conjugation | core 3.10 / BC-24; src: `tensor/linalg/cross.rs:81-87,136,291` |
| `np.vdot(a, b)`, `np.vecdot(a, b, axis=-1)`, `np.inner(a, b)` | `rt::vecdot(&a, &b, None)`,<br/>`rt::vecdot(&a, &b, (axes_a, axes_b))` | different: conjugate contraction along named axes, not a flattened `vdot`; `np.inner` has no separate name | core 3.10 / BC-24; src: `tensor/linalg/vecdot.rs:145-174,208,431` |

Subgroup note: `ext_matmul`, `ext_outer`, `ext_tensordot`, `ext_cross`, `ext_vecdot` and the remaining `*_from` forms (`outer_from`,
`tensordot_from`, `vecdot_from`) fold into the rows above as variants; keep them out of separate rows.

Device note: `Device coverage: some/mixed.` (on CUDA/HIP `rt::tensordot` runs on the cuTENSOR/hipTensor engine, declines without a loadable
library, and refuses negative-stride operands; `vecdot`, `outer`, `cross` and `trace` do not pass through the matmul chain; details in API
docs).

### 10.3 Norm boundary (1)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.linalg.norm(a)` (matrix) | `rt::linalg::matrix_norm`, `rt::linalg::vector_norm` | different: core `a.l2_norm()` is the vector 2-norm only; needs the `linalg` feature, `ord` forms in 12.5 | core 3.10 / BC-16; linalg 4.5; src: `rstsr-linalg-traits/src/prelude.rs:11-22` |

Device note: see 12.5.

### 10.4 Missing contractions (1)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.kron(a, b)`, `np.dot(a, b)`, `np.inner(a, b)` | (none) | not available: nearest `tensordot`, `matmul`, `vecdot` | core 3.10; src: no `kron`, `dot` or `inner` in `rstsr-core/src` or `rstsr-linalg-traits/src` |

Device note: not applicable.

## Focused semantic review for this fragment

1. `matmul_from` row: the argument order is now source-verified as `(c, a, b, alpha, beta)` (`tensor/linalg/matmul.rs:228-243`, doc example
   `:192`), which resolves outline §4 item 4. Confirm the cell before publication.
2. `trace` rows: plain `trace` returns `Tensor<B::TOut, B, IxD>`, the device accumulation type, not necessarily the input dtype
   (`tensor/linalg/trace.rs:187-197`). Decide whether the accumulation-type clause stays in the `trace_with_dtype` cell or moves to API docs.
3. `trace_with_dtype` cell shows only the method turbofish form, which is the form exercised by the in-source test
   (`tensor/linalg/trace.rs:439`); the free function needs `TOut` from context or `rt::trace_with_dtype::<_, T>(&a, ())`.
4. `tensordot` row: the source carries an efficiency notice that general axis pairs fall back to a naive kernel and that
   `rt::tblis::einsum` is preferred when efficiency matters (`tensor/linalg/tensordot.rs:72-81`). Decide whether that belongs in this cell
   or only in group 11.
5. `cross` row: for operands of different rank the broadcasting alignment, and therefore whether `axis` is shared at all, depends on the
   device default order (`tensor/linalg/cross.rs:20-33`). The row states the equal-rank contract only; confirm the wording.
6. Device notes: 10.1 and 10.2 were rewritten from the outline wording after source checks. The outline's "cross fallback" phrase could not
   be confirmed (CUDA `cross` is a device-generic expression over the elementwise kernels, `crates-device/rstsr-cuda/src/linalg/cross.rs`),
   and it was replaced by the `ext_matmul` and `tensordot`-engine facts.
7. Source inconsistency to resolve outside this fragment: `crates-device/rstsr-cuda/src/matmul/doc.md:199` says `rt::tensordot` is a scheduler
   over the matmul chain, while `crates-device/rstsr-cuda/src/einsum/tensordot.rs:1-27` says the cuTENSOR engine replaces the former view-GEMM
   impl and that `DeviceTensordotAPI` lives there. The code follows the second; the device note follows the code.
