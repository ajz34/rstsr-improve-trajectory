# frag-11: Einsum (4 rows)

Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. 4 rows in one subgroup, kept concise. `Ref` is INTERNAL ONLY
and must be stripped from public book tables. Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.11, subgroup 11.1. Design:
[CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md). `src:` marks a spot check against current RSTSR source
(`/home/a/rstsr_pack/rstsr`, HEAD `7e88c4fc`, workspace version 0.11.0-alpha.1); `src:` paths are relative to
`crates-plugin/rstsr-tblis/src/` unless they name another crate.

## 11. Einsum

### 11.1 TBLIS einsum and tensordot (4)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.einsum("ij,jk->ik", a, b)` | `rt::tblis::einsum("ij,jk->ik", [&a, &b], true, None)` | conditional: `tblis` feature plus a user-linked TBLIS library; operands as one list, `true` is the path optimizer and `None` the memory limit | linalg 4.x / C19; src: `einsum_impl.rs:65-76` |
| fallible einsum | `rt::tblis::einsum_f("ij,jk->ik", [&a, &b], true, None)` | different: the plain form panics | linalg C19; src: `einsum_impl.rs:202-213` |
| `np.einsum(..., out=c)` | `rt::tblis::einsum_with_output("ij,jk->ik", [&a, &b], true, None, c.view_mut())` | different: returns `Result<()>`; the output is a dynamic-dim `TensorMut` | linalg C19; src: `einsum_impl.rs:81-93` |
| `np.tensordot(a, b, axes)` (TBLIS path) | `rt::tblis::tensordot(&a, &b, axes)`,<br/>`rt::tblis::tensordot_f(&a, &b, axes)` | conditional: converts the axes pair to einsum subscripts; core `rt::tensordot` is the native path | linalg C19; src: `tensordot_impl.rs:7-17,61-71` |

Subgroup note (limitation): operand strides are handed to TBLIS unchanged, with no materialization, and the TBLIS binding documents negative
strides as untested (`einsum_impl.rs:109-115`; `tblis-0.2.6/src/containers.rs:18-19`); subscripts may be non-ASCII, at most 128 characters
with 52 recommended (`einsum_impl.rs:29-31`). Details in API docs.

Subgroup note (surface): `tensordot_with_output`, `tensordot_with_output_f` and `from_tblis_tensor` are public but not in the `rt::tblis`
prelude (`prelude.rs:6-7`), and the in-place `einsum_from` method needs `rt::tblis::TblisEinsumFromAPI` in scope (`einsum_impl.rs:235-263`).

Device note: `Device coverage: some/mixed.` (the TBLIS plugin needs a rayon-capable CPU device with `Raw = Vec<T>`, so not `DeviceCpuSerial`;
CUDA/HIP provide the same-signature entries `rt::cuda::einsum` and `rt::hip::einsum` on cuTENSOR/hipTensor, which decline without a loadable
library and refuse negative-stride operands at the tensor descriptor; details in API docs).

## Focused semantic review for this fragment

1. Device note correction: the outline says the TBLIS path is "not on `DeviceCpuSerial`, CUDA, or HIP". That is true for `rt::tblis`, but
   CUDA/HIP ship einsum and tensordot entries with the same signatures (`crates-device/rstsr-cuda/src/einsum/mod.rs:10-11`, `src/einsum/doc.md`,
   `src/einsum/hip-doc.md`). The note now says so; confirm whether group 13.4 should carry the same pointer.
2. Limitation note correction: the outline's "refused by the descriptor path ... entries normally return `UnImplemented`" describes the
   CUDA/HIP cuTENSOR/hipTensor path, not TBLIS. The TBLIS conversion passes strides through and the binding marks negative strides untested.
   Confirm the rewritten wording.
3. `einsum_with_output` cell: `output` is typed `TensorMut<T, B>` (`einsum_impl.rs:86`), so the outline's bare `c` does not typecheck; the cell
   uses `c.view_mut()`, which needs an `IxD` output tensor.
4. `einsum` and `tensordot` bounds: both require `T: TblisFloatAPI` and `B: DeviceAPI<T, Raw = Vec<T>> + DeviceRayonAPI`
   (`einsum_impl.rs:71-73`, `tensordot_impl.rs:13-14`), and all operands must be on the same device (`einsum_impl.rs:161-172`). Confirm the
   short feature/library clause is enough for the page.
5. `optimize` and `memory_limit` arguments: `bool` implements `PathOptimizer` and `Option<SizeType>` converts into `SizeLimitType`
   (`opt-einsum-path-0.2.0/src/paths/mod.rs:176`, `src/typing.rs:43`); the bare `true` and `None` spelling is the one used by the in-crate
   doc example (`einsum_impl.rs:57-62`).
