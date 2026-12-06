<!-- Draft; opened only on the owner's word. Base: main (678f4fd); head: a branch at 9312542 (59ee7a2, 9312542). -->

Title: `rstsr-core: own the linalg ownership helpers (overwritable_convert, TensorMutable, get_output_order) and drop their Raw = Vec<T> pins`

```md
# Changes

## Enhancement

- `overwritable_convert`, `overwritable_convert_with_order`, `TensorMutable` (and the
  `TensorMutable1`/`TensorMutable2` aliases) and `get_output_order` now live in
  `rstsr-core`, next to the tensor types they govern; `rstsr-blas-traits` re-exports
  them at their old paths, so existing imports keep working.
- These helpers no longer require `Raw = Vec<T>` or `T: Clone`, and `solve_stack_f` /
  `solve_stack_enumerated_f` of `rstsr-linalg-traits` no longer require `Raw = Vec<T>`: a
  fresh working buffer is gathered through the device's own assignment primitives, so a
  device whose raw storage is not a host vector can use the same ownership rule (fresh
  buffer, in place, work buffer written back).

# Details

- `Raw = Vec<T>` pinned the ownership rule to host-vector devices; the relocation to
  core, rather than narrowed bounds in place, lets a device without a BLAS library
  (CUDA) use the rule without depending on `rstsr-blas-traits`.
- The fresh buffer is produced by a private gather (`uninit_impl` →
  `assign_arbitary_uninit` → `assume_init_impl`) instead of `into_contig_f`; the
  ownership-rule tests moved with the functions.
- OpenBLAS `lapacke` linalg entries 403/403 and driver impls 132/132 after the move;
  every CPU consumer compiles.

PR summarized by
- Agent: Deepseek Harness
- Model: glm-5.4
```
