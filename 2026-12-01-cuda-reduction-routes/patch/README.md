# Porting notes

`korder-reduce.patch` is the baseline diff for branch
`261201/cuda-reduce-korder`, based on `6e37343` / `main`. The implementation is
committed on that branch as `6bc956a` (feature) followed by the review commits
`05de2bf` (min/max split fix), `7f26f71` (stride-2 GPU test), `83e1f11` and
`187c16a` (dedup); the patch is the whole branch as one diff, kept for replay.
The branch is pushed to the fork and open as RESTGroup/rstsr#181.

To replay from a clean baseline checkout:

```bash
git checkout 6e37343
git apply /path/to/korder-reduce.patch
cargo test -p rstsr-cuda --lib
cargo test -p rstsr-cuda --test test_kernels
```

The patch touches seven files:

- `src/kernels/reduce_plan.rs` — `KeepMap`, `ReducePlanK`, lane/split planning,
  K-order classifier and host tests;
- `src/kernels/reduce_unary.rs`, `reduce_pair.rs`, `reduce_arg.rs` — K-order
  base, split, U4/U1 template, combine kernels (thread and warp styles);
- `src/reduce_ops.rs`, `src/arg_ops.rs` — switch reductions to the K plan;
- `tests/test_kernels.rs` — K-order/split/layout/f32/tie tests.

The contraction path (`classify_reduce`/`ReducePlan`/`vecdot`) is not
changed. `test_kernels` still has three environment-only failures on this
machine because `libcutensor` is not loadable; all 53 other tests pass, plus
`test_ops_wave` 26, `test_device_basic` 13, `test_einsum` 24 and the 163
crate-library tests.

Known limits: a contracted part that is not one constant-step block, arg on a
contracted block in non-logical order, keep rank > 32, and the f32
short-axis regression documented in `../notes/improve-plan.md`. The output
layout contract matches CPU-rayon `layout_for_array_copy(&lm, K)`, including
`keepdims`.
