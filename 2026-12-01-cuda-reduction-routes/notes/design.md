# Design: a stride-normalized reduction for rstsr-cuda

The measurements (`efficiency.md`) and the route reading (`routes.md`) point
at one design, not a list of special cases: **normalize the keep axes to
K order, describe each side as one unit run plus a few outer offsets, and
split the contraction across blocks when the output is short.** The CPU-rayon
implementation already does the first two; the GPU is missing the third.

## Requirements

1. Any ndim, any axis subset, C order, F order, sliced/transposed views.
2. Row-major and column-major both at the DRAM roof; a layout change must
   not change the algorithm's asymptotics.
3. No host round trip for a device result.
4. Deterministic (fixed tree/combine order), same numerics as the CPU for
   sum/mean/var/arg (ties, NaN).
5. No packing pass by default; packing only when it is provably cheaper
   (the stride-2 measurement says it usually is not).
6. One launch for the common case; a second launch or a semaphore only when
   the contraction is split.

## The key move: output in K order, not shape order

`layout_for_array_copy(&lm, K)` (already used by `reduce_axes`) returns a
dense layout in **K order** of the keep axes. Because it is dense in K order,
the flat index `j` over that layout is exactly the address:

```text
c[j]                       # no shape-order run required
j = i_inner + L * i_outer  # L = length of the unit-stride keep run
```

For the two rank-3 cases that are refused today:

| case | keep axes (shape order) | strides | K order | `L` | outer stride |
|---|---|---|---|---|---|
| C 3-D, reduce axis 1 | `(0,2)` | `(65536, 1)` | `(2,0)` | 256 | 65536 |
| F 3-D, reduce axis 1 | `(0,2)` | `(1, 65536)` | `(0,2)` | 256 | 65536 |

In both cases `j % 256` walks the unit axis and `j / 256` walks the other
axis; the output writes are 32 consecutive `c[j]` and the input reads are
32 consecutive elements. Both are coalesced. This is the whole fix for the
rank-3 middle case, and it costs one div/mod **per output group**, not per
element.

The same decomposition covers 2-D C/F, 3-D reduce-last, and any ndim: the
K-order prefix is the contiguous run, the suffix is the outer axes. If the
suffix has 2+ axes, carry a small `(shape[4], stride[4])` pair and do at most
3 div/mods per output; `ndim` is bounded in practice, and a fixed 8-slot
array keeps the kernel argument under 128 B.

## The contraction side: unit run + outer offsets

Symmetrically, `get_axes_composition(&ls)` gives the contracted part's
contiguous run `C` (sorted by `|stride|`) and its outer axes. Three cases:

1. **`C >= lanes` and unit stride** (one dense axis, or several dense axes
   folded): `m = lane; m < C; m += lanes`, exactly today's inner loop, with
   `step = 1`. This is the fast case and must stay byte-identical.
2. **A unit run shorter than `lanes`**: set `lanes = C.next_power_of_two()`
   (e.g. 16 for a 16-element contracted axis) and let each lane take one
   element; the outer contracted axes are a nested loop with their own
   strides. No sector waste.
3. **No unit run**: `lanes = 1`; the thread walks the contracted axes with
   nested counters and a running offset (`off += stride` per step). One add
   per element, no div. This is the direct strided fallback that replaces
   both the stride-2 refusal and the "lanes on a strided axis" waste.

The per-element body remains `fold(acc, a[off])`; only the offset
maintenance differs. A depth-3 nested loop covers all measured shapes; a
general N-d iterator (PyTorch's offset calculator) is not needed and is the
main source of CuPy's per-element cost.

## The occupancy fix: split the contraction, don't raise lanes

Today `lanes_need = ceil(512*256/n_out)` raises `lanes` when `n_out` is
small. That is exactly backwards for a strided contraction: it puts more
threads on the side that cannot coalesce. The fix:

- `lanes = 32` if a unit-stride contracted run exists (or `C` if smaller),
  else 1. Never raise it for occupancy.
- Choose `ctas_per_output = clamp(div_up(target_grid, grid), div_up(vpt, 256),
  div_up(vpt, 16))` (PyTorch's shape, `vpt` = values per thread), or simply
  `2` or `4` when `grid < 512`.
- Combine the partials with **last-block semaphores** (PyTorch's
  `mark_block_finished` + `global_reduce`): each block writes its partial to
  `partial[cta, j]`, `__threadfence()`, `atomicAdd(&sem[j], 1)`; the block
  that sees the last count re-reads the `ctas` partials in fixed CTA order
  and combines. One launch, deterministic, no second kernel. A per-output
  semaphore array is `n_out * 4 B`; for `n_out = 1` it is 4 B.
- For `n_out = 1` this turns 8 warps on one SM into 512 blocks across 36 SMs:
  the 10.3 ms serial chain becomes ~0.45 ms, a 22x win, and the combine is
  still a fixed tree.

Alternative: a two-stage kernel (partials, then a small reduce). Simpler to
test, but doubles the launch latency for small tensors; the semaphore path
is the better default and is already proven in PyTorch.

For `argmax`, splitting is valid only when the contracted part is
C-order-logical (the current `contracted_is_logical` check); each partial
then knows its logical offset and the tie rule is preserved. Keep the
single-block path for the non-logical case rather than refusing.

## Per-thread ILP

The current inner loop has one dependent accumulator. With `lanes = 1` and
a long contraction this is latency-bound even with many blocks. Use `U = 4`
independent accumulators (`m += lanes*U`, combine at the end), the GPU
counterpart of the CPU's `unrolled_reduce` (8 accumulators, L44-90 of
`cpu_serial/reduction.rs`). PyTorch's `vt0 = 4` is the same idea. Expected
gain: the remaining 1.1–1.3x on the strided cases and a better tail at
`n_out` in the hundreds.

## Full-reduction output

`sum_axes(None)` currently does kernel → D2H → host scalar → H2D → 0-d
tensor. Write the 0-d output directly (`c[0]`), and keep `sum_all()`'s host
return as a separate API that copies once at the end. At 0.45 ms the two
transfers would be a few percent; at 10 ms they are hidden, but they also
serialize every call and prevent batching.

## What not to do

- **Do not make the output shape-order run a requirement.** It is the
  source of all three refusals and it is already inconsistent with the
  K-order allocation.
- **Do not pack by default.** The stride-2 copy is 1.77x slower than
  torch's direct strided reduce; a direct non-unit run with `lanes = 1`
  matches torch at 2x sectors, and no third pass is needed.
- **Do not port the full per-element iterator.** CuPy's F-3-D middle case
  (2.07 ms) and its per-element `CIndexer` are the cautionary example; the
  run-plus-outer-offsets form keeps one add per element.
- **Do not switch `var` to Welford for f64.** It is 8x slower on this GPU.
  Keep the one-pass with a documented cancellation caveat, or add a shifted
  one-pass (`Σ(x−x0)²`) if the accuracy budget requires it.
- **Do not raise `lanes` to fill the grid.** Split the contraction.

## Expected effect (base clock, from the measured rows)

| case | now | projected | basis |
|---|---:|---:|---|
| `sum_full` f64 | 10.33 ms | ~0.45 ms | 22x; cross-block + full occupancy |
| `sum_full` f32 | 4.37 ms | ~0.22 ms | 20x |
| `sum_ax0_c2d` f64 | 0.597 | ~0.46 | remove 16 lanes from the 8192 stride |
| `sum_ax1_f2d` f64 | 0.778 | ~0.47 | remove 64 lanes from the 2048 stride |
| `sum_ax1_f2d` f32 | 0.545 | ~0.21 | same, 4x sector effect |
| `sum_ax1_c3d` | refused | ~0.45 | K-order output; torch is 0.453 |
| `sum_ax1_f3d` | refused | ~0.45 | K-order output; torch is 0.978, CuPy 2.07 |
| `sum_ax1_stride2` | refused | ~0.45 | direct stride-2 run, no copy (torch 0.453; copy 0.800) |
| `var_ax0_c2d` | 0.568 | ~0.46 | same lane fix; one pass stays |
| `argmax_ax0` | 0.545 | ~0.47 | lane fix; split only if logical |

Projections assume the 310–335 GB/s roof measured at base clock. The copy
workaround rows disappear once the direct paths land.

## Patch shape and risk

Minimal patch (fixes 4 of 6 pathologies, no classifier rewrite):

1. Remove `lanes_need` from the lane formula; `lanes = lanes_free` (32 or
   the run length).
2. Add `grid.y` (or a `ctas_per_output` field) and the semaphore combine.
3. Add the `lanes = 1` strided contraction loop (nested offsets).
4. Write the 0-d output directly.

Full patch (the arbitrary-ndim goal): the above plus the K-order output
index and the keep-outer offsets from §"The key move". The existing
`block_run`/`output_step` fast path remains as the `outer_ndim == 0`
specialization, so served cases keep their exact code path and cannot
regress.

Risks and mitigations:

- **Semaphore correctness**: fixed CTA order for the final combine; a
  `__threadfence()` before the atomic; zero the semaphore array with
  `cudaMemsetAsync` per call (or a generation counter to avoid the memset).
  PyTorch's implementation is the reference.
- **Workspace**: `partials[ctas, n_out]` per dtype. For `n_out` large this is
  `ctas` extra output-sized buffers (8–32 MB); cache it in the device context
  and reuse. For `ctas = 1` skip the workspace entirely.
- **Numerics**: splitting changes summation order (already unspecified);
  ties in argmax are preserved by the logical offset. `var` one-pass remains
  as today.
- **Kernel arguments**: a fixed 8-slot `(shape, stride)` pair per side keeps
  the ABI simple; ndim > 8 falls back to the `lanes = 1` scalar loop (or is
  rejected with a clear error, not a silent wrong answer).
- **Testing**: extend the matrix with ndim 3/4/5, all axes, C/F/sliced,
  `n_out` in {1, 8, 64, 1024, full}; compare to torch for value and index;
  keep the current 11 served cases as regression rows. Add classifier unit
  tests that assert the plan is defined for every valid layout (no
  `UnImplemented` for reductions that torch/CuPy serve).

## Relation to the CPU implementation

`cpu_rayon/reduction.rs` is the blueprint for steps 1–2: split axes, use
K order, allocate the output in K order, iterate outputs in K order, and
specialize the inner loop on the contiguous piece. The GPU should copy that
structure and stop there; the parts that must differ are the cross-block
split (rayon `par_iter` over outer) and the 4-accumulator ILP (the CPU's
8-way `unrolled_reduce`). The CPU's per-element iterator is affordable
because each element does a full closure call; the GPU's element body is one
add, so the iterator must be replaced by run + outer offsets.
