---
name: rstsr-tensor-view-raw-pitfalls
description: "rstsr slice/ownership pitfalls hit while writing the BLAS LU entries (2026-11-26): TensorView::raw()/TensorMut::raw_mut() return the PARENT buffer (slice offset ignored); TensorView is not Clone and view()/to_dyn() borrow; IntoOwned gathers padded views; a 2-D b next to a stacked factor is the vector form"
metadata:
  type: feedback
---

Four test-side and two entry-side traps from the BLAS `lu` work; all cost a
red/green cycle each. None was a library bug.

**`raw()` ignores the slice offset.** For a view cut out of a larger buffer
(`buf.i((0..m, 0..n))`, `stack_slice_at_mut(..)`), `view.raw()` /
`view_mut().raw_mut()` return the *parent* `Vec` (length = whole buffer),
and index 0 is the buffer's first element, not the view's. Writing
`piv_slice.raw_mut()[i] = v` scribbles into other batch slots. Correct ways:

- iterate real offsets: `IterLayout::new(layout, C)` gives buffer indices;
- or `view.to_vec()` / `view[[i, j]]` for reads;
- or `i_mut(..).assign_f(..)` / `clone_to_mut()` for writes.

Only a fresh `Tensor` (offset 0, full buffer) may use `raw()` freely.

**`TensorView` is neither `Clone` nor `Copy`.** `t.view()`, `t.to_dyn()`,
`stack_slice_at(..)` all borrow the receiver, so a temporary cannot be the
base of a stored view: bind `let v = t.view(); let d = v.to_dyn();`. A view
passed by value is moved: build it again at each use.

**`into_owned()` compacts.** A padded/strided view ends up contiguous
(`blas-layout-test-helper-gathers`); use `into_owned_keep_layout()` to keep
the strides, and fill the padding with `NaN` so a wrong `lda` is caught.

**`TensorMutable::ToBeCloned(view, buffer)`.** Field 1 is the user's
original storage, field 2 the in-order work buffer; `view()` / `view_mut()`
expose the *buffer*, `clone_to_mut()` copies the buffer into the view and
returns `Mut(view)`. Matching `ToBeCloned(a, _)` and computing in `a` runs
on the off-order original instead — results still come out right only if
the inner driver re-converts, at the price of a wasted copy.

**Stacked-solve rank rule.** Next to a rank-`r` factor, `b` of rank `r` is
`(batch_b, M, K)`, of rank `r - 1` the vector form `(batch_b, M)`. A 2-D `b`
beside a 3-D factor is therefore *not* a broadcast matrix but a vector batch
and fails the row check; to broadcast, give the smaller operand explicit
size-1 batch axes (`[1, M, K]` against `[3, M, N]`), and never more axes
than the factor.
