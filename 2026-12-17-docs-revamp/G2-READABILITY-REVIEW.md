# G2 readability review

Reviewer: Kimi K3.1 Pro, low (`g3b-kimi-readability`, reused).
Status: complete on the frozen 14-file G2 draft. Read-only.

## Actionable findings

### R1. Explain the quickstart shape and purpose of layout/assertions

`book/docs/quickstart.mdx:34-40` and the visible
`book/listings/features-default/tests/welcome.rs` program move directly to
batched multiplication, a 3-D result, strides, and assertions. Explain why the
shape is `[2, 4, 2]` and why layout is printed.

Suggested English replacement:

> Three things to notice:
>
> - `reshape((-1, 4, 3))` infers the leading axis as size 2.
> - `%` is matrix multiplication; `rt::rem` is the remainder operation. Here,
>   each 4×3 matrix in `b` is multiplied by the 3×2 matrix `a`, producing two
>   4×2 results and shape `[2, 4, 2]`.
> - `&b % &a` borrows both operands, so `a` and `b` remain usable.
>
> The layout print previews shape, stride, and memory order. The assertions
> verify the displayed result; they are not needed merely to print it.

Apply the corresponding natural zh-hans translation without changing code or
semantics.

### R2. Keep the landing fit prompt neutral

`book/docs/index.mdx:22-27` says "Read both before you commit a project to
RSTSR", giving the warning disproportionate prominence. Replace it with:

> Use these pages to assess how RSTSR fits your project.

Retain the fit and limitations links. Translate the replacement in zh-hans.

### R3. Remove duplicate crate-root links from Reference

`book/docs/reference/index.mdx:13-29` links the same three crate roots in both
API map and Full API. Delete the repeated crate-root list at lines 25-29 and let
Full API begin with the facade rustdoc guide pages. Keep the stable `#full-api`
anchor and all distinct destinations. Apply the same deletion in zh-hans.

## Optional taste

In `fundamentals/index.mdx`, the newcomer Quickstart link could move above
`<DocCardList />` so it appears before the topic cards. This is optional, not a
required finding.

The navbar labels and installation-to-quickstart path are clear. No em-dash
issues were found in the new prose.
