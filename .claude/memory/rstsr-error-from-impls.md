---
name: rstsr-error-from-impls
description: "rstsr::Error already implements From for TryFromIntError, Infallible, rayon ThreadPoolBuildError, derive_builder UninitializedFieldError, TryReserveError, LayoutError — use `?` directly; the owner rejects map_err boilerplate as verbose"
metadata:
  type: reference
---

`rstsr_common::Error` (`rstsr-common/src/error.rs`) has
`impl From<E> for Error` for: `core::num::TryFromIntError`,
`core::convert::Infallible`, `rayon::ThreadPoolBuildError`,
`derive_builder::UninitializedFieldError`, `collections::TryReserveError`,
`core::alloc::LayoutError`.

So in any rstsr crate, inside a function returning `Result<T>`:

- `i32::try_from(n)?` — no `.map_err(|_| rstsr_error!(InvalidValue, ".."))`.
- `.try_into()?`, `.downcast()?`, builder `.build()?` likewise.

The price is a generic message (`TryFromIntError("out of range integral type
conversion attempted")`) with no parameter name. Owner, 2026-12-04, reviewing a
checked-dimension helper in rstsr-cuda: *"Maybe it can be directly use `?`
instead of map_err? Probably we do not need to be too verbose here."* — prefer
the plain `?`; name the quantity only where the caller cannot see it.

Related macros: `rstsr_raise!(Variant, "..")` and `rstsr_invalid!(x)` are
*expressions* evaluating to `Err(..)` (usable as a match arm / tail), not
`return`; the variants are `RSTSRError` names (`InvalidValue`, `InvalidLayout`,
`RuntimeError`, `UnImplemented`, `DeviceError`, `MemoryError`).
`rstsr_assert!`/`rstsr_assert_eq!` return early.
