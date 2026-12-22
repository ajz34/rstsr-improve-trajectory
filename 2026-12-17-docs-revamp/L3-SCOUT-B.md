# L3 scout B — evidence pack: `sqrtm`, `logm`, `fractional_matrix_power`, `funm`, `MatrixFunctionResult`

Read-only evidence scout for the L3 documentation campaign. Checkout:
`/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD `9b967262`.
No file inside `/home/a/rstsr_pack/rstsr` was edited, and no build, test, fetch,
rebase, worktree, or git mutation was performed. Every behaviour statement below is
source-derived from the working tree or from a pinned reference checkout; the one
exception (a static non-termination trace) is labelled as such. Checked-in test
sources are cited as **test source pins**, not as executed runs.

Pinned references:

| Reference | Pin |
| --- | --- |
| SciPy `main` | `~/Git-Others/scipy`, commit `dcd143708cd1229024e659dad3e2f6449e9f20d9` (`dcd143708c`), `2.0.0.dev0` line |
| SciPy `v1.18.1` | tag `v1.18.1` → commit `e4e854eaa8` (2026-08-21); the version named by many RSTSR test comments and module docs |
| netlib LAPACK | `~/Git-Others/lapack` (`dtrsyl.f` cited) |
| RSTSR HEAD | `9b967262` (`git show HEAD:<path>`) |

Paths not prefixed with `~` are relative to the RSTSR checkout. SciPy line numbers
are for `dcd143708c` unless prefixed `v1.18.1:`. Test fixtures whose comments say
"SciPy 1.18.1 reference" were generated against that tag; where pinned `main`
differs from `v1.18.1` I say so explicitly.

## Snapshot and concurrent edits (read this before trusting a line number)

The working tree was being edited by the writer while this scouting ran. Final
snapshot of the cited sources: `2026-12-19T02:53:51+08:00` (all hashes
below rechecked then; unchanged from 02:52:26).

- `rstsr-linalg-traits/src/ref_impl_blas.rs` — modified against HEAD; the writer
  prepended a 9-line `//!` module header at 02:42:00. **All `ref_impl_blas.rs`
  line numbers in this report are the current (post-header) ones**; HEAD line
  numbers are 9 lower. SHA-256 prefix of the snapshot I cite: `27f6cdb5dbbd19b0`
  (unchanged from 02:42 to 02:53).
- `rstsr-linalg-traits/src/traits_def.rs` was updated in place at 02:52:14:
  the sibling `expm`/`cosm`/`sinm`/`tanm`/hyperbolic rows were filled with docs
  and `include_str!` links (7 new `.md` files). Our four families' rows stayed
  `[]` (`:48`, `:49`, `:52`, `:69`, `:103`, `:104`, `:107`, `:124`, `:154`,
  `:155`, `:158`, `:175`), and no line was added or removed, so every
  `traits_def.rs` citation below still resolves; the file's SHA-256 prefix is
  now `a7be9a92cf5630b8` (it was `8196c434f3ada89b` at 02:43).
- The four `rstsr-linalg-traits/src/blas_impl/{sqrtm,logm,fractional_matrix_power,funm}.rs`
  files, `rstsr-linalg-traits/src/{lib.rs,prelude.rs,prelude_dev.rs}` (writer
  headers, 02:34), and everything under `rstsr-blas-traits/src/matfun/`,
  `rstsr-blas-traits/src/lapack_*`, `rstsr-common/`, and the checked-in
  `blas_tests_impl` sources were unchanged from 02:43 to 02:53. Hashes used:
  `sqrtm.rs 92b84df85148139e`, `logm.rs a097438745520e99`,
  `fractional_matrix_power.rs a47cdd575ab2a0d1`, `funm.rs d3369edd12ab047a`;
  `matfun/{sqrtm,logm,fracpow,funm,inv_ssq,triangular,mod}.rs`
  `48c276c0/01ac65e5/12220782/a71d9f8c/f8812c75/93e6a5d3/c018724d`.
- Other files modified concurrently (not authored evidence here):
  `rstsr-linalg-traits/src/faer_impl/mod.rs`, `rstsr/src/docs/{cheatsheet_linalg.md,array_api_standard_extension.md}`,
  `rstsr/tests/cheatsheet_linalg.rs`, `rstsr/tests/cheatsheet/parity.py`.
- `rstsr-linalg-traits/src/docs/` held 34 `.md` files at 02:53 and **none** for
  `sqrtm`, `logm`, `fractional_matrix_power`, or `funm` (the 7 new files are
  `expm`, `cosm`, `coshm`, `sinm`, `sinhm`, `tanm`, `tanhm`). A directory
  listing at 02:43 had 27 files; our four were absent at both times.
- Untracked probe work appeared during the task:
  `rstsr-linalg-traits/tests/tmp_l3b.rs` (1228 lines) and
  `rstsr-linalg-traits/tests/doc_draft/{sqrtm,logm,funm,fractional_matrix_power,...}.rs`
  plus `tests/doc_draft.rs` (modified). They are not HEAD tests, were changing
  while read, and are **not** treated as evidence below. (I cite only source
  and checked-in HEAD tests; where a probe assertion happens to agree with the
  source-derived error text I do not rely on it.)

## Late-breaking update (02:54-03:00): the writer's new docs

The writer moved while this report was being finalized. Everything in
"Snapshot and concurrent edits" above and in the per-family "current docs"
statements describes the **02:53:51** snapshot. As of `2026-12-19T03:00:44+08:00`:

- `rstsr-linalg-traits/src/docs/sqrtm.md` (mtime 02:58:10, SHA prefix
  `cd4e59f83e6edf8a`), `logm.md` (02:54:36, `e3889dc40739a53f`),
  `fractional_matrix_power.md` (02:54:56, `04847aff21ba92b0`) and `funm.md`
  (02:55:13, `4902d67b5b02cd06`) now exist; `docs/` holds 38 `.md` files.
- `rstsr-linalg-traits/src/traits_def.rs` (02:59:45, SHA prefix
  `bb16996eb2562149`) now has inline summaries in tables 1/2 and
  `include_str!` in table 3 for our four families, at the same line numbers
  (`:48`, `:49`, `:52`, `:69`, `:103`, `:104`, `:107`, `:124`, `:154`, `:155`,
  `:158`, `:175`). `MatrixFunctionResult` was rewritten: the enum is now at
  `:1467-1476`, `into_complex` at `:1488`, `into_real` at `:1507`; the
  `:1408-1468` citations in `## MatrixFunctionResult` below are the 02:53
  snapshot, and the old "all twelve rows are `[]`" statement in S0.1 is
  superseded by this update. The code files (`ref_impl_blas.rs`, the four
  `blas_impl/*.rs`, `matfun/*`, tests) did **not** change.
- The four `blas_impl/<family>.rs` module `//!` headers were **not** updated.
  They still say the input is consumed as scratch, that `into_complex` is
  "always valid", that `sqrtm` raises diagonal entries to `inf`, etc. Those
  headers are symlinked into the six CPU BLAS device crates and rendered under
  `linalg_auto_impl`, so the same families now have **two user-visible prose
  layers that disagree** (new `docs/*.md` versus old module headers). Updating
  or removing those headers is required before the docs revamp is consistent.

Review of the new docs against the code (source-read; their doctests were not
run by this scout):

- **Correct now**: all four new docs say every input form only reads `a` and
  the result never aliases the input (matches S0.5; `sqrtm.md:37-39`,
  `logm.md:38-40`, `fractional_matrix_power.md:40-42`, `funm.md:41-43`); all
  four say the result is fresh and "in the layout of the device default
  order" (`sqrtm.md:44`, `logm.md:45`, `fractional_matrix_power.md:49`,
  `funm.md:50`) — S0.4 is revised to confirm that from the allocation (my
  earlier "not guaranteed" note was wrong); `MatrixFunctionResult`'s rewrite documents real-input-only
  conversions and that complex-input results cannot call `into_*` (matches the
  type analysis), the per-family arm rules and `#[non_exhaustive]`.
- **`MatrixFunctionResult` fmp rule still incomplete** (`traits_def.rs:1426-1429`):
  "A fractional exponent returns `Real` when no eigenvalue is a negative real
  number and the Schur form carries no 2×2 block, and `Complex` otherwise."
  The code's **singular fallback** (`ref_impl_blas.rs:1244-1266`) runs `funm`
  and returns `Real` iff `maybe_real`, regardless of 2×2 blocks; for a singular
  real input with a 2×2 rotation block and a zero eigenvalue, `A^0.5` is real
  and `maybe_real` is true (static trace; e.g. `A = [[0,-1,0],[1,0,0],[0,0,0]]`,
  `p = 0.5`), so the code returns `Real` where the new rule says `Complex`.
  Add "for a singular fractional `p > 0`, the `funm` fallback decides by the
  imaginary-part test" to `MatrixFunctionResult` (and optionally
  `fractional_matrix_power.md`).
- **`logm.md:188-190` SciPy-difference bullet is inaccurate**: it says SciPy "returns a
  non-finite result and warns through a `RuntimeWarning` when its error
  estimate is large", and RSTSR errors. For an exactly singular matrix SciPy's
  `_logm` replaces exact-zero diagonal entries by `1e-20` and warns
  `LogmExactlySingularWarning` (a `UserWarning`/`LogmRankWarning` subclass);
  near-singular diagonals warn `LogmNearlySingularWarning`; the wrapper adds a
  `RuntimeWarning` only when `errest` is non-finite or `>= 1000*eps`
  (`_matfuncs_inv_ssq.py:819-838`; `_matfuncs.py:206-212`). It does not error,
  and the exact-singular result is not necessarily non-finite. Reword to
  "SciPy perturbs and warns; RSTSR reports an error".
- **`fractional_matrix_power.md:195-196` SciPy-difference bullet needs scoping**: "a
  singular input with a negative power returns NaN" is true for **fractional**
  `p` (`_matfuncs_inv_ssq.py:703-710`); integer `p < 0` goes through
  `matrix_power` and raises `LinAlgError`. (RSTSR errors in both cases; its
  integer error is `Lapack GETRF`.)
- **`funm.md:4` algorithm number**: it says "Algorithm 9.1.1"; the source
  comment at `matfun/funm.rs:8` lists "algorithm 9.1.1 / 11.1.1", and SciPy's
  comment cites 11.1.1 (`_matfuncs.py:769`). Name the edition, or match
  SciPy's 11.1.1, so readers do not chase a different number.
- **`logm.md` intro arm rule**: "Real when no negative real eigenvalue, Complex
  otherwise" is the mathematical rule and matches every checked-in test; the
  code actually decides through `maybe_real` after the complex kernel, so a
  fringe tolerance failure would yield `Complex`. The Numerical notes already
  explain the mechanism; optionally say "in exact arithmetic; the code tests
  the imaginary part".
- **Still unaddressed**: the new docs do not mention the TRSYL `scale` bug
  (maintainer item 1; it affects sqrtm and, through inverse squaring, logm and
  fractional fmp) nor the `maybe_real` NaN fold. Those are code caveats, not
  blockers for prose, but "computed from the same recursion as SciPy" should
  not be read as numerical parity until item 1 is fixed.
- The new docs' doctests, table wiring and rustdoc links were **not** built or
  run here; that verification is the writer's.

A peer report, `L3-SCOUT-C.md` in this directory, covers the 11-family device
matrix, module-floor headers, facade cheat-sheet facts, and `doc_draft`
conventions; this report is self-contained for its five targets.

## Shared machinery and surface

### S0.1 Dispatch surface, exports, and current rustdoc state

- The four families are generated by three `duplicate!` tables in
  `rstsr-linalg-traits/src/traits_def.rs` (same pattern as L1-SCOUT-B's families):
  - Table 1 (`traits_def.rs:34-86`): dispatch traits `SqrtmAPI`, `LogmAPI`,
    `FractionalMatrixPowerAPI`, `FunmAPI`; their rows are `:69`, `:52`, `:48`,
    `:49`. Template: `traits_def.rs:77-86` — `pub trait LinalgAPI<Inp> { type Out;
    fn func_f(self) -> Result<Self::Out>; fn func(self) -> Self::Out { Self::func_f(self).rstsr_unwrap() } }`.
  - Table 2 (`traits_def.rs:89-138`): fallible free functions `<name>_f`; rows
    `:124`, `:107`, `:103`, `:104`; template `:131-137`.
  - Table 3 (`traits_def.rs:140-189`): panic-anchor free functions `<name>`;
    rows `:175`, `:158`, `:154`, `:155`; template `:182-188`.
  - **At the 02:53:51 snapshot the docs column was `[]` in all twelve rows**
    for these four families and the source `.md` files did not exist (the
    writer filled them at 02:54-02:58; see `## Late-breaking update`, which
    supersedes this bullet for "current" state). By contrast, fully documented
    families in table 3 use `#[doc = include_str!("docs/<family>.md")]`
    (`traits_def.rs:143-145`), with short inline summaries in tables 1 and 2.
    Wiring a new `docs/<family>.md` therefore requires editing the table-3 row
    (and, per house style, the table-1/2 rows if inline summaries are wanted).
- Generated item shapes:
  - Trait method: `<a>.sqrtm_f()` / `<a>.sqrtm()` for the single-tensor
    families; `(a, p).fractional_matrix_power_f()` / `.fractional_matrix_power()`
    and `(a, f).funm_f()` / `.funm()` for the tuple families.
  - Free functions: `rt::linalg::sqrtm(a)`, `rt::linalg::sqrtm_f(a)`,
    `rt::linalg::logm(a)`, `rt::linalg::fractional_matrix_power((a, p))`,
    `rt::linalg::funm((a, f))` (panic anchors via `rstsr_unwrap`, message
    `RSTSR Error (backtrace disabled): ...` or `RSTSR Error: ...`;
    `rstsr-common/src/error.rs:107-125`); `_f` returns `Result` and is the form
    to document for recoverable errors.
- Exports: the traits are in
  `rstsr_linalg_traits::prelude::rstsr_traits`
  (`rstsr-linalg-traits/src/prelude.rs:9-17`), the functions in
  `rstsr_linalg_traits::prelude::rstsr_funcs` (`:19-30`: `fractional_matrix_power*`
  at `:23`, `funm*` at `:23`, `logm*` at `:23`, `sqrtm*` at `:27`), and
  `MatrixFunctionResult` in `rstsr_structs` (`:32-37`). The facade re-exports all
  three under `rstsr::prelude::linalg` / `rt::linalg`
  (`rstsr/src/prelude.rs:172-177`, and `:3-5`, `:36-38`, `:132-134`).
- Modules the user sees: the user-facing rustdoc for these families is the
  generated trait/function doc in `rstsr-linalg-traits` and the facade. The rich
  `//!` headers in `rstsr-linalg-traits/src/blas_impl/<family>.rs` are *not*
  compiled into `rstsr-linalg-traits` (`rstsr-linalg-traits/src/lib.rs:17-21`
  lists only `prelude`, `prelude_dev`, `ref_impl_blas`, `stack`, `traits_def`,
  optional `faer_impl`). Those files reach rustdoc only as symlinks inside each
  CPU BLAS device crate's public `linalg_auto_impl` module
  (`crates-device/rstsr-openblas/src/lib.rs:13-15`;
  `crates-device/rstsr-openblas/src/linalg_auto_impl/mod.rs:1-15`), so they are
  rendered as `rstsr_openblas::linalg_auto_impl::sqrtm` etc., not through
  `rstsr::prelude::linalg`. Treat them as internal design notes whose API-facing
  statements are stale in several places (see each family and S0.5).
- There is no builder/args struct for these four families (unlike `EighArgs`,
  `SVDArgs`, `PinvRtol`): the semantic arguments are the tensor, plus scalar `p`
  or closure `f`, all in the call tuple.

### S0.2 Device support

- Only the six CPU BLAS device crates implement the four families. Each carries
  four symlinks `src/linalg_auto_impl/{sqrtm,logm,fractional_matrix_power,funm}.rs`
  pointing at `rstsr-linalg-traits/src/blas_impl/<same>.rs`; verified for
  `rstsr-openblas`, `rstsr-mkl`, `rstsr-blis`, `rstsr-aocl`, `rstsr-kml`, and
  `rstsr-accelerate` by directory listing (e.g.
  `crates-device/rstsr-openblas/src/linalg_auto_impl/sqrtm.rs` →
  `../../../../rstsr-linalg-traits/src/blas_impl/sqrtm.rs`).
- `pub mod linalg_auto_impl;` is gated on the device crate's `linalg` feature
  (`crates-device/rstsr-openblas/src/lib.rs:13-15`), which is in the default
  feature set (`crates-device/rstsr-openblas/Cargo.toml:33-39`; the other five
  default to `["linalg"]`). The trait impls are compiled inside the device crate
  via these symlinks, so `crate::DeviceBLAS` is that crate's alias
  (`crates-device/rstsr-openblas/src/lib.rs:37`: `pub(crate) use DeviceOpenBLAS as DeviceBLAS;`).
- No `faer_impl`, CUDA, or HIP entry exists: a workspace-wide search for
  `impl ... SqrtmAPI|LogmAPI|FunmAPI|FractionalMatrixPowerAPI` matches only the
  four `rstsr-linalg-traits/src/blas_impl/*.rs` files (the symlinked sources);
  `rstsr-linalg-traits/src/faer_impl/` has no matfun module. This agrees with
  `rstsr/src/docs/cheatsheet_linalg.md:107-109` and
  `rstsr/src/docs/array_api_standard_extension.md:74-79` ("implemented by the CPU
  BLAS devices only").
- `DeviceCpuSerial` (the core non-BLAS test device) also has no impl. The
  user-facing doc should list the six CPU BLAS devices explicitly (OpenBLAS, MKL,
  BLIS, AOCL, KML, Accelerate) and say no `DeviceFaer`/CUDA/HIP entry.
- The numerical dtypes that satisfy the entry bounds are `f32`, `f64`,
  `Complex<f32>`, `Complex<f64>`: `BlasFloat` is implemented for `f16`/`bf16`
  too (`rstsr-blas-traits/src/blas_scalar.rs:56-61`), but every entry requires
  `Complex<T::Real>: BlasFloat + From<T>` and no `BlasFloat for Complex<f16>`
  exists, so the effective set is the four standard float/complex dtypes. No
  checked-in `f32` conformance tests for these families were found (only
  `func_f64` and `func_c64`); `f32` support is by bound instantiation plus the
  `maybe_real` f32 tolerance, not by device tests.

### S0.3 Call forms and result type

All four families are implemented for the same four input forms, with the same
pattern of `ToRef` conversion (`rstsr-linalg-traits/src/blas_impl/sqrtm.rs:56-62`;
`logm.rs:55-61`; `fractional_matrix_power.rs:86-92`; `funm.rs:64-70`):

| Input form | `Tr` in the impl | `ToRef` |
| --- | --- | --- |
| `&TensorAny<R, T, DeviceBLAS, D>` (`R: DataAPI<Data = Vec<T>>`) | read-only reference | `a.view().to_dyn().into()` |
| `TensorView<'a, T, DeviceBLAS, D>` | read-only view | `a.to_dyn().into()` |
| owned `Tensor<T, DeviceBLAS, D>` | by value | `a.view_mut().into_dim::<IxD>().into()` |
| `TensorMut<'a, T, DeviceBLAS, D>` | mutable view | `a.view_mut().into_dim::<IxD>().into()` |

- The trait impls use `#[duplicate_item]` over these rows:
  `sqrtm.rs:63-83` (`SqrtmAPI<DeviceBLAS> for Tr`), `logm.rs:62-82`,
  `fractional_matrix_power.rs:93-113` (`for (Tr, T::Real)`), `funm.rs:71-92`
  (`for (Tr, Func)`).
- `type Out` is the same in all four
  (`sqrtm.rs:71`, `logm.rs:70`, `fractional_matrix_power.rs:101`, `funm.rs:80`):
  `MatrixFunctionResult<Tensor<T, DeviceBLAS, D>, Tensor<Complex<T::Real>, DeviceBLAS, D>>`.
  For a real input `T = f32/f64`, the enum is
  `MatrixFunctionResult<Tensor<f32/64>, Tensor<Complex<f32/64>>>`. For a complex
  input `T = Complex<f32/64>`, `T::Real` is the real scalar and the two payload
  types coincide, so the type is `MatrixFunctionResult<Z, Z>`; only the
  `Complex` arm is populated (see `## MatrixFunctionResult`).
- Each family has a `blas_impl_<name>_f` entry taking
  `TensorReference<'_, T, DeviceBLAS, IxD>` and returning the pair
  `Result<(Option<Tensor<T, ...>>, Option<Tensor<Complex<T::Real>, ...>>)>`
  (`sqrtm.rs:42-52`, `logm.rs:41-51`, `fractional_matrix_power.rs:50-59`,
  `funm.rs:48-60`). The `funm` entry takes `func: &Func`
  (`funm.rs:50`); the trait impl destructures `(mut a, func)` and passes
  `&func` (`funm.rs:84-85`).
- Bounds common to all: `T: BlasFloat` (plus `ComplexFloat`/`FromPrimitive`/
  `From<T::Real>` family-specific), `Complex<T::Real>: BlasFloat + From<T>`,
  `D: DimAPI`, `DeviceBLAS: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>`
  (`sqrtm.rs:64-70`; `logm.rs:63-69`; `fractional_matrix_power.rs:94-100`;
  `funm.rs:72-79`). `fractional_matrix_power` adds `T::Real: num::Float +
  num::FromPrimitive + Sync` (`:95`); `funm` adds
  `Func: Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync` (`:76`).
- Free-function calls are single-argument, with the scalar/closure inside the
  tuple for `fmp`/`funm`: `sqrtm(&a)`, `sqrtm(a.view())`, `sqrtm(a)`,
  `sqrtm(a.view_mut())`; `fractional_matrix_power((&a, 0.5))`,
  `fractional_matrix_power((a.view(), 0.5))`, etc.; `funm((&a, |z| ...))`.
  The trait method is also callable as `<tuple>.funm_f()` etc. Because the
  receiver for `fmp`/`funm` is a tuple, ordinary method-call sugar
  `a.fractional_matrix_power(0.5)` does **not** apply; the free function is the
  advertised form (`sqrtm.rs:30-31`, `logm.rs:29-30`,
  `fractional_matrix_power.rs:33-34`, `funm.rs:34-35`).
- `fractional_matrix_power`'s second element is `T::Real`, i.e. a **real**
  scalar also for complex inputs; `funm`'s closure always takes
  `&Complex<T::Real>` and returns `Complex<T::Real>`, also for real inputs.
  Both types are fixed by the impl, so inference from the tensor fixes the
  scalar/closure signature.

### S0.4 Stack shape, order, batch, zero-size, and output layout

- Matrix axes follow the device default order (`RowMajor` default): the last two
  shape axes are the matrix under `RowMajor`, the first two under `ColMajor`;
  remaining axes are batch (`rstsr-linalg-traits/src/stack.rs:3-5`, `:19-25`). This is the
  same rule documented for `inv`/`matrix_power`
  (`rstsr-linalg-traits/src/docs/matrix_power.md:15-25`).
- Shape checks, in order:
  1. `StackLayout::new(a.layout(), 2, order)?` → rank `< 2` is `InvalidLayout`
     with `"linalg: expected at least {inner_ndim} dimensions, got {ndim}"`
     (template at `stack.rs:21`; `inner_ndim = 2` here; reached from `ref_impl_blas.rs:1294` and also from the
     `matrix_power` path used by integer `fmp`).
  2. For `fmp` fractional path and the three non-`fmp` families, the square
     check is in `ref_impl_matfun_stack_f`
     (`ref_impl_blas.rs:1294-1303`): `"{entry}: matrix a must be square, got
     {m}x{n}"`, with `entry` = `"sqrtm"`, `"logm"`, `"fractional_matrix_power"`,
     `"funm"` (`:1392`, `:1412`, `:1433`, `:1451`). It runs **before** the
     zero-size early return, so `[0, 2, 3]` still errors.
  3. Integer `fmp` delegates to `matrix_power`, whose square check is
     `"matrix_power: the matrix must be square, got {}x{}"`
     (`rstsr-linalg-traits/src/blas_impl/matrix_power.rs:88-95`), `InvalidLayout`.
- Zero-size (`n == 0` or `n_batch == 0`) returns an empty tensor without any
  driver call (`ref_impl_blas.rs:1306-1318`); the arm follows the **input dtype**,
  not a branch: real input → `Real` (even though no kernel ran), complex input →
  `Complex`. Shape is the stack shape in device order. Test source pins:
  f64 `sqrtm.rs:361-375`, `logm.rs:257-271`, `fractional_matrix_power.rs:232-246`,
  `funm.rs:243-257` (both `[0,0]` and `[2,0,0]`, `into_real().unwrap()`); c64
  `sqrtm.rs:185-203`, `logm.rs:173-191`, `fractional_matrix_power.rs:165-185`,
  `funm.rs:167-187` (both shapes, `Complex` arm). Note the tests use a row-major
  default device; `[2,0,0]` under `ColMajor` is a 2×0 matrix with empty batch
  and would be rejected as non-square.
- Integer `fmp` with zero-size follows `matrix_power`: `(0,0)` with `p=3` gives a
  0×0 identity; `[0,2,2]` with `p=-1` stays empty; `[2,0,0]` with `p=-1` skips
  inversion and stays empty (`blas_impl/matrix_power.rs:100-114`; test source
  `func_f64/matrix_power.rs:299-328`).
- Batch arm promotion happens after all slice runners (`ref_impl_blas.rs:1347`):
  `variant_complex = complex_arms.iter().any(|c| c.is_some())`; if true the whole
  output is complex, real-arm slices are converted to complex with `im = 0`
  (`:1352-1364`), and the returned pair is `(None, Some(out))`; otherwise the
  output is real `(Some(out), None)` (`:1366-1377`). Integer `fmp` does not
  promote per slice: its arm is purely the input dtype (`blas_impl/fractional_matrix_power.rs:71-79`).
- Outputs are **fresh** tensors with the input's stack shape and dtype as above,
  and they are **contiguous in the device default order**. The stack builder
  allocates `zeros_f((stack_shape(stack.batch_shape(), &[n, n], order),
  &device))` (`ref_impl_blas.rs:1349-1350`; same for the zero-size return
  `:1310-1316`), and `zeros_f((shape, device))` builds
  `shape.new_contig(None, device.default_order())`
  (`rstsr-core/src/tensor/creation.rs:2746-2750`); each slice result is copied
  into that buffer with `assign_f` (`:1352-1376`). Intermediate slice layouts
  vary — `back_transform_f` gives device order (`ref_impl_blas.rs:778-797`),
  the triangular shortcut and kernel helpers use column-major buffers
  (`tensor_from_col_major_f:799-807`), `map_entries_f` preserves its input
  layout (`:809-822`) — but the final output tensor's layout does not depend on
  them. Integer `fmp` goes through `matrix_power` with a read-only view
  (`blas_impl/fractional_matrix_power.rs:68-70`), so
  `overwritable_convert_with_order` allocates an `Owned` copy in device order
  (`tensor_mutable.rs:235-236`); complex input then relabels that buffer via
  `map_entries_f` (`:77-79`), keeping the layout. So "fresh, contiguous in the
  device default order" is supported by the code. Checked-in assertions are
  layout-independent (and `fingerprint` converts to `RowMajor`, so the explicit
  normalisation in `fp_real` for `fmp`/`funm` tests at
  `func_f64/fractional_matrix_power.rs:13-16`, `func_f64/funm.rs:13-16` is
  redundant); no test asserts the flags, so a probe should confirm.
- There is **no** non-finite input validation anywhere in the four paths: no
  `check_finite` argument, and `logm`/`fmp`/`funm` do not reject `NaN`/`Inf` in
  the matrix. Failure behaviour for non-finite matrices is therefore not uniform
  (e.g. `sqrtm` can return `inf`/`NaN` entries; `logm`'s inverse-scaling loops
  can fail to terminate — see `## logm` and `## Open questions`).
- 1×1 inputs are handled by the generic path: the shortcut accepts a 1×1 as
  Schur form (`is_schur_form` returns true for `n=1`, `triangular.rs:86-118`),
  then the 1×1 kernels run (`sqrtm_recursion` n=1 at `matfun/sqrtm.rs:102-105`;
  `sqrtm_recursion_complex` n=1; `logm_triu`; `parlett_recurrence`). Test source:
  c64 `sqrtm.rs:67-95` (`sqrtm(-1)=i`, singular-PSD), `logm.rs:78-101`
  (`logm(-1)=iπ`, `logm(0)` error), `funm.rs:13-44`; f64 `sqrtm.rs:87-206`.

### S0.5 Ownership — code says read-only; module docs say scratch

This is the largest doc/code discrepancy in the four families.

What the module `//!` docs claim:

- `sqrtm.rs:25-26`: "The input is consumed as scratch on the Schur path (`?GEES`
  overwrites an in-order owned or mutable input); the outputs are fresh."
- `logm.rs:24-25` and `funm.rs:29-30`: the same sentence.
- `fractional_matrix_power.rs:30-31`: "The input is consumed as scratch on the
  Schur path; the outputs are fresh."
- The impl bodies also carry `// the owned row never mutates \`a\``
  (`sqrtm.rs:72`, `logm.rs:71`, `fractional_matrix_power.rs:102`, `funm.rs:81`)
  and use `#[allow(unused_mut)]` with `let mut a = self;` (`sqrtm.rs:73-75`,
  `logm.rs:72-74`, `fractional_matrix_power.rs:103-105`, `funm.rs:82-84`).
- Tests are named `*_owned_inputs` / `*_owned` and a comment says "an owned input
  is consumed as the Schur scratch; a view is only read"
  (`func_f64/sqrtm.rs:341`).

What the code actually does, for all four input forms and all four families:

1. The `Tensor`/`TensorMut` rows pass `a.view_mut().into_dim::<IxD>().into()`
   (`sqrtm.rs:60-61`), i.e. a mutable reference into the input storage. The
   `&TensorAny`/`TensorView` rows pass read-only references.
2. `ref_impl_matfun_stack_f` calls `overwritable_convert_with_order(a, order)`
   (`ref_impl_blas.rs:1327`), but then only ever reads through `converted.view()`:
   `converted_stack` at `:1328`; pass-1 slices at `:1333`; pass-2 `a_orig` at
   `:1342`. There is no `converted.view_mut()`, no `assign_f` into `converted`, and
   no `clone_to_mut()` in the whole function (`:1275-1380`; `clone_to_mut` is `rstsr-core/src/tensor/tensor_mutable.rs:88-96`).
3. `overwritable_convert_with_order` returns `TensorMutable::Owned(fresh copy)`
   for a read-only input, `TensorMutable::Mut(a)` only for a mutable input whose
   layout already matches the device order, and `TensorMutable::ToBeCloned` for
   other mutable inputs (`rstsr-core/src/tensor/tensor_mutable.rs:227-247`).
   `converted.view()` on `Mut` and `ToBeCloned` is a read-only view; on
   `Owned` it views the fresh copy (`:30-46`). Nothing writes back.
4. `schur_prepare_f` gets a `TensorView` (`slice.view()` at `:1333`) and either
   copies it into a fresh column-major `t` on the shortcut
   (`ref_impl_blas.rs:718-720`) or calls `GEES::default().a(a)` with that view
   (`:749`). `GEES::internal_run` consumes its argument via
   `overwritable_convert_with_order`; for any view that is a fresh Owned buffer
   (`rstsr-blas-traits/src/lapack_eig/gees.rs:45-49`, `:55`, `:68`), so GEES only
   ever overwrites a copy. The same is true for a row-major slice: `schur_prepare_f`
   first makes a column-major copy (`ref_impl_blas.rs:702-708`).
5. The pass-2 runner receives `a_orig` as a `TensorView` too (`:1342`); `fmp`
   computes SVD from it (`:1174`) and `integer_power_slice_f` takes it by view
   (`:1050`), copying into `base` (`:1057-1062`). Integer `fmp` additionally
   passes `a.view()` into `matrix_power` (`blas_impl/fractional_matrix_power.rs:68-70`),
   so even owned/mutable inputs are not consumed on that path.
6. Outputs are allocated fresh in `ref_impl_matfun_stack_f` (`:1349-1377`), and
   `fmp`'s integer path returns `matrix_power`'s fresh `into_owned()`
   (`fractional_matrix_power.rs:70`), so nothing aliases the input.

Conclusion: **all four forms of all four families leave the input data
unchanged; the owned/mutable forms merely move or borrow it and drop it at the
end.** The trait impls' `let mut a = self;` and `#[allow(unused_mut)]` are vestigial.
This should be stated as "the input is only read in every form; the result is
freshly allocated" (and for owned input, "consumed in the Rust ownership sense,
but its data is not modified"). Do **not** copy the ownership wording of
`matrix_power`/`inv` docs (`docs/matrix_power.md:36-39`,
`docs/inv.md:31-34`), where mutable/owned CPU BLAS inputs really are written in
place: those entries use `view_mut()` and `clone_to_mut` in their own bodies
(`blas_impl/matrix_power.rs:95-123`; `blas_impl/inv.rs:34-42`), and `fmp`'s
integer branch deliberately bypasses that by passing a read-only view.

Checked-in tests do not currently pin the owned/mutated question: the f64
"owned" tests pass `a.view()` where they claim to exercise an owned input
(`func_f64/sqrtm.rs:346-360`, `logm.rs:244-255`,
`fractional_matrix_power.rs:218-230`, `funm.rs:229-241`), and the c64 tests
likewise pass `a.view()` and assert an immutable snapshot
(`func_c64/sqrtm.rs:170-183`, `logm.rs:158-171`,
`fractional_matrix_power.rs:149-163`, `funm.rs:151-165`). A writer adding an
ownership sentence should either verify by probe that owned/mutable inputs are
unchanged, or use the weaker statement "the input is not modified" plus "the
result is fresh".

### S0.6 Shared pipeline

All four families go through `ref_impl_matfun_stack_f` (`ref_impl_blas.rs:1275-1380`):

1. **Convert once**: `overwritable_convert_with_order(a, order)` puts the whole
   stack in the device order so matrix slices are contiguous for the kernels
   (`:1322-1328`). The conversion preserves logical order; batch/matrix split
   follows the device order.
2. **Pass 1 — Schur form per slice**: `schur_prepare_f(slice.view(), true)`
   (`:1331-1335`; function `:687-775`).
   - The shortcut fires when `allow_quasi_shortcut` and
     `is_schur_form(a) || is_upper_triangular(a)`
     (`:716-717`; all four entries pass `true` at `:1392`, `:1412`, `:1433`, `:1451`).
   - `is_schur_form` (`rstsr-blas-traits/src/matfun/triangular.rs:86-118`) accepts
     a quasi-upper-triangular real form whose 2×2 blocks are **standardized**
     (`a == d`, `b·c < 0`), and for a complex form requires strictly upper
     triangular; a real-eigenvalue 2×2 block (`b·c >= 0`, e.g. `[[4,1],[1,3]]`)
     takes `?GEES` (test source `func_f64/sqrtm.rs:278-293`). For a real form
     `is_upper_triangular` is subsumed by `is_schur_form` (no 2×2 block), so the
     `||` is redundant.
   - Shortcut: `t` is a fresh column-major copy; `Z = None`; the spectrum `w`
     is read from the diagonal and from the closed form of each 2×2 block
     (`ref_impl_blas.rs:718-747`); `has_2x2` at `:745`, `strictly_tri` at `:746`.
   - Otherwise: `GEES::default().a(a).build()?.run()?` (`:749`) with Schur
     vectors; T and Z are copied to column-major if needed (`:749-769`);
     `has_2x2` at `:770`, `strictly_tri` at `:771`.
   - `SchurPrepF` fields (`:660-684`): `t`, `w`, `z`, `has_2x2`, `strictly_tri`
     (`#[allow(dead_code)]`), `shortcut` (`#[allow(dead_code)]`). The last two are
     never read outside the struct definition.
3. **Pass 2 — per-slice runner**: the runner receives `(prep, a_orig, device)`
   (`:1339-1345`); the four entries are the wrapper closures at `:1383-1399`,
   `:1403-1419`, `:1423-1436`, `:1440-1462`. Each returns exactly one arm;
   the stack code `unreachable!`s if a single slice returned neither.
4. **Aggregate**: batch promotes to complex if any slice's runner produced the
   complex arm; fresh output stack in device order (`:1347-1378`).
5. **Threads**: the whole body runs under
   `device.with_blas_num_threads(nthreads, task)` (`:1320-1321`, `:1379`).

Shared helpers: `complexify_real_schur_f` (zebra copy to complex; `rsf2csf` only
when `has_2x2`; missing Z replaced by identity so rotations accumulate;
`ref_impl_blas.rs:841-868`), `back_transform_f` (`Z U Zᴴ`, `:778-797`),
`tensor_from_col_major_f` (`:799-807`), `map_entries_f` (`:809-822`),
`to_complex_tensor_f` (`:824-838`), `sqrtm_keep_real` (`:870-876`),
`logm_keep_real` (`:936-942`), `fmp_keep_real` (`:946-952`),
`schur_is_singular_complex` (`:881-903`), `schur_is_singular_real` (`:907-933`).

Important semantic note that the user docs should get right: "real branch" and
"returned `Real` arm" are not synonyms for `logm`/`fmp` fallback. A real input
may run the **complex kernel** (`rsf2csf`) and still return `Real` when
`maybe_real` accepts the imaginary noise (`logm` of a rotation; `fmp` singular
fallback). Conversely, `fmp`'s main fractional path never collapses a real-valued
complex-kernel result, so a real 2×2 rotation block raised to 0.5 returns
`Complex` even though the entries have zero imaginary part. Details per family.

### S0.7 Error-prefix formatting

- `rstsr_invalid!("message")` writes
  `<file>:<line>: Error::InvalidValue : {:?} = {:?}` with `stringify!($word)` and
  `$word` (`rstsr-common/src/error.rs:259-267`). For a string-literal argument
  the first `{:?}` is the quoted literal token and the second is the string
  value, so the body looks like
  `Error::InvalidValue : "\"logm: the matrix is singular; no logarithm exists\"" = "logm: the matrix is singular; no logarithm exists"`
  (the message appears twice, first with escaped quotes). The multi-argument
  form appends ` : <args>` after the same prefix (`:268-277`).
- `rstsr_assert!` / `rstsr_assert_eq!` produce
  `<file>:<line>: Error::<Variant> : <message> : <condition or lhs/rhs>`; the
  non-square message therefore appears as
  `... Error::InvalidLayout : sqrtm: matrix a must be square, got 2x3 : inner_shape[0] = 2 not equal to inner_shape[1] = 3`
  (`rstsr-common/src/error.rs:184-257`).
- LAPACK failures map to `InvalidValue` with the full routine label:
  `info < 0` → `"{routine}: illegal argument in argument {k} (internal bug, please report)"`;
  `info > 0` → `"{routine} (info = {k})"`; allocation sentinels →
  `MemoryError` (`rstsr-blas-traits/src/util/util_error.rs:15-33`). Relevant
  callers: GEES → `"Lapack GEES"` (`rstsr-blas-traits/src/lapack_eig/gees.rs:80`),
  GESDD → `"Lapack GESDD"` (`rstsr-blas-traits/src/lapack_svd/gesdd.rs:115`),
  GETRF → `"Lapack GETRF"` (`rstsr-blas-traits/src/lapack_solve/getrf.rs:62,74`),
  TRSYL → `"Lapack TRSYL"` for `info < 0` only
  (`rstsr-blas-traits/src/lapack_eig/trsyl.rs:58-62`, `:134-137`; `info > 0` is
  returned raw as "singular pair, scaled solution present").
- `match` on `MatrixFunctionResult` outside the defining crate needs a wildcard
  because of `#[non_exhaustive]` (`traits_def.rs:1427`); checked-in tests use
  `_ => panic!("non-exhaustive")` (e.g. `func_f64/sqrtm.rs:17-25`,
  `func_f64/logm.rs:12-20`).
- Panic anchors (`sqrtm`, `logm`, `fractional_matrix_power`, `funm`) panic on
  `Err` via `rstsr_unwrap`; recoverable-error docs should point at the `_f`
  functions (`rstsr-common/src/error.rs:107-125`,
  `traits_def.rs:81-85`, `:183-188`).

### S0.8 Test evidence map (checked-in, source-read)

- Test bodies live in `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/`
  and `.../func_c64/` (`{sqrtm,logm,fractional_matrix_power,funm}.rs` in each),
  with shared helpers in `rstsr-blas-traits/src/blas_tests_impl/linalg_func/mod.rs`
  and `.../rstsr-blas-traits/src/blas_tests_impl/mod.rs`.
- They are compiled by every CPU BLAS device crate: e.g.
  `crates-device/rstsr-openblas/tests/tests_linalg_func.rs:1-9` declares
  `mod linalg_func;`, whose `mod.rs` and per-file sources are symlinks to the
  `rstsr-blas-traits` bodies (e.g.
  `crates-device/rstsr-openblas/tests/linalg_func/func_f64/sqrtm.rs` →
  `../../../../../rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/sqrtm.rs`).
- Fingerprint reference generation is scripted in
  `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_validation_f64.py`
  (matfun sections start at `:622` for `sqrtm`, `:660` for `logm`, `:680` for
  `fractional_matrix_power`; `funm` follows) and `func_validation_f64.py`/
  `func_validation_c64.py`; the fixtures are SciPy **1.18.1** references.
- Checked-in numeric pins (see each family): 128×128 b-spd fingerprints for
  `sqrtm` (`-2.2119410556702546`), `logm` (`-0.6870329585404242`); SPD `fmp(0.5)`
  (`-2.211941055670245`) and `fmp(0.3)` (`-0.619799833799763`); 5×5 `funm(exp)`
  (`242475.25420343573`); 2×2 docstring values; `logm(J)` fingerprint
  (`1.502386799672054`); `sqrtm(J)`/`fmp(J,0.5)` (`0.6833880479784764`).
- No f32 conformance tests, no tests for non-finite matrix entries, and (as
  noted in S0.5) no test that actually passes an owned `Tensor` or `TensorMut`
  by value.

---

## sqrtm

### At a glance

| Item | Answer | Evidence |
| --- | --- | --- |
| Free functions | `sqrtm(a)`, `sqrtm_f(a)` | `traits_def.rs:69`, `:124`, `:175`; template `:132-137`, `:183-188` |
| Trait | `SqrtmAPI<DeviceBLAS>` for `&TensorAny`, `TensorView`, owned `Tensor`, `TensorMut`; `type Out = MatrixFunctionResult<Tensor<T, Dev, D>, Tensor<Complex<T::Real>, Dev, D>>` | `blas_impl/sqrtm.rs:56-83` |
| Argument | the tensor only; no scalar, closure, builder, or flags | `blas_impl/sqrtm.rs:42-52` |
| Device / dtypes | six CPU BLAS devices; `f32`, `f64`, `Complex<f32>`, `Complex<f64>` | S0.2, S0.3 |
| Shape | rank ≥ 2, square matrix slice; batch per device order; fresh output of the same shape | `ref_impl_blas.rs:1294-1303`; `stack.rs:21` |
| Branch | real kernel/`Real` arm unless a negative real eigenvalue is present; complex input always `Complex`; batch promotes if any slice is complex | `ref_impl_blas.rs:870-876`, `:954-999`, `:1347-1377` |
| Failures | `InvalidLayout` (rank, non-square); LAPACK/GEES/TRSYL/allocation errors (rare) propagate; **singular is not an error** | `ref_impl_blas.rs:1294-1303`, `:982-997`; `lapack_eig/gees.rs:80` |
| Accuracy | silent; no residual, condition number, or warning | `blas_impl/sqrtm.rs:20-21`; `ref_impl_blas.rs:983-984`, `:994-996` (ignored `bool`) |
| SciPy counterpart | `scipy.linalg.sqrtm(A)` returns one ndarray (real or complex by spectrum), warns on singular/ill-conditioned, accepts scalar/1-D single-element input; `disp`/`blocksize` removed in 1.18.0 | `_matfuncs.py:337-440`; `doc/source/release/1.18.0-notes.rst:293-294` |

### Call form and result type

- User-facing call: `rt::linalg::sqrtm(a)` / `rt::linalg::sqrtm_f(a)` (or
  `(&a).sqrtm()` / `.sqrtm_f()` with `SqrtmAPI` in scope). All four input forms
  in S0.3 return
  `MatrixFunctionResult<Tensor<T, DeviceBLAS, D>, Tensor<Complex<T::Real>, DeviceBLAS, D>>`
  (`blas_impl/sqrtm.rs:71`).
- Trait bounds: `T: BlasFloat + ComplexFloat + FromPrimitive`, `T::Real:
  num::Float`, `Complex<T::Real>: BlasFloat + From<T>`, `D: DimAPI`,
  `DeviceBLAS: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>`
  (`blas_impl/sqrtm.rs:64-70`). The `blas_impl_sqrtm_f` entry adds no extra
  bounds (`:46-49`).
- Unlike `logm` and `fmp`, `sqrtm` needs no `From<T::Real>` because the result
  payloads are `T` and `Complex<T::Real>`; the `Real` arm is never converted
  back from complex.

### Ownership

Read-only in every form. The chain is the shared one in S0.5:
`blas_impl/sqrtm.rs:60-61` passes a mutable view only for the owned/mutable
rows, `ref_impl_matfun_stack_f` reads `converted.view()` only
(`ref_impl_blas.rs:1327-1345`), `schur_prepare_f`/GEES copies
(`:702-708`, `:718-720`, `:749`; `lapack_eig/gees.rs:45-49`, `:55`), and the output is
fresh (`:1349-1377`, `back_transform_f:778-797`). The module doc's
"input is consumed as scratch on the Schur path" (`blas_impl/sqrtm.rs:25-26`)
does not describe the code.

### Shape, order, batch, zero-size

- `StackLayout::new` first: rank < 2 → `InvalidLayout` with
  `"linalg: expected at least 2 dimensions, got {ndim}"` (`stack.rs:21`).
- Square check: `"sqrtm: matrix a must be square, got {m}x{n}"`
  (`ref_impl_blas.rs:1294-1303`, entry `"sqrtm"` at `:1392`), before zero-size.
- Matrix axes are the last two under `RowMajor`, first two under `ColMajor`;
  output keeps the input shape (`stack.rs:3-5`, `:19-25`, `:29-34`; `ref_impl_blas`:
  `stack_shape` used at `:1349-1374`).
- Zero-size early return: `[0,0]` and `[2,0,0]` (row-major) return empty
  `Real` tensors for real inputs, empty `Complex` for complex inputs, no driver
  call (`ref_impl_blas.rs:1306-1318`; test source `func_f64/sqrtm.rs:361-375`,
  `func_c64/sqrtm.rs:185-204`).
- Batch: each slice is processed independently; if any slice's runner returns
  `Complex`, the whole batch is `Complex` and real slices are copied with
  `im = 0` (`ref_impl_blas.rs:1347-1364`). Test pins: `func_f64/sqrtm.rs:258-266`
  (real `diag(1,4)` + complex `diag(-4,9)`), `:267-271` (non-symmetric real slice
  keeps its entries in a promoted batch), `func_c64/sqrtm.rs:117-149`.

### Branch and arm rule

- Real input: `sqrtm_keep_real(&prep.w)` is
  `!w.iter().any(|lam| lam.im == 0 && lam.re < 0)` (`ref_impl_blas.rs:870-876`).
  If true, `sqrtm_recursion` runs on the real Schur form and the `Real` arm is
  returned (`:985-988`). Otherwise `complexify_real_schur_f` (rsf2csf only when
  `has_2x2`), `sqrtm_recursion_complex`, and `Complex` (`:989-997`).
  `w` is the GEES spectrum or the shortcut spectrum from the diagonal/2×2
  closed forms (`:720-743`).
- Complex input: always the complex kernel and the `Complex` arm; `is_complex_dtype`
  branch at `:965-983`. Zero real parts do not make a complex input real.
- A real 2×2 block with complex eigenvalues (including negative diagonal `a`)
  does **not** force the complex branch when no real eigenvalue is negative:
  `sqrtm_2x2_real`'s complex-pair branch handles it
  (`rstsr-blas-traits/src/matfun/sqrtm.rs:40-62`). A non-standardized real 2×2
  block takes GEES; a standardized one can be the shortcut.
- Batch: `Complex` if any slice is complex, else `Real`
  (`ref_impl_blas.rs:1347-1377`).
- Zero-size: arm follows the input dtype, not a branch
  (`ref_impl_blas.rs:1309-1318`); real `[0,0]` returns the `Real` arm.

### Algorithm and implementation path

1. `schur_prepare_f` (shortcut or `?GEES`) yields a column-major Schur form and
   spectrum (`ref_impl_blas.rs:687-775`; kernel `matfun/triangular.rs:86-118`).
2. Real branch: `sqrtm_recursion` on the real quasi-upper-triangular buffer
   (`matfun/sqrtm.rs:89-148`); 1×1 principal `sqrt` (`:102-105`), 2×2 closed
   form (`sqrtm_2x2_real:15-63`), recursive split that never cuts a 2×2 block
   (`:113-119`), n == 3 both-singular guard (`:121-136`), then `?TRSYL` for the
   off-diagonal block (`sylvester_of_blocks:201-218`; `trsyl_block`,
   `matfun/mod.rs:50-71`).
3. Complex branch: `sqrtm_recursion_complex` (`matfun/sqrtm.rs:150-197`), 1×1
   complex `sqrt`, `sqrtm_2x2_complex` (`:68-87`), `?TRSYL` for off-diagonal.
   `real_schur_to_complex` (`matfun/sqrtm.rs:224-255`) performs the same rsf2csf
   conversion but is **not** used by the entries (the composition-level
   `complexify_real_schur_f` is); it is exported for tests/compat
   (`matfun/mod.rs:33`; only test use at `matfun/sqrtm.rs:335-345`).
4. Back transform `Z U Zᴴ` through `back_transform_f` (`ref_impl_blas.rs:778-797`);
   the shortcut has `Z = None`, so the result is `U` itself. For a real input
   whose shortcut had a standardized 2×2 block and a negative real eigenvalue,
   `complexify_real_schur_f` fills the missing `Z` with `I`, rsf2csf rotates it,
   and `z = Some(zc)` is passed to the back transform (`:841-868`, `:990-997`) —
   this is the case RSTSR says SciPy 1.18.1 got wrong.
5. Outputs are built in `ref_impl_matfun_stack_f` (`:1349-1377`).

### Failures and caveats

- `InvalidLayout` for rank < 2 (`stack.rs:21`) and non-square
  (`ref_impl_blas.rs:1294-1303`). Message bodies carry the macro's condition
  suffix (S0.7).
- No singular error and no warning: a singular matrix is computed (module doc
  `blas_impl/sqrtm.rs:17-21`). Checked-in expectations:
  `sqrtm(diag(1,0,0))` returns diag(1,0,0); `sqrtm([[0,1],[0,0]])` sets the
  (0,1) entry to `inf` (`matfun/sqrtm.rs:28-33`; test source
  `func_f64/sqrtm.rs:87-206`, `func_c64/sqrtm.rs:67-116`). The module doc says
  "raises the diagonal entries ... to `inf`" (`blas_impl/sqrtm.rs:19`), but the
  code writes the **off-diagonal (0,1)** entry, not a diagonal entry
  (`matfun/sqrtm.rs:32`, `:79`; test checks `x[[0,1]]`, `func_c64/sqrtm.rs:113-114`).
  The 3×3 nilpotent-style guard writes two off-diagonal infs
  (`matfun/sqrtm.rs:121-136`).
- Ill-conditioning is silent: `sqrtm_recursion`/`sqrtm_recursion_complex`
  return `Result<bool>` where the `bool` is true when a `?TRSYL` returned
  nonzero `info` or the `n == 3` singular guard fired (`matfun/sqrtm.rs:97`,
  `:129-147`, `:153`, `:188-196`), and the slice runners discard it
  (`ref_impl_blas.rs:971`, `:987`, `:992`; `?TRSYL` `info > 0` is returned raw
  by `run_with_info`, `lapack_eig/trsyl.rs:58-62`, `:137-141`). SciPy's C
  `sqrtm` records nonzero `info` into the ill-conditioned flag and publishes a
  `LinAlgWarning` (`_matfuncs.py:427-438`). RSTSR has no equivalent flag or
  warning.
- `?TRSYL` `info < 0` becomes `InvalidValue` via `"Lapack TRSYL"` (S0.7);
  `?GEES` failure becomes `InvalidValue` `"Lapack GEES (info = k)"`;
  `MemoryError` for allocation sentinels; other internal `?` propagates.
  `sqrtm` has no kernel `InvalidValue` of its own.
- `matfun::sqrtm_triu` (`rstsr-blas-traits/src/matfun/sqrtm_triu.rs:22-...`)
  contains `"sqrtm: failed to find the matrix square root (a singular
  triangular block)"` (`:63-65`), but it is **not called** by `sqrtm` or any
  other public family; it is only re-exported (`matfun/mod.rs:21`, `:34`) and has
  no callers anywhere in the workspace (grep). Do not document that error as
  reachable through `sqrtm`.
- Non-finite matrix entries are not validated; `sqrtm` can return `inf`/`NaN`
  entries (1×1 `nan` propagates through `sqrt`), and no error is promised.

### TRSYL scale bug (important, applies to sqrtm and indirectly logm/fmp)

`sqrtm_recursion` multiplies the `?TRSYL` solution by `scale`:
`*at_mut(...) = x[i + j * halfn] * scale` (`matfun/sqrtm.rs:143`);
`sqrtm_recursion_complex` does the same (`:192`), and the unused
`sqrtm_triu` too (`sqrtm_triu.rs:96`). LAPACK `DTRSYL` solves
`op(A) X + X op(B) = scale * C` and returns that scaled `X`; scaling was
introduced so `scale <= 1` prevents overflow, so the solution of the original
equation is `X / scale` (`~/Git-Others/lapack/SRC/dtrsyl.f:38-46`, `:135-139`).
SciPy's own Python `solve_sylvester` divides by `scale` with exactly this
comment (`~/Git-Others/scipy/scipy/linalg/_solvers.py:131-133`, `:247-249`).
RSTSR's module/helper docs likewise say "the caller applies scale" and "the
caller multiplies the solution out by scale"
(`rstsr-blas-traits/src/matfun/mod.rs:50-53`;
`rstsr-blas-traits/src/lapack_eig/trsyl.rs:58-62`), which is the wrong
direction.

SciPy history matters for how to word this:

- `v1.18.1` C `sqrtm` also did `*= scale`
  (`v1.18.1:scipy/linalg/src/_matfuncs_sqrtm.c:802`, `:893`, `:966`, `:1040`),
  and RSTSR's kernel is a 1:1 port of that.
- Pinned SciPy `main` fixed the C `sqrtm` recursion in commit
  `fb0a4b1e3d` (`BUG:linalg: Various fixes in batched linalg/matfuncs (#26867)`, 2026-12-03; body: silent wrong results in batched drivers, expm and sqrtm; SciPy main C path `scipy/linalg/src/batched_linalg/_matfuncs_sqrtm.c`):
  the four branches now divide by `scale` with the comment "?trsyl solves
  T11 X + X T22 = scale*T12 with scale <= 1, so X is the result / scale"
  (`scipy/linalg/src/batched_linalg/_matfuncs_sqrtm.c:804-812`, `:896-904`, `:967-978`, `:1042-1053`);
  `test_sylvester_scale` covers it (`tests/test_matfuncs.py:630-638`).
- SciPy's Python `_sqrtm_triu` used by `logm`'s and `fractional_matrix_power`'s
  inverse-squaring helper **still** does `x * scale`
  (`_matfuncs_sqrtm.py:104-105`), so RSTSR matches pinned SciPy for the
  `logm`/`fmp` helper path and diverges from pinned SciPy for `sqrtm` itself.
- Test fixtures generated against `v1.18.1` do not exercise `scale != 1`
  (ordinary well-scaled matrices); `scale` is normally 1.

For the docs: describe the algorithm as Schur recursion with `?TRSYL`; do not
promise backward stability or exactness on extreme scaling. For the maintainer
list: this is a latent wrong-result bug in `sqrtm` (and a latent bug shared
with SciPy's Python helper for `logm`/`fmp`), not a doc issue.

### `sqrtm` and SciPy (pinned main vs 1.18.1)

| Aspect | RSTSR | SciPy pinned `main` | SciPy `v1.18.1` |
| --- | --- | --- | --- |
| Return shape | `MatrixFunctionResult` enum, one arm | single ndarray; real or complex by spectrum | same |
| Signature | `sqrtm(a)` / `sqrtm_f(a)` | `sqrtm(A)` (no `disp`/`blocksize`) | `sqrtm(A, disp=_NoValue, blocksize=_NoValue)`; `disp=False` returns `(res, arg2)` (`v1.17.1` code; removed in 1.18.0) |
| Input rank | rank ≥ 2, square slices; batch native | 0-D/1-D size-1 scalar accepted → `[[np.sqrt(value)]]`; else `LinAlgError` for ndim<2 or non-square; empty allowed; `(1,1)` via `emath.sqrt` (`_matfuncs.py:403-418`) | same C/py behavior, with deprecations |
| Singular | value computed, no warning; nilpotent/zero blocks can give `inf`; no error | `LinAlgWarning` when `isSingular`/`isIllconditioned`; C `info` handled (`_matfuncs.py:427-438`; `test_gh24508` `tests/test_matfuncs.py:590-596`) | same (warning classes) |
| Ill-conditioned | silent (TRSYL `info>0` ignored) | warning; TRSYL scaling fixed in `fb0a4b1e3d` | warning; scaling bug present |
| Real Schur input with 2×2 block + negative eigenvalue | shortcut complexifies, rotations carried by identity stand-in, `X@X=A` (test `func_f64/sqrtm.rs:290-308`) | fixed in `fb0a4b1e3d`; `test_real_schur_input` `tests/test_matfuncs.py:605-611` | wrong value (the test's comment) |
| Scalar/1-D | `InvalidLayout` (rank<2) | accepted only for size-1 0-D/1-D | accepted |
| NaN/inf | not validated | not validated (C may propagate) | same |

### Module-doc statements: verified / stale

- "real branch runs whenever no eigenvalue is a negative real number" —
  correct (`ref_impl_blas.rs:870-876`), with the nuance that a real input whose
  spectrum has complex pairs and no negative real eigenvalue stays real through
  `sqrtm_2x2_real` and the recursion.
- "batch variant goes complex as soon as one slice needs the complex branch;
  other slices then carry `im = 0`" — correct (`:1347-1364`).
- "a zero 2×2 block root raises the diagonal entries ... to `inf`" — **wrong
  entry**; it is the (0,1) entry (`matfun/sqrtm.rs:32`, `:79`).
- "A triangular input with a 2×2 block and a negative eigenvalue keeps its root
  (`X @ X = a`; SciPy 1.18.1 returns a wrong value there)" — correct for the
  1.18.1 tag, but pinned `main` fixed it (`fb0a4b1e3d`,
  `test_real_schur_input`). Wording should name 1.18.1, or say "SciPy main
  after the fix".
- "input consumed as scratch on the Schur path" — **false** for all forms
  (S0.5).
- "`into_complex` (always valid) / `into_real` ..." and "`into_complex` hands
  out the tensor" — see `## MatrixFunctionResult`: the conversion methods are
  only implemented when `T` is real; for a complex input neither method is
  available. The module docs here are ambiguous at best.
- "Zero-size slices return empty outputs without a driver call" — correct
  (`ref_impl_blas.rs:1306-1318`).
- "SciPy's `_sqrtm`" (line 2) — stale name: the recursive Schur sqrt is the C
  routine `recursive_schur_sqrtm`/`matrix_squareroot_*`
  (`_matfuncs.py:427`; `_internal_matfuncs`), and SciPy's Python `_sqrtm_triu`
  is a different blocked helper (`_matfuncs_sqrtm.py:20-109`). Cite it as SciPy's
  recursive Schur algorithm, not a Python `_sqrtm`.

### `sqrtm` test pins (source-read, not executed)

- `func_f64/sqrtm.rs:33-66`: 128×128 SPD fingerprint `-2.2119410556702546`
  and `X@X=A` to 1e-8; `:67-86`: 128×128 negative-spectrum complex branch
  `X@X=A`; `:87-206`: SciPy docstring 2×2 `[[1,3],[1,4]]`, rotation `J`
  (`fp 0.6833880479784764`), `diag(1,-2,3)` complex, 4×4 `G`, singular PSD,
  nilpotent inf, both-singular guard; `:207-267`: branch and batch promotion;
  `:268-309`: shortcut, non-standardized block via GEES, standardized block +
  negative eigenvalue; `:310-338`: F/C layout parity and batch-vs-single;
  `:377-390`: non-square and rank-1 `InvalidLayout`; `:391-407`: conversions.
- `func_c64/sqrtm.rs:19-228`: docstring, singular/scalar (`sqrtm(-1)=i`,
  singular PSD), `test_sqrtm_inf` `(0,1)` infinite, batch, layout parity,
  zero-size, non-square `InvalidLayout`, conversions.

---

## logm

### At a glance

| Item | Answer | Evidence |
| --- | --- | --- |
| Free functions | `logm(a)`, `logm_f(a)` | `traits_def.rs:52`, `:107`, `:158` |
| Trait | `LogmAPI<DeviceBLAS>`; same four input forms and `type Out` | `blas_impl/logm.rs:55-82` |
| Argument | the tensor only; no branch/disp/flag | `blas_impl/logm.rs:41-51` |
| Shape | rank ≥ 2, square slice; batch; fresh output; zero-size empty | `ref_impl_blas.rs:1290-1319` |
| Branch | real kernel (`Real`) iff no 2×2 block and no negative real eigenvalue; otherwise complex kernel, then `Real` iff `maybe_real` accepts the imaginary part; complex input always `Complex`; batch promotes | `ref_impl_blas.rs:936-942`, `:1014-1044`, `:1347-1377` |
| Singular | `InvalidValue`: `"logm: the matrix is singular; no logarithm exists"` | `ref_impl_blas.rs:1017-1019`, `:1038-1040` |
| Accuracy | silent; no error estimate or warning | `blas_impl/logm.rs:21-22` |
| SciPy counterpart | `logm(A)` returns one ndarray; an exact-zero diagonal is replaced by `1e-20` with warnings, near-singular diagonals are only warned; warns (`RuntimeWarning`) when `errest` is non-finite or `>= 1000*eps`; `disp` removed in 1.18.0 | `_matfuncs.py:153-213`; `_matfuncs_inv_ssq.py:819-838`; `1.18.0-notes.rst:293-294` |

### Call form and result type

- `rt::linalg::logm(a)` / `logm_f(a)`; all four forms from S0.3; `type Out`
  at `blas_impl/logm.rs:70`. Trait bounds (`:63-69`): `T: BlasFloat +
  FromPrimitive + From<T::Real>`, `T::Real: num::Float`,
  `Complex<T::Real>: BlasFloat + From<T> + ComplexFloat<Real = T::Real>`,
  `D: DimAPI`, `DeviceBLAS: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>`.
  The `From<T::Real>` is needed for the `Real` collapse of a complex kernel
  result (`ref_impl_blas.rs:1032-1035`).

### Ownership

Read-only in every form (S0.5); the module doc's scratch claim
(`blas_impl/logm.rs:24-25`) is false. `logm` has no input-consuming stage of
its own; `logm_triu` works on the owned `prep.t` buffer copied in
`schur_prepare_f` (`ref_impl_blas.rs:687-775`; shortcut copy `:718-720`, GEES `:749-772`).

### Shape, order, batch, zero-size

- Rank < 2: `InvalidLayout` `"linalg: expected at least 2 dimensions, got {ndim}"`
  (`stack.rs:21`). Non-square: `"logm: matrix a must be square, got {m}x{n}"`
  (`ref_impl_blas.rs:1294-1303`, entry at `:1412`).
- Batch/matrix axes per device order; output same shape. Batch promotion: any
  complex slice makes the whole batch `Complex`, with `im = 0` for real slices
  (`:1347-1364`); test source `func_f64/logm.rs:157-190` (real `diag(4,9)` plus
  complex-negative slice, and non-symmetric real slice `[[1,3],[1,4]]` promoted
  with its entries preserved), `:180-190` (batch of `diag(4,9)` and `diag(1,-2)`).
- Zero-size: `[0,0]` and `[2,0,0]` (row-major) return empty `Real` for real
  input, empty `Complex` for complex input (`:1306-1318`; test source
  `func_f64/logm.rs:257-272`, `func_c64/logm.rs:173-192`).
- Output layout: fresh, contiguous in device default order, as S0.4
  (`ref_impl_blas.rs:1349-1376`).

### Branch and arm rule (the subtle one)

`ref_impl_matfun_logm_slice_f` (`ref_impl_blas.rs:1002-1046`):

1. **Complex input** → complex kernel (`:1014`), singular check on complex Schur
   form, `logm_triu`, back transform, `Complex` arm (`:1024-1026`).
2. **Real input with `logm_keep_real(w, has_2x2)` true** → real kernel, `Real`
   arm (`:1037-1045`). `logm_keep_real` = `!has_2x2 && no eigenvalue with
   im == 0 and re < 0` (`:936-942`).
3. **Real input otherwise** → complex kernel (`:1014-1023`), then if
   `maybe_real(im_max, is_double)` (`:1027-1035`) the entries' real parts are
   mapped back to `T` and the `Real` arm is returned; otherwise `Complex`
   (`:1036`). `im_max` is the maximum `|im|`; tolerance is
   `eps*1e6` for f64 / `feps*1e3` for f32 (`matfun/funm.rs:52-58`).
4. `has_2x2` is true only for real inputs (`real_form && has_2x2_blocks`,
   `ref_impl_blas.rs:745`, `:770`); a real input with a 2×2 block therefore
   always takes the complex kernel, but may still return `Real`:
   - `logm([[0,1],[-1,0]])` = `(π/2)·J` returns `Real` (checked-in
     `func_f64/logm.rs:64-70`; the `logm(J)` fingerprint is `1.502386799672054`).
   - The quasi-triangular 3×3 `[[1,1,0],[0,0,1],[0,-1,0]]` (2×2 rotation block
     plus 1) returns `Real` (`func_f64/logm.rs:72-92`).
   - A 2×2 block plus a **negative real** eigenvalue produces `im ≥ π` on that
     eigenvalue, so `maybe_real` is false → `Complex`.
   - A real input with `has_2x2 == false` and a negative real eigenvalue takes
     the complex kernel and `maybe_real` is false (`im = π`), so `Complex`.
   - A singular matrix is rejected before the kernel (so no branch result).
- Batch: per-slice arms, then any complex → whole batch `Complex`
  (`:1347-1377`). A real slice in a promoted batch can itself be `Real` at the
  slice level; it is embedded with `im = 0`.
- Zero-size: arm by input dtype (`:1309-1318`), real empty → `Real`.

User-doc wording that matches the code: "for a real input, `logm` returns the
`Real` arm when the principal logarithm is real-valued: no negative real
eigenvalue and (for the real kernel) no 2×2 block; a real Schur form with 2×2
blocks still runs through the complex Schur form and is returned real when its
imaginary part is numerically negligible." Do not write "2×2 blocks always
return `Complex`".

### Algorithm and implementation path

1. `schur_prepare_f` as in S0.6.
2. Real kernel: `logm_triu` on the real strictly triangular buffer
   (`rstsr-blas-traits/src/matfun/logm.rs:64-161`):
   - theta table 17 entries (`:71-89`), `inverse_squaring_helper(...,
     fractional_power_replacement = false)` (`:91`), Gauss-Legendre partial
     fractions mapped to `[0,1]` (`:96-131`), TRSM when `R` is triangular else
     GESV (`:113-127`), multiply by `2^s` (`:133-137`), and — when
     `has_principal_branch` (all diagonal entries `re > 0 || im != 0`,
     `:140-141`) — replace diagonal/superdiagonal with the principal log
     formulas (`:142-160`). When the principal branch does not exist (a
     negative real diagonal), the Padé result is kept as is.
   - `inverse_squaring_helper` (`matfun/inv_ssq.rs:52-241`): builds `s0` square
     roots so the diagonal deviations are ≤ `theta[7]` (`:69`, `:112-120`),
     takes `s0` triangular square roots with `sqrtm_recursion`/`_complex`
     (`:125-139`), chooses Padé degree `m` from exact 1-norms of `(T-I)^k`
     (`:141-206`), computes `R = T - I` and optionally the Briggs
     diagonal/superdiagonal replacement (`:208-240`; `briggs_helper` `:13-40`).
     The Briggs replacement is gated on `fractional_power_replacement`
     (`:218-219`): `logm` passes `false`, so `logm` does its own principal
     diagonal/superdiagonal recomputation in `logm_triu` (`logm.rs:140-160`),
     while `fmp`'s remainder passes `true` (`fracpow.rs:142`).
3. Complex kernel: complexify real Schur form (rsf2csf only if `has_2x2`;
   `ref_impl_blas.rs:841-868`), singular check, `logm_triu`, back transform.
4. `maybe_real` collapse for real inputs (`:1027-1035`), using
   `matfun/funm.rs:52-58`.

Note on `inverse_squaring_helper` vs SciPy: SciPy's helper assumes an upper
triangular matrix (`_matfuncs_inv_ssq.py:311-481`) and raises if any diagonal
entry is zero; RSTSR's helper also supports a real 2×2 block in the `s0`
spectrum/roots (`inv_ssq.rs:75-110`) and raises
`"inverse squaring: a 2x2 block of T is singular"` (`:86`) or
`"inverse squaring: the diagonal entries of T must be nonzero"` (`:105`).
For the public `logm`/`fmp` entries those two errors are pre-empted by the
singular checks (and the forms fed to the helper are triangular after
complexification), so they are defensive. The helper also uses an
`m.expect("inverse squaring: the Pade degree selection did not terminate")`
panic (`:206`).

### Failures and messages

- Rank < 2 → `InvalidLayout` `"linalg: expected at least 2 dimensions, got {ndim}"`
  (`stack.rs:21`); non-square → `InvalidLayout`
  `"logm: matrix a must be square, got {m}x{n}"` (`ref_impl_blas.rs:1294-1303`).
- Exactly singular → `InvalidValue`, message body
  `"logm: the matrix is singular; no logarithm exists"` (single-expression
  `rstsr_invalid!`, so the formatted string contains the message twice; see
  S0.7). Raised on the complex path at `:1017-1019` and the real path at
  `:1038-1040`; checked-in test `func_f64/logm.rs:273-286` (matrix
  `[[1,0],[1,0]]`, a singular non-triangular input) and c64
  `test_logm_scalar_and_singular` (`func_c64/logm.rs:78-101`).
  The singular test is `schur_is_singular_complex` (`:881-903`: a 1×1 zero
  diagonal, or a 2×2 block with zero determinant; a zero diagonal of a 2×2
  rotation block is **not** singular) or `schur_is_singular_real` (`:907-933`).
  In the real strictly triangular kernel a zero diagonal is the only singular
  case; in the complex kernel it is the general 1×1/2×2 determinant rule.
- `?GEES`, `?TRSYL`, `?TRSM`, `?GESV`, `?GESDD` and allocation failures
  propagate as `InvalidValue`/`MemoryError` with the labels in S0.7. `logm` also
  calls `?TRSM`/`?GESV` inside its Padé partial fractions
  (`matfun/logm.rs:113-127`).
- `inverse_squaring_helper` errors/panic noted above; not reachable through
  ordinary singular inputs because the slice runners check singularity first,
  but they are reachable if a matrix is numerically singular enough that
  `schur_is_singular_*` says no while the helper sees a zero diagonal/block
  (or through direct kernel use).
- **Non-finite matrices**: not validated. Static trace (not executed): for a
  triangular shortcut input such as `[[inf]]` or `diag(inf, 1)`, the `s0` loop
  `while max_dev > seven { tmp_diag = sqrt(tmp_diag); s0 += 1; ... }`
  (`inv_ssq.rs:113-120`) has `max_dev = inf` and `sqrt(inf) = inf`, so it does
  not terminate. A triangular input with an infinite off-diagonal entry can
  reach the Padé-degree `while m.is_none()` loop (`:147-205`) with all norms
  infinite and likewise not terminate. SciPy's `_inverse_squaring_helper` has
  the same `s0` loop with no finite check (`_matfuncs_inv_ssq.py:370-372`), so
  this is at least parity with a known SciPy limitation; still do not document
  any error or guarantee for non-finite inputs.
- Accuracy: no residual check, no warning, no `errest`. `expm(logm(a))` is the
  caller's check (`blas_impl/logm.rs:21-22`). The `logm_triu` result can be
  inaccurate when the principal branch does not exist (negative real
  eigenvalues) or near the branch cut; the tests avoid promising otherwise.

### `logm` and SciPy (pinned main vs 1.18.1)

| Aspect | RSTSR | SciPy pinned `main` |
| --- | --- | --- |
| Signature | `logm(a)` / `logm_f(a)`, one tuple-like argument | `logm(A)`; `disp` was removed in 1.18.0 (`1.18.0-notes.rst:293-294`; `v1.17.1` had `logm(A, disp=_NoValue)`) |
| Return | enum arm; real input can be `Real` via real kernel or `maybe_real` | one ndarray, real via `_maybe_real(A, F)` (`_matfuncs.py:204-205`) |
| Singular | `InvalidValue`; no replacement | replaces exact-zero diagonal by `1e-20`, warns `LogmExactlySingularWarning`; near-singular `abs_diag < 1e-20` warns `LogmNearlySingularWarning` (`_matfuncs_inv_ssq.py:819-838`) |
| Real triangular nonnegative input | real kernel | `_logm` takes the triangular path and `_logm_triu` (`_matfuncs_inv_ssq.py:866-870`) |
| Real Schur form with 2×2 block | complex kernel, then `maybe_real` | `schur`, `rsf2csf`, complex `_logm_triu` (`_matfuncs_inv_ssq.py:873-881`); `_maybe_real` is applied in the wrapper (`_matfuncs.py:205`) |
| Accuracy | silent | warns `RuntimeWarning` when `errest = norm(expm(F)-A,1)/norm(A,1)` is non-finite or `>= 1000*eps` (`_matfuncs.py:207-212`) |
| Zero diagonal of a 2×2 block | not singular; accepted (rotation block); singularity checks block determinants | `_logm` calls `rsf2csf` first for non-triangular inputs and only then `_logm_force_nonsingular_triangular_matrix(T, inplace=True)`, so a rotation block is already a complex triangular form with nonzero diagonals; the triangular fast path requires `A` itself to be upper triangular, which has no 2×2 blocks. Behavior agrees. |
| Batch | native stack; per-slice arms; promotion | `@_apply_over_batch(('A', 2), ...)` (`_matfuncs.py:152`) |
| Non-finite | not validated; possible non-termination in inverse scaling | not validated; same `s0` loop (`_matfuncs_inv_ssq.py:370-372`) |

`logm`'s `Real` arm in SciPy terms: SciPy returns a real ndarray for real input
whenever the result (after `_maybe_real`) has negligible imaginary part; that
matches RSTSR's `Real` arm for the cases above. SciPy returns complex ndarray
for complex input; RSTSR's `Complex` arm. The main semantic difference is
singular handling (error vs replacement+warning) and accuracy warnings.

### Module-doc statements: verified / stale

- "real branch runs whenever no eigenvalue is a negative real number and the
  Schur form carries no 2x2 block, and the complex branch ... otherwise" —
  accurate for the **kernel** branch; incomplete for the returned arm, because
  the complex kernel can still return `Real` via `maybe_real`
  (`ref_impl_blas.rs:1027-1035`; test `func_f64/logm.rs:60-92`). Add that
  sentence.
- "An exactly singular matrix (a zero on the diagonal of the triangular form)
  is an `InvalidValue` error" — the checks are `schur_is_singular_complex` /
  `schur_is_singular_real` (`ref_impl_blas.rs:877-930`), which test each 1×1
  entry for zero and each 2×2 block for zero determinant; a zero diagonal of a
  standardized rotation block (det `a² + b c > 0`) is not singular. Because
  the real Schur blocks from `?GEES` are standardized and `rsf2csf` removes
  their subdiagonal, in practice a singular input gives a zero 1×1 diagonal.
  The sentence is acceptable, but "exactly singular (a zero block determinant
  in the Schur form)" is more precise than "a zero on the diagonal".
- "SciPy's 1e-20 diagonal replacement is not copied" — correct
  (`_matfuncs_inv_ssq.py:822`, `:824-834`); SciPy also warns
  (`:825-826`, `:835-837`), which RSTSR's doc does not mention because RSTSR
  errors instead.
- "input consumed as scratch" — false (S0.5).
- "The accuracy channel is silent (`expm(logm(a))` is the caller's check)" —
  accurate; SciPy warns via the `errest` heuristic, RSTSR has neither estimate
  nor warning.
- `into_complex`/`into_real` claims — see `## MatrixFunctionResult`.
- "SciPy's `_logm`" (line 3) — accurate name (`_matfuncs_inv_ssq._logm`); the
  module's algorithm description matches (theta table, Gauss-Legendre partial
  fractions, `inverse_squaring_helper`).

### `logm` test pins (source-read, not executed)

- `func_f64/logm.rs:22-42`: 128×128 b-spd fingerprint `-0.6870329585404242`.
- `:43-137`: SciPy docstring 2×2 fingerprint `-1.217333263132545` and entries;
  `logm(J)` returns `Real`, fingerprint `1.502386799672054`; quasi-triangular
  3×3 returns `Real`; 4×4 general real returns `Real`; complex pair blocks
  exercised.
- `:138-191`: `diag(1,-2,3)` → `Complex` with `ln 2 + iπ` at index (1,1) and
  `(0,0)` zero; batch promotions.
- `:192-224`: shortcut complex triangular `[[1,1],[0,-1]]` (expected
  `[[0,0],[−iπ/2, iπ]]`); strictly triangular positive `[[1,2],[0,4]]` real.
- `:225-237`: F/C layout parity; `:238-256`: view/`view_mut` parity (not truly
  owned); `:257-272`: zero-size; `:273-286`: singular `InvalidValue` and
  non-square `InvalidLayout`; `:287-305`: conversions.
- `func_c64/logm.rs:13-212`: docstring, negative scalar `logm(-1)=iπ`,
  singular error, batch (negative slice carries `iπ`), layout, zero-size,
  non-square `InvalidLayout`, conversions.

---

## fractional_matrix_power

### At a glance

| Item | Answer | Evidence |
| --- | --- | --- |
| Free functions | `fractional_matrix_power((a, p))`, `fractional_matrix_power_f((a, p))` | `traits_def.rs:48`, `:103`, `:154` |
| Trait | `FractionalMatrixPowerAPI<DeviceBLAS> for (Tr, T::Real)`; same four `a` forms and `type Out` | `blas_impl/fractional_matrix_power.rs:86-113` |
| Second argument | `p: T::Real` — a **real** scalar (`f32` for f32, `f64` for f64 and complex inputs) | `blas_impl/fractional_matrix_power.rs:93`, `:50-57` |
| Integer `p` | `p == floor(p)` dispatches to `matrix_power`; dtype-preserving, read-only, fresh result; `p == 0` identity, `p < 0` inverts | `blas_impl/fractional_matrix_power.rs:60-80`; `blas_impl/matrix_power.rs:76-124` |
| Fractional `p` | `A^a · A^b`, `a + b = p`, `|b| ≤ 1/2`; `a` = floor or ceil; SVD condition estimate; remainder on Schur form | `ref_impl_blas.rs:1155-1267`; `fracpow.rs:112-181` |
| Arm | integer: input dtype; fractional non-singular: `Real` iff `keep_real`; fractional singular `p>0`: `funm` fallback then `Real` iff `maybe_real`; fractional singular `p<0`: error; complex input always `Complex`; batch promotes | `ref_impl_blas.rs:1170`, `:1207-1241`, `:1245-1266`, `:1347-1377` |
| Failures | rank/non-square `InvalidLayout`; non-finite `p` `InvalidValue`; singular negative `p` `InvalidValue` (fractional) / `Lapack GETRF` (integer); LAPACK/SVD errors propagate | see table below |
| Accuracy | silent; no residual/condition warning | `blas_impl/fractional_matrix_power.rs:26` |
| SciPy counterpart | `fractional_matrix_power(A, t)`; integer `t` → `matrix_power`; fractional path SVD+remainder; fractional singular `p<0` returns a NaN-filled array, fractional singular `p≥0` uses the `funm` fallback; no `atol` | `_matfuncs.py:104-148`; `_matfuncs_inv_ssq.py:670-718` |

### Call form, bounds, and result type

- `rt::linalg::fractional_matrix_power((&a, 0.5))` /
  `fractional_matrix_power_f((&a, 0.5))`; the trait row is
  `(Tr, T::Real)` (`blas_impl/fractional_matrix_power.rs:93`), so a method call
  requires the tuple: `(&a, 0.5).fractional_matrix_power()`. A two-argument
  spelling `fractional_matrix_power(&a, 0.5)` does **not** exist, despite the
  module doc line 28.
- `type Out` at `blas_impl/fractional_matrix_power.rs:101`; bounds at `:94-100`:
  `T: BlasFloat + ComplexFloat + num::FromPrimitive + From<T::Real>`,
  `T::Real: num::Float + num::FromPrimitive + Sync`,
  `Complex<T::Real>: BlasFloat + From<T> + ComplexFloat<Real = T::Real>`,
  `D: DimAPI`, `DeviceBLAS: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>`.
- `p` is `T::Real`, not a generic `f64`: with an `f32` tensor the literal must
  unify with `f32` (`0.5` is an untyped literal and should infer; see
  `## Open questions`), with `Complex<f64>` it is `f64`.
- `p == floor(p)` is tested before any shape/SVD work
  (`blas_impl/fractional_matrix_power.rs:60`). It is true for every finite
  integer-valued float, for `-0.0`, and for `±inf` (`floor(inf) == inf`); it is
  false for `NaN`. Integer-valued `p` outside `isize` (e.g. `1e300`) then fails
  `to_isize` at `:63-67`.

### Ownership

Read-only for every input form in both paths:

- Integer path: the entry calls `blas_impl_matrix_power_f(a.view().to_dyn().into(), n_int)`
  (`blas_impl/fractional_matrix_power.rs:68-70`) — a read-only view — and
  returns `into_owned()` of the fresh result. Thus even an owned or mutable
  `fmp` input is not written, unlike `matrix_power` itself (whose docs
  `matrix_power.md:36-39` describe in-place mutation for mutable/owned CPU BLAS
  inputs).
- Fractional path: same shared stack pipeline as the other three families
  (S0.5); `integer_power_slice_f` takes `a_orig` by view and copies into `base`
  (`ref_impl_blas.rs:1050-1064`), and `remainder_matrix_power_triu` works on the
  copied `prep.t` (`:1208`, `:1217`, `:1231`).

The module doc's "input is consumed as scratch on the Schur path"
(`blas_impl/fractional_matrix_power.rs:30`) is false.

### Shape, order, batch, zero-size

- Rank < 2 → `InvalidLayout` `"linalg: expected at least 2 dimensions, got {ndim}"`
  (`stack.rs:21`), in both paths (integer via `matrix_power`).
- Non-square: fractional/stack path uses
  `"fractional_matrix_power: matrix a must be square, got {m}x{n}"`
  (`ref_impl_blas.rs:1294-1303`, entry at `:1433`); integer path uses
  `"matrix_power: the matrix must be square, got {}x{}"`
  (`blas_impl/matrix_power.rs:88-95`). Both are `InvalidLayout`; the message
  differs by which path handles `p`.
- Matrix/batch axes follow the device order (`stack.rs:3-5`, `:19-25`); batch slices are
  independent; output keeps the shape.
- Zero-size:
  - Fractional path: the stack early return gives real empty input → `Real`,
    complex empty input → `Complex` (`ref_impl_blas.rs:1306-1318`; test
    `func_f64/fractional_matrix_power.rs:232-246`, `func_c64/...:165-185`,
    including `[2,0,0]`).
  - Integer path: goes to `matrix_power`, where `n == 0` returns an identity of
    the same inner shape (`blas_impl/matrix_power.rs:100-108`; `[0,0]` → 0×0),
    and `n < 0` inverts first (`:110-114`); empty batch `[0,2,2]` and `[2,0,0]`
    with `p=-1` stay empty (`matrix_power` test source
    `func_f64/matrix_power.rs:299-328`; the test comment says the inversion is
    "skipped", but `blas_impl_inv_f` still calls `GETRF`/`GETRI` on each 0×0
    slice — `blas_impl/inv.rs:38-45`, `ref_impl_blas.rs:1824-1828` — which
    no-ops on an empty matrix). No checked-in fmp test exercises the integer
    path on zero-size, but it is the same `matrix_power` code; docs should
    say "integer `p` follows `matrix_power`'s zero-size and error rules".
- Batch arm: integer path is dtype-preserving per input, no promotion
  (`blas_impl/fractional_matrix_power.rs:71-79`); fractional path promotes the
  whole batch to `Complex` if any slice returned `Complex`, real slices get
  `im = 0` (`ref_impl_blas.rs:1347-1364`). Test source: f64 branches
  `func_f64/fractional_matrix_power.rs:88-149` (J→Complex, singular fallbacks,
  integer dispatch), layout/batch `:150-192`; c64 batch `:92-126`.

### Branch and arm rule (exact)

| Input / `p` | Main path | Arm | Evidence |
| --- | --- | --- | --- |
| complex input, integer `p` | `matrix_power` | `Complex` (same complex buffer relabelled) | `blas_impl/fractional_matrix_power.rs:71-79` |
| complex input, fractional `p` | complex Schur remainder (no rsf2csf); SVD estimate | always `Complex` (never `maybe_real` — the `!is_complex_input` guard) | `ref_impl_blas.rs:1170`, `:1213-1227`, `:1258` |
| real input, integer `p` | `matrix_power` | `Real` (even with negative eigenvalues, 2×2 blocks, singular positive `p`; singular negative `p` errors) | `blas_impl/fractional_matrix_power.rs:72-74` |
| real input, fractional `p`, **non-singular** (`s_min != 0` and Schur non-singular) | `keep_real = fmp_keep_real(w, has_2x2)` (no negative real eigenvalue, no 2×2 block) | `Real` if `keep_real`; else **complex kernel and `Complex`** — no `maybe_real` on this path | `ref_impl_blas.rs:1170`, `:1207-1241` |
| real input, fractional `p`, **singular** (`s_min == 0` or Schur singular) | `funm` fallback on Schur form with `x^(p - floor(p))`, then `A^floor(p)` | `Real` iff `maybe_real && !is_complex_input` (imaginary parts ≤ tol); else `Complex`; `p < 0` → error | `ref_impl_blas.rs:1244-1266` |
| real input, fractional `p`, singular, `p < 0` | error before fallback | `InvalidValue` `"fractional_matrix_power: the matrix is singular and the power is negative; no value exists"` | `ref_impl_blas.rs:1245-1246` |
| zero-size | early return | input dtype (`Real` for real, `Complex` for complex) | `ref_impl_blas.rs:1306-1318` |
| batch | per-slice, then any complex → whole batch complex | `Complex` if any slice complex | `ref_impl_blas.rs:1347-1377` |

Nuances that the simple module-doc wording misses:

- `fmp_keep_real(w, has_2x2)` is the same predicate as `logm_keep_real`
  (`ref_impl_blas.rs:946-952`), so a real **non-singular** matrix with a 2×2
  rotation block and no negative real eigenvalue (`J`) returns `Complex` for
  `p = 0.5`, even though `J^0.5` is real (`J` is a real matrix and the entries
  of `(1/√2)[[1,1],[-1,1]]` are real); the test pins `Complex` and
  `fp re = 0.6833880479784764`, matching `sqrtm(J)`
  (`func_f64/fractional_matrix_power.rs:88-100`). `sqrtm(J)` returns `Real`;
  `fmp(J, 0.5)` returns `Complex`. This is a deliberate "keep the real
  remainder path" choice, not a maybe_real collapse.
- The singular fallback **does** collapse via `maybe_real`, so a real singular
  matrix with a 2×2 block and positive fractional `p` can still return `Real`
  (e.g. `sqrt` of a rotation block plus a zero eigenvalue); the module doc's
  "no 2×2 block" condition only covers the non-singular remainder path.
  Checked-in singular cases: `diag(1,0,2)` p=0.5 → `Real` diag(1,0,√2)
  (`func_f64/fractional_matrix_power.rs:102-117`); non-symmetric
  `[[1,2],[1,2]]` p=0.5 → `Real` = matrix/√3 (`:119-134`); singular
  `diag(1,0,2)` p=2.0 → integer path `Real` (`:136-146`).
- `fmp` on a real matrix with a 2×2 block and **negative real** eigenvalue and
  non-singular: complex kernel → `Complex` (no collapse).
- `p` in `(0,1)` on a singular matrix: fallback `funm` with `b = p`,
  `A^0 = I`, so `funm(A, x^p)`; on the null space `x^p` gives 0. `p` in `[1,2)`
  non-integer: `A^1 · funm(A, x^(p-1))` with `b = p - 1`; `p` in `(2,3)`:
  `A^2 · funm(A, x^(p-2))`; etc.

### Algorithm and implementation path

1. **Integer dispatch** (`blas_impl/fractional_matrix_power.rs:60-80`):
   `n_int = floor(p)` as `isize`; `matrix_power` handles `n == 0` (identity),
   `n < 0` (invert via GETRF/GETRI, then raise to `|n|`), and binary
   exponentiation via GEMMs (`blas_impl/matrix_power.rs:100-124`;
   `ref_impl_inv_f` at `ref_impl_blas.rs:1817-...`). The output is fresh; real
   input → `Real`, complex input → `Complex` via `map_entries_f`.
2. **Fractional path** (`ref_impl_matfun_fmp_slice_f`, `ref_impl_blas.rs:1155-1267`):
   - Compute the SVD of the **original** slice with
     `SVDArgs_ { a: a_orig.view().into(), full_matrices: None, driver: None }`
     (`:1174`; default driver in `ref_impl_svd_simple_f`, SVD errors are
     `"Lapack GESDD"`). `s_min = s.last()`; the condition estimate runs only if
     `s_min != 0` (`:1176-1186`): `k2 = s[0]/s_min`, `p1 = p - floor(p)`,
     `p2 = p - ceil(p)`; use `(floor(p), p1)` when
     `p1 * k2^(1-p1) <= -p2 * k2`, else `(ceil(p), p2)`.
   - Singularity: complex input → `schur_is_singular_complex(prep.t)`;
     real + `keep_real` → `schur_is_singular_real(prep.t)`; real + `!keep_real`
     → complexify a copy (`rsf2csf` if `has_2x2`, no `Z`; `:1199-1200`) then
     `schur_is_singular_complex`.
   - **Non-singular remainder** (`!singular`, inside `s_min != 0`, `:1202-1241`):
     convert `a_int` with `to_i64` (error `"fractional_matrix_power: the power
     is not finite"` at `:1205`); then
     - `keep_real` (real input, no 2×2, no negative real eigenvalue):
       `remainder_matrix_power_triu(prep.t, b_frac)`, back transform, `q =
       integer_power_slice_f(a_orig, a_int)`, `q @ r` → `Real`;
     - complex input: remainder on the complex Schur form, complex `z` mapping,
       `q_c @ r` → `Complex`;
     - real input with `!keep_real`: complexify (`rsf2csf` if `has_2x2`),
       remainder, complex `z`, `q_c @ r` → `Complex` (no `maybe_real`).
   - `remainder_matrix_power_triu` (`matfun/fracpow.rs:112-181`): computes
     `A^b` on a triangular form: diagonal shortcut if `A` is diagonal
     (`:131-140`), else `inverse_squaring_helper(..., fractional_power_
     replacement = true)` (`:142`), then `fractional_power_pade` on `neg_r`
     (`:149`; degree `m` from the helper), optionally swapping sign for the
     `t < 0` branch; see `fracpow.rs:14-42` for the superdiagonal divided
     differences, `:46-61` for the continued-fraction constants and `:67-105`
     for the Padé helper. The diagonal shortcut is
     what makes `diag` inputs avoid the inverse-squaring/SVD-free remainder
     path (the SVD itself is still done at `:1174`).
   - **Singular fallback** (`s_min == 0` or `singular`; `:1244-1266`):
     `p < 0` → the singular-negative `InvalidValue`;
     `b = p - floor(p)`; `a_int = to_i64(floor(p))` (error at `:1252`);
     `func = z^b` via complex `powf` (`:1254-1255`); `ref_impl_matfun_funm_slice_f`
     on `prep` (`:1256`) — the closure is applied to the complex Schur
     diagonal — `q = integer_power_slice_f(a_orig, a_int)` (`:1257`); if
     `maybe_real && !is_complex_input` → `q @ re(f)` as `Real` (`:1258-1263`),
     else `q_c @ f` as `Complex` (`:1264-1266`).
   - The comment at `:1244` says "the remainder path failed or the matrix is
     singular", but the code structure is stricter: any `Err` from the
     remainder path is propagated with `?`; the fallback is reached only when
     `s_min == 0` or the Schur determinant check says singular — or when
     `s_min != 0` and `singular` (i.e. SVD rounded a zero singular value
     nonzero). State that precisely in docs (or omit the internal detail).
3. `integer_power_slice_f` uses binary exponentiation over GEMM, with a single
   `ref_impl_inv_f` (GETRF+GETRI) for a negative exponent (`:1050-1087`). For a
   non-singular matrix with `p < 0` fractional, `a_int` can be `-1` (e.g.
   `p = -0.5` → floor `-1`, `b = 0.5`), so the inverse is computed there, not
   in the fallback.
4. `back_transform_f` and `matmul_f` return fresh outputs; the stack assembles
   the batch (`:1349-1377`).

### Failures and messages

| Situation | Error |
| --- | --- |
| rank < 2 | `InvalidLayout`: `"linalg: expected at least 2 dimensions, got {ndim}"` (`stack.rs:21`) |
| non-square, integer `p` | `InvalidLayout`: `"matrix_power: the matrix must be square, got {m}x{n}"` (`blas_impl/matrix_power.rs:88-95`) |
| non-square, fractional `p` | `InvalidLayout`: `"fractional_matrix_power: matrix a must be square, got {m}x{n}"` (`ref_impl_blas.rs:1294-1303`, entry `:1433`) |
| `p = ±inf` or finite integer-valued `p` outside `isize` (e.g. `1e300`) | `InvalidValue`: `"fractional_matrix_power: the power is not a finite integer"` (`blas_impl/fractional_matrix_power.rs:63-67`) |
| `p = NaN`, fractional path remainder attempt (or fallback) | `InvalidValue`: `"fractional_matrix_power: the power is not finite"` (`ref_impl_blas.rs:1203-1206`, `:1250-1253`). For finite `p` this conversion is defensive; `NaN` is the reachable trigger. |
| fractional `p < 0`, singular matrix | `InvalidValue`: `"fractional_matrix_power: the matrix is singular and the power is negative; no value exists"` (`ref_impl_blas.rs:1245-1246`); test `func_f64/fractional_matrix_power.rs:248-256` |
| integer `p < 0`, singular matrix | `matrix_power` → `inv` → `"Lapack GETRF (info = k)"` (`lapack_solve/getrf.rs:62,74`; `util_error.rs:15-33`). It is an `InvalidValue`, but **not** the fmp singular message; the module doc's singular sentence should be scoped to fractional `p`. |
| SVD/GESDD failure (including non-finite/overflowing input in the SVD) | `"Lapack GESDD (info = k)"` / `"Lapack GESDD: ..."` (`lapack_svd/gesdd.rs:115`) |
| GEES failure | `"Lapack GEES (info = k)"` (`lapack_eig/gees.rs:80`) |
| remainder/back-transform failure | GEMM, TRSM, GETRF/GETRI, TRSYL errors propagate (`?`), with the labels in S0.7 |
| allocation sentinel | `MemoryError` (`util_error.rs:15-33`) |

Notes:

- `p` is not validated as finite before the integer test. `±inf` takes the
  integer path (because `inf == floor(inf)`) and fails `to_isize`; `NaN` takes
  the fractional path and fails the `to_i64` conversion only after the SVD and
  Schur prep have run (so a NaN `p` with a singular or SVD-failing matrix may
  report the matrix/SVD error first; the checked-in test uses a normal matrix).
  `-0.0` is accepted as `p = 0` (identity).
- Very large finite integer `p` that fits `isize` is **not** rejected: it runs
  `matrix_power`'s binary exponentiation (about 63 GEMMs for `p ≈ 1e18`); no
  overflow check exists. `1e300` is rejected because it does not fit `isize`.
- `s_min` is compared to exact zero (`:1178`), and the Schur singularity check
  is exact (`schur_is_singular_*`), so a numerically singular matrix with an SVD
  that rounds a tiny nonzero value can enter the remainder path and fail there
  (`inverse squaring: ...` or LAPACK/TRI errors), while SciPy would catch any
  `LinAlgError` from the remainder and fall back (`_matfuncs_inv_ssq.py:699-710`).
  Conversely RSTSR only falls back on `s_min == 0`/Schur singular.
- The fractional path always calls the SVD first (`:1174`), including for
  triangular/diagonal matrices; a GESDD failure therefore pre-empts the
  triangular shortcut. Non-finite matrix entries are not validated; the SVD
  may error or propagate NaN/Inf into the condition estimate.
- `fmp` does not validate that `p` gives a real result for the complex branch;
  it simply returns the complex arm.
- `f32` condition estimate is computed in `f32` (`k2` is `T::Real`, `powf` on
  `T::Real`), whereas SciPy's `p` is a Python float and the expression mixes
  NumPy scalar precision; a near-threshold floor/ceil choice could differ
  (untested).
### `fmp` and SciPy (pinned main vs 1.18.1)

| Aspect | RSTSR | SciPy pinned `main` |
| --- | --- | --- |
| Signature | `fractional_matrix_power((a, p))`; panic anchor + `_f` | `fractional_matrix_power(A, t)`; no `atol` (also none in `v1.17.1`; the prompt's `atol` premise is outdated); `@_apply_over_batch(('A', 2), ...)` (`_matfuncs.py:102-103`) |
| Square/rank | rank ≥ 2, square matrix slices; batch native | `_asarray_square` requires exactly 2-D core (`_matfuncs.py:40-61`, `:146`), raised `ValueError('expected square array_like input')`; batch decorator handles leading axes |
| Integer `p` | `matrix_power` (Rust, isize), dtype-preserving; error for non-finite/out-of-isize | `if p == int(p): np.linalg.matrix_power(A, int(p))` (`_matfuncs_inv_ssq.py:680-682`); `int(inf)`/`int(nan)` raise ValueError/OverflowError; arbitrary Python int |
| Fractional `p` | SVD condition, remainder/fallback as above; `maybe_real` only on singular fallback | `svdvals`, same floor/ceil condition (`_matfuncs_inv_ssq.py:683-698`), `_remainder_matrix_power`, `matrix_power`, dot (`:699-702`) |
| Singular `p < 0` | `InvalidValue` (fractional) / GETRF error (integer) | catches `LinAlgError` (incl. `FractionalMatrixPowerError`), returns NaN-filled array of input's dtype (`:703-710`); integer path goes to `matrix_power` and raises `LinAlgError` on singular negative exponent |
| Singular `p >= 0` | fallback via `funm` on the Schur form; `Real` iff `maybe_real`; `Complex` otherwise | fallback `funm(A, x^b, disp=False)`, `Q.dot(R)` (`:711-717`); `funm` applies `_maybe_real`, so real ndarray when imag negligible, complex otherwise |
| Non-singular `p`, real 2×2 block | complex kernel, **always `Complex`** | `_remainder_matrix_power` schur + rsf2csf when `T` has 2×2 blocks; returns complex ndarray; same |
| Error recovery | only `s_min == 0`/Schur singular fallback; other `Err` propagate | catches any `np.linalg.LinAlgError` from the remainder (including LAPACK failures) and falls back or returns NaN (`:699-710`) |
| Return | enum arm | ndarray, dtype real/complex |
| Warnings | none | none specific to fmp |

### Module-doc statements: verified / stale

1. Line 28 `fractional_matrix_power(&a, 2.5)` — **wrong call form**; the actual
   form is `fractional_matrix_power((a, p))` (line 33-34 is right). The
   "overloads" line should be the only call shape.
2. Line 29 "with an `f32` input the scalar must be `2.5_f32` (the `matrix_rank`
   rtol rule)" — **contradicts** the `matrix_rank`/`pinv` docs, which state that
   with an `f32` input a bare literal like `1e-8` infers to `f32`
   (`traits_def.rs:651-652`, `:1811-1812`; `docs/pinv.md:50-51`). By the tuple
   impl `(Tr, T::Real)`, `fractional_matrix_power((&a_f32, 0.5))` should infer
   `p: f32` without a suffix. This is a likely doc error; verify with a compile
   probe (no build was run here).
3. Lines 20-21 "A complex input also returns the enum, with the `Real` arm
   unreachable (`into_complex()` hands out the tensor)" — **cannot compile** as
   stated: `into_complex`/`into_real` are only implemented when `T` is a real
   `ComplexFloat`, not for complex-input results (see
   `## MatrixFunctionResult`). A complex-input caller must match the `Complex`
   arm (checked-in c64 tests do exactly that, e.g.
   `func_c64/fractional_matrix_power.rs:195-207`).
4. Line 30 "input is consumed as scratch on the Schur path" — false; see
   Ownership above.
5. Lines 11-13 "takes the real branch whenever no eigenvalue is a negative
   real number and the Schur form carries no 2x2 block" — true only for the
   non-singular remainder path; the singular fallback can return `Real` via
   `maybe_real` even with 2×2 blocks. A real 2×2 block with non-integer `p` on
   the non-singular path returns `Complex` (pinned by `J`).
6. Line 23-25 singular description: accurate for fractional `p`; for integer
   `p < 0` the error is `matrix_power`'s GETRF error, and for integer `p >= 0`
   no fallback is needed. Also "SciPy fills with NaN" is correct for fractional
   `p < 0` only (`_matfuncs_inv_ssq.py:707-710`); SciPy integer `p < 0` raises
   `LinAlgError`, and SciPy catches remainder `LinAlgError` more broadly.
7. Line 8 "p < 0 inverts first" — accurate for the integer path; for fractional
   `p < 0` the remainder uses `A^a` with negative `a` via the inverse
   (`integer_power_slice_f`) on the non-singular path, and errors on the
   singular path.
8. Line 26 "The accuracy channel is silent" — accurate; no residual or warning.

### `fmp` test pins (source-read, not executed)

- `func_f64/fractional_matrix_power.rs:24-52`: 128×128 SPD `p=0.5`
  (`-2.211941055670245`), equals `sqrtm` fingerprint to 1e-8; `p=0.3`
  (`-0.619799833799763`).
- `:53-87`: SciPy docstring `[[1,3],[1,4]]` `p=0.5` entries, and `p=2.0` integer
  path = matrix squared (`[[4,15],[5,19]]`).
- `:88-149`: `J` `p=0.5` → `Complex`, fp re `0.6833880479784764`; singular
  `diag(1,0,2)` p=0.5 → `Real` diag(1,0,√2); singular `[[1,2],[1,2]]` p=0.5 →
  `Real` matrix/√3; singular `p=2.0` → `Real` integer power.
- `:150-212`: layout/batch and triangular shortcut (e.g. `[[4,2],[0,9]]`^0.5 =
  `[[2,0.4],[0,3]]`; a non-standardized block goes through GEES). `:213-231`:
  view/view_mut parity (not truly owned). `:232-247`: zero-size. `:248-268`:
  singular negative `InvalidValue`, non-square `InvalidLayout`, NaN and `1e300`
  `InvalidValue`. `:271-291`: conversions.
- `func_c64/fractional_matrix_power.rs:13-207`: 1×1 and docstring complex
  values, singular `p<0` error, batch, layout, owned view, zero-size,
  non-square/rank errors, conversions; complex input always `Complex`.

---

## funm

### At a glance

| Item | Answer | Evidence |
| --- | --- | --- |
| Free functions | `funm((a, f))`, `funm_f((a, f))` | `traits_def.rs:49`, `:104`, `:155` |
| Trait | `FunmAPI<DeviceBLAS> for (Tr, Func)`; same four `a` forms and `type Out` | `blas_impl/funm.rs:64-92` |
| Second argument | scalar callable `Func: Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync` | `blas_impl/funm.rs:71-79`; `ref_impl_blas.rs:1107` |
| Algorithm | Schur form (shortcut or GEES); for real input complexify (rsf2csf only if 2×2 blocks) and run the Parlett recurrence over the complex triangular form; back-transform | `ref_impl_blas.rs:1098-1148`; `matfun/funm.rs:14-46` |
| Arm | complex input always `Complex`; real input `Real` iff `maybe_real` accepts the imaginary part; batch promotes | `ref_impl_blas.rs:1113-1146`, `:1347-1377` |
| Failures | rank/non-square `InvalidLayout`; GEES/GEMM/allocation errors propagate; no singular/defective error; a panicking closure propagates its panic | `ref_impl_blas.rs:1294-1303`; `matfun/funm.rs:39-43` |
| Accuracy | silent; no `minden`/`err` estimate and no warning; defective matrices documented as wrong | `blas_impl/funm.rs:21-27` |
| SciPy counterpart | `funm(A, func, disp=True)`; `func` must be **vectorized**; `disp=False` returns `(F, err)`; no `args` parameter; `_maybe_real`; err heuristic printing | `_matfuncs.py:696-787`; `_linalg_pythran.py:5-23` |

### Call form, bounds, and result type

- `rt::linalg::funm((&a, |z: &Complex<f64>| z.exp()))` / `funm_f((...))`;
  the trait row is `(Tr, Func)` (`blas_impl/funm.rs:71`). The closure is passed
  **by value inside the tuple**, then destructured and borrowed into the entry
  (`blas_impl/funm.rs:84-85`: `let (mut a, func) = self; ... blas_impl_funm_f(ToRef, &func)`).
- Closure signature: `Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync`
  (`blas_impl/funm.rs:76`); no `'static`, no `FnMut`/`FnOnce`, no `args`
  tuple, no extra parameters. It is always called on complex scalars even for
  real inputs (`matfun/funm.rs:25-27`; module doc `funm.rs:6-9`). Examples:
  `|x: &Complex<f64>| x.exp()`, `|x| x * Complex::new(1.0, 1.0)` (types often
  annotated in tests, e.g. `func_f64/funm.rs:37`, `:292`).
- `type Out` at `blas_impl/funm.rs:80`; bounds at `:72-79`: `T: BlasFloat +
  ComplexFloat + From<T::Real>`, `T::Real: num::Float + num::FromPrimitive`,
  `Complex<T::Real>: BlasFloat + From<T> + ComplexFloat<Real = T::Real>`,
  `Func: Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync`, `D: DimAPI`,
  `DeviceBLAS: LapackDriverAPI<T> + LapackDriverAPI<Complex<T::Real>>`.
- Unlike SciPy, the callable is **scalar**, not vectorized: SciPy computes
  `diag(func(diag(T)))` (`_matfuncs.py:764`; docstring warning at `:710`), so a
  scalar-only Python function fails under SciPy while a NumPy-vectorized
  function fails under RSTSR. RSTSR has no `disp`, no `args`, and no return of
  `(F, err)`.

### Ownership

Read-only in every form (S0.5); the module doc's scratch claim
(`blas_impl/funm.rs:29-30`) is false. `prep.t` and `prep.z` are owned copies
from `schur_prepare_f`; `a_orig` is not read after Schur preparation in the
real/`Complex` branch, and the output is fresh.

### Shape, order, batch, zero-size

- Rank < 2 → `InvalidLayout` `"linalg: expected at least 2 dimensions, got {ndim}"`
  (`stack.rs:21`); non-square → `"funm: matrix a must be square, got {m}x{n}"`
  (`ref_impl_blas.rs:1294-1303`, entry at `:1451`), before zero-size.
- Batch/matrix axes follow device order; output same shape. Batch promotion:
  `Complex` if any slice's `maybe_real` is false, with `im = 0` for the real
  slices. Test pins: `func_f64/funm.rs:173-223` (sqrt of `diag(1,2)` +
  `diag(-4,9)`; non-symmetric slice `[[1,3],[1,4]]` keeps its own values in the
  promoted batch); `func_c64/funm.rs:95-128`.
- Zero-size: `[0,0]` and `[2,0,0]` (row-major; including an empty batch) →
  empty `Real` for real input, empty `Complex` for complex input, no driver
  call (`ref_impl_blas.rs:1306-1318`; test `func_f64/funm.rs:243-258`,
  `func_c64/funm.rs:167-188`).
- Output layout: fresh, contiguous in device default order, as S0.4
  (`ref_impl_blas.rs:1349-1376`).

### Branch and arm rule

`ref_impl_matfun_funm_slice_f` (`ref_impl_blas.rs:1098-1148`):

1. **Complex input** → build the complex triangular buffer from `prep.t`
   (the complex Schur form; no rsf2csf), `parlett_recurrence`, back-transform
   with `prep.z` converted to complex (or `None` for the shortcut), return
   `(false, x)` → `Complex` arm (`:1113-1134`). No realness test is applied.
2. **Real input** → `complexify_real_schur_f` (rsf2csf only when `has_2x2`;
   otherwise a plain copy to `Complex`), `parlett_recurrence` over the complex
   triangular form, back transform with `z` if `prep.z.is_some() ||
   has_2x2`, compute `im_max` as the maximum `|im|` over the result, and
   return `(maybe_real(im_max, is_double), x)` (`:1135-1146`).
   - `maybe_real`: `im_max <= eps * 1e6` (f64: `2.220446049250313e-10`) or
     `feps * 1e3` (f32: `1.1920929e-4`) (`matfun/funm.rs:48-58`; tests
     `:142-147`).
   - The returned arm is then `Real` if the bool is true (`map_entries_f` of
     real parts at `:1454-1459` in the entry wrapper) or `Complex` otherwise.
3. There is **no spectrum-based rule** (unlike `sqrtm`/`logm`): even a real
   symmetric input with a real-valued function goes through the complex
   triangular recurrence and comes back via `maybe_real`. A function with
   complex values (e.g. `sqrt` on a negative eigenvalue, or `(1+i)·x`) makes
   `im_max` large and returns `Complex`.
   - `sin(J)` → `Real` = `sinh(1) J`; `cos(J)` → `Real` = `cosh(1) I`
     (`func_f64/funm.rs:116-148`); `x^2` on `J` → `-I` real.
   - `funm(A, sqrt)` on `diag(-4, 9)` → `Complex` diag(2i, 3)
     (`func_f64/funm.rs:184-202`).
   - `(1+i)·J` → `Complex` (`:287-300`); `exp(J)` returns `Real`
     (`:302-313`, both in the conversions test `:273-314`).
4. Batch: any slice `Complex` promotes the whole batch (`:1347-1364`).
5. Zero-size: arm by input dtype (`:1309-1318`).

### Algorithm and implementation path

1. `schur_prepare_f` (S0.6). For a real input the shortcut may supply the real
   quasi-triangular form with a standardized 2×2 block; `has_2x2` is true.
2. Real input: `complexify_real_schur_f(prep.t, z_raw, n, has_2x2)` returns
   `(tc, zc)`; if `has_2x2`, `zc` starts as `Z` (or identity if shortcut) and
   accumulates the rsf2csf rotations (`ref_impl_blas.rs:841-868`). The
   recurrence runs on `tc`; `z = Some(zc)` if `prep.z.is_some() || has_2x2`,
   else `None`; `back_transform_f` (`:778-797`).
3. Complex input: `prep.t` is already complex upper triangular; convert to
   `Complex<T::Real>` (identity for `T = Complex<T::Real>`), recurrence,
   `z` as above, back transform.
4. `parlett_recurrence` (`rstsr-blas-traits/src/matfun/funm.rs:14-46`):
   initializes the diagonal `F[j,j] = func(T[j,j])` (`:25-28`), then for
   `p = 1..n`, `i = 1..n-p` computes the divided-difference recurrence
   (`:29-45`). `den = T[j,j] - T[i,i]`; if `den != 0` divide, otherwise keep the
   pre-division `s` (`:39-43`) — the defective-matrix silent inaccuracy.
   No `minden` tracking, no error estimate; the diagonal is evaluated once per
   index.
5. Output assembly as S0.6.

### Failures and caveats

- `InvalidLayout` only from rank/non-square (`stack.rs:21`;
  `ref_impl_blas.rs:1294-1303`). There is **no** singular error (a singular
  matrix is fine as long as the closure is defined on its spectrum; `funm`
  never inverts or takes log), no defective error, and no domain validation of
  the closure.
- LAPACK failures propagate: `"Lapack GEES (info = k)"` from `?GEES`; GEMM
  errors from the back transform; allocation `MemoryError`.
- Closure panics are not caught; they unwind through `funm` (and through the
  anchor `funm` panic path). There is no `catch_unwind`.
- `NaN`/`Inf`: no input validation. `parlett_recurrence` with non-finite
  entries propagates them; `maybe_real` uses a `Float::max` fold over
  `|im|` starting at zero (`ref_impl_blas.rs:1143-1144`), and Rust's
  `f64::max`/`f32::max` ignores a NaN operand, so a result with `NaN`
  imaginary parts can still be classified as `Real` (and the NaN real part
  returned). SciPy's `np.allclose(B.imag, 0, atol=tol)` is false on NaN, so
  SciPy would keep it complex. Static trace, not executed. For `logm` the same
  fold is at `:1029-1030`.
- Defective matrices: the recurrence skips division when `den == 0` and keeps
  the pre-division value; `funm([[1,1],[0,1]], exp)` returns
  `[[e,0],[0,e]]` instead of `[[e,e],[0,e]]` (`matfun/funm.rs:39-43`; test
  `func_f64/funm.rs:98-113`; module doc `blas_impl/funm.rs:21-25`). SciPy's
  `_funm_loops` has the same skip (`_linalg_pythran.py:15-16`). RSTSR, like
  SciPy for `funm`, does not warn for this; SciPy's `err` heuristic may print
  when `disp=True` (`_matfuncs.py:776-786`).
- There is no approximation-error estimate, no `minden`, no `disp`, and no
  accuracy warning. The module doc's check `(f(a) - a)^2` is odd for general
  functions; the natural checks are `funm(A, f) ≈ V f(Λ) V⁻¹` or a known
  identity (e.g. `exp(logm(A))`), and the doc's recommended residual is
  misleading unless `f` is a square root-like inverse (`f(a) ≈ a`). Flag this
  for the writer: line 26 "`(f(a) - a) @ (f(a) - a)` is the caller's check" is
  only meaningful for functions whose expected result is `a` (or for a
  contraction estimate on errors); do not generalize it.
- Complex input: the `Real` arm is never returned, so a real-valued result of
  a complex input still needs the `Complex` arm. `into_complex`/`into_real`
  are not available on that result type (see `## MatrixFunctionResult`).

### `funm` and SciPy (pinned main vs 1.18.1)

| Aspect | RSTSR | SciPy pinned `main` |
| --- | --- | --- |
| Signature | `funm((a, f))`; panic anchor + `_f` | `funm(A, func, disp=True)` (`_matfuncs.py:696`); no `args` (also absent in `v1.17.1`); `disp` present |
| Callable | scalar `Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync`; applied to complex diagonal scalars | must be vectorized: `func(diag(T))` on a 1-D array (`_matfuncs.py:764`, docstring `:710`) |
| Form | real input: real Schur (shortcut or GEES), complexify (rsf2csf only if 2×2), recurrence | `T, Z = schur(A); T, Z = rsf2csf(T, Z)` unconditionally (`:761-762`), recurrence (`:764-771`) |
| Return | enum; real input `Real` iff `maybe_real`; complex input `Complex` | ndarray; `_maybe_real(A, F)` (`:774`); real input can be real; complex input complex |
| Error estimate / `disp` | none | `minden`, `err = min(1, max(tol, (tol/minden)*norm(triu(T,1),1)))`; prints "funm result may be inaccurate, approximate err = ..." when `disp` and `err > 1000*tol`; `disp=False` returns `(F, err)` (`:767-787`) |
| Defective skip | same (`den != 0` guard) | same (`_linalg_pythran.py:15-16`) |
| Batch | native; per-slice arms; promotion | `@_apply_over_batch(('A', 2), ...)` with a disp-dependent signature (`_matfuncs.py:689-694`) |
| `nan`/non-finite | not validated; `maybe_real` fold ignores NaN imag; possible `Real` with NaN | not validated; `allclose` false on NaN; `err = inf` if F non-finite (`:780-781`) |
| Return type for real input | `Real` arm only if `im_max <= tol`; same threshold as SciPy | `_maybe_real` same thresholds (`_matfuncs.py:64-96`; `:92` is `{f32: feps*1e3, f64: eps*1e6}`) |

### Module-doc statements: verified / stale

1. Lines 6-9 "a real input takes its Schur form, converts it by `rsf2csf` ..."
   — code only converts by rsf2csf when `has_2x2`; with no 2×2 block it is a
   plain copy to complex (`ref_impl_blas.rs:1136-1137`,
   `:841-868`). Output equivalent; wording should say "converts it to a
   complex triangular form (rsf2csf when the real Schur form has 2×2 blocks)".
2. Lines 10-12 "result is real iff the imaginary part is everywhere negligible
   — SciPy's `_maybe_real` (`1e6 eps`, `1e3 feps`)" — accurate; note `im_max` is
   a maximum, so "everywhere" means all entries within the scalar tolerance;
   also the NaN caveat above.
3. Lines 15-19 `into_complex`/`into_real` claim for complex input — same type
   problem as fmp; not callable for complex-input results.
4. Lines 21-25 defective example — accurate (`matfun/funm.rs:39-43`;
   `func_f64/funm.rs:98-113`); SciPy's `_funm_loops` skips the same division and
   its `err` heuristic does not turn this into an error.
5. Line 26 "`(f(a) - a) @ (f(a) - a)` is the caller's check" — misleading for
   general `f`; only a special class of functions (where `f(a) ≈ a`) makes it a
   residual. Recommend a general accuracy note instead (see above).
6. Lines 29-30 "input consumed as scratch" — false.
7. Line 36 closure example `f: Fn(&Complex<f64>) -> Complex<f64>` — correct
   for f64; with f32 it is `Complex<f32>`, stated at 36-37. No `'static`
   requirement; the closure may borrow locals (`Send + Sync` still required).
8. "SciPy's `funm`" (line 2) — accurate; the algorithm (Schur-Parlett) matches.

### `funm` test pins (source-read, not executed)

- `func_f64/funm.rs:24-53`: `sym(a-f64[..25])+10I`, `exp`, fingerprint
  `242475.25420343573` (SciPy 1.18.1 reference), `x^2 = A@A`.
- `:54-115`: SciPy docstring `[[1,3],[1,4]]` `x^2` exact entries and fp
  `-8.786057030122084`; triangular `[[1,3],[0,4]]` `exp`; defective
  `[[1,1],[0,1]]` `exp` → superdiagonal ≈ 0 (documented wrong value).
- `:116-150`: `sin(J)` = `sinh(1)J`, `cos(J)` = `cosh(1)I`, both `Real`.
- `:151-172`: triangular shortcut.
- `:173-223`: layout parity; batch promotion with `sqrt(diag(1,2))` +
  `sqrt(diag(-4,9))`; non-symmetric slice preserved.
- `:224-242`: view/view_mut parity (not truly owned). `:243-258`: zero-size
  incl. `[2,0,0]` empty batch. `:259-272`: non-square/rank errors. `:273-314`:
  conversions incl. `(1+i)J` → `Complex`, `exp(J)` → `Real`.
- `func_c64/funm.rs:13-209`: complex input always `Complex`; docstring; batch;
  layout; owned view; zero-size; non-square/rank; conversions.

---

## MatrixFunctionResult

> **Snapshot note:** this section analyses the enum and doc text **at 02:53:51**
> (`traits_def.rs` lines 1408-1468). At 02:55:46 the writer rewrote the doc
> (now `traits_def.rs:1408-1464`; enum `:1467-1476`; methods `:1488`/`:1507`);
> see `## Late-breaking update` for what was fixed and the one rule still
> missing. The code behaviour and the type-availability analysis below are
> unchanged.

### Definition and generated surface

- Defined in `rstsr-linalg-traits/src/traits_def.rs:1408-1468`, exported through
  `rstsr_linalg_traits::prelude::rstsr_structs` (`prelude.rs:32-37`) and the
  facade `rstsr::prelude::linalg` (`rstsr/src/prelude.rs:172-177`);
  tests use `rt::linalg::MatrixFunctionResult`.
- Attributes and variants (`traits_def.rs:1427-1434`):

  ```rust
  #[non_exhaustive]
  #[derive(Debug, Clone, PartialEq)]
  pub enum MatrixFunctionResult<R, C> {
      /// The real-valued result of the real branch.
      Real(R),
      /// The complex-valued result of the complex branch.
      Complex(C),
  }
  ```

  - `#[non_exhaustive]`: external `match` needs a wildcard; the checked-in tests
    use `_ => panic!("non-exhaustive")` (e.g. `func_f64/sqrtm.rs:17-25`).
  - Derives only `Debug`, `Clone`, `PartialEq` (no `Copy`, `Eq`, `Default`,
    `Hash`, `PartialOrd`, `Serialize`). `R`/`C` must themselves implement the
    trait for the derive to apply (tensors do).
  - The enum itself places no bounds on `R`, `C`; only the two conversion
    methods are constrained (below).
  - No `From` impl, no `map`, no `is_real`/`as_real` helper, no type alias for
    the function result. The only additional impl is the conversion block at
    `traits_def.rs:1436-1468`.
- The four families' `type Out` always instantiates the enum as
  `MatrixFunctionResult<Tensor<T, DeviceBLAS, D>, Tensor<Complex<T::Real>, DeviceBLAS, D>>`
  (`blas_impl/sqrtm.rs:71`, `logm.rs:70`, `fractional_matrix_power.rs:101`,
  `funm.rs:80`):
  - real input `T = f32/f64` → `MatrixFunctionResult<Tensor<f32/64>, Tensor<Complex<f32/64>>>`;
  - complex input `T = Complex<f32/64>` → `T::Real = f32/f64` and both payload
    types are `Tensor<Complex<f32/64>, ...>`, i.e.
    `MatrixFunctionResult<Tensor<C>, Tensor<C>>`; only `Complex` is populated.

### Conversion methods (`into_complex`, `into_real`)

Impl signature (`traits_def.rs:1436-1441`):

```rust
impl<T, B, D> MatrixFunctionResult<Tensor<T, B, D>, Tensor<Complex<T>, B, D>>
where
    T: ComplexFloat<Real = T> + num::Float + num::Zero,
    B: DeviceAPI<T, Raw = Vec<T>>
        + DeviceAPI<Complex<T>, Raw = Vec<Complex<T>>>
        + DeviceCreationAnyAPI<Complex<T>>,
    D: DimAPI,
```

- `into_complex(self) -> Tensor<Complex<T>, B, D>` (`:1442-1455`):
  - `Real(x)` → allocates a fresh `Vec<Complex<T>>` with `(v, 0)`, moves it to
    the device via `device.outof_cpu_vec(data).rstsr_unwrap()`, and rebuilds a
    tensor with the **same layout** as `x`
    (`Tensor::new_f(storage, x.layout().clone().into_dim().rstsr_unwrap()).rstsr_unwrap()`,
    `:1447-1451`). The real buffer is not reused/aliased.
  - `Complex(z)` → returns `z` unchanged (`:1453`); no copy, same storage.
  - It returns a tensor, not a `Result`; internal `rstsr_unwrap` calls would
    panic only if the allocation/conversion or layout validation failed, which
    is not expected for results produced by the four functions.
- `into_real(self) -> Result<Tensor<T, B, D>>` (`:1456-1467`):
  - `Real(x)` → `Ok(x)` (passes through, same storage);
  - `Complex(_)` → `rstsr_invalid!("the matrix function is complex for this
    input; no real form exists")` (`:1464`), i.e. `Err(Error::InvalidValue)`,
    **not** a panic. Per S0.7 the formatted body embeds the message twice.
  - The doc says "dropping the imaginary part would change the value"
    (`:1457-1459`).
- Tests: f64 conversion blocks call `into_real`/`into_complex` on real-input
  results and assert the `Complex` arm's `into_real().is_err()`
  (`func_f64/sqrtm.rs:391-407`, `logm.rs:287-305`,
  `fractional_matrix_power.rs:271-291`, `funm.rs:273-314`). c64 tests never
  call either method; they match the `Complex` arm directly
  (`func_c64/sqrtm.rs:216-228`, `logm.rs:201-212`,
  `fractional_matrix_power.rs:195-207`, `funm.rs:197-209`).

### Availability is only for real scalar `T` (doc/code inconsistency)

The impl's `T` is required to be `ComplexFloat<Real = T> + num::Float +
num::Zero`. For real `T = f32/f64`, `Complex<T::Real> = Complex<T>` and the
impl applies. For a **complex input** the result type is
`MatrixFunctionResult<Tensor<Complex<f64>>, Tensor<Complex<f64>>>`:

- Matching the impl's first payload `Tensor<T, ...>` forces
  `T = Complex<f64>`;
- Matching the impl's second payload `Tensor<Complex<T>, ...>` would then force
  `Tensor<Complex<Complex<f64>>>`, which is not the actual
  `Tensor<Complex<f64>>`; and no choice of `T = f64` can produce a first
  payload `Tensor<Complex<f64>>`.

Therefore `into_complex` and `into_real` do **not** exist for complex-input
results. This contradicts:

- `rstsr-linalg-traits/src/traits_def.rs:1423-1426`: "convert with
  `into_complex` (always valid...) and `into_real` (an error for the `Complex`
  arm)";
- `rstsr-linalg-traits/src/blas_impl/fractional_matrix_power.rs:20-21`:
  "A complex input also returns the enum, with the `Real` arm unreachable
  (`into_complex()` hands out the tensor)";
- `rstsr-linalg-traits/src/blas_impl/funm.rs:18-19`: the same sentence;
- `rstsr-linalg-traits/src/blas_impl/sqrtm.rs:12-15`, `logm.rs:14-17`:
  "convert with `into_complex` (always valid) / `into_real` (...)" without
  restricting to real inputs;
- the c64 test comment "the complex arm converts into itself; into_real fails"
  (`func_c64/sqrtm.rs:220`) — for complex results `into_real` would be a
  compile error, not an `Err`; the next line of that test correctly matches the
  variant directly (`:221-226`).

This is derived from the impl bounds, not from a compile probe (no build was
run). A compile probe with
`let _ = rt::linalg::sqrtm(&a_c64).into_complex();` would settle it; a `cargo
check`-free way is to note that the impl block is the only method source and
that `num::Float` is not implemented for `Complex`.

What complex-input callers must do: match `MatrixFunctionResult::Complex(z)`
(the checked-in c64 tests do this). If the writer wants the docs' promise to
be true, the API needs a separate impl block for
`MatrixFunctionResult<Tensor<C>, Tensor<C>>`; that is a code change, not a doc
change, and is out of scope for the doc campaign unless the maintainer decides
otherwise.

### Enum doc claims: what is supported and what needs rewording

The doc block is `traits_def.rs:1408-1426`. Line-by-line:

1. "Matrix function result: real or complex by the spectrum of the input."
   - Not accurate as a general statement. The arm can depend on more than the
     spectrum:
     - `funm` depends on the **function values**: `funm(J, exp)` → `Real`,
       `funm(J, x ↦ (1+i)x)` → `Complex`; the spectrum is identical
       (`func_f64/funm.rs:287-313`).
     - `fmp` on the singular fallback depends on the computed imaginary part
       (`maybe_real`), not only on the input spectrum; `sqrtm(J)` → `Real`
       while `fmp(J, 0.5)` → `Complex` despite the same spectrum (family rules)
       (`func_f64/fractional_matrix_power.rs:88-100`).
     - For `logm`, a real input with a 2×2 block is evaluated through the
       complex kernel, but the arm is decided by `maybe_real`.
   - Safer: "real or complex by the family's rule, which for real inputs
     depends on the spectrum and (for `funm`, and the singular fallback of
     `fractional_matrix_power`) on the computed imaginary part; the rule
     follows SciPy's data-dependent return dtype, not an always-complex `eig`
     convention."
2. "the real branch runs whenever the real Schur form admits a real value (no
   negative real eigenvalue for `sqrtm`; no negative real eigenvalue and no 2x2
   block for `logm` and `fractional_matrix_power`; an everywhere-negligible
   imaginary part for `funm`), and the complex branch otherwise".
   - `sqrtm`: accurate (kernel and arm coincide; no negative real eigenvalue
     keeps the real recursion; singular nilpotent still `Real`).
   - `logm`: "no negative real eigenvalue and no 2x2 block" is the condition
     for the **real kernel**, not for the arm. A 2×2 block (or any real form)
     with no negative real eigenvalue is computed by the complex kernel and
     returned as `Real` when `maybe_real` accepts the imaginary part
     (`ref_impl_blas.rs:1027-1035`; `func_f64/logm.rs:64-92`). The correct arm
     statement: "`Real` if the real kernel applies; otherwise `Real` iff the
     imaginary part of the complex-kernel result is negligible under
     `_maybe_real`'s tolerance, else `Complex`."
   - `fractional_matrix_power`: same issue plus integer `p`: integer `p` always
     preserves the real dtype; fractional non-singular follows `keep_real`
     (no 2×2, no negative real eigenvalue); singular fractional `p > 0` uses
     the `funm` fallback and returns `Real` iff `maybe_real`;
     `J` with `p = 0.5` is non-singular and returns `Complex` (pinned).
   - `funm`: accurate ("everywhere-negligible imaginary part" = `im_max <= tol`);
     note `im_max` is a max, so all entries satisfy the bound; NaN imaginary
     entries are ignored by the `max` fold (see Open questions).
3. "A complex input has no real alternative: it also returns the enum, with the
   `Real` arm unreachable." — accurate for all four
   (`funm`: `:1113-1134`; `fmp`: `:1213-1227`, `:1258`; `sqrtm`/`logm`: always
   complex kernel). For complex inputs the two payload types coincide.
4. "The variant is decided for the whole stack: a batch where one slice needs
   the complex branch gives `Complex` for every slice." — accurate for the
   shared fractional/stack promoter (`ref_impl_blas.rs:1347-1366`; test
   `func_f64/sqrtm.rs:236-266`, `logm.rs:157-190`, `funm.rs:184-223`,
   `fractional_matrix_power.rs:150-192`), with one exception: integer
   `fractional_matrix_power` does not go through the promoter and keeps the
   input dtype (`blas_impl/fractional_matrix_power.rs:71-79`). There is no
   per-slice fallback to `Real` after promotion; real-arm slices are embedded
   with `im = 0` (`:1356-1362`).
5. "Destructure the variants directly, or convert with
   `into_complex` (always valid; the `Real` arm becomes `re = x, im = 0`) and
   `into_real` (an error for the `Complex` arm)." — the mechanics are accurate
   *for results whose `T` is real*; see the availability issue above. Also
   "always valid" should not be read as "available on every
   `MatrixFunctionResult` instance": there is no method for complex-input
   results.

### Wording that the code supports (suggested for the enum and callers)

- "For a real input the four functions return `Real` or `Complex` following
  the family's rule; for a complex input they return `Complex` for every
  slice (`Real` is unreachable). The whole stack is promoted to `Complex` as
  soon as one slice produces the complex arm, except the integer `p` path of
  `fractional_matrix_power`, which preserves the input dtype."
- "Destructure the variants directly. On results from a real input you may
  call `into_complex` (always succeeds; the `Real` arm is embedded in a fresh
  complex tensor with `im = 0`, same layout) and `into_real` (`Err` for the
  `Complex` arm). For a complex input the result is
  `MatrixFunctionResult<C, C>` with only the `Complex` arm populated and the
  two conversion methods are not available; match the `Complex` arm directly."
- Avoid "by the spectrum" and the unqualified "no 2x2 block" rule; state the
  verified arm rules from the family sections.

---

## Cross-family summary

### Checklist mapping (original prompt questions 1-9)

| Question | Where answered |
| --- | --- |
| 1. Call forms / overloads | S0.3; each family's "Call form" subsection; `## MatrixFunctionResult` |
| 2. Ownership | S0.5; each family's "Ownership" subsection |
| 3. Shape / stack / zero-size | S0.4; each family's "Shape, order, batch, zero-size" |
| 4. Branch rule and returned arm | each family's "Branch and arm rule"; S0.6; enum section |
| 5. Failures / errors | S0.7; each family's "Failures"; error summary below |
| 6. `fractional_matrix_power` specifics (`p`, integer path, singular, NaN/inf) | `## fractional_matrix_power` |
| 7. `MatrixFunctionResult` | `## MatrixFunctionResult` |
| 8. SciPy counterparts | each family's "and SciPy" table; API correction table below |
| 9. Surprises / bugs / doc contradictions | each family's "Module-doc statements"; "Maintainer attention" below; Open questions |

### Surface at a glance

| Family | Free function call | Trait receiver | Second argument | `type Out` | Current docs |
| --- | --- | --- | --- | --- | --- |
| `sqrtm` | `sqrtm(a)`, `sqrtm_f(a)` | `SqrtmAPI<DeviceBLAS> for Tr` | — | `MFR<Tensor<T>, Tensor<Complex<T::Real>>>` | table rows `[]` (`traits_def.rs:69,124,175`) |
| `logm` | `logm(a)`, `logm_f(a)` | `LogmAPI<DeviceBLAS> for Tr` | — | same | `[]` (`:52,107,158`) |
| `fractional_matrix_power` | `fractional_matrix_power((a, p))`, `_f` | `FractionalMatrixPowerAPI<DeviceBLAS> for (Tr, T::Real)` | `p: T::Real` (real) | same | `[]` (`:48,103,154`) |
| `funm` | `funm((a, f))`, `funm_f((a, f))` | `FunmAPI<DeviceBLAS> for (Tr, Func)` | `f: Fn(&Complex<T::Real>) -> Complex<T::Real> + Send + Sync` | same | `[]` (`:49,104,155`) |

All four accept `&TensorAny<R,T,DeviceBLAS,D>`, `TensorView`, owned
`Tensor`, and `TensorMut`; all four leave the input data unchanged and return
fresh outputs. Docs source files for all four are absent from
`rstsr-linalg-traits/src/docs/` (27 files present, none matfun).

### Ownership: claim vs code vs tests

| Family | Module-doc claim | Code (all forms) | Tests that actually exercise owned/mut by value |
| --- | --- | --- | --- |
| `sqrtm` | "input is consumed as scratch on the Schur path" (`sqrtm.rs:25-26`) | read-only; GEES gets a copy; fresh output | none (f64 "owned" test passes `.view()`; c64 passes `.view()` and checks snapshot) |
| `logm` | same (`logm.rs:24-25`) | same | none |
| `fractional_matrix_power` | "consumed as scratch on the Schur path" (`fractional_matrix_power.rs:30`) | same; integer path also passes `.view()` to `matrix_power` | none |
| `funm` | same (`funm.rs:29-30`) | same | none |

The only mutable input in the checked-in tests is a `.view_mut()` compared
against `.view()` for value parity (`func_f64/sqrtm.rs:346-360`,
`logm.rs:244-255`, `fractional_matrix_power.rs:218-230`, `funm.rs:229-241`),
not an owned `Tensor` and not an assertion that the input is untouched after
mut; the c64 tests do assert `a.raw() == before` but still pass `a.view()`.
The impl comments `// the owned row never mutates a` are consistent with the
code but contradict the module docs.

### Returned-arm rules (real input; complex input is always `Complex`)

| Family | Real input → `Real` iff | Notes |
| --- | --- | --- |
| `sqrtm` | no eigenvalue with `im == 0 && re < 0` | real recursion handles 2×2 complex pairs; negative real eigenvalue → `Complex`; shortcut standardized block + neg real eigenvalue complexifies with rsf2csf rotations; singular nilpotent can give `Real` with `inf` entries; batch promotes if any slice `Complex` |
| `logm` | real kernel (no 2×2 block, no negative real eigenvalue) **or** complex kernel with `im_max ≤ tol` (`maybe_real`) | 2×2 block with no negative real eigenvalue (e.g. `J`, quasi-triangular `a3`) → `Real`; negative real eigenvalue → `Complex`; singular → error before the arm |
| `fractional_matrix_power` | integer `p`: always (real input, real output); fractional non-singular: no 2×2 block and no negative real eigenvalue; fractional singular `p > 0`: `maybe_real` of the `funm` fallback | `J` p=0.5 non-singular → `Complex`; singular `diag(1,0,2)` p=0.5 → `Real`; singular `p<0` → error; complex input → `Complex` |
| `funm` | `im_max ≤ tol` (`maybe_real`) | no spectrum rule; closure values decide; `sin(J)`, `cos(J)`, `exp(J)`, `(1+i)J` pins; batch promotes |


`tol` = `eps * 1e6` (f64, 2.220446049250313e-10) or `feps * 1e3` (f32,
1.1920929e-4), computed as `max |im| ≤ tol` (`matfun/funm.rs:52-58`; tests
`:142-147`). SciPy's `_maybe_real` uses the same thresholds keyed on the output
dtype (`_matfuncs.py:33`, `:64-96`; `'F'`/`'f'` → `feps*1e3`, `'D'`/`'d'` →
`eps*1e6`), so the tolerance choice agrees.

### Shape, zero-size, and batch summary

| Aspect | sqrtm / logm / funm | fmp fractional | fmp integer |
| --- | --- | --- | --- |
| rank < 2 | `InvalidLayout` `"linalg: expected at least 2 dimensions, got {ndim}"` (`stack.rs:21`) | same | same (via `matrix_power`) |
| non-square | `"<name>: matrix a must be square, got {m}x{n}"` (`ref_impl_blas.rs:1294-1303`) | `"fractional_matrix_power: matrix a must be square, ..."` | `"matrix_power: the matrix must be square, ..."` (`matrix_power.rs:88-95`) |
| empty `[0,0]` / empty batch / `[2,0,0]` (row-major) | empty output; arm by input dtype; no driver | same (stack early return `:1306-1318`) | follows `matrix_power`: identity for `p=0`; empty batch / 0×0 slices stay empty (`matrix_power.rs:100-114`; `inv` still runs on 0×0) |
| batch arm | per-slice, any `Complex` → whole batch `Complex` | same | input dtype for all slices |
| output layout | fresh, shape preserved, contiguous in device default order (S0.4) | fresh, shape preserved | fresh, shape preserved |

Empty shapes are row-major examples; under `ColMajor` the matrix axes are the
first two, so `[2,0,0]` is a 2×0 matrix and is rejected as non-square. Docs
should say "shape is interpreted according to the device order; see
`order_semantics`" rather than hard-coding `[2,0,0]`.

### Error summary

| Error | Raised by | Message source |
| --- | --- | --- |
| rank < 2 `InvalidLayout` | all four (and integer fmp) | `stack.rs:21` |
| non-square `InvalidLayout` | all four; different label for integer fmp | `ref_impl_blas.rs:1294-1303`; `matrix_power.rs:88-95` |
| singular `logm` `InvalidValue` | `logm` only | `ref_impl_blas.rs:1017-1019` (complex form), `:1038-1040` (real form): `"logm: the matrix is singular; no logarithm exists"` |
| singular negative `p` fractional `InvalidValue` | `fmp` fractional | `ref_impl_blas.rs:1245-1246`: `"fractional_matrix_power: the matrix is singular and the power is negative; no value exists"` |
| non-finite integer `p` `InvalidValue` | `fmp` integer dispatch (`±inf`, `|p|` beyond `isize`) | `blas_impl/fractional_matrix_power.rs:63-67`: `"fractional_matrix_power: the power is not a finite integer"` |
| non-finite fractional `p` (NaN) `InvalidValue` | `fmp` fractional conversion | `ref_impl_blas.rs:1203-1206`, `:1250-1253`: `"fractional_matrix_power: the power is not finite"` |
| `into_real` on `Complex` arm `InvalidValue` | enum | `traits_def.rs:1464`: `"the matrix function is complex for this input; no real form exists"` |
| LAPACK failures | GEES/GESDD/GETRF/GETRI/TRSM/GESV/TRSYL/GEMM | `util_error.rs:15-33` with routine labels (`Lapack GEES`, `Lapack GESDD`, `Lapack GETRF`, `Lapack TRSYL` for `info<0`; TRSYL `info>0` is returned raw and ignored by `sqrtm`) |
| allocation sentinels `MemoryError` | all | `util_error.rs:15-33` |
| singular negative `p` integer `fmp` | `matrix_power` → `inv` → GETRF | `"Lapack GETRF (info = k)"` (`getrf.rs:62,74`) |

`sqrtm` has no domain error of its own (singular is not an error;
`sqrtm_triu`'s `InvalidValue` is not reachable from the public entry). `funm`
has no domain error of its own (the closure can panic; panics are not converted
to `Error`). None of the four validate finite matrix entries.

### SciPy counterparts: prompt premises vs pinned references

The original prompt's SciPy premises reflect older releases. For the pinned
`main` (`dcd143708c`) and `v1.18.1`:

| Prompt premise | Pinned reality | Citation |
| --- | --- | --- |
| `sqrtm` returns `(res, errest)` | pinned main `sqrtm(A)` returns a **single ndarray**; `disp` and `blocksize` were removed in SciPy 1.18.0. Historical: `v1.17.1` had `sqrtm(A, disp=_NoValue, blocksize=_NoValue)` and `disp=False` returned `(res, arg2)`; `logm`'s `disp=False` returned `(F, errest)`; `funm`'s `disp=False` returned `(F, err)` | `_matfuncs.py:337-440`; `doc/source/release/1.18.0-notes.rst:293-294`; `v1.17.1:scipy/linalg/_matfuncs.py:415`, `:560-562`, `:150`, `:229-231`, `:808`, `:897-899` |
| `funm` takes `args` | pinned main and `v1.17.1` have `funm(A, func, disp=True)`; no `args` parameter. `func` must be **vectorized** and is applied to the diagonal array; `v1.18.1`-era RSTSR tests do not rely on `args` | `_matfuncs.py:696`, `:710`, `:764`; `v1.17.1:scipy/linalg/_matfuncs.py:808` |
| `fractional_matrix_power` takes `atol` | no `atol` in pinned main; integer path uses `np.linalg.matrix_power`; fractional path uses an SVD condition estimate; no `atol` in the older versions checked | `_matfuncs.py:104-148`; `_matfuncs_inv_ssq.py:670-718` |
| SciPy has a sparse `sqrtm`/`logm`/`funm`/`fmp` | `scipy/sparse/linalg/_matfuncs.py` exports only `expm`, `inv`, `matrix_power`; no sparse counterpart for these four | `~/Git-Others/scipy/scipy/sparse/linalg/_matfuncs.py:11` |
| SciPy's sqrtm real-Schur handling | `v1.18.1` (the pinned test reference) returns a wrong value on the standardized-2×2-block + negative-eigenvalue shortcut case; pinned `main` fixed it in `fb0a4b1e3d` (`test_real_schur_input`, `test_sylvester_scale`). The RSTSR test comment names "SciPy 1.18.1" accurately, but a doc that just says "SciPy" is wrong for main | `_matfuncs.py:337-440`; `tests/test_matfuncs.py:605-638`; C `scipy/linalg/src/batched_linalg/_matfuncs_sqrtm.c:804-812`, `:896-904`, `:967-978`, `:1042-1053` |
| SciPy's logm/fmp TRSYL scaling | Python `_sqrtm_triu` used by `logm`/`fmp` still multiplies by `scale` in pinned main; `v1.18.1` C `sqrtm` did too; main C `sqrtm` divides. RSTSR matches pinned SciPy for logm/fmp, diverges for sqrtm | `_matfuncs_sqrtm.py:104-105`; C files above; `_solvers.py:130-133`, `:246-249`; `dtrsyl.f:38-46`, `:135-139` |

Other SciPy differences to mention in each family's docs (not necessarily all):

- SciPy returns plain ndarrays; RSTSR returns `MatrixFunctionResult`. The data
  dependence for real/complex output is the same idea as SciPy's
  real/complex return dtype, but RSTSR encodes it in the type.
- SciPy `sqrtm` accepts 0-D/1-D single-element input and special-cases `(1,1)`
  via `np.emath.sqrt`; RSTSR requires rank ≥ 2 and handles 1×1 generically.
- SciPy `sqrtm` warns `LinAlgWarning` on singular/ill-conditioned matrices;
  RSTSR is silent.
- SciPy `logm` replaces exact/near-zero diagonals with `1e-20` and warns
  (`LogmExactlySingularWarning`, `LogmNearlySingularWarning`); RSTSR returns
  `InvalidValue`. SciPy `logm` also computes an `errest` and may warn
  `RuntimeWarning`; RSTSR has no estimate.
- SciPy `funm` prints an accuracy message when `disp` is true and `err` is
  large; RSTSR has no `disp`, no `err`, no `minden`.
- SciPy `fmp` returns NaN (input dtype) for singular `p<0`; integer singular
  negative `p` raises `LinAlgError`; RSTSR errors in both cases (different
  messages). SciPy catches any `np.linalg.LinAlgError` in the remainder and
  falls back; RSTSR only falls back when `s_min == 0`/Schur-singular.
- SciPy is more permissive about inputs: F-contiguous, batched, non-native
  dtype handling via `_apply_over_batch`/`_ensure_dtype_cdsz`; RSTSR's stack
  semantics and `DeviceBLAS` axis ordering are the project-specific part.

### Doc recommendations (minimum accurate content)

For each family's user-facing doc (generated via the `traits_def.rs` tables):

1. **Call forms and argument positions**: show `sqrtm(a)`, `logm(a)`,
   `fractional_matrix_power((a, p))`, `funm((a, f))`; state the four input
   forms (read-only ref/view, mutable view, owned) and that the result is
   fresh. For `fmp` state `p: T::Real` (real scalar, `f32` for `f32`); for
   `funm` state the scalar complex closure type and `Fn + Send + Sync`, and
   that it is **not** vectorized.
2. **Shape/stack**: rank ≥ 2, square matrix slice, matrix axes per device order
   (`order_semantics`), batch independent, zero-size empty output, error
   variants.
3. **Arm rule**: paraphrase the verified table in this report, including the
   complex-input always-`Complex` rule and batch promotion. For `logm`/`fmp`
   distinguish kernel branch from returned arm; for `fmp` separate integer vs
   fractional and non-singular vs singular fallback; for `funm` state
   `maybe_real` and the defective-matrix caveat.
4. **Failures**: list the actual `InvalidLayout`/`InvalidValue` conditions and
   that LAPACK errors propagate; mention `sqrtm` singular behavior (not an
   error; `inf` may appear); mention `logm`/`fmp` singular errors; mention
   non-finite inputs are not validated and accuracy is silent. Point at the
   `_f` form; note the panic anchor panics on `Err`.
5. **SciPy differences**: phrase carefully with the pinned version; do not
   promise errest/args/atol; mention singular/NaN/warning differences where
   useful; mention that `funm` is scalar in RSTSR vs vectorized in SciPy.
6. **`MatrixFunctionResult`**: correct the "by spectrum", the arm rules, and
   the `into_*` availability; or restrict the conversion promise to real
   inputs and document the complex-input direct match. Fix the module-doc
   claims accordingly.

### "Do not state" list (claims contradicted by the source or pinned SciPy)

- "The input is consumed as scratch / modified on the Schur path" — false
  for all four families and all four input forms (S0.5).
- "`fractional_matrix_power(&a, 2.5)`" — wrong arity; it is a tuple call.
- "With an `f32` input the scalar must be `2.5_f32`" — conflicts with the
  `matrix_rank` literal-inference docs and is unverified; probe before
  repeating.
- "`into_complex()` works / is always valid on every result" — not available
  for complex-input results.
- "`logm`/`fmp` return `Complex` whenever the Schur form has a 2×2 block" —
  `logm` can return `Real` via `maybe_real`; `fmp`'s singular fallback can
  return `Real` too (non-singular fractional `fmp` does return `Complex`).
- "`sqrtm` raises an error on a singular matrix" or "returns `inf` on all
  singular matrices" — it is not an error; `diag(1,0,0)` returns itself, the
  nilpotent block sets `(0,1)` to `inf`; other singular cases may differ.
- "`sqrtm` raises the diagonal entries to `inf`" — the off-diagonal (0,1)
  entry is set.
- "`logm` on a singular matrix replaces the diagonal with `1e-20`" — that is
  SciPy, not RSTSR; RSTSR returns `InvalidValue`.
- "`sqrtm` returns `(res, errest)`", "`funm` takes `args`", "`fmp` takes
  `atol`" — not in pinned SciPy main or `v1.18.1`.
- "SciPy `sqrtm` uses the corrected TRSYL scaling" — pinned main C `sqrtm`
  yes (`fb0a4b1e3d`), but `v1.18.1` no, and SciPy's Python `_sqrtm_triu`
  (used by `logm`/`fmp`) still has the multiply bug. Name the version.
- "Output may come out column-major from the triangular shortcut" — the final
  output tensor is a fresh device-order allocation (S0.4); the column-major
  buffers are intermediate. No checked-in test asserts the flags, so probe
  before promising contiguous flags in docs.
- "`sqrtm: failed to find the matrix square root` is a documented `sqrtm`
  error" — `sqrtm_triu` is not called by the public entry.
- "`funm` estimates/warns on accuracy" — no `minden`/`err`/warning.
- "`funm`'s `(f(a) - a)^2` check is a general residual" — only meaningful for
  a special class of functions.
- "Non-finite inputs produce an error" — no validation; some paths can
  non-terminate (`logm`/`fmp` inverse scaling with `inf`).
- "`p = ±inf` reports 'the power is not finite'" — `±inf` takes the integer
  dispatch and reports "not a finite integer"; `NaN` reports "not finite".

### Maintainer attention list (code/test/doc issues surfaced by this scout)

1. **TRSYL `scale` direction** in `matfun/sqrtm.rs:143`, `:192` (and
   `sqrtm_triu.rs:96`): should divide by `scale` per LAPACK; silent
   wrong-result when TRSYL returns `scale < 1`. SciPy main fixed C `sqrtm`
   (`fb0a4b1e3d`); SciPy Python helper still matches the bug.
2. **Module docs' ownership claims** (all four `blas_impl/*.rs`) and the
   `sqrtm` test comment `func_f64/sqrtm.rs:341`; impl comments say the
   opposite. Update docs (and the test comment/name if desired).
3. **`into_complex`/`into_real` availability** for complex-input results:
   docs promise a method that the impl bounds exclude; either fix the impl
   (separate block for `MatrixFunctionResult<Tensor<C>, Tensor<C>>`) or scope
   the docs to real inputs. The c64 comment "into_real fails" is inaccurate.
4. **`MatrixFunctionResult` doc**: "by the spectrum", the "no 2x2 block" arm
   rule, and batch-promotion exception for integer `fmp`.
5. **`fmp` module doc**: wrong two-argument call; suspect f32-literal claim;
   singular sentence scope; inconsistent branch wording.
6. **`sqrtm` module doc**: diagonal-vs-off-diagonal `inf`; 1.18.1-vs-main
   version naming for the real-Schur bug; stale `_sqrtm` name.
7. **`logm` module doc**: singular wording (zero 1×1 block vs zero diagonal);
   arm-vs-kernel nuance for 2×2 blocks.
8. **`funm` module doc**: "converts by rsf2csf" only when 2×2; residual check
   wording; `into_*` scope.
9. **`fmp` fallback conditions**: RSTSR falls back only for `s_min == 0` or
   Schur-singular; SciPy catches any `LinAlgError`; error text "the remainder
   path failed or the matrix is singular" is imprecise.
10. **Dead/redundant code**: `SchurPrepF::{strictly_tri, shortcut}` are
    dead; `is_schur_form || is_upper_triangular` is redundant; `sqrtm_triu`
    and `real_schur_to_complex` are not reached by the public entries;
    `sqrtm_triu` carries an unreachable `InvalidValue`.
11. **`maybe_real` NaN behaviour**: `Float::max` ignores NaN, unlike
    SciPy's `allclose`; a NaN imaginary part can collapse to `Real`.
12. **Non-finite inputs**: no validation and potential non-termination in
    inverse scaling (S0.4, logm section).
13. **SciPy references in tests/module docs**: tests say "SciPy 1.18.1";
    pinned main differs for `sqrtm` TRSYL scale/real-Schur; docs should name
    the version they compare against.

---

## Open questions / uncertainties

1. **No runtime or compile probes were executed by this scout.** Everything
   above is source reading (plus the existing test sources). In particular the
   following are static conclusions that a probe should confirm:
   - that owned/mutable inputs are byte-identical after the call (S0.5);
   - that `fractional_matrix_power((&a_f32, 0.5))` infers `p: f32` and that the
     module doc's `2.5_f32` requirement is wrong;
   - that `into_complex`/`into_real` do not resolve on complex-input results
     (type analysis; no compile check);
   - the exact `Display` strings of the error/panic paths (derived from the
     macros in `rstsr-common/src/error.rs`, not observed);
   - the TRSYL `scale` bug (needs an input where `?TRSYL` returns `scale != 1`;
     no checked-in test covers it);
   - the NaN/non-finite fold and non-termination analyses (static traces).
2. **Exact output layout/flags** of the result tensors are not pinned by
   checked-in assertions, but the allocation path supports "fresh, contiguous
   in the device default order" for all four families (S0.4; `zeros_f` at
   `ref_impl_blas.rs:1349-1350` and `rstsr-core/src/tensor/creation.rs:2746-2750`;
   integer `fmp` via `overwritable_convert_with_order`). The shortcut's
   column-major buffers are intermediates copied into that allocation, not the
   returned layout. A probe should confirm `is_c_contig`/`is_f_contig` on a
   row-major and a column-major device before the docs promise the flags.
3. **`f32` is untested** for these four families. Bounds admit `f32` and
   `Complex<f32>`, and the `maybe_real` f32 tolerance is unit-tested in
   `matfun/funm.rs:142-147`, but no `func_f32` device tests exist. The
   `fmp` condition estimate is computed in `f32`, unlike SciPy's Python-float
   `p`; near-threshold floor/ceil choices could differ. Whether the capsule
   should claim f32 support or say "same dtype set as the conformance tests"
   is a policy question for the writer/maintainer.
4. **`fmp` fallback semantics** when the remainder fails for a numerically
   singular matrix (`s_min` nonzero but tiny, or `s_min == 0` with
   non-singular Schur rounding): RSTSR propagates errors except for
   `s_min == 0`/Schur-singular, whereas SciPy catches all `LinAlgError`.
   Which behaviour is intended (and whether to document the difference) is
   open; do not claim parity here.
5. **Non-finite matrix inputs**: no validation. Static trace says `logm`/`fmp`
   inverse scaling can loop forever for triangular inputs with `inf` entries
   (`inv_ssq.rs:113-120`, degree-selection loop `:171-205`); `sqrtm` may
   return `inf`/`NaN`; `fmp`'s SVD or the GEES calls may error, and `funm`'s GEES may
   error. SciPy shares the `s0` loop
   hazard. The docs should probably say "finite matrices are assumed" or
   "non-finite entries are not validated", but the exact user-facing promise
   is a policy decision.
6. **`NaN` and `maybe_real`**: Rust's `Float::max` ignores NaN, so a NaN
   imaginary part is not counted in `im_max`; SciPy's `allclose` is false on
   NaN. Which side should docs describe? Recommend describing the finite case
   and not promising anything for non-finite entries.
7. **`sqrtm`'s ignored TRSYL `info`**: the C `sqrtm` path uses `info` for the
   ill-conditioned warning; RSTSR's recursion returns the flag but the slice
   runners drop it (`ref_impl_blas.rs:971`, `:987`, `:992`). Is this intended
   (silent accuracy) or an unfinished port? If intended, document "no warning
   channel"; if not, a code change would be needed before docs claim parity.
8. **`fmp` NaN/Inf error paths**: `p = ±inf` and `|p|` beyond `isize` take the
   integer path and report "not a finite integer"; `p = NaN` takes the
   fractional path and reports "not finite" after the SVD/Schur work. The
   checked-in test only asserts `InvalidValue`, not the message. Confirm the
   messages if the docs quote them.
9. **`sqrtm` on singular inputs**: exact outputs of singular non-PSD matrices
   (e.g. `[[0,0],[1,0]]`, higher nilpotents) depend on GEES standardization
   and the `n == 3` guard; the docs should give only the checked examples
   (`diag(1,0,0)`, `[[0,1],[0,0]]`) and avoid a general claim beyond "not an
   error; may produce `inf`/non-finite entries".
10. **Dead code / unused helpers**: `sqrtm_triu`, `real_schur_to_complex`,
    `spectrum_of_real_quasi_triangular`, `strictly_tri`, `shortcut` are not
    used by the four entries (some are exported for tests/compat). Whether to
    remove or leave is a code decision; docs should not describe these as
    reachable paths or errors.
11. **SciPy version targeting for docs**: checked-in tests and many comments
    use "SciPy 1.18.1", while the pinned reference checkout is `main`
    (`dcd143708c`) which already contains the `sqrtm` real-Schur and TRSYL
    fixes. The docs writer should decide whether to mention SciPy behaviour at
    all, and if so name the version (or say "SciPy 1.18.1" explicitly for the
    cases where main has fixed it).
12. **`funm` accuracy statement**: the module doc's `(f(a) - a)^2` check is
    not a general residual; whether to replace it with "no error estimate;
    validate against a known identity or reference" is a prose decision.
    Also, `funm`'s closure being scalar (not vectorized) and `Fn` only (not
    `FnMut`) is a real API difference from SciPy that should be stated.
13. **`MatrixFunctionResult` `into_*` fix vs doc fix**: making the docs' old
    claim true requires adding a conversion impl for complex-input results
    (a code change); scoping the docs is the minimal doc-only path. The writer
    chose the doc path at 02:55 (see `## Late-breaking update`); the
    `blas_impl/*.rs` module headers still carry the old claim.
14. **Batch shape examples**: `[2,0,0]` is zero-size only under `RowMajor`;
    tests and docs examples should either state the order explicitly or use
    `[0,2,2]`/`[2,0,0]` with a note. The current module docs do not discuss
    zero-size shape examples in detail.
15. **`is_schur_form` shortcut and non-standardized blocks**: test comments
    say a non-standardized real-eigenvalue 2×2 block takes `?GEES`; the exact
    resulting Schur form and arm for all such blocks (including repeated
    eigenvalues) were not enumerated here. The docs should say "the shortcut
    accepts a Schur form (standardized real 2×2 blocks) or triangular input;
    other quasi-triangular inputs go through `?GEES`", not promise more.

---

## Pinned references and citation notes

- **RSTSR**: checkout `/home/a/rstsr_pack/rstsr`, branch
  `261217/docs-revamp`, HEAD `9b967262`, working tree snapshot
  `2026-12-19T02:53:51+08:00`. Cited `ref_impl_blas.rs` lines are the
  post-header snapshot (`27f6cdb5dbbd19b0`); subtract 9 for HEAD. Cited
  `traits_def.rs` lines are the 02:52:14 snapshot (`a7be9a92cf5630b8`);
  its sibling-family rows changed in place but our four rows and every cited
  line stayed put. Every other cited RSTSR file was unchanged from HEAD
  during the scout except the concurrently modified files listed in the
  preamble (not used as evidence).
- **SciPy**: `~/Git-Others/scipy`, `dcd143708cd1229024e659dad3e2f6449e9f20d9`
  (`main`, 2.0.0.dev0 line; `git log -1` date 2026-12-17); tag `v1.18.1` = commit `e4e854eaa8` (2026-08-21); historical
  comparisons use `git show v1.17.1:...` (tag `v1.17.1` exists in the same
  clone). Main-only fix commit: `fb0a4b1e3d` (PR #26867, 2026-12-03).
  SciPy release note for the 1.18.0 removals:
  `doc/source/release/1.18.0-notes.rst:293-294`.
- **netlib LAPACK**: `~/Git-Others/lapack/SRC/dtrsyl.f` (`:38-46`, `:135-139`
  for the `scale` contract). SciPy's `_solvers.py:130-133`, `:246-249` are the
  independent confirmation of the divide direction.
- **Test sources cited** (not run): under
  `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_f64/` and `func_c64/`
  (`{sqrtm,logm,fractional_matrix_power,funm}.rs`), symlinked into the CPU BLAS
  device test harnesses (e.g. `crates-device/rstsr-openblas/tests/tests_linalg_func.rs:1-9`).
  Fingerprint generation: `rstsr-blas-traits/src/blas_tests_impl/linalg_func/func_validation_f64.py`
  (matfun section from `:622`).
- **Untracked concurrent files** (`rstsr-linalg-traits/tests/tmp_l3b.rs`,
  `tests/doc_draft/*`): observed, not used as evidence. The writer's probe
  file already explores the same paths and error literals; if it confirms the
  static conclusions above (especially ownership and `into_*`), that is
  independent corroboration, not a substitute for a compile/run check.
