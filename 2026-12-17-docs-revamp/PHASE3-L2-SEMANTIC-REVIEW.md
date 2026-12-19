# Phase 3 group L2: independent semantic review

Reviewer: `phase3-l2-glm` (GLM-5.4). Read-only review of
`/home/a/rstsr_pack/rstsr` at base `0ae9b915` (HEAD of `261217/docs-revamp`)
plus the uncommitted L2 changes. No source edit, commit, fetch, cargo run or
GPU run was performed. The eight families and the eleven associated types were
reviewed in full, not by sampling. Review time: 2026-12-19 02:20 (+08:00).

## 1. Verdict

**Commit-ready after four bounded Medium wording fixes.** No Critical or Major
finding. The RSTSR-side contracts (call forms, ownership/scratch, shape/stack/
order, defaults, drivers, device availability, panics, tuple conversions) are
correct against source on every family, with one exception inside a type
docstring: the `SchurResult` sentence on where the eigenvalues sit is wrong for
the 2x2 blocks of a real form and contradicts `schur.md` (M1). The other three
Medium findings are a wrong statement about SciPy (`pinv.md`, M2), a wrong
statement about CuPy (`svd.md`, M3), and a conflated CUDA/HIP failure sentence
(`lstsq.md`, M4). Each is a one- or two-sentence fix; none changes an RSTSR
contract or an example.

## 2. What was read

- Policy: `api-doc-conventions` skill with `references/linalg-traits.md` and
  `references/overload-patterns.md`; `lapacke-translation` for the driver layer.
- Inputs: `PHASE3-L2-NOTES.md`; the scouts and doc-code reports were used for
  cross-checking, not as evidence: `L2-SCOUT-A.md` §10.6-10.7, `L2-SCOUT-B.md`
  §12.2-12.4, `L2-SCOUT-C.md` §8.6-8.7, §10.2, §13, `L2-SCOUT-D.md` §7.1, §8.5,
  `L2-DOCODE-D.md` §3.2-3.6 (compiled form matrix).
- Diff: `rstsr-linalg-traits/src/traits_def.rs` (docs column of the three
  `duplicate!` tables and the eleven type docstrings), `tests/doc_draft.rs`,
  `tests/tracking/doc_coverage.csv`, `tests/tracking/linalg_differences.md`
  (8 new entries, +151 lines, read in full); the 8 new `src/docs/*.md` and the
  8 new `tests/doc_draft/*.rs` (122 `doc_` tests).
- Source checked against: `blas_impl/{eig,eigvals,svd,svdvals,lstsq,
  matrix_rank,pinv,schur}.rs`, `faer_impl/{eig,eigvals,svd,svdvals,
  matrix_rank,pinv}.rs`, `ref_impl_blas.rs`, `stack.rs` (`lstsq_plan`,
  `LstsqPlan`), `prelude.rs`; `rstsr-blas-traits` `lapack_lstsq/gelsd.rs`,
  `lapack_svd/{gesvd,gesdd}.rs`; CUDA/HIP `linalg/func_impl/{eig,ref_impl_blas,
  matrix_rank}.rs`, `driver_impl/cusolver/eig/xgeev.rs`,
  `driver_impl/cusolver/svd/xgesvd.rs`, `linalg/info.rs`, `linalg/doc.md`
  §"The `lstsq` composite route" (`:565-624`), the CUDA test
  `nonfinite_a_default_and_checked_paths` (`:1124-1202`); faer 0.24.4
  `src/linalg/svd/mod.rs`.
- References: NumPy `48fecee545` (2.5.2) `numpy/linalg/_linalg.py`; SciPy
  `dcd143708c` `scipy/linalg/_basic.py` (`pinv`, `lstsq`), `_decomp.py`
  (`_make_eigvals`), `tests/test_decomp.py:205-226`; CuPy
  `cupy/linalg/_decomposition.py:465`; Array API 2025.12 stubs; all under
  `~/Git-Others`.

## 3. Findings

### Medium

**M1. `src/traits_def.rs:1348-1350` (`SchurResult` doc)** - wrong location of
the eigenvalues in a real Schur form; contradicts the family doc.

> "The eigenvalues are not returned separately: they sit on the diagonal of
> `t`, in the 1x1 blocks and in the 2x2 blocks of a real form."

Only a 1x1 block holds its eigenvalue on the diagonal. A standardized 2x2
block of the real form is `[[a, b], [c, a]]` with eigenvalues `a ± i·√(-b·c)`
(`b·c < 0`): the diagonal carries the real part `a` alone, so `diag(t)` is the
spectrum only for a complex form. `schur.md:8-10` states this correctly ("a 2x2
block of a real form holds a complex-conjugate pair whose values are not on the
diagonal of that block") and the writer's notes (U13) say the docs "no longer"
make the wrong claim, but the struct docstring, which `schur.md`'s Returns
delegates to, still does. The rotation example in `schur.md:86-103` prints
`t = [[0, -1], [1, 0]]` with eigenvalues `±i` and is itself a counterexample
to the sentence.

Fix (replace the last sentence of the `t` bullet): "The eigenvalues are not
returned separately: in a complex form they are the diagonal of `t`; in a real
form a 1x1 block holds its eigenvalue on the diagonal, and a 2x2 block
`[[a, b], [c, a]]` holds the conjugate pair `a ± i·√(-b·c)`, which is not read
off the diagonal."

**M2. `src/docs/pinv.md:210-212`** - false statement about SciPy's tolerance
parameters.

> "Tolerance spelling: NumPy, SciPy and the Array API take a relative tolerance
> on every backend. RSTSR splits it: the two scalars of `pinv((a, atol, rtol))`
> on every device, and the single-tolerance form only on `DeviceFaer`."

SciPy takes an absolute *and* a relative tolerance:
`scipy.linalg.pinv(a, *, atol=None, rtol=None, return_rank=False,
check_finite=True)` (`scipy/linalg/_basic.py:1517`, `:1538-1547`), with the
cutoff `atol + rtol * s` (`:1526-1531`, implemented at `:1634-1641`). That is
exactly RSTSR's three-argument form, so SciPy is the reference RSTSR's
`pinv((a, atol, rtol))` mirrors, not one that "takes a relative tolerance".
Only NumPy (`rcond`/`rtol`) and the Array API (`rtol`) are relative-only. The
differences registry (`linalg_differences.md:436-439`) quotes SciPy's signature
correctly; the page is the outlier. Runtime check (SciPy 1.18.1):
`pinv(eye(2), rtol=-1.0)` raises `ValueError: atol and rtol values must be
positive.`; `return_rank=True` on a 2-stack returns `array([1, 2])`.

Fix: "Tolerance spelling: NumPy and the Array API take a relative tolerance
only. SciPy takes `atol` and `rtol` keywords with the same `atol + rtol * s_max`
cutoff as RSTSR's `pinv((a, atol, rtol))`, which every device implements; the
single-tolerance `pinv((a, rtol))` form exists on `DeviceFaer` only."

**M3. `src/docs/svd.md:236-238`** - false statement about CuPy.

> "SciPy exposes `lapack_driver` with `'gesdd'` and `'gesvd'` on the CPU and
> CuPy offers the same choice."

`cupy.linalg.svd(a, full_matrices=True, compute_uv=True)`
(`cupy/linalg/_decomposition.py:465`) has no driver argument; internally it
dispatches to `gesvdj` or `gesvd` and never to `gesdd`.

Fix: "SciPy exposes `lapack_driver` with `'gesdd'` and `'gesvd'` on the CPU;
CuPy has no driver argument. RSTSR exposes the same two names through the
builder on the CPU BLAS devices, and only `"gesvd"` on CUDA/HIP."

**M4. `src/docs/lstsq.md:107-111`** - the CUDA/HIP failure sentence merges two
paths that differ in the poison record.

> "On CUDA/HIP a slice whose `GESVD` call fails, or whose returned singular
> values are non-finite, negative or increasing, is NaN-filled and recorded in
> the stream poison slot by default; the guarded case returns a `NaN` `x` with
> `rank = 0`."

These are different paths (`linalg/doc.md:603-611`; the test
`nonfinite_a_default_and_checked_paths`, `test_linalg_lstsq.rs:1173-1186`):

- GESVD reports `info != 0`: the slice is NaN-filled and a `LinalgPoison`
  entry is recorded by default.
- GESVD reports `info = 0` but returns an invalid `S`: the guard returns a
  `NaN` `x` with `rank = 0` and **records no poison entry**. The test asserts
  `poison == None` on exactly this path (measured on CUDA 13.4 for every 2x2
  case, `guard=8`).

As written, a caller who polls `poisoned`/`poisoned_f` to detect a bad slice is
told the guarded case leaves a record. The next paragraph ("the guarded case
returns a `NaN` `x` with `rank = 0`") does not withdraw the poison claim.

Fix: "On CUDA/HIP a slice whose `GESVD` call fails is NaN-filled and recorded
in the stream poison slot by default. A slice whose call succeeds but returns
non-finite, negative or increasing singular values is guarded instead: it
returns a `NaN` `x` with `rank = 0` and records no poison entry. With
`linalg_check_info`, both cases return `InvalidValue`, which this panic anchor
unwraps."

### Low

**L1. `src/docs/eig.md:317-318`, `src/docs/eigvals.md:246-247`** - "NumPy, the
Array API and SciPy 2.0 and later also return a complex spectrum for a real
input". SciPy's spectrum was always complex; 2.0.0 changed the *eigenvectors*
(`scipy/linalg/tests/test_decomp.py:205-212`: "*but* eigenvalues are still
complex-valued! This policy was changed in SciPy 2.0.0"). Fix: `eig.md`: "...
and SciPy also return a complex spectrum for a real input (SciPy always did;
since 2.0.0 its eigenvectors are complex as well), so RSTSR matches them.";
`eigvals.md`: drop "2.0 and later".

**L2. `src/traits_def.rs:373` (`Homogeneous`)** - the first line says "(BLAS
devices only)" while `:392-393` of the same docstring says "implemented by the
CPU BLAS devices and by CUDA/HIP". Fix: drop the parenthetical.

**L3. Reference signatures are not verbatim on two pages.** `schur.md:180` and
`linalg_differences.md:454-455` show `scipy.linalg.schur(a, output='real',
sort=None, overwrite_a=False, check_finite=True)`; the signature is
`schur(a, output='real', lwork=None, overwrite_a=False, sort=None,
check_finite=True)`. `lstsq.md:252` and `linalg_differences.md:398-399` show
`lapack_driver='gelsd'`; the parameter defaults to `None` (resolved to
`'gelsd'` through `lstsq.default_lapack_driver`). Every other page quotes
signatures verbatim (runtime check, SciPy 1.18.1). Fix: quote verbatim.

**L4. `tests/tracking/linalg_differences.md:328, :459`** - the registry cites
tests that do not exist: `doc_eig_sides_openblas` (real name
`doc_eig_side_forms_openblas`, `tests/doc_draft/eig.rs`) and
`doc_schur_refusals` (real name `doc_schur_refusals_openblas`). All other 18
cited test names exist. Fix: rename.

**L5. Overload labels do not match the presentation rule**
(`references/overload-patterns.md:22-23`). `doc_coverage.csv:48` labels
`schur` `overload=O0`, whose rule is "No overload section", but `schur.md:34`
has a `# Call forms` section (the L1 O0 pages `inv`, `det` have none).
`doc_coverage.csv:45` labels `matrix_rank` `overload=O1`, whose rule is "A
single `Overloads:` sub-bullet under the owning parameter", but
`matrix_rank.md:27` uses `# Call forms`. Fix: relabel `matrix_rank` to O2 (it
has two tuple forms), and either fold the three operand kinds of `schur` into
Parameters or relabel it. The content is right either way.

**L6. `src/docs/matrix_rank.md:163-165`** - "A non-finite singular value makes
the per-matrix maximum non-finite and the count collapses to `0`, unless the
driver reports a failure of its own." Source-derived and untested
(`L2-SCOUT-C.md` §8.6): CPU and Faer propagate NaN through `max_with_args_f`,
CUDA/HIP through the device max reduce. In practice the driver fails first
(NumPy raises `LinAlgError: SVD did not converge` on the same input, runtime
2.5.4), and on CUDA/HIP a failed GESVD leaves a poison record. Fix: "No finite
check is performed on the input. A non-finite input usually makes the driver
fail, as listed under Panics; should a non-finite singular value come back
instead, the comparison counts nothing and the rank is `0`."

**L7. `src/docs/lstsq.md:259-266`** - the differences list omits that SciPy
rejects a negative `cond` (`ValueError: Expected rcond >= 0.`, runtime SciPy
1.18.1), while RSTSR forwards a degenerate `rcond` to the vendor driver on the
CPU BLAS devices and clamps it on CUDA/HIP (`lstsq.md:230-232`). Fix: add half
a sentence to the cutoff bullet.

**L8. `tests/doc_draft/eig.rs:1268`, `tests/doc_draft/eigvals.rs:245`** - the
comments "owned input: consumed as scratch" contradict `eig.md:66-68`
("The current implementation copies it ... its buffer is not overwritten"),
which is the source-true statement (`to_dyn()` hands the driver a view of a
copy). No assertion depends on the comments. Fix (optional): "consumed
(copied); fresh outputs".

**L9. `src/docs/lstsq.md:241-243`** - "A slice with `M, N > 0` and `K = 0` still
runs the driver on CUDA/HIP." True, and equally true on the CPU BLAS devices:
`gelsd.rs:87` pads `nrhs` to one column ("DLALSD requires nrhs >= 1") and the
driver runs. The page is silent about the CPU. Fix: "... still runs the driver
on every implementing device (CPU `?GELSD` with `nrhs` padded to one column)."

**L10. `src/docs/eig.md:73`, `eigvals.md:61`** - "No result field aliases an
input, so treat every mutable input as destroyed": the two clauses are
unrelated (the input is destroyed because the driver overwrites it). Optional
wording fix: "The result never aliases an input; still, treat every mutable
input as destroyed."

### Not findings (checked, held)

- **Faer zero-size tolerance statement** (`traits_def.rs:633-635`, `:1792-1794`,
  `pinv.md:188-192`): correct as written, and correctly limited to *unbatched*
  inputs. Faer checks the tolerance device and its broadcastability against
  the batch before the zero-size return (`faer_impl/pinv.rs:96-107`,
  `faer_impl/matrix_rank.rs:50-60`; tested even for an empty input,
  `doc_draft/pinv.rs:694-702`). The step the zero-size return skips is the
  `into_broadcast_f` materialization, which is the only step that rejects a
  non-0-d tolerance for an unbatched input (`doc_draft/pinv.rs:710-716`,
  `doc_draft/matrix_rank.rs:530-537`). The CPU BLAS devices compare the shape
  with the batch up front (`doc_draft/matrix_rank.rs:566-572`), and so does
  CUDA/HIP (`func_impl/matrix_rank.rs:51-65`).
- Owned `eig`/`eigvals` input is copied, not overwritten (U10): `to_dyn()`
  passes a view of the copy on CPU BLAS and CUDA/HIP.
- Faer complex `vt = Vᵀ` (U3): faer 0.24.4 defines `A = U S V^H`
  (`src/linalg/svd/mod.rs:11`) and RSTSR reverses the axes of `V` without a
  conjugate; `svd.md:191-198`, `SVDResult` and the registry (`tag: bug`,
  `status: open`) agree.
- Homogeneous NaN form decided per slice while SciPy decides over the whole
  stack (`scipy/linalg/_decomp.py:55-58`): stated as a difference.
- GGEV both sides unit 2-norm; standard GEEV unit norm with the largest
  component real (LAPACK rule, scoped to CPU BLAS in the doc).
- CUDA/HIP refuses generalized and left/both `eig` with `UnImplemented` before
  any conversion, including for an empty input.
- CUDA/HIP `lstsq` clamp of `rcond <= 0` or `>= 1` to `eps` follows
  `dlalsd.f:236`; `rcond = NaN` is refused first.
- NumPy `matrix_rank` with an array `tol`/`rtol` expands the result shape
  (runtime: `eye(2)` with `tol` of shape `(2,)` returns shape `(2,)`); a 1-D
  input returns a Python `int`. Both as documented.
- SciPy `lstsq`: `NaN` residues for a tall rank-deficient slice, empty `(0,)`
  for `M <= N` (runtime); NumPy empty in both (runtime).
- SciPy `eig` homogeneous spectrum shape `(2, N)` (runtime).
- Compiled form inventory (DOCODE-D §3.2-3.6) matches every `# Call forms`
  list: `eig` 16 forms, `eigvals` 4, `svd` 4, `svdvals` 3, `lstsq` 4,
  `matrix_rank` 6 tolerance spellings, `pinv` bare + three-argument on OpenBLAS
  and all three forms on Faer, `schur` bare only.
- `EigResult` and `SchurResult` tuple conversions match the impls
  (`traits_def.rs:229-292`, the four `SchurResult` `From` impls); the panicking
  and infallible cases are exercised in `doc_eig_result_conversions_openblas`
  and `doc_schur_conversions_openblas`.
- Displayed output: every `// ` output line in the 8 docstrings appears in its
  `doc_draft` file (script check); the writer reports 122 `doc_draft` tests and
  75 doctests green (not re-run here).

## 4. Per-family disposition (all checked against source)

| Family | Forms | Ownership / write-back | Shape / order / default | Drivers / errors | Devices | Example output asserted | Finding |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `eig` | ok (O2: 16 forms; 7 standard side/`Homogeneous` spellings, 8 generalized) | ok: ref and owned copied; in-order mutable overwritten (CPU BLAS, CUDA; hipSOLVER intact), never written back; off-order mutable copied; broadcast `b` copied; Faer read-only | ok: `w (…,N)` / `(N,…)`, `(2,N)` pair in the matrix-axis slot; batch broadcast in device order | ok: GEEV/GGEV -> `InvalidValue`; bad side string; CUDA/HIP `UnImplemented` for generalized and left/both | ok: 6 CPU BLAS; Faer bare form; CUDA/HIP standard, CUDA 12.6 U2 gate for `Xgeev` | yes | L1, L2 (type), L8, L10 |
| `eigvals` | ok (O2: 4 forms) | same as `eig` | ok | ok | ok | yes | L1, L8, L10 |
| `svd` | ok (O2: `a`, `(a, bool)`, `SVDArgs`, `SVDArgs_`) | ok: never written through, also through the builder's `.a(view_mut())` | ok: `u (M,M)`/`(M,K)`, `vt (N,N)`/`(K,N)`, `s (…,K)`/`(K,…)`; zero-size identity/zero-width factors, driver name still validated | ok: `gesdd` default, `gesvd`, other names `InvalidValue`; `full_matrices=None` refused; CUDA/HIP `gesdd` -> `UnImplemented`; Faer `FaerError` | ok | yes | M3 |
| `svdvals` | ok (O2: bare, builder, record; no `(a, bool)`) | ok: read-only | ok: `s` only; zero-size empty | ok: GESDD `jobz='N'`; `Some(_)` refused with `InvalidValue` | ok | yes | - |
| `lstsq` | ok (O2: `(a, b)`, `(a, b, rcond)`; matrix or vector `b`) | ok: owned or in-order mutable `a` is scratch; CUDA/HIP copies a wide `a`; `b` only read, mutable included; no rollback after a failure | ok: `x (…,N,K)`, residuals `(…,K)` / batch / zero-length when `M <= N`, `rank` batch `usize`, `s (…,min(M,N))`; default `eps·max(M,N)` | ok: `rcond = NaN` -> `InvalidValue` first; `?GELSD` info mapping; CUDA/HIP clamp; invalid-`S` guard vs `info` path | ok: 6 CPU BLAS, CUDA/HIP composite; none on Faer / CPU-serial | yes | M4, L3, L7, L9 |
| `matrix_rank` | ok (bare, `(a, rtol)` with scalar / 0-d / array / `()` / `None` / enum value) | ok: read-only | ok: `usize` tensor of the batch shape; strict `>`; default `eps·max(M,N)`; zero-size zeros | ok: tolerance device and shape checked up front (see "Not findings") | ok: CPU BLAS, CUDA/HIP, Faer | yes | L5, L6 |
| `pinv` | ok (bare and `(a, atol, rtol)` on every device; `(a, rtol)` on Faer only) | ok: read-only | ok: `(…,N,M)` / `(N,M,…)`, `rank` = max over the stack; zero-size zero pseudoinverse with rank 0 | ok: negative and `NaN` tolerances unvalidated, as documented | ok: CPU BLAS, CUDA/HIP, Faer | yes | M2 |
| `schur` | ok (bare, three operand kinds) | ok: owned or in-order mutable consumed by `?GEES`; off-order mutable copied and untouched; outputs fresh | ok: `t`, `z` in the input shape and dtype; `sdim` always `None`; zero-size synthesized | ok: GEES `SORT='N'` | ok: 6 CPU BLAS only | yes | M1 (type), L3, L5 |

Types. `EigResult` (two panicking `Option` conversions, one infallible,
field order kept), `EigSide` (four strings, `FlagSide`, `#[non_exhaustive]`,
per-device availability), `Homogeneous` (L2), `SVDResult` (the per-device `vt`
convention is stated correctly), `SVDArgs_` (builder-time vs run-time refusals
match `doc_svd_refusals`), `SVDArgs` (alias doc, its doctest asserts values),
`LstsqResult` (infallible 4-tuple both ways; residual rule), `PinvResult`,
`PinvRtol` and `MatrixRankRtol` (`From` rows per real type, `()`,
`Option<()>`, `Tensor<IxD>`, reflexive; literal inference; zero-size statement
held), `SchurResult` (M1; four infallible `From` impls). `doc_coverage.csv`:
the 8 `family:` rows are `done`/`P3-L2`; labels per L5. `linalg_differences.md`:
8 entries, consistent with the pages and with source, except the two signature
and two test-name nits (L3, L4).

## 5. Evidence classes

- **Runtime-verified by the writer** (`doc_draft` 122 tests, doctests 75;
  reported in `PHASE3-L2-NOTES.md` §6, not re-run here): Faer and OpenBLAS
  examples, ownership forms, order examples, refusal kinds, tuple conversions,
  homogeneous and singular-`B` spectra, zero-size paths.
- **Source-derived (not run):** every CUDA/HIP statement (device availability,
  the `UnImplemented` refusals, NaN-fill + poison vs `linalg_check_info`, the
  `lstsq` guard and clamp, the wide-`a` copy), and the five CPU BLAS devices
  other than OpenBLAS (same symlinked `blas_impl`; all six have the 8 families
  in `linalg_auto_impl`). The pages make no "verified" claim for them.
- **Runtime-verified by this reviewer** (NumPy 2.5.4 / SciPy 1.18.1): the
  signatures quoted in the accordance sections; `svd`/`svdvals` on a non-finite
  input -> `LinAlgError`; `eig`/`eigvals` always complex (`complex64` for
  `float32`); `matrix_rank` array-tolerance shape expansion and the 1-D `int`;
  `pinv` negative tolerance -> `ValueError`, batch `return_rank`;
  `lstsq` negative `cond` -> `ValueError`, NaN vs empty residuals; `schur`
  batched; homogeneous spectrum shape; `eig` on NaN -> `ValueError`.

## 6. Runtime-only log (no doc fix demanded)

Listed for the lead's separate runtime track; the pages state each rule
correctly today.

- R1 Faer complex `svd` returns `vt = Vᵀ` (`faer_impl/svd.rs`), not `Vᴴ`.
  Tracked as a bug in `linalg_differences.md:376-391`.
- R2 Faer `pinv` can panic inside the fallible entry on a non-finite singular
  value: `faer_impl/pinv.rs:44` uses `partial_cmp(b).unwrap()` in the `s_max`
  fold, whereas CPU and CUDA/HIP return a rank of `0` (`L2-SCOUT-C.md` §8.6).
  A `_f` function that panics instead of returning `Err` violates the
  anchor/`_f` split.
- R3 `svdvals` refuses the builder's own default: `SVDArgs::default()` sets
  `full_matrices = Some(true)`, which `svdvals` rejects with `InvalidValue`, so
  every `svdvals` builder call must spell `.full_matrices(None)`.
  Documented (`svdvals.md`), but an API wart.
- R4 Owned-input handling differs between families: `eig`/`eigvals` copy an
  owned input on CPU BLAS and CUDA/HIP, while `lstsq` and `schur` consume it
  in place. Documented per family.
- R5 `PinvResult` is not exported through `rstsr_structs`, so it is not
  reachable as `rstsr::prelude::linalg::PinvResult`, while the docs link it
  and the tracker treats it as user-facing.
- R6 Stale source comments that the new docs contradict: `blas_impl/eig.rs:17-19`
  (SciPy real cast), `:35-39` and `ref_impl_blas.rs:378-382` (owned input "may
  be overwritten"), `blas_impl/svd.rs:13-15` and `svdvals.rs:13-15` ("factored
  in place"), `blas_impl/schur.rs:15` and `ref_impl_blas.rs:610` ("sits on the
  diagonal of T (1x1 blocks and 2x2 blocks)", the same inaccuracy as M1).
- R7 `tests/doc_draft/eig.rs:1268`, `eigvals.rs:245` comments (L8).

## 7. Out of scope (unchanged from the writer's list)

`cheatsheet_linalg.md` has no `lstsq` row; the module-floor rows of
`doc_coverage.csv` stay `todo`/`partial` outside the writer's file scope.

## 8. Delta re-review (2026-12-19 02:30, after the writer's fix pass)

Scope: the exact current text at every round-1 finding, plus the files edited
after 02:16 (`eig.md`, `eigvals.md`, `lstsq.md`, `matrix_rank.md`, `pinv.md`,
`schur.md`, `svd.md`, `traits_def.rs`, `tests/doc_draft/{eig,eigvals}.rs`,
`linalg_differences.md`; `doc_coverage.csv` and `svdvals.md` are unchanged).
Read-only; no cargo run. The gates (294 `doc_draft` + 70 + 75 doctests) are the
writer's report and were not re-run here.

| Finding | Status | Current text |
| --- | --- | --- |
| M1 | fixed | `traits_def.rs:1347-1350`: "in a complex form they are the diagonal of `t`; in a real form a 1x1 block holds its eigenvalue on the diagonal, and a 2x2 block `[[a, b], [c, a]]` holds the conjugate pair `a ± i·√(-b·c)`, which is not read off the diagonal." Matches `schur.md:8-10`. |
| M2 | fixed | `pinv.md:210-214`: "NumPy and the Array API take a relative tolerance only. SciPy takes `atol` and `rtol` keywords with the same `atol + rtol * s_max` cutoff as RSTSR's `pinv((a, atol, rtol))` ...; the single-tolerance `pinv((a, rtol))` form exists on `DeviceFaer` only." |
| M3 | fixed | `svd.md:232-234`: "SciPy exposes `lapack_driver` ... on the CPU; CuPy has no driver argument." |
| M4 | fixed | `lstsq.md:103-108`: GESVD failure -> NaN-fill + poison record; success with invalid `S` -> guarded `NaN` `x`, `rank = 0`, "records no poison entry"; both `InvalidValue` under `linalg_check_info`. |
| L1 | fixed | `eig.md:316-318`: "(SciPy always did; since 2.0.0 its eigenvectors are complex as well)"; `eigvals.md:246-247`: qualifier dropped. |
| L2 | fixed | `traits_def.rs:372-374`: "(BLAS devices only)" removed; the availability sentence at `:390-392` is unchanged. |
| L3 | fixed | `schur.md:176-179` and `linalg_differences.md:454-458`: `scipy.linalg.schur(a, output='real', lwork=_NoValue, overwrite_a=False, sort=None, check_finite=True)`, verbatim from the pinned source (`_decomp_schur.py:32-33`), with the note "`lwork` is deprecated since SciPy 2.0.0 and no longer used; SciPy 1.18.1 still spells that default `lwork=None`" (deprecation `:58-60`, `:171-179`; runtime signature checked). `lstsq.md:250` and `linalg_differences.md:399`: `lapack_driver=None`, and `lstsq.md:262-263` adds "with `None` resolving to `'gelsd'`" (`_basic.py:1423`, `:1513`). |
| L4 | fixed | `linalg_differences.md:328` `doc_eig_side_forms_openblas`, `:461` `doc_schur_refusals_openblas`. Every test name the registry cites now exists. |
| L5 | fixed by conforming the pages | `schur.md`: the `# Call forms` section is gone; `schur.md:12-13` states the single form and the three operand kinds are sub-bullets of `a` (`:39-49`), which is the O0 presentation (`doc_coverage.csv:48` unchanged). `matrix_rank.md`: the section is gone; `:38-44` carries one `Overloads:` sub-bullet under `rtol`, which is the O1 presentation (`doc_coverage.csv:45` unchanged). The spellings listed match the compiled inventory. |
| L6 | fixed | `matrix_rank.md:158-160`: "A non-finite input usually makes the driver fail, as listed under Panics; should a non-finite singular value come back instead, the comparison counts nothing and the rank is `0`." |
| L7 | fixed | `lstsq.md:259-261`: "SciPy also refuses a negative `cond` with `ValueError`, while RSTSR forwards a degenerate `rcond` to the vendor driver on the CPU BLAS devices and clamps it on CUDA/HIP." |
| L8 | fixed | `tests/doc_draft/eig.rs:1268`, `eigvals.rs:245`: "consumed (copied)". Comment-only change. |
| L9 | fixed | `lstsq.md:238-241`: "still runs the driver on every implementing device, with the CPU `?GELSD` call padding the right-hand side to one column." |
| L10 | fixed | `eig.md:72-73`, `eigvals.md:60-61`: "The result never aliases an input; still, treat every mutable input as destroyed." |

Regression checks on the edited files:

- Displayed-output identity: 104 `// ` output lines across the 8 pages, 0
  missing from their `doc_draft` files.
- No page still references a removed section; the two new LAPACK links
  (`lstsq.md:252`, `schur.md:180`, `https://netlib.org/lapack/explore-html/`)
  answer HTTP 200, and the intra-doc links resolve to existing items.
- The one new bullet, `lstsq.md:272-274` (return tuple `(x, residuals, rank,
  s)`, `rank` a `usize` tensor), holds for NumPy and for a single SciPy system
  (runtime: SciPy returns an `int64` scalar; a SciPy batch returns an array,
  which the bullet does not deny).
- No remaining "SciPy 2.0 and later" or CuPy statement in `traits_def.rs` or
  the pages.

Residual nits, optional and non-blocking:

- `linalg_differences.md:341` still reads "matches NumPy, the Array API and
  SciPy 2.0 and later" (the registry sentence behind L1; true but imprecise).
- `schur.md:159` "the order of the eigenvalues along the diagonal of `t`" is
  loose for a real form, where the order is that of the diagonal *blocks*;
  pre-existing, not flagged in round 1.

**No Critical, Major or Medium blocker remains. Commit-ready.** The runtime
items R1, R2 and R5 stay in §6, logged separately.
