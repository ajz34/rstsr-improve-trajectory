# G3b `eigh` / `eigvalsh` exemplar: delta finalization

Status: ACCEPTED by the maintainer and committed as `e3827d62`
(`rstsr-linalg-traits (docs): add eigh and eigvalsh exemplars`). G3c-initial was
subsequently authorized, implemented, and accepted; see `G3C-CORE-FACADE.md` and
`ROADMAP.md`.

## Scope and routes

- RSTSR checkout: `/home/a/rstsr_pack/rstsr`, HEAD `64458bd84bb8aea28d2b8f81bbdf498dd9e6b9c5`.
- This pass triages only the raised GLM semantic and Kimi readability findings. It does not start another review cycle.
- No runtime/helper, facade/book, export, commit, push, rebase, or G4 ledger/matrix changes.
- Routes: MiniMax-M4 high writer; GLM-5.4 high semantic review; Kimi K3.1 Pro low readability review; Kimi K3.1 Pro high delta/finalizer.
- Routing correction: the initial DeepSeek writer was stopped when the maintainer
  restored the documentation-specific authority. Only exploratory test
  scaffolding remained, and MiniMax replaced it with the final `doc_draft`
  implementation. Historical material accessed by one scout against instructions
  was excluded; the final package uses current source and the clean prototype.

## Finding dispositions

| Finding | Disposition | Evidence and edit |
| --- | --- | --- |
| M1 | Fixed | Replaced BLAS-only claims with CPU BLAS and CUDA/HIP scopes in both anchors, `EighResult`, `EighArgs_`, and registry entries 2/3. Confirmed mutable/owned, generalized, `EighArgs`, and `EighArgs_` impls in `crates-device/rstsr-cuda/src/linalg/func_impl/{eigh,eigvalsh}.rs`; HIP resolves to the same sources. Retained Faer standard-form support and Faer generalized `eigh`. |
| M2 | Fixed | Scoped positive-definiteness/nonconvergence panic bullets and added the CUDA/HIP default poison-and-continue distinction. `crates-device/rstsr-cuda/src/linalg/info.rs` confirms default NaN-fill/poison recording and opt-in `linalg_check_info` returning `InvalidValue`, which the panic anchor unwraps. |
| Me1 | Fixed | Added explicit inline `rstsr_common::flags::{RowMajor,ColMajor,Lower,Upper}` targets in both included docs and the two hand-written type docs. Item-local reference definitions were tried first but rendered literal path hrefs, so they were replaced. Scoped lint allows avoid new redundant-link warnings on the two hand-written types. Final HTML inspection is recorded below. |
| Me2 | Fixed | Documented CPU BLAS `ev`/`evd` and `gv`/`gvd`, CUDA/HIP `evd`/`gvd` only, and common `evd`/`gvd` defaults on both anchors, `EighArgs_`, and registry entry 3. CPU builder `eig_type` is forwarded to LAPACK; CUDA/HIP validate in `cusolver_wrap::flags::itype`. The separate CPU illegal-argument wording lead was not changed. |
| Me3 | Fixed | Added the KML 2-D-only availability sentence and `InvalidLayout` qualification. Confirmed in `crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs`. |
| Me4 | Fixed | Replaced the blanket no-symmetrization claim. Faer generalized `eigh` mirrors the selected triangle and takes the real diagonal (`src/faer_impl/eigh.rs`); HIP zeroes packed `a`'s imaginary diagonal in `xsyevd.rs` and `sygvd.rs`; CPU LAPACK takes the real diagonal (`zhetd2.f` uses `DBLE`). No uniform guarantee is assigned to Faer standard forms or CUDA. Exact-Hermitian-input advice remains. |
| Me5 | Fixed | Qualified mutable builder `b` in `eigh.md` and `EighArgs_`: matching layout receives the Cholesky factor, off-order mutable `b` uses a work copy and remains untouched. Added an OpenBLAS off-order assertion in `doc_eigh_builder_scratch_openblas`. |
| L1 | Fixed | Documented `B`-orthonormality for generalized types 1/2 and `inv(B)`-orthonormality for type 3. Added deterministic type-2/type-3 residual and normalization assertions for Faer and OpenBLAS. LAPACK `ssygv.f`/`zhegvd.f` state these normalization rules. |
| L2 | Fixed | Documented owned `Tensor` support on Faer standard forms, consumption, and fresh outputs on both anchors. Added owned-input assertions to the Faer `eigh` and `eigvalsh` drafts. |
| L3 | Fixed | Registry complex-diagonal evidence now cites `doc_eigh_generalized_complex_diagonal_faer`, generic complex Faer source, and HIP `cfg(rstsr_hip)` solver branches. The new test uses nonzero imaginary diagonal entries and checks the generalized spectrum/residual. |
| L4 | Fixed | Both Overload List snippets now include `(a, b, uplo)` in addition to every other listed semantic form. |
| L5 | Fixed | Replaced `EighArgs::default()....build()?` with the explicit schematic `EighArgs::default().a(a.view()).build()?`. |
| R1 | Fixed | Removed `eigvalsh`'s separate `uplo` and generalized examples, retained its concise row/column example, shortened accordance to bullets, and kept builder, scratch, and refusal examples. Shape, problem-type, availability, and panic information remain on the page. |
| R2 | Fixed | Both anchors state facade features `linalg` + `faer`, with `openblas` additionally required by `DeviceOpenBLAS`. Added the equivalent note before the `EighArgs` alias example. |
| R3 | Fixed | Each Overload List snippet calls every listed semantic form; expected values and assertions are hidden with `#`. Existing `doc_draft` tests exercise the forms. |
| R4 | Fixed | Both panic sections use parallel bullets, include builder-supplied `eig_type` rejection, and expand the former compressed `eigvalsh` paragraph. |
| R5 | Fixed | Removed em dashes from the new overload, accordance, panic, and see-also prose. |
| R6 | Fixed | Added registry status `accepted`, used it for every intentional entry, and left `open` for bugs or unfinished action. |
| R7 | Fixed | Standard orthogonality now uses `v^H v` for complex input and `v^T v` for real input. Generalized metrics use the conjugate transpose for complex input. The displayed `A v - v diag(w)` residual is explicitly the standard-problem residual. Real tests continue to use transpose. |

No finding was rejected or deferred.

## Validation

All test commands use release mode, `--features faer`, OpenBLAS through the crate dev-dependencies, `RSTSR_DEV=1`, `RUST_BACKTRACE=1`, and `-- --test-threads=1`.

| Command/check | Baseline | Final |
| --- | --- | --- |
| `cargo test -p rstsr-linalg-traits --test doc_draft --release --features faer -- --test-threads=1` | 15 passed, 0 failed, 0 ignored | 16 passed, 0 failed, 0 ignored |
| `cargo test -p rstsr-linalg-traits --doc --release --features faer -- --test-threads=1` | 18 passed, 0 failed, 0 ignored | 16 passed, 0 failed, 0 ignored; the two removed standalone `eigvalsh` examples account for the count change |
| `cargo test -p rstsr-linalg-traits --test '*' --release --features faer -- --test-threads=1` | `doc_draft`: 15 passed; `tests/mod.rs`: 70 passed; 85 total, 0 failed, 0 ignored | `doc_draft`: 16 passed; `tests/mod.rs`: 70 passed; 86 total, 0 failed, 0 ignored |
| `RUSTDOCFLAGS="--html-in-header katex-header.html" cargo doc -p rstsr-linalg-traits --no-deps --features faer` | Completed with 1 pre-existing `pinv` redundant-explicit-link warning | Completed with the same 1 warning and no new G3b warnings |
| Formatting and diff checks | `git diff --check` clean | `cargo fmt -p rstsr-linalg-traits -- --check` and `git diff --check` clean |

The main session independently repeated the final `doc_draft`, `--doc`, and
`--test '*'` commands after delta finalization: 16, 16, and 86 tests passed,
respectively. Rustdoc, formatting, diff checks, tracker-gate checks, and rendered
flag-link checks also passed. The same pre-existing `pinv` warning remains.

Known environment warning on every OpenBLAS-linking test command: `rstsr-openblas` reports that `RSTSR_DEV` is set but `libopenblas` was not found in `LD_LIBRARY_PATH/DYLD_LIBRARY_PATH/LIBRARY_PATH/REST_EXT_DIR`. Tests nevertheless link and pass. The intentional invalid-`eig_type` OpenBLAS test also emits `On entry to DSYGVD parameter number 1 had an illegal value`; this is expected driver diagnostics, not a test failure.

### Rendered HTML and attachment checks

- Baseline HTML rendered the four flag names as literal bracketed code in the new docs.
- Explicit inline targets were rebuilt and inspected in `fn.eigh.html`, `fn.eigvalsh.html`, `struct.EighResult.html`, and `struct.EighArgs_.html`. Every flag now resolves to an existing page and anchor: `rstsr_common/flags/enum.FlagOrder.html#variant.C/F` or `enum.FlagUpLo.html#variant.L/U`. No literal bracketed flags or pseudo-path hrefs remain.
- A dependency-inclusive `cargo doc -p rstsr-linalg-traits --features faer` established the local dependency HTML mapping. It completed with pre-existing warnings outside this delta: rstsr-common 1, rstsr-native-impl 4, rstsr-core 3, rstsr-blas-traits 1, plus the linalg crate's known `pinv` warning. The subsequent final `--no-deps` build retained the resolved anchors and emitted only that one `pinv` warning.
- `traits_def.rs` has exactly two actual `include_str!` attachments, for `eigh` and `eigvalsh`. The other match is module prose describing the route.
- Rendered `Parameters`, `Overload List`, and `Notes of API accordance` headings occur only in `fn.eigh.html` and `fn.eigvalsh.html` among generated function pages.

## Changed files in this delta

- `rstsr-linalg-traits/src/traits_def.rs`
- `rstsr-linalg-traits/src/docs/eigh.md`
- `rstsr-linalg-traits/src/docs/eigvalsh.md`
- `rstsr-linalg-traits/tests/doc_draft/eigh.rs`
- `rstsr-linalg-traits/tests/doc_draft/eigvalsh.rs`
- `rstsr-linalg-traits/tests/tracking/linalg_differences.md`
- `rstsr-linalg-traits/tests/tracking/doc_coverage.csv`

The existing `tests/doc_draft.rs`, `Cargo.toml`, and `tier1-linalg-traits.yml` wiring was validated but not changed by this delta.

## Tracking disposition

All final checks pass, so the `family:eigh`, `family:eigvalsh`, `module:src/traits_def.rs`, `type:EighResult`, and `builder:EighArgs` rows remain `done`. Final unresolved items: none from the raised findings. The pre-existing unrelated `pinv` rustdoc warning remains outside this delta's scope.

## Maintainer-requested small-edit finalization

Inspected the lead-applied patch and accepted it without further source adjustment. Both order notices now show `a` as `[..., N, N]` under `RowMajor` and `[N, N, ...]` under `ColMajor`; both Returns sections give the corresponding eigenvalue shapes, with `eigh` also identifying the eigenvector shape and both noting generalized broadcast batches. Array API 2025.12 `eigh(x, /)` and `eigvalsh(x, /)` entries are under Notes of API accordance with latest navigation links and the standard-only/no-`uplo`, `(..., M, M)`, and implementation-dependent-order differences. The artificial refusal `println!` lines/comments are removed while the real error assertions remain. No dedicated `# Device support` section was introduced; that generated section remains deferred to G4, and concise availability/failure caveats remain.

Follow-up validation: `doc_draft` 16 passed/0 failed/0 ignored; `--doc` 16 passed/0 failed/0 ignored; `cargo doc --no-deps` completed with the same single pre-existing `pinv` warning; `git diff --check` clean. Rendered HTML retains valid flag anchors and shows the Array API latest links and explicit shapes. The known OpenBLAS library-path warning and expected `DSYGVD` diagnostic are unchanged. No tests, runtime code, or other files were changed in this follow-up.
