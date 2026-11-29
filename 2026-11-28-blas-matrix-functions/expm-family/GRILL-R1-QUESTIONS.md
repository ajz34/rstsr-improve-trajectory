# Grill R1 — `expm` on the BLAS devices

rstsr `261128/blas-matrix-functions` @ `c65e199`; facts in `GRILL-INIT-PROMPT.md` (this folder). Recommended answers are marked ➡️; "yes" accepts the recommendation. Answer inline (an `ANSWERS` file is yours to create; I will not touch it).

---

## Q1 — Algorithm: SciPy's, i.e. Al-Mohy–Higham scaling-and-squaring Padé, no Schur

`expm` is a port of SciPy 1.18.1's C kernel (`_matfuncs_expm.c`): degrees `{3, 5, 7, 9, 13}`, ℓ via `|A|`-matvec chains, `R = I + 2(V−U)⁻¹U` through `GESV`, `s` squarings. `funm(A, exp)` stays on the Schur–Parlett path (it is the *less* accurate route; SciPy keeps both too). Nothing here is a design choice unless you want a different reference.

➡️ Yes — SciPy's algorithm, SciPy's semantics.

## Q2 — The `n ≥ 400` norm estimator: exact 1-norms for all `n`

SciPy's `dnorm1est(&Am[0], 8 | 10)` estimates an **8×8 / 10×10 leading block** (the argument is the `LACN2` vector length *and* the `gemv` dimension), so at `n ≥ 400` its `d8`/`d10` are degenerate and the scaling comes from the `|A|²⁷` ℓ-chain alone (conservative, so accuracy holds — measured 1.4e-15 at `n = 400` on a `2²⁰`-norm nilpotent block). On our 1024 fixtures both readings give `(m, s) = (13, 8)`, and the exact-norm path matches the wheel to 1.6e-14 relative; bit-parity is unreachable either way (gemm order).

- **(A)** exact `‖A⁸‖₁`, `‖A¹⁰‖₁` for every `n` — the `n < 400` branch, i.e. the published Al-Mohy–Higham 2009 reference; deterministic; two extra gemms at `n ≥ 400` (≈ 4 GFlop at 1024, negligible); no `?LACN2` builder needed. ➡️
- **(B)** port the estimator literally (bug-compatible; needs `?LACN2` + `gemv` builders; buys no bit-parity).
- **(C)** exact norms for `n < 400`, and the *intended* Higham–Tisseur block estimator for `n ≥ 400` — a third behaviour that matches neither SciPy nor (at our sizes) anything measurable; more code.

## Q3 — Triangular and diagonal inputs: port the exact-diagonal refresh

SciPy scans for exact triangularity (`bandwidth_d`, `!= 0.0`): diagonal input → scalar `exp(diag)`; triangular input → the dense Padé + squaring still runs, but after **every** squaring the diagonal and sub/superdiagonal are overwritten with the exact values (`exp(dᵢ·2ᵏ)`; `(exp(dᵢ₊₁·2ᵏ) − exp(dᵢ·2ᵏ))/(dᵢ₊₁ − dᵢ) · aᵢ,ᵢ₊₁ · 2ᵏ`, `exp(dᵢ·2ᵏ)` when the diagonal repeats). This is an accuracy feature (repeated squaring loses superdiagonal accuracy), ≈ 40 lines, and it mirrors the triangular shortcuts our `sqrtm` / `logm` / `fmp` already have.

➡️ Port it (both directions, both diagonal cases).

## Q4 — Edge shapes and dtypes: follow SciPy, no new surface

- `(..., 1, 1)` → scalar `exp` of the entry (SciPy does *not* run the Padé there), batched like SciPy.
- empty input → empty result of the **input dtype** (the dtype-elected arm the other entries use).
- dtypes: `f32 / f64 / Complex<f32> / Complex<f64>` only, single precision computed in single (as SciPy's `s`/`c` paths). Integer → `f64` and `f16 → f32` promotion is **not** added: our Schur-family entries do not accept those dtypes either (`T: BlasFloat` at the entry). Scalar (non-tensor) input: not accepted, same as the other entries.

➡️ Yes.

## Q5 — Failure channel: the standard LAPACK error, no special text

`GESV` `info > 0` (exactly singular `V − U`) and `info < 0` → SciPy raises `RuntimeError`/`MemoryError` ("Neither should happen"). Ours: the kernel returns `Result`, the `GESV` builder's standard `info` mapping applies (whatever `ref_impl_solve_general_f` raises today), no bespoke message, no all-NaN result (unlike `sqrtm`'s `info > 0` → `inf`, which is a *documented SciPy value*, not an error).

➡️ Yes.

## Q6 — D12 carried: `logm`'s `errest` — stay silent, add the identity tests

With `expm` available SciPy's `logm` computes `errest = ‖expm(F) − A‖₁ / ‖A‖₁` and warns when `≥ 1000 ε`. Options: **(a)** keep D12 silent; add the carried tests `expm(logm(A)) ≈ A` (and `logm(expm(A)) ≈ A` for spectra off the branch cut) — the module docs already tell callers how to check; ➡️ **(b)** a new `logm_errest`-style entry returning `(L, errest)` — a second full `expm` per call for those who ask, but +1 trait, 5 symlinks, tests, docs for marginal value; **(c)** a warning — the funnel has no warning channel (every entry is silent by D12).

➡️ (a); (b) can be added later without touching `logm`.

## Q7 — API shape: the `logm` pattern, plain tensor out

`ExpmAPI<DeviceBLAS>` (trait in `blas_impl/expm.rs`, symlinked ×5) with `type Out = Tensor<T, DeviceBLAS, D>` — **no** `MatrixFunctionResult`: the dtype never changes; `fn expm_f(self)` + the same overload table as `logm` (`&TensorAny`, `TensorView`, `TensorMut`, owned); slice (`IxD`) and stack (`Ix3`) entries in `ref_impl_blas.rs`; exported wherever `logm` is (facade prelude / `rt::`, per `prelude-conventions`). Free function name `expm`.

➡️ Yes.

## Q8 — Tests and validators (shared, symlinked ×5)

`blas_tests_impl/linalg_func/func_{f64,c64}/expm.rs` + `func_validation_{f64,c64}.py` section `# ### expm`, against SciPy 1.18.1:
- sizes 1, 2, 3, 5, 10 with fingerprints (assert-close at the usual tolerance);
- **1024 real and complex**: fingerprints recorded from SciPy, asserted at *relative* tolerance (Q2: no bit-parity);
- structural: diagonal; upper-triangular with a repeated diagonal (the `dᵢ₊₁ = dᵢ` branch); lower-triangular; `[[0, 1], [0, 0]]` and a Jordan block (exact finite series); the `2²⁰` nilpotent block (ℓ-driven scaling, `s = 18`); a large-norm normal matrix (θ-driven scaling); batch `Ix3`; zero-size; `1×1`;
- carried identities: `expm(logm(A)) ≈ A`, `funm(A, exp) ≈ expm(A)` on the PLAN's fixtures (f64 positive-spectrum 5×5; c64 the 4×4 `T`), replacing the funm-1024 "exp fingerprint waits for `expm`" item;
- BLIS / KML check-only, `tests_zero_size` OpenBLAS-only, as today.

➡️ Yes.

## Q9 — Batches and commits (same shape as B2–B6, auto-commit per batch as authorized for this campaign)

E2 kernel `rstsr-blas-traits/src/matfun/expm.rs` (device-generic `B`, `matmul_tight`, naive `|A|` matvecs — 27 × `n²` is trivial, `GESV` through the `trsyl_block` pattern) → E3 plumbing (`ref_impl_expm_f`, slice/stack, bandwidth scan, diagonal/triangular arms) → E4 entries + prelude → E5 tests + validators → E6 docs (`cheatsheet_linalg` bullet after `funm`, `array_api_standard_extension` bullet). Verification per batch: 5 devices `check`, OpenBLAS test set, `clippy --all-targets --all-features -- -D warnings` (the exact CI command), `fmt`.

➡️ Yes.
