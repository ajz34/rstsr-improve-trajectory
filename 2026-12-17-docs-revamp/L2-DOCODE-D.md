# L2 doc-code report D — call-form inventory for the eight L2 families and `schur` doc_draft

Status: **complete; green run**. Worker: `phase3-l2-writer/l2-docode-d`.
Report path: `rstsr-improve-trajectory/2026-12-17-docs-revamp/L2-DOCODE-D.md`.

This report covers two pieces of doc-code support for the L2 API-doc batch:

1. an information inventory of which call spellings of `eig`, `eigvals`, `svd`,
   `svdvals`, `lstsq`, `matrix_rank`, `pinv` and `schur` resolve on
   `DeviceOpenBLAS` and on `DeviceFaer`, and what they do at run time; and
2. the `doc_draft` twin for the `schur` anchor docstring (`src/docs/schur.md`,
   not yet present) and the `SchurResult` docstring (`src/traits_def.rs`).

Every displayed output in the `schur` docstring that this twin covers is
produced and asserted by a test in
`rstsr-linalg-traits/tests/doc_draft/schur.rs`. Candidate rustdoc blocks for
`schur` were verified byte-for-byte in a temporary test that compiled with only
the public prelude (`rstsr::prelude::*`, `num::Complex`), then removed.

I did not modify `tests/doc_draft.rs` (the wiring is left to the integrator), any
file under `src/`, `Cargo.toml`, or any other worker's `doc_draft/*.rs`; no git
writes were made. `src/traits_def.rs` and several sibling `doc_draft/*.rs` and
`src/docs/*.md` files were modified/created by other L2 workers while I worked;
they are not mine.

## 1. Files, commands, results

Final deliverable (only tracked file created by me):

- `rstsr-linalg-traits/tests/doc_draft/schur.rs` — new, 533 lines, **9 tests,
  9 passed, 0 failed**, 94 `assert*!` statements (some in loops), 52 `println!`
  calls.

Temporary files (all were ignored by `.gitignore` via `tmp*` and are **deleted**):

- `rstsr-linalg-traits/tests/tmp_l2d.rs` — wiring target
  (`#[path = "doc_draft/schur.rs"] mod schur;`) used to run the deliverable.
- `rstsr-linalg-traits/tests/tmp_l2d_probe.rs` — positive form probe
  (14 tests, 80 form checks: 74 ran OK, 6 compiled and failed at run time).
- `rstsr-linalg-traits/tests/tmp_l2d_neg.rs` — two compile probes:
  - form inventory: 28 spellings x 8 families x 2 devices = **448 probes**,
    66 compiled and 382 were rejected with E0277;
  - input-kind inventory: **88 probes**, 58 compiled (all 58 then ran OK) and
    30 were rejected with E0277.
- `rstsr-linalg-traits/tests/tmp_l2d_rt.rs` — runtime probe for the eight
  spellings that compile as another form and fail at run time, plus the exact
  refusal error bodies.
- `rstsr-linalg-traits/tests/tmp_l2d_chk.rs` — follow-up compile probe for
  tolerance/rcond type rules (10 forms: 9 rejected with E0277, 1 accepted).
- `rstsr-linalg-traits/tests/tmp_l2d_ex.rs` — six candidate rustdoc example
  blocks, each with its exact printed output asserted; **6 tests, 6 passed**.

Exact `schur` run command:

```bash
cd /home/a/rstsr_pack/rstsr && RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l2d --release --features faer -- --test-threads=1 --nocapture
```

Final result line:

```text
test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

Evidence notes:

- No rustc warnings from the test crate. The only build-script message is the
  pre-existing OpenBLAS note
  `RSTSR_DEV set but libopenblas was not found in LD_LIBRARY_PATH/DYLD_LIBRARY_PATH/LIBRARY_PATH/REST_EXT_DIR`.
  The OpenBLAS LAPACK calls still executed: a mutable input really is overwritten
  by the Schur form and nontrivial general inputs return non-identity `z`.
- `rustfmt --edition 2021 --check rstsr-linalg-traits/tests/doc_draft/schur.rs`
  is clean.
- Full captured run log: `/tmp/l2d_schur_final.log` (outside the repo).
- Full probe logs (outside the repo): `/tmp/l2d_probe_positive.log`,
  `/tmp/l2d_neg_<family>.log` and `...parsed` for
  `<family>` in `eig eigvals svd svdvals lstsq matrix_rank pinv schur`,
  `/tmp/l2d_kinds.log`, `/tmp/l2d_kinds.parsed`, `/tmp/l2d_kinds_run.log`,
  `/tmp/l2d_rt.log`, `/tmp/l2d_chk.log` (follow-up tolerance probe).
- The temporary probe targets were compiled into the shared `target/`; no other
  worker's build was killed, and waits on the cargo lock were simply waited out.

Test-name map (`mod doc_schur`, all in `tests/doc_draft/schur.rs`):

| Test | Covers |
| --- | --- |
| `doc_schur_real_openblas` | general real 3x3: reconstruction `z t zᵀ`, orthogonality, upper-triangular `t`, shape, `sdim`, read-only input, dtype |
| `doc_schur_real_block_openblas` | general real 3x3 with one conjugate pair: 2x2 block present, standardized (equal diagonals, opposite-signed off-diagonals), zero below subdiagonal |
| `doc_schur_complex_openblas` | general complex (c64): `z t zᴴ`, unitarity, upper-triangular `t`, shape, `sdim`, dtype |
| `doc_schur_printed_openblas` | exact printed `t`/`z` for stable inputs (2x2 real triangular, 2x2 rotation, 3x3 block, 2x2 complex triangular), shapes and `sdim` |
| `doc_schur_conversions_openblas` | `SchurResult` <-> `(t, z)` and `(t, z, sdim)` in both directions; `sdim` `None`/`Some(2)`; no panics |
| `doc_schur_stack_orders_openblas` | RowMajor vs ColMajor stack shapes; same factors in both orders; per-order reconstruction/orthogonality |
| `doc_schur_ownership_openblas` | read-only `&a`/`a.view()`, in-order `m.view_mut()`, off-order `m.view_mut()`, owned `a`; pointer/alias checks |
| `doc_schur_zero_size_openblas` | 0x0 matrix, batch of 0x0 slices, empty batch; both orders |
| `doc_schur_refusals_openblas` | non-square 2x3, non-square batch, 1-D; `InvalidLayout` variant and exact message bodies |

**Integration note:** `tests/doc_draft.rs` currently has no `schur` module (it
also does not yet list the other L2 `doc_draft` files). The integrator must add

```rust
#[path = "doc_draft/schur.rs"]
mod schur;
```

to `rstsr-linalg-traits/tests/doc_draft.rs` when wiring the committed target.
That is the only change needed to run the deliverable outside the temporary
`tmp_l2d` target.

## 2. Environment and device coverage

What actually ran here:

| Device | Feature set | Families run |
| --- | --- | --- |
| `DeviceOpenBLAS` | `rstsr-linalg-traits` tests built with `--features faer` (the facade enables `openblas`/`linalg`) | all eight |
| `DeviceFaer` | `--features faer` | all eight (four forms compile; see inventory) |

Feature statement for docs: every form needs the facade `linalg` feature plus
the feature of the device in use. The `schur` examples need `linalg` +
`openblas`; there is no Faer/CUDA/HIP `schur` to give examples for.

Other devices, source-checked but **not run here**:

- The CPU BLAS devices `DeviceMKL`, `DeviceBLIS`, `DeviceAOCL`, `DeviceKML`,
  `DeviceAccelerate` share the `DeviceBLAS` impls in
  `rstsr-linalg-traits/src/blas_impl/*.rs`, so for `schur` they should behave
  like OpenBLAS. Only OpenBLAS was built/run.
- `eig`, `eigvals`, `svd`, `svdvals`, `lstsq`, `matrix_rank` and `pinv` have
  CUDA `func_impl` files (`crates-device/rstsr-cuda/src/linalg/func_impl/*.rs`),
  and HIP's `DeviceHip` is a type alias of `DeviceCuda`
  (`crates-device/rstsr-hip/src/lib.rs:81`). Not runnable here; not covered by
  this report.
- **No `schur` on Faer, CUDA or HIP.** There is no
  `rstsr-linalg-traits/src/faer_impl/schur.rs`, no
  `crates-device/rstsr-cuda/src/linalg/func_impl/schur.rs` (nor a CUDA
  `schur.rs` builder twin), and no HIP file. The CUDA device module documents
  that `schur` is "not translated yet"
  (`crates-device/rstsr-cuda/src/lib.rs`, around lines 224-227; cuSOLVER has no
  Schur form). On `DeviceFaer` the bare call is a compile-time E0277 (see
  section 3.7); on `DeviceCpuSerial` no `SchurAPI` impl exists either.
- Form-level inventories for the other CPU BLAS devices are implied by the
  shared `DeviceBLAS` impls but were not executed.

**Device identity caveat (relevant to examples).** `same_device` compares the
default order and the thread count, so a `RowMajor` device and a `ColMajor`
device are distinct identities even when both are `DeviceOpenBLAS` (the default
order of this build is `RowMajor`). A tensor from a RowMajor device and one from
a ColMajor device cannot be combined in `rt::allclose` or `%`: the call fails
with `DeviceMismatch`. In the stacked `schur` test, the two orders are therefore
compared element-wise by indexing, and reconstruction/orthogonality run per order
on its own device. (The `schur` call itself accepts only tensors of its own
device, as usual.)

**Refusal-message format.** Under `RSTSR_DEV=1` the error strings carry a
`<source path>:<line>: Error::<Variant> : ` prefix; the `assert_error_body!`
helper in `schur.rs` strips everything up to and including `Error::<Variant> : `
and asserts/prints the stable body. The plain (non-dev) message is that body,
so the test also holds without `RSTSR_DEV=1`; I ran with `RSTSR_DEV=1`.

## 3. Call-form inventory (eight L2 families, both devices)

### 3.1 Method and spelling rows

For every family and both devices I compiled one generated test file containing
one function per spelling, so the compiler itself decides acceptance. The same
28 spellings were tried for every family (even where a spelling is known not to
be a form of that family, so the matrix is complete rather than assumed):

| Row | Spelling (probe source, `a` = 2x2 f64, `b` = 2x2 identity, `bvec` = 1-D [2], `batch` = [2, 2, 2], `arr0` = 0-D array, `arr` = [2] array) |
| --- | --- |
| S1 | bare `a` |
| S2 | `(a, EigSide::Right)` |
| S3 | `(a, "right")` |
| S4 | `(a, FlagSide::R)` |
| S5 | `(a, EigSide::Right, Homogeneous)` |
| S6 | `(a, "right", Homogeneous)` |
| S7 | `(a, FlagSide::R, Homogeneous)` |
| S8 | `(a, Homogeneous)` |
| S9 | `(a, b)` |
| S9v | `(a, bvec)` (vector RHS / non-matrix `b`) |
| S10 | `(a, b, EigSide::Right)` |
| S11 | `(a, b, "right")` |
| S12 | `(a, b, FlagSide::R)` |
| S13 | `(a, b, Homogeneous)` |
| S14 | `(a, b, EigSide::Right, Homogeneous)` |
| S15 | `(a, b, "right", Homogeneous)` |
| S16 | `(a, b, FlagSide::R, Homogeneous)` |
| S17 | `(a, true)` |
| S18 | `(a, 1e-8_f64)` |
| S19 | `(a, arr0)` (0-D tensor) |
| S19b | `(batch, arr)` (batch tensor + [2] tensor) |
| S20 | `(a, ())` |
| S21 | `(a, None)` |
| S22 | `(a, 1e-8_f64, 1e-8_f64)` |
| S23 | `(a, b, 1e-8_f64)` |
| S23v | `(a, bvec, 1e-8_f64)` |
| S24 | `SVDArgs` builder: `SVDArgs::default().a(a.view())` |
| S25 | built `SVDArgs_` record: `SVDArgs::default().a(a.view()).build().unwrap()` |

All probes used `_f` functions (`eig_f`, ...), so compile-time acceptance is
exactly the impl availability; `_f` returns `Result`, so runtime failures are
captured as `Err`, not panics. The `schur` refusal paths were additionally
checked through `schur_f` in the deliverable.

Cell legend:

- **OK** — compiles and runs OK on the 2x2 probe input.
- **RT** — compiles, but this spelling is not a meaningful form of this family;
  it resolves to another form and fails at run time with `InvalidLayout`
  (details in 3.4).
- **FAIL** — does not compile; all 382 failing probes are `E0277` (no E0282,
  E0308, etc.).
- **OK\*** / **RT\*** — the value depends on `SVDArgs` fields; see 3.5.

### 3.2 `DeviceOpenBLAS` — full matrix

| Form | `eig` | `eigvals` | `svd` | `svdvals` | `lstsq` | `matrix_rank` | `pinv` | `schur` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bare `a` | OK | OK | OK | OK | FAIL | OK | OK | OK |
| `(a, EigSide)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, &str)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, FlagSide)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, EigSide, Homogeneous)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, &str, Homogeneous)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, FlagSide, Homogeneous)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, Homogeneous)` | OK | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b)` | OK | OK | FAIL | FAIL | OK | FAIL | FAIL | FAIL |
| `(a, b_vector)` | RT | RT | FAIL | FAIL | OK | FAIL | FAIL | FAIL |
| `(a, b, EigSide)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, &str)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, FlagSide)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, Homogeneous)` | OK | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, EigSide, Homogeneous)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, &str, Homogeneous)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, FlagSide, Homogeneous)` | OK | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, bool)` | FAIL | FAIL | OK | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, rtol scalar)` | FAIL | FAIL | FAIL | FAIL | FAIL | OK | FAIL | FAIL |
| `(a, rtol 0-d array)` | RT | RT | FAIL | FAIL | RT | OK | FAIL | FAIL |
| `(batch, rtol array)` | RT | RT | FAIL | FAIL | RT | OK | FAIL | FAIL |
| `(a, ())` | FAIL | FAIL | FAIL | FAIL | FAIL | OK | FAIL | FAIL |
| `(a, None)` | FAIL | FAIL | FAIL | FAIL | FAIL | OK | FAIL | FAIL |
| `(a, atol, rtol)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | OK | FAIL |
| `(a, b, rcond)` | FAIL | FAIL | FAIL | FAIL | OK | FAIL | FAIL | FAIL |
| `(a, b_vector, rcond)` | FAIL | FAIL | FAIL | FAIL | OK | FAIL | FAIL | FAIL |
| `SVDArgs` builder | FAIL | FAIL | OK* | RT* | FAIL | FAIL | FAIL | FAIL |
| `SVDArgs_` built record | FAIL | FAIL | OK* | OK* | FAIL | FAIL | FAIL | FAIL |

Accepted spellings per family on `DeviceOpenBLAS` (rows with OK, RT or *):

- `eig`: S1, S2, S3, S4, S5, S6, S7, S8, S9, S9v (RT), S10, S11, S12, S13,
  S14, S15, S16, S19 (RT), S19b (RT). That is: bare `a`, all documented side /
  `Homogeneous` / generalized forms, and no `bool`/`rtol`/`()`/`None`/`SVDArgs`
  or `(a, b, rcond)` form. See 3.4 for why S9v/S19/S19b compile.
- `eigvals`: S1, S8, S9, S9v (RT), S13, S19 (RT), S19b (RT). No side slot; only
  bare, `Homogeneous`, generalized `(a, b)`, and the generalized-homogeneous
  form (plus the tensor-second-element traps).
- `svd`: S1, S17, S24*, S25*. Bare `a` and `(a, bool)`; the builder and built
  record are accepted on `DeviceBLAS` only. No `EigSide`, `Homogeneous`, `b`,
  `rtol`, `()`, `None` or `(a, b, rcond)` forms.
- `svdvals`: S1, S24*, S25*. Bare `a` and the builder/record with
  `full_matrices = None`; `(a, bool)` is rejected. See 3.5.
- `lstsq`: S9, S9v, S23, S23v (plus S19/S19b as RT traps). Both matrix RHS and
  vector RHS; optional `rcond`, which must be a scalar of the input's real type
  (`1e-8_f64` and an untyped `1e-8` both ran; `(a, b, None::<f64>)` and
  `(a, b, 1e-8_f32)` fail to compile with E0277 — see the follow-up probe in
  3.6). Bare `a` is rejected; there is no `bool`/side/`Homogeneous` form.
- `matrix_rank`: S1, S18, S19, S19b, S20, S21. Bare `a`, a single `rtol`
  (`1e-8_f64`), a 0-D array, a batch array, `()` and `None`; no `(a, atol,
  rtol)`, no bool, no `(a, b)`.
- `pinv`: S1, S22. Bare `a`, or `(a, 1e-8_f64, 1e-8_f64)`. A single tolerance
  `(a, 1e-8_f64)` is **not** accepted on OpenBLAS (unlike Faer); see 3.6.
- `schur`: S1 only. Bare `a`; every tuple spelling fails to compile.

### 3.3 `DeviceFaer` — full matrix

| Form | `eig` | `eigvals` | `svd` | `svdvals` | `lstsq` | `matrix_rank` | `pinv` | `schur` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bare `a` | OK | OK | OK | OK | FAIL | OK | OK | FAIL |
| `(a, EigSide)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, &str)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, FlagSide)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, EigSide, Homogeneous)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, &str, Homogeneous)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, FlagSide, Homogeneous)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, Homogeneous)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b_vector)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, EigSide)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, &str)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, FlagSide)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, Homogeneous)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, EigSide, Homogeneous)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, &str, Homogeneous)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b, FlagSide, Homogeneous)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, bool)` | FAIL | FAIL | OK | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, rtol scalar)` | FAIL | FAIL | FAIL | FAIL | FAIL | OK | OK | FAIL |
| `(a, rtol 0-d array)` | FAIL | FAIL | FAIL | FAIL | FAIL | OK | OK | FAIL |
| `(batch, rtol array)` | FAIL | FAIL | FAIL | FAIL | FAIL | OK | OK | FAIL |
| `(a, ())` | FAIL | FAIL | FAIL | FAIL | FAIL | OK | OK | FAIL |
| `(a, None)` | FAIL | FAIL | FAIL | FAIL | FAIL | OK | OK | FAIL |
| `(a, atol, rtol)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | OK | FAIL |
| `(a, b, rcond)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `(a, b_vector, rcond)` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `SVDArgs` builder | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| `SVDArgs_` built record | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |

Accepted spellings per family on `DeviceFaer`:

- `eig`: S1 only (bare `a`). No side, no `Homogeneous`, no generalized form, no
  mutable input, no builder (see 3.7 for the full `EigAPI` error).
- `eigvals`: S1 only.
- `svd`: S1 and S17 (`(a, bool)`); no builder and no built `SVDArgs_` record, no
  other tuple form.
- `svdvals`: S1 only; `(a, bool)` is rejected, and the builder/record are
  rejected.
- `lstsq`: **no form** — all 28 spellings fail to compile, including bare `a`.
- `matrix_rank`: S1, S18, S19, S19b, S20, S21 — same tolerance surface as
  OpenBLAS.
- `pinv`: S1, S18, S19, S19b, S20, S21, S22 — bare, a single tolerance
  (scalar/0-D array/batch array/`()`/`None`), and the two-tolerance form.
  This is the one family where Faer accepts a single-argument tolerance form
  while OpenBLAS does not.
- `schur`: **no form** — all 28 spellings fail to compile.

Faer input-kind rule: for `eig`, `eigvals`, `svd`, `svdvals`, `matrix_rank` and
`pinv`, `&a`, `a.view()` and owned `a` compile and run; `m.view_mut()` fails to
compile (no `TensorMut` impl). `lstsq` and `schur` have no Faer impl at all.

### 3.4 Tensor-as-second-element traps (`eig`, `eigvals`, `lstsq`)

Rows S9, S9v, S19 and S19b place a tensor in the second position. For `eig` and
`eigvals`, the generalized `(a, b)` impl accepts **any** tensor as `b`, so these
compile; for `lstsq`, `(a, b)` accepts a tensor RHS. They are not tolerance
spellings:

| Probe (`DeviceOpenBLAS`) | Compiles as | Runtime result |
| --- | --- | --- |
| `eig_f((&a, &bvec))` (S9v) | generalized `b` (1-D) | `InvalidLayout` `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim` |
| `eig_f((&a, arr0))` (S19) | generalized `b` (0-D) | same, `got 0` |
| `eig_f((&batch, arr))` (S19b) | generalized `b` (1-D, batch `a`) | same, `got 1` |
| `eigvals_f((&a, &bvec))` (S9v) | generalized `b` (1-D) | same, `got 1` |
| `eigvals_f((&a, arr0))` (S19) | generalized `b` (0-D) | same, `got 0` |
| `eigvals_f((&batch, arr))` (S19b) | generalized `b` (1-D) | same, `got 1` |
| `lstsq_f((&a, arr0))` (S19) | least-squares RHS `b` (0-D) | `InvalidLayout` `lstsq: b must have at least 1 dimension : ndim_b >= 1` |
| `lstsq_f((&batch, arr))` (S19b) | least-squares RHS `b` (rank 1) | `InvalidLayout` `lstsq: b must be (..., M, K) or (..., M) for a's rank, got b of rank 1 for a of rank 3 : matches!(inner_ndim_b, Some(1..=2))` |

Consequences for docstrings:

- Do not claim `eig((a, rtol))`/`eig((batch, rtol))` or the analogous `eigvals`
  forms are rejected at compile time: on OpenBLAS they compile and fail at run
  time because the second element is taken as `b`.
- `(a, b_vector)` is likewise not a form of `eig`/`eigvals`; it compiles as a
  generalized call with a 1-D `b` and errors at run time.
- For `lstsq`, `(a, tolerance)` is compiled as `(a, b)`; with a 1-D tolerance
  that happens to be a valid vector RHS it would solve the system, not treat the
  value as `rcond` (with the 0-D probe it is a runtime `InvalidLayout`).
- On `DeviceFaer` all of these fail to compile (no generalized/least-squares
  forms), which matches the E0277 messages in section 3.7.

### 3.5 `SVDArgs` / `SVDArgs_` on OpenBLAS: runtime constraints

The builder and built-record rows are only accepted for `svd` and `svdvals` on
`DeviceBLAS` (S24/S25). On `DeviceFaer` they fail to compile (the help text says
`SVDAPI<DeviceOpenBLAS>`/`SVDvalsAPI<DeviceOpenBLAS>` are implemented for the
builder, but the Faer device is not). On OpenBLAS the fields decide the runtime
outcome; exact observed results:

| Call | Outcome |
| --- | --- |
| `svd_f(SVDArgs::default().a(a.view()))` | OK (`full_matrices` defaults to `Some(true)`, driver default) |
| `svd_f(SVDArgs::default().a(a.view()).full_matrices(false))` | OK |
| `svd_f(SVDArgs::default().a(a.view()).full_matrices(None))` | runtime `InvalidValue`: `` `svd` must compute UV. Refer to `svdvals` if UV is not required. : args.full_matrices.is_some() `` (source prefix `crates-device/rstsr-openblas/src/linalg_auto_impl/svd.rs:142`) |
| built `SVDArgs_` record with `full_matrices=None` | same `InvalidValue` |
| `svd_f(SVDArgs::default().a(a.view()).driver("gesdd"))` | OK |
| `svd_f(SVDArgs::default().a(a.view()).driver("gesvd"))` | OK |
| `svd_f(SVDArgs::default().a(a.view()).driver("bogus"))` | runtime `InvalidValue`: `"driver" = "bogus"` (`rstsr-linalg-traits/src/ref_impl_blas.rs:2044`) |
| `svdvals_f(SVDArgs::default().a(a.view()))` | runtime `InvalidValue`: `` `svdvals` must not compute UV. Refer to `svd` if UV is required. : args.full_matrices.is_none() `` (`.../linalg_auto_impl/svdvals.rs:100`) |
| `svdvals_f(SVDArgs::default().a(a.view()).full_matrices(None))` | OK |
| built `SVDArgs_` record with `full_matrices=None` | OK |
| built `SVDArgs_` record with `full_matrices=false` | same `svdvals` `InvalidValue` |
| `svdvals_f(SVDArgs::default().a(a.view()).full_matrices(None).driver("gesvd"))` | OK |
| `svdvals_f(SVDArgs::default().a(a.view()).full_matrices(None).driver("bogus"))` | runtime `InvalidValue`: `"driver" = "bogus"` (`ref_impl_blas.rs:2044`) |

So the builder/record spelling **compiles** on OpenBLAS for both `svd` and
`svdvals`, but a docstring must not say it "works" without the required
`full_matrices` choice: `svd` refuses `None`, `svdvals` refuses `Some(_)`.

### 3.6 Tolerance spellings (`matrix_rank` and `pinv`)

- `matrix_rank` on **both** devices accepts `(a, rtol)` with a scalar of the
  input's real type (`1e-8` or `1e-8_f64` for an `f64` input), a 0-D array, a
  batch array, `()`, or `None`; bare `a` uses the default. Here `None` is
  `Option<()>` (the conversion is `From<Option<()>>`): an untyped `None` works,
  while `None::<f64>` or `Some(1e-8)` fails to compile, and `1e-8_f32` on an
  `f64` input fails too. It does **not** accept `(a, atol, rtol)`, `(a, bool)`
  or `(a, b)`.
- `pinv` differs by device:
  - `DeviceOpenBLAS`: bare `a` or `(a, atol, rtol)`; `(a, rtol)` alone fails to
    compile (`E0277` for `(&Tensor<DeviceOpenBLAS>, f64)`; the rustc help lists
    the Faer single-tolerance impls and the OpenBLAS two-tolerance impls).
    Both tolerances must be scalars of the input's real type: `(a, 1e-8_f32,
    1e-8_f32)` fails on an `f64` input, as do `(a, None::<f64>, None::<f64>)`
    and `(a, Some(1e-8), Some(1e-8))`.
  - `DeviceFaer`: bare `a`, `(a, rtol)` (scalar, 0-D array, batch array, `()` or
    `None` as `Option<()>`), **and** `(a, atol, rtol)`; the same scalar-type and
    `None`/`Some` rules apply.
- Neither device accepts `(a, bool)` for `matrix_rank` or `pinv`.

**Follow-up probe (10 forms, one compile; `/tmp/l2d_chk.log`).** To pin the
tolerance type rules above I compiled one extra file with an `f64` 2x2 input on
OpenBLAS: `lstsq((a, b, None::<f64>))` E0277, `lstsq((a, b, 1e-8_f32))` E0277,
`lstsq((a, b, 1e-8_f64))` OK, `matrix_rank((a, 1e-8_f32))` E0277,
`matrix_rank((a, Some(1e-8_f64)))` E0277, `matrix_rank((a, &b))` E0277,
`pinv((a, 1e-8_f32, 1e-8_f32))` E0277, `pinv((a, None::<f64>, None::<f64>))`
E0277, `pinv((a, Some(1e-8_f64), Some(1e-8_f64)))` E0277, `pinv((a, &b))` E0277
(9 rejected, 1 accepted; all rejections E0277). The typed `None` failures are
why the probe rows use untyped `None`; the accepted forms are
`From<Option<()>>`, not `Option<f64>`.

### 3.7 Compiler error text (representative full blocks)

All 382 rejected form probes, the 30 rejected input-kind probes and the 9
rejected follow-up tolerance probes failed
with `E0277: the trait bound ... is not satisfied`; no other error code
appeared. The exact trait named is the family's `...API<_>` trait:

| Family | Trait in the E0277 message |
| --- | --- |
| `eig` | `EigAPI<_>` |
| `eigvals` | `EigvalsAPI<_>` |
| `svd` | `SVDAPI<_>` |
| `svdvals` | `SVDvalsAPI<_>` |
| `lstsq` | `LstsqAPI<_>` |
| `matrix_rank` | `MatrixRankAPI<_>` |
| `pinv` | `PinvAPI<_>` |
| `schur` | `SchurAPI<_>` |

The failing tuple/type is shown in the first line, e.g.
`(&TensorBase<Storage<_, f64, _>, [usize; 2]>, bool): EigAPI<_>`.
`(a, None)` reports `Option<_>` in that position (still E0277, not an inference
error). The `help:` block lists the impls that do exist, which is how the
device split is visible: on `DeviceFaer` the help lists only the OpenBLAS
impls for `schur`/`lstsq`, only the bare/limited impls for
`eig`/`eigvals`/`svd`/`svdvals`, and both devices for `matrix_rank`/`pinv`.

For the deliverable's key claim — **no `schur` on Faer** — the complete compiler
output for `schur_f(&a)` on `DeviceFaer` is:

```text
error[E0277]: the trait bound `&TensorBase<Storage<DataOwned<_>, f64, _>, [usize; 2]>: SchurAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2d_neg.rs:188:37
    |
188 |         let _ = rt::linalg::schur_f(&a); // PROBE S1 bare
    |                 ------------------- ^^ the trait `SchurAPI<_>` is not implemented for `&TensorBase<Storage<DataOwned<Vec<f64>>, f64, DeviceFaer>, [usize; 2]>`
    |                 |
    |                 required by a bound introduced by this call
    |
help: the following other types implement trait `SchurAPI<Inp>`
   --> crates-device/rstsr-openblas/src/linalg_auto_impl/schur.rs:79:1
    |
 79 | / impl<ImplType> SchurAPI<DeviceBLAS> for Tr
 80 | | where
 81 | |     T: BlasFloat,
 82 | |     D: DimAPI,
 83 | |     DeviceBLAS: LapackDriverAPI<T>,
    | |                                   ^
    | |                                   |
    | |                                   `&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceOpenBLAS>, D>`
    | |                                   `TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, D>`
    | |___________________________________`TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceOpenBLAS>, D>`
    |                                     `TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceOpenBLAS>, D>`
note: required by a bound in `rstsr::prelude::linalg::schur_f`
   --> rstsr-linalg-traits/src/traits_def.rs:117:5
    |
117 |      [SchurAPI          ] [schur           ] [schur_f           ] [];
    |  _____^
118 | |    [SLogDetAPI        ] [slogdet         ] [slogdet_f         ] [#[doc = "Computes the sign and the natural logarithm of the abso...
119 | |    [SinhmAPI          ] [sinhm           ] [sinhm_f           ] [];
120 | |    [SinmAPI           ] [sinm            ] [sinm_f            ] [];
...   |
133 | |     where
134 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `schur_f`
    = note: the full name for the type has been written to '/home/a/rstsr_pack/rstsr/target/release/build/rstsr-linalg-traits/a0edd725ce6c01aa/out/tmp_l2d_neg-a0edd725ce6c01aa.long-type-9699999022606968075.txt'
    = note: consider using `--verbose` to print the full type name to the console

For more information about this error, try `rustc --explain E0277`.
```

A near-miss on OpenBLAS (a tuple argument) shows the only `SchurAPI` impl is the
bare `a` form for `DeviceBLAS`:

```text
error[E0277]: the trait bound `(&TensorBase<Storage<_, f64, _>, [usize; 2]>, _): SchurAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2d_neg.rs:68:37
    |
 68 |         let _ = rt::linalg::schur_f((&a, &b)); // PROBE S9 (a, b)
    |                 ------------------- ^^^^^^^^ the trait `SchurAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, [usize; 2]>, _)`
    |                 |
    |                 required by a bound introduced by this call
    |
help: the following other types implement trait `SchurAPI<Inp>`
   --> crates-device/rstsr-openblas/src/linalg_auto_impl/schur.rs:79:1
    |
 79 | / impl<ImplType> SchurAPI<DeviceBLAS> for Tr
 80 | | where
 81 | |     T: BlasFloat,
 82 | |     D: DimAPI,
 83 | |     DeviceBLAS: LapackDriverAPI<T>,
    | |                                   ^
    | |                                   |
    | |                                   `&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceOpenBLAS>, D>`
    | |                                   `TensorBase<Storage<DataMut<'a, <_ as DeviceRawAPI<T>>::Raw>, T, _>, D>`
    | |___________________________________`TensorBase<Storage<DataOwned<<_ as DeviceRawAPI<T>>::Raw>, T, _>, D>`
    |                                     `TensorBase<Storage<DataRef<'a, <_ as DeviceRawAPI<T>>::Raw>, T, _>, D>`
note: required by a bound in `rstsr::prelude::linalg::schur_f`
   --> rstsr-linalg-traits/src/traits_def.rs:117:5
    |
117 |      [SchurAPI          ] [schur           ] [schur_f           ] [];
    |  _____^
118 | |    [SLogDetAPI        ] [slogdet         ] [slogdet_f         ] [#[doc = "Computes the sign and the natural logarithm of the abso...
119 | |    [SinhmAPI          ] [sinhm           ] [sinhm_f           ] [];
120 | |    [SinmAPI           ] [sinm            ] [sinm_f            ] [];
...   |
133 | |     where
134 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `schur_f`
    = note: the full name for the type has been written to '/home/a/rstsr_pack/rstsr/target/release/build/rstsr-linalg-traits/a0edd725ce6c01aa/out/tmp_l2d_neg-a0edd725ce6c01aa.long-type-11212999349784484028.txt'
    = note: consider using `--verbose` to print the full type name to the console
```

`lstsq` has no Faer form at all; the complete error for `lstsq_f((&a, &b))` on
`DeviceFaer`:

```text
error[E0277]: the trait bound `(&TensorBase<Storage<_, f64, _>, [usize; 2]>, _): LstsqAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2d_neg.rs:228:37
    |
228 |         let _ = rt::linalg::lstsq_f((&a, &b)); // PROBE S9 (a, b)
    |                 ------------------- ^^^^^^^^ the trait `LstsqAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, [usize; 2]>, _)`
    |                 |
    |                 required by a bound introduced by this call
    |
    = help: the following other types implement trait `LstsqAPI<Inp>`:
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, &TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (&TensorBase<Storage<R1, T, DeviceOpenBLAS>, D1>, TensorBase<_, D2>)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, D1>, &_)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, D1>, _)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, D1>, _)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, D1>, _)
            and 24 others
note: required by a bound in `rstsr::prelude::linalg::lstsq_f`
   --> rstsr-linalg-traits/src/traits_def.rs:108:5
    |
108 |      [LstsqAPI          ] [lstsq           ] [lstsq_f           ] [];
    |  _____^
109 | |    [LuAPI             ] [lu              ] [lu_f             ] [#[doc = "Computes the LU decomposition with partial pivoting of a...
110 | |    [LuFactorAPI       ] [lu_factor       ] [lu_factor_f       ] [#[doc = "Computes the packed LU factorization with partial pivot...
111 | |    [LuSolveAPI        ] [lu_solve        ] [lu_solve_f        ] [#[doc = "Solves a linear system from an LU factorization produce...
...   |
133 | |     where
134 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `lstsq_f`
    = note: the full name for the type has been written to '/home/a/rstsr_pack/rstsr/target/release/build/rstsr-linalg-traits/a0edd725ce6c01aa/out/tmp_l2d_neg-a0edd725ce6c01aa.long-type-9582627859188685536.txt'
    = note: consider using `--verbose` to print the full type name to the console
```

`SVDArgs` builder on `DeviceFaer` (the builder is OpenBLAS-only):

```text
error[E0277]: the trait bound `SVDArgs_Builder<'_, rstsr::prelude::DeviceFaer, f64>: SVDAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2d_neg.rs:318:35
    |
318 |         let _ = rt::linalg::svd_f(SVDArgs::default().a(a.view())); // PROBE S24 SVDArgs builder
    |                 ----------------- ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the trait `SVDAPI<_>` is not implemented for `SVDArgs_Builder<'_, rstsr::prelude::DeviceFaer, f64>`
    |                 |
    |                 required by a bound introduced by this call
    |
help: the trait `SVDAPI<_>` is not implemented for `SVDArgs_Builder<'_, rstsr::prelude::DeviceFaer, f64>`
      but trait `SVDAPI<rstsr::prelude::DeviceOpenBLAS>` is implemented for `SVDArgs_Builder<'_, rstsr::prelude::DeviceOpenBLAS, _>`
   --> crates-device/rstsr-openblas/src/linalg_auto_impl/svd.rs:123:1
    |
123 | / impl<'a, T> SVDAPI<DeviceBLAS> for SVDArgs<'a, DeviceBLAS, T>
124 | | where
125 | |     T: BlasFloat,
126 | |     DeviceBLAS: LapackDriverAPI<T>,
    | |___________________________________^
    = help: for that trait implementation, expected `rstsr::prelude::DeviceOpenBLAS`, found `rstsr::prelude::DeviceFaer`
note: required by a bound in `rstsr::prelude::linalg::svd_f`
   --> rstsr-linalg-traits/src/traits_def.rs:125:5
    |
125 |      [SVDAPI            ] [svd             ] [svd_f             ] [];
    |  _____^
126 | |    [SVDvalsAPI        ] [svdvals         ] [svdvals_f         ] [];
127 | |    [TanhmAPI          ] [tanhm           ] [tanhm_f           ] [];
128 | |    [TanmAPI           ] [tanm            ] [tanm_f            ] [];
...   |
133 | |     where
134 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `svd_f`
```

`svdvals` builder on `DeviceFaer`:

```text
error[E0277]: the trait bound `SVDArgs_Builder<'_, rstsr::prelude::DeviceFaer, f64>: SVDvalsAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2d_neg.rs:318:39
    |
318 |         let _ = rt::linalg::svdvals_f(SVDArgs::default().a(a.view())); // PROBE S24 SVDArgs builder
    |                 --------------------- ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ the trait `SVDvalsAPI<_>` is not implemented for `SVDArgs_Builder<'_, rstsr::prelude::DeviceFaer, f64>`
    |                 |
    |                 required by a bound introduced by this call
    |
help: the trait `SVDvalsAPI<_>` is not implemented for `SVDArgs_Builder<'_, rstsr::prelude::DeviceFaer, f64>`
      but trait `SVDvalsAPI<rstsr::prelude::DeviceOpenBLAS>` is implemented for `SVDArgs_Builder<'_, rstsr::prelude::DeviceOpenBLAS, _>`
   --> crates-device/rstsr-openblas/src/linalg_auto_impl/svdvals.rs:81:1
    |
 81 | / impl<'a, T> SVDvalsAPI<DeviceBLAS> for SVDArgs<'a, DeviceBLAS, T>
 82 | | where
 83 | |     T: BlasFloat,
 84 | |     DeviceBLAS: LapackDriverAPI<T>,
    | |___________________________________^
    = help: for that trait implementation, expected `rstsr::prelude::DeviceOpenBLAS`, found `rstsr::prelude::DeviceFaer`
note: required by a bound in `rstsr::prelude::linalg::svdvals_f`
   --> rstsr-linalg-traits/src/traits_def.rs:126:5
    |
126 |      [SVDvalsAPI        ] [svdvals         ] [svdvals_f         ] [];
    |  _____^
127 | |    [TanhmAPI          ] [tanhm           ] [tanhm_f           ] [];
128 | |    [TanmAPI           ] [tanm            ] [tanm_f            ] [];
129 | |    [VectorNormAPI     ] [vector_norm     ] [vector_norm_f     ] [#[doc = "Computes the vector norm of a tensor along the chosen a...
...   |
133 | |     where
134 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `svdvals_f`
```

`eig` non-bare form on `DeviceFaer`:

```text
error[E0277]: the trait bound `(&TensorBase<Storage<DataOwned<_>, f64, _>, [usize; 2]>, _): EigAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2d_neg.rs:193:35
    |
193 |         let _ = rt::linalg::eig_f((&a, EigSide::Right)); // PROBE S2 (a, EigSide)
    |                 ----------------- ^^^^^^^^^^^^^^^^^^^^ the trait `EigAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, [usize; 2]>, _)`
    |                 |
    |                 required by a bound introduced by this call
    |
    = help: the following other types implement trait `EigAPI<Inp>`:
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, D>, &str)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, D>, FlagSide)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, D>, EigSide)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, D>, Homogeneous)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, &TensorBase<_, DB>)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, TensorBase<_, DB>)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, TensorBase<_, DB>)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, TensorBase<_, DB>)
            and 148 others
note: required by a bound in `rstsr::prelude::linalg::eig_f`
   --> rstsr-linalg-traits/src/traits_def.rs:98:5
    |
 98 |      [EigAPI            ] [eig             ] [eig_f             ] [];
    |  _____^
 99 | |    [EighAPI           ] [eigh            ] [eigh_f            ] [#[doc = "Returns the eigenvalues and eigenvectors of a real symm...
100 | |    [EigvalsAPI        ] [eigvals         ] [eigvals_f         ] [];
101 | |    [EigvalshAPI       ] [eigvalsh        ] [eigvalsh_f        ] [#[doc = "Returns the eigenvalues of a real symmetric or complex ...
...   |
133 | |     where
134 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `eig_f`
    = note: the full name for the type has been written to '/home/a/rstsr_pack/rstsr/target/release/build/rstsr-linalg-traits/a0edd725ce6c01aa/out/tmp_l2d_neg-a0edd725ce6c01aa.long-type-8638290630670726534.txt'
    = note: consider using `--verbose` to print the full type name to the console
```

`eigvals` `Homogeneous` form on `DeviceFaer`:

```text
error[E0277]: the trait bound `(&TensorBase<Storage<_, f64, _>, [usize; 2]>, _): EigvalsAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2d_neg.rs:223:39
    |
223 |         let _ = rt::linalg::eigvals_f((&a, Homogeneous)); // PROBE S8 (a, Homogeneous)
    |                 --------------------- ^^^^^^^^^^^^^^^^^ the trait `EigvalsAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, [usize; 2]>, _)`
    |                 |
    |                 required by a bound introduced by this call
    |
    = help: the following other types implement trait `EigvalsAPI<Inp>`:
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, D>, Homogeneous)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, &TensorBase<_, DB>)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, TensorBase<_, DB>)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, TensorBase<_, DB>)
              (&TensorBase<Storage<Ra, T, DeviceOpenBLAS>, DA>, TensorBase<_, DB>)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, D>, _)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, DA>, &_)
              (TensorBase<Storage<DataMut<'_, Vec<T>>, T, DeviceOpenBLAS>, DA>, _)
            and 28 others
note: required by a bound in `rstsr::prelude::linalg::eigvals_f`
   --> rstsr-linalg-traits/src/traits_def.rs:100:5
    |
100 |      [EigvalsAPI        ] [eigvals         ] [eigvals_f         ] [];
    |  _____^
101 | |    [EigvalshAPI       ] [eigvalsh        ] [eigvalsh_f        ] [#[doc = "Returns the eigenvalues of a real symmetric or complex ...
102 | |    [ExpmAPI           ] [expm            ] [expm_f            ] [];
103 | |    [FractionalMatrixPowerAPI] [fractional_matrix_power] [fractional_matrix_power_f] [];
...   |
133 | |     where
134 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `eigvals_f`
    = note: the full name for the type has been written to '/home/a/rstsr_pack/rstsr/target/release/build/rstsr-linalg-traits/a0edd725ce6c01aa/out/tmp_l2d_neg-a0edd725ce6c01aa.long-type-3148661416372717986.txt'
    = note: consider using `--verbose` to print the full type name to the console
```

`pinv` single-tolerance form on `DeviceOpenBLAS`:

```text
error[E0277]: the trait bound `(&TensorBase<Storage<_, f64, _>, [usize; 2]>, f64): PinvAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2d_neg.rs:118:36
    |
118 |         let _ = rt::linalg::pinv_f((&a, 1e-8_f64)); // PROBE S18 (a, rtol scalar)
    |                 ------------------ ^^^^^^^^^^^^^^ the trait `PinvAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, [usize; 2]>, f64)`
    |                 |
    |                 required by a bound introduced by this call
    |
    = help: the following other types implement trait `PinvAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, A)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceOpenBLAS>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceOpenBLAS>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceOpenBLAS>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceOpenBLAS>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceOpenBLAS>, D>, _, _)` implements `PinvAPI<rstsr::prelude::DeviceOpenBLAS>`
note: required by a bound in `rstsr::prelude::linalg::pinv_f`
   --> rstsr-linalg-traits/src/traits_def.rs:115:5
    |
115 |      [PinvAPI           ] [pinv            ] [pinv_f            ] [];
    |  _____^
116 | |    [QrAPI             ] [qr              ] [qr_f              ] [#[doc = "Computes the QR factorization of a matrix, or of every ...
117 | |    [SchurAPI          ] [schur           ] [schur_f           ] [];
118 | |    [SLogDetAPI        ] [slogdet         ] [slogdet_f         ] [#[doc = "Computes the sign and the natural logarithm of the abso...
...   |
133 | |     where
134 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `pinv_f`
    = note: the full name for the type has been written to '/home/a/rstsr_pack/rstsr/target/release/build/rstsr-linalg-traits/a0edd725ce6c01aa/out/tmp_l2d_neg-a0edd725ce6c01aa.long-type-14687537959647008696.txt'
    = note: consider using `--verbose` to print the full type name to the console
```

`matrix_rank` `(a, bool)` (fails on both devices; the block shown is from the
Faer module; the help lists both devices' `(a, A)` impls):

```text
error[E0277]: the trait bound `(&TensorBase<Storage<_, f64, _>, [usize; 2]>, bool): MatrixRankAPI<_>` is not satisfied
   --> rstsr-linalg-traits/tests/tmp_l2d_neg.rs:273:43
    |
273 |         let _ = rt::linalg::matrix_rank_f((&a, true)); // PROBE S17 (a, bool)
    |                 ------------------------- ^^^^^^^^^^ the trait `MatrixRankAPI<_>` is not implemented for `(&TensorBase<Storage<DataOwned<Vec<f64>>, f64, _>, [usize; 2]>, bool)`
    |                 |
    |                 required by a bound introduced by this call
    |
    = help: the following other types implement trait `MatrixRankAPI<Inp>`:
              `(&TensorBase<rstsr_core::storage::device::Storage<R, T, rstsr::prelude::DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(&TensorBase<Storage<R, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataOwned<Vec<T>>, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceFaer>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceFaer>`
              `(TensorBase<Storage<DataRef<'_, Vec<T>>, T, DeviceOpenBLAS>, D>, A)` implements `MatrixRankAPI<rstsr::prelude::DeviceOpenBLAS>`
note: required by a bound in `rstsr::prelude::linalg::matrix_rank_f`
   --> rstsr-linalg-traits/src/traits_def.rs:114:5
    |
114 |      [MatrixRankAPI     ] [matrix_rank     ] [matrix_rank_f     ] [];
    |  _____^
115 | |    [PinvAPI           ] [pinv            ] [pinv_f            ] [];
116 | |    [QrAPI             ] [qr              ] [qr_f              ] [#[doc = "Computes the QR factorization of a matrix, or of every ...
117 | |    [SchurAPI          ] [schur           ] [schur_f           ] [];
...   |
133 | |     where
134 | |         Args: LinalgAPI<Inp>,
    | |____________________________^ required by this bound in `matrix_rank_f`
    = note: the full name for the type has been written to '/home/a/rstsr_pack/rstsr/target/release/build/rstsr-linalg-traits/a0edd725ce6c01aa/out/tmp_l2d_neg-a0edd725ce6c01aa.long-type-14014453021458893264.txt'
    = note: consider using `--verbose` to print the full type name to the console
```

Per-form first lines (with the exact `...API<_>` trait and tuple type) for every
failing cell are in `/tmp/l2d_neg_<family>.parsed`; the full compiler output is
in `/tmp/l2d_neg_<family>.log`. The probe source lines are quoted in the errors,
so each block identifies its spelling (e.g. `// PROBE S2 (a, EigSide)`).

### 3.8 Input-kind inventory (ownership spellings; not in the prompt list, but relevant to docs)

To document "which inputs are consumed as scratch", I probed `&a`, `a.view()`,
`m.view_mut()` and owned `a` for the primary operand (with the minimal valid
form of each family), and `&b`, `b.view()`, `bm.view_mut()`, owned `b` for the
generalized `eig`/`eigvals` and for `lstsq`. 88 probes; 58 compiled and all 58
ran OK; 30 were rejected with E0277 (no runtime failures).

| Input | `eig` | `eigvals` | `svd` | `svdvals` | `lstsq` | `matrix_rank` | `pinv` | `schur` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `&a` | OK | OK | OK | OK | OK | OK | OK | OK |
| `a.view()` | OK | OK | OK | OK | OK | OK | OK | OK |
| `m.view_mut()` | OK | OK | FAIL | FAIL | OK | FAIL | FAIL | OK |
| owned `a` | OK | OK | OK | OK | OK | OK | OK | OK |
| `&b` | OK | OK | – | – | OK | – | – | – |
| `b.view()` | OK | OK | – | – | OK | – | – | – |
| `bm.view_mut()` | OK | OK | – | – | OK | – | – | – |
| owned `b` | OK | OK | – | – | OK | – | – | – |

| Input | `eig` | `eigvals` | `svd` | `svdvals` | `lstsq` | `matrix_rank` | `pinv` | `schur` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `&a` | OK | OK | OK | OK | FAIL | OK | OK | FAIL |
| `a.view()` | OK | OK | OK | OK | FAIL | OK | OK | FAIL |
| `m.view_mut()` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| owned `a` | OK | OK | OK | OK | FAIL | OK | OK | FAIL |
| `&b` | FAIL | FAIL | – | – | FAIL | – | – | – |
| `b.view()` | FAIL | FAIL | – | – | FAIL | – | – | – |
| `bm.view_mut()` | FAIL | FAIL | – | – | FAIL | – | – | – |
| owned `b` | FAIL | FAIL | – | – | FAIL | – | – | – |

Notable pointer from this table: `svd`, `svdvals`, `matrix_rank` and `pinv` have
**no mutable (`TensorMut`) input form on either device**, while `eig`,
`eigvals`, `lstsq`, `schur` accept `m.view_mut()` on OpenBLAS. Faer has no
mutable form for any family. This matches the source tables; docs should not
promise a mutable spelling for `svd`/`svdvals`/`matrix_rank`/`pinv`.

### 3.9 Where the accepted forms are implemented (source check)

- `eig`: 16 impl blocks in `src/blas_impl/eig.rs` (side x str/flag/enum,
  `Homogeneous`, generalized, combined; inputs `&TensorAny`, `TensorView`,
  `TensorMut`, `Tensor`; bidirectional combo; each tuple impl delegates to
  `(Tr, EigSide)`), 1 in `src/faer_impl/eig.rs` (bare only).
- `eigvals`: 4 impl blocks in `src/blas_impl/eigvals.rs` (bare, `Homogeneous`,
  generalized `(a, b)` and `(a, b, Homogeneous)`, each expanded over the 16
  input-kind combinations), 1 in `src/faer_impl/eigvals.rs` (bare only).
- `svd`: 5 impl blocks in `src/blas_impl/svd.rs` (bare, `(a, bool)`, `SVDArgs`
  builder and `SVDArgs_` record; no `TensorMut` and no `b`/side/rtol), 2 in
  `src/faer_impl/svd.rs` (bare and `(a, bool)`).
- `svdvals`: 4 impl blocks in `src/blas_impl/svdvals.rs` (bare, builder/record;
  no `(a, bool)`), 1 in `src/faer_impl/svdvals.rs` (bare only).
- `lstsq`: 2 impl blocks in `src/blas_impl/lstsq.rs` (tuple `(a, b)` and
  `(a, b, rcond)` over the input-kind combinations; RHS rank 1 or 2); no
  `src/faer_impl/lstsq.rs`.
- `matrix_rank`: 2 impl blocks in each of `src/blas_impl/matrix_rank.rs` and
  `src/faer_impl/matrix_rank.rs` (bare and `(a, A)` with
  `A: Into<MatrixRankRtol>`; no `TensorMut`).
- `pinv`: 4 impl blocks in `src/blas_impl/pinv.rs` (bare, `(a, atol, rtol)`),
  3 in `src/faer_impl/pinv.rs` (bare, `(a, A)` with `A: Into<PinvRtol>`,
  `(a, atol, rtol)`).
- `schur`: 1 impl block in `src/blas_impl/schur.rs` (bare `a` over
  `&TensorAny`, `TensorView`, `TensorMut`, `Tensor`); 0 in `src/faer_impl/`;
  no CUDA/HIP file.

## 4. Per-family notes for the writer

**`eig`** — OpenBLAS: bare, all side spellings (`EigSide`, `&str`, `FlagSide`),
`Homogeneous`, generalized `(a, b)` (matrix `b`), and the combined forms; all
four input kinds (`&a`, `a.view()`, `m.view_mut()`, owned `a`) and all four
`b` kinds compile. Faer: bare only, read-only/owned inputs; no side, no
`Homogeneous`, no generalized, no mutable input. `(a, bool)`, `(a, rtol)`,
`(a, ())`, `(a, None)`, `(a, atol, rtol)`, `(a, b, rcond)` do not compile on
either device. Traps: S9v/S19/S19b compile via generalized `(a, b)` and fail at
run time (3.4).

**`eigvals`** — OpenBLAS: bare, `(a, Homogeneous)`, `(a, b)`,
`(a, b, Homogeneous)`; all four input kinds for both operands. Faer: bare only.
No side slot on either device; all side spellings fail to compile. Traps:
S9v/S19/S19b as for `eig`.

**`svd`** — OpenBLAS: bare, `(a, bool)` (`full_matrices`), `SVDArgs` builder and
built `SVDArgs_` record; `&a`, `a.view()`, owned `a` (no `m.view_mut()`). Faer:
bare and `(a, bool)`, no builder/record, no mutable input. Runtime refusals for
the builder/record fields are in 3.5; `full_matrices` defaults to `Some(true)`
on the builder, which `svd` accepts.

**`svdvals`** — OpenBLAS: bare, builder/record only with `full_matrices = None`
(the builder default `Some(true)` and a record with `false` are runtime
`InvalidValue`s); `(a, bool)` fails to compile. Faer: bare only (`(a, bool)`,
builder and record all fail to compile). Same no-`TensorMut` rule.

**`lstsq`** — OpenBLAS only. Accepted: `(a, b)` and `(a, b, rcond)` with `b`
matrix (`M x K`) or vector (`M`), for all four input kinds of `a` and all four
of `b`; `rcond` accepts `1e-8_f64` and a bare `1e-8` literal. Bare `a` fails;
`(a, b, None::<f64>)` fails; `(a, true)`, side/`Homogeneous` fail. Faer: nothing
compiles.

**`matrix_rank`** — Both devices: bare, `(a, rtol)` with scalar / 0-D array /
batch array / `()` / `None` (as `Option<()>`); read-only/view/owned `a`; no
`m.view_mut()`. `(a, atol, rtol)`, `(a, bool)`, `(a, b)` fail on both devices;
`Some(tol)`, typed `None::<f64>` and a scalar of the wrong real type fail too.

**`pinv`** — OpenBLAS: bare or `(a, atol, rtol)`; read-only/view/owned `a`; no
`m.view_mut()`. Faer: bare, `(a, rtol)` (scalar/0-D/batch array/`()`/`None` as
`Option<()>`), and `(a, atol, rtol)`; read-only/view/owned `a`. A
single-tolerance form is Faer-only; do not write `pinv((a, tol))` as a portable
CPU example. Tolerances must match the input's real type; `Some(tol)` and typed
`None::<f64>` are not accepted (see 3.6).

**`schur`** — OpenBLAS only, bare `a`, all four input kinds; every tuple
spelling fails to compile on both devices; no Faer/CUDA/HIP. Details in
section 5.

## 5. `schur` doc_draft

### 5.1 Source facts confirmed

- Public entry point: `rt::linalg::schur(a)` / `rt::linalg::schur_f(a)` (facade
  re-exports in `rstsr::prelude::linalg`); anchor docstring table entry in
  `src/traits_def.rs` is `[SchurAPI] [schur] [schur_f] []` (docs region `schur`
  is empty at present; `src/docs/schur.md` does not exist yet).
- Accepted forms: only bare `a` with `a` = `&TensorAny`, `TensorView`, `Tensor`
  or `TensorMut` on `DeviceBLAS`.
- Result: `SchurResult<T, Z, Sdim>` with public fields `t`, `z`, and `sdim: Sdim`.
  The `schur` impl returns
  `SchurResult<Tensor<T, DeviceBLAS, D>, Tensor<T, DeviceBLAS, D>, Option<usize>>`
  with `sdim: None` (`src/blas_impl/schur.rs:85,91`); `t` and `z` are fresh
  `Tensor`s with the input dtype and batch shape. The type is generic in `Sdim`,
  so a caller can build `Some(..)` manually; the conversion impls preserve it.
- Conversions (`src/traits_def.rs`, four `From` impls): `(T, Z) -> SchurResult`
  sets `sdim = None`; `(T, Z, Sdim) -> SchurResult` keeps `sdim`;
  `SchurResult<T, Z, Sdim> -> (T, Z, Sdim)` and
  `SchurResult<T, Z, Option<usize>> -> (T, Z)` (the 2-tuple drops `sdim`). All
  four are infallible `From` impls with no `panic!`/`unwrap`; no conversion can
  panic.
- Ownership (`src/blas_impl/schur.rs` + `overwritable_convert_with_order`):
  - read-only `&a` or `a.view()`: input untouched; `t` and `z` fresh buffers;
  - in-order `m.view_mut()` (matching device default order): `m` is used as
    `Mut` scratch and is overwritten; after the call `m` holds `t` exactly
    (`rt::allclose(&m, &t, Some(0.0))` is `true`), while the returned `t`/`z`
    are fresh buffers (not the input buffer);
  - off-order `m.view_mut()` (e.g. F-contiguous under RowMajor): copied to a
    work buffer and left untouched; no write-back;
  - owned `a`: consumed as scratch; returned `t`/`z` are fresh buffers;
  - `t` and `z` never alias the input or each other (`storage().as_ptr()`
    checks).
- Batch semantics: matrix axes are the last two under `RowMajor`, first two
  under `ColMajor`; both operands of the decomposition are independent slices;
  no batch broadcast (there is only one operand). Empty batch / zero-size
  slices are handled by the stack loop without a driver call.
- Driver: LAPACK `?GEES` with `vectors = true` (the `GEES` builder defaults
  `vectors = true`, `src/blas_impl/schur.rs`); `jobvs = V`, `sort = N`; `sdim`
  is not requested (`None`).
- Errors: `schur_f` returns `InvalidLayout` for fewer than two dimensions and
  non-square matrix axes; `schur` is the panic anchor (unwraps). No `panic!`
  inside `schur_f` for these.
- Device support: `DeviceOpenBLAS` and the other CPU BLAS devices via
  `DeviceBLAS`; `DeviceFaer`, `DeviceCuda`, `DeviceHip`, `DeviceCpuSerial` have
  no impl. On Faer the call is a compile-time E0277; there is no runtime
  `UnImplemented` path to test here. GPU hosts were not used.

### 5.2 Captured stdout (each line is asserted with `assert_eq!`)

Run: `RSTSR_DEV=1 RUST_BACKTRACE=1 cargo test -p rstsr-linalg-traits --test tmp_l2d --release --features faer -- --test-threads=1 --nocapture`.
The harness lines are omitted; every stdout line below is asserted in the
corresponding test (the `doc_schur_refusals_openblas` lines are the stripped
error bodies printed by `assert_error_body!`).

`doc_schur_complex_openblas`:

```text
t shape: [2, 2]
z shape: [2, 2]
sdim: None
```

`doc_schur_conversions_openblas`:

```text
(t, z) t:
[[ 1 2]
 [ 0 3]]
rebuilt sdim: None
rebuilt t:
[[ 1 2]
 [ 0 3]]
(t, z, sdim) sdim: None
rebuilt3 t:
[[ 1 2]
 [ 0 3]]
rebuilt3 sdim: None
marked sdim: Some(2)
2-tuple from marked t:
[[ 1 2]
 [ 0 3]]
```

`doc_schur_ownership_openblas`:

```text
read-only input after the call:
[[ 1 2]
 [ 3 4]]
read-only t shape: [2, 2]
read-only z shape: [2, 2]
```

`doc_schur_printed_openblas`:

```text
t:
[[ 1 2]
 [ 0 3]]
z:
[[ 1 0]
 [ 0 1]]
t shape: [2, 2]
z shape: [2, 2]
sdim: None
rotation t:
[[ 0 -1]
 [ 1 0]]
rotation z:
[[ 1 0]
 [ 0 1]]
block t:
[[ 0 -1 0]
 [ 1 0 0]
 [ 0 0 2]]
block z:
[[ 1 0 0]
 [ 0 1 0]
 [ 0 0 1]]
block t shape: [3, 3]
block z shape: [3, 3]
block sdim: None
complex t:
[[ 1+1i 2+0i]
 [ 0+0i 3-1i]]
complex z:
[[ 1+0i 0+0i]
 [ 0+0i 1+0i]]
complex t shape: [2, 2]
complex z shape: [2, 2]
complex sdim: None
```

`doc_schur_real_block_openblas`:

```text
t shape: [3, 3]
z shape: [3, 3]
sdim: None
```

`doc_schur_real_openblas`:

```text
t shape: [3, 3]
z shape: [3, 3]
sdim: None
```

`doc_schur_refusals_openblas`:

```text
schur: the matrix must be square, got 2x3 : n = 2 not equal to m = 3
linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim
schur: the matrix must be square, got 2x3 : n = 2 not equal to m = 3
```

`doc_schur_stack_orders_openblas`:

```text
row-major t shape: [3, 2, 2]
row-major z shape: [3, 2, 2]
column-major t shape: [2, 2, 3]
column-major z shape: [2, 2, 3]
row-major sdim: None
column-major sdim: None
```

`doc_schur_zero_size_openblas`:

```text
C zero-size t shape: [0, 0]
C zero-size z shape: [0, 0]
C zero-size sdim: None
C zero-slice batch t shape: [2, 0, 0]
C zero-slice batch z shape: [2, 0, 0]
C empty-batch t shape: [0, 2, 2]
C empty-batch z shape: [0, 2, 2]
C empty-batch sdim: None
F zero-size t shape: [0, 0]
F zero-size z shape: [0, 0]
F zero-size sdim: None
F zero-slice batch t shape: [0, 0, 2]
F zero-slice batch z shape: [0, 0, 2]
F empty-batch t shape: [2, 2, 0]
F empty-batch z shape: [2, 2, 0]
F empty-batch sdim: None
```

### 5.3 Behavior facts and stability rules

1. **Non-uniqueness.** Real Schur form is not unique: the order of 1x1 blocks,
   the sign of a standardized 2x2 block, and the choice of basis inside a
   repeated eigenvalue's block are backend choices; complex Schur form's `z` is
   determined only up to diagonal phases and eigenspace bases. Only inputs
   already in Schur form have pinned printed outputs:
   - upper-triangular inputs (real or complex) are returned as `T = A`, `Z = I`;
   - a standardized 2x2 block (equal diagonal, opposite-signed off-diagonals)
     is returned as `T = A`, `Z = I` (observed for `[[0, -1], [1, 0]]`);
   - the 3x3 `[[0, -1, 0], [1, 0, 0], [0, 0, 2]]` (one standardized 2x2 block
     plus 1x1) is returned as `T = A`, `Z = I`.
   General inputs in the tests assert only: shape, dtype, `sdim == None`,
   `A = z t zᵀ` (real) / `A = z t zᴴ` (complex), `zᵀz = I` / `zᴴz = I`, and
   quasi-triangularity (including equal diagonal and opposite-signed
   off-diagonals of the 2x2 block). Do not paste `t`/`z` from a general input
   into the docstring.
2. **Quasi-triangular structure (real `t`).** Below the subdiagonal everything
   is zero; a complex-conjugate pair occupies a 2x2 block at
   `(i, i), (i, i+1), (i+1, i), (i+1, i+1)` with equal diagonal entries and
   off-diagonals of opposite sign. A matrix with three distinct real
   eigenvalues (the `[[1,2,3],[4,5,6],[7,8,10]]` test) has no 2x2 block and is
   upper triangular. The `[[1,-2,0],[2,1,0],[3,4,5]]` test has one real
   eigenvalue `5` and the pair `1 ± 2i`, so exactly one 2x2 block appears.
3. **Complex `t`** is upper triangular (no 2x2 block; diagonal entries are the
   complex eigenvalues in some order). `sdim` is `None` for both real and
   complex calls.
4. **Dtype and shape.** Real `f64` input gives `Tensor<f64, ...>` outputs;
   `Complex<f64>` input gives `Tensor<Complex<f64>, ...>` outputs. Batch shapes
   are preserved; single matrices give 2-D `[n, n]`; stacked shapes follow the
   device order. `shape()` Debug prints `[3, 3]`; complex `Display` prints
   `1+1i`, `2+0i` (real parts with `+0i`, no space inside entries); `sdim`
   Debug prints `None` / `Some(2)`.
5. **Ownership / aliasing.** See 5.1. The ownership test likewise confirms:
   read-only `a` unchanged with fresh `t`/`z`; in-order `m.view_mut()` is
   overwritten with `t` (same buffer address, `m == t` exactly, `m != a`);
   off-order mutable view untouched; owned input consumed and its old buffer
   not returned. `t`, `z`, and the input buffer have distinct pointers in the
   read-only case; `t` and `z` are distinct in all cases.
6. **Cross-order comparison.** RowMajor and ColMajor devices are distinct
   identities; `rt::allclose` between tensors on those two devices fails with
   `DeviceMismatch`. The stack test therefore compares slots element-wise and
   runs reconstruction/orthogonality per device; the factors themselves are
   equal in both orders for the same matrices.
7. **Zero-size / empty batch.** No driver call; shapes follow the order:
   - `[0, 0]` (both orders) → `t`/`z` `[0, 0]`, `sdim: None`;
   - batch of two zero-size slices: RowMajor input `[2, 0, 0]` → outputs
     `[2, 0, 0]`; ColMajor input `[0, 0, 2]` → outputs `[0, 0, 2]`;
   - empty batch of 2x2: RowMajor input `[0, 2, 2]` → `[0, 2, 2]`; ColMajor
     input `[2, 2, 0]` → `[2, 2, 0]`; `sdim: None`.
8. **Refusals (observed through `schur_f`; `schur` panics on the same errors).**
   - 2x3 matrix: `InvalidLayout`, body
     `schur: the matrix must be square, got 2x3 : n = 2 not equal to m = 3`
     (source prefix `crates-device/rstsr-openblas/src/linalg_auto_impl/schur.rs:50`);
     the same body for a `[2, 2, 3]` batch.
   - 1-D `[2]` tensor: `InvalidLayout`, body
     `linalg: expected at least 2 dimensions, got 1 : ndim >= inner_ndim`
     (source prefix `rstsr-linalg-traits/src/stack.rs:43`).
   - Full Debug under `RSTSR_DEV=1` wraps these as
     `Error { inner: InvalidLayout("..."), backtrace: None }`; the tests match
     `RSTSRError::InvalidLayout` and assert the stripped body.
9. **Conversions.** `(t, z)` drops `sdim` (and `(t, z) -> SchurResult` sets
   `None`); `(t, z, sdim)` preserves it; a manually constructed
   `SchurResult<_, _, Option<usize>>` with `Some(2)` round-trips through
   `(t, z, sdim)` and is reduced to `None` by the 2-tuple conversion. No
   conversion panics. `SchurResult` fields are public.
10. **No finite check / no validation of input values** was observed or is
    needed by these tests; non-finite inputs were not probed. `sdim` is always
    `None` from the public functions, so the docstring should not advertise a
    caller-visible `sdim` computed by `schur`.

### 5.4 Candidate rustdoc example blocks (verified byte-for-byte)

Six candidates are given; the writer can pick the 2-4 that fit the final
docstring (A/B/C/E are the recommended core; D covers the order notice and F
covers ownership). Each block was compiled with only the public prelude (plus
`num::Complex` where shown), run, and its complete stdout compared byte-for-byte
to the `//` lines in a temporary test (`tmp_l2d_ex`; **6/6 passed**, then
deleted). Hidden `#` lines are setup/assertions.

**A. Real 2x2 rotation — a conjugate pair as a standardized 2x2 block**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![0.0_f64, -1.0, 1.0, 0.0], [2, 2].c(), &device));
let result = rt::linalg::schur(&a);
println!("t:\n{}", result.t);
// t:
// [[ 0 -1]
//  [ 1 0]]
println!("z:\n{}", result.z);
// z:
// [[ 1 0]
//  [ 0 1]]
println!("sdim: {:?}", result.sdim);
// sdim: None
# let recon = &result.z % &result.t % result.z.t();
# assert!(rt::allclose(&recon, &a, Some(1e-12)));
```

The input has eigenvalues `±i`; its real Schur form is the standardized block
`[[0, -1], [1, 0]]` and `z = I`. This exact input is in
`doc_schur_printed_openblas` (labels `rotation t:` / `rotation z:`).

**B. Real 3x3 with a 2x2 block and one 1x1 block**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![0.0_f64, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0], [3, 3].c(), &device));
let result = rt::linalg::schur(&a);
println!("t:\n{}", result.t);
// t:
// [[ 0 -1 0]
//  [ 1 0 0]
//  [ 0 0 2]]
println!("z:\n{}", result.z);
// z:
// [[ 1 0 0]
//  [ 0 1 0]
//  [ 0 0 1]]
println!("t shape: {:?}, z shape: {:?}", result.t.shape(), result.z.shape());
// t shape: [3, 3], z shape: [3, 3]
# assert!(rt::allclose(&(&result.z % &result.t % result.z.t()), &a, Some(1e-12)));
```

**C. Complex 2x2 — upper-triangular complex Schur form**

```rust
# use rstsr::prelude::*;
# use num::Complex;
# let device = DeviceOpenBLAS::default();
let ci = Complex::<f64>::new;
let a = rt::asarray((vec![ci(1.0, 1.0), ci(2.0, 0.0), ci(0.0, 0.0), ci(3.0, -1.0)], [2, 2].c(), &device));
let result = rt::linalg::schur(&a);
println!("t:\n{}", result.t);
// t:
// [[ 1+1i 2+0i]
//  [ 0+0i 3-1i]]
println!("z:\n{}", result.z);
// z:
// [[ 1+0i 0+0i]
//  [ 0+0i 1+0i]]
# assert!(rt::allclose(&(&result.z % &result.t % rt::conj(result.z.t())), &a, Some(1e-12)));
```

The input is already complex upper triangular, so `T = A`, `Z = I` (in this
probe the diagonal is `1+1i` and `3-1i`, hence the printed `a+bi` entries).

**D. Stacked input in both device orders**

```rust
# use rstsr::prelude::*;
# let mut row_device = DeviceOpenBLAS::default();
# row_device.set_default_order(RowMajor);
# let mut col_device = DeviceOpenBLAS::default();
# col_device.set_default_order(ColMajor);
let row_data = vec![0.0_f64, -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0];
let col_data = vec![0.0_f64, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0];
let a_row = rt::asarray((row_data, [3, 2, 2].c(), &row_device));
let a_col = rt::asarray((col_data, [2, 2, 3].f(), &col_device));
let row = rt::linalg::schur(&a_row);
let col = rt::linalg::schur(&a_col);
println!("row-major t shape: {:?}", row.t.shape());
// row-major t shape: [3, 2, 2]
println!("column-major t shape: {:?}", col.t.shape());
// column-major t shape: [2, 2, 3]
println!("row-major z shape: {:?}", row.z.shape());
// row-major z shape: [3, 2, 2]
println!("column-major z shape: {:?}", col.z.shape());
// column-major z shape: [2, 2, 3]
# for k in 0..3 {
#     let zr = row.z.i((k, .., ..)).to_owned();
#     let tr = row.t.i((k, .., ..)).to_owned();
#     assert!(rt::allclose(&(&zr % &tr % zr.t()), &a_row.i((k, .., ..)), Some(1e-12)));
#     let zc = col.z.i((.., .., k)).to_owned();
#     let tc = col.t.i((.., .., k)).to_owned();
#     assert!(rt::allclose(&(&zc % &tc % zc.t()), &a_col.i((.., .., k)), Some(1e-12)));
# }
```

Three copies of the rotation matrix; each order holds the same three matrices
and gives the same factors, but the batch axes move. Do not try to compare
`row.t` and `col.t` directly with `rt::allclose`: the two orders are distinct
device identities and the call fails with `DeviceMismatch` (compare slices
element-wise instead).

**E. General real 3x3 — only invariants are stable**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0], [3, 3].c(), &device));
let result = rt::linalg::schur(&a);
# let recon = &result.z % &result.t % result.z.t();
# assert!(rt::allclose(&recon, &a, Some(1e-12)));
# let eye: Tensor<f64, DeviceOpenBLAS, IxD> = rt::eye((3, &device)).into_dim::<IxD>();
# assert!(rt::allclose(&(&result.z.t() % &result.z), &eye, Some(1e-12)));
println!("sdim: {:?}", result.sdim);
// sdim: None
println!("t shape: {:?}, z shape: {:?}", result.t.shape(), result.z.shape());
// t shape: [3, 3], z shape: [3, 3]
```

This is the `doc_schur_real_openblas` matrix (three distinct real eigenvalues),
so `t` is upper triangular, but its entries and `z` are not pinned; the visible
output shows only the shape and `sdim`. The hidden lines check reconstruction
and orthogonality.

**F. Ownership: a read-only input is untouched**

```rust
# use rstsr::prelude::*;
# let device = DeviceOpenBLAS::default();
let a = rt::asarray((vec![1.0_f64, 2.0, 3.0, 4.0], [2, 2].c(), &device));
let result = rt::linalg::schur(&a);
# let recon = &result.z % &result.t % result.z.t();
# assert!(rt::allclose(&recon, &a, Some(1e-12)));
println!("read-only input after the call:\n{a}");
// read-only input after the call:
// [[ 1 2]
//  [ 3 4]]
```

For ownership prose: an owned or in-order mutable input is scratch and is
destroyed; the returned `t` and `z` are still fresh buffers. A hidden assertion
that pins the in-place behavior for any input (the exact equality holds because
`t` is the copied-back buffer):

```rust
# let mut m = a.to_owned();
# let (t, _z) = rt::linalg::schur(m.view_mut()).into();
# assert!(rt::allclose(&m, &t, Some(0.0)));
```

(Not run as a doc block in `tmp_l2d_ex`; the same assertion is in
`doc_schur_ownership_openblas` and passes.)

All values printed in A-F are asserted by the `doc_schur_*` tests: the printed
`t`/`z`/shape/`sdim` values of A, B and C are asserted in
`doc_schur_printed_openblas` (which prints them with `rotation`, `block` and
`complex` labels); the stack shapes of D and the read-only input line of F
appear verbatim in `doc_schur_stack_orders_openblas` and
`doc_schur_ownership_openblas`; E's `sdim: None` and shapes are asserted in
`doc_schur_real_openblas`. The combined lines `t:`, `z:`, `t shape: ..., z shape:
...` are docstring-friendly relabelings of those values. The six candidate
blocks themselves (including the hidden assertions and the exact combined
output strings) were run together in `tmp_l2d_ex` and matched byte-for-byte.

### 5.5 Stability caveats for the writer

- Only the four inputs in 5.3 item 1 are safe for pasted `t`/`z`; do not paste
  general-case factors. If the docstring wants a general-case example, show
  only reconstruction/orthogonality/sdim facts (example E), as the existing
  `eig.md` does for eigenvectors.
- `sdim: Some(2)` in the printed output is a manually constructed value, not
  something `schur` returns; label it as a conversion example, not as a
  `schur` result.
- The 2x2 block sign and 1x1 ordering are not part of the contract. The
  standardized-block property (equal diagonal, opposite-signed off-diagonals)
  is; `schur` on OpenBLAS returns already-standardized blocks unchanged, which
  is why the rotation/block prints are stable for those inputs.
- The stacked example's shapes `[3, 2, 2]`/`[2, 2, 3]` depend on the device
  default order; use per-order devices as shown and keep them distinct.
- `DeviceOpenBLAS` examples need the `openblas` feature; there is no Faer/CUDA/
  HIP `schur` example, and the docstring's device-support section should say so
  (compile-time absence on Faer; no CUDA/HIP translation; cuSOLVER has no Schur
  form).
- `(a, b)`/`(a, true)`-style tuple spellings are not accepted for `schur`; the
  only form is bare `a` (all four ownership kinds on BLAS).
- `t` and `z` are fresh buffers for every input kind; an in-order mutable input
  is destroyed and receives `t` (it is not returned as `t`).

## 6. Surprises and contradictions to keep out of the prose

1. **No Faer/CUDA/HIP `schur`.** Only `DeviceBLAS` has an impl; `DeviceFaer`
   fails at compile time (E0277; the rustc help lists only the OpenBLAS impl).
   The CUDA module explicitly notes `schur` is not translated yet. Do not
   describe `schur` as available on Faer or GPUs.
2. **Tensor in the second slot of `eig`/`eigvals`/`lstsq` is not a tolerance.**
   It compiles (OpenBLAS only) as generalized `b` or least-squares RHS and fails
   at run time (or, for `lstsq` with a valid vector RHS, solves a different
   problem). This is the main compile-vs-run trap in the inventory.
3. **`pinv` tolerance surface is device-dependent:** OpenBLAS only
   `(a, atol, rtol)`; Faer also `(a, rtol)`; both accept `(a, atol, rtol)`.
   `matrix_rank` is the same on both (single tolerance/`()`/`None`, no
   `(a, atol, rtol)`).
4. **`svd`/`svdvals` builder is OpenBLAS-only**, and its `full_matrices` default
   (`Some(true)`) is accepted by `svd` but refused at run time by `svdvals`;
   `svd` refuses `None` at run time; `svdvals` accepts only `None`. The builder
   compiles on OpenBLAS even when the field choice will be refused at run time.
5. **`svd`, `svdvals`, `matrix_rank`, `pinv` have no mutable input form**
   (`m.view_mut()` fails E0277 on both devices); `eig`, `eigvals`, `lstsq`,
   `schur` accept it on OpenBLAS only. `lstsq` has no Faer form at all.
6. **`eig`/`eigvals` have no side/`Homogeneous`/generalized forms on Faer**;
   `svd` has `(a, bool)` on Faer but no builder; `svdvals` has only bare on
   Faer; `matrix_rank`/`pinv` accept their tolerance forms on both devices.
7. **`(a, None)` is E0277, not an inference error**, because the trait
   resolution fails for `(Tensor, Option<_>)`; the same holds for `(a, ())`.
8. **All 382 failing form probes are E0277**; no `E0282`/`E0308` appeared, so
   the compiler error for any rejected spelling is a trait-bound message naming
   the family's `...API<_>` trait.
9. **Cross-order devices are distinct identities**; `rt::allclose` between a
   RowMajor and a ColMajor tensor raises `DeviceMismatch` (relevant to stacked
   examples).
10. **`sdim` is always `None` from `schur`/`schur_f`**; `SchurResult`'s `Sdim`
    generic is for manual construction/conversion, and the 2-tuple conversions
    drop it. Do not present `Some(n)` as a return of `schur`.
11. **General real Schur form with complex eigenvalues is a quasi-triangular
    matrix, not strictly upper triangular** — a 2x2 standardized block sits on
    the diagonal. The docstring should describe this explicitly (the printed
    rotation and 3x3 block are stable examples of it).
12. **Results depend on the device order for batch axes** (`[..., n, n]` vs
    `[n, n, ...]`), and `schur` does not broadcast any batch (one operand).

## 7. Cleanup, repo state, and final checks

- All temporary probe files I created were deleted:
  `tests/tmp_l2d.rs`, `tests/tmp_l2d_probe.rs`, `tests/tmp_l2d_neg.rs`,
  `tests/tmp_l2d_rt.rs`, `tests/tmp_l2d_chk.rs`, `tests/tmp_l2d_ex.rs`.
  (`tmp_l2a.rs`, `tmp_l2b.rs`, `tmp_l2c.rs` remain in `tests/` from other
  workers; I did not touch them.)
- At the final check, `git status --short --untracked-files=all` in `rstsr/`
  showed (from my work) only `?? rstsr-linalg-traits/tests/doc_draft/schur.rs`.
  Other entries were other L2 workers' files and `M rstsr-linalg-traits/src/traits_def.rs`
  (not mine): `src/docs/eig.md`, `src/docs/eigvals.md`,
  `tests/doc_draft/{eig,eigvals,lstsq,matrix_rank,pinv,svd,svdvals}.rs` (the set
  grew while I worked).
- No git writes, commits, branches, or pushes were made; no file under `src/`,
  `Cargo.toml`, or `tests/doc_draft.rs` was modified by me; no other
  `doc_draft/*.rs` file was touched.
- The deliverable is green in isolation (`tmp_l2d`: 9/9 passed). After the
  integrator wires `mod schur;` into `tests/doc_draft.rs`, the same 9 tests run
  under the shared target.
- Remaining work for the writer: write `src/docs/schur.md` from the facts in
  section 5, and reconcile the `SchurResult` docstring already present in
  `src/traits_def.rs` (being edited by another L2 worker) with those facts;
  state the device support and refusal forms exactly as in sections 3 and 5; do
  not overclaim Faer/CUDA/HIP support or `sdim`; and keep general-case `t`/`z`
  out of pasted output.
