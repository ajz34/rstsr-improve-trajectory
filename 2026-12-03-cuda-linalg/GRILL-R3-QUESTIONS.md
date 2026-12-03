# Grill round 3 — CUDA linalg tier

Agent-authored 2026-12-03. Settled: `DECISIONS.md` (D0–D22, revised below).
Answer by creating `GRILL-R3-ANSWERS.md` ("yes" accepts the
recommendation). After this round the frontier is empty — Q5 asks for the
shared-understanding confirmation that ends the grill.

## Background — the owner's round-2 answers, transcribed verbatim from screen

> Q2: Approximately yes, but you are going to check if `Raw: Clone` really
> required. I suggest to minimize the trait bound.
> Q5: Maybe I would prefer (b) to make things clear.
> Q8: Well this requires a new skill, not in lapacke-translation, maybe
> name a new skill on this.
> Q9: Well okay. Just want to know that, if we require potri? If we haven't
> implemented potri in CPU, then probably that means we actually do not
> need it for linalg functions?
>
> Others follow your suggestion.

## Facts found since

**1. `Raw: Clone` is not required — the pin can be dropped entirely.** The
`Clone` need came only from `to_contig_f(order)?.into_owned()` /
`into_contig_f(order)`, whose owned forms in core all go through
`change_layout_f(..).into_owned()` (bound `Raw: Clone` because a *view*
that is already contiguous must be duplicated). The copy branch inside
`change_layout_f` itself is bound-free (`uninit_impl` →
`assign_arbitary_uninit` → `assume_init_impl` → `new_unchecked`: `B:
DeviceAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D2, D>`).
So the minimal-bound shape is:

- core (`rstsr-core/src/tensor/manipulation/to_contig.rs`): two new
  functions, `to_contig_owned_f(tensor, order) -> Result<Tensor>` (owned
  copy contiguous in `order`, always copies) and `copy_with_layout_f(tensor,
  layout)` (owned copy with a layout), plus method forms and prelude
  exports — no `Raw` bound, no `T: Clone`;
- `rstsr-blas-traits/src/util/util_tensor.rs`: `overwritable_convert`
  and `overwritable_convert_with_order` call `to_contig_owned_f` in both
  the view branch (was `into_contig_f` — for a view both are exactly one
  copy) and the off-order branch (was `to_contig_f(..).into_owned()`), and
  lose `Raw = Vec<T>`; final bounds `B: DeviceAPI<T> + DeviceCreationAnyAPI<T>
  + OpAssignArbitaryAPI<T, D, D> + OpAssignAPI<T, D>`;
- `rstsr-linalg-traits/src/stack.rs`: `solve_stack_f` and
  `solve_stack_enumerated_f` lose `Raw = Vec<T>` (their bodies never touch
  the raw buffer).

Verified on a scratch branch: `cargo check` passes for core (all targets),
blas-traits (all targets), linalg-traits (`faer`, all targets), OpenBLAS,
MKL, BLIS, AOCL, KML and the facade with `linalg`; the OpenBLAS `lapacke`
linalg entry target passes **403/403** (cholesky 5, solve_triangular 4,
cho_solve 15, cho_factor 11, and the rest). Patch:
`patches/0002-blas-util-raw-nobound.diff` (4 files, 71 insertions, 10
deletions; `0001-superseded-raw-clone-relax.diff` kept for the record).
`rstsr` left on a clean `main` (`678f4fd`).

**2. `potri` has no caller anywhere in rstsr.** No `potri` in any rstsr
source; the Cholesky family is `cholesky`, `cho_factor`, `cho_solve` (no
`cho_inverse`-style entry); `inv` is LU-based on every device. Your
inference holds: CPU never needed it, so linalg does not need it on CUDA
either.

**3. The `cublas_wrap` split (your Q5 (b)).** Today the cuBLAS machine
layer is spread over `stream.rs` (`CublasHandle`: per-stream handle + lock,
lines 32–…) and `matmul/drivers/cublas.rs` (`CublasScalar` +
`impl_cublas_scalar!` lines 33–221, `op` 222, `MathMode` + `with_math_mode`
232–400, then the GEMM chain `Ask`/`ask_32f`/`ask_64f`/`bound`, `launch`,
`GemmCall`, `prepare`, `with_gemm_call`, `status_verdict`, `run`, `typed`).
`impl_cublas_scalar!` carries GEMM/syrk function pointers, i.e. the scalar
table is GEMM-flavoured.

## Questions

❓ **Q1** - **Land the bound-free shape (fact 1)** as the first commits of
the W1 branch: (i) core: `to_contig_owned_f` + `copy_with_layout_f` (free
functions, method forms, prelude exports; docstrings per
`api-doc-conventions`), with `change_layout_f`'s copy branch re-routed
through `copy_with_layout_f` so there is one copy path; (ii) blas-traits:
`overwritable_convert[_with_order]` as above, **no `Raw` bound**; (iii)
linalg-traits: the two `solve_stack*` functions, **no `Raw` bound**.

➡️ Yes.

---

❓ **Q2** - **Drop `potri` from wave 1** (D19/D20 revised): wave-1 CUDA
drivers are `trsm` and `potrf`; no CPU `POTRI` translation; the "a routine
new to both sides" template is not needed now. If an SPD-inverse entry is
ever wanted, it composes (`cho_solve` with the identity) before any `potri`.

➡️ Yes.

---

❓ **Q3** - **The `cublas_wrap` split** (D17 revised, your Q5 (b)): a new
`src/cublas_wrap/{mod,handle,scalar,math,error}.rs` owning the cuBLAS
machine layer — `CublasHandle` (moved out of `stream.rs`), a **trimmed**
`CublasScalar` (type-level facts only: the `cublasX…` pointer type, the
`cudaDataType_t`, the atom type), `MathMode` + `with_math_mode`
(set-inside-lock, restore-before-unlock), the status → `Error` mapping.
`matmul/drivers/cublas.rs` keeps the whole GEMM chain unchanged except
that its scalar table becomes an extension trait `CublasGemmScalar:
CublasScalar` carrying the gemm/syrk function pointers. The move is
behaviour-neutral for matmul (same launch sequence; verified by the
matmul tests and a benchmark spot-check on this GPU before/after). The
cuSOLVER twin is `cusolver_wrap/` (handle, status, `is_available`), same
naming as `cutensor_wrap/`.

➡️ Yes.

---

❓ **Q4** - **The new skill** (your Q8): name `cuda-linalg-translation`
(parallel to `lapacke-translation`); drafted now as
`skill-draft/cuda-linalg-translation/SKILL.md` in this directory, landed in
`rstsr-agents/skills/` at PR time (with your go-ahead before touching that
repo). It covers: the sharing boundary, the per-operand memory discipline
and the accounting table, the presentation derivation (Hermitian flip,
trsm role-swap and the ConjTrans rewrite, general-class pack), the
info/poison policy and `poisoned()`, math modes, the test recipe (layout
matrix, allocation counter, oracles), and the probe-first rule for new
routines.

➡️ Yes — `cuda-linalg-translation` (alternative: `cuda-linalg-driver`).

---

❓ **Q5** - **Shared understanding — is the frontier empty?** After Q1–Q4
nothing in the design tree is unvisited: premise (D1–D2), driver tier and
memory discipline (D3–D11), failure reporting (D12–D14), machine layer
(D15–D17), batching (D18), scope/tests (D19–D22), compute modes (Q6 of
round 2), the recipe location (Q4 here). If you confirm, the next steps
are, in order: the probes P1 → P4 → P8 (small Rust binaries under
`probes/`, results recorded here), then the W1 branch
`261203/cuda-linalg-w1` with the commit plan of round-2 Q9 minus `potri` —
no push, no PR until you say so.

➡️ Yes — confirm, and I start the probes.
