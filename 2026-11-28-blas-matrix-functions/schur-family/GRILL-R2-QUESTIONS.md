# Grill R2 — the Schur-family matrix functions on the BLAS devices

State after round 1: rstsr `261128/blas-matrix-functions` @ `62292e5`, rstsr-ffi `main` @ `83efe50`; clean trees; **no rstsr file edited**. Recommended answers are marked ➡️; "yes" accepts. Facts checked 2026-11-28 (Asia/Shanghai) against the SciPy 1.18.1 source and the rstsr tree at `62292e5`.

---

## Round 1 answers (agent transcription of the on-screen answers, verbatim)

> Q1: I may wish to try enum result. Can you try re-consider that? Well I'm also
> not very sure if enum is better, so may discuss with me.
> Q4: Acknowledged. Record and may recheck logm on implemented expm.
> Q7: Okay. Just be careful on matrix/tensor stride.
> Q11: I may suggest `funm` to be also implemented. Do you suggest implement
> `funm` in this round, or defer to next round?
> Others: For your recommendation.

### What that settles

- **Q2, Q3, Q5, Q6, Q8, Q9, Q10, Q12, Q13 accepted as recommended**: the
  three SciPy-named entries; error where no value exists, the value (`inf`
  included) where one exists; kernels in `rstsr-blas-traits/src/matfun/` +
  the tensor plumbing in `rstsr-linalg-traits`; no `?LANV2` (closed form);
  the triangular-input shortcuts; the `TRSYL` driver/builder; the 4 + 2
  fingerprints and the test cells; docs / delivery / skill; the recording.
- **Q4**: silent accuracy channel; the plan carries a line item "re-check
  `logm` once `expm` exists": the `expm(logm(A)) ≈ A` identity test and
  (if then wanted) an `errest` form.
- **Q7**: `rsf2csf` internal — with a stride note: the kernel works on
  the raw column-major buffers of the `GEES` result **in the call order**
  (`T` is the consumed input buffer, `Z` the builder's fresh output, both
  allocated in one order), never on strided tensor views; the owner's
  caution goes into the kernel's contract comment and the test (an
  off-order input to the entry produces the same values as an in-order one).
- **Q1 and Q11 stay open** — this round's two questions.

---

❓ **Q14 - The result type, reconsidered: a `#[non_exhaustive]` enum —
`MatrixFunctionResult`** — `Real(Tensor<T, B, D>)` / `Complex(Tensor<Complex<T::Real>, B, D>)`?

You asked to re-consider, so here is the honest comparison. The runtime
decision (real vs complex) is the same in both designs; what differs is
**who unwraps it** and **what the common case costs**.

| | (A) always `Tensor<Complex<T::Real>>` (the `eig` rule) | (B) enum `Real` / `Complex` |
|--|--|--|
| the common real case | a complex tensor with `im = 0` everywhere: **2× memory** for the result, every consumer pays complex arithmetic afterwards | a plain real tensor, nothing wasted |
| SciPy parity of the *type* | diverges (SciPy returns real) — documented, as `eig` | matches (SciPy's type is data dependent too) |
| consumer code | `let x = sqrtm(&a)?;` — one type, chained into the next linalg call directly | `match sqrtm(&a)? { Real(x) => .., Complex(x) => .. }` at every call; two arms often share a body via a helper or `.map_complex()` |
| composition (`sqrtm` of a `logm` result, `fmp` → `funm` fallback) | trivial (one type) | the internal helpers are generic over a `MatFunValue` trait with `into_complex()`; entries accept only tensors (as SciPy does) |
| batch with one complex slice | one complex tensor (SciPy's behaviour) | one `Complex` variant holding the batch (SciPy's behaviour) — **no per-slice enum** |
| `f64`/`c64` typing | real input → `Complex<f64>` out; complex input → `Complex<f64>` out: **the same output type for both input dtypes** | real input → the enum; complex input → `Complex<Tensor<Complex<T::Real>>>`?? — needs a rule: complex input returns the plain complex tensor, so the entry's `Out` **differs by input dtype** (fine for the trait, but the enum is "the real-input result type") |
| impl cost | the kernel's real result is written into `im = 0` slots | an enum wrapper around the same two writes; negligible |
| precedent | `eig` (spectrum always complex) | `TensorMutable { Owned, Mut, ToBeCloned }` — an **internal** by-ownership enum every linalg entry returns and callers rarely match (`into_owned()`); **no public linalg API returns a data-dependent enum today** |
| ergonomics of `rt::` (the array-API style) | fits (one tensor type everywhere) | a new shape of result in `rt::linalg` |

My reading:

- **(A)** is the smaller, more uniform API and matches how `eig` already
  handles the same runtime dtype question; it costs memory in the common
  case (`2n²` reals per result) and makes a real result carry a zero
  imaginary part the caller may not expect.
- **(B)** is the *semantically honest* type (SciPy's behaviour, no waste),
  but it makes every call site a `match`, and the three entries are the
  **only** `rt::linalg` functions returning an enum — an inconsistency
  of the surface, not of the values. For the `fmp` → `funm` fallback and
  for `logm`'s "is this matrix real" branch, both designs carry the same
  internal runtime branch.

What I would do if you want (B): make the enum **not** the `Out` type of
the bare call, but give **both**: the entry returns the enum; a
convenience `into_complex(self) -> Tensor<Complex<T::Real>, ..>` on it
(unwraps `Real` by zero-filling `im`) so that the "I don't care, give me
complex" consumer writes `sqrtm(&a)?.into_complex()`, and the
"real only, error otherwise" consumer writes
`sqrtm(&a)?.into_real()?`. That recovers (A)'s ergonomics for callers who
want it, at the price of a slightly bigger API (an enum + two methods).

➡️ **(A) always complex** unless you want SciPy's real type badly — then
**(B) with `into_complex()` / `into_real()`** is the version I would
implement, not a bare enum.

---

❓ **Q15 - `funm` in this round: yes — grill it now as the fourth entry** of
this task (with `signm` left out), so that the `fractional_matrix_power`
fallback exists when it lands.

Facts (SciPy 1.18.1, probed):

- `funm(A, func)` = Schur (`rsf2csf` always for real input) → `F =
  diag(func(diag T))` → the **Parlett recurrence** (`_funm_loops`, a
  pythran O(n³) scalar loop over superdiagonals: `F[i, j] = (T[i, j]
  (F[j, j] − F[i, i]) + Σ T[i, k] F[k, j] − Σ F[i, k] T[k, j]) / (T[j, j]
  − T[i, i])`) → `Z F Zᴴ` → `_maybe_real`. Cost at `n = 256`: Schur 18 ms
  + Parlett 18 ms (SciPy, single-threaded pythran) — a small Python-loop
  kernel in Rust terms; the value agrees with `expm` to `6e-15` on a
  random matrix.
- **The recurrence divides by `T[j, j] − T[i, i]`**: a **defective or
  nearly defective** matrix (repeated eigenvalues) gives `den = 0` and
  SciPy **silently leaves the wrong value** (`funm([[1, 1], [0, 1]], exp)`
  returns the diagonal `[[e, 0], [0, e]]`; exact is `[[e, e], [0, e]]`;
  the error estimate is `1` but only reported with `disp=False`).
  `minden` (the smallest `|den|`) is the error estimate — build-dependent,
  like every Schur-basis quantity.
- The callable: `func: impl Fn(&T) -> T` on the scalar type — SciPy's
  "must be vectorized" becomes a plain scalar closure; `rstsr` has the
  closure-map device op (`map_f`: `Fn(&T) -> TOut + Send + Sync`), so
  `funm` is the first `rt::linalg` entry taking a closure.
- The dtype rule for `funm`: `_maybe_real` — real input **and** a
  negligible imaginary part of the result (`max |im| <= 1000 ε`) → real;
  otherwise complex. With Q14 settled to (A) the rule collapses to
  "always complex for real input"; with (B) it is SciPy's `_maybe_real`
  for `funm` (while `sqrtm` / `logm` / `fmp` keep their own branches).
- `signm` (the Newton fallback for defective matrices) stays out: it is a
  separate algorithm with its own failure modes, its own grill later.

Why now rather than later:

- The Schur plumbing is **shared**: `funm`, `logm` and `fractional_matrix_power`
  all do Schur → `rsf2csf` → kernel → `Z · Zᴴ` with the same buffers,
  the same dtype branch and the same output plumbing. Doing `funm` in the
  same batch reuses the composition, the tests' fixtures and the docs
  bullet; deferring means re-opening the same files for one entry.
- The `fractional_matrix_power` fallback (singular matrix, `t > 0`) then
  exists from day one — no "errors until `funm` exists" divergence.
- Cost: the Parlett recurrence is ~60 lines of Rust over a column-major
  buffer (no LAPACK), the closure argument is one trait row with a
  generic `F`, the tests add `test_funm` + relations (the `expm`
  cross-check waits for `expm`; `funm(A, |x| x * x) == A @ A` is a
  build-independent identity now) and a defective-matrix cell that
  documents the silent wrong value.

Design points it adds to this task (recommended, part of the "yes"):

- `funm((a, f))` — `FunmAPI`, `[FunmAPI] [funm] [funm_f]` rows; the
  callable `f: F` where `F: Fn(&T) -> T + Send + Sync` (applied to the
  scalar diagonal in the kernel; the `map_f` device-op rule — no
  `'static` bound, the closure is not stored); the four input kinds for
  `a`. **The callable's scalar type is the complex one for a real input**:
  SciPy applies `func` to `diag(T)` *after* `rsf2csf`, i.e. to complex
  scalars even for a real `A` (probed: `funm(diag(1, -4), np.sqrt)` gives
  `diag(1, 2i)` — the function sees `-4 + 0i`), and `_maybe_real` drops
  the imaginary part afterwards. So `funm` of a real `a` takes
  `F: Fn(&Complex<T::Real>) -> Complex<T::Real>` and the result is
  complex (Q14) unless Q14(B) and `_maybe_real` says otherwise; `funm` of
  a complex `a` takes `F: Fn(&T) -> T`. Under Q14(A) the real-input
  overload is `funm((a, f))` with `f: Fn(&Complex<f64>) -> Complex<f64>`
  — a real-input/real-function convenience overload (`Fn(&f64) -> f64`,
  then wrapped to complex) is **not** added: the function would see
  rounded-to-real eigenvalues, not the complex ones SciPy sees.
- Result type: whatever Q14 decides, applied per entry.
- Errors: the Parlett `den == 0` case **returns SciPy's value** (the
  recurrence skips the division) — documented as "defective matrices give
  an inaccurate result; the estimate is not available" (Q4 silent). Not an
  error: `funm` of a matrix with repeated eigenvalues is well-defined
  (e.g. `funm(I, exp)`), only the *recurrence* is the wrong tool; an
  `InvalidValue` would reject valid inputs.
- Fingerprints: `funm` gets the SciPy docstring 2x2 (`x²`) —
  `[[4, 15], [5, 19]]` (exact integers, a trivial fingerprint) — and the
  `expm`-free identities `funm(A, |x| x·x) == A @ A` and
  `funm(A, |x| x) == A` at 1024; the 1024 `exp` fingerprint waits for
  `expm` (`funm(A, exp) ≈ expm(A)`).

➡️ Yes — `funm` in this round (four entries), `signm` deferred.

---

## Not questions (recorded as consequences)

- Q4's "re-check `logm` on implemented `expm`" becomes a line in `PLAN.md`
  (under "carried to the `expm` grill"): the `expm(logm(A)) ≈ A` identity
  test and the optional `errest` form.
- Q7's stride caution goes into the `rsf2csf` kernel contract and the
  layout tests.
- After your answers: `DECISIONS.md` (D1–Dn) and `PLAN.md` in this
  subfolder; the task-dir README and the memory note updated; no rstsr
  edit until your word.

---

## Round 2 answers (agent transcription of the on-screen answers, verbatim)

> Q14: I suggest the (B) way.
> Q15: Good. Try that.

So **Q14 = (B)**, the `#[non_exhaustive]` `Real` / `Complex` result enum —
in the shape recommended for it: the entry returns the enum, with
`into_complex()` (unwraps `Real` by zero-filling the imaginary part) and
`into_real() -> Result` (an `InvalidValue` when the result is complex) so
that callers who want one type get it without a `match`. **Q15 = yes**,
`funm` is the fourth entry of this task. Nothing else of round 1 changes.
`DECISIONS.md` and `PLAN.md` follow in this subfolder; no rstsr edit until
the owner's word.
