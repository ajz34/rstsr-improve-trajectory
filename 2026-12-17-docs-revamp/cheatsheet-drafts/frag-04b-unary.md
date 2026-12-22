# Fragment 04b: 4.3 Unary math (37 rows)

Source: [CHEATSHEET-OUTLINE.md](../CHEATSHEET-OUTLINE.md) §3.4, subgroup 4.3. Design: [CHEATSHEET-REDESIGN.md](../CHEATSHEET-REDESIGN.md).
`Ref` is INTERNAL ONLY and must be stripped from public book tables. `src:` marks a spot check against current RSTSR source
(`/home/a/rstsr_pack/rstsr`, workspace version 0.11.0-alpha.1). Unless a path is absolute, `src:` paths are relative to
`rstsr-core/src/tensor/operators/` for `op_*.rs` files and to `rstsr-core/src/` otherwise.

#### 4.3 Unary math (37)

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.negative(a)` | `-a`, `rt::neg(&a)`, `a.neg()` | | core 3.4 / BC-15; src: `op_unary_arithmetic.rs:23-124` |
| `np.positive(a)` | `rt::positive(&a)`, `a.positive()` | different: no unary `+` operator | core 3.4 / BC-15; src: `op_unary_arithmetic.rs:23-89, 198-254` |
| `np.invert(a)`, `~a` | `!a`, `rt::not(&a)`, `a.not()` | different: bitwise NOT for ints, logical NOT for bool | core 3.4 / BC-15; src: `op_unary_arithmetic.rs:91-124` |
| `np.abs(a)` | `a.abs()` | | core 3.4 / BC-15; src: `rstsr-core/src/prelude.rs:36-42`, `op_unary_common.rs:126` |
| `np.sign(a)` | `a.sign()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:129` |
| `np.signbit(a)` | `a.signbit()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:114` |
| `np.ceil(a)` | `a.ceil()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:100` |
| `np.floor(a)` | `a.floor()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:106` |
| `np.trunc(a)` | `a.trunc()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:121` |
| `np.round(a)` | `a.round()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:113` |
| `np.exp(a)` | `a.exp()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:104` |
| `np.expm1(a)` | `a.expm1()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:105` |
| `np.log(a)` | `a.log()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:108` |
| `np.log2(a)` | `a.log2()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:110` |
| `np.log10(a)` | `a.log10()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:111` |
| `np.log1p(a)` | `a.log1p()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:109` |
| `np.sqrt(a)` | `a.sqrt()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:118` |
| `np.square(a)` | `a.square()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:117` |
| `np.sin(a)` | `a.sin()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:115` |
| `np.cos(a)` | `a.cos()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:102` |
| `np.tan(a)` | `a.tan()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:119` |
| `np.arcsin(a)` | `a.asin()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:96` |
| `np.arccos(a)` | `a.acos()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:94` |
| `np.arctan(a)` | `a.atan()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:98` |
| `np.sinh(a)` | `a.sinh()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:116` |
| `np.cosh(a)` | `a.cosh()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:103` |
| `np.tanh(a)` | `a.tanh()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:120` |
| `np.arcsinh(a)` | `a.asinh()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:97` |
| `np.arccosh(a)` | `a.acosh()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:95` |
| `np.arctanh(a)` | `a.atanh()` | different: spelling | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:99` |
| `np.real(a)` | `a.real()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:127` |
| `np.imag(a)` | `a.imag()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:128` |
| `np.conj(a)` | `a.conj()` | | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:101` |
| `np.isnan(a)` | `a.is_nan()` | different: name | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:124` |
| `np.isinf(a)` | `a.is_inf()` | different: name | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:123` |
| `np.isfinite(a)` | `a.is_finite()` | different: name | core 3.4 / BC-15; src: `prelude.rs:36-42`, `op_unary_common.rs:122` |
| `np.reciprocal(a)`, `1 / a` | `rt::reciprocal(&a)`, `rt::inv(&a)`, `a.inv()` | different: elementwise; no `a.reciprocal()` in the prelude; matrix inverse is `rt::linalg::inv` | core 3.4; src: `prelude.rs:36-42` (`TensorInvAPI` only), `op_unary_common.rs:107,112`, `prelude.rs:154-161` |

Note: every row also has a free-function twin `rt::f(&a)` and a fallible `rt::f_f(&a)`. On an owned `Tensor`, `a.f()` consumes the tensor and
may reuse its storage; `(&a).f()` and `rt::f(&a)` borrow.

Device note: verify before omitting (method availability was checked per name against the core prelude trait list; per-device
uniformity is not established; details in API docs).
