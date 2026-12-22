# frag-01: Creation

Status: draft fragment for the approved comprehensive cheatsheet, 2026-12-17. 28 rows across five subgroups. The Ref column is
internal for reviewers and will be stripped before publication. Device notes follow the outline: no per-row backend tags and no
global backend baseline.

## Creation

### From Rust data and buffers

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.array(l)`, `np.asarray(l)` (owned) | `rt::asarray((l, &device))` | different: explicit `&device` | core 3.1 / BC-01 |
| `np.array(l)` (device optional) | `rt::asarray(vec)` | conditional: uses `DeviceCpu` | core 3.1 / BC-01 |
| `np.asarray(&l)` (view) | `rt::asarray((&l, &device))` | different: borrowed input gives a view | core 3.1 / BC-01 |
| `np.array(l)` (mutable) | `rt::asarray((&mut l, &device))` | different: mutable view | core 3.1 / BC-01 |
| `np.array(l).reshape(shape)` | `rt::asarray((l, [2, 3], &device))` | different: shape inside the tuple | core 3.1 / BC-01; src `asarray.rs:463` |
| `np.array(3)` | `rt::from_scalar(3.0, &device)` | RSTSR extra: 0-d tensor | core 3.1; src `creation.rs:1353` |
| `np.frombuffer(buf, dtype)` | `rt::asarray((&v, [n], &device))`, with `v: &[T]` | different: the caller views the buffer as `T` | core 3.1; src `asarray.rs:546` |
| `np.array([[1, 2], [3, 4]])` | `rt::tensor_from_nested!([[1, 2], [3, 4]], &device)` | different: prototyping aid, limit use unless very necessary | core 3.1 / BC-02 |

Device coverage: some/mixed. Device-optional forms and `tensor_from_nested!` bind to `DeviceCpu`; details in API docs.

Links: rustdoc for `rt::asarray` and `rt::from_scalar`; call patterns in the `cheatsheet` module page; Array API coverage in
`array_api_standard`.

### Special constructors

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.zeros(shape)` | `rt::zeros(([2, 3], &device))` | | core 3.1 / BC-04 |
| `np.ones(shape)` | `rt::ones(([2, 3], &device))` | | core 3.1 / BC-04 |
| `np.full(shape, 7)` | `rt::full(([2, 3], 7, &device))` | | core 3.1 / BC-04 |
| `np.zeros(shape, order="F")` | `rt::zeros(([2, 3].f(), &device))` | different: layout literal instead of `order=` | core 3.1 / BC-04; src `layoutbase.rs:655` |
| `np.eye(3)` | `rt::eye((3, &device))`, `rt::eye((r, c, k, &device))` | different: a nonzero offset needs the 4-tuple | core 3.1 / BC-04; src `creation.rs:942` |
| `np.identity(3)` | `rt::eye((3, &device))` | different: no separate `identity` name | core 3.1 |
| `np.empty(shape)` | `rt::empty(([2, 3], &device))` | conditional: `unsafe`, see API docs | core 3.1 / BC-04; src `creation.rs:432` |
| `np.empty_like(a)`, uninitialized | `rt::empty_like(&a)`, `rt::uninit(([2, 3], &device))`, `assume_init` | conditional: `empty_like` and `assume_init` are `unsafe` | core 3.1 / BC-04; src `creation.rs:650,2401` |

Device coverage: verify before omitting. Prelude presence alone does not establish uniform support; entry-row sources exist for
cpu/faer and device crates.

Links: rustdoc for the `rt::zeros`, `rt::ones`, `rt::full`, `rt::eye`, `rt::empty`, and `rt::uninit` families; unsafe requirements in
API docs.

### Sequences and grids

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.arange(6.0)` | `rt::arange((6.0, &device))`, `rt::arange((start, stop, step, &device))` | different: the first positional argument is `stop` | core 3.1 / BC-03; src `creation.rs:178` |
| `np.linspace(0.0, 1.0, 5)` | `rt::linspace((0.0, 1.0, 5, &device))` | different: `num` is required | core 3.1 / BC-03; src `creation.rs:1740` |
| `np.meshgrid(x, y)` | `rt::meshgrid((tensors, "xy", true))` | different: `indexing` and `copy` in the tuple, returns `Vec` | core 3.1; src `creation_from_tensor.rs:440` |

Device coverage: verify before omitting.

Links: rustdoc for `rt::arange`, `rt::linspace`, and `rt::meshgrid`.

### From existing tensors

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.zeros_like(a)` | `a.zeros_like()`, `rt::zeros_like(&a)` | different: the free function takes `&a` | core 3.1 / BC-05; src `creation.rs:2976` |
| `np.ones_like(a)` | `a.ones_like()`, `rt::ones_like(&a)` | different | core 3.1 / BC-05; src `creation.rs:2223` |
| `np.full_like(a, v)` | `a.full_like(v)`, `rt::full_like((&a, v))` | different | core 3.1 / BC-05; src `creation.rs:1564` |
| `np.tril(a)` | `a.tril()`, `rt::tril(&a)`, `rt::tril((&a, k))` | different: owned input is masked in place, borrowed input copies | core 3.1 / BC-05; src `creation.rs:3309,3288` |
| `np.triu(a)` | `a.triu()`, `rt::triu(&a)`, `rt::triu((&a, k))` | different: same ownership rule | core 3.1 / BC-05; src `creation.rs:3599,3578` |
| `np.diag(a)` | `a.diag()`, `rt::diag(&a)`, `rt::diag((&a, k))` | different: 2-D extracts, 1-D builds | core 3.1 / BC-05; src `creation_from_tensor.rs:158,198` |

Device coverage: verify before omitting.

Links: rustdoc for the `*_like`, `tril`, `triu`, and `diag` families.

### Index grids and function or IO constructors

| NumPy/SciPy | RSTSR | Status | Ref |
| --- | --- | --- | --- |
| `np.fromfunction(f, shape)` | `rt::arange((n, &device)).into_shape(shape).mapv(f)` | different: value-based composition | core 3.1; src `reshape.rs:1303`, `map_elementwise.rs:404` |
| `np.fromiter(it, dtype)`, `np.loadtxt(path)` | (none) | not available: build a `Vec`, then `rt::asarray((v, &device))` | core 3.1 |
| `np.triu_indices(n)`, `np.tril_indices(n)` | (none) | not available: nearest `pack_tri`/`pack_tril`, or mask + `nonzero` | core 3.1 |

Device coverage: verify before omitting.

Links: rustdoc for `rt::arange`, `into_shape`, `mapv`, `rt::pack_tri`, and `rt::nonzero`.

## Focused semantic review for this fragment

1. `fromfunction` row: confirm that `rt::arange((n, &device)).into_shape(shape).mapv(f)` compiles for the intended element type,
   and decide whether an index-based variant is worth showing. Do not invent an index-based call.
2. `frombuffer` row: confirm `rt::asarray((&v, [n], &device))` for a typed slice, and keep the note that byte reinterpretation is
   the caller's responsibility.
3. `tril`/`triu` rows: confirm in-place masking for owned input versus copy for borrowed input.
4. `tensor_from_nested!` row: keep the restrained-use wording; the macro is row-major only, supports at most 6 dimensions, and
   builds on `DeviceCpu`.
5. Device notes: confirm each `verify before omitting` subgroup against entry-row test sources before dropping the note.
