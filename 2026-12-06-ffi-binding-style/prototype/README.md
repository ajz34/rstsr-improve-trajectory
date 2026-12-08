# Prototype — the unified form generated for the real crates

Owner's question (round 2, Q17, verbatim): "you are also going to see that if
we changed to cudarc > 0.15 scheme, is the disk cost or compile time cost
still so large?" This answers it by generating the new form for six real
crates, compiling them in both modes, calling a few functions at runtime, and
measuring the same cold builds as `../probe/README.md`.

Nothing in any code repository was modified: `convert.py` reads the
rstsr-ffi checkout (`ee7175b`), copies crates into a scratch workspace
(`CARGO_TARGET_ROOT/../ffi-style-proto/ws`, deleted after the run) and
rewrites every generated module there.

## 1. What `convert.py` produces

Input per module: `ffi_base.rs`, `ffi_extern.rs` and the hand-instantiated
`mod.rs` template of the *committed* output (so this is the new layout
applied to today's declarations, not a regeneration from headers). Output:
one `mod.rs` per module —

- non-function items as bindgen wrote them (`ffi_base.rs` body);
- a private `__loader` module behind `dynamic-loading`: per-module constants,
  `get_lib_candidates` / `panic_no_lib_found` carried from the template
  (or, for openblas and mkl, from the crate's `lib.rs`), a
  `OnceLock<Vec<(Library, String)>>` holding every candidate that loads, and
  the non-generic `unsafe fn lookup(name) -> *mut ()` / `lookup_ptr(name)`;
- one adapter per function in cudarc's shape: `pub unsafe fn` with two
  `#[cfg]` blocks — `dynamic-loading`: `static _S: AtomicPtr<()>`, acquire
  load, `lookup` + release store on first use, transmute to `_F`, call;
  otherwise a nested `extern "C"` block and the call. `cfg` / `link_name`
  attributes are carried (none exist in the six crates' extern files today);
- one accessor per data global: `pub unsafe fn X() -> *mut T`, resolved on
  every call under `dynamic-loading`, `addr_of_mut!` of a nested static
  otherwise;
- the crate's `Cargo.toml` gains `dynamic-loading = ["dep:libloading"]`.
  `lib.rs` is untouched (its old `dynamic_loading` blocks are now unused).

| crate | functions | data globals |
|---|---|---|
| rstsr-lapack-ffi | 4 330 | 0 |
| rstsr-openblas-ffi | 4 526 | 1 |
| rstsr-mkl-ffi | 5 482 | 0 |
| rstsr-blis-ffi | 9 216 | 31 |
| rstsr-kml-ffi | 1 758 | 0 |
| rstsr-aocl-ffi | 24 337 | 36 |

## 2. Compile matrix (rustc 1.102.0-nightly, as pinned by rstsr-ffi)

All pass with no warnings from generated code; `cargo clippy --all-targets`
on `rstsr-aocl-ffi --all-features` and `rstsr-lapack-ffi --all-features`:
no remarks on generated files.

| crate | link mode | `dynamic-loading` (default modules) | `dynamic-loading` (all modules) |
|---|---|---|---|
| rstsr-lapack-ffi | ok | ok | `--all-features` ok |
| rstsr-openblas-ffi | ok | ok | `blas,cblas,lapack,lapacke,ilp64` ok |
| rstsr-mkl-ffi | ok | ok | `--all-features` ok |
| rstsr-blis-ffi | ok | ok | `ilp64` ok, `flame` ok |
| rstsr-kml-ffi | ok | ok | `--all-features` ok |
| rstsr-aocl-ffi | ok | ok | `--all-features` ok |

(`--all-features` is not a valid build for openblas and blis: each forbids a
feature pair with `compile_error!`, before and after conversion.)

Runtime (`smoke/`): `rstsr-openblas-ffi::blas::{dgemm_, dgemv_}` return the
expected products, loaded from `libopenblas.so`;
`rstsr_lapack_ffi::lapack::lsame_(b"A", b"a")` returns 1 from `liblapack.so`.

## 3. Same cold builds as the baseline

"today" = `../probe/README.md`; "on disk" = rlib + incremental + rest.

`dynamic-loading`, debuginfo off (the rstsr-ffi workspace profile):

| crate | features | build s | rlib MB | incremental MB | on disk MB | today (s / rlib / incremental / on disk) |
|---|---|---|---|---|---|---|
| lapack-ffi | default | 0.7 | 2.3 | 27.7 | 33 | 1.9 / 31.7 / 88.6 / 152 |
| openblas-ffi | default | 0.8 | 2.7 | 32.9 | 39 | 2.2 / 34.4 / 98.1 / 167 |
| mkl-ffi | default | 3.2 | 3.9 | 54.0 | 95 | 6.3 / 54.9 / 164.1 / 306 |
| blis-ffi | default | 3.7 | 5.1 | 73.7 | 117 | 7.7 / 61.5 / 197.9 / 353 |
| kml-ffi | default | 2.8 | 2.5 | 30.1 | 68 | 4.4 / 33.0 / 93.8 / 192 |
| aocl-ffi | default | 4.5 | 7.5 | 110.1 | 158 | 12.3 / 71.4 / 272.4 / 448 |
| aocl-ffi | + flame, lapacke | 11.2 | 27.6 | 386.2 | 474 | 64.3 / 241.8 / 1173.4 / 1689 |
| aocl-ffi | + flame, lapacke, `CARGO_INCREMENTAL=0` | 9.3 | 27.4 | 0 | 105 | 52.6 / 241.7 / 0 / 542 |

`dynamic-loading`, debuginfo on (consumer default):

| crate | features | build s | rlib MB | incremental MB | on disk MB | today |
|---|---|---|---|---|---|---|
| lapack-ffi | default | 0.7 | 6.0 | 31.7 | 44 | 2.7 / 108.8 / 167.1 / 385 |
| openblas-ffi | default | 0.8 | 6.9 | 37.4 | 52 | 3.0 / 116.6 / 181.8 / 415 |
| mkl-ffi | default | 3.4 | 9.8 | 60.3 | 116 | 7.8 / 179.2 / 290.6 / 684 |
| aocl-ffi | default | 4.8 | 17.8 | 120.8 | 192 | 14.0 / 230.5 / 434.5 / 931 |
| aocl-ffi | + flame, lapacke | 12.3 | 64.4 | 423.8 | 589 | 82.8 / 762.0 / 1702.8 / 3262 |

Link mode, debuginfo off — the price of one adapter shape in both modes:

| crate | features | build s | rlib MB | incremental MB | on disk MB | today |
|---|---|---|---|---|---|---|
| lapack-ffi | default | 0.4 | 0.8 | 16.0 | 18 | 0.1 / 0.0 / 4.1 / 4 |
| openblas-ffi | default | 0.4 | 1.0 | 19.3 | 21 | 0.1 / 0.0 / 5.0 / 5 |
| mkl-ffi | default | 2.8 | 1.5 | 34.5 | 70 | 2.4 / 0.0 / 13.4 / 46 |
| blis-ffi | default | 3.0 | 2.1 | 47.4 | 84 | 2.4 / 0.0 / 17.3 / 50 |
| kml-ffi | default | 2.5 | 0.9 | 17.9 | 52 | 2.3 / 0.0 / 5.3 / 37.5 |
| aocl-ffi | default | 3.5 | 3.2 | 70.7 | 110 | 2.6 / 0.0 / 24.4 / 57 |
| aocl-ffi | + flame, lapacke | 7.3 | 12.3 | 243.8 | 301 | 3.2 / 0.0 / 71.1 / 103 |

Reading:

- Under `dynamic-loading` disk drops 3.6–4.6× (debuginfo off) and 5.5–8.8×
  (on), build time 2–6×; the worst crate goes 1.69 GB → 0.47 GB, 3.26 GB →
  0.59 GB, 64–83 s → 11–12 s. Per function: rlib 1.1 KB, incremental 16 KB.
- What remains is 70–82 % incremental cache (aocl + flame: 386 of 474 MB):
  the consumer-side `incremental = false` still matters (474 → 105 MB).
- Link mode grows because bare `extern` items become wrappers: negligible
  for most crates, +4 s and +200 MB for aocl + flame (244 MB of it
  incremental).

## 4. Findings for the design

1. **Variadic functions cannot keep their signature.** 30 declarations are
   variadic (`cblas_xerbla` in lapack/openblas/aocl/blis/kml, accelerate
   `cblas_errprn`, BLIS `bli_cntx_set_*` ×15 + `bli_arch_log` and AOCL's
   copies, KML `KmlInform` / `KmlCannotContinue`). A Rust `fn` cannot take or
   forward `...`; today the modes already differ (link mode: variadic
   `extern fn`; `dynamic_loading`: a fixed-arity wrapper generated silently).
   The converter emits the named parameters only, in both modes.
2. **The library handle is per module, not per crate** (corrects round 2,
   Q13 iv): every module has its own `OnceLock`, candidates, probe symbols
   and panic text. Two candidate rules exist today: the generic template
   keeps every candidate that loads and resolves a symbol in the first one
   defining it (seen at runtime: `["libopenblas.so", "libopenblas.so.0"]`
   with the converter's template rule), while openblas (and its template
   descendants) stops at the first candidate that loads
   (`break; // multiple lib not allowed here`).
3. **Template irregularities a generator must own**: crate-level candidate
   logic in openblas and mkl (`pub(crate) mod get_lib_candidates` in
   `lib.rs`, also `CRATE_NAME` in openblas); AOCL's `lapacke` template
   declares its constants without `pub`; BLIS's `lapack` template adds
   `use crate::blis_types::BLIS_INT_TYPE_SIZE;`.
4. In edition 2021 the nested `extern "C"` block compiles as in cudarc;
   `Library::new` and `Library::get` are `unsafe` in libloading 0.8.9, so the
   loader functions are `unsafe fn` and the adapters wrap calls in
   `unsafe { }`; the file allows `unused_unsafe` because the explicit blocks
   sit inside `unsafe fn`.

## 5. Caveats

- Converted from committed output, not regenerated from headers with the
  new generator; the probe (`check_lib_loaded`: wrong-library detection at
  load) was not ported; the single `#[doc]` attribute in aocl's `flame` was
  dropped with the extern block.
- The converter's loader keeps *all* candidates that load (template rule);
  openblas today keeps only the first. Its accessors return `*mut T` for the
  16 immutable statics as well; the design keeps const-ness (`*const T`).
- Measured in one sequential chain after two earlier parallel chains had
  collided on shared target directories (those runs are discarded).

## 6. Reproduce

```sh
WS=${CARGO_TARGET_ROOT:-$HOME/.cache/tmp-cargo}/ffi-style-proto/ws
python3 convert.py /home/a/rstsr_pack/rstsr-ffi "$WS" rstsr-lapack-ffi rstsr-openblas-ffi \
    rstsr-mkl-ffi rstsr-blis-ffi rstsr-aocl-ffi rstsr-kml-ffi
cd "$WS" && cargo check -p rstsr-aocl-ffi --all-features
cd ../probe && RSTSR_FFI_REPO="$WS" LOCKED=0 ./rstsr_ffi_build2.sh 2700 rstsr-aocl-ffi:flame,lapacke,dynamic-loading
```

For the runtime checks, add member crates `smoke` / `smoke2` (dependencies
`rstsr-openblas-ffi` / `rstsr-lapack-ffi` by path with feature
`dynamic-loading`) whose `src/main.rs` are `smoke/openblas_main.rs` and
`smoke/lapack_main.rs`.
