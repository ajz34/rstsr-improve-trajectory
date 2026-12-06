# Probe — disk size and build time of debug builds under `dynamic_loading`

Owner's driver for the grill (round 1, corrected on screen): under
`dynamic_loading` the **disk size** of debug builds can be uncontrolled, and
from experience with real projects integrating rstsr the build time may be
large as well. This probe measures both on the real crates and compares the
declaration shapes on synthetic code. Everything is cold builds in fresh
target directories outside the repository; nothing in any code repository
was modified.

Environment: the owner's bench machine (16 hardware threads), NVMe.
Real crates: `cargo`/`rustc` 1.102.0-nightly as pinned by rstsr-ffi
(`ee7175b`), `cargo build -p <crate> --lib --locked`, incremental on (cargo's
default). Synthetic probe: stable rustc 1.100.1 (the probe has no toolchain
file). Sizes are apparent bytes (`du -sb`); "rlib" is the crate's own
`lib<crate>.rlib`; cargo additionally keeps a second copy of it, so a build's
footprint ≈ 2 × rlib + incremental + dependencies.

## 1. The real crates today

Link mode (default features, no `dynamic_loading`): build 0.1–3.2 s, crate
rlib ≈ 0.0 MB (declarations generate no code), whole target dir 4–103 MB.
Under `dynamic_loading`:

| crate | features | build s (dbg off / on) | rlib MB (off / on) | incremental MB (off / on) | target dir MB (off / on) |
|---|---|---|---|---|---|
| rstsr-lapack-ffi | default | 1.9 / 2.7 | 31.7 / 108.8 | 88.6 / 167.1 | 152 / 385 |
| rstsr-openblas-ffi | default | 2.2 / 3.0 | 34.4 / 116.6 | 98.1 / 181.8 | 167 / 415 |
| rstsr-mkl-ffi | default | 6.3 / 7.8 | 54.9 / 179.2 | 164.1 / 290.6 | 306 / 684 |
| rstsr-blis-ffi | default | 7.7 / — | 61.5 / — | 197.9 / — | 353 / — |
| rstsr-kml-ffi | default | 4.4 / — | 33.0 / — | 93.8 / — | 192 / — |
| rstsr-aocl-ffi | default | 12.3 / 14.0 | 71.4 / 230.5 | 272.4 / 434.5 | 448 / 931 |
| rstsr-aocl-ffi | + flame, lapacke | 64.3 / 82.8 | 241.8 / 762.0 | 1173.4 / 1702.8 | 1689 / 3262 |

"dbg off" is the rstsr-ffi workspace's own `[profile.dev] debug = false`
(`rstsr-ffi/Cargo.toml:28-30`). "dbg on" is what a **consumer** project gets
by default — a dependency's profile section never applies to the consumer.

Knobs on `rstsr-aocl-ffi` + flame + lapacke + `dynamic_loading` (dbg off):

| knob | build s | rlib MB | incremental MB | target dir MB |
|---|---|---|---|---|
| defaults | 64.3 | 241.8 | 1173.4 | 1689 |
| `CARGO_INCREMENTAL=0` | 52.6 | 241.7 | 0 | 542 |

The owner's existing `rstsr-ffi/target` (2026-12-06): 11 GB, of which
`debug/incremental` 9.3 GB — about twenty `rstsr_aocl_ffi-<hash>`
directories of 24 MB … 1.2 GB with two sessions each, `dep-graph.bin` files
of 0.47–0.77 GB — and `debug/build` 814 MB.

## 2. Declaration shapes on synthetic code (`gen.py`)

N functions with deterministic signatures (1–9 parameters from nine C-ish
types, four return types), cold builds, incremental on.

| shape | N | debug | build s | rlib MB | KB / symbol | incremental MB |
|---|---|---|---|---|---|---|
| v0 `extern "C"` block (link mode) | 4000 | off | 0.2 | 0.8 | 0.2 | 8.3 |
| v1 today: `DyLoadLib` struct + constructor + wrappers | 4000 | off | 6.3 | 76.9 | 19.7 | 236.5 |
| v2 cudarc adapter verbatim: `OnceLock<_F>` + generic `load::<F>` | 4000 | off | 5.6 | 103.8 | 26.6 | 291.7 |
| v3 cudarc adapter, type-erased lookup, `OnceLock<_F>` kept | 4000 | off | 3.5 | 47.3 | 12.1 | 182.5 |
| v4 per-symbol `AtomicPtr<()>` cache, type-erased lookup | 4000 | off | 1.4 | 5.6 | 1.4 | 61.3 |
| v0 | 4000 | on | 0.1 | 0.8 | 0.2 | 8.3 |
| v1 | 4000 | on | 8.4 | 214.4 | 54.9 | 376.8 |
| v2 | 4000 | on | 9.8 | 323.5 | 82.8 | 536.5 |
| v3 | 4000 | on | 6.4 | 177.7 | 45.5 | 342.0 |
| v4 | 4000 | on | 1.5 | 10.5 | 2.7 | 66.3 |
| v0 | 16000 | off | 0.4 | 3.3 | 0.2 | 34.0 |
| v1 | 16000 | off | 51.0 | 290.3 | 18.6 | 1180.9 |
| v2 | 16000 | off | 24.6 | 399.4 | 25.6 | 1126.6 |
| v3 | 16000 | off | 14.2 | 188.9 | 12.1 | 720.7 |
| v4 | 16000 | off | 5.7 | 22.6 | 1.4 | 245.3 |
| v1 | 16000 | on | 57.9 | 803.3 | 51.4 | 1704.2 |
| v3 | 16000 | on | 26.1 | 697.7 | 44.7 | 1339.9 |
| v4 | 16000 | on | 6.5 | 41.6 | 2.7 | 264.8 |

The adapter text for v4:

```rust
type AnyFn = unsafe extern "C" fn();
fn lookup(name: &str) -> *mut () {           // the only caller of libloading
    match unsafe { culib().get::<AnyFn>(name.as_bytes()) } {
        Ok(sym) => unsafe { *sym as *mut () },  // `*sym` is the dlsym address
        Err(e) => panic!("Missing symbol {name}: {e}"),
    }
}
pub unsafe fn f_0(a0: *mut f64) -> f64 {
    type _F = unsafe extern "C" fn(*mut f64) -> f64;
    static _S: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());
    let mut _p = _S.load(Ordering::Acquire);
    if _p.is_null() {
        _p = lookup("f_0");
        _S.store(_p, Ordering::Release);
    }
    let _f: _F = unsafe { core::mem::transmute(_p) };
    _f(a0)
}
```

Verification of v4 (N = 200, debuginfo off): 200 of 200 adapters present in
the rlib, `lookup` defined once; one adapter disassembles to 23 instructions
(≈110 bytes unoptimized): acquire-load, null check, indirect call.

## 3. Reading

1. **The driver is confirmed.** A cold debug build under `dynamic_loading`
   costs 0.15–1.7 GB per crate with debuginfo off, 0.39–3.26 GB with it on;
   link mode is free.
2. **Incremental caches are 55–70 % of it** and are a *consumer-side* setting:
   `[profile.dev.package.<crate>] incremental = false` (accepted by cargo
   1.100.1 without an "unused manifest key" warning) removes them.
3. **cudarc's adapter verbatim is larger than today's shape** (+35 % rlib with
   debuginfo off, +51 % with it on): `OnceLock<_F>::get_or_init` and the
   generic `load::<F>` instantiate std and libloading once per symbol. It
   would make the disk-size driver worse, not better.
4. **What serves the driver** is per-symbol lazy resolution with a non-generic
   lookup and a non-generic cache (v4): rlib 1/14 of today's (debuginfo off)
   to 1/19 (on), incremental 1/5 to 1/6, and build time 9× lower at 16 000
   symbols. The public shape is still cudarc's (`pub unsafe fn` wrappers,
   same semantics).
5. **Build time scales superlinearly today.** v1: ×4 symbols → ×8.1 (6.3 →
   51.0 s); v4: ×4.1 (1.4 → 5.7 s). The 15 237-call constructor is the cause.
6. **Projection, not a measurement** (by the v4/v1 per-symbol ratio): the
   aocl + flame rlib would go from 242 MB to ≈ 17 MB (debuginfo off) and from
   762 MB to ≈ 40 MB (on); incremental from 1.17 / 1.70 GB to ≈ 0.15 / 0.22 GB.
   To be confirmed on the pilot crate.

## 4. Caveats

- Synthetic signatures are heavier than typical BLAS ones (real crates ≈ 7.8
  KB per symbol for v1 at debuginfo off, synthetic 18.6); use the ratios.
- The first real batch (five crates × two modes) ran as two parallel chains,
  so those wall times are upper bounds; sizes are exact.
- v2 at N = 16000 with debuginfo on, and blis/kml with it on, were not run.
- Cold builds only: incremental *re*build behaviour of the shapes was not
  measured.
- `libloading` 0.8.9: `*sym` returns the dlsym address reinterpreted as `T`
  (`os/unix/mod.rs:431-438`, "Additional reference level"); hence
  `get::<AnyFn>` for functions and `get::<*mut T>` for data symbols.

## 5. Reproduce

```sh
./run.sh 4000 false                                  # five shapes, debuginfo off
./run.sh 4000 true                                   # debuginfo on
./run.sh 16000 false "v1 v4"                         # selected shapes only
./rstsr_ffi_build2.sh 2700 rstsr-lapack-ffi:default rstsr-lapack-ffi:dynamic_loading
CARGO_PROFILE_DEV_DEBUG=true ./rstsr_ffi_build2.sh 2700 rstsr-aocl-ffi:flame,lapacke,dynamic_loading
CARGO_INCREMENTAL=0 ./rstsr_ffi_build2.sh 2700 rstsr-aocl-ffi:flame,lapacke,dynamic_loading
```

`CARGO_TARGET_ROOT` (default `~/.cache/tmp-cargo/...`) keeps build output out
of the repository; both scripts delete each target directory after measuring.
