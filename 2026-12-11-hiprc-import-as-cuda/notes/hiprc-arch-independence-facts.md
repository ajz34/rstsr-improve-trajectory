# hiprc's x86_64 dependence and the `double2` ABI (facts for the grilling)

Subagent report (`arch-facts`, model `zai-coding-cn/glm-5.4`), 2026-12-12,
read-only survey of `/home/a/rstsr_pack/hiprc` at `b6711af`, its header
snapshots under `~/rocm/downloads/hiprc-rocm-headers/`, `/opt/rocm`, and cudarc;
plus compiler probes under `/home/a/.cache/tmp-cargo/arch-probe/`. Verbatim
except for this header. Paths like `<hiprc/…>` are relative to the hiprc
checkout. **The lead has not re-run these probes** (see README follow-up).

### 1. Architecture-dependent constructs and aarch64 compilation

Search of `src/`, `build.rs`, `bindings_generator/src/` for `target_arch`,
`core::arch`, `std::arch`, `__m128`, `_mm_`, `x86`, `aarch64` (`target_arch`,
`std::arch`, `aarch64`: **not found**):

- `hip/sys/mod.rs:982`, `:6930–6945`: unguarded
  `pub struct double2(core::arch::x86_64::__m128d)` and `Default`/`new`/`x`/`y`
  calling `_mm_setzero_pd`, `_mm_set_pd`, `_mm_cvtsd_f64`, `_mm_unpackhi_pd`.
- `rocprofiler/sys/mod.rs:2300`, `:2361`, `:2382–2384`, `:2459–2461`: six
  byte-string build-host metadata constants (`ROCPROFILER[_SDK]_LIBRARY_ARCH`,
  `*_SYSTEM_PROCESSOR`, `*_SYSTEM_VERSION` = `"x86_64..."`) baked from the
  x86_64 header snapshot; they compile everywhere.
- `build.rs:684`: dynamic-linking search subdir `"lib/x86_64-linux-gnu"`
  (besides `"lib"`, `"lib64"`; skipped if absent; no `"lib/aarch64-linux-gnu"`).
- `bindings_generator/src/main.rs:333–355`, `:770`: the generator template that
  emits `double2(__m128d)` and its unit-test assertion.
- `bindings_generator/src/merge.rs:854–856`: comment justifying
  `#![allow(improper_ctypes)]` for `double2`.
- **Non-x86_64 compilation (`-F hip`): fails.** Confirmed with the installed
  target `aarch64-unknown-linux-gnu`
  (`TMPDIR=/home/a/.cache/tmp-cargo CARGO_TARGET_DIR=/home/a/.cache/tmp-cargo/arch-probe/target cargo check --offline --locked --lib -F hip --target aarch64-unknown-linux-gnu`):
  **15 errors** (8 with `--no-default-features -F hip,fallback-dynamic-loading,rocm-10020`;
  the same 15 with all 18 module features):
  - 6 × `E0433` (`cannot find x86_64 in arch`) in `hip/sys/mod.rs:982`,
    `:6930–6945`.
  - 2 × `E0308` (`*mut/*const i8` vs aarch64 `c_char = u8`) in
    `hip/result.rs:158–160` (`[0i8; 256]`).
  - 7 × `E0277`/`E0308` (`*const i8` / `vec![0i8; size]` vs `c_char = u8`) in
    `hiprtc/result.rs:132–133`, `:137`, `:168–170`, `:182–184`.

### 2. Why `double2` has this shape

- `docs/decisions/2026-12-10-review-driven-ffi-fixes.md:27–38`, `:62–67`
  assumed `double2` is a raw C extended vector passed in one SSE register
  (claiming a two-`f64` struct would pass in two SSE registers and mismatch C),
  and that ROCm hosts are x86_64-only.
- `bindings_generator/src/main.rs:272`, `:301–368` (`normalize_vector_types`)
  overwrites `target/bindings/<mod>-<label>.rs` in place, replacing
  `pub type float2 = __BindgenOpaqueArray8<[u8; 8usize]>;` and
  `pub type double2 = __BindgenOpaqueArray16<[u8; 16usize]>;` with
  `#[repr(C, align(8))] pub struct float2 { pub x: f32, pub y: f32 }` and
  `#[repr(transparent)] pub struct double2(core::arch::x86_64::__m128d)`.
- Raw snapshot outputs `hip-6.4.4.rs:500–513`, `:2183–2217` (oldest) and
  `hip-10.2.0.rs:500–513`, `:2477–2511` (newest) already reflect that rewrite.
  Pre-rewrite history (`dcf8c8c~1:src/hip/sys/mod.rs:791–792`) confirms bindgen
  emitted only the two opaque-array typedefs and **no unions** (it makes the C++
  template `HIP_vector_type<T,2>` opaque).
- **ROCm headers**: the header is `/opt/rocm/include/hip/hip_vector_types.h:15–18`
  (identical to `rocm-10.2.0`), which under `__HIP_PLATFORM_AMD__ && __cplusplus`
  includes `amd_detail/amd_hip_vector_types.h` (`amd_hip_complex.h:13`, `:30`,
  `:75` includes it directly and typedefs `hipFloatComplex = float2`,
  `hipDoubleComplex = double2`).
  - **No `__x86_64__` or `__aarch64__` conditionals** in `hip_vector_types.h`
    or `amd_hip_vector_types.h` in any snapshot (`__CUDACC__` appears only in
    `hip_common.h`/`nvidia_detail/*`). Conditionals are
    `__has_attribute(ext_vector_type)`, `__cplusplus`, `__HIPCC_RTC__`,
    `_MSC_VER`, `__INTEL_COMPILER`.
  - Under Clang/GCC C++ (`using float2 = HIP_vector_type<float, 2>;` etc.):
    - **ROCm 6.4.4 and DTK 25.04.4 / 26.04.1 / 26.10**
      (`rocm-6.4.4 …/amd_hip_vector_types.h:40–42`, `:179–192`):
      `struct HIP_vector_base<T, 2> { union { T __attribute__((ext_vector_type(2))) data; struct { T x; T y; }; }; };`
    - **ROCm 7.0.2–10.2.0 and `/opt/rocm`** (`rocm-10.2.0 …:96–100`;
      `rocm-7.0.2:118–121` uses `alignas(alignof(__NATIVE_VECTOR__(2, T)))`):
      **union removed** — `struct alignas(2 * sizeof(T)) HIP_vector_base<T, 2> { using Native_vec_ = ...; T x, y; };`
    - **C mode** (`!__cplusplus`, `rocm-10.2.0:768–788`):
      `typedef struct { T x; T y; } float2/double2;` (no `alignas`).
      **MSVC** (`rocm-10.2.0:1227–1235`):
      `union { struct { double x, y; }; __m128d data; }`.

### 3. ABI comparison

Verified by the subagent with standalone `rustc 1.100.1` + `clang++`/`g++`
probes and `objdump -d` of `/opt/rocm/lib/libhipsparse.so` and
`librocsparse.so`:

| Type | Size / Align | x86_64 SysV by-value | aarch64 AAPCS64 by-value |
| --- | --- | --- | --- |
| C++ HIP `double2` (ROCm 7.0–10.2, `alignas(16)` struct) | 16 / 16 | `xmm0`, `xmm1` (`double, double`) | `d0`, `d1` (HFA `[2 x double]`) |
| C++ HIP `double2` (ROCm 6.4.4 / DTK, `union`) | 16 / 16 | `xmm0`, `xmm1` | **`x0`, `x1`** (non-HFA `i128`) |
| C-mode HIP `double2` (`-x c`, no `alignas`) | 16 / 8 | `xmm0`, `xmm1` | `d0`, `d1` |
| Current `#[repr(transparent)] struct double2(__m128d)` | 16 / 16 | **`xmm0` packed (`<2 x double>`) — MISMATCH** | does not compile |
| Portable `#[repr(C, align(16))] struct double2 { x: f64, y: f64 }` | 16 / 16 | `xmm0`, `xmm1` (**exact match**) | `d0`, `d1` (**exact match**, ROCm 7.0+) |
| Plain `#[repr(C)] struct double2 { x: f64, y: f64 }` | 16 / 8 | `xmm0`, `xmm1` (wrong align: 8 vs 16) | `d0`, `d1` (wrong align: 8 vs 16) |

- **Critical x86_64 finding**: the 2026-12-10 decision's premise was wrong —
  C++ `double2` is passed in **two** XMM registers on **every** ROCm/DTK
  snapshot (`clang++`, `g++`, and the real `/opt/rocm/lib/librocsparse.so`
  `rocsparse_z{nnz,csr2csr}_compress` saving `xmm0` and `xmm1` via `movsd`).
  The current `double2(__m128d)` puts `y` in `xmm0`'s high lane instead of
  `xmm1`.
- **cudarc**: `driver/sys/mod.rs` has **no** `double2`/`float2`.
  `cublas/sys/mod.rs:450–460`, `cufft/sys/mod.rs:123–136`,
  `cusolver/sys/mod.rs:574–587`, `cusparse/sys/mod.rs:703–716` bind the portable
  `#[repr(C)] #[repr(align(16))] pub struct double2 { pub x: f64, pub y: f64 }`
  and `#[repr(C)] #[repr(align(8))] pub struct float2 { pub x: f32, pub y: f32 }`.

### 4. Usage and other vector types

- **0** functions in `src/*/sys/mod.rs` or `src/*/result.rs` spell
  `double2`/`float2` directly; all use aliases (`hipComplex`/`hipFloatComplex`/`hipfftComplex`
  = `float2`; `hipDoubleComplex`/`hipfftDoubleComplex` = `double2`;
  `rocblas_{float,double}_complex` are independent `#[repr(C)]` structs in
  `rocblas/sys/mod.rs:304–356`).
- **`src/*/sys/mod.rs`: 1,813 functions** (914 `float2`-alias: 908 pointer-only,
  6 by value; 899 `double2`-alias: 893 pointer-only, 6 by value):
  - `hipblas/sys/mod.rs`: 635 `float2` pointer, 613 `double2` pointer; 0 by value.
  - `hipfft/sys/mod.rs`: 3 + 3 pointer; 0 by value.
  - `hipsparse/sys/mod.rs`: 84 `float2` (82 pointer-only; **2 by value**:
    `hipsparseCcsr2csr_compress:2575`, `hipsparseCnnz_compress:7133`), 84
    `double2` (82 pointer-only; **2 by value**:
    `hipsparseZcsr2csr_compress:33273`, `hipsparseZnnz_compress:37831`).
  - `hipsolver/sys/mod.rs`: 192 `float2` (188 pointer-only; **4 by value**, all
    DTK-only: `hipsolverSp{C,S}csreigsHost`, `hipsolverSpCcsreigvsi{,Host}`),
    199 `double2` (195 pointer-only; **4 by value**, all DTK-only:
    `hipsolverSp{D,Z}csreigsHost`, `hipsolverSpZcsreigvsi{,Host}`).
- **`src/*/result.rs`: 565 functions** (279 `float2`-alias: 273 pointer-only,
  6 by value; 286 `double2`-alias: 280 pointer-only, 6 by value): `hipfft`,
  `hipsparse`, `hipsolver`, same by-value sets.
- **Other vector types**: `amd_hip_vector_types.h` defines 1–4/8/16-lane vectors
  for 12 scalar types; hiprc binds only `float2`, `double2`, plus an opaque
  `uint3` in `rocprofiler/sys/mod.rs:28954` (pointer-only). No bound host C API
  is missing a function because of an unbound vector type (the only hit across
  snapshots is `rocrand_set_seed_uint4`, which hiprc does not wrap).

### 5. Platform facts

- **AMD accelerators and Arm hosts**: MI300A is an x86_64 APU (24 Zen 4 cores +
  CDNA3), not Arm. Discrete Instinct GPUs (MI300X/MI325X/MI350X/MI355X) target
  x86_64 hosts today; AMD and Fujitsu announced a partnership pairing Armv9
  FUJITSU-MONAKA hosts with Instinct GPUs
  ([Fujitsu/AMD MOU](https://www.fujitsu.com/global/imagesgig5/20241101-01c.pdf)).
- **ROCm aarch64 support (bound versions 6.4, 7.0, 7.2, 7.14, 10.0–10.2)**:
  official ROCm Linux repositories and prerequisites through 6.4–10.2.0 publish
  **x86_64/amd64 only** ([ROCm 6.4 prerequisites](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-6.4.2/install/prerequisites.html#1),
  [ROCm 10.2.0 install](https://rocm.docs.amd.com/en/latest/install/rocm.html?fam=ryzen&i=amdgpu-install&ubuntu-ver=26.04.1&w=graphics&os=ubuntu#3),
  [ROCm #4405](https://github.com/ROCm/legacy-rocm-build/issues/4405#1)).
  Upstream aarch64 host bring-up is underway in `ROCm/TheRock` and
  `ROCm/rocm-systems` ([TheRock #10498](https://github.com/ROCm/TheRock/pull/10498#1),
  [rocm-systems #18007](https://github.com/ROCm/rocm-systems/pull/18007),
  [rocm-systems #2421](https://github.com/ROCm/rocm-systems/pull/2421#1)).
- **Hygon DTK**: not strictly x86_64-only historically. Hygon C86 CPUs are
  x86_64-compatible; some matrices list DCU drivers as x86_64-only, but Kylin
  V10 `aarch64` + Hygon K100 DCU hosts exist with `rock-5.7.1...aarch64` and
  DTK 24.04.x ([Sourcefind 2026-09](https://forum.sourcefind.cn/thread/ff6eb318-a69e-11f1-9283-0242ac150003#1),
  [2025-06](https://forum.sourcefind.cn/thread/1161#1)); DTK 25.04/26.04/26.10
  aarch64 support is **not verified** (published vLLM DTK 26.04 images were
  amd64-only).

### 6. Conclusion

- **Verdict**: replacing `double2(__m128d)` with the portable
  `#[repr(C, align(16))] pub struct double2 { pub x: f64, pub y: f64 }`
  (matching cudarc and `src/types.rs:109–116` `Complex64`) is **ABI-correct on
  x86_64** (it actually **fixes** the current `__m128d` by-value register
  mismatch across all ROCm/DTK nodes) and **ABI-valid on aarch64 for ROCm 7.0+**
  (HFA `d0, d1` and 16-byte alignment, verified including stack spill).
- **Exact changes**:
  - `bindings_generator/src/main.rs:326–357` (`normalize_vector_types`): emit
    `#[derive(Clone, Copy, Debug, Default, PartialEq)] #[repr(C, align(16))] pub struct double2 { pub x: f64, pub y: f64 }`
    (updating the unit test at `:760–775`), then regenerate `src/*/sys/mod.rs`.
  - `bindings_generator/src/merge.rs:854–856`: drop `#![allow(improper_ctypes)]`
    (verify no other item triggers it).
  - For aarch64 compilation: replace the hardcoded `i8` by `c_char` in
    `hip/result.rs:158–160` and `hiprtc/result.rs:132–133`, `:168`, `:182`, and
    add `"lib/aarch64-linux-gnu"` in `build.rs:684`.
  - Tests: `tests/pre_v7_ffi_types.rs` and `tests/hipblas_types.rs` need no
    breaking edits; add `size_of`/`align_of` (16/16, 8/8) and `double2 { x, y }`
    field checks to `tests/hipblas_types.rs`.
- **Remaining risks**: (1) pre-7.0 (`rocm-06040`) and DTK nodes on aarch64:
  their `union` header makes `double2`/`float2` non-HFA integers (`x0, x1`/`x0`)
  under AAPCS64, mismatching the portable struct for the 4 `hipsparse*compress`
  and 8 DTK `hipsolverSp*` by-value functions (moot on x86_64; ROCm 6.4 has no
  aarch64 support; DTK 25.04–26.10 aarch64 unverified). (2) **Semver**: removing
  `double2::new`/`x()`/`y()` breaks callers unless they are retained alongside
  the public fields (methods and fields of the same name can coexist in Rust).
  (3) **Other types**: `rocprofiler/sys/mod.rs` keeps x86_64 metadata strings and
  the opaque `uint3` (pointer-only); non-LP64 targets (e.g. Windows LLP64
  `c_long`) remain unverified against Linux x86_64 header snapshots.
