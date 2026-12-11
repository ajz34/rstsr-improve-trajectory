# FFI (`sys`) comparison: cudarc 0.19.10 (cuda-13040) vs hiprc (rocm-10020)

One row per public cudarc `sys` item. Excluded: bindgen/generator tag names (`*_st`, `*_enum`,
`*_union`, `*_struct`, `*__bindgen_ty*`), versioned type aliases (`*_v2`), opaque tags, glob
re-exports and modules. `_v2` *functions* (`cublasSgemm_v2`, `cuCtxDestroy_v2`) are public C names and count.

Same-shaped modules (3441 items; hiprc pairs `driver`+`runtime` with `hip`):

### Same-shaped modules

| cudarc module | items | identical | near-identical | variants-renamed | const-as-variant | primitive-alias | flags-as-consts | subset | values-differ | differs | missing | name-mapped | drop-in |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `driver::sys` | 868 | 363 | 24 | 36 | 0 | 1 | 8 | 19 | 6 | 87 | 321 | 63% | 51% |
| `runtime::sys` | 607 | 376 | 24 | 36 | 0 | 0 | 1 | 17 | 8 | 29 | 116 | 80% | 74% |
| `cublas::sys` | 541 | 433 | 12 | 2 | 0 | 0 | 0 | 5 | 8 | 5 | 76 | 85% | 83% |
| `cublaslt::sys` | 102 | 31 | 0 | 2 | 0 | 0 | 0 | 8 | 5 | 5 | 51 | 50% | 40% |
| `cusolver::sys` | 541 | 305 | 3 | 6 | 0 | 1 | 0 | 5 | 12 | 2 | 207 | 61% | 59% |
| `cusparse::sys` | 486 | 418 | 4 | 18 | 0 | 0 | 0 | 8 | 2 | 10 | 26 | 94% | 92% |
| `curand::sys` | 52 | 32 | 0 | 6 | 0 | 0 | 0 | 2 | 2 | 0 | 10 | 80% | 76% |
| `cufft::sys` | 58 | 40 | 3 | 2 | 0 | 0 | 0 | 4 | 0 | 2 | 7 | 87% | 84% |
| `cutensor::sys` | 72 | 46 | 0 | 6 | 0 | 0 | 0 | 6 | 0 | 3 | 11 | 84% | 80% |
| `nvrtc::sys` | 29 | 16 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 12 | 58% | 58% |
| `nccl::sys` | 85 | 50 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 33 | 61% | 60% |
| **total** | 3441 | 2110 | 71 | 114 | 0 | 2 | 9 | 75 | 44 | 143 | 870 | 74% | 69% |

Modules whose HIP library has a different API (2369 items):

### API-different modules

| cudarc module | items | identical | near-identical | variants-renamed | const-as-variant | primitive-alias | flags-as-consts | subset | values-differ | differs | missing | name-mapped | drop-in |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nvtx::sys` | 128 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 122 | 4% | 3% |
| `cudnn::sys` | 331 | 63 | 6 | 9 | 0 | 0 | 0 | 10 | 9 | 32 | 202 | 38% | 26% |
| `cufile::sys` | 112 | 50 | 2 | 7 | 0 | 0 | 0 | 8 | 2 | 8 | 35 | 68% | 59% |
| `cupti::sys` | 1798 | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1791 | 0% | 0% |
| **total** | 2369 | 121 | 11 | 16 | 0 | 0 | 0 | 18 | 11 | 42 | 2150 | 9% | 7% |

Excluded from the tables: 1653 tag/internal records.

- `name-mapped`: a hiprc item exists under the mapped name (AMD HIPIFY map, then prefix rules).
- `drop-in`: identical, near-identical, variants-renamed, const-as-variant or subset.
- `near-identical`: Rust types differ only by pointer constness or `T*` vs `void*`.
- `subset`: some cudarc enum variants have no HIP variant; `values-differ`: same-named variants carry different numbers (name-based aliasing stays type-safe, value-based code breaks).
- `flags-as-consts`: cudarc bindgen-style flag enum that hiprc spells as integer consts with the same values (`CUevent_flags` vs `hipEventDisableTiming: u32`); a compat module re-creates the enum and wraps the functions taking it. `primitive-alias`: integer typedef (`type cusolver_int_t = i32;`).
- Functions whose cudarc signature has a flag-enum parameter count as `identical` after erasing the enum wrapper and carry `flag_enum_params` in `out/ffi_plan.json`.
