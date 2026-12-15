# README section for hiprc (draft)

Agent-authored draft, 2026-12-12. A new section, placed between `## Bindings`
and `## Origins and related projects`. Wording to be adjusted when the module
lands. It contains no local path.

```markdown
## cudarc-compatible names (`import-as-cuda`)

The `import-as-cuda` feature adds the module `hiprc::import_as_cuda`, which
re-exports hiprc under the names cudarc 0.19.10 uses. A crate written against
cudarc switches with one cfg-gated alias per module:

```toml
hiprc = { features = ["import-as-cuda", "hiprtc", "hipblas"] }
```

```rust
#[cfg(feature = "cuda")]
use cudarc;
#[cfg(not(feature = "cuda"))]
use hiprc::import_as_cuda as cudarc;

use cudarc::driver::safe::CudaContext;
```

Every existing `use cudarc::…` line below the alias stays unchanged; the
names can also be spelled `hiprc::import_as_cuda::…`. The alias works only in
the module where it is declared, because a `use` does not reach submodules.

| cudarc module | hiprc module | hiprc feature | beyond `sys` |
| --- | --- | --- | --- |
| `driver`, `runtime` | `hip` | `hip` | `driver`: `result` and `safe` with aliases and adapters; `runtime`: nothing |
| `cublas` | `hipblas` | `hipblas` | `result`, `safe`: aliases (error type, `Cublas` handle) |
| `cublaslt` | `hipblaslt` | `hipblaslt` | `result`, `safe`: aliases where names match |
| `cusolver` | `hipsolver` | `hipsolver` | `result`, `safe`: aliases (status type, `DnHandle`); `culib()` |
| `cusparse` | `hipsparse` | `hipsparse` | `result`: aliases |
| `curand` | `hiprand` | `hiprand` | `result`, `safe`: aliases where names match |
| `cufft` | `hipfft` | `hipfft` | `result`, `safe`: aliases where names match |
| `cutensor` | `hiptensor` | `hiptensor` | `result`: aliases |
| `nvrtc` | `hiprtc` | `hiprtc` | `result`, `safe`: adapters |
| `nccl` | `rccl` | `rccl` | `result`, `safe`: aliases where names match |
| `types` | `types` | — | `CudaTypeName` |

Each compat sub-module is enabled by the hiprc feature in its row. The report
lists what "where names match" leaves out. `cudnn`, `nvtx`, `cufile`, `cupti`,
and `cusolvermg` have no HIP counterpart and are not provided.

**This is not a drop-in replacement.** The names are cudarc's; the types,
values, and behavior are HIP's. Every difference is enumerated in
`docs/compat/cudarc-0.19.10.md`, one line per cudarc item: `aliased`,
`renamed-variant`, `rebuilt-flag-type`, `translated`, `adapted`,
`signature-differs`, `shape-differs`, or `missing`. What a port meets most
often:

- `CUdeviceptr` is an integer here, as in cudarc. hiprc's own `leak`,
  `upgrade_device_ptr`, and `view_ptr*` methods and structs such as
  `CUDA_MEMCPY2D` keep the pointer; convert with `as usize as *mut c_void`.
- Constants keep cudarc's names and carry HIP's values. Never hard-code CUDA
  numbers.
- HIP has no counterpart for some entry points (`cublasLtMatmulAlgoCheck`,
  `cusolverDnXgesvd` on older ABI nodes, the PTX JIT functions), no CUDA
  contexts (`cuCtx*`, primary contexts), and no cudarc version constants.
- Available functions follow hiprc's ABI-node features, not cudarc's
  `cuda-XXXXX` features.

**No API stability.** `import_as_cuda` follows the cudarc release named by
`import_as_cuda::CUDARC_VERSION` and promises no API stability across hiprc
releases, not even patch releases. The pin moves when the maintainers decide,
without a minor version bump. Pin hiprc exactly (`=x.y.z`) if you use this
module. Everything else in hiprc keeps normal semver.

Regenerating the module and the report:

```text
scripts/fetch-cudarc-source.sh
cargo run --manifest-path bindings_generator/Cargo.toml -- \
    --compat-cudarc ~/rocm/downloads/hiprc-cudarc/cudarc-0.19.10
cargo fmt --all
```

The pass reads the committed bindings and the cudarc source; it needs no
header snapshots and runs no bindgen. CI regenerates both and fails on a
diff, so a new difference can only enter through a reviewed change.
```
