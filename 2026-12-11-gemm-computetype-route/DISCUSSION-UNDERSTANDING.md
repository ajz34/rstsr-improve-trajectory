# GEMM Compute Scheme — Shared Understanding

Date: 2026-12-11

Status: agent-authored discussion record, not a final ADR or implementation specification.

This document records the understanding reached before the grilling round. It concerns the
`rstsr-cuda` numeric-policy and fallback design. GEMM is the first implementation target; extension
to other backends is future work.

## 1. Shared model

A compute scheme composes the following concepts:

- **Storage type**: the output storage type, such as `f32`, `f64`, `c32`, or `c64`.
- **Numeric policy**: effective, pedantic, reduced-precision, or emulated arithmetic.
- **Precision requirement**: currently vendor-selected emulation precision; arbitrary user-selected
  precision is not exposed in the initial design.
- **Route requirement**: what execution routes are permitted, with automatic selection as the
  normal case.

Conceptually:

```text
CudaComputeScheme
├── storage type
├── numeric policy
├── precision requirement
└── route requirement

CudaFallbackPolicy = Vec<CudaComputeScheme>
```

A scheme is a request. The actual execution route is known only after resolution, so the selected
route must be recorded separately from the requested route requirement.

## 2. One device-level fallback vector

Use one device-level vector rather than separate per-dtype-family vectors:

```rust
pub struct CudaRuntimeFlags {
    pub compute_fallback: Vec<CudaComputeScheme>,
    // ...
}
```

Each entry names its output storage type. This allows a user to override only selected types while
leaving other types on the crate's built-in behavior.

`CudaRuntimeFlags` is expected to become `Clone` rather than `Copy`, because the fallback policy is
an ordinary `Vec`. Operations should borrow the resolved list for the duration of a call.

The vector retains ordinary vector operations: `push`, `insert`, `append`, `extend`, `retain`,
`clear`, indexing, and assignment.

## 3. Resolution and fallback semantics

Resolution is based on the operation's **output storage type**.

For output type `T`:

```text
entries(T) = schemes whose storage type exactly matches T

if entries(T) is empty:
    use the built-in fallback for T
else:
    try entries(T) in order
    select the first scheme an enabled implementation can honor
    if none fits:
        return an error
```

Consequences:

- An empty global vector means built-in behavior for every supported output type.
- A nonempty vector can leave some output types unconfigured; those types use built-in behavior.
- If entries exist for `T` but none can be honored, the operation fails. `Effective` is not
  implicitly appended.
- There is no implicit inheritance from `f32` entries to `c32`, or from `f64` to `c64`.
- If cross-dtype inheritance is wanted later, it must be explicit rather than inferred.

Examples:

| Configured vector | Output | Behavior |
|---|---|---|
| `[f64: Emulated, f32: FastTF32]` | `c32` | Built-in fallback, because no `c32` entries exist |
| `[f64: Emulated, f32: FastTF32]` | `f32`, TF32 unavailable | Error, because `f32` entries exist but none fit |
| `[f64: Emulated]` | `f32` | Built-in fallback, because `f32` is unconfigured |
| `[]` | any supported type | Built-in fallback |

A scheme fits only when an implementation can honor it for the current dtype triple, layout,
batching, available bindings, loaded library, GPU capability, and enabled execution routes.

For `Emulated`, acceptance by a vendor API is not sufficient: the selected route must actually
engage emulation. Moving between two emulation-capable drivers is internal route fallback. Moving
from emulated arithmetic to native/effective arithmetic is numeric-policy fallback and therefore
requires another vector entry.

## 4. Numeric policies

The initial vocabulary is conceptually:

```text
Effective
Pedantic
Reduced(reduced-precision choice)
Emulated
```

Existing choices such as TF32, FP16, BF16, and FP16 accumulation are reduced-precision policies.
They remain useful presets and fit naturally into the fallback vector.

### Effective versus pedantic

- **Effective** means ordinary CUDA library behavior, such as the usual cuBLAS compute types. This
  is the common choice for CUDA users. It may use vendor algorithms and may be influenced by vendor
  emulation settings.
- **Pedantic** means stricter arithmetic semantics and reduced algorithmic freedom. It is not a
  promise of bitwise IEEE equivalence across devices and libraries.

The default should not be described as guaranteeing IEEE arithmetic. `Effective` is the preferred
conceptual name; whether the public variant remains `Default` is still open.

### Emulated precision

The initial `Emulated` policy does not expose `Fixed(bits)` or `MaxBits(bits)`.

NVIDIA's fixed-point controls concern retained mantissa bits and quantization. They do not directly
mean "N significant bits," and the actual retained precision may be rounded upward. Since the user
accepts approximate vendor-controlled emulation, CUDA chooses the precision under its emulation
rules.

The current `fixedpoint_mantissa_bits` field should therefore be removed rather than preserved as an
unusable knob. Advanced precision control can be reconsidered later if there is a concrete need.

IEEE binary64 has 52 stored mantissa bits, or 53 bits of significand precision including the
implicit leading bit. Documentation must not equate this directly with NVIDIA's retained-mantissa
controls.

## 5. Explicit emulation and native fallback

An explicit emulated request does not implicitly fall back to native/effective arithmetic.

Examples:

```text
[Emulated]             -> emulation or error
[Emulated, Effective]  -> emulation or effective arithmetic
[]                     -> built-in effective behavior
```

There is no separate `allow_native_fallback` boolean. Fallback is represented by later entries in
the vector.

The initial `Emulated` policy is intended to request eager emulation. The precise public expression
of emulation strategy remains an implementation/API detail to settle during grilling.

## 6. Numeric fallback versus driver fallback

Two distinct chains must remain separate:

1. **Numeric-policy fallback**: the user-visible ordered vector of schemes.
2. **Execution-route fallback**: the internal ordered set of eligible drivers or backends.

A driver chain implements one scheme. It must not silently change the numeric policy.

For example, falling from `cublasGemmEx` to classic cuBLAS is acceptable when both honor emulation.
Falling from emulated FP64 to native FP64 is not acceptable unless the vector explicitly permits it.

Driver forcing and tracing remain expert controls, separate from ordinary numeric-policy
configuration.

## 7. Shared definition across future backends

All future backends should consume the same public `CudaComputeScheme` definition:

- cuBLAS;
- cuBLASLt;
- cuTENSOR;
- cuSOLVER;
- other eligible backends.

Each backend translates the shared request into private native types:

```text
CublasCompute
CublasLtCompute
CutensorCompute
CusolverCompute
```

Vendor-specific types must not leak into the public fallback vector.

A shared definition does not imply universal support. For example:

- `Pedantic` may not have a faithful cuTENSOR or cuSOLVER equivalent.
- TF32 may not be available for a particular cuSOLVER routine.
- A cuBLASLt route requirement is meaningless for a cuSOLVER factorization.
- Emulated FP64 support can vary by routine within cuSOLVER.

Unsupported translations must be reported as unsupported so the fallback vector can advance. They
must not be silently replaced with a merely similar-looking strict mode.

The future implementation needs an operation-specific capability matrix:

```text
(operation, shared scheme, backend, library version, GPU) -> supported / unsupported
```

## 8. Backend-local configuration

Sharing the scheme does not mean sharing handle state:

- cuBLAS and cuBLASLt use their own descriptors and handle controls.
- cuTENSOR uses compute descriptors.
- cuSOLVER has independent math-mode and emulation controls.

Each adapter applies the resolved scheme to its own state. For cuSOLVER, the same policy must surround
both workspace query and execution because workspace size can depend on math mode and emulation
strategy.

`RouteRequirement::Auto` means automatic selection among backends eligible for the current
operation, not an attempt to use every NVIDIA library.

## 9. cudarc and FFI policy

The design is not constrained to cudarc's safe wrappers. The current GEMM implementation already
uses raw sys entries where necessary.

Use safe wrappers when they express the required behavior. Bypass them when they hide descriptors,
algorithm selection, workspace control, or handle policy. Missing bindings may be supplied through
minimal internal FFI or version-gated dynamic loading.

The key distinction is that some controls are missing from cudarc's generated bindings entirely,
not merely from its safe wrappers. Local FFI is therefore an implementation enhancement, not a
change to the public numeric-policy model.

## 10. Implementation scope

The agreed order is:

1. Define the shared scheme and fallback semantics.
2. Implement GEMM thoroughly: policy resolution, vendor-selected emulation precision, eager
   emulation enforcement, capability checks, cache keys, tracing, and tests.
3. Extend the same vocabulary to cuTENSOR contractions.
4. Extend it to TRSM and other BLAS routines where the vendor honors the policy.
5. Extend it to cuSOLVER, including policy-scoped workspace queries.

Unsupported backend/policy combinations should fail visibly or advance according to the explicit
fallback vector. Silent downgrading is not the default.

## 11. Current-code findings motivating the redesign

These are discussion context, not immutable conclusions:

- Precision is currently detached from the mode through a device-wide side field.
- Some inapplicable modes are silently downgraded in the GEMM plan.
- cuTENSOR can silently retry with a strict descriptor.
- The classic and `cublasGemmEx` paths do not currently enforce an emulation strategy, so an
  emulation mode being served does not prove emulation actually ran.
- The permanent cuBLASLt emulation exclusion was based on an earlier GPU/library measurement and
  should be revisited using capability detection.
- cuSOLVER and TRSM do not currently consume a shared numeric policy.
- Binding support differs across cuBLAS, cuBLASLt, cuTENSOR, and cuSOLVER.

## 12. Open questions for grilling

The following are intentionally not settled by this document:

1. Exact public names for `Effective`, `Pedantic`, `Reduced`, and `Emulated`.
2. Exact representation of storage type in a scheme: exact dtype, dtype family, or a combination.
3. Whether per-call entries accept a fallback list, a single scheme, or both.
4. How route requirements are expressed without exposing too much driver detail.
5. How vendor environment variables affecting emulation are handled or isolated.
6. The exact mapping of shared emulated FP32 policy to BF16x9 or other backend-specific methods.
7. Whether special-value support needs public control in the initial implementation.
8. The built-in fallback lists for each supported output type.
9. The calibration matrix and documentation needed across GPUs, shapes, dtypes, and library
   versions.
10. Whether advanced precision controls should be added later despite the initial vendor-selected
    approach.

## 13. Calibration and documentation requirements

Future implementation work should include:

- a capability and performance matrix across representative GPU architectures, not only the
  current RTX 5070 Laptop;
- checks that distinguish actual emulation from a silent native fallback;
- numerical calibration for cancellation, dynamic range, overflow/underflow, NaN/Infinity, and
  complex arithmetic where applicable;
- documentation explaining effective versus pedantic versus emulated arithmetic without claiming
  IEEE equivalence;
- examples of ordered fallback lists and the distinction between unconfigured output types and
  configured types whose schemes all fail.
