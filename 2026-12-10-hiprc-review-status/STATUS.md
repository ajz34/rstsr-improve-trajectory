# Finding status

Source: [REVIEW.md](REVIEW.md). Status as of 2026-12-10; P0 fixes are in hiprc `dcf8c8c`, P1 fixes in `a2ae3be`.

| # | Axis | Sev | Pri | Status | Finding |
|---|---|---|---|---|---|
| 1 | Spec | S1 | P0 | fixed in `dcf8c8c` | rocBLAS variadic entry points were de-variadicized. |
| 2 | Spec | S1 | P0 | fixed in `dcf8c8c` | By-value `hipComplex`/`hipDoubleComplex` parameters use the wrong x86-64 ABI. |
| 3 | Spec | S2 | P0 | fixed in `dcf8c8c` | CI is red: 10 of 20 jobs fail now, before any push. |
| 4 | Spec | S2 | P0 | fixed in `dcf8c8c` | The opt-in module feature contract is broken for three modules. |
| 5 | Spec | S2 | P0 | fixed in `dcf8c8c` | Auto-detection silently selects the wrong ABI node on ROCm 10.x. |
| 6 | Spec | S2 | P0 | fixed in `dcf8c8c` | The advertised `rocm-07200` node cannot load or launch a kernel. |
| 7 | Standards | S2 | P1 | fixed in `a2ae3be` (hiprc-specific) | hipSOLVER handle is destroyed twice on the error path. |
| 8 | Spec | S2 | P1 | fixed in `a2ae3be` (cudarc-inherited) | `dynamic-linking` + `hipfft` cannot link. |
| 9 | Spec | S2 | P1 | fixed in `a2ae3be` (hiprc↔cudarc parity failure) | RCCL `broadcast` diverges from the cudarc oracle and from NCCL's contract. |
| 10 | Spec | S2 | P1 | fixed in `a2ae3be` (hiprc-specific) | The HEAD commit's "transitive reuse ownership / convergent regeneration" is not implemented (latent). |
| 11 | Standards | S2 | P1 | fixed in `a2ae3be` (hiprc-specific) | Canonical regeneration is not reproducible from the documented steps. |
| 12 | Standards | S2 | P1 | fixed in `a2ae3be` (hiprc↔cudarc parity failure) | Safe `set_stream` APIs drop a cudarc `unsafe` contract. |
| 13 | Spec | S2 | P1 | fixed in `a2ae3be` (hiprc-specific) | CI departs from the accepted CI plan in ways that hide real failure classes. |
| 14 | Spec | S2 | P1 | fixed in `a2ae3be` (hiprc-specific) | `scripts/fetch-rocm-headers.sh` does not provide the promised reproducibility/input integrity. |
| 15 | Spec | S2 | P1 | fixed in `a2ae3be` (hiprc-specific) | Test suite masks failures and CI never runs it. |
| 16 | Spec | S2 | P1 | fixed in `a2ae3be` (hiprc↔cudarc parity/documentation failure) | The publish/default-feature path is untested and needs a ROCm install despite the README. |
| 17 | Spec | S2 | P2 | fixed in `c092a01` (Medium-confidence UAF hardening) | hipRTC `Program` does not retain the source/name/header `CString`s. |
| 18 | Standards | S2 | P2 | fixed in `c092a01` (hiprc-specific) | hipBLASLt f64 matmul scales are truncated through an `f32` config. |
| 19 | Spec | S2 | P2 | partial in `c092a01` (access/sync/rollback fixed, host-NUMA prefetch not portable) | Unified-memory attach modes deviate from HIP/cudarc despite the parity decision. |
| 20 | Spec | S3 | P2 | partial in `c092a01` (algorithm-selection destroy added, remaining query/legacy wrappers left) | `hipsparselt::result` omits 14 of 34 sys entry points, including half the algorithm-selection lifecycle. |
| 21 | Standards | S3 | P2 | fixed in `c092a01` (raw out-pointers) | `hipsparselt` out-params use `&mut T` for memory documented as uninitialized. |
| 22 | Spec | S3 | P2 | fixed in `c092a01` (hipTensor/HIP runtime decoders; hipSPARSELt 2.0.9 encoding verified correct) | Version helpers decode the wrong encodings. |
| 23 | Standards | S3 | P2 | fixed in `c092a01` | `NcclError::description()` infinite-recurses on its null fallback. |
| 24 | Standards | S3 | P2 | fixed in `c092a01` (a-e) | Stream/graph/context state handling and error paths. |
| 25 | Standards | S3 | P2 | fixed in `c092a01` (compile log retained) | `HipContext::load_module_from_src` discards the hipRTC diagnostics. |
| 26 | Standards | S3 | P2 | fixed in `c092a01` (safe slice accessors now unsafe) | Safe `as_slice`/`as_mut_slice` form references over uninitialized memory. |
| 27 | Spec | S3 | P2 | fixed in `c092a01` (HIP 6.x sonames) | Loader sonames omit HIP 6.x major suffixes. |
| 28 | Spec | S3 | P2 | fixed in `a2ae3be` (hiprc-specific) | MSRV claim is false. |
| 29 | Spec | S3 | P2 | fixed in `c092a01` (guard/precedence/linking modes/docs) | ABI-node and linking-mode validation gaps. |
| 30 | Standards | S3 | P2 | fixed in `c092a01` (docs softened, panicking Default removed, ReduceOp/broadcast_in_place/Group guard confirmed present; cudarc duplicate Group methods intentionally not mirrored) | RCCL safe-layer parity is overstated relative to cudarc. |
| 31 | Spec | S3 | P2 | fixed in `c092a01` (README/lib claims) | README/lib.rs make claims the code contradicts. |
| 32 | Spec | S3 | P2 | fixed in `c092a01` (decision records/inventory counts/amendments) | Accepted decision records are stale/contradicted. |
| 33 | Standards | S3 | P2 | fixed in `c092a01` (descriptions/mapping/version/roctx/alias fixed; rocSOLVER prefix names the actual rocblas_status enum and HipTypeName is a public helper, both non-defects) | Error-surface inconsistencies across hand-written tiers. |
| 34 | Standards | S4 | P3 | fixed in `c092a01` (banner/docs/dead code/manifest/atomic writes) | Generator hygiene/marker gaps. |
| 35 | Spec | S4 | P3 | fixed in `c092a01` (example required-features/docs, hipRAND normal test) | Small examples/tests gaps. |
| 36 | Standards | S4 | P3 | fixed in `0096cd7` (uses `hipDrvLaunchKernelEx` with `hipFunction_t`; GPU launch tests pass) | `hipLaunchKernelExC` is called with an opaque `hipKernel_t` as `fPtr` |
