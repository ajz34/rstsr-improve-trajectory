# Phase 5 independent semantic review

Reviewer: fresh GLM-5.4, high. Scope: the five-file Phase 5 RSTSR diff and the
four captured GPU logs. No files were edited by the reviewer.

## Verdict

No Critical, Major, or Medium finding. No blocker. Two Minor findings were
raised for bounded delta finalization.

1. **M1, evidence-scope wording (EN/ZH page 12).** The sentence explaining that
   none of the listed backend differences was exercised explained only the CUDA
   coverage gap. It could be read as implying that the two-device HIP run had
   exercised cross-ordinal events or copies. Suggested correction: state that
   neither backend exercised these differences, that the two-device listing only
   compares ordinals, and that even that listing returned early on CUDA.
2. **M2, link style (core matmul rustdoc).** The relative explicit link resolves
   correctly, but other explicit core intra-doc links use `crate::`-absolute
   paths. Use `crate::device_faer::matmul::matmul_uninit_row_major_faer`.

A pre-existing note about non-faer element types in unchanged prose was
explicitly outside the diff and not a finding.

## Evidence checked

- HIP: 11 stream + 10 policy tests passed; all 21 output blocks matched. The
  two-device listing exercised AMD ordinals 0 and 1.
- CUDA: 11 stream + 8 shared policy tests passed. The two-device listing printed
  its one-GPU early-return line; the other ten stream output blocks matched.
  The two HIP-only policy tests are cfg-gated out.
- Host and toolchain claims match `MSI` / Rust 1.100.1 and `a-Revomech` / Rust
  1.100.0 / one RTX 5070 Laptop GPU / driver 595.112.07.
- The reviewer independently reran both HIP targets serially and confirmed the
  same counts. It also compared source/archive hashes and found the listed
  current-source paths byte-identical to be7710d8.
- Aggregate counts (21 HIP and 19 CUDA test executions), early-return limits,
  HIP-only output captures, workspace 0-byte HIP versus 512-byte CUDA Auto/Fixed
  observations, host-specific capabilities, and EN/ZH parity match the logs and
  assertions.
- The cross-ordinal event path and cross-ordinal D2D path were not executed on
  either backend. BLAS-3, cuSOLVER, cuTENSOR, and HIP numerical differences
  remain source-derived.
- The corrected rustdoc link resolves to the intended existing non-ext
  `matmul_uninit_row_major_faer` function. A private-item rustdoc build was clean
  and the rendered href/title were checked.

The reviewer left the five-file working tree unchanged and made no commit or
push. Review-side scratch logs and hashes remain under `/tmp` with names recorded
by the agent; they are not tracked evidence inputs or public content.
