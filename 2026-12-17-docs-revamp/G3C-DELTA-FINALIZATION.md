# G3c-initial delta finalization

## Scope

- RSTSR baseline/HEAD: `e3827d6232a8417d1500ebc010ac744b7922882c`; the pre-existing diff contains exactly the six authorized files.
- Reusable Kimi K3.1 Pro high delta/finalizer role. This pass triages only the supplied semantic and readability findings; it is not another review cycle.
- No runtime/export/API/test/Cargo/CI edits, remaining-family documentation, historical inspection, commit, fetch, rebase, push, or PR.

## Finding dispositions

| Finding | Disposition | Edit/evidence |
| --- | --- | --- |
| S1 | Fixed | Confirmed KML's standard and generalized `eigvalsh` implementations all assert 2-D input in `crates-device/rstsr-kml/src/linalg_spec_impl/eigvalsh.rs`. Both facade pages now state explicitly that `DeviceKML` accepts 2-D inputs only for standard and generalized `eigvalsh`. The generalized-only qualifier was removed. |
| S2 | Fixed | Confirmed Faer `eigvals` returns a bare complex eigenvalue tensor, while `eig` returns `EigResult` with `right: Some(...)`. The extension page now says `DeviceFaer` provides `eig(a)` (right eigenvectors) and `eigvals(a)`. |
| N1 | Fixed | Replaced "does not duplicate" with "This page states backend scope only; it does not cover per-function ownership, numerical behavior, runtime requirements, or failure behavior." |
| R1 | Fixed | Split the Array API introduction into three short paragraphs: the 2025.12 target; the `rstsr_faer.api`/`rstsr-faer-py` evidence namespace, validation-only role, official suite, and harness-owned pins; and partial status plus `/latest/` navigation semantics. Both external links and all existing semantics are preserved. |
| R2 | Resolved before this pass | The maintainer-requested compact backend section supersedes the proposed split/reorganization. No dense detail was restored or reorganized. |
| R3 | Fixed | Replaced the repeated `PinvRtol` wording with the concise order notice: last two matrix axes under `RowMajor`, first two under `ColMajor`, corresponding batch shapes, and right/left `Array` tolerance alignment. The existing Array link is preserved. |

The optional cheat-sheet opening rewrite was left unchanged. Tracker headers, `LstsqResult`, unrelated `EigSide`/`Homogeneous`/`QrMode` docs, and tests were not touched.

## Files edited by this pass

- `rstsr/src/docs/cheatsheet_linalg.md`
- `rstsr/src/docs/array_api_standard_extension.md`
- `rstsr-core/src/docs/array_api_standard.md`
- `rstsr-linalg-traits/src/traits_def.rs`

The other two authorized pre-existing modifications, `rstsr-core/src/format/mod.rs` and `rstsr-linalg-traits/tests/tracking/doc_coverage.csv`, were inspected but not changed by this pass.

## Validation

| Check | Result |
| --- | --- |
| `git diff --check` | Pass |
| `cargo fmt -p rstsr-core -p rstsr-linalg-traits -p rstsr -- --check` | Pass |
| `RUSTDOCFLAGS='--html-in-header katex-header.html' cargo doc -p rstsr-core --no-deps` | Pass, 0 warnings |
| `RUSTDOCFLAGS='--html-in-header katex-header.html' cargo doc -p rstsr-linalg-traits --no-deps --features faer` | Pass, 0 warnings |
| `RUSTDOCFLAGS='--html-in-header katex-header.html' cargo doc -p rstsr --no-deps --features 'default openblas linalg sci tblis dlpack'` | Pass, 0 warnings |

Rendered HTML retains the format trait links and the `PinvRtol::Array` variant destination. The Array API introduction retains both external links and the existing `/latest/` table destinations. No tests were run in this proportionate documentation-only pass; the main session retains final test validation.
