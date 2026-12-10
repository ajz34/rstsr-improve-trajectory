# 2026-12-10 — hiprc DTK branch review triage

Recheck and tracking for a read-only review of hiprc's DTK branch. The final
findings are in [REVIEW.md](REVIEW.md); the numbered status table is in
[STATUS.md](STATUS.md); the recheck/drop log is in [TRIAGE.md](TRIAGE.md).

## Subject

| repo | branch | base | reviewed | fixes |
| --- | --- | --- | --- | --- |
| `hiprc` (`RESTGroup/hiprc`) | `261210/dtk-hip-headers` | `ddd08c2` | `d54ecd8` | `1470ec6` |

Reviewed commits:

- `726bd70` — add the DTK header fetch
- `d54ecd8` — bind the full DTK module surface
- `1470ec6` — finish DTK family detection and docs

The review itself was read-only at `d54ecd8`; the fixes were applied
afterward in `hiprc` commit `1470ec6`.

## Scope

- Full `git diff main...HEAD` (47 files), with emphasis on documentation,
  ADRs, CI, and the fetch/ABI contracts.
- Code checks were secondary: build detection, generated FTB gates, wrapper
  coverage, and symbol-level evidence for DTK surface exports.
- No DTK device/DCU was available. Runtime behavior was not tested; ABI,
  compile, generated-code, and dynamic-symbol evidence only.

## Outcome

**8 tracked review points:** 1 P1, 4 P2, 3 P3; 1 S2, 6 S3, 1 S4. All eight
were fixed in `hiprc` commit `1470ec6` on 2026-12-10. Nine prior
claims were dropped and four were merged as over-review; see
[TRIAGE.md](TRIAGE.md).

The implementation itself satisfies the main request: all 13 DTK-supported
modules are bound for 25.04.4, 26.04.1, and 26.10; the four absent modules
are rejected; the full tarball fetch is implemented; mixed ROCm/DTK ABI
features are rejected. The remaining issues are documentation accuracy,
ADR process, one DTK root/version pairing risk, and the release/install
wording.

## Recheck method

Each previous claim was classified as:

- **confirmed** — still true against `d54ecd8`;
- **merged** — true, but a duplicate of another tracked point;
- **dropped** — ambiguous, cosmetic, out of spec, or not worth tracking.

The recheck used source inspection, the three DTK `SOURCE` files, the
top-level header trees, and `nm -D` on each release's
`libgalaxyhip.so.5.2.*` for the mangled surface symbols. The detailed
disposition is in [TRIAGE.md](TRIAGE.md).

## Fix pass

The fixes are in `hiprc` commit `1470ec6`, based on `d54ecd8`:

- `build.rs`: auto-detected DTK roots are accepted only when the major/minor
  release matches the selected node; `HIP_PATH`/`ROCM_PATH` are filtered too.
- `src/lib.rs`, `AGENTS.md`: DTK feature/detection/library-path docs.
- `docs/decisions/2026-12-10-dtk-family-followups.md` plus links in the stale
  records; `abi-node` test description corrected in place.
- `README.md`, `CHANGELOG.md`, `docs/decisions/2026-12-10-dtk-abi-family.md`,
  and `scripts/fetch-rocm-headers.sh`: extraction, floor, mangled-symbol,
  install, and comparison wording.

Verification: `cargo fmt --all -- --check`, generator tests 15/15,
`cargo check` for all three DTK nodes, `cargo test --features dtk-26100
--no-run`, clippy with `-D warnings`, and `cargo doc` with
`RUSTDOCFLAGS=-D warnings` all pass. A fake `HIP_PATH` at 25.04 was ignored
for an explicit 26.10 build, while a matching 26.10 root was recorded.
