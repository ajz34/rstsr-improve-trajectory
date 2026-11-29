# Review — the einsum span (`47155ab..596cd7b`), 2026-11-29

Two-axis review (standards + spec) of B1–B4 as committed on rstsr `261021/cuda`, performed by an
independent agent over the diff (+3176/−132), with DECISIONS.md / PLAN.md as the spec. No files
were modified by the reviewer.

**Bottom line: spec implementation is faithful — D1–D4, D6–D11, D14 fully met; D5/D12/D13
partially met. No blockers.** Cache-key completeness, the `view_with_layout` unsafe block, the
`MaybeUninit` pointer casts and the test oracle were each checked in detail and judged sound.

## Findings and their resolution (fix commit `e9645ad`, plus `7d07a88`)

| # | finding | severity | resolution |
|---|---|---|---|
| 1 | the shared-plan test was inserted *inside* the neighbouring test's doc comment, splitting it | should-fix | reattached; each test carries its own doc |
| 2 | `has_stride0` set only for engine-derived broadcasts, not operands arriving already stride-0 (user broadcast views) → the old-cuTENSOR materialize rung could never fire for them | should-fix | set for any stride-0 axis with extent > 1 (parse.rs) |
| 3 | the materialized retry re-ran the *resolved* descriptor; a problem needing strict **and** materialization would fail | should-fix | the last attempt runs the strict descriptor when it differs |
| 4 | D5 trace under-delivered: mode-enum debug instead of the resolved descriptor, no workspace bytes, no planning time | should-fix | success line moved into the cache execute; reports the resolved descriptor **by name** (resolved against the library's exports), required workspace bytes, hit/planned time, total |
| 5 | the flags exercise routed operands through the **unflagged** device — the flags were never exercised and the test passed trivially | should-fix (found while applying #4) | operands are created on the flagged device; the trace now visibly shows `f64 32F` (the flag reaching the engine) |
| 6 | missing D12/D13 cells: offset view, user stride-0 input, exact integer data, MAX_MODES refusal, strided-GEMM bench | should-fix | all added (`einsum_offset_and_user_broadcast_views`, `parse_rejects_more_than_max_modes`, bench `gemm-strided` family) |
| 7 | a step wider than two operands would silently serve from `views[0]` (unreachable today) | risk, low | named `RuntimeError` assert |
| 8 | empty path would hit a bare `unreachable!()` | nit | named guard before the loop (`7d07a88`) |
| 9 | nits: stale `allow(dead_code)` + unused `n_ops`; `.unwrap()` vs `expect` consistency; `contract_step` wording; duplicated crate-doc table label | nit | all applied |

## Recorded as unservable (documented, not fixed)

- **Broadcast-up single-operand permute (`i->ij`)**: the D12 cell is unreachable by construction —
  opt-einsum-path rejects an output label occurring in no input (and its `find_output_shape`
  panics on such input), so a step whose output adds a label cannot be produced. The refusal test
  pins the boundary; the engine's family classifier still defends with a named error.
- **Reversed-view operand**: unreachable — rstsr `Layout::new` validates strides non-negative
  (memory note `rstsr-layout-no-negative-strides`).
- **Trace-formatting unit test**: not added; the trace line is smoke-tested by `flags_exercise`
  (now visibly printing the line on hardware).
- **One-shot vs cached bench baseline**: B4's executor is cache-only, so the comparison survives
  as cold-vs-warm in the host-cost cell (246 µs → 43 µs at 64³); the wrap one-shots remain the
  wrap's public API.

## Reviewer's risk notes accepted as-is

- Cache key: no collision possible — every remaining plan input is a per-family constant, and
  execute-time re-validation re-checks the very facts the key carries; the buffer offset is
  correctly excluded (element-size alignment declaration).
- Clear-on-overflow at 256 with the mutex held across planning: acceptable for v1; a bounded LRU
  or per-key locking is the natural v2 if > 256 live shapes appear.
- Strict retry fires on any decline (possibly burning one bounded attempt): harmless, never a
  wrong result.

## Post-fix gates

Full suite **346 passed / 0 failed** on hardware, clippy `--all-targets` 0, `cargo doc -D
warnings` clean, fmt clean. Bench additions: `gemm-strided` `ij,kj->ik` at 1024³ einsum 6.731 ms
vs cuBLAS chain 6.731 ms (identical to 3 decimals).
