# Runtime check of the Accelerate `dynamic_loading` path on Linux

The macOS-only crate can be exercised under `dynamic_loading` on any platform:
nothing is linked at compile time in that mode, so a stub shared library that
exports the new-interface symbols (`<name>$NEWLAPACK`, `<name>$NEWLAPACK$ILP64`)
stands in for the framework. This verifies the emitter's conditional-`link_name`
path (the B0 review's R2) at runtime without a Mac.

Four stubs (all built by `run.sh`, gcc accepts `$` in identifiers):

| stub | exports | meaning |
|---|---|---|
| `new_only` | `dgesv$NEWLAPACK`, `dgemm$NEWLAPACK`, `cblas_dgemm$NEWLAPACK`, threading | a framework without the deprecated legacy interface |
| `legacy_only` | `dgesv_`, `dgemm_`, `cblas_dgemm`, threading | a library with none of the bound symbols |
| `both` | both sets | today's framework |
| `ilp64` | the `$NEWLAPACK$ILP64` set + legacy | ILP64 build |

`run.sh` writes a temporary integration test into `rstsr-accelerate-ffi/tests/`,
runs one scenario per process (the library handle is a process-global
`OnceLock`), and deletes the test again. Expected output on 2026-12-07:

```
LP64  new_only    -> panic: condition unfulfilled (`dgesv_` not found)   <- the probe bug
LP64  legacy_only -> panic: Missing symbol `dgesv$NEWLAPACK`            <- the probe admits it
LP64  both        -> ok info=42
ILP64 ilp64       -> ok info=43
```
