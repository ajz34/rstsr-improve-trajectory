---
name: cargo-publish-symlinks
description: cargo publish/package dereferences relative symlinks that point outside the package root (verified on rstsr-openblas-ffi 0.6.1), so cross-crate symlinks inside a repository are safe to publish
metadata:
  type: reference
---

Verified 2026-12-06 with cargo 1.102.0-nightly on `rstsr-ffi` (`ee7175b`), where 35 generated files are relative symlinks such as `rstsr-openblas-ffi/src/lapack/ffi_extern.rs -> ../../../rstsr-lapack-ffi/src/lapack/ffi_extern.rs`:

- `cargo package -p rstsr-openblas-ffi --list --allow-dirty` lists the linked files as ordinary package files.
- The published crate in `~/.cargo/registry/src/*/rstsr-openblas-ffi-0.6.1/src/lapack/` has them as regular files with full content.

So a symlink to a sibling crate is materialized at publish time; no `include`/`exclude` handling is needed. Caveats: a Windows checkout needs `core.symlinks` (rstsr-ffi has no Windows CI job), and dead legacy files kept only as link targets would be packaged too.
