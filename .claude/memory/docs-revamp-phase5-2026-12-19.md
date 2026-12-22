---
name: Documentation revamp Phase 5 state 2026-12-19
description: Phase 5 pre-publication commits, CUDA/HIP runtime evidence, routing gate, and remaining publication checks
metadata:
  type: project
---

RSTSR `261217/docs-revamp` is clean at `75c1dff1`, 28 commits above pin
`34914659`. Phase 5 pre-publication is complete at `abb55132` (bilingual CUDA/HIP
book evidence), `27a22ae5` (core Faer matmul rustdoc link), and `75c1dff1`
(future-facing llms routing). No push/PR/release.
Phases 1-3 are complete; Phase 4 remains conditional. The only remaining Phase 5
work is the post-publication deployed-book/external-sync/exact-docs.rs checklist
in `2026-12-17-docs-revamp/PHASE5-ROUTING-RELEASE.md`.

CUDA listings ran serially from an exact be7710d8 archive on
`tailscale-revomech` / `a-Revomech`: stable Rust 1.100.0, one RTX 5070 Laptop,
driver 595.112.07, `CUDARC_CUDA_VERSION=12060`; 11 stream/event + 8 shared policy
tests passed. The two-device test returned early on one GPU. Noninteractive SSH
must source `~/.cargo/env` for Rust; the archive approach leaves remote `main`
untouched. HIP reran at 11 + 10 on MSI, and all 21 HIP output blocks matched.

The maintainer later named downstream RUAA/REST as potential consumers and
explicitly chose an llms.txt for future consumers. `75c1dff1` adds the 49-line,
25-entry curated file with repository-relative source comments. No docs.rs
symlink is needed: it cannot create a docs.rs endpoint; docs.rs already provides
versioned rustdoc JSON. No llms-full, capability JSON, new CI, runtime, or API
work belongs to the completed package.
