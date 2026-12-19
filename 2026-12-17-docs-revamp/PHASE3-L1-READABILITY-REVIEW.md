# Phase 3 L1 readability review

Scope: all 17 new anchor documents and their associated type documents at base `55147886` plus the current uncommitted changes. No Critical findings.

## Major

### M1. Twelve order-dependent anchors do not show the required column-major behavior

The following `# Examples` sections contain only row-major calls even though their opening notices say that matrix-axis placement, broadcasting, or defaults change with device order:

- `rstsr-linalg-traits/src/docs/cho_factor.md:81`
- `rstsr-linalg-traits/src/docs/cho_solve.md:92`
- `rstsr-linalg-traits/src/docs/det.md:69`
- `rstsr-linalg-traits/src/docs/inv.md:70`
- `rstsr-linalg-traits/src/docs/ldl.md:84`
- `rstsr-linalg-traits/src/docs/lu.md:73`
- `rstsr-linalg-traits/src/docs/lu_factor.md:67`
- `rstsr-linalg-traits/src/docs/lu_solve.md:98`
- `rstsr-linalg-traits/src/docs/matrix_power.md:78`
- `rstsr-linalg-traits/src/docs/qr.md:81`
- `rstsr-linalg-traits/src/docs/slogdet.md:68`
- `rstsr-linalg-traits/src/docs/solve_general.md:88`

This leaves the most consequential part of each warning abstract and misses the linalg profile's per-mode example requirement. The corresponding `doc_draft` files already contain order/stack cases, so this is a presentation omission rather than missing executable coverage.

**Replacement direction:** add one compact paired `RowMajor`/`ColMajor` example to each listed page, derived doc_draft-first from the existing order/stack cases. Show the changed matrix/result axes or resolved default rather than repeating the basic call. Keep these as shape-focused examples with little or no value output; do not add one example per overload. For `qr`, the existing order/stack draft can replace the overlong primary example identified in N1.

## Minor

### N1. The common QR example front-loads backend-sign canonicalization instead of the operation

`rstsr-linalg-traits/src/docs/qr.md:83-116` spends 34 lines mutating `Q` and `R` to normalize signs before a reader sees a straightforward QR call. This duplicates the non-uniqueness discussion at `qr.md:138-142` and weakens progressive disclosure relative to the otherwise concise family pages.

**Replacement direction:** make `# Examples` start with a short reduced-QR call that checks `A ≈ Q R` and orthogonality, optionally printing shapes. Move sign/phase canonicalization to an `# Elaborated examples` subsection only if it remains useful; retain the distinct reduced-versus-complete shape example at `qr.md:118-132`.

### N2. The vector-norm string-order panic bullet is self-contradictory on first reading

`rstsr-linalg-traits/src/docs/vector_norm.md:57-58` says both “the order string is not `"fro"` or `"nuc"`” and “or the order is `"fro"` or `"nuc"`.” The reader has to perform the logic to discover that every string is refused.

**Replacement direction:** use one direct bullet: “a string order is supplied: vector norms accept numeric orders only, so every string, including `"fro"` and `"nuc"`, returns `InvalidValue`.”

### N3. Four Returns sections repeat details already owned by their result types

The following sections enumerate field shapes/dtypes immediately after linking the result type that owns the same details:

- `rstsr-linalg-traits/src/docs/lu.md:47-51` duplicates `rstsr-linalg-traits/src/traits_def.rs:744-759`.
- `rstsr-linalg-traits/src/docs/lu_factor.md:41-45` duplicates `rstsr-linalg-traits/src/traits_def.rs:829-846`.
- `rstsr-linalg-traits/src/docs/qr.md:48-53` duplicates `rstsr-linalg-traits/src/traits_def.rs:1021-1037`.
- `rstsr-linalg-traits/src/docs/slogdet.md:35-38` duplicates `rstsr-linalg-traits/src/traits_def.rs:933-950`.

This is localized duplication, not a request to shorten all result documentation uniformly.

**Replacement direction:** follow the concise ownership-plus-link pattern already used at `rstsr-linalg-traits/src/docs/ldl.md:53-54`. In each anchor's `# Returns`, name the result and its ownership/result-kind distinction, then delegate field shapes, dtypes, numerical field conventions, and tuple conversions to the linked result type. Remove only the repeated field lists.

## Overall style verdict

**Revision needed for one systematic Major issue; otherwise strong and cohesive.** The group consistently uses one canonical call-form presentation, keeps overloads discoverable without duplicate overload sections, gives the `_f` variants and dispatch traits clear minimal docs, and maintains consistent headings, links, notices, device prose, and See also ordering. Visible examples generally teach distinct behavior, and lengths are proportionate across similar families. No em dash or en dash was added to the 17 prominent anchor documents. After the per-mode examples are surfaced and the three minor presentation issues are addressed, the package should read as a consistent application of the concise `eigh` exemplar rather than a collection of per-family styles.
