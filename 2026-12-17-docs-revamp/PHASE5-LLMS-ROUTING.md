# Phase 5 follow-up: future-facing llms.txt routing

Status: **COMPLETE and committed as `75c1dff1`** (`book (docs): add
future-facing llms routing`). One new RSTSR file; no push or PR.

## Maintainer clarification

The initial Phase 5 scout found no demonstrated current consumer and the lead
removed the initial unintegrated draft. The maintainer then named the downstream
RUAA and REST ecosystems as potential consumers and explicitly clarified that
this surface is for **future** consumers. That product decision supersedes the
initial deferral. No current usage or retrieval is claimed.

The public file is generic and contains no local paths, downstream-project
references, trajectory references, copied API contracts, runtime claims, or
capability data.

## Delivered source

`book/static/llms.txt` is a 49-line curated English routing file with 25 entries.
It routes to the canonical book, facade/core/linalg docs.rs, backend docs, and
GitHub. It explains the development-book versus published-docs.rs version
relationship without hardcoding a release number.

Every entry carries an HTML comment of the form:

```text
<!-- source: book/docs/quickstart.mdx -->
```

All 25 repository-relative paths exist. The 13 unique canonical book URLs in the
entries resolve to generated content. The source comments are metadata for
future consumers; they do not create a second prose corpus.

## docs.rs decision

No docs.rs `llms.txt` or symlink is needed. Live checks found no existing
per-crate RSTSR `llms.txt` at the obvious crate/version paths. docs.rs officially
provides rustdoc JSON downloads under `/crate/<crate>/<version>/json`, which are
already versioned structured data. A repository symlink cannot create a raw
docs.rs endpoint and could introduce a package-boundary copy, so no symlink was
added. The curated book file retains links to the actual docs.rs API roots.

References checked on 2026-12-19:

- https://docs.rs/about/rustdoc-json (official JSON URL contract)
- https://docs.rs/rstsr/latest/rstsr/llms.txt (404)
- https://docs.rs/rstsr/0.11.0-alpha.1/rstsr/llms.txt (404)

## Proportionate review and validation

The maintainer explicitly waived heavyweight review for this one-file change.
The existing fresh Kimi K3.1 Pro low writing review raised two findings: clearer
version guidance and one avoidable em dash. The lead applied both directly and
performed source/link validation. The already-running GLM reviewer was told to
stop; no heavyweight semantic result is required or used.

Validation:

- all 25 entries have exactly one unique `<!-- source: ... -->` comment;
- every source path exists and stays within the repository;
- no em/en dash, stale version wording, `llms-full`, local/downstream reference,
  trailing whitespace, or missing final newline;
- both RTD `/latest/` and canonical Pages `/rstsr/` production builds pass with
  zero warning/error/broken-link lines;
- both builds copy `llms.txt` byte-for-byte to `build/llms.txt`;
- both still resolve 23 English + 23 zh-hans user routes and all 13 canonical
  book destinations in the routing file.

No docs.rs symlink, CI, manifest, runtime/API, or other RSTSR file changed. The
final checkout is clean at `75c1dff1`, 28 commits above the documentation pin.
