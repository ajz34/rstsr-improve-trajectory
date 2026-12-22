# G2 delta finalization

## Scope

- RSTSR HEAD: `ed90ff85952db8f65fea9f7fe6ff12f4e1198f77`, with the pre-existing 14-file G2 diff.
- Reusable Kimi K3.1 Pro high delta/finalizer role. Only supplied reviewer findings were triaged; no new review or issue search.
- No runtime/API/export/dependency edits, G4/G6/G7 work, historical inspection, commit, fetch, rebase, push, or PR.

## Finding dispositions

| Finding | Disposition | Edit |
| --- | --- | --- |
| M1 | Fixed, EN+ZH | Confirmed `rstsr/Cargo.toml` docs.rs metadata enables `default`, `openblas`, `linalg`, `sci`, `tblis`, and `dlpack`. Reference now names exactly those features and excludes other CPU BLAS backends and CUDA/HIP device crates. |
| M2 | Fixed, EN+ZH | Reference now says device types are defined in the separate backend crates; it no longer claims each backend documents its own device type. |
| M3 | Fixed, EN+ZH | Quickstart now instructs the reader to save the listing as `src/main.rs` in a binary crate and run `cargo run`. |
| R1 | Fixed, EN+ZH | Quickstart notes explain the inferred leading axis, each 4×3 `b` matrix times 3×2 `a`, the two 4×2 results and `[2, 4, 2]` shape, borrowing, layout output, and assertion purpose. Code, operator, borrow, and default-row-major semantics are unchanged. |
| R2 | Fixed, EN+ZH | Replaced the landing commitment warning with the neutral fit-assessment sentence, retaining both links. |
| R3 | Fixed, EN+ZH | Removed the duplicate crate-root list from Full API. API map retains all three root links/descriptions; Full API keeps its stable anchor and facade guide links. |
| T1 | Fixed | ZH landing now says `这些页面按顺序编写，供依次阅读。`. |
| T2 | Fixed | ZH quickstart now says `由 Rust 数据、range 与其他张量创建张量。`. |
| T3 | Fixed | ZH Reference now says `本书中可供查阅的页面：`; EN retains `Lookup pages in this book:`, so the optional EN rename was not applied. |

Optional `Rustdoc carries` → `Rustdoc owns` was accepted on the EN Reference page to clarify responsibility; ZH responsibility wording remains unchanged. The optional Fundamentals quickstart-link reorder and broader optional translation/style changes were not applied. These are optional taste items, not unresolved defects.

## Files edited by this pass

- `book/docs/index.mdx`
- `book/docs/quickstart.mdx`
- `book/docs/reference/index.mdx`
- `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/index.mdx`
- `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/quickstart.mdx`
- `book/i18n/zh-hans/docusaurus-plugin-content-docs/current/reference/index.mdx`

Fundamentals pages, `welcome.rs`, configuration, navbar, homepage JavaScript, installation pages, and all other existing G2 files were not changed by this pass.

## Validation

- `git diff --check`: pass.
- `npm run build` from `book/`: pass for `en` and `zh-hans`, with no reported warnings or broken links.
- EN/ZH source structure checks: matching heading levels, explicit anchors, link destinations, frontmatter keys, and code fences for all three page pairs. The shared `rust file=welcome anchor=quickstart` fence is unchanged.
- Generated-route checks pass for `/docs`, `/docs/quickstart`, `/docs/reference`, `/docs/fundamentals`, and both locale equivalents (`.html` files because this book does not use trailing slashes).
- Generated HTML contains the stable anchors, new fit/run/shape text, exact docs.rs feature list, and shared listing content/assertions. Each Reference main section contains exactly one link to each crate root; global navbar duplicates were excluded from that check.
- Listing tests were not rerun because `welcome.rs` is unchanged. The main session retains final tests and cleaned-build validation.
