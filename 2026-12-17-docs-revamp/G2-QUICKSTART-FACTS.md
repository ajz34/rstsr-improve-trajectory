# G2 quickstart fact pack

Status: read-only scout for the authorized G2 book IA skeleton.

- RSTSR checkout: `/home/a/rstsr_pack/rstsr`, branch `261217/docs-revamp`, HEAD
  `ed90ff85` (after the accepted six-file G3c package was committed). Clean
  before and after this scout.
- Scope: one complete tested quickstart for installation -> first result ->
  next concept, English and zh-hans. No G4/G6 work. No edits, commits, fetches,
  rebases, historical implementation commits, or archived `261216/docs-revamp`
  inspection.
- Paths below are repository-relative (`rstsr/...`,
  `rstsr-improve-trajectory/...`) unless noted.
- Evidence distinction: source inspection is separated from the limited probes
  actually run. No `npm run build`, no full listing suite, and no
  `0.11.0-alpha.1` release-facade test were run by this scout.

## 1. Minimal dependency, prelude, and device requirement

- Recommended user dependency (matches the installation page):

  ```toml
  rstsr = { version = "0.11.0-alpha.1" }
  ```

  and prelude import:

  ```rust
  use rstsr::prelude::*;
  ```

  Functions are then called through `rt::…`. Source:
  `book/docs/fundamentals/00-installation.mdx:12-27`.
- The alpha version must be written in full: Cargo resolves a pre-release only
  when the requirement names one explicitly. The installation page already says
  this (`book/docs/fundamentals/00-installation.mdx:19`).
- **No explicit device or BLAS feature is needed for the quickstart.**
  `rstsr` default features are `std`, `backtrace`, `rstsr-core/default`,
  `faer`, `faer_as_default`, plus conditional optional-device forwarding
  (`rstsr/rstsr/Cargo.toml:38-46`). `rstsr-core/default` is `row_major`,
  `aligned_alloc`, `faer`, `faer_as_default`
  (`rstsr/rstsr-core/Cargo.toml:36-42`). With `faer_as_default`,
  `DeviceCpu = DeviceFaer`; otherwise it is `DeviceCpuSerial`
  (`rstsr/rstsr-core/src/lib.rs:45-49`).
- The quickstart uses only core operations (`asarray`, `arange`, `reshape`,
  `%`, `Display`, `layout`), not `rt::linalg`; `linalg` is not a default
  feature of `rstsr`.
- The installation page states that default backends are pure Rust and need no
  `build.rs`; OpenBLAS matters only when its feature is enabled
  (`book/docs/fundamentals/00-installation.mdx:147-149`).
- **The existing example is valid through `rstsr::prelude`.** A current-source
  probe with only `rstsr = { path = "…/rstsr" }` (default features) compiled and
  passed. `rstsr/rstsr/src/lib.rs:67-101` also exercises the same example
  through `crate::prelude`. The facade prelude exports `rt`, structs, traits,
  and macros (`rstsr/rstsr/src/prelude.rs:167-170,228-260`).
- **Uncertainty:** `rstsr` `0.11.0-alpha.1` is recorded as published in
  `rstsr-improve-trajectory/2026-12-17-docs-revamp/G1-BASELINE.md:124-131` and
  in the installation text, but the `rstsr` facade crate is not in the local
  Cargo cache and no network fetch was performed. This scout did **not** verify
  the published alpha facade; the current-source probe is HEAD evidence, not
  release evidence.

## 2. Exact tested quickstart and current discrepancies

### 2.1 Current differences

The welcome page uses `rstsr::prelude`, `b.reshape((-1, 4, 3))`, `&b % &a`,
and result-then-layout printing (`book/docs/fundamentals/index.mdx:21-54`).
The related listing differs:

| Aspect | Book welcome page | `welcome.rs` | Consequence |
| --- | --- | --- | --- |
| Import | `rstsr::prelude::*` | `rstsr_core::prelude::*` (`book/listings/features-default/tests/welcome.rs:1`) | Listing does not test the documented facade dependency. |
| Reshape | `b.reshape((-1, 4, 3))` (inferred axis, returns `TensorCow`) | `rt::arange(24.).into_shape([2, 4, 3])` (explicit shape, owned `Tensor`) | Both produce the same tensor, but ownership/API differ (`rstsr/rstsr-core/src/tensor/manipulation/reshape.rs:1247-1250,857-873`). |
| Matmul | `&b % &a` (borrows) | `b % a` (consumes both) | Identical output; `Rem` implements all four owned/ref combinations (`rstsr/rstsr-core/src/tensor/linalg/matmul.rs:465-493`). |
| Print order | result, then layout | layout, then result | Output blocks are identical individually. |
| Syntax | inline fragment; missing `;` after `println!` (`book/docs/fundamentals/index.mdx:37`) | test function, no assertions | Needs complete `main`/semicolons and checks. |
| Output | matches actual output | matches actual output | No numeric or formatting discrepancy. |

`rstsr/rstsr/src/lib.rs:67-101` currently uses `reshape((-1, 4, 3))` and
`b % a`, and prints layout then result. Both `&b % &a` and `b % a` are valid
and produce identical results; the docs/README spelling (`&b % &a`) is the
recommended one because it is already public and keeps operands usable.

### 2.2 Recommended listing recommendation

File: `rstsr/book/listings/features-default/tests/welcome.rs`.

Use a complete `fn main()` inside the anchor, with the documented code and
short checked assertions; a `#[test]` wrapper calls `main()` so `cargo test`
executes it. A `fn main` in a Cargo integration-test target is compiled as a
normal function and can be called by a test; this pattern was verified in the
RSTSR probes and in a trivial `cargo test` harness check.

```rust
// ANCHOR: quickstart
use rstsr::prelude::*;

fn main() {
    // 3x2 matrix with c-contiguous memory layout
    let a = rt::asarray((vec![6., 2., 7., 4., 8., 5.], [3, 2].c()));

    // 2x4x3 matrix by arange and reshaping
    let b = rt::arange(24.);
    let b = b.reshape((-1, 4, 3));

    // broadcasted matrix multiplication
    let c = &b % &a;

    // print the result
    println!("{:6.1}", c);
    // output:
    // [[[   23.0   14.0]
    //   [   86.0   47.0]
    //   [  149.0   80.0]
    //   [  212.0  113.0]]
    //
    //  [[  275.0  146.0]
    //   [  338.0  179.0]
    //   [  401.0  212.0]
    //   [  464.0  245.0]]]

    // print layout of the result
    println!("{:?}", c.layout());
    // output:
    // 3-Dim (dyn), contiguous: Cc
    // shape: [2, 4, 2], stride: [8, 2, 1], offset: 0

    // check the result
    assert_eq!(c.shape(), &[2, 4, 2]);
    assert_eq!(c[[0, 0, 0]], 23.0);
    assert_eq!(c[[1, 3, 1]], 245.0);
}
// ANCHOR_END: quickstart

#[test]
fn welcome() {
    main();
}
```

Notes:

- Keep the docs code and update the listing, not the reverse: this snippet
  matches both root/crate READMEs and `rstsr/rstsr/src/lib.rs`; changing to
  `b % a`/`into_shape([2,4,3])` would require rewriting those too.
- If the quickstart must be smaller, omit the layout block (deferring
  layout/order to G6); the rest is unchanged and tested.
- The commented `into_shape((-1, 4, 3))` alternative in the current page is not
  covered by the existing listing. It passed in a current-HEAD probe but was
  not in the 0.10.4 probe. Prefer dropping that comment from the quickstart so
  there is one supported example.
- Code comments, code, output comments, and assertions stay in English in both
  locales; the listing is shared.

### 2.3 Real output

Verified identically on current HEAD with default features, released 0.10.4
with default features, and the prebuilt book `welcome` binary (built against
`rstsr-core 0.10.4`):

```text
[[[   23.0   14.0]
  [   86.0   47.0]
  [  149.0   80.0]
  [  212.0  113.0]]

 [[  275.0  146.0]
  [  338.0  179.0]
  [  401.0  212.0]
  [  464.0  245.0]]]
3-Dim (dyn), contiguous: Cc
shape: [2, 4, 2], stride: [8, 2, 1], offset: 0
```

Formatting comes from tensor `Display`
(`rstsr/rstsr-core/src/format/format_tensor.rs:16-25`) and layout `Debug`
(`rstsr/rstsr-common/src/format_layout.rs:35-44`).

### 2.4 Assertion requirements

Minimum recommended assertions (shown in the listing above):

```rust
assert_eq!(c.shape(), &[2, 4, 2]);
assert_eq!(c[[0, 0, 0]], 23.0);
assert_eq!(c[[1, 3, 1]], 245.0);
```

Optional exact-output and exact-layout assertions, verified in both RSTSR
probes; put them in `main` if exact output regression checking is required
(otherwise the short assertions above are sufficient):

```rust
assert_eq!(
    format!("{:6.1}", c),
    "[[[   23.0   14.0]\n  [   86.0   47.0]\n  [  149.0   80.0]\n  [  212.0  113.0]]\n\n [[  275.0  146.0]\n  [  338.0  179.0]\n  [  401.0  212.0]\n  [  464.0  245.0]]]"
);
assert_eq!(
    format!("{:?}", c.layout()),
    "3-Dim (dyn), contiguous: Cc\nshape: [2, 4, 2], stride: [8, 2, 1], offset: 0"
);
```

## 3. Listing file, anchors, commands, and evidence target

### 3.1 File and anchors

- File: `rstsr/book/listings/features-default/tests/welcome.rs` (reuse the
  existing file; no second quickstart example).
- Add `// ANCHOR: quickstart` / `// ANCHOR_END: quickstart` around the complete
  program; keep `#[test] fn welcome() { main(); }` outside the anchor.
- Embed in both MDX locales with:

  ````mdx
  ```rust file=welcome anchor=quickstart
  ```
  ````

- `file=welcome` uses the plugin's unique-stem lookup under `rstsr/book/listings`
  (`rstsr/book/src/remark-code-snippets-anchor.js:204-217`); only one
  `welcome.rs` exists. Anchor markers must end the line exactly with
  `ANCHOR: quickstart` and `ANCHOR_END: quickstart`
  (`rstsr/book/src/remark-code-snippets-anchor.js:258-291`). The plugin is
  configured with `listingsDir: 'listings'`
  (`rstsr/book/docusaurus.config.js:92`).
- Keep the test name `welcome` for simple targeting.

### 3.2 Commands

Targeted book listing (released target, current book configuration):

```bash
cd book
RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 \
  cargo test -p features-default --test welcome -- welcome --exact --nocapture --test-threads=1
```

Full book listings:

```bash
cd book
RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 cargo test -- --test-threads=1
```

CI-equivalent environment: `.github/workflows/book-listings.yml:15-34` sets
`RUSTUP_TOOLCHAIN=stable`, `RSTSR_DEV=1`, installs `libopenblas-openmp-dev`, and
runs plain `cargo test` in `book/`; local prior validation used
`RUST_BACKTRACE=1 RUSTUP_TOOLCHAIN=stable RSTSR_DEV=1 cargo test --
--test-threads=1` (`rstsr-improve-trajectory/2026-12-17-docs-revamp/README.md:655-659`).

Bilingual documentation build:

```bash
cd book
npm run build
```

Docusaurus builds all configured locales (`en`, `zh-hans`) by default
(`book/node_modules/@docusaurus/core/lib/commands/build/build.js`,
`getLocalesToBuild`); the build must have no warnings or broken links.

### 3.3 Target distinction: current source vs released versions

- The book is a separate Cargo workspace; `book/Cargo.toml:13-17` uses crates.io
  requirements (`rstsr = { version = ">=0.7.9", features = ["linalg", "faer",
  "openblas"] }`) with **no path dependency**. `book/readme.md:5,14` says the
  listings compile against released crates.
- The untracked `book/Cargo.lock` currently resolves **0.10.4**; `>=0.7.9`
  excludes the `0.11.0-alpha.1` pre-release. Therefore `cd book && cargo test`
  is released-0.10.4 evidence, not current-HEAD or `0.11.0-alpha.1` evidence.
- `features-default` also has `rstsr-openblas`, `rstsr-linalg-traits`,
  `rstsr-blas-traits`, etc. (`book/listings/features-default/Cargo.toml:6-17`),
  and the book workspace enables `linalg`/`faer`/`openblas` for `rstsr`. Its
  passing does **not** by itself prove the minimal default-feature dependency or
  the absence of a BLAS link requirement; it requires the book's OpenBLAS
  environment (`RSTSR_DEV=1`).
- The listings target decision (current `main` vs latest release) is explicitly
  deferred to before G2 (`rstsr-improve-trajectory/2026-12-17-docs-revamp/CHARTER.md:264`;
  `ROADMAP.md:118-143`). If the lead changes `book/Cargo.toml` to
  `0.11.0-alpha.1` or a path target, update `book/readme.md` truthfully and
  expect that release/current-source verification separately; do not claim the
  existing listing run covers that target.
- **Evidence actually run by this scout:**
  - Current source, default features only, temp crate
    `rstsr = { path = "/home/a/rstsr_pack/rstsr/rstsr" }`, `tests/quickstart.rs`
    containing the recommended code plus exact-output/layout assertions:

    ```bash
    RUSTUP_TOOLCHAIN=nightly CARGO_TARGET_DIR=/home/a/rstsr_pack/rstsr/target \
      cargo test --offline --test quickstart -- --nocapture --test-threads=1
    ```

    Result: 1 passed; exact output and all assertions passed.
  - Released 0.10.4, default features only, temp crate
    `rstsr = "=0.10.4"`, same test:

    ```bash
    RUSTUP_TOOLCHAIN=stable CARGO_TARGET_DIR=/home/a/rstsr_pack/rstsr/book/target \
      cargo test --offline --test quickstart -- --nocapture --test-threads=1
    ```

    Result: 1 passed; same output and assertions.
  - A trivial Cargo integration-test probe confirmed a `fn main` can coexist
    with `#[test]` and be called by it (1 passed).
  - Prebuilt book `welcome` binary (book target, built 2026-12-17 23:11, linked
    to `rstsr-core-0.10.4`) ran with `--nocapture` and printed the exact output
    above.
  - The lead independently confirmed the existing `welcome` listing passes in
    `book/` with stable release dependencies (0.10.4), 1 test passed.
- The probe temp directories were removed; no tracked RSTSR files were changed.
  Build artifacts were written only under existing target directories.

## 4. Valid routes and links today

Current built routes (from `rstsr/book/build`):

| Purpose | Source file | EN route | ZH route |
| --- | --- | --- | --- |
| Installation | `book/docs/fundamentals/00-installation.mdx` | `/docs/fundamentals/installation` | `/zh-hans/docs/fundamentals/installation` |
| First result (current welcome/index) | `book/docs/fundamentals/index.mdx` | `/docs/fundamentals` | `/zh-hans/docs/fundamentals` |
| Next concept (recommended) | `book/docs/fundamentals/01-tensor_creation.mdx` | `/docs/fundamentals/tensor_creation` | `/zh-hans/docs/fundamentals/tensor_creation` |
| Alternative next (ownership) | `book/docs/fundamentals/02-structure_and_ownership.mdx` | `/docs/fundamentals/structure_and_ownership` | `/zh-hans/docs/fundamentals/structure_and_ownership` |
| Order explanation | `book/docs/order-issue.mdx` | `/docs/order-issue` | `/zh-hans/docs/order-issue` |
| NumPy cheatsheet | `book/docs/numpy-cheatsheet.mdx` | `/docs/numpy-cheatsheet` | `/zh-hans/docs/numpy-cheatsheet` |

- **`/docs` does not exist in the current build.** `/docs/fundamentals` is the
  current user-doc landing/welcome; G2 is to add `/docs`. Do not link `/docs`
  until that page exists.
- The installation page already links to `index.mdx` in both locales
  (`book/docs/fundamentals/00-installation.mdx:27`; ZH counterpart line 26).
  If the quickstart stays on `fundamentals/index.mdx`, that link remains valid.
  If G2 moves the quickstart to a new route, update both installation pages and
  the landing, and add redirects only if needed; do not maintain two copies of
  the snippet.
- Use doc-relative MDX links (`00-installation.mdx`, `01-tensor_creation.mdx`)
  in both locales so locale routing resolves automatically; the current
  installation links already work this way.
- The current welcome page has `DocCardList` but no explicit forward link to a
  next concept; add a direct link to the chosen next concept for the G2 gate
  ("installation -> first result -> next concept").

## 5. Essential vs deferred explanations

Essential in the quickstart:

- `%` is **matrix multiplication**, not remainder (`rt::rem` is remainder).
  Without this note the first result is confusing.
- The dependency shown uses default features; the example runs on the default
  CPU device, so no explicit device or BLAS feature and no `build.rs` are
  needed.
- `&b % &a` **borrows** the operands so they remain usable; a single sentence
  is enough. Full ownership/Cow rules are deferred.
- `reshape((-1, 4, 3))` infers the missing axis (2 here).
- The displayed `Cc` layout and matmul axis semantics are for default features
  (row-major). `col_major` reverses matmul axes and layout
  (`rstsr/rstsr-common/src/layout/matmul.rs:1-22,459-465`); do not claim the
  example works unchanged under `col_major`. `.c()` pins the input layout but
  does not make matmul order-independent.

Deferred to G6/other pages:

- Full ownership, borrowing, `TensorCow`/copy-on-write semantics,
  `reshape` vs `into_shape` details.
- Row/column order semantics, non-default feature behavior, `.c()`/`.f()`
  details beyond the minimal note.
- Device selection/transfers, GPU or BLAS backend setup, performance claims.
- Advanced indexing, linalg, and other task paths.

## 6. English / zh-hans parity and minimal edits

Minimal files for the current-page path (3 files):

1. `rstsr/book/listings/features-default/tests/welcome.rs`
2. `rstsr/book/docs/fundamentals/index.mdx`
3. `rstsr/book/i18n/zh-hans/docusaurus-plugin-content-docs/current/fundamentals/index.mdx`

If G2 instead introduces a new quickstart/start-here page, add the EN and ZH
pages and update installation/landing links; do not duplicate the quickstart
snippet across pages.

Parity requirements:

- One-to-one translation file (`rstsr/book/dev/doc-guide.mdx:166-168`).
- Identical `file=`/`anchor=` code fence in both locales; because the listing is
  shared, code, English comments, output comments, and assertions are
  identical.
- Corresponding headings in the same order and same relative link targets.
- Matching frontmatter (`sidebar_label`, `rstsr_meta` date/version) truthfully
  updated in both locales.
- Code/output not translated; difficult terms may stay English in ZH.
- `npm run build` must be warning-free for both locales.
- No `current.json` change when reusing the existing index page (the ZH sidebar
  label already exists). Config/redirect edits only if a new route/redirect is
  introduced.

Root and crate READMEs already contain the same code; keeping the page code
unchanged avoids README drift.

## 7. Non-goals and claims to avoid

- No G4/G6 work; no full ownership/order/device exposition; no new
  device/feature test matrix; no linalg/indexing expansion; no broad API review.
- Do not claim the book listing tests `0.11.0-alpha.1`, current HEAD, or the
  minimal default-feature dependency. It currently targets released 0.10.4
  with `linalg`/`faer`/`openblas`. Only the temp probes cover
  default-feature-only behavior, and only the current-source probe covers HEAD.
- Do not claim release verification of `0.11.0-alpha.1`; its facade crate was
  not tested or fetched. Publication is recorded in G1 baseline/docs but was
  not re-verified here.
- Do not claim `col_major`, `default-features = false`, `no_std`, other
  devices, or all feature combinations behave identically; not tested. The
  example assumes default row-major features.
- Do not claim an exact-output assertion exists in the listing unless added;
  the short shape/value assertions are the recommended minimum, and exact
  output/layout assertions were verified in the probes.
- Do not keep the commented `into_shape((-1, 4, 3))` alternative as a second
  example unless it is also tested in the adopted listing target.
- Do not claim `npm run build` or the full listing suite was run by this scout.
- No historical commits or the archived `261216/docs-revamp` branch were
  inspected.

## 8. Evidence ledger

| Item | Kind | Detail |
| --- | --- | --- |
| Default features need no explicit device/BLAS | Source + probe | `rstsr/rstsr/Cargo.toml:38-46`, `rstsr/rstsr-core/Cargo.toml:36-42`; default-feature probes passed. |
| Existing example valid through `rstsr::prelude` | Source + probe | `rstsr/rstsr/src/lib.rs:67-101`; current-source temp-crate probe passed. |
| `&b % &a`, `b % a`, reshape/into_shape | Source + probe | `matmul.rs:465-493`, `reshape.rs:1247-1250,857-873`; both probes passed. |
| Exact output/layout | Source + probe + prebuilt binary | `format_tensor.rs:16-25`, `format_layout.rs:35-44`; probes and book binary printed exact strings. |
| Book listing target = released 0.10.4, not HEAD/alpha | Source | `book/Cargo.toml:11-17`, `book/readme.md:5,14`, untracked `book/Cargo.lock`, `G1-BASELINE.md:124-131`, `CHARTER.md:264`. |
| `features-default` adds openblas/linalg | Source | `book/Cargo.toml:13-17`, `book/listings/features-default/Cargo.toml:6-17`. |
| Routes and snippet mechanism | Source/build output | `book/build`, `book/src/remark-code-snippets-anchor.js:204-217,258-291`, `docusaurus.config.js:92`. |
| Bilingual build covers both locales | Source | `book/node_modules/@docusaurus/core/lib/commands/build/build.js`. |
| `0.11.0-alpha.1` release facade | Not run | Not in local cache; no fetch; G1 baseline records publication only. |
