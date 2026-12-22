# G2 semantic review

Reviewer: fresh GLM-5.4, high (`g2-glm-semantic`).
Status: complete on the frozen 14-file G2 draft. Read-only. The reviewer stopped
at the lead's request after bounded source/output inspection; unverified areas
are listed below.

## Verdict

No Critical or Major finding. Three Minor issues in newly authored sentences,
plus optional wording improvements. The diff remains within the 14-file G2 scope
with no runtime/API/export changes, capability matrix, duplicated contracts, or
unsupported device/runtime claims.

## Findings

### M1, Minor: docs.rs CPU coverage is too broad

`book/docs/reference/index.mdx:37` and zh-hans line 37 say the facade docs.rs
build "covers the CPU feature set". Actual metadata enables only default,
`openblas`, `linalg`, `sci`, `tblis`, and `dlpack`; other CPU BLAS backends are
absent, as are CUDA/HIP.

Evidence: `rstsr/Cargo.toml:137-141`.

Recommended EN:

> The facade build on docs.rs enables the default features plus `openblas`,
> `linalg`, `sci`, `tblis`, and `dlpack`. It leaves out the other CPU BLAS
> backends and the CUDA and HIP device crates, so it is not a map of every
> device.

Use the corresponding precise zh-hans translation.

### M2, Minor: avoid implying every backend has public device documentation

`book/docs/reference/index.mdx:21` and zh-hans line 21 say each backend documents
its own device type. This can imply documentation exists for every backend,
while the fact pack records docs.rs/rstsr-hip as unavailable. The README link
itself is valid.

Recommended EN: "Device backends are separate crates, and their device types are
defined in those crates."

Recommended ZH: `各设备后端是独立的 crate，其设备类型定义在各自的 crate 中。`

### M3, Minor: quickstart needs the actual run step

`book/docs/quickstart.mdx:11` promises a complete build/run path, but the page
does not say where to save the program or how to invoke it.

Add after the embedded listing:

EN: "Save it as `src/main.rs` in a binary crate and run it with `cargo run`."
ZH: `将其保存为二进制 crate 的 src/main.rs，然后用 cargo run 运行。` with the
path and command in backticks.

## Optional wording

- Reference line 50's "Rustdoc carries ... the exact contract of each item" is a
  defensible responsibility statement, but "Rustdoc owns the API-local lookup
  and the exact contract of each item" avoids implying all docs are complete.
  The ZH responsibility wording can remain.
- Reference line 41's "Lookup pages" can become "Reference pages" because the
  list includes explanatory pages. Coordinate with translation T3.

## Verified correct

- Quickstart prerelease dependency, default Faer CPU/no explicit device or BLAS
  feature/build.rs claim, reshape -1, `%` versus `rt::rem`, and borrowed operands
  are source-consistent.
- The listing matches the facade/README example in reshape, borrowed matmul, and
  print order; the untested alternative is removed.
- Generated output embeds the listing with markers stripped, contains all stable
  anchors, translated navbar labels, correct landing Next and homepage CTA,
  intended sidebar order, localized developer link, and no duplicate welcome
  example.
- Every new relative MDX link targets an existing doc; rustdoc guide paths match
  facade modules. No route moved, so no new redirects are correct.
- The quickstart statement that the listing is compiled/tested is true and does
  not itself claim published-alpha verification.

## Evidence limits and out-of-scope observations

The reviewer did not rerun listings or temp probes and did not inspect col_major,
faer-ext defaults, or external HTTP availability. Numeric output/assertions rely
on the main 1/1 run and scout probes. The book listing still targets released
0.10.4 with extra features; current-source/default-feature evidence is separate.

Pre-existing facade doctest differences, README wording, and the empty
/main-markdown route remain untouched and out of G2 scope.
