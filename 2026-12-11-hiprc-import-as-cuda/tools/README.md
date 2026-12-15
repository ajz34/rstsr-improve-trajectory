# Tools of the `import_as_cuda` study

All Python is stdlib-only and runs from this directory (`cd tools`). Inputs are
relative: `out/` (scan inventories and matcher outputs) and `data/`.

| step | command | output |
| --- | --- | --- |
| 1. scan cudarc and hiprc | `cd api_scan && TMPDIR=$HOME/.cache/tmp-cargo cargo build --release --offline` then `api_scan/target/release/api_scan ~/Git-Others/cudarc/src > out/cudarc.jsonl` and `… /home/a/rstsr_pack/hiprc/src > out/hiprc.jsonl` | `out/{cudarc,hiprc}.jsonl` (not committed) |
| 2. FFI tier | `python3 match_ffi.py [module] [status] [name-substring] [kind]` | `out/ffi_summary.md`, `out/ffi_diff.tsv`, `out/ffi_plan.json` |
| 3. safe/result tier | `python3 match_safe.py [pair-substring] [kind] [status]` | `out/safe_summary.md`, `out/safe_diff.tsv`, `out/safe_plan.json` |
| 4. generator | `python3 gen_compat.py [OUT_DIR]` (default: the hiprc worktree) | `<module>/sys_gen.rs`, `variant_consts.rs` |

`api_scan` reads a crate's feature model from its `Cargo.toml` and evaluates `#[cfg]`
with the feature sets recorded in `apilib.py` (`CUDARC_FEATS`, `HIPRC_FEATS`); it
also keeps cudarc's own hand-written `impl` blocks (associated constants).

`data/hipify_map.tsv` is the `cuda → hip` name map extracted from AMD's HIPIFY
(`hipify-perl`/`clang` name tables), plus the prefix rules in `match_ffi.py`.
