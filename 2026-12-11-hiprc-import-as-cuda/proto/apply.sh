#!/usr/bin/env bash
# Rebuild the prototype in the hiprc worktree from the template + generator.
#
#   proto/apply.sh            # copy template, generate sys_gen.rs, patch lib.rs
#
# Assumes the detached worktrees exist (see README): proto/hiprc-wt (hiprc),
# proto/rstsr-wt (rstsr), and the shim crate proto/shim.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
task="$(cd "$here/.." && pwd)"
wt="$here/hiprc-wt"
dst="$wt/src/import_as_cuda"
tmpl="$task/proto-template/src/import_as_cuda"

[ -d "$wt/src/hip" ] || { echo "hiprc worktree missing at $wt" >&2; exit 1; }

mkdir -p "$dst"
cp -r "$tmpl/." "$dst/"
# the generator writes <module>/sys_gen.rs for every cudarc sys module it knows
(cd "$task/tools" && python3 gen_compat.py "$dst" >/dev/null)

# every generated module gets a `mod.rs` + `sys.rs` unless the template has them
for gen in "$dst"/*/sys_gen.rs; do
    dir="$(dirname "$gen")"
    name="$(basename "$dir")"
    [ -f "$dir/mod.rs" ] || printf '//! `cudarc::%s`: `sys` aliases only (the prototype mirrors no higher tier).\npub mod sys;\n' "$name" > "$dir/mod.rs"
    [ -f "$dir/sys.rs" ] || printf '//! CUDA-named `sys` aliases, generated.\n#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]\ninclude!("sys_gen.rs");\n' > "$dir/sys.rs"
done

# declare the module in the worktree's lib.rs (never in the main checkout)
grep -q '^pub mod import_as_cuda;' "$wt/src/lib.rs" ||
    printf '\n/// CUDA-named aliases of the HIP bindings (cudarc-compatible surface).\npub mod import_as_cuda;\n' >> "$wt/src/lib.rs"

echo "template applied: $(find "$dst" -type f | wc -l) files under $dst"
