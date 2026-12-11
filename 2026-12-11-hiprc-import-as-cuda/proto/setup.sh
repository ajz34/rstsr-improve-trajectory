#!/usr/bin/env bash
# Recreate the prototype from scratch (worktrees + shim + generated module).
#
#   proto/setup.sh        # then: proto/check.sh
#
# Worktrees are detached checkouts of the main checkouts; nothing is written
# to /home/a/rstsr_pack/hiprc or /home/a/rstsr_pack/rstsr themselves.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pack=/home/a/rstsr_pack
HIPRC_REV=14e5284      # hiprc main when the study was made
RSTSR_REV=03c3af30     # rstsr  main when the study was made

[ -d "$here/hiprc-wt" ] || git -C "$pack/hiprc" worktree add --detach "$here/hiprc-wt" "$HIPRC_REV"
[ -d "$here/rstsr-wt" ] || git -C "$pack/rstsr" worktree add --detach "$here/rstsr-wt" "$RSTSR_REV"

# rstsr: pin the lockfile of the main checkout, resolve `cudarc` to the shim,
# and apply the consumer-side port sketch
cp "$pack/rstsr/Cargo.lock" "$here/rstsr-wt/Cargo.lock"
grep -q '^\[patch.crates-io\]' "$here/rstsr-wt/Cargo.toml" || printf '\n# PROTOTYPE (import_as_cuda study): resolve `cudarc` to the hiprc shim\n[patch.crates-io]\ncudarc = { path = "../shim" }\n' >> "$here/rstsr-wt/Cargo.toml"
(cd "$here/rstsr-wt" && git apply --check "$here/rstsr-cuda-hip-port-sketch.diff" 2>/dev/null && git apply "$here/rstsr-cuda-hip-port-sketch.diff") \
    || echo "port sketch already applied (or failed)"

"$here/apply.sh"
git -C "$here/hiprc-wt" add -N src/import_as_cuda && git -C "$here/hiprc-wt" diff > "$here/hiprc-import_as_cuda-proto.diff" && git -C "$here/hiprc-wt" reset -q
echo "prototype ready"
