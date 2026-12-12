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
HIPRC_REV=${HIPRC_REV:-6563bde}   # hiprc main when the plan was written (0.1.1 + PRs #3, #4)
RSTSR_REV=03c3af30     # rstsr  main when the study was made

[ -d "$here/hiprc-wt" ] || git -C "$pack/hiprc" worktree add --detach "$here/hiprc-wt" "$HIPRC_REV"
[ -d "$here/rstsr-wt" ] || git -C "$pack/rstsr" worktree add --detach "$here/rstsr-wt" "$RSTSR_REV"

# rstsr: pin the lockfile of the main checkout, then apply the consumer-side
# port sketch (it also adds the `[patch.crates-io]` entry resolving `cudarc` to
# the shim)
cp "$pack/rstsr/Cargo.lock" "$here/rstsr-wt/Cargo.lock"
(cd "$here/rstsr-wt" && git apply --check "$here/rstsr-cuda-hip-port-sketch.diff" 2>/dev/null \
    && git apply "$here/rstsr-cuda-hip-port-sketch.diff") \
    || echo "note: port sketch not applied (already applied, or it no longer fits this revision)"
grep -q 'cudarc = { path = "../shim" }' "$here/rstsr-wt/Cargo.toml" \
    || printf '\n[patch.crates-io]\ncudarc = { path = "../shim" }\n' >> "$here/rstsr-wt/Cargo.toml"

"$here/apply.sh"
git -C "$here/hiprc-wt" add -N src/import_as_cuda && git -C "$here/hiprc-wt" diff > "$here/hiprc-import_as_cuda-proto.diff" && git -C "$here/hiprc-wt" reset -q
echo "prototype ready"
