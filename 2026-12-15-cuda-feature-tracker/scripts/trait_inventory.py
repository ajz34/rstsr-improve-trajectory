#!/usr/bin/env python3
"""Machine-check the device-trait surface of two rstsr device crates.

Builds rustdoc JSON for `rstsr-openblas` (default features: linalg, openmp)
and `rstsr-cuda` (default features), then extracts every trait in the
`impl` list of the concrete device type and diffs the two sets. Writes:

  data/trait-impls-openblas.txt   sorted trait names
  data/trait-impls-cuda.txt       sorted trait names
  data/trait-diff.md              counts + the three-way diff

Requires nightly rustdoc (`-Z unstable-options --output-format json`) and a
machine that can build `rstsr-cuda`; without nvcc set
`CUDARC_CUDA_VERSION=12060` (or another cudarc pin) first.

Usage (from this directory):
    python3 scripts/trait_inventory.py [--repo /path/to/rstsr]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# std/auto traits that say nothing about backend parity.
STD_AUTO = {
    "Any",
    "Borrow",
    "BorrowMut",
    "CastableFrom",
    "Clone",
    "CloneToUninit",
    "Debug",
    "Default",
    "Display",
    "Forget",
    "Freeze",
    "From",
    "Into",
    "IntoEither",
    "Move",
    "Pointable",
    "Read",
    "RefUnwindSafe",
    "Send",
    "Sync",
    "ToOwned",
    "ToString",
    "TryFrom",
    "TryInto",
    "Unpin",
    "UnsafeUnpin",
    "UnwindSafe",
    "VZip",
}

# Traits that cannot exist on an accelerator for semantic reasons (host
# closures), listed so the report can separate "missing" from "impossible".
HOST_CLOSURE = {
    "OpReduceCustomAPI",
    "OpSortCustomAPI",
    "Op_MutA_API",
    "Op_MutA_NumB_API",
    "Op_MutA_RefB_API",
    "Op_MutC_NumA_RefB_API",
    "Op_MutC_RefA_NumB_API",
    "Op_MutC_RefA_RefB_API",
    "Op_MutD_RefA_RefB_RefC_API",
}


def run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, cwd=cwd, check=True)


def build_docs(repo: Path, package: str, features: str | None) -> Path:
    env = os.environ.copy()
    env["RUSTDOCFLAGS"] = "-Z unstable-options --output-format json"
    cmd = ["cargo", "doc", "-p", package, "--no-deps"]
    if features is not None:
        cmd += ["--no-default-features", "--features", features]
    print("+", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, cwd=repo, env=env, check=True)
    metadata = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    doc_dir = Path(metadata["target_directory"]) / "doc"
    json_path = doc_dir / (package.replace("-", "_") + ".json")
    if not json_path.exists():
        raise SystemExit(f"rustdoc JSON not found: {json_path}")
    return json_path


def trait_impls(json_path: Path, type_name: str) -> list[str]:
    doc = json.loads(json_path.read_text())
    index = doc["index"]
    items = [
        item
        for item in index.values()
        if item.get("name") == type_name and "struct" in item.get("inner", {})
    ]
    if len(items) != 1:
        raise SystemExit(f"expected exactly one `{type_name}`, found {len(items)}")
    out: list[str] = []
    for impl_id in items[0]["inner"]["struct"]["impls"]:
        impl = index.get(str(impl_id))
        if not impl:
            continue
        inner = impl["inner"].get("impl")
        if not inner:
            continue
        tr = inner.get("trait")
        if not tr:
            continue
        name = (tr.get("path") or tr.get("name") or "").split("::")[-1]
        if name:
            out.append(name)
    return sorted(set(out))


def write_list(path: Path, names: list[str]) -> None:
    path.write_text("\n".join(names) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("/scratch/rstsr_pack/rstsr"),
        help="rstsr workspace checkout",
    )
    parser.add_argument(
        "--openblas-features",
        default=None,
        help="build rstsr-openblas with this explicit feature set instead of defaults",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent.parent
    data = here / "data"
    data.mkdir(exist_ok=True)

    openblas_json = build_docs(args.repo, "rstsr-openblas", args.openblas_features)
    cuda_json = build_docs(args.repo, "rstsr-cuda", None)

    openblas = trait_impls(openblas_json, "DeviceOpenBLAS")
    cuda = trait_impls(cuda_json, "DeviceCuda")

    write_list(data / "trait-impls-openblas.txt", openblas)
    write_list(data / "trait-impls-cuda.txt", cuda)

    ob = set(openblas) - STD_AUTO
    cu = set(cuda) - STD_AUTO
    both = sorted(ob & cu)
    only_openblas = sorted(ob - cu)
    only_cuda = sorted(cu - ob)

    def table(names: list[str], empty: str) -> list[str]:
        if not names:
            return [empty, ""]
        lines = ["| trait | kind |", "|---|---|"]
        for name in names:
            kind = "host-closure / impossible on accelerator" if name in HOST_CLOSURE else "device/op trait"
            lines.append(f"| `{name}` | {kind} |")
        lines.append("")
        return lines

    out = [
        "# Device-trait inventory (machine-checked)",
        "",
        f"Generated by `scripts/trait_inventory.py` from rustdoc JSON.",
        "",
        f"- `rstsr-openblas` default features (`linalg`, `openmp`): "
        f"{len(openblas)} unique trait names, {len(ob)} excluding std/auto traits.",
        f"- `rstsr-cuda` default features: {len(cuda)} unique trait names, "
        f"{len(cu)} excluding std/auto traits.",
        f"- implemented by both: **{len(both)}**",
        f"- OpenBLAS-only: **{len(only_openblas)}**",
        f"- CUDA-only: **{len(only_cuda)}**",
        "",
        "`sci` is an optional OpenBLAS feature and is not in this comparison; "
        "`rstsr-openblas` was built without it.",
        "",
        "## Implemented by both",
        "",
        *table(both, "(none)"),
        "## OpenBLAS-only",
        "",
        *table(only_openblas, "(none)"),
        "## CUDA-only",
        "",
        *table(only_cuda, "(none)"),
    ]
    (data / "trait-diff.md").write_text("\n".join(out))
    print(f"wrote {data/'trait-diff.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
