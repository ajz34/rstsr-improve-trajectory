#!/usr/bin/env python3
"""D9 gate: compare the loading facts of the hand-written modules at a base
commit with the generated `loader.rs` files of the working tree.

usage: compare_loaders.py [BASE]   (BASE defaults to a0a359c, the commit before B2)

Per module, old and new: the environment variables read, the candidate list
(stems of the `DLL_PREFIX`/`DLL_SUFFIX` names and absolute paths), the probe
symbols (old check fields resolved through the declarations' link names) and
the keep-all rule. Lines starting with `!=` are behaviour differences; lines
starting with `+` are additions.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.expanduser("~/rstsr_pack/rstsr-ffi")
BASE = sys.argv[1] if len(sys.argv) > 1 else "a0a359c"

# module -> source of the old candidate function (crate-level block for mkl and accelerate)
CRATES = {
    "mkl": ["blas", "cblas", "lapack", "lapacke", "service"],
    "blis": ["blis_x86_64", "flame", "lapack"],
    "aocl": ["blis", "flame", "lapack", "lapacke"],
    "kml": ["blas", "lapack", "kblas", "service"],
    "accelerate": ["blas", "cblas", "lapack", "thread_api"],
}
CRATE_LEVEL = {"mkl", "accelerate"}


def git_text(path):
    out = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:{path}"], capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else ""


def old_text(path, depth=0):
    """File content at BASE, following a git symlink (mode 120000) to its target."""
    text = git_text(path)
    if depth < 3 and len(text) < 200 and "\n" not in text.strip() and text.strip().startswith("../"):
        return old_text(os.path.normpath(os.path.join(os.path.dirname(path), text.strip())), depth + 1)
    return text


def normalize(stem):
    # the old BLIS modules interpolated `BLIS_INT_TYPE_SIZE` where the emitter has `int_type`
    return stem.replace("{BLIS_INT_TYPE_SIZE}", "{int_type}")


def facts(text):
    """(env names, candidate stems) of the candidate function in `text`."""
    env = []
    match = re.search(r"for paths in\s*\[(.*?)\]", text, re.S)
    if match:
        env = re.findall(r'"(RSTSR_DYLOAD[A-Z_]*)"', match.group(1))
    names = re.findall(r'format!\("\{DLL_PREFIX\}([^"\\]*)\{DLL_SUFFIX\}"', text)
    paths = re.findall(r'"(/[^"]*)"', text)
    return env, sorted({normalize(n) for n in names} | set(paths))


def old_facts(crate, mod):
    modrs = old_text(f"rstsr-{crate}-ffi/src/{mod}/mod.rs")
    cand_text = old_text(f"rstsr-{crate}-ffi/src/lib.rs") if crate in CRATE_LEVEL else modrs
    block = re.search(r"fn get_lib_candidates.*?\n    \}", cand_text, re.S)
    env, cands = facts(block.group(0) if block else cand_text)
    check = re.search(r"fn check_lib_loaded.*?\{\s*(.*?)\n    \}", modrs, re.S)
    fields = re.findall(r"lib\.(\w+)\.is_some\(\)", check.group(1)) if check else []
    keep_all = "break;" not in modrs
    return env, cands, fields, keep_all


def resolve(crate, mod, fields):
    """Check fields resolved through the link names of the declarations."""
    decl = old_text(f"rstsr-{crate}-ffi/src/{mod}/ffi_extern.rs")
    names = {}
    for m in re.finditer(r"((?:#\[[^\n]*\]\s*)*)pub fn (\w+)\(", decl):
        links = re.findall(r'link_name = "\\u\{1\}_([^"$]+)(\$[^"]*)?"', m.group(1))
        names[m.group(2)] = [a + (b or "") for a, b in links] or [m.group(2)]
    return ["/".join(names.get(f, [f + "?"])) for f in fields]


def new_facts(crate, mod):
    with open(os.path.join(ROOT, f"rstsr-{crate}-ffi/src/{mod}/loader.rs"), encoding="utf8") as f:
        text = f.read()
    block = re.search(r"fn candidates\(\).*?\n    \}", text, re.S).group(0)
    env, cands = facts(block)
    probe = re.search(r'const PROBE: &str = "([^"]+)"', text).group(1)
    return env, cands, [probe], "break;" not in text


differences = 0
for crate, mods in CRATES.items():
    for mod in mods:
        oenv, ocands, ofields, okeep = old_facts(crate, mod)
        oprobes = resolve(crate, mod, ofields)
        nenv, ncands, nprobes, nkeep = new_facts(crate, mod)
        notes = []
        if sorted(set(oenv)) != sorted(set(nenv)):
            notes.append(f"!= env: old {sorted(set(oenv))} new {sorted(set(nenv))}")
        if set(ocands) - set(ncands):
            notes.append(f"!= candidates dropped: {sorted(set(ocands) - set(ncands))}")
        if set(ncands) - set(ocands):
            notes.append(f"+ candidates added: {sorted(set(ncands) - set(ocands))}")
        if oprobes != nprobes:
            notes.append(f"!= probe: old {oprobes} new {nprobes}")
        if okeep != nkeep:
            notes.append(f"!= rule: old keep_all={okeep} new keep_all={nkeep}")
        differences += any(n.startswith("!=") for n in notes)
        print(f"{crate}/{mod}: env={sorted(set(nenv))} candidates={ncands} probe={nprobes} keep_all={nkeep}")
        for n in notes:
            print(f"    {n}")
print(f"\n{differences} module(s) with a behaviour difference")
