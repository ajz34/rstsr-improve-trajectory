"""API-surface gate: old `ffi_base.rs`/`ffi_extern.rs` at BASE (default a0a359c)
vs the generated `ffi_content.rs` of the working tree, per module: function
names, data globals (-> accessors, with mutability), non-function items.
Symlinked old files are resolved.
"""
import re, subprocess, os, sys
ROOT = os.path.expanduser("~/rstsr_pack/rstsr-ffi")
BASE = "a0a359c"
def old(path):
    out = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:{path}"], capture_output=True, text=True)
    if out.returncode != 0:
        return None
    t = out.stdout
    if len(t) < 200 and "\n" not in t.strip() and t.strip().startswith("../"):
        return old(os.path.normpath(os.path.join(os.path.dirname(path), t.strip())))
    return t
ITEM = re.compile(r"^(pub(?:\([^)]*\))? )?(struct|enum|union|type|const|use|mod|fn|static)\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
def items(text, indented=False):
    res = {}
    if text is None:
        return res
    for m in ITEM.finditer(text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        ind = text[line_start:m.start()]
        if (not indented) and ind.strip():
            continue
        kind, name = m.group(2), m.group(3)
        res.setdefault((kind, name), 0)
        res[(kind, name)] += 1
    return res
def fns(text, pat):
    return set(re.findall(pat, text or "", re.M))
crates = {"mkl": ["blas", "cblas", "lapack", "lapacke", "service"],
          "blis": ["blis_x86_64", "flame", "lapack"],
          "aocl": ["blis", "flame", "lapack", "lapacke"],
          "kml": ["blas", "lapack", "kblas", "service"],
          "accelerate": ["blas", "cblas", "lapack", "thread_api"]}
for crate, mods in crates.items():
    for mod in mods:
        d = f"rstsr-{crate}-ffi/src/{mod}"
        ob, oe = old(f"{d}/ffi_base.rs"), old(f"{d}/ffi_extern.rs")
        new = open(os.path.join(ROOT, d, "ffi_content.rs"), encoding="utf8").read()
        # old non-function items: base (top-level) + extern block statics are handled separately
        oi = items(ob)
        ni = items(new)
        # in new file, nested extern declarations are indented -> excluded; adapters/accessors are top-level fn
        ofn = fns(oe, r"^\s*pub fn ([A-Za-z_][A-Za-z0-9_]*)")
        nfn = fns(new, r"^pub unsafe fn ([A-Za-z_][A-Za-z0-9_]*)\(")
        ostat = fns(oe, r"^\s*pub(?:\([^)]*\))? static (?:mut )?([A-Za-z_][A-Za-z0-9_]*)")
        # new accessors: functions with empty parameter list returning pointer
        nacc = set(re.findall(r"^pub unsafe fn ([A-Za-z_][A-Za-z0-9_]*)\(\) -> \*(?:mut|const) ", new, re.M))
        kinds = ("struct", "enum", "union", "type", "const", "use", "mod")
        o_k = {k for k in oi if k[0] in kinds}
        n_k = {k for k in ni if k[0] in kinds}
        print(f"== {crate}/{mod}: old fns={len(ofn)} statics={len(ostat)} | new wrappers={len(nfn)} accessors={len(nacc)} | non-fn items old={len(o_k)} new={len(n_k)}")
        miss_fn = sorted(ofn - nfn - ostat)
        extra_fn = sorted(nfn - ofn - ostat)
        if miss_fn: print("   functions missing in new:", miss_fn[:12], "..." if len(miss_fn) > 12 else "")
        if extra_fn: print("   wrappers not in old:", extra_fn[:12])
        if ostat != nacc and (ostat or nacc): print("   statics != accessors:", sorted(ostat ^ nacc)[:12])
        lost = sorted(o_k - n_k); added = sorted(n_k - o_k)
        if lost: print("   non-fn items lost:", lost[:15], "..." if len(lost) > 15 else "")
        if added: print("   non-fn items added:", added[:15])
