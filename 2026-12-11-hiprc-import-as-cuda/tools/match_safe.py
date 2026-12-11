#!/usr/bin/env python3
"""Safe / result tier comparison of cudarc against hiprc.

Item-level (types, traits, free functions, inherent methods, trait impls),
signatures compared after renaming: `Cuda*` -> `Hip*` with an explicit
exception table, and FFI (`sys`) types through the same name map as
`match_ffi.py`. Argument names are ignored (they are not part of call sites).

Outputs: out/safe_summary.md, out/safe_diff.tsv, out/safe_plan.json
"""
import collections
import json
import os
import re
import sys

import apilib
import match_ffi as mf

cu, hi = mf.cu, mf.hi
HERE = os.path.dirname(os.path.abspath(__file__))
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PRIMS = mf.PRIMS | {"c_void", "c_int", "c_uint", "c_char", "c_long", "c_ulong", "c_longlong", "c_ulonglong"}
KEYWORDS = mf.KEYWORDS | {"for", "dyn", "impl", "where", "unsafe", "extern", "true", "false"}

# cudarc (module prefixes) -> hiprc (module prefixes); both include `safe*`
# and `result*` sub-trees, never `sys`.
PAIRS = [
    (("driver", "runtime", ""), ("hip", ""), {"driver": 0}),
    (("cublas",), ("hipblas",), {}),
    (("cublaslt",), ("hipblaslt",), {}),
    (("cusolver",), ("hipsolver",), {}),
    (("cusparse",), ("hipsparse",), {}),
    (("curand",), ("hiprand",), {}),
    (("cufft",), ("hipfft",), {}),
    (("cutensor",), ("hiptensor",), {}),
    (("nvrtc",), ("hiprtc",), {}),
    (("nccl",), ("rccl",), {}),
    (("nvtx",), ("roctx",), {}),
    (("cufile",), ("hipfile",), {}),
    (("cudnn",), ("miopen",), {}),
    (("types",), ("types",), {}),
]

SAFE_OVERRIDE = {
    "DriverError": "HipError",
    "RuntimeError": "HipError",
    "CudaTypeName": "HipTypeName",
    "DeviceRepr": "DeviceRepr",
    "Ptx": "CodeObject",
    "CublasError": "HipblasError",
    "CublasLtError": "HipblasLtError",
    "CurandError": "HiprandError",
    "NvrtcError": "HiprtcError",
    "CudaRng": "HipRng",
    "CufftError": "HipfftError",
    "NcclError": "NcclError",
    "NvtxError": "NvtxError",
    "CuTensor": "HipTensor",
    "CudnnError": "MiopenError",
    "CufileError": "HipfileError",
    "CusolverError": "HipsolverError",
    "CusparseError": "HipsparseError",
}
SAFE_PREFIX = [("CublasLt", "HipblasLt"), ("Cublas", "Hipblas"), ("Cuda", "Hip"), ("Curand", "Hiprand"),
               ("Nvrtc", "Hiprtc"), ("Cufft", "Hipfft"), ("Cufile", "Hipfile"), ("Cudnn", "Miopen"),
               ("Cusolver", "Hipsolver"), ("Cusparse", "Hipsparse"), ("CuTensor", "HipTensor")]


def safe_rename(tok):
    if tok in SAFE_OVERRIDE:
        return SAFE_OVERRIDE[tok]
    for a, b in SAFE_PREFIX:
        if tok.startswith(a):
            return b + tok[len(a):]
    if tok in mf.CU_TYNAMES or (tok.startswith(("CU", "cu", "cuda", "cublas", "nccl", "nvrtc", "cutensor", "cufft", "curand", "cusolver", "cusparse", "cudnn"))):
        return mf.counterpart(tok, mf.ALL_DOMAINS, None)[0]
    return tok


def expand(text):
    """`HipResult<T>` -> `Result<T, HipError>`; crate-qualified ctypes -> bare;
    `result::X` -> `X` (cudarc qualifies sibling-module types, hiprc does not)."""
    text = text.replace("std::ffi::", "").replace("core::ffi::", "").replace("std::os::raw::", "")
    text = text.replace("result::", "")
    while "HipResult<" in text:
        i = text.index("HipResult<")
        d, j = 0, i + len("HipResult")
        while j < len(text):
            if text[j] == "<":
                d += 1
            elif text[j] == ">":
                d -= 1
                if d == 0:
                    break
            j += 1
        text = text[:i] + "Result<" + text[i + len("HipResult") + 1:j] + ", HipError>" + text[j + 1:]
    return text


CT_PRIM = {"c_int": "i32", "c_uint": "u32", "c_char": "i8", "c_schar": "i8", "c_uchar": "u8",
           "c_short": "i16", "c_ushort": "u16", "c_long": "i64", "c_ulong": "u64",
           "c_longlong": "i64", "c_ulonglong": "u64", "c_float": "f32", "c_double": "f64"}


def canon(toks):
    out = []
    for t in toks:
        t = CT_PRIM.get(t, t)
        if IDENT.match(t) and t not in PRIMS and t not in KEYWORDS:
            t = safe_rename(t)
        out.append(mf.lifetime_norm(t))
    return out


def mod_family(mod):
    return mod.split("::")[0]


def pick(api, prefixes, excl_sys=True):
    """module -> records declared there, for the module families given."""
    out = collections.defaultdict(list)
    for m, rs in api.by_mod.items():
        fam = m.split("::")[0]
        if fam in prefixes and "tests" not in m and not (excl_sys and "::sys" in m):
            out[m] = rs
    return out


def surface(api, prefixes):
    """Flattened public surface of a module family.

    -> {
      "types":   name -> record (struct/enum/union/type alias/trait),
      "fns":     name -> record (free functions, all modules of the family),
      "methods": type name -> {method -> sig},
      "impls":   (trait, self_ty, generics) -> record,
      "traits":  trait name -> {item -> sig},
      "globs":   module -> [glob targets]
    }
    """
    mods = pick(api, prefixes)
    s = {"types": {}, "fns": {}, "methods": collections.defaultdict(dict), "impls": {},
         "traits": collections.defaultdict(dict), "modules": sorted(mods)}
    for m, rs in mods.items():
        for r in rs:
            k = r["kind"]
            if k == "use":
                continue
            if k in ("struct", "enum", "union", "type", "trait"):
                s["types"].setdefault(api.name_of(r), r)
            elif k == "fn":
                s["fns"].setdefault(api.name_of(r), r)
            elif k == "impl":
                tr = r.get("trait_ty") or ""
                s["impls"][(tr, r["self_ty"], r.get("sig") or "")] = r
                if not tr:
                    for it in r.get("items", []):
                        if it["vis"] == "pub" and it["kind"] in ("fn", "const"):
                            s["methods"][r["self_ty"]].setdefault(it["path"].rsplit("::", 1)[-1], it["sig"])
                else:
                    for it in r.get("items", []):
                        if it["vis"] == "pub" and it["kind"] in ("fn", "const") and ":" not in tr:
                            s["methods"][r["self_ty"]].setdefault(it["path"].rsplit("::", 1)[-1], it["sig"])
            elif k == "trait":
                for it in r.get("items", []):
                    s["traits"][api.name_of(r)].setdefault(it["path"].rsplit("::", 1)[-1], it["sig"])
    return s


def split_sig(sig0):
    """Token-based: `unsafe fn name<G>(a: T) -> R where W` ->
    (flags, generics-toks, [param type-toks], ret-toks, where-toks)."""
    tk = mf.tokens(expand(sig0))
    k = tk.index("fn")
    flags = " ".join(x for x in tk[:k] if x in ("unsafe", "const", "async", "extern"))
    i = k + 2  # skip `fn name`
    gen, d = [], 0
    while i < len(tk) and not (tk[i] == "(" and d == 0):
        if tk[i] in "<[(":
            d += 1
        elif tk[i] in ">)]":
            d -= 1
        gen.append(tk[i])
        i += 1
    i += 1
    params, cur, d = [], [], 0
    while i < len(tk) and not (tk[i] == ")" and d == 0):
        t = tk[i]
        if t in "<[(":
            d += 1
        elif t in ">)]":
            d -= 1
        if t == "," and d == 0:
            params.append(cur)
            cur = []
        else:
            cur.append(t)
        i += 1
    rest = tk[i + 1:]
    if rest and rest[0] == "->":
        w = rest.index("where") if "where" in rest else len(rest)
        ret, where = rest[1:w], rest[w + 1:]
    else:
        ret = []
        where = rest[1:] if rest and rest[0] == "where" else rest
    ptypes = []
    for prm in params:
        d, k2 = 0, None
        for n, t in enumerate(prm):
            if t in "<[(":
                d += 1
            elif t in ">)]":
                d -= 1
            elif t == ":" and d == 0:
                k2 = n
                break
        ptypes.append(prm if k2 is None else prm[k2 + 1:])
    return flags, gen, ptypes, ret, where


def norm_sig(sig, self_ty=None):
    flags, g, p, r, w = split_sig(sig)

    def c(toks):
        out = []
        for t in canon(toks):
            if t == "'_":
                continue  # anonymous lifetime: spelling, not interface
            if t == "Self" and self_ty:
                t = self_ty
            out.append(t)
        return " ".join(out)

    g = [t for t in g if t != "'_"]
    return {
        "flags": flags,
        "generics": " ".join(canon(g)) if not self_ty else " ".join(canon(g)),
        "generics_raw": c(g),
        "params": [c(t) for t in p],
        "ret": c(r),
        "where": c(w),
    }


def norm_type(ty):
    return " ".join(canon(mf.tokens(expand(ty))))


def type_name(ty):
    """`CudaSlice<T>` -> `CudaSlice`; keeps full text for paths."""
    t = mf.tokens(ty)
    return t[0] if t else ty


def bag(d):
    """Bounds of a signature as a token bag; generic parameter names excluded."""
    g = d["generics"].split()
    names = {g[i + 1] for i, t in enumerate(g) if t in ("<", ",") and i + 1 < len(g)}
    names |= {t for t in g if t.isupper()}
    return sorted(t for t in g + d["where"].split()
                  if t not in "<>:," and t not in names and not t.isupper())


def compare_fns(csig, hsig, self_ty=None):
    """-> (status, notes): identical / equivalent / differs."""
    a, b = norm_sig(csig, self_ty), norm_sig(hsig, self_ty)
    for d in (a, b):
        for k in ("params", ):
            d[k] = [re.sub(r"<\s*,\s*", "<", re.sub(r"<>", "", re.sub(r"<\s*>", "", x))) for x in d[k]]
        for k in ("ret", "generics", "where"):
            d[k] = re.sub(r"<\s*,\s*", "<", re.sub(r"<\s*>", "", d[k]))
    notes = []
    if a["flags"] != b["flags"]:
        notes.append(f"flags {a['flags']!r} vs {b['flags']!r}")
    if a["ret"] != b["ret"]:
        notes.append(f"ret cu[{a['ret']}] hip[{b['ret']}]")
    impl_args = []
    if len(a["params"]) != len(b["params"]):
        notes.append(f"argc cu={len(a['params'])} hip={len(b['params'])}")
    for x, y in zip(a["params"], b["params"]):
        if x == y:
            continue
        xt, yt = x.split(), y.split()
        # `impl Trait` argument on one side <-> bounded generic parameter on the other
        if xt[:1] == ["impl"] and len(yt) == 1 and yt[0] in b["generics"].split() \
                and yt[0] not in a["generics"].split():
            impl_args.append(("b", xt[1:]))
        elif yt[:1] == ["impl"] and len(xt) == 1 and xt[0] in a["generics"].split() \
                and xt[0] not in b["generics"].split():
            impl_args.append(("a", yt[1:]))
        else:
            notes.append(f"param cu[{x}] hip[{y}]")
    ab, bb = bag(a), bag(b)
    for side, bound in impl_args:
        target = bb if side == "b" else ab
        for t in bound:
            if t in ("<", ">", ":"):
                continue
            if t in target:
                target.remove(t)
    if not notes:
        return ("equivalent", "impl-Trait argument") if impl_args else ("identical", "")
    return ("differs", "; ".join(notes))


def run():
    rows = []
    for (cfams, hfams, _x) in PAIRS:
        cs, hs = surface(cu, cfams), surface(hi, hfams)
        label = "/".join(cfams) or "(root)"
        htypes = hs["types"]
        # ---- types & traits
        for name, rec in sorted(cs["types"].items()):
            hn = safe_rename(name)
            row = {"pair": label, "kind": rec["kind"], "name": name, "hip_name": hn,
                   "status": None, "notes": ""}
            hrec = htypes.get(hn)
            if hrec is None:
                row["status"] = "missing"
            elif hrec["kind"] != rec["kind"]:
                row["status"] = "differs"
                row["notes"] = f"cu {rec['kind']} vs hip {hrec['kind']}"
            else:
                if rec["kind"] == "trait":
                    diffs = []
                    for it, sig in cs["traits"].get(name, {}).items():
                        hsigs = hs["traits"].get(hn, {})
                        if it not in hsigs:
                            diffs.append(f"item {it} absent")
                        else:
                            st, nt = compare_fns(sig, hsigs[it])
                            if st == "differs":
                                diffs.append(nt)
                            elif st == "equivalent":
                                row.setdefault("equiv", 0)
                                row["equiv"] = row.get("equiv", 0) + 1
                    hip_only = sorted(set(hs["traits"].get(hn, {})) - set(cs["traits"].get(name, {})))
                    row["status"] = "identical" if not diffs else "differs"
                    if not diffs and row.get("equiv"):
                        row["status"] = "equivalent"
                    row["notes"] = "; ".join(diffs[:3] + ([f"hip-only items {hip_only}"] if hip_only else []))
                else:
                    row["status"] = "identical"
                    row["notes"] = (rec.get("sig") or "")[:80]
            row["loc"] = rec["loc"]
            rows.append(row)
        # ---- free functions
        for name, rec in sorted(cs["fns"].items()):
            hn = safe_rename(name)
            row = {"pair": label, "kind": "fn", "name": name, "hip_name": hn, "status": None, "notes": "", "loc": rec["loc"]}
            hrec = hs["fns"].get(hn)
            if hrec is None:
                row["status"] = "missing"
            else:
                row["status"], row["notes"] = compare_fns(rec["sig"], hrec["sig"])
            rows.append(row)
        # ---- inherent methods per type (keys normalised on both sides)
        hnorm = {}
        for k, v in hs["methods"].items():
            hnorm.setdefault(norm_type(k), {}).update(v)
        for ty, methods in sorted(cs["methods"].items()):
            hty = norm_type(ty)
            hmethods = hnorm.get(hty, {})
            if not hmethods:
                # fall back to the bare type name (generics may be spelled differently)
                base = hty.split("<")[0]
                cand = [v for k, v in hnorm.items() if k.split("<")[0] == base]
                hmethods = cand[0] if cand else {}
            for m, sig in sorted(methods.items()):
                row = {"pair": label, "kind": "method", "name": f"{type_name(ty)}::{m}",
                       "hip_name": f"{hty}::{m}", "status": None, "notes": "", "loc": ""}
                if m not in hmethods:
                    row["status"] = "missing"
                else:
                    row["status"], row["notes"] = compare_fns(sig, hmethods[m], safe_rename(type_name(ty)))
                rows.append(row)
            extra = sorted(set(hmethods) - set(methods))
            if extra:
                rows.append({"pair": label, "kind": "hip-only-method", "name": f"{hty}::{extra[0]}",
                             "hip_name": "", "status": "hip-only", "notes": ", ".join(extra[:12]), "loc": ""})
        # ---- trait impls
        for (tr, sty, g), rec in sorted(cs["impls"].items()):
            if not tr:
                continue
            if "impl" in locals() or True:
                pass
            hkey = (norm_type(tr), norm_type(sty), " ".join(canon(mf.tokens(g))))
            row = {"pair": label, "kind": "impl", "name": f"{tr} for {sty}{g}", "hip_name": "",
                   "status": None, "notes": "", "loc": rec["loc"]}
            if not hasattr(surface, "_himpls") or surface._himpls[0] is not hs:
                surface._himpls = (hs, {(norm_type(k[0]), norm_type(k[1]), " ".join(canon(mf.tokens(k[2])))): k
                                        for k in hs["impls"]})
            himpl = surface._himpls[1]
            hit = himpl.get(hkey)
            if hit is None:
                loose = next((k for k in himpl if k[0] == hkey[0] and k[1] == hkey[1]), None)
                row["status"] = "generics-differ" if loose else "missing"
                row["hip_name"] = f"{loose[0]} for {loose[1]}{loose[2]}" if loose else ""
            else:
                row["status"], row["hip_name"] = "identical", f"{hit[0]} for {hit[1]}{hit[2]}"
            rows.append(row)
    return rows


def summarize(rows):
    out = ["# Safe / result tier: cudarc 0.19.10 vs hiprc", "",
           "Public items of the non-`sys` modules; signatures compared after `Cuda*` -> `Hip*`",
           "renaming, argument names ignored. `equivalent` = same types for callers, different",
           "spelling (explicit lifetime parameter, `impl Trait` argument vs bounded generic).", "",
           "| pair | kind | items | identical | equivalent | differs | generics-differ | missing | hiprc-only |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault((r["pair"], r["kind"]), []).append(r)
    for (pair, kind), rs in by.items():
        c = collections.Counter(r["status"] for r in rs)
        n = len(rs) - c["hip-only"]
        out.append(f"| `{pair}` | {kind} | {n} | {c['identical']} | {c['equivalent']} | {c['differs']} | "
                   f"{c['generics-differ']} | {c['missing']} | {c['hip-only']} |")
    c = collections.Counter(r["status"] for r in rows)
    n = len(rows) - c["hip-only"]
    out.append(f"| **all** | | {n} | {c['identical']} | {c['equivalent']} | {c['differs']} | "
               f"{c['generics-differ']} | {c['missing']} | {c['hip-only']} |")
    return "\n".join(out)


def main():
    rows = run()
    with open(os.path.join(HERE, "out", "safe_diff.tsv"), "w") as f:
        keys = ["pair", "kind", "name", "hip_name", "status", "notes", "loc"]
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(k, "")).replace("\t", " ") for k in keys) + "\n")
    with open(os.path.join(HERE, "out", "safe_plan.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(HERE, "out", "safe_summary.md"), "w") as f:
        f.write(summarize(rows) + "\n")
    args = sys.argv[1:]
    if not args:
        print(summarize(rows))
        return
    sel = rows
    for a in args:
        sel = [r for r in sel if a in (r["pair"], r["kind"], r["status"], r["name"], r["hip_name"])]
    for r in sel[: int(os.environ.get("N", "80"))]:
        print(f'{r["status"]:16s} {r["kind"]:14s} {r["pair"]:16s} {r["name"]}  ->  {r["hip_name"]}  | {r["notes"][:230]}')
    print(f"[{len(sel)} rows]")


if __name__ == "__main__":
    main()
