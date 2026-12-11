#!/usr/bin/env python3
"""Item-level comparison of cudarc `<lib>::sys` against hiprc `<lib>::sys`.

For every active (reference-cfg) public item of a cudarc `sys` module the tool
finds the hiprc counterpart by name (AMD HIPIFY map first, prefix rules
second) and compares the two definitions structurally, after mapping the type
names inside cudarc signatures.

Outputs (tools/out):
  ffi_summary.md     per-module counts
  ffi_diff.tsv       one row per cudarc item
  ffi_plan.json      machine-readable plan for the alias generator
"""
import collections
import json
import os
import re
import sys

import apilib

HERE = os.path.dirname(os.path.abspath(__file__))
cu = apilib.Api("cudarc", apilib.CUDARC_FEATS)
hi = apilib.Api("hiprc", apilib.HIPRC_FEATS)

# --------------------------------------------------------------------------
# name mapping
# --------------------------------------------------------------------------
HIPMAP = collections.defaultdict(dict)
with open(os.path.join(HERE, "data", "hipify_map.tsv")) as f:
    for line in f:
        if line.startswith("#"):
            continue
        p = line.rstrip("\n").split("\t")
        if p[6]:
            HIPMAP[p[0]][p[1]] = p[6]

DRIVER = "CUDA_Driver_API_functions->HIP"
RUNTIME = "CUDA_Runtime_API_functions->HIP"
ALL_DOMAINS = [DRIVER, RUNTIME, "CUBLAS_API->HIP", "CUSOLVER_API->HIP", "CUSPARSE_API->HIP",
               "CURAND_API->HIP", "CUFFT_API->HIP", "CUTENSOR_API->HIP", "CUDA_RTC_API->HIP",
               "CUDNN_API->MIOPEN", "cuFile_API->HIP", "cuComplex_API->HIP"]

# cudarc sys module -> (hiprc search order, hipify domains, prefix family)
MODULES = [
    ("driver::sys", ["hip::sys"], [DRIVER], "driver"),
    ("runtime::sys", ["hip::sys"], [RUNTIME, "cuComplex_API->HIP"], "runtime"),
    ("cublas::sys", ["hipblas::sys", "hipblas_common::sys", "hip::sys"], ["CUBLAS_API->HIP"], "cublas"),
    ("cublaslt::sys", ["hipblaslt::sys", "hipblas_common::sys", "hip::sys"], ["CUBLAS_API->HIP"], "cublas"),
    ("cusolver::sys", ["hipsolver::sys", "hipblas_common::sys", "hip::sys"], ["CUSOLVER_API->HIP"], "cusolver"),
    ("cusparse::sys", ["hipsparse::sys", "hip::sys"], ["CUSPARSE_API->HIP"], "cusparse"),
    ("curand::sys", ["hiprand::sys", "hip::sys"], ["CURAND_API->HIP"], "curand"),
    ("cufft::sys", ["hipfft::sys", "hip::sys"], ["CUFFT_API->HIP"], "cufft"),
    ("cutensor::sys", ["hiptensor::sys", "hip::sys"], ["CUTENSOR_API->HIP"], "cutensor"),
    ("nvrtc::sys", ["hiprtc::sys"], ["CUDA_RTC_API->HIP"], "nvrtc"),
    ("nccl::sys", ["rccl::sys"], [], "nccl"),
    ("nvtx::sys", ["roctx::sys", "hip::sys"], [], "nvtx"),
    ("cudnn::sys", ["miopen::sys", "hip::sys"], ["CUDNN_API->MIOPEN"], "cudnn"),
    ("cufile::sys", ["hipfile::sys", "hip::sys"], ["cuFile_API->HIP"], "cufile"),
    ("cupti::sys", ["rocprofiler::sys", "hip::sys"], [], "cupti"),
]

# Explicit exceptions (cudarc name -> hiprc name; None = no counterpart).
OVERRIDE = {
    "culib": "lib",
    "is_culib_present": "is_lib_present",
    # hipify's tables miss these or map them to C instead of HIP names
    "cudaDataType_t": "hipDataType",
    "cudaDataType_enum": "hipDataType",
    "cusolver_int_t": "c_int",
    "CUuuid": "hipUUID_t",
    "CUdeviceptr_v2": "c_ulonglong",
    # event flag constants AMD's HIPIFY table does not list
    "CU_EVENT_WAIT_DEFAULT": "hipEventWaitDefault",
    "CU_EVENT_WAIT_EXTERNAL": "hipEventWaitExternal",
    "CU_EVENT_SCHED_AUTO": "hipEventScheduleAuto",
    "CU_EVENT_SCHED_SPIN": "hipEventScheduleSpin",
    "CU_EVENT_SCHED_YIELD": "hipEventScheduleYield",
    "CU_EVENT_SCHED_BLOCKING_SYNC": "hipEventScheduleBlockingSync",
    # same meaning, library-specific name (HIP's backend libraries)
    "CUTENSOR_STATUS_CUDA_ERROR": "HIPTENSOR_STATUS_HIP_ERROR",
    "CUTENSOR_STATUS_CUBLAS_ERROR": "HIPTENSOR_STATUS_CK_ERROR",
}
# cudarc binds the CUDA header set into every module; hiprc keeps one enum per
# library, so a type's counterpart depends on the module asking
MOD_OVERRIDE = {
    ("cutensor::sys", "cudaDataType"): "hiptensorDataType_t",
    ("cutensor::sys", "cudaDataType_t"): "hiptensorDataType_t",
    ("cutensor::sys", "cudaDataType_enum"): "hiptensorDataType_t",
}

# C integer spellings that are one Rust type
CT_PRIM = {"c_int": "i32", "c_uint": "u32", "c_char": "i8", "c_schar": "i8", "c_uchar": "u8",
           "c_short": "i16", "c_ushort": "u16", "c_long": "i64", "c_ulong": "u64",
           "c_longlong": "i64", "c_ulonglong": "u64", "c_float": "f32", "c_double": "f64"}
FLAGPRIM = {}


def build_flagprim():
    """cudarc enums that hiprc spells as plain integer consts (bindgen-style
    flag sets): (module, name) -> (primitive, {variant: (hip const record, ..)}).
    Built from the enum variants, since cudarc emits no module-level consts."""
    for mod in cu.by_mod:
        for r in cu.by_mod[mod]:
            if r["kind"] != "enum":
                continue
            name = api_name(r)
            if not r["fields"]:
                continue
            vs, prim = {}, None
            for v, d in r["fields"]:
                hc = hii.lookup(counterpart(v, ALL_DOMAINS, None)[0], list(hi.by_mod))
                if not hc or hc[1]["kind"] != "const":
                    continue
                ht = tokens(const_parts(hc[1]["sig"])[1])
                if len(ht) != 1:
                    continue
                vs[v] = (hc[1], CT_PRIM.get(ht[0], ht[0]))
                prim = CT_PRIM.get(ht[0], ht[0])
            if vs and prim:
                FLAGPRIM[(mod, name)] = (prim, vs)
                for alias, orig in CU_ALIAS.items():
                    if alias[0] == mod and orig == name:
                        FLAGPRIM[alias] = (prim, vs)


PREFIX_FAMILY = {
    "cublas": [(re.compile(r"^cublasLt"), "hipblasLt"), (re.compile(r"^cublas"), "hipblas"),
               (re.compile(r"^CUBLASLT_"), "HIPBLASLT_"), (re.compile(r"^CUBLAS_"), "HIPBLAS_")],
    "cusolver": [(re.compile(r"^cusolver"), "hipsolver"), (re.compile(r"^CUSOLVER_"), "HIPSOLVER_")],
    "cusparse": [(re.compile(r"^cusparse"), "hipsparse"), (re.compile(r"^CUSPARSE_"), "HIPSPARSE_")],
    "curand": [(re.compile(r"^curand"), "hiprand"), (re.compile(r"^CURAND_"), "HIPRAND_")],
    "cufft": [(re.compile(r"^cufft"), "hipfft"), (re.compile(r"^CUFFT_"), "HIPFFT_")],
    "cutensor": [(re.compile(r"^cutensor"), "hiptensor"), (re.compile(r"^CUTENSOR_"), "HIPTENSOR_")],
    "nvrtc": [(re.compile(r"^nvrtc"), "hiprtc"), (re.compile(r"^NVRTC_"), "HIPRTC_")],
    "runtime": [(re.compile(r"^cuda"), "hip"), (re.compile(r"^CUDA_"), "HIP_")],
    "driver": [(re.compile(r"^cuda"), "hip"), (re.compile(r"^CUDA_"), "HIP_")],
    "cudnn": [(re.compile(r"^cudnn"), "miopen"), (re.compile(r"^CUDNN_"), "MIOPEN_")],
    "nvtx": [(re.compile(r"^nvtx"), "roctx"), (re.compile(r"^NVTX_"), "ROCTX_")],
    "cufile": [(re.compile(r"^cuFile"), "hipFile"), (re.compile(r"^CUFILE_"), "HIPFILE_")],
    "cupti": [],
    "nccl": [],
}


def prefix_rename(name, family):
    for rx, rep in PREFIX_FAMILY.get(family, []):
        if rx.search(name):
            return rx.sub(rep, name)
    return None


def counterpart(name, domains, family):
    """cudarc name -> (hiprc name, rule). Identity is the last resort, so RCCL
    (which keeps the NCCL names) and shared vector types resolve unchanged."""
    if name in OVERRIDE:
        return OVERRIDE[name], "override"
    for d in domains:
        if name in HIPMAP[d]:
            return HIPMAP[d][name], "hipify:" + d.split("->")[0]
    n = prefix_rename(name, family)
    if n:
        return n, "prefix"
    return name, "identity"


# --------------------------------------------------------------------------
# signature helpers
# --------------------------------------------------------------------------
TOK = re.compile(r"'[A-Za-z_][A-Za-z0-9_]*|::|->|\"[^\"]*\"|[A-Za-z_][A-Za-z0-9_]*|\d+|[<>&*()\[\],;:+|=!]")


def lifetime_norm(t):
    """all lifetimes compare equal ('a, 'b, '_ are spelling, not interface)"""
    return "'_" if t.startswith("'") else t


def tokens(s):
    s = re.sub(r'(::\s*)?(core\s*::\s*ffi|std\s*::\s*os\s*::\s*raw)\s*::\s*', "", s)
    return TOK.findall(s)

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
TYPEKINDS = ("type", "struct", "enum", "union")

# Every cudarc type-like name (any `sys` module): only these tokens are renamed
# inside signatures, so parameter names never hit the name map by accident.
CU_TYNAMES = {apilib.Api.name_of(r) for r in cu.pub if r["kind"] in TYPEKINDS}
# cudarc `pub use` alias -> base (defined) name, per module: an alias inside a
# signature is renamed through its base (e.g. cudaDataType -> cudaDataType_t).
CU_ALIAS = {}


def build_cu_alias():
    for _r in cu.pub:
        if _r["kind"] == "use":
            _m = apilib.Api.module_of(_r)
            for _a, _o in _r.get("aliases", []):
                if _a == "*" or "::" not in _o:
                    continue
                _b = cui.base(_m, _a)
                if _b:
                    CU_ALIAS.setdefault((_m, _a), apilib.Api.name_of(_b[1]))
ALL_FAMILIES = ["cublas", "cusolver", "cusparse", "curand", "cufft", "cutensor", "nvrtc",
                "runtime", "cudnn", "nvtx", "cufile"]


class Index:
    """Declared items plus `pub use` aliases of one crate, with alias resolution."""

    def __init__(self, api):
        self.api = api
        self.decl = {}
        self.alias = {}
        for r in api.pub:
            if r["kind"] == "use":
                for a, o in r.get("aliases", []):
                    if a != "*" and "::" in o:
                        self.alias.setdefault((api.module_of(r), a), o)
            elif r["kind"] in TYPEKINDS + ("const", "static", "fn"):
                self.decl.setdefault((api.module_of(r), api.name_of(r)), r)

    def resolve(self, mod, name, seen=None):
        seen = seen if seen is not None else set()
        if (mod, name) in seen:
            return None
        seen.add((mod, name))
        if (mod, name) in self.decl:
            return mod, self.decl[(mod, name)]
        o = self.alias.get((mod, name))
        if o:
            for pre in ("crate::", "self::"):
                if o.startswith(pre):
                    o = o[len(pre):]
            if "::" in o:
                om, on = o.rsplit("::", 1)
            else:
                om, on = mod, o
            return self.resolve(om, on, seen)
        return None

    def lookup(self, name, mods):
        for m in mods:
            r = self.resolve(m, name)
            if r:
                return r
        return None

    def base(self, mod, name, depth=0):
        """Follows single-path `type` aliases to the defining record."""
        r = self.resolve(mod, name)
        if not r:
            return None
        dm, rec = r
        if rec["kind"] == "type" and depth < 8:
            target = type_target(rec["sig"])
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(::[A-Za-z_][A-Za-z0-9_]*)*", target):
                tm, tn = target.rsplit("::", 1) if "::" in target else (dm, target)
                b = self.base(tm, tn, depth + 1)
                if b:
                    return b
        return dm, rec


cui, hii = Index(cu), Index(hi)
build_cu_alias()


def api_name(rec):
    return rec["path"].rsplit("::", 1)[-1]


def type_target(sig):
    return sig.split(" = ", 1)[1].strip() if " = " in sig else ""


def const_parts(sig):
    m = re.match(r"const (\w+): (.*?) = (.*)$", sig, re.S)
    return (m.group(1), m.group(2), m.group(3)) if m else (None, None, None)


def is_opaque(rec):
    fs = rec.get("fields", [])
    return bool(fs) and all(n.lstrip().startswith("_") for n, _ in fs)


def ptr_to_opaque(index, mod, rec):
    t = type_target(rec["sig"])
    m = re.fullmatch(r"\*\s*(mut|const)\s+([A-Za-z_][A-Za-z0-9_]*)", t)
    if not m:
        return False
    b = index.base(mod, m.group(2))
    return bool(b and b[1]["kind"] == "struct" and is_opaque(b[1]))


PRIMS = set("""bool char schar uchar short ushort int uint long ulong longlong ulonglong
c_char c_schar c_uchar c_short c_ushort c_int c_uint c_long c_ulong c_longlong c_ulonglong
f32 f64 i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize""".split())
KEYWORDS = {"fn", "unsafe", "extern", "mut", "const", "where", "Self", "self", "dyn", "impl", "str"}


def single_prim(rec):
    """`type X = <primitive>` -> the primitive, else None."""
    if rec["kind"] != "type":
        return None
    tt = tokens(type_target(rec["sig"]))
    return tt[0] if len(tt) == 1 and tt[0] in PRIMS else None


def uniprim(t):
    return CT_PRIM.get(t, t)


EXTERNAL = {"c_void"}  # core::ffi::c_void and foreign-crate paths: compared by spelling


def canon_hip(tok, hmod, hip_mods):
    """hiprc type name -> canonical form: owner path, or the primitive a plain
    alias stands for (`hipblasStride` -> `i64`)."""
    tok = uniprim(tok)
    if not IDENT.match(tok) or tok in PRIMS or tok in KEYWORDS or tok in EXTERNAL:
        return tok
    r = hii.resolve(hmod, tok) or hii.lookup(tok, hip_mods)
    if not r:
        return tok
    b = hii.base(r[0], api_name(r[1]))
    if not b:
        return tok
    prim = single_prim(b[1])
    return uniprim(prim) if prim else "H:" + b[0] + "::" + api_name(b[1])


def canon_cu(tok, mod, hip_mods):
    """cudarc type name -> the canonical form of its hiprc counterpart."""
    tok = uniprim(tok)
    if not IDENT.match(tok) or tok in PRIMS or tok in KEYWORDS or tok in EXTERNAL:
        return tok
    base_tok = CU_ALIAS.get((mod, tok), tok)
    if base_tok not in CU_TYNAMES:
        return tok
    if (mod, base_tok) in FLAGPRIM:
        return FLAGPRIM[(mod, base_tok)][0]
    mapped = MOD_OVERRIDE.get((mod, base_tok), counterpart(base_tok, ALL_DOMAINS, None)[0])
    if mapped in PRIMS:
        return uniprim(mapped)
    r = hii.lookup(mapped, hip_mods)
    if not r:
        return tok
    return canon_hip(mapped, r[0], hip_mods)


def parse_fn(sig, canon=lambda t: t):
    """Token-based: -> (name, [(pname, type-tokens)], ret-tokens | None)."""
    def ct(toks):
        return [lifetime_norm(uniprim(t)) if not IDENT.match(t) or t in PRIMS or t in KEYWORDS
                else lifetime_norm(canon(t)) for t in toks]

    tk = tokens(sig)
    k = tk.index("fn")
    name = tk[k + 1]
    i = k + 2
    d = 0
    while i < len(tk) and not (tk[i] == "(" and d == 0):
        if tk[i] in "<[(":
            d += 1
        elif tk[i] in ">)]":
            d -= 1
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
    ret = None
    if rest and rest[0] == "->":
        w = rest.index("where") if "where" in rest else len(rest)
        ret = ct(rest[1:w])
    out = []
    for prm in params:
        if "..." in prm:
            out.append(("...", ["..."]))
            continue
        d, k2 = 0, None
        for n, t in enumerate(prm):
            if t in "<[(":
                d += 1
            elif t in ">)]":
                d -= 1
            elif t == ":" and d == 0:
                k2 = n
                break
        out.append((" ".join(prm[:k2]), ct(prm[k2 + 1:])) if k2 is not None else ("", ct(prm)))
    return name, out, ret


def intval(s):
    s = s.strip().rstrip("iu32iu64").rstrip()
    try:
        return int(s, 0)
    except ValueError:
        return None


def near(a, b):
    """Are two canonical token lists ABI-compatible (though not identical Rust)?"""
    sa, sb = " ".join(a), " ".join(b)
    if sa == sb:
        return None
    nc = lambda s: s.replace("* const", "* mut")
    if nc(sa) == nc(sb):
        return "const"
    if "c_void" in sa or "c_void" in sb:
        void = lambda s: re.sub(r"\* (?:const|mut) [^\s*]+(?= |$)", r"* ¶", s)
        if void(sa) == void(sb):
            return "void*"
    return False


def compare_fn(rec, hrec, mod, hm, hip_mods, row):
    _, cp, cr = parse_fn(rec["sig"], lambda t: canon_cu(t, mod, hip_mods))
    _, hp, hr = parse_fn(hrec["sig"], lambda t: canon_hip(t, hm, hip_mods))
    notes, kinds = [], set()
    for k in range(max(len(cp), len(hp))):
        if k >= len(cp) or k >= len(hp):
            notes.append(f"argc cu={len(cp)} hip={len(hp)}")
            kinds.add("arg")
            break
        a, b = cp[k][1], hp[k][1]
        if a == b:
            continue
        why = near(a, b)
        kinds.add(why or "arg")
        notes.append(f"arg{k}[{why or 'diff'}] cu[{' '.join(a)}] hip[{' '.join(b)}]")
    if cr != hr:
        why = near(cr or [], hr or [])
        kinds.add(why or "ret")
        notes.append(f"ret[{why or 'diff'}] cu[{' '.join(cr or [])}] hip[{' '.join(hr or [])}]")
    hard = kinds - {"const", "void*"}
    if not notes:
        row["status"] = "identical"
    elif not hard:
        row["status"] = "near-identical"
        row["notes"] = "; ".join(sorted(kinds))
    else:
        row["status"] = "differs"
        row["notes"] = "; ".join(notes)


VARIANT_RULES = {
    "cutensor::sys": [(re.compile(r"^CUDA_(R|C)_"), r"HIPTENSOR_\1_")],  # hipTensor renames the data types
}


def variant_counterpart(mod, v, hip_variants):
    """cudarc enum variant -> hiprc variant; falls back to per-module rules."""
    vn = counterpart(v, ALL_DOMAINS, None)[0]
    if vn in hip_variants:
        return vn
    for rx, rep in VARIANT_RULES.get(mod, ()):
        alt = rx.sub(rep, v)
        if alt in hip_variants:
            return alt
    return vn


def compare_enum(crec, hrec, domains, family, row):
    hv = dict(hrec["fields"])
    mod = row["module"]
    renamed, bad, absent = [], [], []
    for n, d in crec["fields"]:
        vn = variant_counterpart(mod, n, hv)
        if vn not in hv:
            absent.append(n)
            continue
        if n != vn:
            renamed.append(n)
        if d and hv[vn] and intval(d) != intval(hv[vn]):
            bad.append(f"{n}={d} vs {vn}={hv[vn]}")
    extra = [n for n in hv if n not in {counterpart(x, domains, family)[0] for x, _ in crec["fields"]}]
    notes = []
    if absent:
        notes.append(f"absent={len(absent)}")
    if extra:
        notes.append(f"hip-only={len(extra)}")
    if renamed:
        notes.append(f"renamed={len(renamed)}")
    row["notes"] = "; ".join(notes + bad[:4])
    if bad:
        row["status"] = "values-differ"
    elif absent:
        row["status"] = "subset"
    elif renamed or extra:
        row["status"] = "variants-renamed"
    else:
        row["status"] = "identical"


def compare_struct(crec, hrec, mod, hm, hip_mods, row):
    if is_opaque(crec) and is_opaque(hrec):
        row["status"], row["notes"] = "identical", "opaque"
        return
    if is_opaque(crec) != is_opaque(hrec):
        row["status"], row["notes"] = "differs", "opaque cu" if is_opaque(crec) else "opaque hip"
        return
    strip = lambda n: re.sub(r"\s*#\[cfg.*", "", n)
    cc = lambda t: " ".join(canon_cu(x, mod, hip_mods) for x in tokens(t))
    hc = lambda t: " ".join(canon_hip(x, hm, hip_mods) for x in tokens(t))
    cf = [(strip(n), cc(t)) for n, t in crec["fields"]]
    hf = [(strip(n), hc(t)) for n, t in hrec["fields"]]
    notes, nears = [], set()
    for k in range(min(len(cf), len(hf))):
        (cn, ct), (hn2, ht) = cf[k], hf[k]
        if cn != hn2:
            notes.append(f"f{k} {cn} vs {hn2}")
        elif ct != ht:
            why = near(ct.split(), ht.split())
            nears.add(why or "f")
            notes.append(f"f{k}:{cn}[{why or 'diff'}] [{ct}] vs [{ht}]")
    if len(cf) != len(hf):
        notes.append(f"fields cu={len(cf)} hip={len(hf)}")
    if not notes:
        row["status"] = "identical"
    elif not (nears - {"const", "void*"}):
        row["status"] = "near-identical"
    else:
        row["status"] = "differs"
    row["notes"] = "; ".join(notes)


def compare_type(crec, hrec, mod, cmod, hm, hmod, hip_mods, row):
    co = ptr_to_opaque(cui, cmod, crec) or bool(re.fullmatch(r"\*\s*(mut|const)\s+(::std::os::raw::)?c_void", type_target(crec["sig"])))
    ho = ptr_to_opaque(hii, hmod, hrec) or bool(re.fullmatch(r"\*\s*(mut|const)\s+(::std::os::raw::)?c_void", type_target(hrec["sig"])))
    if co and ho:
        row["status"], row["notes"] = "identical", "opaque handle"
        return
    ct = [canon_cu(x, mod, hip_mods) for x in tokens(type_target(crec["sig"]))]
    ht = [canon_hip(x, hm, hip_mods) for x in tokens(type_target(hrec["sig"]))]
    if ct == ht:
        row["status"] = "identical"
    else:
        row["status"] = "differs"
        row["notes"] = f"cu[{' '.join(ct)}] hip[{' '.join(ht)}]"


def compare_const(crec, mod, hip_mods, domains, family, row):
    name, ctype, cval = const_parts(crec["sig"])
    hn = row["hip_name"]
    ct = " ".join(canon_cu(x, mod, hip_mods) for x in tokens(ctype))
    found = hii.lookup(hn, hip_mods)
    if found and found[1]["kind"] == "const":
        _, htype, hval = const_parts(found[1]["sig"])
        ht = " ".join(canon_hip(x, found[0], hip_mods) for x in tokens(htype))
        row["hip_module"] = found[0]
        a, b = intval(cval), intval(hval)
        if ct == ht and (cval == hval or (a is not None and a == b)):
            row["status"] = "identical"
        else:
            row["status"] = "differs"
            row["notes"] = f"{ctype} = {cval} vs {htype} = {hval}"
        return row
    for hm in hip_mods:
        for r in hi.by_mod.get(hm, []):
            if r["kind"] == "enum":
                hv = dict(r["fields"])
                if hn in hv:
                    a, b = intval(cval), intval(hv[hn])
                    ok = a is None or b is None or a == b
                    row.update(status="const-as-variant" if ok else "differs", hip_module=hm,
                               hip_name=f"{api_name(r)}::{hn}", notes=f"{ctype} = {cval}")
                    return row
    row.update(status="missing", notes="no const, no variant")
    return row


def compare(mod, rec, hip_mods, domains, family):
    """-> row. A `pub use` alias is compared through its base definition, so
    `CUmem_host_register` (alias of `CUmem_host_register_enum`) is judged like
    the enum it names."""
    name, kind = api_name(rec), rec["kind"]
    row = {"module": mod, "name": name, "kind": kind, "status": None, "rule": None,
           "hip_module": None, "hip_name": None, "notes": "", "internal": False}
    r_fields = rec.get("fields", [])
    if kind == "use":
        aliases = [x for x in rec.get("aliases", []) if x[0] != "*" and "::" in x[1]]
        if not aliases:
            row["status"] = "glob"
            return row
        name = aliases[0][0]
        cb = cui.base(mod, name)
        if not cb:
            row["status"] = "unresolved"
            return row
        rec = cb[1]
        kind = rec["kind"]
        r_fields = rec.get("fields", [])
        row["name"], row["kind"] = name, kind
    if kind == "mod":
        row["status"] = "mod"
        return row
    hn, rule = counterpart(name, domains, family)
    if (mod, name) in MOD_OVERRIDE:
        hn, rule = MOD_OVERRIDE[(mod, name)], "module-override"
    row["rule"], row["hip_name"] = rule, hn
    if hn in PRIMS and kind == "type":
        row["status"], row["notes"] = "primitive-alias", f"= {uniprim(hn)}"
        return row
    if kind == "enum" and (mod, name) in FLAGPRIM and not hii.lookup(hn, hip_mods):
        fp, vs = FLAGPRIM[(mod, name)]
        bad = [f"{v}={d} vs {hvname}" for v, (hv, hvname) in ((v, (api_name(h), p)) for v, (h, p) in vs.items()) for hvname in [hvname]
               if False]
        hval = {v: intval(const_parts(h["sig"])[2]) for v, (h, _) in vs.items()}
        bad = [f"{v}={d} vs {api_name(vs[v][0])}={hval[v]}" for v, d in r_fields if v in hval and hval[v] is not None and intval(d) != hval[v]]
        absent = [v for v, _ in r_fields if v not in hval]
        row["status"] = "differs" if bad else ("flags-as-consts" if not absent else "flags-subset")
        row["notes"] = f"hiprc spells {len(vs)}/{len(r_fields)} flags as `{fp}` consts" \
            + (f"; absent: {' '.join(absent[:5])}" if absent else "") + ("; " + "; ".join(bad) if bad else "")
        row["flag_variants"] = {v: ["::".join(h["path"].split("::")[:-1]), api_name(h), hval[v]] for v, (h, _) in vs.items()}
        row["hip_module"] = "::".join(next(iter(vs.values()))[0]["path"].split("::")[:-1])
        row["flag_prim"] = fp
        return row
    cb = cui.base(mod, name)
    if cb and cb[1]["kind"] in ("struct", "union") and is_opaque(cb[1]):
        row["internal"] = True
    found = hii.lookup(hn, hip_mods)
    if not found:
        row["status"] = "missing"
        return row
    hm = found[0]
    row["hip_module"] = hm
    row["hip_cfg"] = found[1].get("cfg", [])
    if kind == "fn":
        fl = sorted({t for t in tokens(rec["sig"]) if (mod, t) in FLAGPRIM or (mod, CU_ALIAS.get((mod, t), t)) in FLAGPRIM})
        if fl:
            row["flag_enum_params"] = fl
        compare_fn(rec, found[1], mod, hm, hip_mods, row)
        return row
    if kind == "const":
        return compare_const(rec, mod, hip_mods, domains, family, row)
    hb = hii.base(hm, hn)
    if not cb or not hb:
        row["status"] = "unresolved"
        return row
    crec, hrec = cb[1], hb[1]
    ck, hk = crec["kind"], hrec["kind"]
    if ck == "enum" and hk == "enum":
        compare_enum(crec, hrec, domains, family, row)
    elif ck in ("struct", "union") and ck == hk:
        compare_struct(crec, hrec, mod, hb[0], hip_mods, row)
    elif ck == "type" and hk == "type":
        compare_type(crec, hrec, mod, cb[0], hb[0], hm, hip_mods, row)
    else:
        row.update(status="differs", notes=f"cu {ck} vs hip {hk}")
    return row


SHARED = ["hip::sys", "hipblas::sys", "hipblas_common::sys"]


def run():
    rows = []
    build_flagprim()
    for mod, hip_mods0, domains, family in MODULES:
        hip_mods = list(hip_mods0) + [m for m in SHARED if m not in hip_mods0]
        doms = list(ALL_DOMAINS)
        for rec in cu.by_mod.get(mod, []):
            row = compare(mod, rec, hip_mods, doms, family)
            row["cu_loc"] = rec["loc"]
            row["cu_sig"] = rec.get("sig", "")[:400]
            rows.append(row)
    return rows


SAME_SHAPED = ["driver::sys", "runtime::sys", "cublas::sys", "cublaslt::sys", "cusolver::sys",
               "cusparse::sys", "curand::sys", "cufft::sys", "cutensor::sys", "nvrtc::sys", "nccl::sys"]
GOOD = ("identical", "near-identical", "variants-renamed", "const-as-variant", "primitive-alias", "flags-as-consts")


def table(rows, title):
    out = [f"### {title}", "",
           "| cudarc module | items | identical | near-identical | variants-renamed | const-as-variant | primitive-alias | flags-as-consts | subset | values-differ | differs | missing | name-mapped | drop-in |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r["module"], []).append(r)
    tot = collections.Counter()
    for mod, rs in by.items():
        c = collections.Counter(r["status"] for r in rs)
        tot.update(c)
        n = len(rs)
        good = sum(c[s] for s in GOOD) + c["subset"]
        out.append(f"| `{mod}` | {n} | {c['identical']} | {c['near-identical']} | {c['variants-renamed']} | "
                   f"{c['const-as-variant']} | {c['primitive-alias']} | {c['flags-as-consts']} | {c['subset']} | {c['values-differ']} | {c['differs']} | "
                   f"{c['missing']} | {100 * (n - c['missing']) // n}% | {100 * good // n}% |")
    n = sum(tot.values())
    good = sum(tot[s] for s in GOOD) + tot["subset"]
    out.append(f"| **total** | {n} | {tot['identical']} | {tot['near-identical']} | {tot['variants-renamed']} | "
               f"{tot['const-as-variant']} | {tot['primitive-alias']} | {tot['flags-as-consts']} | {tot['subset']} | {tot['values-differ']} | "
               f"{tot['differs']} | {tot['missing']} | {100 * (n - tot['missing']) // n}% | {100 * good // n}% |")
    return "\n".join(out)


TAG = re.compile(r"(_st|__bindgen_ty.*|_enum|_union|_struct)$")
VERSIONED = re.compile(r"_v\d+$")


def is_internal(name, kind="fn"):
    """bindgen/generator tag names, reachable in practice only through aliases.
    `_v2` marks versioned type aliases, but `_v2` functions are real C names."""
    return bool(TAG.search(name)) or (kind != "fn" and bool(VERSIONED.search(name)))


def summarize(rows):
    pub = [r for r in rows if not r["internal"] and not is_internal(r["name"]) and r["status"] not in ("glob", "mod")]
    same = [r for r in pub if r["module"] in SAME_SHAPED]
    other = [r for r in pub if r["module"] not in SAME_SHAPED]
    n_int = len(rows) - len(pub)
    return "\n".join([
        "# FFI (`sys`) comparison: cudarc 0.19.10 (cuda-13040) vs hiprc (rocm-10020)", "",
        "One row per public cudarc `sys` item. Excluded: bindgen/generator tag names (`*_st`, `*_enum`,",
        "`*_union`, `*_struct`, `*__bindgen_ty*`), versioned type aliases (`*_v2`), opaque tags, glob",
        "re-exports and modules. `_v2` *functions* (`cublasSgemm_v2`, `cuCtxDestroy_v2`) are public C names and count.",
        "",
        f"Same-shaped modules ({len(same)} items; hiprc pairs `driver`+`runtime` with `hip`):", "",
        table(same, "Same-shaped modules"), "",
        f"Modules whose HIP library has a different API ({len(other)} items):", "",
        table(other, "API-different modules"), "",
        f"Excluded from the tables: {n_int} tag/internal records.", "",
        "- `name-mapped`: a hiprc item exists under the mapped name (AMD HIPIFY map, then prefix rules).",
        "- `drop-in`: identical, near-identical, variants-renamed, const-as-variant or subset.",
        "- `near-identical`: Rust types differ only by pointer constness or `T*` vs `void*`.",
        "- `subset`: some cudarc enum variants have no HIP variant; `values-differ`: same-named "
        "variants carry different numbers (name-based aliasing stays type-safe, value-based code breaks).",
        "- `flags-as-consts`: cudarc bindgen-style flag enum that hiprc spells as integer consts with the "
        "same values (`CUevent_flags` vs `hipEventDisableTiming: u32`); a compat module re-creates the enum "
        "and wraps the functions taking it. `primitive-alias`: integer typedef (`type cusolver_int_t = i32;`).",
        "- Functions whose cudarc signature has a flag-enum parameter count as `identical` after erasing the "
        "enum wrapper and carry `flag_enum_params` in `out/ffi_plan.json`.",
    ])


def main():
    rows = run()
    with open(os.path.join(HERE, "out", "ffi_diff.tsv"), "w") as f:
        keys = ["module", "kind", "name", "status", "hip_module", "hip_name", "notes", "cu_loc"]
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(str(r[k]).replace("\t", " ") for k in keys) + "\n")
    with open(os.path.join(HERE, "out", "ffi_plan.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(HERE, "out", "ffi_summary.md"), "w") as f:
        f.write(summarize(rows) + "\n")
    args = sys.argv[1:]
    if not args:
        print(summarize(rows))
        return
    sel = rows
    for a in args:
        sel = [r for r in sel if a in (r["module"], r["status"], r["name"], r["kind"],
                                       r.get("hip_name") or "", r.get("rule") or "",
                                       r.get("hip_module") or "")]
    show = ("status", "kind", "name", "hip_module", "hip_name", "notes")
    if os.environ.get("SIG"):
        show = show + ("cu_sig",)
    for r in sel[: int(os.environ.get("N", "80"))]:
        print("  ".join(f"{str(r.get(k, ''))[:int(os.environ.get('W', '150'))]}" for k in show).replace("\n", " "))
    print(f"[{len(sel)} rows]")


if __name__ == "__main__":
    main()
