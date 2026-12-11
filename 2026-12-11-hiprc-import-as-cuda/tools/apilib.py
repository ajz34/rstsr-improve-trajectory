"""Shared helpers for the cudarc <-> hiprc API comparison.

Loads the JSONL inventories produced by `api_scan`, evaluates `cfg(feature =
"..")` chains against a reference feature set, and provides name/index
utilities.
"""
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

# Reference cfg: newest toolkit node of each crate + every module feature.
CUDARC_FEATS = {
    "cuda-13040", "nccl", "cudnn", "cutensor", "cupti", "cufile", "cusolver",
    "cusolvermg", "cusparse", "cufft", "driver", "nvrtc", "cublas", "cublaslt",
    "curand", "nvtx", "runtime", "dynamic-loading", "f16", "std", "cutensor-02006", "nccl-02030", "cudnn-09021",
}
HIPRC_FEATS = {
    "rocm-10020", "hip", "hiprtc", "hipblas", "hipblaslt", "hipfft", "hiptensor",
    "hiprand", "roctx", "rccl", "hipfile", "hipsparselt", "hipsolver", "hipsparse",
    "rocblas", "rocsolver", "miopen", "rocprofiler", "dynamic-loading", "f16",
}


def load(name):
    path = os.path.join(OUT, f"{name}.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f]


# x86_64-unknown-linux-gnu, the machine the study runs on
KNOWN_TARGET = {
    "target_os": "linux",
    "target_arch": "x86_64",
    "target_pointer_width": "64",
    "target_env": "gnu",
    "target_family": "unix",
    "target_vendor": "unknown",
    "target_endian": "little",
    "target_abi": "",
    "target_has_atomic": "64",
}


def cfg_eval(pred, feats):
    """Evaluates a cfg predicate string such as `any(feature = "a", not(feature = "b"))`."""
    pred = pred.strip()
    m = re.fullmatch(r'feature\s*=\s*"([^"]+)"', pred)
    if m:
        return m.group(1) in feats
    m = re.fullmatch(r"(any|all|not)\((.*)\)", pred)
    if m:
        op, inner = m.group(1), m.group(2)
        # split at top-level commas
        parts, depth, cur = [], 0, ""
        for ch in inner:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if ch == "," and depth == 0:
                parts.append(cur)
                cur = ""
            else:
                cur += ch
        if cur.strip():
            parts.append(cur)
        vals = [cfg_eval(p, feats) for p in parts]
        return any(vals) if op == "any" else all(vals) if op == "all" else not vals[0]
    m = re.fullmatch(r'([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"([^"]*)"', pred)
    if m:
        return KNOWN_TARGET.get(m.group(1)) == m.group(2)
    if pred in ("unix",):
        return True
    # `test`, `docsrs`, `miri`, `windows`, `version(..)`, unknown names: off
    return False


def active(rec, feats):
    return all(cfg_eval(c, feats) for c in rec.get("cfg", []))


class Api:
    """Active (reference-cfg) public items of one crate, indexed by module."""

    def __init__(self, name, feats):
        self.name = name
        self.feats = feats
        self.recs = [r for r in load(name) if active(r, feats)]
        # impl blocks carry no visibility of their own; keep them all
        pub = [r for r in self.recs if r["vis"] == "pub" or r["kind"] == "impl"]
        self.pub = pub
        # module path -> list of records declared directly in it
        self.by_mod = defaultdict(list)
        for r in pub:
            self.by_mod[self.module_of(r)].append(r)
        # module path -> exported names (declared + `pub use` aliases)
        self.exports = defaultdict(dict)  # mod -> name -> record
        for r in pub:
            if r["kind"] == "use":
                for alias, orig in r.get("aliases", []):
                    if alias != "*":
                        self.exports[self.module_of(r)].setdefault(alias, r)
            elif r["kind"] not in ("impl", "mod", "macro_call"):
                self.exports[self.module_of(r)].setdefault(self.name_of(r), r)

    @staticmethod
    def module_of(rec):
        p = rec["path"]
        if "::" not in p:
            return ""
        # impl records carry brackets in the last segment
        return p.rsplit("::", 1)[0]

    @staticmethod
    def name_of(rec):
        return rec["path"].rsplit("::", 1)[-1]

    def kinds(self, mod):
        out = defaultdict(list)
        for r in self.by_mod.get(mod, []):
            out[r["kind"]].append(r)
        return out

    def names(self, mod, *kinds):
        if not kinds:
            kinds = ("type", "struct", "enum", "union", "const", "static", "fn", "trait", "macro")
        return {self.name_of(r): r for r in self.by_mod.get(mod, []) if r["kind"] in kinds}


def short(rec):
    return rec["kind"] + " " + rec["path"] + ": " + rec.get("sig", "")[:160]
