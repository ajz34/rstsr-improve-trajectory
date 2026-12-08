"""Lookup names of the generated wrappers vs the symbols of the installed
libraries (`nm -D`): MKL 2026.2 dispatcher, AOCL 6.0.1 LP64 (also used for the
BLIS crate). Absent names are pre-existing gaps of the bound surface; the
migration did not change any name (compare_surface.py).
"""
import re, subprocess, os, sys
def nm(lib):
    out = subprocess.run(["nm", "-D", "--defined-only", lib], capture_output=True, text=True).stdout
    return set(l.split()[-1] for l in out.splitlines() if l.strip())
ROOT = os.path.expanduser("~/rstsr_pack/rstsr-ffi")
os.chdir(ROOT)
home = os.path.expanduser
mkl = nm(home("~/intel/oneapi/mkl/2026.2/lib/libmkl_rt.so"))
aocl_blis = nm(home("~/aocl/6.0.1/gcc/MT/lib_LP64/libblis-mt.so"))
aocl_flame = nm(home("~/aocl/6.0.1/gcc/MT/lib_LP64/libflame.so"))
plan = [("rstsr-mkl-ffi", ["blas", "cblas", "lapack", "lapacke", "service"], mkl),
        ("rstsr-aocl-ffi", ["blis"], aocl_blis), ("rstsr-aocl-ffi", ["flame", "lapack", "lapacke"], aocl_flame),
        ("rstsr-blis-ffi", ["blis_x86_64"], aocl_blis), ("rstsr-blis-ffi", ["flame", "lapack"], aocl_flame)]
for crate, mods, syms in plan:
    for mod in mods:
        s = open(f"{crate}/src/{mod}/ffi_content.rs", encoding="utf8").read()
        names = set(re.findall(r'lookup\("([^"]+)"\)', s))
        ptrs = set(re.findall(r'lookup_ptr\("([^"]+)"\)', s))
        miss = sorted(n for n in names if n not in syms)
        missp = sorted(n for n in ptrs if n not in syms)
        print(f"{crate}/{mod}: function names={len(names)} absent={len(miss)} | data names={len(ptrs)} absent={len(missp)}" + (f" e.g. {miss[:4]}" if miss else "") + (f" data e.g. {missp[:4]}" if missp else ""))
