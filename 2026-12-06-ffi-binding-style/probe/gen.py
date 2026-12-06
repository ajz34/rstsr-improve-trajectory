#!/usr/bin/env python3
"""Generate N FFI declarations in one of four shapes into SRC_DIR/lib.rs.

usage: gen.py N VARIANT SRC_DIR

VARIANT  shape
v0       plain `extern "C"` block (link mode; generates no code)
v1       today's rstsr-ffi shape: DyLoadLib struct + new() + wrappers
v2       cudarc adapter with the generic `load::<F>` (libloading instantiated
         once per symbol)
v3       the same adapter with one non-generic lookup (`AnyFn` + usize) and a
         per-symbol transmute
v4       per-symbol `AtomicPtr<()>` cache (no OnceLock, no closure) fed by the
         same non-generic lookup; per-symbol transmute

Signatures are deterministic (seed 20261206): 1-9 parameters drawn from nine
C-ish types, four return types, so fn-pointer types are mostly distinct.
The cfg'd link branch of the cudarc adapter is omitted; it is stripped before
codegen and does not affect build artifacts.
"""

import random
import sys
from pathlib import Path

N, VARIANT, OUT = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
RNG = random.Random(20261206)
PT = [
    "*mut f64",
    "*mut f32",
    "std::ffi::c_int",
    "*mut std::ffi::c_int",
    "*mut std::ffi::c_char",
    "std::ffi::c_char",
    "f64",
    "f32",
    "*mut u8",
]
RT = ["", "f64", "f32", "std::ffi::c_int"]
HEAD = (
    "#![allow(non_camel_case_types, non_snake_case, dead_code, unused_variables,"
    " unused_unsafe, clippy::missing_safety_doc)]\n"
)


def make_sig():
    n = RNG.randint(1, 9)
    args = [(f"a{j}", PT[RNG.randrange(len(PT))]) for j in range(n)]
    return args, RT[RNG.randrange(len(RT))]


def ty(args, ret):
    params = ", ".join(f"{name}: {t}" for name, t in args)
    return f"({params})" + (f" -> {ret}" if ret else "")


def ids(args):
    return ", ".join(name for name, _ in args)


SIGS = [make_sig() for _ in range(N)]
out = [HEAD]
if VARIANT == "v0":
    out.append('unsafe extern "C" {\n')
    for i, (args, ret) in enumerate(SIGS):
        out.append(f"    pub fn f_{i}{ty(args, ret)};\n")
    out.append("}\n")
elif VARIANT == "v1":
    out.append(
        "use std::sync::OnceLock;\n\npub struct DyLoadLib {\n"
        "    pub __libraries: Vec<libloading::Library>,\n"
        "    pub __libraries_path: Vec<String>,\n"
    )
    for i, (args, ret) in enumerate(SIGS):
        out.append(f'    pub f_{i}: Option<unsafe extern "C" fn{ty(args, ret)}>,\n')
    out.append(
        "}\nunsafe fn get_symbol<'f, F>(libs: &'f [libloading::Library],"
        " name: &[u8]) -> Option<libloading::Symbol<'f, F>> {\n"
        "    libs.iter().find_map(|lib| unsafe { lib.get(name).ok() })\n"
        "}\nimpl DyLoadLib {\n"
        "    pub unsafe fn new(libs: Vec<libloading::Library>,"
        " libs_path: Vec<String>) -> DyLoadLib {\n"
        "        DyLoadLib {\n"
    )
    for i, _ in enumerate(SIGS):
        out.append(f'            f_{i}: get_symbol(&libs, b"f_{i}\\0").map(|sym| *sym),\n')
    out.append(
        "            __libraries: libs,\n"
        "            __libraries_path: libs_path,\n"
        "        }\n    }\n}\n"
        "pub unsafe fn dyload_lib() -> &'static DyLoadLib {\n"
        "    static LIB: OnceLock<DyLoadLib> = OnceLock::new();\n"
        "    LIB.get_or_init(|| DyLoadLib::new(vec![], vec![]))\n}\n"
    )
    for i, (args, ret) in enumerate(SIGS):
        out.append(
            f'pub unsafe fn f_{i}{ty(args, ret)} {{\n'
            f"    dyload_lib().f_{i}.unwrap()({ids(args)})\n}}\n"
        )
elif VARIANT in ("v2", "v3", "v4"):
    out.append("use std::sync::OnceLock;\n")
    if VARIANT == "v4":
        out.append(
            "use std::sync::atomic::{AtomicPtr, Ordering};\n"
            '#[cfg(feature = "v4")]\ntype AnyFn = unsafe extern "C" fn();\n'
            '#[cfg(feature = "v4")]\nfn lookup(name: &str) -> *mut () {\n'
            "    match unsafe { culib().get::<AnyFn>(name.as_bytes()) } {\n"
            "        Ok(sym) => unsafe { *sym as *mut () },\n"
            '        Err(e) => panic!("Missing symbol {name}: {e}"),\n'
            "    }\n}\n"
        )
    out.append(
        '#[cfg(feature = "v2")]\nfn load<F: Copy>(name: &str) -> F {\n'
        "    unsafe {\n"
        '        *culib().get::<F>(name.as_bytes())\n'
        '            .unwrap_or_else(|e| panic!("Missing symbol {name}: {e}"))\n'
        "    }\n}\n"
        '#[cfg(feature = "v3")]\ntype AnyFn = unsafe extern "C" fn();\n'
        '#[cfg(feature = "v3")]\nfn lookup(name: &str) -> usize {\n'
        "    match unsafe { culib().get::<AnyFn>(name.as_bytes()) } {\n"
        "        Ok(sym) => unsafe { *sym as usize },\n"
        '        Err(e) => panic!("Missing symbol {name}: {e}"),\n'
        "    }\n}\n"
        '#[cfg(feature = "v3")]\nfn load<F: Copy>(name: &str) -> F {\n'
        "    unsafe { std::mem::transmute_copy::<usize, F>(&lookup(name)) }\n}\n"
    )
    out.append(
        "pub unsafe fn culib() -> &'static libloading::Library {\n"
        "    static LIB: OnceLock<libloading::Library> = OnceLock::new();\n"
        '    LIB.get_or_init(|| panic!("no library in this probe"))\n}\n'
    )
    for i, (args, ret) in enumerate(SIGS):
        if VARIANT == "v4":
            out.append(
                f'pub unsafe fn f_{i}{ty(args, ret)} {{\n'
                f'    type _F = unsafe extern "C" fn{ty(args, ret)};\n'
                "    static _S: AtomicPtr<()> ="
                " AtomicPtr::new(core::ptr::null_mut());\n"
                "    let mut _p = _S.load(Ordering::Acquire);\n"
                "    if _p.is_null() {\n"
                f'        _p = lookup("f_{i}");\n'
                "        _S.store(_p, Ordering::Release);\n"
                "    }\n"
                "    let _f: _F = unsafe { core::mem::transmute(_p) };\n"
                f"    _f({ids(args)})\n}}\n"
            )
            continue
        out.append(
            f'pub unsafe fn f_{i}{ty(args, ret)} {{\n'
            f'    type _F = unsafe extern "C" fn{ty(args, ret)};\n'
            "    static _S: OnceLock<_F> = OnceLock::new();\n"
            f'    let _f = _S.get_or_init(|| unsafe {{ load::<_F>("f_{i}") }});\n'
            f"    _f({ids(args)})\n}}\n"
        )
else:
    sys.exit(f"unknown variant {VARIANT!r}")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "lib.rs").write_text("".join(out))
