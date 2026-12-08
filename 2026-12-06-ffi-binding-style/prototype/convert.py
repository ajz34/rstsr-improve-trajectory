#!/usr/bin/env python3
"""Convert generated rstsr-ffi modules into the unified cudarc-style form.

Prototype for the 2026-12-06-ffi-binding-style grill. Copies crates out of an
rstsr-ffi checkout into a scratch workspace and rewrites every generated
module (`ffi_base.rs` + `ffi_extern.rs` + `dyload_*.rs` + template `mod.rs`)
as one `mod.rs`: non-function items as bindgen wrote them, then one
`pub unsafe fn` adapter per function (lazy per-symbol lookup behind feature
`dynamic-loading`, a nested `extern "C"` block otherwise) and one accessor
per data global. The per-module loader keeps today's semantics: every
candidate library that loads is kept and searched in order.

usage: convert.py RSTSR_FFI_CHECKOUT DEST_WORKSPACE CRATE [CRATE ...]
The checkout is only read. Reuses `util_dyload.py` from the checkout.
"""

import re
import shutil
import sys
from pathlib import Path

FEATURE = "dynamic-loading"
GENERATED = ["ffi_base.rs", "ffi_extern.rs", "dyload_struct.rs", "dyload_initializer.rs", "dyload_compatible.rs"]
ALLOW = (
    "#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code,"
    " unused_variables, unused_unsafe, unused_imports)]\n"
    "#![allow(clippy::missing_safety_doc, clippy::type_complexity, clippy::too_many_arguments)]\n"
)

LOADER = """#[cfg(feature = "{feature}")]
mod __loader {{
    use super::*;
    use libloading::Library;
    use std::fmt::Debug;
    use std::path::PathBuf;
    use std::sync::OnceLock;
{extra_uses}
{consts}

    // every candidate that loads, in order; the first library defining a symbol wins
    static _LIBS: OnceLock<Vec<(Library, String)>> = OnceLock::new();

{candidates}

{panic_no_lib}

    unsafe fn libs() -> &'static [(Library, String)] {{
        _LIBS.get_or_init(|| {{
            let candidates = get_lib_candidates();
            let (mut libs, mut err_msg) = (vec![], String::new());
            for candidate in candidates {{
                match unsafe {{ Library::new(&candidate) }} {{
                    Ok(lib) => libs.push((lib, candidate)),
                    Err(e) => err_msg.push_str(&format!("Failed to load `{{candidate}}`: {{e}}\n")),
                }}
            }}
            if libs.is_empty() {{
                panic_no_lib_found(&get_lib_candidates(), &err_msg);
            }}
            libs
        }})
    }}

    /// Paths of the libraries loaded so far; empty before the first lookup.
    pub fn loaded_library_paths() -> Vec<&'static str> {{
        _LIBS.get().map(|libs| libs.iter().map(|(_, path)| path.as_str()).collect()).unwrap_or_default()
    }}

    pub unsafe fn lookup(name: &str) -> *mut () {{
        type AnyFn = unsafe extern "C" fn();
        for (lib, _) in libs() {{
            if let Ok(sym) = unsafe {{ lib.get::<AnyFn>(name.as_bytes()) }} {{
                return unsafe {{ *sym as *mut () }};
            }}
        }}
        panic!(
            "Missing symbol `{{name}}` in `{{LIB_NAME_LINK}}` (module `{{MOD_NAME}}`). Loaded: {{:?}}",
            loaded_library_paths()
        )
    }}

    pub unsafe fn lookup_ptr(name: &str) -> *mut core::ffi::c_void {{
        for (lib, _) in libs() {{
            if let Ok(sym) = unsafe {{ lib.get::<*mut core::ffi::c_void>(name.as_bytes()) }} {{
                return *sym;
            }}
        }}
        panic!(
            "Missing symbol `{{name}}` in `{{LIB_NAME_LINK}}` (module `{{MOD_NAME}}`). Loaded: {{:?}}",
            loaded_library_paths()
        )
    }}
}}

#[cfg(feature = "{feature}")]
pub use __loader::loaded_library_paths;
#[cfg(feature = "{feature}")]
use __loader::{{lookup, lookup_ptr}};

#[cfg(feature = "{feature}")]
use std::sync::atomic::{{AtomicPtr, Ordering}};
"""


def parse(text):
    from tree_sitter import Language, Parser
    import tree_sitter_rust

    parser = Parser(Language(tree_sitter_rust.language()))
    return parser.parse(bytes(text.replace('unsafe extern "C"', 'extern "C"'), "utf8"))


def preceding(node, types=("attribute_item",)):
    """Texts of the attribute nodes directly preceding `node`, in order."""
    out = []
    sib = node.prev_sibling
    while sib is not None and sib.type in types:
        out.insert(0, sib.text.decode("utf8"))
        sib = sib.prev_sibling
    return out


def split_attrs(attrs):
    """(cfg attrs, link_name attrs, [symbol]) — a symbol carries its cfg condition if any."""
    cfgs, links, symbols = [], [], []
    for attr in attrs:
        m = re.fullmatch(r'#\[link_name = "(?:\\u\{1\}_)?([^"]+)"\]', attr)
        if m:
            links.append(attr)
            symbols.append((None, m.group(1)))
            continue
        m = re.fullmatch(r'#\[cfg_attr\((.+?), link_name = "(?:\\u\{1\}_)?([^"]+)"\)\]', attr)
        if m:
            links.append(attr)
            symbols.append((m.group(1), m.group(2)))
            continue
        if attr.startswith(("#[cfg(", "#[cfg_attr(")):
            cfgs.append(attr)
    return cfgs, links, symbols


def function_adapter(node, block_cfgs):
    from util_dyload import dyload_fn_split

    d = dyload_fn_split(node)
    cfgs, links, symbols = split_attrs(preceding(node))
    cfgs = block_cfgs + [a for a in d["cfg_attributes"] if a not in cfgs] + cfgs
    ident = d["identifier"].text.decode("utf8")
    # a Rust `fn` cannot be variadic: the wrapper takes the named parameters only
    params = re.sub(r",\s*\.\.\.\)\s*$", ")", d["parameters"].text.decode("utf8"))
    variadic = params != d["parameters"].text.decode("utf8")
    extern_params = d["parameters"].text.decode("utf8")
    args = ", ".join(n.children[0].text.decode("utf8") for n in d["parameters"].children if n.type == "parameter")
    ret = "" if d["return_type"] is None else " -> " + d["return_type"].text.decode("utf8")
    vis = "" if d["visibility_modifier"] is None else d["visibility_modifier"].text.decode("utf8") + " "

    if not symbols:
        names = [f'_p = unsafe {{ lookup("{ident}") }};']
    elif len(symbols) == 1 and symbols[0][0] is None:
        names = [f'_p = unsafe {{ lookup("{symbols[0][1]}") }};']
    else:
        names = [f'#[cfg({cond})]\n            _p = unsafe {{ lookup("{sym}") }};' for cond, sym in symbols]
    call = f"unsafe {{ _f({args}) }}"
    call = call if d["return_type"] is not None else call + ";"
    ext = "unsafe extern \"C\""
    lines = "".join(a + "\n" for a in cfgs)
    return (
        f'{lines}{vis}unsafe fn {ident}{params}{ret} {{\n'
        f'    #[cfg(feature = "{FEATURE}")]\n    {{\n'
        f'        type _F = {ext} fn{params}{ret};\n'
        '        static _S: AtomicPtr<()> = AtomicPtr::new(core::ptr::null_mut());\n'
        '        let mut _p = _S.load(Ordering::Acquire);\n'
        '        if _p.is_null() {\n'
        f'            {"\n            ".join(names)}\n'
        '            _S.store(_p, Ordering::Release);\n'
        '        }\n'
        '        let _f: _F = unsafe { core::mem::transmute(_p) };\n'
        f'        {call}\n'
        '    }\n'
        f'    #[cfg(not(feature = "{FEATURE}"))]\n    {{\n'
        + "".join("        " + a + "\n" for a in links)
        + '        extern "C" {\n'
        f'            fn {ident}{extern_params}{ret};\n'
        '        }\n'
        f'        unsafe {{ {ident}({args}) }}' + ("" if d["return_type"] is not None else ";") + "\n"
        '    }\n'
        '}\n'
    )


STATIC = re.compile(r'static\s+(?:mut\s+)?(?P<id>\w+)\s*:\s*(?P<ty>[^;]+);', re.S)
VIS = re.compile(r'^\s*(?P<vis>pub(?:\([^)]*\))?)?\s*static\b')


def static_accessor(node, block_cfgs):
    text = node.text.decode("utf8")
    cfgs, links, symbols = split_attrs(preceding(node))
    cfgs = block_cfgs + cfgs
    st = STATIC.search(text)
    vis = VIS.match(text).group("vis")
    vis = "" if vis is None else vis + " "
    ident, ty = st.group("id"), st.group("ty").strip()
    sym = ident if not symbols else symbols[0][1]
    lines = "".join(a + "\n" for a in cfgs)
    return (
        f'{lines}{vis}unsafe fn {ident}() -> *mut {ty} {{\n'
        f'    #[cfg(feature = "{FEATURE}")]\n    {{\n'
        f'        (unsafe {{ lookup_ptr("{sym}") }}) as *mut {ty}\n'
        '    }\n'
        f'    #[cfg(not(feature = "{FEATURE}"))]\n    {{\n'
        + "".join("        " + a + "\n" for a in links)
        + '        extern "C" {\n'
        f'            static mut {ident}: {ty};\n'
        '        }\n'
        f'        unsafe {{ core::ptr::addr_of_mut!({ident}) }}\n'
        '    }\n'
        '}\n'
    )


def strip_header(text):
    """Drop the generated `//!` header; hoist inner attributes to the top."""
    lines = text.splitlines(keepends=True)
    body = []
    hoisted = []
    for line in lines:
        s = line.strip()
        if not body and (s.startswith("//!") or not s):
            continue
        if not body and s.startswith("#!["):
            hoisted.append(line)
            continue
        body.append(line)
    return "".join(hoisted), "".join(body).lstrip("\n")


def extract_fn(text, signature):
    lines = text.splitlines()
    pattern = re.compile(r"\bfn\s+" + re.escape(signature) + r"\s*(<[^>]*>)?\s*\(")
    for i, line in enumerate(lines):
        if pattern.search(line):
            indent = " " * (len(line) - len(line.lstrip()))
            out = [line]
            for more in lines[i + 1:]:
                out.append(more)
                if more == indent + "}":
                    return "\n".join(out)
    raise SystemExit(f"function `{signature}` not found")


def find_fn(texts, signature):
    for text in texts:
        try:
            return extract_fn(text, signature)
        except SystemExit:
            continue
    raise SystemExit(f"function `{signature}` not found in {texts[0][:60]!r}...")


def convert_module(module_dir, crate_lib):
    """`crate_lib` is the crate's lib.rs text: openblas and mkl keep the candidate
    logic and the `LIB_NAME*` constants there instead of in the module template."""
    template = (module_dir / "mod.rs").read_text(encoding="utf8")
    base = (module_dir / "ffi_base.rs").read_text(encoding="utf8")
    extern_src = (module_dir / "ffi_extern.rs").read_text(encoding="utf8")

    consts, seen = [], set()
    for line in (template + crate_lib).splitlines():
        m = re.match(r'\s*(?:pub(?:\(crate\))? )?const (MOD_NAME|CRATE_NAME|LIB_NAME|LIB_NAME_SHOW|LIB_NAME_LINK): &str', line)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            consts.append(f"    pub const {line.strip().split('const ', 1)[1]}")
    consts = "\n".join(consts)
    candidates = find_fn([template, crate_lib], "get_lib_candidates")
    panic_no_lib = find_fn([template, crate_lib], "panic_no_lib_found")
    # imports a template places next to its candidate logic (e.g. blis_types);
    # the crate-level candidate module of openblas/mkl is inlined, not imported
    extra_uses = "".join(
        f"    {line.strip()}\n" for line in template.splitlines()
        if line.strip().startswith("use ")
        and not line.strip().startswith(("use super::*", "use libloading::", "use std::fmt::Debug",
                                         "use std::sync::OnceLock", "use crate::get_lib_candidates"))
    )
    reindent = lambda block: "\n".join("    " + l if l else l for l in block.splitlines())

    tree = parse(extern_src)
    root = tree.root_node
    src = extern_src.replace('unsafe extern "C"', 'extern "C"')
    pieces, pos, stats = [], 0, {"fn": 0, "static": 0}
    for block in [n for n in root.children if n.type == "foreign_mod_item"]:
        block_cfgs = [a for a in preceding(block) if a.startswith(("#[cfg(", "#[cfg_attr("))]
        pieces.append(src[pos:block.start_byte])
        items = [n for n in block.children[-1].children if n.type in ("function_signature_item", "static_item")]
        for n in items:
            if n.type == "static_item":
                pieces.append(static_accessor(n, block_cfgs))
                stats["static"] += 1
            else:
                pieces.append(function_adapter(n, block_cfgs))
                stats["fn"] += 1
        pos = block.end_byte
    pieces.append(src[pos:])
    _, extern_rest = strip_header("".join(pieces))
    extern_rest = extern_rest.replace("use super::*;\n", "")

    base_attrs, base_body = strip_header(base)
    header = (
        f"//! Bindings of `{module_dir.name}` — generated automatically; do not edit.\n"
        "//!\n"
        "//! Functions are `unsafe` wrappers: with feature `dynamic-loading` each symbol is\n"
        "//! looked up lazily in this module's library, otherwise the linked symbol is called.\n\n"
    )
    out = header + base_attrs + ALLOW + "\n" + base_body.rstrip("\n") + "\n\n"
    out += LOADER.format(feature=FEATURE, consts=consts, extra_uses=extra_uses,
                         candidates=reindent(candidates), panic_no_lib=reindent(panic_no_lib))
    out += "\n" + extern_rest.lstrip("\n")
    (module_dir / "mod.rs").write_text(out, encoding="utf8")
    for name in GENERATED:
        (module_dir / name).unlink()
    return stats


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    checkout, dest, crates = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:]
    sys.path.insert(0, str(checkout))

    if not (dest / "Cargo.toml").exists():
        dest.mkdir(parents=True, exist_ok=True)
        root = (checkout / "Cargo.toml").read_text(encoding="utf8")
        members = "\n".join(f'    "{c}",' for c in ["rstsr-cblas-base"] + crates)
        root = re.sub(r"members = \[.*?\]", f"members = [\n{members}\n]", root, flags=re.S)
        (dest / "Cargo.toml").write_text(root, encoding="utf8")
        shutil.copy(checkout / "rust-toolchain.toml", dest / "rust-toolchain.toml")
        shutil.copytree(checkout / "rstsr-cblas-base", dest / "rstsr-cblas-base",
                        ignore=shutil.ignore_patterns("target"))
    for crate in crates:
        crate_dir = dest / crate
        if crate_dir.exists():
            shutil.rmtree(crate_dir)
        shutil.copytree(checkout / crate, crate_dir, ignore=shutil.ignore_patterns("target"))
        manifest = crate_dir / "Cargo.toml"
        manifest.write_text(
            manifest.read_text(encoding="utf8").rstrip("\n") + f'\n{FEATURE} = ["dep:libloading"]\n',
            encoding="utf8",
        )
        crate_lib = (crate_dir / "src" / "lib.rs").read_text(encoding="utf8")
        total = {"fn": 0, "static": 0}
        for module_dir in sorted((crate_dir / "src").iterdir()):
            if module_dir.is_dir() and (module_dir / "ffi_extern.rs").exists():
                stats = convert_module(module_dir, crate_lib)
                for k in total:
                    total[k] += stats[k]
                print(f"{crate}/{module_dir.name}: {stats['fn']} functions, {stats['static']} data globals")
        print(f"{crate}: {total['fn']} functions, {total['static']} data globals")


if __name__ == "__main__":
    main()
