//! Public-API inventory scanner: walks a crate's module tree from `src/lib.rs`
//! and emits one JSON record per item (JSONL) for offline API comparison.
//!
//! Usage: `api_scan <path/to/src> > out.jsonl`
//!
//! No cfg evaluation and no macro expansion: every item is recorded together
//! with its `cfg` chain (module-level and item-level predicates as written).

use proc_macro2::{Delimiter, Spacing, TokenStream, TokenTree};
use quote::ToTokens;
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use syn::spanned::Spanned;
use syn::{Expr, File, Item, TraitBound, Type};

#[derive(Serialize)]
struct Rec {
    path: String,
    kind: &'static str,
    vis: &'static str,
    loc: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    cfg: Vec<String>,
    #[serde(skip_serializing_if = "String::is_empty")]
    sig: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    self_ty: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    trait_ty: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    fields: Vec<(String, String)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    aliases: Vec<(String, String)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    items: Vec<Rec>,
}

struct Scanner {
    root: PathBuf,
    out: Vec<Rec>,
}

/// Collapses the line wrapping prettyplease applies at 89 columns.
fn oneline(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn unparse(items: Vec<Item>) -> String {
    let file = File {
        shebang: None,
        attrs: vec![],
        items,
    };
    prettyplease::unparse(&file)
}

/// prettyplease only exposes `unparse(&File)`: each fragment is wrapped in a
/// throwaway item and the wrapper text is stripped again.
fn ty(t: &Type) -> String {
    let src = unparse(vec![Item::Type(syn::ItemType {
        attrs: vec![],
        vis: syn::Visibility::Inherited,
        type_token: Default::default(),
        ident: syn::Ident::new("_T", t.span()),
        generics: Default::default(),
        eq_token: Default::default(),
        ty: Box::new(t.clone()),
        semi_token: Default::default(),
    })]);
    let s = oneline(&src);
    s.strip_prefix("type _T = ")
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(&s)
        .trim()
        .to_string()
}

fn expr(e: &Expr) -> String {
    let src = unparse(vec![Item::Const(syn::ItemConst {
        attrs: vec![],
        vis: syn::Visibility::Inherited,
        const_token: Default::default(),
        ident: syn::Ident::new("_E", e.span()),
        generics: Default::default(),
        colon_token: Default::default(),
        ty: Box::new(syn::parse_quote!(())),
        eq_token: Default::default(),
        expr: Box::new(e.clone()),
        semi_token: Default::default(),
    })]);
    let s = oneline(&src);
    s.strip_prefix("const _E: () = ")
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(&s)
        .trim()
        .to_string()
}

fn generics(g: &syn::Generics) -> String {
    if g.params.is_empty() && g.where_clause.is_none() {
        return String::new();
    }
    let src = unparse(vec![Item::Struct(syn::ItemStruct {
        attrs: vec![],
        vis: syn::Visibility::Inherited,
        struct_token: Default::default(),
        ident: syn::Ident::new("_S", g.span()),
        generics: g.clone(),
        fields: syn::Fields::Unit,
        semi_token: Some(Default::default()),
    })]);
    let s = oneline(&src);
    s.strip_prefix("struct _S")
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(&s)
        .trim()
        .trim_end_matches(',')
        .to_string()
}

/// Normalises a token stream that is known to be a path (`a::b::c<T>`).
fn path_str(ts: TokenStream) -> String {
    let mut out = String::new();
    let toks: Vec<TokenTree> = ts.into_iter().collect();
    for (i, t) in toks.iter().enumerate() {
        let s = match t {
            TokenTree::Ident(id) => id.to_string(),
            TokenTree::Literal(l) => l.to_string(),
            TokenTree::Punct(p) => p.as_char().to_string(),
            TokenTree::Group(g) => {
                let (o, c) = delim(g.delimiter());
                format!("{o}{}{c}", path_str(g.stream()))
            }
        };
        if i > 0 {
            let prev = &toks[i - 1];
            let glue = match prev {
                TokenTree::Punct(p) => {
                    p.spacing() == Spacing::Joint || matches!(p.as_char(), ':' | '<' | '&' | '*' | '(')
                }
                _ => false,
            };
            let starts_punct = s.starts_with(|c: char| matches!(c, ',' | '>' | ';' | ':' | ')' | ']'));
            if !glue && !starts_punct {
                out.push(' ');
            }
        }
        out.push_str(&s);
    }
    out
}

fn delim(d: Delimiter) -> (&'static str, &'static str) {
    match d {
        Delimiter::Parenthesis => ("(", ")"),
        Delimiter::Bracket => ("[", "]"),
        Delimiter::Brace => ("{ ", " }"),
        Delimiter::None => ("", ""),
    }
}

fn vis(v: &syn::Visibility) -> &'static str {
    match v {
        syn::Visibility::Public(_) => "pub",
        syn::Visibility::Inherited => "",
        syn::Visibility::Restricted(r) => {
            if r.path.segments.len() == 1 && r.path.segments[0].ident == "crate" {
                "pub(crate)"
            } else if r.path.segments.len() == 1 && r.path.segments[0].ident == "super" {
                "pub(super)"
            } else {
                "pub(in)"
            }
        }
    }
}

fn cfgs(attrs: &[syn::Attribute]) -> Vec<String> {
    attrs
        .iter()
        .filter(|a| a.path().is_ident("cfg"))
        .map(|a| {
            let ts = a.parse_args::<TokenStream>().unwrap_or_default();
            let s = syn::parse2::<Expr>(ts)
                .map(|e| expr(&e))
                .unwrap_or_else(|_| path_str(a.to_token_stream()));
            s
        })
        .collect()
}

fn repr(attrs: &[syn::Attribute]) -> String {
    attrs
        .iter()
        .filter(|a| a.path().is_ident("repr"))
        .map(|a| {
            let inner = a
                .parse_args::<TokenStream>()
                .unwrap_or_default()
                .to_string()
                .replace(' ', "");
            format!("#[repr({inner})] ")
        })
        .collect()
}

fn bound(b: &TraitBound) -> String {
    let mut s = String::new();
    if matches!(b.modifier, syn::TraitBoundModifier::Maybe(_)) {
        s.push('?');
    }
    if let Some(l) = &b.lifetimes {
        let lts: Vec<String> = l
            .lifetimes
            .iter()
            .map(|g| match g {
                syn::GenericParam::Lifetime(lp) => lp.lifetime.to_string(),
                _ => String::new(),
            })
            .collect();
        s.push_str(&format!("for<{}> ", lts.join(", ")));
    }
    s.push_str(&path_str(b.path.to_token_stream()));
    s
}

fn fn_sig(sig: &syn::Signature) -> String {
    let mut s = String::new();
    if sig.constness.is_some() {
        s.push_str("const ");
    }
    if sig.asyncness.is_some() {
        s.push_str("async ");
    }
    if sig.unsafety.is_some() {
        s.push_str("unsafe ");
    }
    if let Some(abi) = &sig.abi {
        s.push_str("extern ");
        if let Some(name) = &abi.name {
            s.push_str(&name.value());
            s.push(' ');
        }
    }
    s.push_str("fn ");
    s.push_str(&sig.ident.to_string());
    s.push_str(&generics(&sig.generics));
    s.push('(');
    let mut parts: Vec<String> = Vec::new();
    for arg in &sig.inputs {
        parts.push(match arg {
            syn::FnArg::Receiver(r) => {
                let mut rs = String::new();
                if let Some((_, lt)) = &r.reference {
                    rs.push('&');
                    if let Some(l) = lt {
                        rs.push_str(&l.to_string());
                    }
                    rs.push(' ');
                }
                if r.mutability.is_some() {
                    rs.push_str("mut ");
                }
                rs.push_str("self");
                if r.colon_token.is_some() {
                    rs.push_str(": ");
                    rs.push_str(&ty(&r.ty));
                }
                rs
            }
            syn::FnArg::Typed(p) => {
                if matches!(&*p.pat, syn::Pat::Rest(_)) {
                    "...".to_string()
                } else {
                    format!("{}: {}", path_str(p.pat.to_token_stream()), ty(&p.ty))
                }
            }
        });
    }
    s.push_str(&parts.join(", "));
    s.push(')');
    if let syn::ReturnType::Type(_, t) = &sig.output {
        s.push_str(" -> ");
        s.push_str(&ty(t));
    }
    s
}

/// Strips crate-relative prefixes (`crate::`, `self::`, `::core::ffi::`) that
/// carry no information for a cross-crate comparison.
fn strip_prefix(s: &str) -> String {
    let s = s.strip_prefix("crate :: ").unwrap_or(s);
    let s = s.strip_prefix("self :: ").unwrap_or(s);
    let s = s.strip_prefix(":: core :: ffi :: ").unwrap_or(s);
    let s = s.strip_prefix(":: std :: os :: raw :: ").unwrap_or(s);
    s.to_string()
}

fn use_tree(tree: &syn::UseTree, prefix: &str, out: &mut Vec<(String, String)>) {
    match tree {
        syn::UseTree::Path(p) => use_tree(&p.tree, &format!("{prefix}{}::", p.ident), out),
        syn::UseTree::Name(n) => out.push((
            n.ident.to_string(),
            strip_prefix(prefix) + &n.ident.to_string(),
        )),
        syn::UseTree::Rename(r) => out.push((
            r.rename.to_string(),
            strip_prefix(prefix) + &r.ident.to_string(),
        )),
        syn::UseTree::Glob(_) => out.push(("*".into(), strip_prefix(prefix) + "*")),
        syn::UseTree::Group(g) => {
            for t in &g.items {
                use_tree(t, prefix, out);
            }
        }
    }
}

fn path_attr(attrs: &[syn::Attribute]) -> Option<String> {
    attrs.iter().find_map(|a| {
        if a.path().is_ident("path") {
            a.parse_args::<syn::LitStr>().ok().map(|l| l.value())
        } else {
            None
        }
    })
}

fn join(modpath: &str, name: &str) -> String {
    if modpath.is_empty() {
        name.to_string()
    } else {
        format!("{modpath}::{name}")
    }
}

fn members(items: &[syn::ImplItem], base: &str, chain: &[String], loc: &str) -> Vec<Rec> {
    items
        .iter()
        .filter_map(|it| match it {
            syn::ImplItem::Fn(f) => Some(Rec {
                path: join(base, &f.sig.ident.to_string()),
                kind: "fn",
                vis: vis(&f.vis),
                loc: loc.to_string(),
                cfg: [chain, cfgs(&f.attrs).as_slice()].concat(),
                sig: fn_sig(&f.sig),
                self_ty: String::new(),
                trait_ty: String::new(),
                fields: vec![],
                aliases: vec![],
                items: vec![],
            }),
            syn::ImplItem::Const(c) => Some(Rec {
                path: join(base, &c.ident.to_string()),
                kind: "const",
                vis: vis(&c.vis),
                loc: loc.to_string(),
                cfg: [chain, cfgs(&c.attrs).as_slice()].concat(),
                sig: format!("const {}: {}", c.ident, ty(&c.ty)),
                self_ty: String::new(),
                trait_ty: String::new(),
                fields: vec![],
                aliases: vec![],
                items: vec![],
            }),
            syn::ImplItem::Type(t) => Some(Rec {
                path: join(base, &t.ident.to_string()),
                kind: "type",
                vis: vis(&t.vis),
                loc: loc.to_string(),
                cfg: [chain, cfgs(&t.attrs).as_slice()].concat(),
                sig: format!("type {}", t.ident),
                self_ty: String::new(),
                trait_ty: String::new(),
                fields: vec![],
                aliases: vec![],
                items: vec![],
            }),
            _ => None,
        })
        .collect()
}

fn trait_members(items: &[syn::TraitItem], base: &str, chain: &[String], loc: &str) -> Vec<Rec> {
    items
        .iter()
        .filter_map(|it| match it {
            syn::TraitItem::Fn(f) => Some(Rec {
                path: join(base, &f.sig.ident.to_string()),
                kind: "fn",
                vis: "pub",
                loc: loc.to_string(),
                cfg: [chain, cfgs(&f.attrs).as_slice()].concat(),
                sig: fn_sig(&f.sig),
                self_ty: String::new(),
                trait_ty: String::new(),
                fields: vec![],
                aliases: vec![],
                items: vec![],
            }),
            syn::TraitItem::Const(c) => Some(Rec {
                path: join(base, &c.ident.to_string()),
                kind: "const",
                vis: "pub",
                loc: loc.to_string(),
                cfg: [chain, cfgs(&c.attrs).as_slice()].concat(),
                sig: format!("const {}: {}", c.ident, ty(&c.ty)),
                self_ty: String::new(),
                trait_ty: String::new(),
                fields: vec![],
                aliases: vec![],
                items: vec![],
            }),
            syn::TraitItem::Type(t) => {
                let mut ts = TokenStream::new();
                for b in &t.bounds {
                    b.to_tokens(&mut ts);
                    ts.extend(quote::quote!(+));
                }
                Some(Rec {
                    path: join(base, &t.ident.to_string()),
                    kind: "type",
                    vis: "pub",
                    loc: loc.to_string(),
                    cfg: [chain, cfgs(&t.attrs).as_slice()].concat(),
                    sig: format!("type {}{}", t.ident, path_str(ts).replace(" +", "+")),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields: vec![],
                    aliases: vec![],
                    items: vec![],
                })
            }
            _ => None,
        })
        .collect()
}

fn fields_of(fs: &syn::FieldsNamed) -> Vec<(String, String)> {
    fs.named
        .iter()
        .map(|f| {
            let name = f.ident.as_ref().map(|i| i.to_string()).unwrap_or_default();
            let cfg = cfgs(&f.attrs);
            let name = if cfg.is_empty() { name } else { format!("{name} #[cfg({})]", cfg.join(";")) };
            (name, ty(&f.ty))
        })
        .collect()
}

impl Scanner {
    fn scan_file(&mut self, file: &Path, modpath: &str, chain: &[String]) {
        let src = fs::read_to_string(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let ast: File = syn::parse_file(&src).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let is_root = file.file_name().map(|n| matches!(n.to_str(), Some("mod.rs" | "lib.rs" | "main.rs")))
            .unwrap_or(false);
        let dir = if is_root {
            file.parent().unwrap().to_path_buf()
        } else {
            file.with_extension("")
        };
        for item in &ast.items {
            self.scan_item(item, &dir, file, modpath, chain);
        }
    }

    fn loc(&self, file: &Path, span: proc_macro2::Span) -> String {
        let rel = file.strip_prefix(&self.root.parent().unwrap()).unwrap_or(file);
        format!("{}:{}", rel.display(), span.start().line)
    }

    fn rec(&mut self, r: Rec) {
        self.out.push(r);
    }

    fn scan_item(&mut self, item: &Item, dir: &Path, file: &Path, modpath: &str, chain: &[String]) {
        let mut cfg = chain.to_vec();
        let attrs = match item {
            Item::Mod(i) => &i.attrs,
            Item::Use(i) => &i.attrs,
            Item::Type(i) => &i.attrs,
            Item::Struct(i) => &i.attrs,
            Item::Enum(i) => &i.attrs,
            Item::Union(i) => &i.attrs,
            Item::Const(i) => &i.attrs,
            Item::Static(i) => &i.attrs,
            Item::Fn(i) => &i.attrs,
            Item::Trait(i) => &i.attrs,
            Item::Impl(i) => &i.attrs,
            Item::ForeignMod(i) => &i.attrs,
            Item::Macro(i) => &i.attrs,
            _ => &[][..],
        };
        let own = cfgs(attrs);
        cfg.extend(own.iter().cloned());
        let loc = self.loc(file, item.span());
        match item {
            Item::Mod(m) => {
                let full = join(modpath, &m.ident.to_string());
                self.rec(Rec {
                    path: full.clone(),
                    kind: "mod",
                    vis: vis(&m.vis),
                    loc: loc.clone(),
                    cfg: cfg.clone(),
                    sig: String::new(),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields: vec![],
                    aliases: vec![],
                    items: vec![],
                });
                if let Some((_, items)) = &m.content {
                    for it in items {
                        self.scan_item(it, dir, file, &full, &cfg);
                    }
                } else if let Some(p) = self.resolve_mod(dir, m) {
                    self.scan_file(&p, &full, &cfg);
                } else {
                    eprintln!("WARN: unresolved module {full}");
                }
            }
            Item::Use(u) => {
                let mut al = Vec::new();
                use_tree(&u.tree, "", &mut al);
                self.rec(Rec {
                    path: format!("{modpath}::[use]"),
                    kind: "use",
                    vis: vis(&u.vis),
                    loc,
                    cfg: cfg.clone(),
                    sig: String::new(),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields: vec![],
                    aliases: al,
                    items: vec![],
                });
            }
            Item::Type(t) => {
                let name = t.ident.to_string();
                self.rec(Rec {
                    path: join(modpath, &name),
                    kind: "type",
                    vis: vis(&t.vis),
                    loc,
                    cfg: cfg.clone(),
                    sig: format!(
                        "type {name}{} = {}",
                        generics(&t.generics),
                        ty(&t.ty)
                    ),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields: vec![],
                    aliases: vec![],
                    items: vec![],
                });
            }
            Item::Struct(s) => {
                let name = s.ident.to_string();
                let (fields, tail) = match &s.fields {
                    syn::Fields::Named(f) => (fields_of(f), " {..}"),
                    syn::Fields::Unit => (vec![], ""),
                    syn::Fields::Unnamed(f) => (
                        f.unnamed
                            .iter()
                            .map(|x| (String::new(), ty(&x.ty)))
                            .collect(),
                        "(..)",
                    ),
                };
                self.rec(Rec {
                    path: join(modpath, &name),
                    kind: "struct",
                    vis: vis(&s.vis),
                    loc,
                    cfg: cfg.clone(),
                    sig: format!(
                        "{}struct {name}{}{tail}",
                        repr(&s.attrs),
                        generics(&s.generics)
                    ),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields,
                    aliases: vec![],
                    items: vec![],
                });
            }
            Item::Union(u) => {
                let name = u.ident.to_string();
                self.rec(Rec {
                    path: join(modpath, &name),
                    kind: "union",
                    vis: vis(&u.vis),
                    loc,
                    cfg: cfg.clone(),
                    sig: format!("{}union {name} {{..}}", repr(&u.attrs)),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields: fields_of(&u.fields),
                    aliases: vec![],
                    items: vec![],
                });
            }
            Item::Enum(e) => {
                let name = e.ident.to_string();
                let variants = e
                    .variants
                    .iter()
                    .map(|v| {
                        let d = v
                            .discriminant
                            .as_ref()
                            .map(|(_, ex)| expr(ex))
                            .unwrap_or_default();
                        (v.ident.to_string(), d)
                    })
                    .collect();
                self.rec(Rec {
                    path: join(modpath, &name),
                    kind: "enum",
                    vis: vis(&e.vis),
                    loc,
                    cfg: cfg.clone(),
                    sig: format!("{}enum {name}", repr(&e.attrs)),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields: variants,
                    aliases: vec![],
                    items: vec![],
                });
            }
            Item::Const(c) => {
                let name = c.ident.to_string();
                self.rec(Rec {
                    path: join(modpath, &name),
                    kind: "const",
                    vis: vis(&c.vis),
                    loc,
                    cfg: cfg.clone(),
                    sig: format!(
                        "const {name}: {} = {}",
                        ty(&c.ty),
                        expr(&c.expr)
                    ),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields: vec![],
                    aliases: vec![],
                    items: vec![],
                });
            }
            Item::Static(s) => {
                let name = s.ident.to_string();
                let m = if matches!(s.mutability, syn::StaticMutability::Mut(_)) { "mut " } else { "" };
                self.rec(Rec {
                    path: join(modpath, &name),
                    kind: "static",
                    vis: vis(&s.vis),
                    loc,
                    cfg: cfg.clone(),
                    sig: format!("static {m}{name}: {}", ty(&s.ty)),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields: vec![],
                    aliases: vec![],
                    items: vec![],
                });
            }
            Item::Fn(f) => {
                let name = f.sig.ident.to_string();
                self.rec(Rec {
                    path: join(modpath, &name),
                    kind: "fn",
                    vis: vis(&f.vis),
                    loc,
                    cfg: cfg.clone(),
                    sig: fn_sig(&f.sig),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields: vec![],
                    aliases: vec![],
                    items: vec![],
                });
            }
            Item::ForeignMod(fm) => {
                for fi in &fm.items {
                    if let syn::ForeignItem::Fn(f) = fi {
                        let name = f.sig.ident.to_string();
                        let mut c = cfg.clone();
                        c.extend(cfgs(&f.attrs));
                        let mut s = fn_sig(&f.sig);
                        if f.sig.abi.is_none() {
                            s = format!("extern \"C\" {s}");
                        }
                        self.rec(Rec {
                            path: join(modpath, &name),
                            kind: "fn",
                            vis: vis(&f.vis),
                            loc: self.loc(file, f.span()),
                            cfg: c,
                            sig: s,
                            self_ty: String::new(),
                            trait_ty: String::new(),
                            fields: vec![],
                            aliases: vec![],
                            items: vec![],
                        });
                    }
                }
            }
            Item::Trait(t) => {
                let name = t.ident.to_string();
                let mut sup: Vec<String> = Vec::new();
                for b in &t.supertraits {
                    match b {
                        syn::TypeParamBound::Trait(tb) => sup.push(bound(tb)),
                        _ => {
                            let mut ts = TokenStream::new();
                            b.to_tokens(&mut ts);
                            sup.push(path_str(ts));
                        }
                    }
                }
                let sup = sup.join(" + ");
                let full = join(modpath, &name);
                let members = trait_members(&t.items, &full, &cfg, &loc);
                self.rec(Rec {
                    path: full,
                    kind: "trait",
                    vis: vis(&t.vis),
                    loc,
                    cfg: cfg.clone(),
                    sig: format!(
                        "trait {name}{}{}",
                        generics(&t.generics),
                        if sup.is_empty() { String::new() } else { format!(": {sup}") }
                    ),
                    self_ty: String::new(),
                    trait_ty: String::new(),
                    fields: vec![],
                    aliases: vec![],
                    items: members,
                });
            }
            Item::Impl(im) => {
                let self_ty = ty(&im.self_ty);
                let trait_ty = im
                    .trait_
                    .as_ref()
                    .map(|(_, p, _)| {
                        let mut ts = TokenStream::new();
                        p.to_tokens(&mut ts);
                        strip_prefix(&path_str(ts))
                    })
                    .unwrap_or_default();
                let base = if trait_ty.is_empty() {
                    format!("{modpath}::[impl {self_ty}]")
                } else {
                    format!("{modpath}::[impl {trait_ty} for {self_ty}]")
                };
                let members = members(&im.items, &base, &cfg, &loc);
                self.rec(Rec {
                    path: base,
                    kind: "impl",
                    vis: "",
                    loc,
                    cfg: cfg.clone(),
                    sig: generics(&im.generics),
                    self_ty,
                    trait_ty,
                    fields: vec![],
                    aliases: vec![],
                    items: members,
                });
            }
            Item::Macro(m) => {
                let is_rules = m.mac.path.is_ident("macro_rules");
                let exported = attrs.iter().any(|a| a.path().is_ident("macro_export"));
                if is_rules {
                    let name = m
                        .mac
                        .tokens
                        .to_string()
                        .split_whitespace()
                        .next()
                        .unwrap_or("?")
                        .trim_end_matches('!')
                        .to_string();
                    self.rec(Rec {
                        path: join(modpath, &name),
                        kind: "macro",
                        vis: if exported { "pub" } else { "" },
                        loc,
                        cfg: cfg.clone(),
                        sig: "macro_rules!".into(),
                        self_ty: String::new(),
                        trait_ty: String::new(),
                        fields: vec![],
                        aliases: vec![],
                        items: vec![],
                    });
                } else {
                    self.rec(Rec {
                        path: format!("{modpath}::[macro-invocation]"),
                        kind: "macro_call",
                        vis: "",
                        loc,
                        cfg: cfg.clone(),
                        sig: strip_prefix(&path_str(m.mac.path.to_token_stream())),
                        self_ty: String::new(),
                        trait_ty: String::new(),
                        fields: vec![],
                        aliases: vec![],
                        items: vec![],
                    });
                }
            }
            _ => {}
        }
    }

    fn resolve_mod(&self, dir: &Path, m: &syn::ItemMod) -> Option<PathBuf> {
        if let Some(p) = path_attr(&m.attrs) {
            return Some(dir.join(p));
        }
        let name = m.ident.to_string();
        let a = dir.join(format!("{name}.rs"));
        let b = dir.join(&name).join("mod.rs");
        if a.exists() {
            Some(a)
        } else if b.exists() {
            Some(b)
        } else {
            None
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: api_scan <crate/src>");
        std::process::exit(2);
    }
    let src = PathBuf::from(&args[1]);
    let lib = src.join("lib.rs");
    let mut sc = Scanner { root: src.clone(), out: Vec::new() };
    sc.scan_file(&lib, "", &[]);
    let stdout = std::io::stdout();
    let mut w = std::io::BufWriter::new(stdout.lock());
    for r in &sc.out {
        serde_json::to_writer(&mut w, r).unwrap();
        use std::io::Write;
        writeln!(w).unwrap();
    }
    eprintln!("items: {}", sc.out.len());
}
