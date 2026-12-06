//! P4 — syevj/sygvj parameters: `params = NULL` on the query and on the call
//! (child processes), sweeps/residual getters, default sort order, the
//! max-sweeps / tolerance / sort setters.

use cudarc::cusolver::sys as cs;
use eigh_probe::*;

unsafe fn child_qs_null<T: Ev>(kind: Kind) {
    let mut g = Gpu::new();
    let s = Spec::gen(kind, 1, true, false);
    let mut jinfo: cs::syevjInfo_t = std::ptr::null_mut();
    cs::cusolverDnCreateSyevjInfo(&mut jinfo);
    let (l_info, st1) = query::<T>(&mut g, &s, 1024, jinfo);
    println!("| {} {} n=1024 query, created info | lwork {l_info}, status {} |", T::NAME, kind.name(), st1 as u32);
    let (l_null, st2) = query::<T>(&mut g, &s, 1024, std::ptr::null_mut());
    println!(
        "| {} {} n=1024 query, params = NULL | lwork {l_null} ({}), status {} |",
        T::NAME,
        kind.name(),
        if l_null == l_info { "same as created info" } else { "DIFFERENT from created info" },
        st2 as u32
    );
    std::process::exit(0);
}

unsafe fn child_call_null<T: Ev>(kind: Kind) {
    let mut g = Gpu::new();
    let n = 64usize;
    let (a, b) = rand_pair(&mut Xs::new(4040), n, T::COMPLEX);
    let a = T::dec(&T::enc(&a));
    let b = T::dec(&T::enc(&b));
    let s = Spec::gen(kind, 1, true, false);
    // query with a created info (valid workspace), then the call with params = NULL
    let mut jinfo: cs::syevjInfo_t = std::ptr::null_mut();
    cs::cusolverDnCreateSyevjInfo(&mut jinfo);
    let (l, _) = query::<T>(&mut g, &s, n, jinfo);
    cs::cusolverDnDestroySyevjInfo(jinfo);
    // run() queries with the same (null) params first; if that query is the
    // crashing part, child_qs_null shows it.
    let o = run::<T>(&mut g, &s, n, &a, if kind.is_general() { &b } else { &[] }, &[], std::ptr::null_mut());
    let (w_ref, _) = if kind.is_general() {
        numpy_gen("p4n", &a, &b, n, T::COMPLEX, 1, true)
    } else {
        numpy_std("p4n", &a, n, T::COMPLEX, true)
    };
    let desc = if kind.is_general() {
        let c = check_gen(n, &a, &b, 1, &o.w, &o.a, Some(&w_ref));
        format!("λerr {:.1e}, residual {:.1e}, ‖VᴴBV−I‖ {:.1e}", c.ev_err, c.residual, c.orth)
    } else {
        let c = check_std::<T>(n, &a, &o.w, &o.a, Some(&w_ref));
        format!("λerr {:.1e}, residual {:.1e}, ‖VᴴV−I‖ {:.1e}", c.ev_err, c.residual, c.orth)
    };
    println!(
        "| {} {} n={} call, params = NULL (query also NULL; created-info lwork {l}) | status {} info {} lwork {} | {} |",
        T::NAME,
        kind.name(),
        n,
        o.status as u32,
        o.info,
        o.lwork,
        desc
    );
    std::process::exit(0);
}

fn descents(w: &[f64]) -> usize {
    w.windows(2).filter(|p| p[0] > p[1]).count()
}

fn main() {
    if let Some(name) = child_arg() {
        let p: Vec<&str> = name.split('-').collect();
        let kind = match p[3] {
            "syevj" => Kind::Evj,
            "sygvj" => Kind::Gvj,
            _ => panic!("child kind"),
        };
        unsafe {
            macro_rules! disp {
                ($t:ty) => {
                    match p[2] {
                        "qs" => child_qs_null::<$t>(kind),
                        "call" => child_call_null::<$t>(kind),
                        _ => panic!("child mode"),
                    }
                };
            }
            match p[1] {
                "f64" => disp!(F64),
                "c64" => disp!(C64),
                _ => panic!("child dtype"),
            }
        }
    }
    let mut g = Gpu::new();
    unsafe {
        print_head("P4: syevj/sygvj parameters");
        let mut jinfo: cs::syevjInfo_t = std::ptr::null_mut();
        let st = cs::cusolverDnCreateSyevjInfo(&mut jinfo);
        println!("| cusolverDnCreateSyevjInfo | status {} |", st as u32);
        let (mut sweeps, mut residual) = (-1i32, -1.0f64);
        let st1 = cs::cusolverDnXsyevjGetSweeps(g.solver, jinfo, &mut sweeps);
        let st2 = cs::cusolverDnXsyevjGetResidual(g.solver, jinfo, &mut residual);
        println!("| getters on a fresh info, before any call | GetSweeps status {} value {sweeps}; GetResidual status {} value {residual} |", st1 as u32, st2 as u32);

        let n = 1024usize;
        println!("\n**Created info, f64 and f32, n=1024, random Hermitian (one matrix per dtype)**\n");
        println!("| dtype | variant | status info lwork | sweeps (GetSweeps) | GetResidual | host residual | ‖VᴴV−I‖ | λerr | descents in w |");
        println!("|---|---|---|---|---|---|---|---|---|");
        macro_rules! block {
            ($t:ty, $tag:literal, $seed:expr) => {{
                let (a, _) = rand_pair(&mut Xs::new($seed), n, <$t as Ev>::COMPLEX);
                let a = <$t as Ev>::dec(&<$t as Ev>::enc(&a));
                let (w_ref, _) = numpy_std("p4", &a, n, <$t as Ev>::COMPLEX, true);
                let variants: [(&str, Option<fn(&mut cs::syevjInfo_t)>); 5] = [
                    ("default", None),
                    ("SetMaxSweeps(1)", Some(|i: &mut cs::syevjInfo_t| {
                        cs::cusolverDnXsyevjSetMaxSweeps(*i, 1);
                    })),
                    ("SetSortEig(0)", Some(|i: &mut cs::syevjInfo_t| {
                        cs::cusolverDnXsyevjSetSortEig(*i, 0);
                    })),
                    ("SetTolerance(eps ~ 1e-16/1e-7)", Some(|i: &mut cs::syevjInfo_t| {
                        cs::cusolverDnXsyevjSetTolerance(*i, if <$t as Ev>::SINGLE { 1e-7 } else { 1e-16 });
                    })),
                    ("SetTolerance(1e-2)", Some(|i: &mut cs::syevjInfo_t| {
                        cs::cusolverDnXsyevjSetTolerance(*i, 1e-2);
                    })),
                ];
                // fresh info per variant (the setters are sticky on the object)
                let mut infos: Vec<cs::syevjInfo_t> = Vec::new();
                for (vi, (vname, setter)) in variants.iter().enumerate() {
                    let mut info: cs::syevjInfo_t = std::ptr::null_mut();
                    cs::cusolverDnCreateSyevjInfo(&mut info);
                    if let Some(s) = setter {
                        s(&mut info);
                    }
                    let o = run::<$t>(&mut g, &Spec::new(Kind::Evj, true, false), n, &a, &[], &[], info);
                    let mut sw = -1i32;
                    let st1 = cs::cusolverDnXsyevjGetSweeps(g.solver, info, &mut sw);
                    let mut res = -1.0f64;
                    let st2 = cs::cusolverDnXsyevjGetResidual(g.solver, info, &mut res);
                    let c = check_std::<$t>(n, &a, &o.w, &o.a, Some(&w_ref));
                    println!(
                        "| {} | {} | status {} info {} lwork {} | {sw} (st {}) | {:.2e} (st {}) | {:.2e} | {:.2e} | {:.2e} | {} |",
                        <$t as Ev>::NAME, vname, o.status as u32, o.info, o.lwork, st1 as u32, res, st2 as u32, c.residual, c.orth, c.ev_err, descents(&o.w)
                    );
                    let _ = vi;
                    infos.push(info);
                }
                for i in infos {
                    cs::cusolverDnDestroySyevjInfo(i);
                }
            }};
        }
        block!(F64, "f64", 4101);
        block!(F32, "f32", 4102);

        // generalized Jacobi, getters after the call
        {
            let (a, b) = rand_pair(&mut Xs::new(4103), 256, false);
            let mut info: cs::syevjInfo_t = std::ptr::null_mut();
            cs::cusolverDnCreateSyevjInfo(&mut info);
            let o = run::<F64>(&mut g, &Spec::gen(Kind::Gvj, 1, true, false), 256, &a, &b, &[], info);
            let mut sw = -1i32;
            let st1 = cs::cusolverDnXsyevjGetSweeps(g.solver, info, &mut sw);
            let mut res = -1.0f64;
            let st2 = cs::cusolverDnXsyevjGetResidual(g.solver, info, &mut res);
            let c = check_gen(256, &a, &b, 1, &o.w, &o.a, None);
            println!(
                "| f64 | sygvj n=256 default | status {} info {} lwork {} | {sw} (st {}) | {:.2e} (st {}) | {:.2e} | {:.2e} | n/a | {} |",
                o.status as u32, o.info, o.lwork, st1 as u32, res, st2 as u32, c.residual, c.orth, descents(&o.w)
            );
            cs::cusolverDnDestroySyevjInfo(info);
        }

        println!("\n**`params = NULL` — each row from a child process (f64 and c64, n=1024 for the query, n=64 for the call)**\n");
        println!("| item | result |");
        println!("|---|---|");
        for dt in ["f64", "c64"] {
            for kind in [Kind::Evj, Kind::Gvj] {
                for mode in ["qs", "call"] {
                    let name = format!("p4-{dt}-{mode}-{}", kind.name());
                    let status = run_child(&name);
                    println!("| child `{name}` | {status} |");
                }
            }
        }
        cs::cusolverDnDestroySyevjInfo(jinfo);
    }
}
