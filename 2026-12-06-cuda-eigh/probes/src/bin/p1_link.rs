//! P1 — link, run, conventions, workspace query for cusolverDn{syevd,syevj,
//! sygvd,sygvj} in the four dtypes: accuracy against NumPy/SciPy, residual,
//! orthogonality, ascending order, unit columns, `lwork` dependence, query
//! cost, null-pointer queries (run in child processes).

use cudarc::cusolver::sys as cs;
use eigh_probe::*;
use std::time::Instant;

const NS: [usize; 5] = [1, 2, 3, 64, 1024];

fn jz(v: bool) -> &'static str {
    if v {
        "V"
    } else {
        "N"
    }
}

fn up(u: bool) -> &'static str {
    if u {
        "U"
    } else {
        "L"
    }
}

unsafe fn run_dtype<T: Ev>(g: &mut Gpu, n: usize, jinfo: cs::syevjInfo_t) {
    let complex = T::COMPLEX;
    // Jacobi default tolerance is ~sqrt(eps): looser tier for the syevj/sygvj rows
    let tol_d = if T::SINGLE { 1e-4 } else { 1e-12 };
    let tol_j = if T::SINGLE { 1e-3 } else { 1e-11 };
    let mut rng = Xs::new(20261206 + n as u64 + if complex { 1000 } else { 0 });
    let (a0, b0) = rand_pair(&mut rng, n, complex);
    // exactly what the device sees (f32/c32 rounded)
    let a = T::dec(&T::enc(&a0));
    let b = T::dec(&T::enc(&b0));
    let (w_ref, _) = numpy_std("p1", &a, n, complex, true);
    let mut gen_ref = Vec::new();
    for it in 1..=3 {
        let (w, _) = numpy_gen(&format!("p1g{it}"), &a, &b, n, complex, it, true);
        gen_ref.push(w);
    }
    let cases = [
        Spec::new(Kind::Evd, true, false),
        Spec::new(Kind::Evj, true, false),
        Spec::gen(Kind::Gvd, 1, true, false),
        Spec::gen(Kind::Gvd, 2, true, false),
        Spec::gen(Kind::Gvd, 3, true, false),
        Spec::gen(Kind::Gvj, 1, true, false),
    ];
    for s in cases {
        let o = run::<T>(
            g,
            &s,
            n,
            &a,
            if s.kind.is_general() { b.as_slice() } else { &[] },
            &[],
            if s.kind.is_jacobi() { jinfo } else { std::ptr::null_mut() },
        );
        let tol = if s.kind.is_jacobi() { tol_j } else { tol_d };
        let (desc, ok) = if s.kind.is_general() {
            let c = check_gen(n, &a, &b, s.itype, &o.w, &o.a, Some(&gen_ref[(s.itype - 1) as usize]));
            let rlabel = match s.itype {
                2 => "‖ABV−VΛ‖/(‖A‖‖B‖)",
                3 => "‖BAV−VΛ‖/(‖A‖‖B‖)",
                _ => "‖AV−BVΛ‖/‖A‖",
            };
            let olabel = if s.itype == 3 { "‖VVᴴ−B‖/‖B‖" } else { "‖VᴴBV−I‖" };
            (
                format!("λerr {:.1e} | {} {:.1e} | {} {:.1e} | asc {}", c.ev_err, rlabel, c.residual, olabel, c.orth, c.ascending),
                c.ev_err < tol && c.residual < tol && c.orth < tol && c.ascending,
            )
        } else {
            let c = check_std::<T>(n, &a, &o.w, &o.a, Some(&w_ref));
            (
                format!(
                    "λerr {:.1e} | ‖AV−VΛ‖/‖A‖ {:.1e} | ‖VᴴV−I‖ {:.1e} | asc {} | unit {:.1e}",
                    c.ev_err, c.residual, c.orth, c.ascending, c.unit_dev
                ),
                c.ev_err < tol && c.residual < tol && c.orth < tol && c.ascending && c.unit_dev < tol,
            )
        };
        let ok = ok && o.status as u32 == 0 && o.info == 0;
        println!(
            "| {} n={} {} | status {} info {} lwork {} | {} | {} |",
            T::NAME,
            n,
            s.tag(),
            o.status as u32,
            o.info,
            o.lwork,
            desc,
            ver(ok)
        );
    }
}

unsafe fn lwork_std<T: Ev>(g: &mut Gpu, jinfo: cs::syevjInfo_t) {
    println!("\n**lwork (elements of the matrix dtype), standard routines, created `syevjInfo` for the Jacobi query**\n");
    println!("| dtype | routine | jobz | uplo | n=1 | 2 | 3 | 64 | 128 | 256 | 512 | 1024 |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for kind in [Kind::Evd, Kind::Evj] {
        for vectors in [false, true] {
            for upper in [false, true] {
                let mut row = String::new();
                for &n in &[1usize, 2, 3, 64, 128, 256, 512, 1024] {
                    let (l, st) = query::<T>(g, &Spec::new(kind, vectors, upper), n, jinfo);
                    row.push_str(&format!(" {}{} |", l, if st as u32 != 0 { "†" } else { "" }));
                }
                println!("| {} | {} | {} | {} |{}", T::NAME, kind.name(), jz(vectors), up(upper), row);
            }
        }
    }
}

unsafe fn lwork_gen<T: Ev>(g: &mut Gpu, jinfo: cs::syevjInfo_t) {
    println!("\n**lwork, generalized routines (A, B, W real pointers)**\n");
    println!("| dtype | routine | itype | jobz | uplo | n=1 | 2 | 3 | 64 | 128 | 256 | 512 | 1024 |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for kind in [Kind::Gvd, Kind::Gvj] {
        let mut rows = Vec::new();
        for itype in 1..=3 {
            rows.push(Spec::gen(kind, itype, true, false));
        }
        if kind == Kind::Gvd {
            rows.push(Spec::gen(kind, 1, false, false));
            rows.push(Spec::gen(kind, 1, true, true));
        }
        for (ri, s) in rows.iter().enumerate() {
            // where the 2^21 floor lifts: extra points on the first row
            let ns: Vec<usize> = if ri == 0 { vec![1, 2, 3, 64, 128, 256, 512, 1024] } else { NS.to_vec() };
            let mut row = String::new();
            for &n in &ns {
                let (l, st) = query::<T>(g, &s, n, jinfo);
                row.push_str(&format!(" {}{} |", l, if st as u32 != 0 { "†" } else { "" }));
            }
            println!("| {} | {} | {} | {} | {} |{}", T::NAME, s.kind.name(), s.itype, jz(s.vectors), up(s.upper), row);
        }
    }
}

/// Time the bare workspace query (no alloc/free inside the loop).
unsafe fn time_query<T: Ev>(g: &mut Gpu, s: &Spec, jinfo: cs::syevjInfo_t) {
    let da = g.alloc(16 * T::ESIZE);
    let dw = g.alloc(16 * T::ESIZE);
    let db = if s.kind.is_general() { g.alloc(16 * T::ESIZE) } else { 0 };
    let nloop = 2000;
    g.sync();
    let t = Instant::now();
    let mut l = 0i32;
    for _ in 0..nloop {
        T::qs(s.kind, g.solver, s.itype(), s.jobz(), s.uplo(), 1024, da as _, 1024, db as _, 1024, dw as _, &mut l, jinfo);
    }
    let loop_us = t.elapsed().as_secs_f64() * 1e6 / nloop as f64;
    let t = Instant::now();
    g.sync();
    let sync_us = t.elapsed().as_secs_f64() * 1e6;
    println!(
        "| {} {} n=1024, {nloop} queries, then one sync | {:.3} µs/query (host), sync after the loop {} µs |",
        T::NAME,
        format!("{}_bufferSize", s.kind.name()),
        loop_us,
        if sync_us < 50.0 { format!("{sync_us:.0}") } else { format!("{sync_us:.0} (GPU work enqueued?)") }
    );
    g.free(da);
    g.free(dw);
    if s.kind.is_general() {
        g.free(db);
    }
}

/// Child: print the real-pointer query, then the all-null query (may crash).
unsafe fn child_null_query<T: Ev>(kind: Kind) {
    let mut g = Gpu::new();
    let jinfo = if kind.is_jacobi() {
        let mut info: cs::syevjInfo_t = std::ptr::null_mut();
        cs::cusolverDnCreateSyevjInfo(&mut info);
        info
    } else {
        std::ptr::null_mut()
    };
    let (l_real, _) = query::<T>(&mut g, &Spec::gen(kind, 1, true, false), 1024, jinfo);
    let mut l = 0i32;
    let st = T::qs(
        kind,
        g.solver,
        cs::cusolverEigType_t::CUSOLVER_EIG_TYPE_1,
        cs::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
        cs::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
        1024,
        std::ptr::null_mut(),
        1024,
        std::ptr::null_mut(),
        1024,
        std::ptr::null_mut(),
        &mut l,
        jinfo,
    );
    println!(
        "| {} {} n=1024 query, A=B=W=null | lwork {l} (real pointers: {l_real}, {}) status {} |",
        T::NAME,
        kind.name(),
        if l == l_real { "same" } else { "DIFFERENT" },
        st as u32
    );
    std::process::exit(0);
}

fn main() {
    let child = child_arg();
    if let Some(name) = &child {
        let parts: Vec<&str> = name.split('-').collect();
        let kind = match parts[2] {
            "syevd" => Kind::Evd,
            "syevj" => Kind::Evj,
            "sygvd" => Kind::Gvd,
            "sygvj" => Kind::Gvj,
            _ => panic!("child kind"),
        };
        unsafe {
            match parts[1] {
                "f32" => child_null_query::<F32>(kind),
                "f64" => child_null_query::<F64>(kind),
                "c32" => child_null_query::<C32>(kind),
                "c64" => child_null_query::<C64>(kind),
                _ => panic!("child dtype"),
            }
        }
    }
    let mut g = Gpu::new();
    unsafe {
        print_head("P1: link, run, conventions, workspace query");
        let mut ver = 0i32;
        cs::cusolverGetVersion(&mut ver);
        println!("| cuInit + primary ctx + stream + cusolverDnCreate + SetStream | ok |");
        println!("| cusolverGetVersion | {ver} |");
        let mut jinfo: cs::syevjInfo_t = std::ptr::null_mut();
        let st = cs::cusolverDnCreateSyevjInfo(&mut jinfo);
        println!("| cusolverDnCreateSyevjInfo | status {} |", st as u32);

        println!("\n**Accuracy against NumPy (`numpy.linalg.eigh`) / SciPy (`scipy.linalg.eigh`); λerr = max|λ−λref|/max|λref|**\n");
        println!("| case | status info lwork | checks | verdict |");
        println!("|---|---|---|---|");
        run_dtype::<F32>(&mut g, 64, jinfo);
        run_dtype::<F32>(&mut g, 1024, jinfo);
        run_dtype::<F64>(&mut g, 64, jinfo);
        run_dtype::<F64>(&mut g, 1024, jinfo);
        run_dtype::<C32>(&mut g, 64, jinfo);
        run_dtype::<C32>(&mut g, 1024, jinfo);
        run_dtype::<C64>(&mut g, 64, jinfo);
        run_dtype::<C64>(&mut g, 1024, jinfo);

        println!("\n**Workspace query cost**\n");
        println!("| item | result |");
        println!("|---|---|");
        for s in [Spec::new(Kind::Evd, true, false), Spec::new(Kind::Evj, true, false), Spec::gen(Kind::Gvd, 1, true, false)] {
            time_query::<F64>(&mut g, &s, jinfo);
        }
        time_query::<C64>(&mut g, &Spec::new(Kind::Evd, true, false), jinfo);

        lwork_std::<F32>(&mut g, jinfo);
        lwork_std::<F64>(&mut g, jinfo);
        lwork_std::<C32>(&mut g, jinfo);
        lwork_std::<C64>(&mut g, jinfo);
        lwork_gen::<F32>(&mut g, jinfo);
        lwork_gen::<F64>(&mut g, jinfo);
        lwork_gen::<C32>(&mut g, jinfo);
        lwork_gen::<C64>(&mut g, jinfo);

        println!("\n**Null-pointer workspace queries (each in a child process; `params` created for the Jacobi kinds)**\n");
        println!("| item | result |");
        println!("|---|---|");
        for dt in ["f32", "f64", "c32", "c64"] {
            for kind in [Kind::Evd, Kind::Evj, Kind::Gvd, Kind::Gvj] {
                let name = format!("null-{dt}-{}", kind.name());
                let status = run_child(&name);
                println!("| child `{name}` | {status} |");
            }
        }

        let st = cs::cusolverDnDestroySyevjInfo(jinfo);
        println!("| cusolverDnDestroySyevjInfo | status {} |", st as u32);
        println!("| loaded library (from /proc/self/maps) | {} |", Gpu::loaded_cusolver().unwrap_or_else(|| "?".into()));
    }
}
