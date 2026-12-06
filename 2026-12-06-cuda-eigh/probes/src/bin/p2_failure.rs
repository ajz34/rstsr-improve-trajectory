//! P2 — failure behaviour: what a FAILED call leaves in A / W / B (recognizable
//! pre-fill patterns), and the `info` codes of non-PD `B`, NaN input and a
//! hard (graded-spectrum) matrix.

use eigh_probe::*;

fn pattern(n2: usize, base: f64) -> Vec<C> {
    (0..n2).map(|i| C::real(base + i as f64)).collect()
}

/// Buffer state against its pre-call content.
fn state(out: &[C], pre: &[C]) -> String {
    let (mut same, mut naninf, mut changed) = (0usize, 0usize, 0usize);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let bad = |x: C| x.re.is_nan() || x.im.is_nan() || x.re.is_infinite() || x.im.is_infinite();
    for (o, p) in out.iter().zip(pre) {
        if bad(*o) && bad(*p) {
            same += 1;
        } else if bad(*o) {
            naninf += 1;
        } else if o.re.to_bits() == p.re.to_bits() && o.im.to_bits() == p.im.to_bits() {
            same += 1;
        } else {
            changed += 1;
            lo = lo.min(o.abs());
            hi = hi.max(o.abs());
        }
    }
    let total = out.len();
    let label = if same == total {
        "UNCHANGED"
    } else if changed + naninf == total {
        "OVERWRITTEN"
    } else {
        "PARTIALLY WRITTEN"
    };
    let range = if changed > 0 { format!(", changed |x| in [{lo:.3e}, {hi:.3e}]") } else { String::new() };
    format!("{label}: {same}/{total} unchanged, {changed} changed, {naninf} NaN/Inf{range}")
}

fn diag(n: usize, f: impl Fn(usize) -> f64) -> Vec<C> {
    let mut b = vec![C::ZERO; n * n];
    for i in 0..n {
        b[i + i * n] = C::real(f(i));
    }
    b
}

fn main() {
    let mut g = Gpu::new();
    unsafe {
        let mut jinfo: cudarc::cusolver::sys::syevjInfo_t = std::ptr::null_mut();
        cudarc::cusolver::sys::cusolverDnCreateSyevjInfo(&mut jinfo);
        let n = 64usize;
        let n2 = n * n;
        let mut rng = Xs::new(2026120602);
        let a_sym = hermitize(&rand_mat(&mut rng, n, false), n);
        let pa = pattern(n2, 1000.0);
        let pw: Vec<f64> = (0..n).map(|i| -(100.0 + i as f64)).collect();

        print_head("P2: failure behaviour (f64, n=64 unless noted; pre-fill A=1000+i, W=−(100+i), B=5000+i)");
        println!("| case | status info | A buffer | W buffer | B buffer |");
        println!("|---|---|---|---|---|");

        // (a) generalized: B not positive definite / singular
        let row = |g: &mut Gpu, name: &str, s: &Spec, a_in: &[C], b_in: &[C], w_init: &[f64], pb: &[C]| {
            let o = run::<F64>(g, s, n, a_in, b_in, w_init, std::ptr::null_mut());
            let w: Vec<C> = o.w.iter().map(|x| C::real(*x)).collect();
            let pwc: Vec<C> = w_init.iter().map(|x| C::real(*x)).collect();
            println!(
                "| {name} | status {} info {} | {} | {} | {} |",
                o.status as u32,
                o.info,
                if o.a.is_empty() { "n/a".into() } else { state(&o.a, a_in) },
                if o.w.is_empty() { "n/a".into() } else { state(&w, &pwc) },
                if o.b.is_empty() { "n/a".into() } else { state(&o.b, pb) }
            );
        };
        let b_indef = diag(n, |i| if i == n - 1 { -1.0 } else { 1.0 });
        row(&mut g, "sygvd itype 1 V L, B = diag(1,…,1,−1) (indefinite)", &Spec::gen(Kind::Gvd, 1, true, false), &pa, &b_indef, &pw, &b_indef);
        let b_sing_last = diag(n, |_| 1.0);
        let mut b_sing_last = b_sing_last;
        b_sing_last[(n - 1) + (n - 1) * n] = C::ZERO;
        row(&mut g, "sygvd itype 1 V L, B = diag(1,…,1,0) (singular, last pivot)", &Spec::gen(Kind::Gvd, 1, true, false), &pa, &b_sing_last, &pw, &b_sing_last);
        let b_sing_first = diag(n, |i| if i == 0 { 0.0 } else { 1.0 });
        row(&mut g, "sygvd itype 1 V L, B = diag(0,1,…,1) (singular, first pivot)", &Spec::gen(Kind::Gvd, 1, true, false), &pa, &b_sing_first, &pw, &b_sing_first);
        row(&mut g, "sygvd itype 1 V U, B = diag(1,…,1,0) (singular, UPPER)", &Spec::gen(Kind::Gvd, 1, true, true), &pa, &b_sing_last, &pw, &b_sing_last);
        row(&mut g, "sygvd itype 1 N L, B = diag(1,…,1,0) (jobz N)", &Spec::gen(Kind::Gvd, 1, false, false), &pa, &b_sing_last, &pw, &b_sing_last);
        {
            // f32 variant
            let o = run::<F32>(&mut g, &Spec::gen(Kind::Gvd, 1, true, false), n, &pa, &b_sing_last, &pw, std::ptr::null_mut());
            let w: Vec<C> = o.w.iter().map(|x| C::real(*x)).collect();
            let pwc: Vec<C> = pw.iter().map(|x| C::real(*x)).collect();
            println!(
                "| f32 sygvd itype 1 V L, B = diag(1,…,1,0) (singular) | status {} info {} | {} | {} | {} |",
                o.status as u32,
                o.info,
                state(&o.a, &pa),
                state(&w, &pwc),
                state(&o.b, &b_sing_last)
            );
        }
        // indefinite B conjugated: which minor fails?
        {
            let q = orthonormalize(&rand_mat(&mut Xs::new(77), n, false), n);
            let mut d = vec![1.0; n];
            d[n / 2] = -1.0;
            let b = conjugate_diag(&q, &d, n);
            row(&mut g, "sygvd itype 1 V L, B = Q diag(1,…,−1,…,1) Qᵀ (indefinite, dense)", &Spec::gen(Kind::Gvd, 1, true, false), &pa, &b, &pw, &b);
        }
        {
            // sygvj with the same singular B
            let o = run::<F64>(&mut g, &Spec::gen(Kind::Gvj, 1, true, false), n, &pa, &b_sing_last, &pw, jinfo);
            let w: Vec<C> = o.w.iter().map(|x| C::real(*x)).collect();
            let pwc: Vec<C> = pw.iter().map(|x| C::real(*x)).collect();
            println!(
                "| sygvj itype 1 V L, B = diag(1,…,1,0) (singular) | status {} info {} | {} | {} | {} |",
                o.status as u32,
                o.info,
                state(&o.a, &pa),
                state(&w, &pwc),
                state(&o.b, &b_sing_last)
            );
        }

        // (a') info map: bad pivot position x value x uplo, diagonal B
        println!("\n**info map, diagonal B with one bad pivot (position 1-based), f64 n=64; cell = `info` + A/W/B state (U unchanged, P partially written, O overwritten/NaN)**\n");
        println!("| B pivot | position | sygvd V L | sygvd V U | sygvj V L | sygvd itype 3 V L |");
        println!("|---|---|---|---|---|---|");
        let lab = |o: &eigh_probe::Outcome, a_in: &[C], b_in: &[C], w_init: &[f64]| -> String {
            let wc: Vec<C> = o.w.iter().map(|x| C::real(*x)).collect();
            let pwc: Vec<C> = w_init.iter().map(|x| C::real(*x)).collect();
            let l = |x: &str| if x.starts_with("UNCHANGED") { "U" } else if x.starts_with("OVERWRITTEN") { "O" } else { "P" }.to_string();
            format!("{} {}/{}{}", l(&state(&o.a, a_in)), l(&state(&wc, &pwc)), l(&state(&o.b, b_in)), "")
        };
        for bad in [0.0f64, -1.0f64] {
            for pos in [1usize, 32, 64] {
                let b = diag(n, |i| if i == pos - 1 { bad } else { 1.0 });
                let mut cells = Vec::new();
                for s in [Spec::gen(Kind::Gvd, 1, true, false), Spec::gen(Kind::Gvd, 1, true, true), Spec::gen(Kind::Gvj, 1, true, false), Spec::gen(Kind::Gvd, 3, true, false)] {
                    let o = run::<F64>(&mut g, &s, n, &pa, &b, &pw, if s.kind.is_jacobi() { jinfo } else { std::ptr::null_mut() });
                    cells.push(format!("{} {}", o.info, lab(&o, &pa, &b, &pw)));
                }
                println!("| {} | {pos} | {} |", if bad == 0.0 { "0" } else { "−1" }, cells.join(" | "));
            }
        }

        // (b) NaN input to syevd (valid symmetric A otherwise)
        println!("\n| case | status info | A buffer (vs input) | W buffer (vs −(100+i)) | notes |");
        println!("|---|---|---|---|---|");
        {
            let mut a = a_sym.clone();
            a[5 + 3 * n] = C::real(f64::NAN);
            a[3 + 5 * n] = C::real(f64::NAN);
            let o = run::<F64>(&mut g, &Spec::new(Kind::Evd, true, false), n, &a, &[], &pw, std::ptr::null_mut());
            let w: Vec<C> = o.w.iter().map(|x| C::real(*x)).collect();
            let pwc: Vec<C> = pw.iter().map(|x| C::real(*x)).collect();
            let nan_w = o.w.iter().filter(|x| x.is_nan()).count();
            println!(
                "| syevd V L, A has one NaN pair (5,3)/(3,5) | status {} info {} | {} | {} | {} NaN eigenvalues |",
                o.status as u32,
                o.info,
                state(&o.a, &a),
                state(&w, &pwc),
                nan_w
            );
        }
        {
            // NaN only in the unreferenced (UPPER) triangle, read with uplo=LOWER
            let mut a = a_sym.clone();
            a[2 + 40 * n] = C::real(f64::NAN);
            a[10 + 50 * n] = C::real(f64::INFINITY);
            let o = run::<F64>(&mut g, &Spec::new(Kind::Evd, true, false), n, &a, &[], &pw, std::ptr::null_mut());
            let (w_ref, _) = numpy_std("p2nan", &a_sym, n, false, true);
            let c = check_std::<F64>(n, &a_sym, &o.w, &o.a, Some(&w_ref));
            let wc: Vec<C> = o.w.iter().map(|x| C::real(*x)).collect();
            let pwc: Vec<C> = pw.iter().map(|x| C::real(*x)).collect();
            println!(
                "| syevd V L, NaN/Inf only in the unreferenced UPPER triangle | status {} info {} | A overwritten by V (expected) | {} | λerr {:.1e}, residual {:.1e}, orth {:.1e} ({}) |",
                o.status as u32,
                o.info,
                state(&wc, &pwc),
                c.ev_err,
                c.residual,
                c.orth,
                ver(c.ev_err < 1e-12 && c.residual < 1e-12)
            );
        }
        {
            // all-NaN matrix
            let a = vec![C::real(f64::NAN); n2];
            let o = run::<F64>(&mut g, &Spec::new(Kind::Evd, true, false), n, &a, &[], &pw, std::ptr::null_mut());
            let w: Vec<C> = o.w.iter().map(|x| C::real(*x)).collect();
            let pwc: Vec<C> = pw.iter().map(|x| C::real(*x)).collect();
            let nan_a = o.a.iter().filter(|x| x.re.is_nan() || x.im.is_nan()).count();
            println!(
                "| syevd V L, A all NaN | status {} info {} | NaN count {nan_a}/{} | {} | |",
                o.status as u32, o.info, n2, state(&w, &pwc)
            );
        }

        // (b') repeatability of the NaN-path info values: 20 calls each
        {
            let mut a = a_sym.clone();
            a[5 + 3 * n] = C::real(f64::NAN);
            a[3 + 5 * n] = C::real(f64::NAN);
            let nan_pair = a;
            let all_nan = vec![C::real(f64::NAN); n2];
            let b_neg_last = diag(n, |i| if i == n - 1 { -1.0 } else { 1.0 });
            let mut sets: Vec<(String, std::collections::BTreeSet<i32>, usize, usize)> = Vec::new();
            for (name, s, ain, bin) in [
                ("syevd, one NaN pair", Spec::new(Kind::Evd, true, false), nan_pair.clone(), vec![]),
                ("syevd, all NaN", Spec::new(Kind::Evd, true, false), all_nan.clone(), vec![]),
                ("sygvd itype 1, B = diag(1,…,1,−1)", Spec::gen(Kind::Gvd, 1, true, false), pa.clone(), b_neg_last.clone()),
                ("syevj, one NaN pair", Spec::new(Kind::Evj, true, false), nan_pair.clone(), vec![]),
            ] {
                let mut set = std::collections::BTreeSet::new();
                let (mut w_nan_all, mut w_unchanged_all) = (0usize, 0usize);
                for _ in 0..20 {
                    let o = run::<F64>(&mut g, &s, n, &ain, &bin, &pw, jinfo);
                    set.insert(o.info);
                    if !o.w.is_empty() && o.w.iter().all(|x| x.is_nan()) {
                        w_nan_all += 1;
                    }
                    if !o.w.is_empty() && o.w == pw {
                        w_unchanged_all += 1;
                    }
                }
                sets.push((name.to_string(), set, w_nan_all, w_unchanged_all));
            }
            println!("\n**Repeatability of the failure `info` (20 calls each, f64 n=64)**\n");
            println!("| case | distinct info values over 20 calls | W all-NaN calls | W unchanged calls |");
            println!("|---|---|---|---|");
            for (name, set, wn, wu) in sets {
                println!("| {name} | {:?} | {wn}/20 | {wu}/20 |", set.into_iter().collect::<Vec<_>>());
            }
        }

        // (c) hard matrix: graded spectrum 1e-10 .. 1 conjugated by a random orthogonal Q
        let m = 256usize;
        let q = orthonormalize(&rand_mat(&mut Xs::new(2026120603), m, false), m);
        let d: Vec<f64> = (0..m).map(|i| 10f64.powf(-10.0 * (1.0 - i as f64 / (m - 1) as f64))).collect();
        let hard = conjugate_diag(&q, &d, m);
        println!("\n**Hard matrix: A = Q diag(1e-10 … 1) Qᵀ, n=256 (λ ascending; ‖A‖₂ = 1)**\n");
        println!("| driver | status info lwork sweeps | λerr vs exact | ‖AV−VΛ‖/‖A‖ | ‖VᴴV−I‖ | asc | min λ |");
        println!("|---|---|---|---|---|---|---|");
        for dt in ["f64", "f32"] {
            macro_rules! hard_row {
                ($t:ty) => {{
                    let a = <$t as Ev>::dec(&<$t as Ev>::enc(&hard));
                    for kind in [Kind::Evd, Kind::Evj] {
                        let o = run::<$t>(&mut g, &Spec::new(kind, true, false), m, &a, &[], &[], if kind.is_jacobi() { jinfo } else { std::ptr::null_mut() });
                        let mut sweeps = -1i32;
                        if kind.is_jacobi() {
                            cudarc::cusolver::sys::cusolverDnXsyevjGetSweeps(g.solver, jinfo, &mut sweeps);
                        }
                        let c = check_std::<$t>(m, &a, &o.w, &o.a, Some(&d));
                        let lam_min = o.w.iter().cloned().fold(f64::INFINITY, f64::min);
                        println!(
                            "| {} {} | status {} info {} lwork {} sweeps {sweeps} | {:.1e} (abs {:.1e}) | {:.1e} | {:.1e} | {} | {:.3e} |",
                            <$t as Ev>::NAME, kind.name(), o.status as u32, o.info, o.lwork, c.ev_err,
                            (0..m).map(|i| (o.w[i] - d[i]).abs()).fold(0.0f64, f64::max), c.residual, c.orth, c.ascending, lam_min
                        );
                    }
                }};
            }
            match dt {
                "f64" => hard_row!(F64),
                _ => hard_row!(F32),
            }
        }
        // f64 on a c64 Hermitian hard matrix (complex Q)
        {
            let q = orthonormalize(&rand_mat(&mut Xs::new(2026120604), m, true), m);
            let h = conjugate_diag(&q, &d, m);
            for kind in [Kind::Evd, Kind::Evj] {
                let o = run::<C64>(&mut g, &Spec::new(kind, true, false), m, &h, &[], &[], if kind.is_jacobi() { jinfo } else { std::ptr::null_mut() });
                let c = check_std::<C64>(m, &h, &o.w, &o.a, Some(&d));
                println!(
                    "| c64 {} | status {} info {} lwork {} | {:.1e} (abs {:.1e}) | {:.1e} | {:.1e} | {} | {:.3e} |",
                    kind.name(), o.status as u32, o.info, o.lwork, c.ev_err,
                    (0..m).map(|i| (o.w[i] - d[i]).abs()).fold(0.0f64, f64::max), c.residual, c.orth, c.ascending,
                    o.w.iter().cloned().fold(f64::INFINITY, f64::min)
                );
            }
        }
        cudarc::cusolver::sys::cusolverDnDestroySyevjInfo(jinfo);
    }
}
