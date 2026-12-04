//! P4 — what potrf (and trsm) leave behind on non-positive-definite input.
//! PLAN.md section 3; decides whether the poison kernel is necessary.

use cusolver_probe::*;
use cudarc::cublas::sys as cb;
use cudarc::cusolver::sys as cs;

/// Column-major element (i, j) -> i + j*n.
fn stat_report(out: &[f64], inp: &[f64], n: usize, uplo_tag: &str) -> (i32, usize, usize, f64, f64) {
    // (nan+inf count, changed count, untouched-triangle changed count, max |diag|, min diag)
    let mut naninf = 0usize;
    let mut changed = 0usize;
    let mut opp_changed = 0usize;
    let mut diag_max = 0.0f64;
    let mut diag_min = f64::INFINITY;
    for j in 0..n {
        for i in 0..n {
            let idx = i + j * n;
            let o = out[idx];
            if o.is_nan() || o.is_infinite() {
                naninf += 1;
            }
            if o.to_bits() != inp[idx].to_bits() {
                changed += 1;
                let keep = if uplo_tag == "UPPER" { i <= j } else { i >= j };
                if !keep {
                    opp_changed += 1;
                }
            }
            if i == j && o.is_finite() {
                diag_max = diag_max.max(o.abs());
                diag_min = diag_min.min(o.abs());
            }
        }
    }
    (naninf as i32, changed, opp_changed, diag_max, diag_min)
}

fn run_f64(g: &Gpu, name: &str, a_host: &[f64], n: usize, print_full: bool) {
    unsafe {
        let ws = g.alloc::<f64>(n * n * 2);
        let info = g.alloc::<i32>(1);
        let f = g.alloc::<f64>(n * n);
        println!("\n### {name} (f64, n={n})");
        for (tag, uplo) in [
            ("UPPER", cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER),
            ("LOWER", cs::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER),
        ] {
            g.htod_f64(f, a_host);
            let mut lwork = 0i32;
            chk_cs(cs::cusolverDnDpotrf_bufferSize(g.solver, uplo, n as i32, ptr(f), n as i32, &mut lwork));
            chk_cs(cs::cusolverDnDpotrf(g.solver, uplo, n as i32, ptr(f), n as i32, ptr(ws), lwork, ptr(info)));
            g.sync();
            let info_h = g.dtoh_i32(info, 1)[0];
            let out = g.dtoh_f64(f, n * n);
            let (naninf, changed, opp, dmax, dmin) = stat_report(&out, a_host, n, tag);
            println!(
                "| {name} {tag} | info {info_h}; NaN/Inf {naninf}; changed {changed}/{0}; untouched-triangle changed {opp}; diag range [{dmin:.3e}, {dmax:.3e}] |",
                n * n
            );
            if print_full {
                dump3(&out);
            }
        }
    }
}

fn run_f32(g: &Gpu, name: &str, a_host: &[f32], n: usize, print_full: bool) {
    unsafe {
        let ws = g.alloc::<f32>(n * n * 2);
        let info = g.alloc::<i32>(1);
        let f = g.alloc::<f32>(n * n);
        println!("\n### {name} (f32, n={n})");
        for (tag, uplo) in [
            ("UPPER", cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER),
            ("LOWER", cs::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER),
        ] {
            g.htod_f32(f, a_host);
            let mut lwork = 0i32;
            chk_cs(cs::cusolverDnSpotrf_bufferSize(g.solver, uplo, n as i32, ptr(f), n as i32, &mut lwork));
            chk_cs(cs::cusolverDnSpotrf(g.solver, uplo, n as i32, ptr(f), n as i32, ptr(ws), lwork, ptr(info)));
            g.sync();
            let info_h = g.dtoh_i32(info, 1)[0];
            let out32 = g.dtoh_f32(f, n * n);
            let out: Vec<f64> = out32.iter().map(|x| *x as f64).collect();
            let inp: Vec<f64> = a_host.iter().map(|x| *x as f64).collect();
            let (naninf, changed, opp, dmax, dmin) = stat_report(&out, &inp, n, tag);
            println!(
                "| {name} {tag} | info {info_h}; NaN/Inf {naninf}; changed {changed}/{0}; untouched-triangle changed {opp}; diag range [{dmin:.3e}, {dmax:.3e}] |",
                n * n
            );
            if print_full {
                dump3(&out);
            }
        }
    }
}

fn dump3(v: &[f64]) {
    println!("    full buffer (col-major):");
    for i in 0..3 {
        println!("    [{} {} {}]", v[i], v[3 + i], v[6 + i]);
    }
}

fn main() {
    let g = Gpu::new();
    unsafe {
        print_head("P4: non-positive-definite potrf and singular trsm");

        // (a) indefinite 3x3: diag(1, 1, -1)
        let a1 = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0];
        run_f64(&g, "indefinite diag(1,1,-1)", &a1, 3, true);

        // (b) exactly singular PSD 3x3: diag(1, 1, 0)
        let a2 = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        run_f64(&g, "singular diag(1,1,0)", &a2, 3, true);

        // (c) f32 singular 3x3
        let a3: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        run_f32(&g, "singular diag(1,1,0)", &a3, 3, true);

        // (d) Hilbert 64x64: numerically indefinite by fp arithmetic
        let n = 64usize;
        let mut a4 = vec![0.0f64; n * n];
        for j in 0..n {
            for i in 0..n {
                a4[i + j * n] = 1.0 / ((i + j + 1) as f64);
            }
        }
        run_f64(&g, "Hilbert 64 (numerically indefinite)", &a4, n, false);

        // (e) singular trsm: L = diag(1,1,0), b = [1,2,3]
        let l_host = vec![1.0f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let b_host = vec![1.0f64, 2.0, 3.0];
        let l = g.alloc::<f64>(9);
        let b = g.alloc::<f64>(3);
        g.htod_f64(l, &l_host);
        g.htod_f64(b, &b_host);
        let alpha = 1.0f64;
        let st = cb::cublasDtrsm_v2(
            g.blas, cb::cublasSideMode_t::CUBLAS_SIDE_LEFT, cb::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
            cb::cublasOperation_t::CUBLAS_OP_N, cb::cublasDiagType_t::CUBLAS_DIAG_NON_UNIT,
            3, 1, &alpha, ptr(l), 3, ptr(b), 3,
        );
        g.sync();
        let x = g.dtoh_f64(b, 3);
        println!(
            "\n| singular trsm (L = diag(1,1,0), b = [1,2,3]) | status {}; x = [{:.3e}, {:.3e}, {:.3e}] |",
            st as u32, x[0], x[1], x[2]
        );
        println!("\nP4 verdict: see PROBES.md (built with this run).");
    }
}
