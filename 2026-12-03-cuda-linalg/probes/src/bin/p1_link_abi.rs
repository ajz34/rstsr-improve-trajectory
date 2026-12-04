//! P1 — link and ABI: handles, math-mode round trip, workspace-query cost,
//! a hand 3x3 trsm, a hand 3x3 potrf (Upper and Lower). PLAN.md section 3.

use cusolver_probe::*;
use cudarc::cublas::sys as cb;
use cudarc::cusolver::sys as cs;

fn main() {
    let g = Gpu::new();
    unsafe {
        print_head("P1: link and ABI (cudarc 0.19.10 / CUDA 13.2 / sm_120)");

        let mut ver = 0i32;
        chk_cs(cs::cusolverGetVersion(&mut ver));
        println!("| driver init + handles on one stream | ok (cuInit, primary ctx, cublas, cusolverDn) |");
        println!("| cusolverGetVersion | {ver} |");

        // math mode round trip
        let mut m = cs::cusolverMathMode_t::CUSOLVER_DEFAULT_MATH;
        chk_cs(cs::cusolverDnGetMathMode(g.solver, &mut m));
        println!("| cusolverDnGetMathMode default | {:?} |", m);
        chk_cs(cs::cusolverDnSetMathMode(g.solver, cs::cusolverMathMode_t::CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH));
        chk_cs(cs::cusolverDnGetMathMode(g.solver, &mut m));
        println!("| SetMathMode(FP64_EMULATED_FIXEDPOINT) round trip | {:?} ({}) |", m, m as u32);
        chk_cs(cs::cusolverDnSetMathMode(g.solver, cs::cusolverMathMode_t::CUSOLVER_DEFAULT_MATH));
        let st = cs::cusolverDnSetEmulationStrategy(g.solver, cs::cudaEmulationStrategy_t::CUDA_EMULATION_STRATEGY_EAGER);
        println!("| SetEmulationStrategy(EAGER) accepted | status {} |", st as u32);
        chk_cs(cs::cusolverDnSetEmulationStrategy(g.solver, cs::cudaEmulationStrategy_t::CUDA_EMULATION_STRATEGY_DEFAULT));

        // workspace query cost (pure host?)
        let n = 4096usize;
        let a = g.alloc::<f64>(n * n);
        let ap = ptr::<f64>(a);
        let nsamp = 2000;
        let per_call_us = timed(&g, 0, 1, || {
            for _ in 0..nsamp {
                let mut lwork = 0i32;
                chk_cs(cs::cusolverDnDpotrf_bufferSize(g.solver, cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER, n as i32, ap, n as i32, &mut lwork));
            }
        }) * 1e3 / nsamp as f64;
        println!("| Dpotrf_bufferSize n=4096, {nsamp} calls | {:.3} us/call (host-only) |", per_call_us);

        // trsm 3x3 lower: L x = b, L col-major = cols [[2,1,0.5],[0,3,-1],[0,0,4]]
        let l_host: Vec<f64> = vec![2.0, 1.0, 0.5, 0.0, 3.0, -1.0, 0.0, 0.0, 4.0];
        let b_host: Vec<f64> = vec![3.0, 5.0, 7.0];
        let l = g.alloc::<f64>(9);
        let b = g.alloc::<f64>(3);
        g.htod_f64(l, &l_host);
        g.htod_f64(b, &b_host);
        let alpha = 1.0f64;
        chk_cb(cb::cublasDtrsm_v2(
            g.blas, cb::cublasSideMode_t::CUBLAS_SIDE_LEFT, cb::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
            cb::cublasOperation_t::CUBLAS_OP_N, cb::cublasDiagType_t::CUBLAS_DIAG_NON_UNIT,
            3, 1, &alpha, ptr(l), 3, ptr(b), 3,
        ));
        g.sync();
        let x = g.dtoh_f64(b, 3);
        let mut res = 0.0f64;
        for i in 0..3 {
            let mut s = 0.0;
            for j in 0..3 {
                s += l_host[j * 3 + i] * x[j]; // col-major L
            }
            res = res.max((s - b_host[i]).abs());
        }
        println!("| Dtrsm 3x3 lower solve, max |Lx-b| | {:.2e} ({}) |", res, if res < 1e-12 { "PASS" } else { "FAIL" });

        // potrf 3x3 SPD, Upper and Lower
        let a_host: Vec<f64> = vec![4.0, 1.2, 0.5, 1.2, 3.0, 0.7, 0.5, 0.7, 2.0]; // col-major, symmetric
        for (tag, uplo) in [("UPPER", cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER), ("LOWER", cs::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER)] {
            let f = g.alloc::<f64>(9);
            let ws = g.alloc::<f64>(9);
            let info = g.alloc::<i32>(1);
            g.htod_f64(f, &a_host);
            let mut lwork = 0i32;
            chk_cs(cs::cusolverDnDpotrf_bufferSize(g.solver, uplo, 3, ptr(f), 3, &mut lwork));
            chk_cs(cs::cusolverDnDpotrf(g.solver, uplo, 3, ptr(f), 3, ptr(ws), lwork, ptr(info)));
            g.sync();
            let info_h = g.dtoh_i32(info, 1)[0];
            let out = g.dtoh_f64(f, 9);
            // reconstruct: factor lives in the `uplo` triangle (i <= j for Upper, i >= j for Lower); M M^T = A
            let mut m3 = vec![0.0f64; 9];
            for j in 0..3 {
                for i in 0..3 {
                    let keep = if tag == "UPPER" { i <= j } else { i >= j };
                    if keep {
                        m3[i + j * 3] = out[i + j * 3];
                    }
                }
            }
            let mut err = 0.0f64;
            let mut base = 0.0f64;
            for j in 0..3 {
                for i in 0..3 {
                    // col-major v: element (r, c) = v[r + 3*c]
                    // UPPER: A = U^T U -> A(i,j) = sum_k U(k,i) U(k,j)
                    // LOWER: A = L L^T -> A(i,j) = sum_k L(i,k) L(j,k)
                    let mut s = 0.0;
                    for k in 0..3 {
                        let ui = if tag == "UPPER" { m3[k + 3 * i] * m3[k + 3 * j] } else { m3[i + 3 * k] * m3[j + 3 * k] };
                        s += ui;
                    }
                    err = err.max((s - a_host[i + j * 3]).abs());
                    base = base.max(a_host[i + j * 3].abs());
                }
            }
            println!("| Dpotrf {tag} 3x3 SPD | info {info_h}, max |MM^T-A| = {:.2e} ({}) |", err, if info_h == 0 && err / base < 1e-14 { "PASS" } else { "FAIL" });
        }
        println!("\nP1 verdict: see PROBES.md (built with this run).");
    }
}
