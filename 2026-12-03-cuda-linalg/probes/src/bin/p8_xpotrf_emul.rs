//! P8 — does the f64-emulation math mode engage through the X API on sm_120?
//! PLAN.md section 3; decides the wave-2 compute-mode opt-in (D26).

use cusolver_probe::*;
use cudarc::cublas::sys as cb;
use cudarc::cusolver::sys as cs;
use std::ffi::c_int;

const N: usize = 4096;

fn set_mode(g: &Gpu, mode: cs::cusolverMathMode_t) -> u32 {
    unsafe { cs::cusolverDnSetMathMode(g.solver, mode) as u32 }
}

fn set_strategy(g: &Gpu, strategy: Option<cs::cudaEmulationStrategy_t>) -> u32 {
    unsafe {
        let s = strategy.unwrap_or(cs::cudaEmulationStrategy_t::CUDA_EMULATION_STRATEGY_DEFAULT);
        cs::cusolverDnSetEmulationStrategy(g.solver, s) as u32
    }
}

fn main() {
    let g = Gpu::new();
    unsafe {
        println!("== P8: f64 emulation through the X API (N={N}, sm_120, CUDA 13.2) ==");
        println!("\nBuilding A = R R^T / N + 0.2 I on host (deterministic RNG)...");
        let t0 = std::time::Instant::now();
        let mut rng = Xs::new(0x2026_1203);
        let mut r = vec![0.0f64; N * N];
        for v in r.iter_mut() {
            *v = rng.next_f64();
        }
        let a_host = gram(&r, N, 0.2);
        println!("A built in {:.1} s ({} MB)", t0.elapsed().as_secs_f64(), N * N * 8 / (1 << 20));

        let a = g.alloc::<f64>(N * N);
        let f = g.alloc::<f64>(N * N);
        let c = g.alloc::<f64>(N * N);
        let info = g.alloc::<i32>(1);
        g.htod_f64(a, &a_host);
        g.htod_f64(f, &a_host);

        // Baseline: legacy Dpotrf under DEFAULT math.
        set_mode(&g, cs::cusolverMathMode_t::CUSOLVER_DEFAULT_MATH);
        set_strategy(&g, None);
        let mut lwork = 0i32;
        chk_cs(cs::cusolverDnDpotrf_bufferSize(
            g.solver, cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER, N as c_int, ptr(f), N as c_int, &mut lwork,
        ));
        let ws = g.alloc::<f64>(lwork as usize);
        let _ = ws;
        println!("legacy lwork (f64 elements) = {lwork}");
        let t_base = timed(&g, 1, 3, || {
            g.htod_f64(f, &a_host); // fresh input every rep: potrf works in place
            chk_cs(cs::cusolverDnDpotrf(
                g.solver, cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER, N as c_int, ptr(f), N as c_int, ptr(ws), lwork, ptr(info),
            ));
        });
        let info_base = g.dtoh_i32(info, 1)[0];
        if info_base != 0 {
            panic!("baseline potrf failed with info {info_base} — A is not SPD?");
        }
        let l_ref = g.dtoh_f64(f, N * N);

        // Residual of the baseline factor via cublas: C = U U^T (zero the untouched triangle first).
        let mut l_zeroed = l_ref.clone();
        for j in 0..N {
            for i in (j + 1)..N {
                l_zeroed[i + j * N] = 0.0;
            }
        }
        g.htod_f64(f, &l_zeroed);
        let one = 1.0f64;
        let zero = 0.0f64;
        chk_cb(cb::cublasDgemm_v2(
            g.blas, cb::cublasOperation_t::CUBLAS_OP_T, cb::cublasOperation_t::CUBLAS_OP_N,
            N as c_int, N as c_int, N as c_int, &one, ptr(f), N as c_int, ptr(f), N as c_int, &zero, ptr(c), N as c_int,
        ));
        g.sync();
        let ll = g.dtoh_f64(c, N * N);
        let mut res = 0.0f64;
        let mut base = 0.0f64;
        for idx in 0..N * N {
            let d = ll[idx] - a_host[idx];
            res += d * d;
            base += a_host[idx] * a_host[idx];
        }
        let res = res.sqrt() / base.sqrt();
        println!("\nBaseline (legacy Dpotrf, DEFAULT math): {t_base:.2} ms, info {info_base}, ||UU^T-A||/||A|| = {res:.2e}");
        // diagnostics for the residual check itself
        println!("  diag: l_ref[0] = {:.6e} (sqrt(A00) = {:.6e}); C00 = {:.6e}, A00 = {:.6e}; C01 = {:.6e}, A01 = {:.6e}",
            l_ref[0], a_host[0].sqrt(), ll[0], a_host[0], ll[1], a_host[1]);
        let f_check = g.dtoh_f64(f, N * N);
        let mut upload_ok = true;
        for idx in [0usize, 1, 2, 4096, 5000] {
            if f_check[idx].to_bits() != l_zeroed[idx].to_bits() {
                upload_ok = false;
            }
        }
        println!("  buffer after gemm matches zeroed factor (f untouched by gemm): {upload_ok}");
        let ref_norm = upper_norm(&l_ref, N);

        // X API rows.
        let mut params: cs::cusolverDnParams_t = std::ptr::null_mut();
        chk_cs(cs::cusolverDnCreateParams(&mut params));
        println!("\n| Xpotrf mode (strategy) | time (ms, min of 3) | info | dev ws | host ws | ||L-Lref||_U/||Lref||_U | bit-eq Lref_U |");
        println!("|---|---|---|---|---|---|---|");
        let rows: Vec<(&str, cs::cusolverMathMode_t, Option<cs::cudaEmulationStrategy_t>)> = vec![
            ("DEFAULT_MATH (default strat)", cs::cusolverMathMode_t::CUSOLVER_DEFAULT_MATH, None),
            ("DEFAULT_MATH + EAGER", cs::cusolverMathMode_t::CUSOLVER_DEFAULT_MATH, Some(cs::cudaEmulationStrategy_t::CUDA_EMULATION_STRATEGY_EAGER)),
            ("FP64_EMULATED_FIXEDPOINT (default strat)", cs::cusolverMathMode_t::CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH, None),
            ("FP64_EMULATED_FIXEDPOINT + EAGER", cs::cusolverMathMode_t::CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH, Some(cs::cudaEmulationStrategy_t::CUDA_EMULATION_STRATEGY_EAGER)),
            ("FP32_EMULATED_BF16X9 + EAGER", cs::cusolverMathMode_t::CUSOLVER_FP32_EMULATED_BF16X9_MATH, Some(cs::cudaEmulationStrategy_t::CUDA_EMULATION_STRATEGY_EAGER)),
        ];
        for (name, mode, strat) in rows {
            let st1 = set_mode(&g, mode);
            let st2 = set_strategy(&g, strat);
            g.htod_f64(f, &a_host);
            let mut dw = 0usize;
            let mut hw = 0usize;
            let sb = cs::cusolverDnXpotrf_bufferSize(
                g.solver, params, cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER, N as i64,
                cs::cudaDataType::CUDA_R_64F, ptr::<f64>(f) as _, N as i64, cs::cudaDataType::CUDA_R_64F, &mut dw, &mut hw,
            );
            if sb as u32 != 0 {
                println!("| {name} | bufferSize status {} (mode set {st1}/{st2}) | — | — | — | — | — |", sb as u32);
                continue;
            }
            let wsd = g.alloc::<u8>(dw);
            let wsh: Vec<u8> = vec![0u8; hw];
            let t = timed(&g, 1, 3, || {
                g.htod_f64(f, &a_host); // fresh input every rep
                let st = cs::cusolverDnXpotrf(
                    g.solver, params, cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER, N as i64,
                    cs::cudaDataType::CUDA_R_64F, ptr::<f64>(f) as _, N as i64, cs::cudaDataType::CUDA_R_64F,
                    ptr::<u8>(wsd) as _, dw, wsh.as_ptr() as *mut core::ffi::c_void, hw, ptr(info),
                );
                chk_cs(st);
            });
            g.sync();
            let info_h = g.dtoh_i32(info, 1)[0];
            let l = g.dtoh_f64(f, N * N);
            let diff = upper_diff_norm(&l, &l_ref, N) / ref_norm;
            let biteq = upper_bit_eq(&l, &l_ref, N);
            println!("| {name} | {t:.2} | {info_h} | {dw} | {hw} | {diff:.2e} | {biteq} |");
        }

        // Xgetrf spot check (N=1024): does emulation engage there?
        println!("\nXgetrf spot check (N=1024, A = random + 3I; every row uploads A, so times include the upload):");
        let n2 = 1024usize;
        let mut rng2 = Xs::new(0x51);
        let mut a2 = vec![0.0f64; n2 * n2];
        for v in a2.iter_mut() {
            *v = rng2.next_f64();
        }
        for i in 0..n2 {
            a2[i * n2 + i] += 3.0;
        }
        let f2 = g.alloc::<f64>(n2 * n2);
        let ipiv = g.alloc::<i64>(n2);
        let info2 = g.alloc::<i32>(1);
        set_mode(&g, cs::cusolverMathMode_t::CUSOLVER_DEFAULT_MATH);
        set_strategy(&g, None);
        let mut dw2 = 0usize;
        let mut hw2 = 0usize;
        chk_cs(cs::cusolverDnXgetrf_bufferSize(
            g.solver, params, n2 as i64, n2 as i64, cs::cudaDataType::CUDA_R_64F, ptr::<f64>(f2) as _, n2 as i64,
            cs::cudaDataType::CUDA_R_64F, &mut dw2, &mut hw2,
        ));
        let wsd2 = g.alloc::<u8>(dw2);
        let wsh2: Vec<u8> = vec![0u8; hw2];
        let run_getrf = || {
            cs::cusolverDnXgetrf(
                g.solver, params, n2 as i64, n2 as i64, cs::cudaDataType::CUDA_R_64F, ptr::<f64>(f2) as _, n2 as i64,
                ptr::<i64>(ipiv), cs::cudaDataType::CUDA_R_64F, ptr::<u8>(wsd2) as _, dw2,
                wsh2.as_ptr() as *mut core::ffi::c_void, hw2, ptr(info2),
            )
        };
        g.htod_f64(f2, &a2);
        chk_cs(run_getrf());
        g.sync();
        let info_ref = g.dtoh_i32(info2, 1)[0];
        let lu_ref = g.dtoh_f64(f2, n2 * n2);
        let t_lu = timed(&g, 1, 3, || {
            g.htod_f64(f2, &a2); // fresh input every rep
            chk_cs(run_getrf());
        });
        println!("| Xgetrf DEFAULT | {t_lu:.2} ms | info {info_ref} | — baseline |");
        for (name, mode, strat) in [
            ("FP64_EMULATED_FIXEDPOINT + EAGER", cs::cusolverMathMode_t::CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH, Some(cs::cudaEmulationStrategy_t::CUDA_EMULATION_STRATEGY_EAGER)),
            ("FP32_EMULATED_BF16X9 + EAGER", cs::cusolverMathMode_t::CUSOLVER_FP32_EMULATED_BF16X9_MATH, Some(cs::cudaEmulationStrategy_t::CUDA_EMULATION_STRATEGY_EAGER)),
        ] {
            set_mode(&g, mode);
            set_strategy(&g, strat);
            g.htod_f64(f2, &a2);
            let st = run_getrf();
            g.sync();
            let info_h = g.dtoh_i32(info2, 1)[0];
            let lu = g.dtoh_f64(f2, n2 * n2);
            let biteq = lu.iter().zip(lu_ref.iter()).all(|(x, y)| x.to_bits() == y.to_bits());
            let t = timed(&g, 1, 3, || {
                g.htod_f64(f2, &a2);
                let _ = run_getrf();
            });
            println!("| Xgetrf {name} | {t:.2} ms | status {} info {info_h} | bit-eq DEFAULT: {biteq} |", st as u32);
        }
        set_mode(&g, cs::cusolverMathMode_t::CUSOLVER_DEFAULT_MATH);
        chk_cs(cs::cusolverDnDestroyParams(params));
        println!("\nP8 verdict: see PROBES.md (built with this run).");
    }
}
