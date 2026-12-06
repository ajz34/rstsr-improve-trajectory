//! P5 — timings: syevd vs syevj, min-of-3 host-synced wall time (the matrix
//! is re-uploaded and synchronized before each timed call), plus the host cost
//! of one small enqueue (n=16, 200 enqueues without sync).

use cudarc::cusolver::sys as cs;
use eigh_probe::*;
use std::time::Instant;

/// Buffers for repeated calls of one (dtype, kind, n): device A, W, info, workspace.
struct Setup {
    da: cu::CUdeviceptr,
    dw: cu::CUdeviceptr,
    dinfo: cu::CUdeviceptr,
    dwork: cu::CUdeviceptr,
    lwork: i32,
}

use cudarc::driver::sys as cu;

unsafe fn setup<T: Ev>(g: &mut Gpu, s: &Spec, n: usize, jinfo: cs::syevjInfo_t, a_bytes: &[u8]) -> Setup {
    let da = g.alloc(a_bytes.len());
    let dw = g.alloc(n * w_esize::<T>());
    let dinfo = g.alloc(4);
    let db = if s.kind.is_general() { g.alloc(a_bytes.len()) } else { 0 };
    let ni = n as i32;
    let mut lwork = 0i32;
    let st = T::qs(s.kind, g.solver, s.itype(), s.jobz(), s.uplo(), ni, da as _, ni, db as _, ni, dw as _, &mut lwork, jinfo);
    if st as u32 != 0 {
        panic!("query failed: {:?}", st);
    }
    let dwork = g.workspace(lwork as usize * T::ESIZE);
    Setup { da, dw, dinfo, dwork, lwork }
}

unsafe fn call<T: Ev>(g: &mut Gpu, s: &Spec, n: usize, b: &Setup, jinfo: cs::syevjInfo_t) -> cs::cusolverStatus_t {
    let ni = n as i32;
    T::call(s.kind, g.solver, s.itype(), s.jobz(), s.uplo(), ni, b.da as _, ni, 0 as _, ni, b.dw as _, b.dwork as _, b.lwork, b.dinfo as _, jinfo)
}

/// Min-of-3 (after one warm-up) of call + stream sync, ms; re-uploads A each rep.
unsafe fn time_kind<T: Ev>(g: &mut Gpu, s: &Spec, n: usize, a_bytes: &[u8], jinfo: cs::syevjInfo_t) -> (f64, i32) {
    let b = setup::<T>(g, s, n, jinfo, a_bytes);
    let mut best = f64::INFINITY;
    for rep in 0..4 {
        g.upload(b.da, a_bytes);
        g.sync();
        let t = Instant::now();
        call::<T>(g, s, n, &b, jinfo);
        g.sync();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if rep > 0 {
            best = best.min(ms);
        }
    }
    let info = i32::from_le_bytes(g.download(b.dinfo, 4)[..4].try_into().unwrap());
    g.free(b.da);
    g.free(b.dw);
    g.free(b.dinfo);
    (best, info)
}

unsafe fn hermitian_bytes<T: Ev>(n: usize) -> Vec<u8> {
    let (a, _) = rand_pair(&mut Xs::new(5000 + n as u64 + if T::COMPLEX { 100 } else { 0 }), n, T::COMPLEX);
    T::enc(&a)
}

unsafe fn child_syevj_4096<T: Ev>() {
    let mut g = Gpu::new();
    let n = 4096;
    let mut jinfo: cs::syevjInfo_t = std::ptr::null_mut();
    cs::cusolverDnCreateSyevjInfo(&mut jinfo);
    let bytes = hermitian_bytes::<T>(n);
    let (ms, info) = time_kind::<T>(&mut g, &Spec::new(Kind::Evj, true, false), n, &bytes, jinfo);
    println!("| {} syevj 4096 (child, single timed call after one warm-up) | {ms:.1} ms, info {info} |", T::NAME);
    std::process::exit(0);
}

unsafe fn host_cost<T: Ev>(g: &mut Gpu, jinfo: cs::syevjInfo_t) {
    let n = 16usize;
    let bytes = hermitian_bytes::<T>(n);
    let s = Spec::new(Kind::Evd, true, false);
    let b = setup::<T>(g, &s, n, std::ptr::null_mut(), &bytes);
    let ni = n as i32;
    // (a) query + call, 200 enqueues, no sync
    let nloop = 200;
    g.sync();
    let t = Instant::now();
    for _ in 0..nloop {
        let mut l = 0i32;
        T::qs(s.kind, g.solver, s.itype(), s.jobz(), s.uplo(), ni, b.da as _, ni, 0 as _, ni, b.dw as _, &mut l, std::ptr::null_mut());
        call::<T>(g, &s, n, &b, std::ptr::null_mut());
    }
    let enq_query_call = t.elapsed().as_secs_f64() * 1e6 / nloop as f64;
    let t = Instant::now();
    g.sync();
    let sync_after = t.elapsed().as_secs_f64() * 1e6;
    // (b) call only, 200 enqueues, no sync
    g.sync();
    let t = Instant::now();
    for _ in 0..nloop {
        call::<T>(g, &s, n, &b, std::ptr::null_mut());
    }
    let enq_call = t.elapsed().as_secs_f64() * 1e6 / nloop as f64;
    g.sync();
    // (c) sync per call: min and median over 200
    let mut ts: Vec<f64> = Vec::new();
    for _ in 0..nloop {
        let t = Instant::now();
        call::<T>(g, &s, n, &b, std::ptr::null_mut());
        g.sync();
        ts.push(t.elapsed().as_secs_f64() * 1e6);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // (d) Jacobi call for comparison (query with created info + call)
    let sj = Spec::new(Kind::Evj, true, false);
    let bj = setup::<T>(g, &sj, n, jinfo, &bytes);
    g.sync();
    let t = Instant::now();
    for _ in 0..nloop {
        let mut l = 0i32;
        T::qs(sj.kind, g.solver, sj.itype(), sj.jobz(), sj.uplo(), ni, bj.da as _, ni, 0 as _, ni, bj.dw as _, &mut l, jinfo);
        call::<T>(g, &sj, n, &bj, jinfo);
    }
    let enq_j = t.elapsed().as_secs_f64() * 1e6 / nloop as f64;
    g.sync();
    println!(
        "| {} n=16 host cost per enqueue, 200 enqueues no sync | syevd: query+call {:.2} µs, call only {:.2} µs; syevj: query+call {:.2} µs | sync after the 200 syevd enqueues: {} µs | call+sync min {:.1} µs, median {:.1} µs |",
        T::NAME,
        enq_query_call,
        enq_call,
        enq_j,
        if sync_after < 50.0 { format!("{sync_after:.0}") } else { format!("{sync_after:.0} (queue drained in the background)") },
        ts[0],
        ts[nloop / 2]
    );
    for x in [b.da, b.dw, b.dinfo, bj.da, bj.dw, bj.dinfo] {
        g.free(x);
    }
}

/// Is the legacy call asynchronous? Controls: a pure stream op, and the 64-bit
/// `cusolverDnXsyevd` entry point (device `info`, device + host workspace).
unsafe fn async_controls<T: Ev>(g: &mut Gpu, dt_a: cs::cudaDataType, dt_c: cs::cudaDataType) {
    // control 1: 200 async memsets of 64 MiB (far more GPU time than host enqueue time)
    let buf = g.alloc(64usize << 20);
    g.sync();
    let t = Instant::now();
    for _ in 0..200 {
        cu_ok(cu::cuMemsetD8Async(buf, 1, 64usize << 20, g.stream));
    }
    let enq = t.elapsed().as_secs_f64() * 1e6 / 200.0;
    let t = Instant::now();
    g.sync();
    let sync_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "| control: 200 × cuMemsetD8Async(64 MiB), no sync | {:.1} µs/enqueue on the host; sync after the loop {:.1} ms (the queue held the work: the stream is asynchronous) |",
        enq, sync_ms
    );
    g.free(buf);

    // control 2 (the pitfall-proof one): one legacy syevd enqueued behind an
    // in-flight 512 MiB memset; an asynchronous call would return at once.
    {
        let n = 16usize;
        let bytes = hermitian_bytes::<T>(n);
        let s = Spec::new(Kind::Evd, true, false);
        let b = setup::<T>(g, &s, n, std::ptr::null_mut(), &bytes);
        let big = g.alloc(512usize << 20);
        g.sync();
        let t = Instant::now();
        cu_ok(cu::cuMemsetD8Async(big, 1, 512usize << 20, g.stream));
        g.sync();
        let memset_ms = t.elapsed().as_secs_f64() * 1e3;
        g.upload(b.da, &bytes);
        g.sync();
        cu_ok(cu::cuMemsetD8Async(big, 2, 512usize << 20, g.stream));
        let t = Instant::now();
        call::<T>(g, &s, n, &b, std::ptr::null_mut());
        let host_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        g.sync();
        let sync_ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "| {} legacy syevd n=16 enqueued behind an in-flight 512 MiB memset | memset alone {:.2} ms on the GPU; host spent {:.2} ms inside the call, then {:.2} ms in the following sync → {} |",
            T::NAME,
            memset_ms,
            host_ms,
            sync_ms,
            if host_ms > 0.5 * memset_ms { "the call WAITED for the GPU (host-blocking)".to_string() } else { "asynchronous".to_string() }
        );
        for x in [b.da, b.dw, b.dinfo, big] {
            g.free(x);
        }
    }

    let mut params: cs::cusolverDnParams_t = std::ptr::null_mut();
    let st = cs::cusolverDnCreateParams(&mut params);
    println!("| cusolverDnCreateParams | status {} |", st as u32);
    for n in [16usize, 1024] {
        let (a, _) = rand_pair(&mut Xs::new(9000 + n as u64), n, T::COMPLEX);
        let a = T::dec(&T::enc(&a));
        let bytes = T::enc(&a);
        let nn = n * n;
        let da = g.alloc(bytes.len());
        let dw = g.alloc(n * w_esize::<T>());
        let dinfo = g.alloc(4);
        g.upload(da, &bytes);
        let mut ldev = 0usize;
        let mut lhost = 0usize;
        cs::cusolverDnXsyevd_bufferSize(
            g.solver,
            params,
            cs::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
            cs::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
            n as i64,
            dt_a,
            da as _,
            n as i64,
            cs::cudaDataType_t::CUDA_R_64F,
            dw as _,
            dt_c,
            &mut ldev,
            &mut lhost,
        );
        let dwork = g.alloc(ldev);
        let mut hbuf = vec![0u8; lhost + 64];
        let hwork = (hbuf.as_mut_ptr() as usize + 63) & !63;
        let call_x = |g: &mut Gpu| {
            cs::cusolverDnXsyevd(
                g.solver,
                params,
                cs::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
                cs::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
                n as i64,
                dt_a,
                da as _,
                n as i64,
                cs::cudaDataType_t::CUDA_R_64F,
                dw as _,
                dt_c,
                dwork as _,
                ldev,
                hwork as _,
                lhost,
                dinfo as _,
            )
        };
        // correctness against the legacy call on the same matrix
        let o = run::<T>(g, &Spec::new(Kind::Evd, true, false), n, &a, &[], &[], std::ptr::null_mut());
        let st = call_x(g);
        g.sync();
        let info = i32::from_le_bytes(g.download(dinfo, 4)[..4].try_into().unwrap());
        let wx = T::dec_w(&g.download(dw, n * w_esize::<T>()));
        let max_dw = wx.iter().zip(&o.w).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        let vx = T::dec(&g.download(da, nn * T::ESIZE));
        let c = check_std::<T>(n, &a, &wx, &vx, Some(&o.w));
        println!(
            "| {} Xsyevd n={n}: query + call | status {} info {}; workspace device {} KiB + host {} KiB; max |w − w_legacy| {:.1e}; residual {:.1e}, orth {:.1e} ({}) |",
            T::NAME, st as u32, info, ldev >> 10, lhost >> 10, max_dw, c.residual, c.orth,
            ver(st as u32 == 0 && info == 0 && c.residual < 1e-12 && c.orth < 1e-12)
        );
        // enqueue behaviour: 200 calls, no sync
        g.sync();
        let t = Instant::now();
        let mut st = cs::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS;
        for _ in 0..200 {
            st = call_x(g);
        }
        let enq = t.elapsed().as_secs_f64() * 1e6 / 200.0;
        let t = Instant::now();
        g.sync();
        let sync = t.elapsed().as_secs_f64() * 1e6;
        println!(
            "| {} Xsyevd n={n}: 200 enqueues, no sync (status {}) | {:.1} µs/call on the host; sync after the loop {} |",
            T::NAME, st as u32, enq,
            if sync < 50.0 { format!("{sync:.0} µs (queue empty: the call blocked the host)") } else { format!("{sync:.0} µs ({} calls' worth of GPU work was still queued)", (sync / enq.max(1e-9)) as i64) }
        );
        // wall time, min-of-3 call + sync (A re-uploaded each rep)
        let mut best = f64::INFINITY;
        for rep in 0..4 {
            g.upload(da, &bytes);
            g.sync();
            let t = Instant::now();
            call_x(g);
            g.sync();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if rep > 0 {
                best = best.min(ms);
            }
        }
        println!("| {} Xsyevd n={n} wall time (min-of-3, call + sync) | {:.2} ms |", T::NAME, best);
        g.free(da);
        g.free(dw);
        g.free(dinfo);
        g.free(dwork);
    }
    let st = cs::cusolverDnDestroyParams(params);
    println!("| cusolverDnDestroyParams | status {} |", st as u32);
}

fn main() {
    if let Some(name) = child_arg() {
        unsafe {
            match name.as_str() {
                "p5-syevj-4096-f32" => child_syevj_4096::<F32>(),
                "p5-syevj-4096-f64" => child_syevj_4096::<F64>(),
                _ => panic!("child"),
            }
        }
    }
    let mut g = Gpu::new();
    unsafe {
        if std::env::args().any(|a| a == "--controls") {
            print_head("P5 async controls only");
            async_controls::<F64>(&mut g, cs::cudaDataType_t::CUDA_R_64F, cs::cudaDataType_t::CUDA_R_64F);
            async_controls::<C64>(&mut g, cs::cudaDataType_t::CUDA_C_64F, cs::cudaDataType_t::CUDA_C_64F);
            return;
        }
        print_head("P5: timings (min-of-3 host-synced wall ms; A re-uploaded + synced before each timed call)");
        println!("| dtype | n | lwork syevd / syevj | syevd ms | syevj ms | syevj / syevd | info (evd, evj) |");
        println!("|---|---|---|---|---|---|---|");
        let mut jinfo: cs::syevjInfo_t = std::ptr::null_mut();
        cs::cusolverDnCreateSyevjInfo(&mut jinfo);
        // GPU warm-up (first cuSOLVER eigensolver call loads modules): untimed
        {
            let bytes = hermitian_bytes::<F64>(64);
            let _ = time_kind::<F64>(&mut g, &Spec::new(Kind::Evd, true, false), 64, &bytes, std::ptr::null_mut());
            let _ = time_kind::<F64>(&mut g, &Spec::new(Kind::Evj, true, false), 64, &bytes, jinfo);
        }
        let mut est: Vec<(String, f64, f64, f64, f64)> = Vec::new(); // dtype, t_evd(1024), t_evj(1024), t_evd(4096)
        for (dt, sizes) in [("f32", vec![16, 64, 256, 1024, 4096]), ("f64", vec![16, 64, 256, 1024, 4096]), ("c64", vec![1024])] {
            for n in sizes {
                macro_rules! row {
                    ($t:ty) => {{
                        let bytes = hermitian_bytes::<$t>(n);
                        let (l_evd, _) = query::<$t>(&mut g, &Spec::new(Kind::Evd, true, false), n, std::ptr::null_mut());
                        let (l_evj, _) = query::<$t>(&mut g, &Spec::new(Kind::Evj, true, false), n, jinfo);
                        let (t_evd, i_evd) = time_kind::<$t>(&mut g, &Spec::new(Kind::Evd, true, false), n, &bytes, std::ptr::null_mut());
                        if n == 4096 {
                            println!("| {} | {n} | {l_evd} / {l_evj} | {t_evd:.1} | see capped attempt below | | info ({i_evd}, —) |", <$t as Ev>::NAME);
                            if let Some(e) = est.iter_mut().find(|e| e.0 == <$t as Ev>::NAME) {
                                e.3 = t_evd;
                            }
                        } else {
                            let (t_evj, i_evj) = time_kind::<$t>(&mut g, &Spec::new(Kind::Evj, true, false), n, &bytes, jinfo);
                            println!("| {} | {n} | {l_evd} / {l_evj} | {t_evd:.2} | {t_evj:.2} | {:.1}× | info ({i_evd}, {i_evj}) |", <$t as Ev>::NAME, t_evj / t_evd);
                            if n == 1024 && <$t as Ev>::NAME != "c64" {
                                est.push((<$t as Ev>::NAME.to_string(), t_evd, t_evj, 0.0, 0.0));
                            }
                        }
                    }};
                }
                match dt {
                    "f32" => row!(F32),
                    "f64" => row!(F64),
                    _ => row!(C64),
                }
            }
        }
        println!("\n**Host cost of a small call**\n");
        println!("| item | result |");
        println!("|---|---|");
        host_cost::<F64>(&mut g, jinfo);

        // syevj at 4096: estimate from the 1024 times, then one capped attempt per dtype
        println!("\n**syevj at n=4096 (est. = t(1024)·(4096/1024)³ = 64·t(1024); one attempt in a child process capped at 10 s)**\n");
        println!("| item | result |");
        println!("|---|---|");
        for e in &est {
            // cubic extrapolation from 1024; the measured syevd ratio shows how well n^3 holds
            println!(
                "| {} extrapolation | syevj est ≈ {:.0} s; syevd est {:.1} s vs measured {:.1} s (measured/est = {:.2}) |",
                e.0,
                64.0 * e.2 / 1e3,
                64.0 * e.1 / 1e3,
                e.3 / 1e3,
                (e.3 / 1e3) / (64.0 * e.1 / 1e3)
            );
        }
        for dt in ["f64", "f32"] {
            let (status, secs, done) = run_child_timeout(&format!("p5-syevj-4096-{dt}"), 10.0);
            println!("| syevj 4096 {dt}, capped attempt | {} after {:.1} s; {} |", status, secs, if done { "single line above is its timing" } else { "exceeds the cap: skipped" });
        }
        println!("\n**Is the call asynchronous on the host? (legacy `syevd` blocks: the enqueue cost equals call+sync at n=16)**\n");
        println!("| item | result |");
        println!("|---|---|");
        async_controls::<F64>(&mut g, cs::cudaDataType_t::CUDA_R_64F, cs::cudaDataType_t::CUDA_R_64F);
        async_controls::<C64>(&mut g, cs::cudaDataType_t::CUDA_C_64F, cs::cudaDataType_t::CUDA_C_64F);
        cs::cusolverDnDestroySyevjInfo(jinfo);
    }
}
