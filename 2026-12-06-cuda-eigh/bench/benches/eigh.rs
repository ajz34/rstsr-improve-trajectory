//! The `eigh`/`eigvalsh` entries on every device of the facade build (CUDA
//! and the CPU OpenBLAS device here), one criterion group per case.
//!
//! `BENCH_DEVICE` = `all` (default) | `cuda` | `cpu`. The `read_only` cases
//! hand the entry a view, which is what a caller does who keeps the input —
//! the entry then allocates the result (and, for CUDA, packs a row-major
//! operand), as PyTorch's and CuPy's `eigh` do. The stack cases measure the
//! entry's per-slice loop; `_enqueue` cases time a 16-slice stack, whose
//! launch queue never fills, so they are the per-matrix host cost (the
//! cuSOLVER eigensolver calls block the host — PROBES P5). Inputs are
//! restored outside the timed part; the device is synchronized inside it.

use std::time::Instant;

use criterion::{criterion_group, criterion_main, Criterion};
use eigh_bench::{generalized_host, herm_host, run, start_clock_sampler, sym_host};
use num::Complex;
use rstsr::prelude::*;

fn env_device() -> &'static str {
    match std::env::var("BENCH_DEVICE").as_deref() {
        Ok("cuda") => "cuda",
        Ok("cpu") => "cpu",
        _ => "all",
    }
}

/// Sustained device work so the GPU clocks are out of idle before a case.
fn warm_clocks(dev: &rt::cuda::DeviceCuda, ms: u64) {
    let cpu = DeviceCpuSerial::default();
    let a = rt::asarray((vec![0.5f64; 1 << 20], &cpu)).to_device(dev);
    let t0 = Instant::now();
    while t0.elapsed() < std::time::Duration::from_millis(ms) {
        let mut y = rt::sin(&a);
        for _ in 0..8 {
            y = rt::sin(&y);
        }
        dev.synchronize();
    }
}

/// Every real case of one dtype on one device. `sync` closes the timed part,
/// `guard` runs before each case (the GPU clock guard; nothing on the CPU).
macro_rules! real_cases {
    ($c:ident, $t:ty, $tname:literal, $prefix:literal, $dev:expr, $sync:expr, $guard:expr) => {{
        let dev = $dev;
        let pfx = concat!($prefix, "/", $tname, "/");
        let sync = $sync;
        let guard = $guard;
        let tol = if core::mem::size_of::<$t>() == 8 { 1e-11 } else { 1e-4 };

        // the full-spectrum entries, from a view: eigh and eigvalsh at the
        // three orders of the phase-5 plan; the first call checks the result
        for m in [256usize, 1024, 4096] {
            let h = sym_host::<$t>(m, 3);
            let a = rt::asarray((h, [m, m].c(), dev));

            let (w, v) = rt::linalg::eigh(a.view()).into();
            let resid = (&a % &v - &v % &rt::diag(&w)).abs().max_f().unwrap() as f64 / m as f64;
            eprintln!("check eigh n = {m}: relative residual {resid:.2e}");
            assert!(resid < tol, "eigh n = {m}: relative residual {resid:.2e}");

            let w2 = rt::linalg::eigvalsh(a.view());
            let err = (w.view() - w2.view()).abs().max_f().unwrap() as f64 / m as f64;
            eprintln!("check eigvalsh n = {m}: vs eigh {err:.2e}");
            assert!(err < tol, "eigvalsh n = {m}: disagrees with eigh by {err:.2e}");

            guard();
            run($c, &format!("{pfx}eigh/read_only/n{m}"), || {
                let t0 = Instant::now();
                let _ = rt::linalg::eigh(a.view());
                sync();
                t0.elapsed()
            });
            guard();
            run($c, &format!("{pfx}eigvalsh/read_only/n{m}"), || {
                let t0 = Instant::now();
                let _ = rt::linalg::eigvalsh(a.view());
                sync();
                t0.elapsed()
            });
        }

        // the entry's per-slice loop on 1000 small matrices, and the short
        // stack that separates the per-matrix host cost from it
        for m in [16usize, 64] {
            let h = sym_host::<$t>(m, 5);
            let stack: Vec<$t> = (0..1000).flat_map(|_| h.iter().copied()).collect();
            let orig = rt::asarray((stack, [1000, m, m].c(), dev));
            let short: Vec<$t> = (0..16).flat_map(|_| h.iter().copied()).collect();
            let short = rt::asarray((short, [16, m, m].c(), dev));

            let w_stack = rt::linalg::eigvalsh(orig.view());
            let w0 = rt::linalg::eigvalsh(rt::asarray((h.clone(), [m, m].c(), dev)).view());
            let err = (w_stack.view().i(0) - w0.view()).abs().max_f().unwrap() as f64 / m as f64;
            eprintln!("check stack m = {m}: first slot off by {err:.2e}");
            assert!(err < tol, "stack m = {m}: first eigenvalue off by {err:.2e}");

            guard();
            run($c, &format!("{pfx}eigh/stack_1000x{m}"), || {
                let t0 = Instant::now();
                let _ = rt::linalg::eigh(orig.view());
                sync();
                t0.elapsed()
            });
            guard();
            run($c, &format!("{pfx}eigvalsh/stack_1000x{m}"), || {
                let t0 = Instant::now();
                let _ = rt::linalg::eigvalsh(orig.view());
                sync();
                t0.elapsed()
            });
            guard();
            run($c, &format!("{pfx}eigh/stack_16x{m}_enqueue"), || {
                sync();
                let t0 = Instant::now();
                let _ = rt::linalg::eigh(short.view());
                let dt = t0.elapsed();
                sync();
                dt
            });
            guard();
            run($c, &format!("{pfx}eigvalsh/stack_16x{m}_enqueue"), || {
                sync();
                let t0 = Instant::now();
                let _ = rt::linalg::eigvalsh(short.view());
                let dt = t0.elapsed();
                sync();
                dt
            });
        }

        // the generalized pair: a v = lambda b v (the default itype 1)
        let n = 1024usize;
        let (ha, hb) = generalized_host::<$t>(n, 7, 8);
        let ga = rt::asarray((ha, [n, n].c(), dev));
        let gb = rt::asarray((hb, [n, n].c(), dev));
        let (w, v) = rt::linalg::eigh((ga.view(), gb.view())).into();
        let bv = &gb % &v;
        let resid = (&ga % &v - &bv % &rt::diag(&w)).abs().max_f().unwrap() as f64 / n as f64;
        eprintln!("check generalized n = {n}: relative residual {resid:.2e}");
        assert!(resid < 100.0 * tol, "generalized n = {n}: residual {resid:.2e}");

        let w2 = rt::linalg::eigvalsh((ga.view(), gb.view()));
        let err = (w.view() - w2.view()).abs().max_f().unwrap() as f64 / n as f64;
        eprintln!("check generalized eigvalsh n = {n}: vs eigh {err:.2e}");
        assert!(err < tol, "generalized eigvalsh n = {n}: disagrees with eigh by {err:.2e}");

        guard();
        run($c, &format!("{pfx}eigh/generalized/n{n}"), || {
            let t0 = Instant::now();
            let _ = rt::linalg::eigh((ga.view(), gb.view()));
            sync();
            t0.elapsed()
        });
        guard();
        run($c, &format!("{pfx}eigvalsh/generalized/n{n}"), || {
            let t0 = Instant::now();
            let _ = rt::linalg::eigvalsh((ga.view(), gb.view()));
            sync();
            t0.elapsed()
        });
    }};
}

/// The complex Hermitian case at the one order the phase-5 plan asks for.
macro_rules! complex_cases {
    ($c:ident, $prefix:literal, $dev:expr, $sync:expr, $guard:expr) => {{
        let dev = $dev;
        let pfx = concat!($prefix, "/c64/");
        let sync = $sync;
        let guard = $guard;
        let tol = 1e-12;
        let m = 1024usize;

        let h = herm_host(m, 3);
        let a = rt::asarray((h, [m, m].c(), dev));
        let (w, v) = rt::linalg::eigh(a.view()).into();
        let wc = w.astype::<Complex<f64>>().into_owned();
        let resid = (&a % &v - &v % &rt::diag(&wc)).abs().max_f().unwrap() as f64 / m as f64;
        eprintln!("check c64 eigh n = {m}: relative residual {resid:.2e}");
        assert!(resid < tol, "c64 eigh n = {m}: relative residual {resid:.2e}");

        let w2 = rt::linalg::eigvalsh(a.view());
        let err = (w.view() - w2.view()).abs().max_f().unwrap() as f64 / m as f64;
        eprintln!("check c64 eigvalsh n = {m}: vs eigh {err:.2e}");
        assert!(err < tol, "c64 eigvalsh n = {m}: disagrees with eigh by {err:.2e}");

        guard();
        run($c, &format!("{pfx}eigh/read_only/n{m}"), || {
            let t0 = Instant::now();
            let _ = rt::linalg::eigh(a.view());
            sync();
            t0.elapsed()
        });
        guard();
        run($c, &format!("{pfx}eigvalsh/read_only/n{m}"), || {
            let t0 = Instant::now();
            let _ = rt::linalg::eigvalsh(a.view());
            sync();
            t0.elapsed()
        });
    }};
}

fn cuda_bench(c: &mut Criterion) {
    if !matches!(env_device(), "all" | "cuda") {
        return;
    }
    let dev = rt::cuda::DeviceCuda::default();
    warm_clocks(&dev, 3000);
    real_cases!(c, f32, "f32", "cuda", &dev, || dev.synchronize(), || warm_clocks(&dev, 200));
    real_cases!(c, f64, "f64", "cuda", &dev, || dev.synchronize(), || warm_clocks(&dev, 200));
    complex_cases!(c, "cuda", &dev, || dev.synchronize(), || warm_clocks(&dev, 200));
}

fn cpu_bench(c: &mut Criterion) {
    if !matches!(env_device(), "all" | "cpu") {
        return;
    }
    let mut dev = DeviceOpenBLAS::default();
    dev.set_default_order(RowMajor);
    real_cases!(c, f32, "f32", "cpu", &dev, || {}, || {});
    real_cases!(c, f64, "f64", "cpu", &dev, || {}, || {});
    complex_cases!(c, "cpu", &dev, || {}, || {});
}

fn benches() -> Criterion {
    start_clock_sampler();
    Criterion::default().with_output_color(false)
}

criterion_group! {
    name = eigh;
    config = benches();
    targets = cuda_bench, cpu_bench
}
criterion_main!(eigh);
