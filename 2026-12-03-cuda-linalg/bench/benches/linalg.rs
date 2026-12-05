//! The four `rt::linalg` entries on every device of the facade build (CUDA
//! and the CPU OpenBLAS device here), one criterion group per case.
//!
//! `BENCH_DEVICE` = `all` (default) | `cuda` | `cpu`. The in-place forms
//! measure the library call plus the entry's own kernels; the read-only and
//! off-order forms measure what a caller pays who hands over a view, as
//! PyTorch's and CuPy's `cholesky` do. Inputs are restored outside the timed
//! part; the device is synchronized inside it.

use std::time::Instant;

use criterion::{criterion_group, criterion_main, Criterion};
use linalg_bench::{run, spd_host, start_clock_sampler};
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

/// Every case of one dtype on one device. `sync` closes the timed part,
/// `guard` runs before each case (the GPU clock guard; nothing on the CPU).
macro_rules! cases {
    ($c:ident, $t:ty, $tname:literal, $prefix:literal, $dev:expr, $sync:expr, $guard:expr) => {{
        let dev = $dev;
        let pfx = concat!($prefix, "/", $tname, "/");
        let sync = $sync;
        let guard = $guard;
        let tol = if core::mem::size_of::<$t>() == 8 { 1e-12 } else { 1e-5 };

        // the roofline: one square matmul of the largest order
        let n = 4096usize;
        let (a_host, _) = spd_host::<$t>(n, 1);
        let (b_host, _) = spd_host::<$t>(n, 2);
        let a = rt::asarray((a_host, [n, n].c(), dev));
        let b = rt::asarray((b_host, [n, n].c(), dev));
        guard();
        run($c, &format!("{pfx}matmul/n{n}"), || {
            let t0 = Instant::now();
            let _ = &a % b.view();
            sync();
            t0.elapsed()
        });

        // cholesky: in place (the zero-copy path), from a view (the copy
        // path PyTorch and CuPy take), from an off-order view (the pack path)
        for m in [256usize, 1024, 4096] {
            let (h, _) = spd_host::<$t>(m, 3);
            let orig = rt::asarray((h, [m, m].c(), dev));
            let l = rt::linalg::cholesky(orig.view());
            let r = (&l % l.view().t() - orig.view()).abs().max_f().unwrap() as f64 / m as f64;
            assert!(r < tol, "cholesky n = {m}: relative residual {r:.2e}");
            eprintln!("check cholesky n = {m}: relative residual {r:.2e}");

            guard();
            run($c, &format!("{pfx}cho_factor/n{m}"), || {
                let mut w = orig.clone();
                let t0 = Instant::now();
                let _ = rt::linalg::cho_factor(w.view_mut());
                sync();
                t0.elapsed()
            });
            guard();
            run($c, &format!("{pfx}cholesky/in_place/n{m}"), || {
                let mut w = orig.clone();
                let t0 = Instant::now();
                let _ = rt::linalg::cholesky(w.view_mut());
                sync();
                t0.elapsed()
            });
            guard();
            run($c, &format!("{pfx}cholesky/read_only/n{m}"), || {
                let t0 = Instant::now();
                let _ = rt::linalg::cholesky(orig.view());
                sync();
                t0.elapsed()
            });
            guard();
            run($c, &format!("{pfx}cholesky/off_order/n{m}"), || {
                let t0 = Instant::now();
                let _ = rt::linalg::cholesky(orig.view().t());
                sync();
                t0.elapsed()
            });
        }

        // solve_triangular against the lower factor of the 4096 matrix
        let rt::linalg::ChoFactorResult { c: l, uplo } = rt::linalg::cho_factor(a.view());
        for rhs in [32usize, 4096] {
            let b = rt::asarray((vec![<$t as linalg_bench::FromF64>::of(1.0); n * rhs], [n, rhs].c(), dev));
            let x = rt::linalg::solve_triangular((l.view(), b.view(), uplo));
            let r = (&l % x.view() - b.view()).abs().max_f().unwrap() as f64 / n as f64;
            assert!(r < tol, "solve_triangular rhs = {rhs}: relative residual {r:.2e}");
            eprintln!("check solve_triangular rhs = {rhs}: relative residual {r:.2e}");

            guard();
            run($c, &format!("{pfx}solve_triangular/in_place/n{n}/rhs{rhs}"), || {
                let mut w = b.clone();
                let t0 = Instant::now();
                let _ = rt::linalg::solve_triangular((l.view(), w.view_mut(), uplo));
                sync();
                t0.elapsed()
            });
            guard();
            run($c, &format!("{pfx}solve_triangular/read_only/n{n}/rhs{rhs}"), || {
                let t0 = Instant::now();
                let _ = rt::linalg::solve_triangular((l.view(), b.view(), uplo));
                sync();
                t0.elapsed()
            });
        }

        // the entry loops over stacks of small matrices: the call closed by
        // the sync, and the entry's enqueue time alone (the host cost of the
        // loop; the short stack keeps the launch queue from filling)
        for m in [16usize, 64] {
            let (h, _) = spd_host::<$t>(m, 5);
            let stack: Vec<$t> = (0..1000).flat_map(|_| h.iter().copied()).collect();
            let orig = rt::asarray((stack, [1000, m, m].c(), dev));
            let short: Vec<$t> = (0..16).flat_map(|_| h.iter().copied()).collect();
            let short = rt::asarray((short, [16, m, m].c(), dev));

            // cho_factor in place (no zeroing of the other triangle)
            guard();
            run($c, &format!("{pfx}cho_factor/stack_1000x{m}"), || {
                let mut w = orig.clone();
                let t0 = Instant::now();
                let _ = rt::linalg::cho_factor(w.view_mut());
                sync();
                t0.elapsed()
            });
            guard();
            run($c, &format!("{pfx}cho_factor/stack_16x{m}_enqueue"), || {
                let mut w = short.clone();
                sync();
                let t0 = Instant::now();
                let _ = rt::linalg::cho_factor(w.view_mut());
                let dt = t0.elapsed();
                sync();
                dt
            });

            // cholesky in place: the factor plus the zeroed other triangle,
            // checked against cholesky of the first matrix alone
            let l0 = rt::linalg::cholesky(orig.view().i(0));
            let l_stack = rt::linalg::cholesky(orig.view());
            let r = (l_stack.view().i(0) - l0.view()).abs().max_f().unwrap() as f64 / m as f64;
            assert!(r < tol, "cholesky stack m = {m}: first factor off by {r:.2e}");
            guard();
            run($c, &format!("{pfx}cholesky/stack_1000x{m}"), || {
                let mut w = orig.clone();
                let t0 = Instant::now();
                let _ = rt::linalg::cholesky(w.view_mut());
                sync();
                t0.elapsed()
            });
            guard();
            run($c, &format!("{pfx}cholesky/stack_16x{m}_enqueue"), || {
                let mut w = short.clone();
                sync();
                let t0 = Instant::now();
                let _ = rt::linalg::cholesky(w.view_mut());
                let dt = t0.elapsed();
                sync();
                dt
            });

            // solve_triangular in place: the factor stack against b of 8 columns
            let rt::linalg::ChoFactorResult { c: l, uplo } = rt::linalg::cho_factor(orig.view());
            let k = 8usize;
            let one = <$t as linalg_bench::FromF64>::of(1.0);
            let b = rt::asarray((vec![one; 1000 * m * k], [1000, m, k].c(), dev));
            let x = rt::linalg::solve_triangular((l.view(), b.view(), uplo));
            let r = (&l % x.view() - b.view()).abs().max_f().unwrap() as f64 / m as f64;
            assert!(r < tol, "solve_triangular stack m = {m}: relative residual {r:.2e}");
            guard();
            run($c, &format!("{pfx}solve_triangular/stack_1000x{m}_rhs{k}"), || {
                let mut w = b.clone();
                let t0 = Instant::now();
                let _ = rt::linalg::solve_triangular((l.view(), w.view_mut(), uplo));
                sync();
                t0.elapsed()
            });
            let rt::linalg::ChoFactorResult { c: l_short, .. } = rt::linalg::cho_factor(short.view());
            let b_short = rt::asarray((vec![one; 16 * m * k], [16, m, k].c(), dev));
            guard();
            run($c, &format!("{pfx}solve_triangular/stack_16x{m}_rhs{k}_enqueue"), || {
                let mut w = b_short.clone();
                sync();
                let t0 = Instant::now();
                let _ = rt::linalg::solve_triangular((l_short.view(), w.view_mut(), uplo));
                let dt = t0.elapsed();
                sync();
                dt
            });
        }
    }};
}

fn cuda_bench(c: &mut Criterion) {
    if !matches!(env_device(), "all" | "cuda") {
        return;
    }
    let dev = rt::cuda::DeviceCuda::default();
    warm_clocks(&dev, 3000);
    cases!(c, f32, "f32", "cuda", &dev, || dev.synchronize(), || warm_clocks(&dev, 200));
    cases!(c, f64, "f64", "cuda", &dev, || dev.synchronize(), || warm_clocks(&dev, 200));
}

fn cpu_bench(c: &mut Criterion) {
    if !matches!(env_device(), "all" | "cpu") {
        return;
    }
    let mut dev = DeviceOpenBLAS::default();
    dev.set_default_order(RowMajor);
    cases!(c, f32, "f32", "cpu", &dev, || {}, || {});
    cases!(c, f64, "f64", "cpu", &dev, || {}, || {});
}

fn benches() -> Criterion {
    start_clock_sampler();
    Criterion::default().with_output_color(false)
}

criterion_group! {
    name = linalg;
    config = benches();
    targets = cuda_bench, cpu_bench
}
criterion_main!(linalg);
