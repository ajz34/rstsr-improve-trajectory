//! Timing harness for the rstsr `cholesky` / `cho_factor` / `cho_solve`
//! before/after record (D24): 1024x1024 SPD, best of 5 after one warmup,
//! row-major (the flipped-call case) and column-major (the control) device
//! orders, against the rstsr checkout this crate points at.
//!
//! `cargo run --release`                -> cholesky only (usable pre-change)
//! `cargo run --release --features cho` -> also cho_factor/cho_solve
use std::time::Instant;
use rstsr::prelude::*;

/// Strictly diagonally dominant symmetric matrix with positive diagonal:
/// SPD by Gershgorin, deterministic, cheap to build.
fn spd(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| {
            let (i, j) = (k / n, k % n);
            if i == j {
                1.0e4 + i as f64
            } else {
                let (i, j) = if i < j { (i, j) } else { (j, i) };
                ((3 * i + 7 * j) % 13) as f64 * 0.25
            }
        })
        .collect()
}

fn bench_cholesky(device: &DeviceBLAS, data: &[f64], n: usize, label: &str) {
    let a = rt::asarray((data.to_vec(), [n, n].c(), device));
    let c = rt::linalg::cholesky(a.view()); // warmup + spot check
    let check: f64 = c.i((0, 0)).to_scalar() + c.i((n - 1, n - 1)).to_scalar();
    drop(c);
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        let c = rt::linalg::cholesky(a.view());
        let dt = t.elapsed().as_secs_f64() * 1e3;
        best = best.min(dt);
        drop(c);
    }
    println!("cholesky {label}: best of 5 = {best:8.2} ms   (c[0,0]+c[n-1,n-1] = {check:.6})");
}

#[cfg(feature = "cho")]
fn bench_cho_solve(device: &DeviceBLAS, data: &[f64], n: usize, label: &str, stored: FlagOrder) {
    // factor once in the given storage order, solve with K = n rhs
    let a = rt::asarray((data.to_vec(), [n, n].c(), device));
    let (stored_a, order_tag) = if stored == device.default_order() {
        (a.view().into_owned(), "in-order")
    } else {
        (a.view().to_contig_f(stored).unwrap().into_owned(), "off-order")
    };
    let factors = rt::linalg::cho_factor(&stored_a);
    let b = rt::asarray((data.to_vec(), [n, n].c(), device)); // any rhs
    let _ = rt::linalg::cho_solve((&factors, &b)); // warmup
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        let x = rt::linalg::cho_solve((&factors, &b));
        let dt = t.elapsed().as_secs_f64() * 1e3;
        best = best.min(dt);
        drop(x);
    }
    println!("cho_solve {label} {order_tag} factor: best of 5 = {best:8.2} ms");
}

fn main() {
    let n = 1024usize;
    println!("rstsr cholesky bench, n = {n}");
    let data = spd(n);
    for order in [RowMajor, ColMajor] {
        let mut device = DeviceBLAS::default();
        device.set_default_order(order);
        let tag = if order == RowMajor { "row-major" } else { "col-major" };
        bench_cholesky(&device, &data, n, tag);
        #[cfg(feature = "cho")]
        {
            bench_cho_solve(&device, &data, n, tag, order);
            bench_cho_solve(&device, &data, n, tag, if order == RowMajor { ColMajor } else { RowMajor });
        }
    }
}
