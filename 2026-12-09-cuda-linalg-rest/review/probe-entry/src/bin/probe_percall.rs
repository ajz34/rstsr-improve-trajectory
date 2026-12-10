//! Round-2 probe: per-call host overhead of the new linalg entries vs a plain op.
use rstsr::cuda::prelude::*;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::RSTSRResultAPI;
use std::time::Instant;

fn time(n: usize, mut f: impl FnMut()) -> f64 {
    let t = Instant::now();
    for _ in 0..n {
        f();
    }
    t.elapsed().as_secs_f64() * 1e6 / n as f64
}

fn main() {
    let dev = DeviceCuda::default();
    let v: Vec<f64> = (0..25)
        .map(|i| if i / 5 == i % 5 { 5.0 + i as f64 } else { 0.01 * (i % 5) as f64 })
        .collect();
    let a: Tensor<f64, DeviceCuda, Ix2> = rt::asarray((v.clone(), [5usize, 5].c(), &dev)).into_dim::<Ix2>();
    let _ = rt::linalg::det_f(a.view()).rstsr_unwrap();
    println!("sum_f      per call: {:8.1} us", time(300, || { let _: f64 = rt::sum_f(a.view()).rstsr_unwrap(); }));
    println!("det_f      per call: {:8.1} us", time(300, || { let _ = rt::linalg::det_f(a.view()).rstsr_unwrap(); }));
    println!("slogdet_f  per call: {:8.1} us", time(300, || { let _ = rt::linalg::slogdet_f(a.view()).rstsr_unwrap(); }));
    println!("inv_f      per call: {:8.1} us", time(300, || { let _ = rt::linalg::inv_f(a.view()).rstsr_unwrap(); }));
    println!("solve_tri  per call: {:8.1} us", time(300, || { let _ = rt::linalg::solve_triangular_f((a.view(), a.view())).rstsr_unwrap(); }));
    let spd = rt::asarray(({
        let mut v = vec![0.0f64; 25];
        for i in 0..5 { for j in 0..5 { v[i * 5 + j] = if i == j { 6.0 } else { 0.1 * (i + j) as f64 }; } }
        v
    }, [5usize, 5].c(), &dev)).into_dim::<Ix2>();
    println!("cholesky   per call: {:8.1} us", time(300, || { let _ = rt::linalg::cholesky_f(spd.view()).rstsr_unwrap(); }));
    println!("matrix_norm per call:{:8.1} us", time(300, || { let _ = rt::linalg::matrix_norm_f((a.view(), 2)).rstsr_unwrap(); }));

    let n = 200usize;
    let mut vals = vec![0.0f64; n * 25];
    for k in 0..n {
        for i in 0..5 {
            for j in 0..5 {
                vals[k * 25 + i * 5 + j] =
                    if i == j { 5.0 + k as f64 * 0.001 } else { 0.1 * ((i + j) as f64) };
            }
        }
    }
    let b: Tensor<f64, DeviceCuda, IxD> = rt::asarray((vals, [n, 5, 5].c(), &dev)).into_dim::<IxD>();
    let _ = rt::linalg::det_f(b.view()).rstsr_unwrap();
    let t = Instant::now();
    let _ = rt::linalg::det_f(b.view()).rstsr_unwrap();
    let e = t.elapsed().as_secs_f64() * 1e6;
    println!("det batch[{n}]: {:8.1} us total, {:.1} us/slice", e, e / n as f64);
}
