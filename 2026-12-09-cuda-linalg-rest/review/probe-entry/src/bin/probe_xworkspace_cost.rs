//! Round-2 probe: per-call cost of the X workspace pin/free on a batched entry.
use rstsr::cuda::prelude::*;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::RSTSRResultAPI;
use std::time::Instant;

fn main() {
    let dev = DeviceCuda::default();
    // 500 stacked 5x5 matrices: 500 Xgetrf calls, each allocating the (zero-host-size) workspace
    let n = 500usize;
    let mut vals = vec![0.0f64; n * 25];
    for k in 0..n {
        for i in 0..5 {
            for j in 0..5 {
                vals[k * 25 + i * 5 + j] = if i == j { 5.0 + k as f64 * 0.001 } else { 0.1 * ((i + j) as f64) };
            }
        }
    }
    let a: Tensor<f64, DeviceCuda, IxD> = rt::asarray((vals, [n, 5, 5].c(), &dev)).into_dim::<IxD>();
    // warm up once
    let _ = rt::linalg::det_f(a.view()).rstsr_unwrap();
    let t = Instant::now();
    let d = rt::linalg::det_f(a.view()).rstsr_unwrap();
    let stacked = t.elapsed();
    println!("det_f batch[{n}]: {:?} ({:?}/slice), first {:?}", stacked, stacked / n as u32, d.i(0));
    // the same number of Xgetrf calls, one slice at a time
    let t = Instant::now();
    let mut acc = 0.0;
    for k in 0..n {
        let s: Tensor<f64, DeviceCuda, Ix2> = a.i((k, .., ..)).into_dim::<Ix2>().into_owned();
        acc += rt::linalg::det_f(s.view()).rstsr_unwrap().to_scalar();
    }
    let looped = t.elapsed();
    println!("det_f loop {n}: {:?} ({:?}/slice), acc {acc}", looped, looped / n as u32);
}
