//! Micro-benchmark: rstsr-cuda reduction entry points on the cases of
//! `bench_py/bench_reduce.py`.
//!
//! Cases are the same ids as the Python bench, plus two `_copy` rows that show
//! the user-level workaround cost where the CUDA plan refuses a layout.
//!
//! CSV on stdout:
//!   trial,lib,case,op,dtype,order,shape,axis,impl,median_ms,ideal_bytes,actual_bytes,err
//!
//! `median_ms` is wall time per call (host enqueue + GPU work, one
//! synchronize per repeat batch), the way the entry point is used.

use std::time::Instant;

use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;
use rstsr_cuda::registry::is_available;

pub struct Cfg {
    pub budget: f64,
    pub repeat: usize,
    pub trials: usize,
}

#[derive(Clone, Copy)]
pub struct Case {
    pub id: &'static str,
    pub op: &'static str,
    pub order: &'static str,
    pub shape: &'static [usize],
    pub axis: Option<isize>,
}

pub const CASES: &[Case] = &[
    Case { id: "sum_full", op: "sum", order: "any", shape: &[16 * 1024 * 1024], axis: None },
    Case { id: "sum_ax1_c2d", op: "sum", order: "C", shape: &[2048, 8192], axis: Some(1) },
    Case { id: "sum_ax0_c2d", op: "sum", order: "C", shape: &[2048, 8192], axis: Some(0) },
    Case { id: "sum_ax1_f2d", op: "sum", order: "F", shape: &[2048, 8192], axis: Some(1) },
    Case { id: "sum_ax0_f2d", op: "sum", order: "F", shape: &[2048, 8192], axis: Some(0) },
    Case { id: "sum_ax1_c3d", op: "sum", order: "C", shape: &[256, 256, 256], axis: Some(1) },
    Case { id: "sum_ax1_f3d", op: "sum", order: "F", shape: &[256, 256, 256], axis: Some(1) },
    Case { id: "sum_ax1_c3d_copy", op: "sum", order: "C", shape: &[256, 256, 256], axis: Some(1) },
    Case { id: "sum_ax1_stride2", op: "sum", order: "S", shape: &[1024, 8192], axis: Some(1) },
    Case { id: "sum_ax1_stride2_copy", op: "sum", order: "S", shape: &[1024, 8192], axis: Some(1) },
    Case { id: "mean_ax1_c2d", op: "mean", order: "C", shape: &[2048, 8192], axis: Some(1) },
    Case { id: "var_ax1_c2d", op: "var", order: "C", shape: &[2048, 8192], axis: Some(1) },
    Case { id: "var_ax0_c2d", op: "var", order: "C", shape: &[2048, 8192], axis: Some(0) },
    Case { id: "argmax_ax1_c2d", op: "argmax", order: "C", shape: &[2048, 8192], axis: Some(1) },
    Case { id: "argmax_ax0_c2d", op: "argmax", order: "C", shape: &[2048, 8192], axis: Some(0) },
    Case { id: "count_nonzero_ax1_c2d", op: "count_nonzero", order: "C", shape: &[2048, 8192], axis: Some(1) },
    Case { id: "any_ax1_c2d", op: "any", order: "C", shape: &[2048, 8192], axis: Some(1) },
    Case { id: "sum_ax0_c2d_short", op: "sum", order: "C", shape: &[16, 1048576], axis: Some(0) },
    Case { id: "sum_ax1_c2d_short", op: "sum", order: "C", shape: &[1048576, 16], axis: Some(1) },
    Case { id: "sum_ax1_small", op: "sum", order: "C", shape: &[256, 256], axis: Some(1) },
];

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Uniform data in [-1, 1), seeded (xorshift64*).
pub fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

fn out_el(case: &Case) -> usize {
    match case.axis {
        None => 1,
        Some(ax) => {
            let ax = if ax < 0 { (case.shape.len() as isize + ax) as usize } else { ax as usize };
            case.shape.iter().enumerate().filter(|(i, _)| *i != ax).map(|(_, d)| *d).product()
        },
    }
}

/// `(ideal, actual)` traffic in bytes.  `_copy` rows pay one extra read+write
/// of the whole input; CuPy's two-pass var is accounted for on the Python side.
fn bytes_of(case: &Case, itemsize: usize) -> (u64, u64) {
    let n: usize = case.shape.iter().product();
    let in_item = if case.op == "any" { 1 } else { itemsize };
    let out_item = match case.op {
        "argmax" => 8,
        "count_nonzero" => 8,
        "any" => 1,
        _ => itemsize,
    };
    let ideal = (n * in_item + out_el(case) * out_item) as u64;
    let actual = if case.id.ends_with("_copy") { (3 * n * itemsize + out_el(case) * out_item) as u64 } else { ideal };
    (ideal, actual)
}

/// `RED_BENCH_CASES=a,b` runs only those ids; unset runs the full matrix.
fn selected(case: &Case) -> bool {
    match std::env::var("RED_BENCH_CASES") {
        Ok(s) => s.split(',').any(|id| id.trim() == case.id),
        Err(_) => true,
    }
}

fn sanitize(s: &str) -> String {
    s.replace(',', ";").replace('\n', " ")
}

fn record(trial: usize, case: &Case, dtype: &str, ms: Option<f64>, ideal: u64, actual: u64, err: &str) {
    let shape = case.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x");
    let axis = match case.axis {
        None => String::new(),
        Some(a) => a.to_string(),
    };
    let ms_s = match ms {
        Some(v) => format!("{v:.6}"),
        None => "NaN".to_string(),
    };
    println!(
        "{trial},rstsr,{},{},{dtype},{},{shape},{axis},rstsr,{ms_s},{ideal},{actual},{}",
        case.id,
        case.op,
        case.order,
        sanitize(err)
    );
}

fn ms_of(dev: &DeviceCuda, cfg: &Cfg, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    for _ in 0..4 {
        f()?;
    }
    dev.synchronize();
    let t0 = Instant::now();
    f()?;
    dev.synchronize();
    let one = t0.elapsed().as_secs_f64().max(1e-7);
    let n_iter = ((cfg.budget / one) as usize).clamp(1, 20000);
    let mut samples = Vec::with_capacity(cfg.repeat);
    for _ in 0..cfg.repeat {
        let t0 = Instant::now();
        for _ in 0..n_iter {
            f()?;
        }
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() / n_iter as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    Ok(samples[samples.len() / 2] * 1e3)
}

fn measure<F>(dev: &DeviceCuda, cfg: &Cfg, trial: usize, case: &Case, dtype: &str, f: F)
where
    F: FnMut() -> Result<()>,
{
    let (ideal, actual) = bytes_of(case, if dtype == "f64" { 8 } else { 4 });
    match ms_of(dev, cfg, f) {
        Ok(ms) => record(trial, case, dtype, Some(ms), ideal, actual, ""),
        Err(e) => record(trial, case, dtype, None, ideal, actual, &format!("{e}")),
    }
}

macro_rules! suite {
    ($m:ident, $ty:ty, $dt:literal) => {
        pub mod $m {
            use super::*;

            fn vals(n: usize, seed: u64) -> Vec<$ty> {
                data(n, seed).into_iter().map(|x| x as $ty).collect()
            }

            pub fn run(dev: &DeviceCuda, cfg: &Cfg, trial: usize) {
                for case in CASES {
                    if selected(case) {
                        run_case(dev, cfg, trial, case);
                    }
                }
            }

            fn run_case(dev: &DeviceCuda, cfg: &Cfg, trial: usize, case: &Case) {
                let n: usize = case.shape.iter().product::<usize>();
                let seed = 0x9e37_79b9_7f4a_7c15 ^ (n as u64);
                let dup = if case.order == "S" { 2 } else { 1 };
                let v = vals(n * dup, seed);

                // `any` is a bool reduction; build the same mask for both dtype suites.
                if case.op == "any" {
                    let host: Vec<bool> = v.iter().map(|&x| x > 0.0).collect();
                    let cpu = DeviceCpuSerial::default();
                    let mh: Tensor<bool, DeviceCpuSerial, _> =
                        rt::asarray((host, &cpu)).into_shape(case.shape.to_vec());
                    let mask = mh.to_device(dev);
                    measure(dev, cfg, trial, case, $dt, || {
                        let _ = std::hint::black_box(mask.any_axes_f(case.axis.unwrap())?);
                        Ok(())
                    });
                    return;
                }

                macro_rules! body {
                    ($a:expr) => {{
                        let a = $a;
                        match case.id {
                            "sum_full" => measure(dev, cfg, trial, case, $dt, || {
                                let _ = std::hint::black_box(a.sum_axes_f(None)?);
                                Ok(())
                            }),
                            "sum_ax1_c2d" | "sum_ax0_c2d" | "sum_ax1_f2d" | "sum_ax0_f2d"
                            | "sum_ax0_c2d_short" | "sum_ax1_c2d_short" | "sum_ax1_small" => {
                                measure(dev, cfg, trial, case, $dt, || {
                                    let _ = std::hint::black_box(a.sum_axes_f(case.axis.unwrap())?);
                                    Ok(())
                                })
                            },
                            "sum_ax1_c3d" | "sum_ax1_f3d" => measure(dev, cfg, trial, case, $dt, || {
                                let _ = std::hint::black_box(a.sum_axes_f(case.axis.unwrap())?);
                                Ok(())
                            }),
                            "sum_ax1_c3d_copy" => measure(dev, cfg, trial, case, $dt, || {
                                let sw = a.swapaxes(1, 2);
                                let c = sw.to_contig(RowMajor);
                                let _ = std::hint::black_box(c.sum_axes_f(2)?);
                                Ok(())
                            }),
                            "sum_ax1_stride2" => measure(dev, cfg, trial, case, $dt, || {
                                let _ = std::hint::black_box(a.sum_axes_f(1)?);
                                Ok(())
                            }),
                            "sum_ax1_stride2_copy" => measure(dev, cfg, trial, case, $dt, || {
                                let c = a.to_contig(RowMajor);
                                let _ = std::hint::black_box(c.sum_axes_f(1)?);
                                Ok(())
                            }),
                            "mean_ax1_c2d" => measure(dev, cfg, trial, case, $dt, || {
                                let _ = std::hint::black_box(a.mean_axes_f(1)?);
                                Ok(())
                            }),
                            "var_ax1_c2d" | "var_ax0_c2d" => measure(dev, cfg, trial, case, $dt, || {
                                let _ = std::hint::black_box(a.var_axes_f(case.axis.unwrap())?);
                                Ok(())
                            }),
                            "argmax_ax1_c2d" | "argmax_ax0_c2d" => measure(dev, cfg, trial, case, $dt, || {
                                let _ = std::hint::black_box(a.argmax_axes_f(case.axis.unwrap())?);
                                Ok(())
                            }),
                            "count_nonzero_ax1_c2d" => measure(dev, cfg, trial, case, $dt, || {
                                let _ = std::hint::black_box(a.count_nonzero_axes_f(1)?);
                                Ok(())
                            }),
                            other => panic!("unknown case {other}"),
                        }
                    }};
                }

                match case.order {
                    "S" => {
                        let base = rt::asarray((v, dev)).into_shape([case.shape[0], case.shape[1], 2]);
                        body!(&base.i((.., .., 0)));
                    },
                    "F" => {
                        let rev: Vec<usize> = case.shape.iter().rev().copied().collect();
                        let a = rt::asarray((v, dev)).into_shape(rev).into_reverse_axes();
                        body!(&a);
                    },
                    _ => {
                        let a = rt::asarray((v, dev)).into_shape(case.shape.to_vec());
                        body!(&a);
                    },
                }
            }
        }
    };
}

suite!(f64_suite, f64, "f64");
suite!(f32_suite, f32, "f32");

fn main() {
    if !is_available() {
        eprintln!("no CUDA device available");
        std::process::exit(1);
    }
    let dev = DeviceCuda::new(0);
    let cfg = Cfg {
        budget: env_f64("RED_BENCH_TIME", 0.02),
        repeat: env_usize("RED_BENCH_REPEAT", 3),
        trials: env_usize("RED_BENCH_TRIALS", 3),
    };

    println!("trial,lib,case,op,dtype,order,shape,axis,impl,median_ms,ideal_bytes,actual_bytes,err");
    for trial in 0..cfg.trials {
        f64_suite::run(&dev, &cfg, trial);
        f32_suite::run(&dev, &cfg, trial);
    }
}
