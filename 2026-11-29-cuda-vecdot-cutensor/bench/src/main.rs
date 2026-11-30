//! Micro-benchmark: cuTENSOR on vecdot-shaped contractions.
//!
//! Cases (row-major operands, `t = 10` by default):
//!   c1  `pi,pi->p`     row-wise dot (output contiguous)
//!   c2  `pi,tpi->p`    dot summed over the time axis too (3-D second operand)
//!   c2b `pi,tpi->tp`   per-time dot (the broadcast reading; extra case)
//!   c3  `pi,pi->i`     column-wise dot (output contiguous)
//!   c4  `pi,ip->p`     second operand stored (i, p) row-major
//!   c4v `pi,ip->p`     second operand stored (p, i) row-major, viewed transposed
//!   dot1d `i,i->`      long 1-D dot (the read-2 bandwidth roof)
//!   triad              2 reads + 1 write (the streaming roof)
//!
//! Per cell:
//!   einsum         cuTENSOR through the rstsr einsum engine, output allocated
//!   einsum_out     the same engine into a preallocated output
//!   plan           the wrapper's held `Plan` (cuTENSOR floor, no engine front-end)
//!   vecdot         the hand kernel through `rt::vecdot`, output allocated
//!   vecdot_from    the hand kernel into a preallocated output
//!   vecdot_copy    (c4 only) materialize b^T into (p, i), then run the hand kernel
//!
//! CSV on stdout: trial,case,dtype,p,i,t,impl,median_ms,gbps,bytes,err
//! `gbps` is effective bandwidth on the ideal traffic (A + B + D bytes);
//! `err` is the worst `|got - want| / (atol + rtol |want|)` against a host
//! f64 reference (NaN for refused layouts). Env knobs: RSTSR_BENCH_TIME
//! (budget seconds per repeat), RSTSR_BENCH_REPEAT, RSTSR_BENCH_TRIALS,
//! RSTSR_BENCH_WARMUP, RSTSR_BENCH_SIZES (comma list).

use std::time::Instant;

use cudarc::cutensor::sys;
use rstsr::prelude::*;
use rstsr_cuda::cutensor_wrap;
use rstsr_cuda::cutensor_wrap::plan::{Plan, PlanPreference};
use rstsr_cuda::cutensor_wrap::{CutensorWorkspace, OperationDescriptor, TensorDescriptor};
use rstsr_cuda::prelude_dev::*;
use rstsr_cuda::registry::is_available;

pub struct Cfg {
    budget: f64,
    repeat: usize,
    sizes: Vec<usize>,
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Uniform data in [-1, 1), seeded (xorshift64*); never 1 ulp of 2.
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

/// Median per-call wall time over `repeat` samples of `n_iter` back-to-back
/// calls (host enqueue + GPU, the way the entry point is used).
fn ms_of(dev: &DeviceCuda, cfg: &Cfg, mut f: impl FnMut()) -> f64 {
    for _ in 0..4 {
        f();
    }
    dev.synchronize();
    let t0 = Instant::now();
    f();
    dev.synchronize();
    let one = t0.elapsed().as_secs_f64().max(1e-7);
    let n_iter = ((cfg.budget / one) as usize).clamp(1, 20000);
    let mut samples = Vec::with_capacity(cfg.repeat);
    for _ in 0..cfg.repeat {
        let t0 = Instant::now();
        for _ in 0..n_iter {
            f();
        }
        dev.synchronize();
        samples.push(t0.elapsed().as_secs_f64() / n_iter as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2] * 1e3
}

/// One CSV row (stdout) plus a compact human line (stderr).
#[allow(clippy::too_many_arguments)]
fn record(
    trial: usize,
    case: &str,
    dtype: &str,
    p: usize,
    i: usize,
    t: usize,
    imp: &str,
    ms: f64,
    bytes: u64,
    err: f64,
) {
    let gbps = bytes as f64 / (ms * 1e-3) / 1e9;
    println!("{trial},{case},{dtype},{p},{i},{t},{imp},{ms:.6},{gbps:.1},{bytes},{err:.3e}");
    eprintln!("  {case:5} {dtype} p={p:<5} i={i:<5} t={t:<2} {imp:13} {ms:9.4} ms  {gbps:7.1} GB/s  err {err:.1e}");
}

macro_rules! suite {
    ($modname:ident, $ty:ty, $dtype:expr, $atol:expr, $rtol:expr, $compute:expr) => {
        mod $modname {
            use super::*;

            const ATOL: f64 = $atol;
            const RTOL: f64 = $rtol;
            const SZ: u64 = core::mem::size_of::<$ty>() as u64;

            type V<'a> = TensorView<'a, $ty, DeviceCuda, IxD>;
            type T2 = Tensor<$ty, DeviceCuda, IxD>;

            fn host(t: &T2) -> Vec<$ty> {
                DeviceToCpuAPI::<$ty>::to_cpu_vec(t.to_contig(RowMajor).storage()).rstsr_unwrap()
            }

            fn make(dev: &DeviceCuda, shape: &[usize], raw: Vec<f64>) -> T2 {
                let v: Vec<$ty> = raw.into_iter().map(|x| x as $ty).collect();
                rt::asarray((v, dev)).into_shape(shape.to_vec())
            }

            fn zeros(dev: &DeviceCuda, shape: &[usize]) -> T2 {
                if shape.is_empty() {
                    rt::zeros(([1], dev)).into_shape(vec![] as Vec<usize>)
                } else {
                    rt::zeros((shape.to_vec(), dev))
                }
            }

            fn err(got: &[$ty], want: &[f64]) -> f64 {
                assert_eq!(
                    got.len(),
                    want.len(),
                    "output length {} vs {}",
                    got.len(),
                    want.len()
                );
                let mut worst = 0.0f64;
                for (g, w) in got.iter().zip(want) {
                    let e = (*g as f64 - w).abs() / (ATOL + RTOL * w.abs());
                    if e > worst {
                        worst = e;
                    }
                }
                assert!(
                    worst <= 1.0,
                    "{}: |got-want| exceeds atol + rtol|want| (worst {worst:.3e})",
                    $dtype
                );
                worst
            }

            fn build_plan(
                dev: &DeviceCuda,
                a: &V<'_>,
                b: &V<'_>,
                d: &T2,
                modes: (&[i32], &[i32], &[i32]),
            ) -> (Plan, Option<CutensorWorkspace>, f64) {
                let handle = dev
                    .ordinal_obj()
                    .cutensor()
                    .expect("cutensor handle")
                    .clone();
                let ws = dev
                    .stream()
                    .cutensor_workspace(dev.flags().cutensor_workspace_bytes)
                    .map(|w| CutensorWorkspace::from_slot(w.clone()));
                let limit = ws.as_ref().map_or(0, |w| w.len() as u64);
                let t0 = Instant::now();
                let desc_a = TensorDescriptor::new::<$ty>(&handle, a).unwrap();
                let desc_b = TensorDescriptor::new::<$ty>(&handle, b).unwrap();
                let desc_d = TensorDescriptor::new::<$ty>(&handle, &d.view()).unwrap();
                let ident = sys::cutensorOperator_t::CUTENSOR_OP_IDENTITY;
                let (ma, mb, md) = modes;
                let op = OperationDescriptor::new_contraction::<$ty>(
                    &handle, &desc_a, ma, ident, &desc_b, mb, ident, &desc_d, md, &desc_d, md,
                    $compute,
                )
                .unwrap();
                let pref = PlanPreference::new(
                    &handle,
                    sys::cutensorAlgo_t::CUTENSOR_ALGO_DEFAULT,
                    sys::cutensorJitMode_t::CUTENSOR_JIT_MODE_NONE,
                )
                .unwrap();
                let plan = Plan::new(&handle, op, &pref, limit).unwrap();
                let build_ms = t0.elapsed().as_secs_f64() * 1e3;
                (plan, ws, build_ms)
            }

            #[allow(clippy::too_many_arguments)]
            fn cutensor_variants(
                dev: &DeviceCuda,
                cfg: &Cfg,
                trial: usize,
                case: &str,
                p: usize,
                i: usize,
                t: usize,
                subs: &str,
                a: &V<'_>,
                b: &V<'_>,
                want: &[f64],
                out_shape: &[usize],
                modes: (&[i32], &[i32], &[i32]),
                bytes: u64,
            ) {
                if trial == 0 {
                    dev.synchronize();
                    let t0 = Instant::now();
                    let c = rt::cuda::einsum(subs, (a, b), true, None);
                    dev.synchronize();
                    let cold = t0.elapsed().as_secs_f64() * 1e3;
                    let e = err(&host(&c), want);
                    record(trial, case, $dtype, p, i, t, "cold_einsum", cold, bytes, e);
                }

                let ms = ms_of(dev, cfg, || {
                    let c = rt::cuda::einsum(subs, (a, b), true, None);
                    std::hint::black_box(&c);
                });
                let c = rt::cuda::einsum(subs, (a, b), true, None);
                let e = err(&host(&c), want);
                record(trial, case, $dtype, p, i, t, "einsum", ms, bytes, e);

                let mut d = zeros(dev, out_shape);
                let ms = ms_of(dev, cfg, || {
                    rt::cuda::einsum_with_output(subs, (a, b), true, None, d.view_mut());
                });
                rt::cuda::einsum_with_output(subs, (a, b), true, None, d.view_mut());
                let e = err(&host(&d), want);
                record(trial, case, $dtype, p, i, t, "einsum_out", ms, bytes, e);

                let (plan, ws, build_ms) = build_plan(dev, a, b, &d, modes);
                record(
                    trial,
                    case,
                    $dtype,
                    p,
                    i,
                    t,
                    "plan_build",
                    build_ms,
                    bytes,
                    0.0,
                );
                let ms = ms_of(dev, cfg, || {
                    plan.contract(
                        dev,
                        a.view(),
                        b.view(),
                        None::<V<'_>>,
                        d.view_mut(),
                        1.0,
                        0.0,
                        ws.as_ref(),
                    )
                    .unwrap();
                });
                plan.contract(
                    dev,
                    a.view(),
                    b.view(),
                    None::<V<'_>>,
                    d.view_mut(),
                    1.0,
                    0.0,
                    ws.as_ref(),
                )
                .unwrap();
                let e = err(&host(&d), want);
                record(trial, case, $dtype, p, i, t, "plan", ms, bytes, e);
            }

            #[allow(clippy::too_many_arguments)]
            fn vecdot_variants(
                dev: &DeviceCuda,
                cfg: &Cfg,
                trial: usize,
                case: &str,
                p: usize,
                i: usize,
                t: usize,
                a: &V<'_>,
                b: &V<'_>,
                axes: (isize, isize),
                out_shape: &[usize],
                want: &[f64],
                bytes: u64,
            ) {
                if let Err(e) = rt::vecdot_f(a, b, axes) {
                    eprintln!("  {case:5} {} p={p} i={i}: vecdot refused: {e}", $dtype);
                    println!(
                        "{trial},{case},{},{p},{i},{t},vecdot_refused,NaN,NaN,{bytes},NaN",
                        $dtype
                    );
                    return;
                }
                let ms = ms_of(dev, cfg, || {
                    let c = rt::vecdot(a, b, axes);
                    std::hint::black_box(&c);
                });
                let c = rt::vecdot(a, b, axes);
                let e = err(&host(&c), want);
                record(trial, case, $dtype, p, i, t, "vecdot", ms, bytes, e);

                let mut d = zeros(dev, out_shape);
                let ms = ms_of(dev, cfg, || {
                    rt::vecdot_from(d.view_mut(), a, b, axes);
                });
                rt::vecdot_from(d.view_mut(), a, b, axes);
                let e = err(&host(&d), want);
                record(trial, case, $dtype, p, i, t, "vecdot_from", ms, bytes, e);
            }

            /// c4 workaround: per call, materialize b^T (contiguous (p, i)) then dot.
            #[allow(clippy::too_many_arguments)]
            fn vecdot_copy(
                dev: &DeviceCuda,
                cfg: &Cfg,
                trial: usize,
                p: usize,
                i: usize,
                a: &V<'_>,
                b: &V<'_>,
                want: &[f64],
                bytes: u64,
            ) {
                let mut d = zeros(dev, &[p]);
                let ms = ms_of(dev, cfg, || {
                    let btv = b.t();
                    let bt = btv.to_contig(RowMajor);
                    rt::vecdot_from(d.view_mut(), a, &bt.view(), (1isize, 1isize));
                });
                let btv = b.t();
                let bt = btv.to_contig(RowMajor);
                rt::vecdot_from(d.view_mut(), a, &bt.view(), (1isize, 1isize));
                let e = err(&host(&d), want);
                record(trial, "c4", $dtype, p, i, 0, "vecdot_copy", ms, bytes, e);
            }

            fn dot1d(dev: &DeviceCuda, cfg: &Cfg, trial: usize, n: usize) {
                let av = data(n, 0x4444);
                let bv = data(n, 0x5555);
                let a = make(dev, &[n], av.clone());
                let b = make(dev, &[n], bv.clone());
                let want = vec![av.iter().zip(&bv).map(|(x, y)| x * y).sum::<f64>()];
                let bytes = (2 * n as u64 + 1) * SZ;
                cutensor_variants(
                    dev,
                    cfg,
                    trial,
                    "dot1d",
                    n,
                    0,
                    0,
                    "i,i->",
                    &a.view(),
                    &b.view(),
                    &want,
                    &[],
                    (&[0], &[0], &[]),
                    bytes,
                );
                vecdot_variants(
                    dev,
                    cfg,
                    trial,
                    "dot1d",
                    n,
                    0,
                    0,
                    &a.view(),
                    &b.view(),
                    (0, 0),
                    &[],
                    &want,
                    bytes,
                );
            }

            fn triad(dev: &DeviceCuda, cfg: &Cfg, trial: usize) {
                let n = 2048 * 2048;
                let av = data(n, 0x6666);
                let bv = data(n, 0x7777);
                let a = make(dev, &[n], av.clone());
                let b = make(dev, &[n], bv.clone());
                let mut c = zeros(dev, &[n]);
                let e = {
                    rt::add_with_output(&a, &b, c.view_mut());
                    let got = host(&c);
                    let want: Vec<f64> = av.iter().zip(&bv).map(|(x, y)| x + y).collect();
                    err(&got, &want)
                };
                let bytes = 3 * n as u64 * SZ;
                let ms = ms_of(dev, cfg, || {
                    rt::add_with_output(&a, &b, c.view_mut());
                });
                record(trial, "triad", $dtype, n, 0, 0, "add_out", ms, bytes, e);
            }

            fn shape_cells(dev: &DeviceCuda, cfg: &Cfg, trial: usize, p: usize, i: usize) {
                let t = 10usize;
                let n = p * i;
                let av = data(n, 0x1111);
                let bv = data(n, 0x2222);
                let a = make(dev, &[p, i], av.clone());
                let b = make(dev, &[p, i], bv.clone());
                let (a64, b64) = (av, bv);

                // c1: pi,pi->p
                let want1: Vec<f64> = (0..p)
                    .map(|r| (0..i).map(|c| a64[r * i + c] * b64[r * i + c]).sum())
                    .collect();
                let bytes = ((2 * n + p) as u64) * SZ;
                cutensor_variants(
                    dev,
                    cfg,
                    trial,
                    "c1",
                    p,
                    i,
                    0,
                    "pi,pi->p",
                    &a.view(),
                    &b.view(),
                    &want1,
                    &[p],
                    (&[0, 1], &[0, 1], &[0]),
                    bytes,
                );
                vecdot_variants(
                    dev,
                    cfg,
                    trial,
                    "c1",
                    p,
                    i,
                    0,
                    &a.view(),
                    &b.view(),
                    (1, 1),
                    &[p],
                    &want1,
                    bytes,
                );

                // c3: pi,pi->i
                let want3: Vec<f64> = (0..i)
                    .map(|c| (0..p).map(|r| a64[r * i + c] * b64[r * i + c]).sum())
                    .collect();
                let bytes = ((2 * n + i) as u64) * SZ;
                cutensor_variants(
                    dev,
                    cfg,
                    trial,
                    "c3",
                    p,
                    i,
                    0,
                    "pi,pi->i",
                    &a.view(),
                    &b.view(),
                    &want3,
                    &[i],
                    (&[0, 1], &[0, 1], &[1]),
                    bytes,
                );
                vecdot_variants(
                    dev,
                    cfg,
                    trial,
                    "c3",
                    p,
                    i,
                    0,
                    &a.view(),
                    &b.view(),
                    (0, 0),
                    &[i],
                    &want3,
                    bytes,
                );

                // c4: pi,ip->p with b stored (i,p)
                let b4 = make(dev, &[i, p], b64.clone());
                let want4: Vec<f64> = (0..p)
                    .map(|r| (0..i).map(|c| a64[r * i + c] * b64[c * p + r]).sum())
                    .collect();
                let bytes4 = ((2 * n + p) as u64) * SZ;
                cutensor_variants(
                    dev,
                    cfg,
                    trial,
                    "c4",
                    p,
                    i,
                    0,
                    "pi,ip->p",
                    &a.view(),
                    &b4.view(),
                    &want4,
                    &[p],
                    (&[0, 1], &[1, 0], &[0]),
                    bytes4,
                );
                vecdot_variants(
                    dev,
                    cfg,
                    trial,
                    "c4",
                    p,
                    i,
                    0,
                    &a.view(),
                    &b4.view(),
                    (1, 0),
                    &[p],
                    &want4,
                    bytes4,
                );
                vecdot_copy(dev, cfg, trial, p, i, &a.view(), &b4.view(), &want4, bytes4);

                // c4v: same expression, b stored (p,i) and viewed transposed
                let bview = b.view();
                let bv_view = bview.t();
                cutensor_variants(
                    dev,
                    cfg,
                    trial,
                    "c4v",
                    p,
                    i,
                    0,
                    "pi,ip->p",
                    &a.view(),
                    &bv_view,
                    &want1,
                    &[p],
                    (&[0, 1], &[1, 0], &[0]),
                    bytes4,
                );
                vecdot_variants(
                    dev,
                    cfg,
                    trial,
                    "c4v",
                    p,
                    i,
                    0,
                    &a.view(),
                    &bv_view,
                    (1, 0),
                    &[p],
                    &want1,
                    bytes4,
                );

                // c2 / c2b
                let bv3 = data(t * n, 0x3333);
                let b3 = make(dev, &[t, p, i], bv3.clone());
                let want2: Vec<f64> = (0..p)
                    .map(|r| {
                        (0..t)
                            .map(|tt| {
                                (0..i)
                                    .map(|c| a64[r * i + c] * bv3[(tt * p + r) * i + c])
                                    .sum::<f64>()
                            })
                            .sum()
                    })
                    .collect();
                let bytes2 = ((n + t * n + p) as u64) * SZ;
                cutensor_variants(
                    dev,
                    cfg,
                    trial,
                    "c2",
                    p,
                    i,
                    t,
                    "pi,tpi->p",
                    &a.view(),
                    &b3.view(),
                    &want2,
                    &[p],
                    (&[1, 2], &[0, 1, 2], &[1]),
                    bytes2,
                );
                let want2b: Vec<f64> = (0..t)
                    .flat_map(|tt| (0..p).map(move |r| (tt, r)))
                    .map(|(tt, r)| {
                        (0..i)
                            .map(|c| a64[r * i + c] * bv3[(tt * p + r) * i + c])
                            .sum()
                    })
                    .collect();
                let bytes2b = ((n + t * n + t * p) as u64) * SZ;
                cutensor_variants(
                    dev,
                    cfg,
                    trial,
                    "c2b",
                    p,
                    i,
                    t,
                    "pi,tpi->tp",
                    &a.view(),
                    &b3.view(),
                    &want2b,
                    &[t, p],
                    (&[1, 2], &[0, 1, 2], &[0, 1]),
                    bytes2b,
                );
            }

            pub fn run(dev: &DeviceCuda, cfg: &Cfg, trial: usize) {
                for &p in &cfg.sizes {
                    for &i in &cfg.sizes {
                        shape_cells(dev, cfg, trial, p, i);
                    }
                }
                dot1d(dev, cfg, trial, 1 << 20);
                dot1d(dev, cfg, trial, 1 << 23);
                triad(dev, cfg, trial);
            }

            /// n_out-starved and full-reduction cells (separate pass, `RSTSR_BENCH_MODE=extra`).
            fn full_cell(dev: &DeviceCuda, cfg: &Cfg, trial: usize, p: usize, i: usize) {
                let n = p * i;
                let av = data(n, 0x1111);
                let bv = data(n, 0x2222);
                let a = make(dev, &[p, i], av.clone());
                let b = make(dev, &[p, i], bv.clone());
                let want = vec![av.iter().zip(&bv).map(|(x, y)| x * y).sum::<f64>()];
                let bytes = (2 * n as u64 + 1) * SZ;
                cutensor_variants(
                    dev,
                    cfg,
                    trial,
                    "full",
                    p,
                    i,
                    0,
                    "pi,pi->",
                    &a.view(),
                    &b.view(),
                    &want,
                    &[],
                    (&[0, 1], &[0, 1], &[]),
                    bytes,
                );
                let axes = || {
                    (
                        AxesIndex::Vec(vec![0isize, 1]),
                        AxesIndex::Vec(vec![0isize, 1]),
                    )
                };
                if let Err(e) = rt::vecdot_f(&a, &b, axes()) {
                    eprintln!("  full {} p={p} i={i}: vecdot refused: {e}", $dtype);
                    println!(
                        "{trial},full,{},{p},{i},0,vecdot_refused,NaN,NaN,{bytes},NaN",
                        $dtype
                    );
                    return;
                }
                let ms = ms_of(dev, cfg, || {
                    let c = rt::vecdot(&a, &b, axes());
                    std::hint::black_box(&c);
                });
                let c = rt::vecdot(&a, &b, axes());
                let e = err(&host(&c), &want);
                record(trial, "full", $dtype, p, i, 0, "vecdot", ms, bytes, e);
                let mut d = zeros(dev, &[]);
                let ms = ms_of(dev, cfg, || {
                    rt::vecdot_from(d.view_mut(), &a, &b, axes());
                });
                rt::vecdot_from(d.view_mut(), &a, &b, axes());
                let e = err(&host(&d), &want);
                record(trial, "full", $dtype, p, i, 0, "vecdot_from", ms, bytes, e);
            }

            fn c1_extra(dev: &DeviceCuda, cfg: &Cfg, trial: usize, p: usize, i: usize) {
                let n = p * i;
                let av = data(n, 0x1111);
                let bv = data(n, 0x2222);
                let a = make(dev, &[p, i], av.clone());
                let b = make(dev, &[p, i], bv.clone());
                let want: Vec<f64> = (0..p)
                    .map(|r| (0..i).map(|c| av[r * i + c] * bv[r * i + c]).sum())
                    .collect();
                let bytes = ((2 * n + p) as u64) * SZ;
                cutensor_variants(
                    dev,
                    cfg,
                    trial,
                    "c1x",
                    p,
                    i,
                    0,
                    "pi,pi->p",
                    &a.view(),
                    &b.view(),
                    &want,
                    &[p],
                    (&[0, 1], &[0, 1], &[0]),
                    bytes,
                );
                vecdot_variants(
                    dev,
                    cfg,
                    trial,
                    "c1x",
                    p,
                    i,
                    0,
                    &a.view(),
                    &b.view(),
                    (1, 1),
                    &[p],
                    &want,
                    bytes,
                );
            }

            /// n_out = 1..64 at fixed n = 16 Mi elements (DRAM): where does the
            /// output-tied grid stop saturating the card?
            pub fn run_cliff(dev: &DeviceCuda, cfg: &Cfg, trial: usize) {
                let n = 1usize << 24;
                for p in [1usize, 2, 4, 8, 16, 32, 64] {
                    c1_extra(dev, cfg, trial, p, n / p);
                }
            }

            pub fn run_extra(dev: &DeviceCuda, cfg: &Cfg, trial: usize) {
                for n in [1usize << 16, 1 << 18, 1 << 22, 1 << 24] {
                    dot1d(dev, cfg, trial, n);
                }
                for (p, i) in [
                    (64usize, 262144usize),
                    (262144, 64),
                    (512, 32768),
                    (32768, 512),
                ] {
                    c1_extra(dev, cfg, trial, p, i);
                }
                full_cell(dev, cfg, trial, 2048, 2048);
            }
        }
    };
}

suite!(
    suite_f64,
    f64,
    "f64",
    1e-9,
    1e-9,
    cutensor_wrap::compute_desc::desc_64f().unwrap()
);
suite!(
    suite_f32,
    f32,
    "f32",
    1e-2,
    1e-2,
    cutensor_wrap::compute_desc::desc_32f().unwrap()
);

fn warm_up(dev: &DeviceCuda, seconds: f64) {
    if seconds <= 0.0 {
        return;
    }
    let n = 1024 * 1024;
    let w: Tensor<f64, _, _> = rt::asarray((data(n, 0xdead), dev)).into_shape([1024, 1024]);
    let mut x: Tensor<f64, _, _> = rt::zeros(([1024, 1024], dev));
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < seconds {
        rt::add_with_output(&w, &w, x.view_mut());
    }
    dev.synchronize();
    eprintln!("warmed up {:.1} s", t0.elapsed().as_secs_f64());
}

fn main() {
    if !is_available() {
        eprintln!("CUDA is not available");
        std::process::exit(1);
    }
    let dev = DeviceCuda::new(0);
    let handle = dev.ordinal_obj().cutensor().expect("cutensor handle");
    eprintln!("cutensor: {:?}", handle.version());
    let cfg = Cfg {
        budget: env_f64("RSTSR_BENCH_TIME", 0.02),
        repeat: env_usize("RSTSR_BENCH_REPEAT", 3),
        sizes: std::env::var("RSTSR_BENCH_SIZES")
            .ok()
            .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![256, 512, 1024, 2048]),
    };
    let trials = env_usize("RSTSR_BENCH_TRIALS", 3);
    let warmup = env_f64("RSTSR_BENCH_WARMUP", 4.0);
    eprintln!(
        "sizes {:?}, budget {} s, repeat {}, trials {}, warmup {} s",
        cfg.sizes, cfg.budget, cfg.repeat, trials, warmup
    );
    warm_up(&dev, warmup);
    println!("trial,case,dtype,p,i,t,impl,median_ms,gbps,bytes,err");
    let mode = std::env::var("RSTSR_BENCH_MODE").unwrap_or_else(|_| "full".to_string());
    for trial in 0..trials {
        eprintln!("--- trial {trial} f64 ({mode}) ---");
        if mode == "extra" {
            suite_f64::run_extra(&dev, &cfg, trial);
        } else if mode == "cliff" {
            suite_f64::run_cliff(&dev, &cfg, trial);
        } else {
            suite_f64::run(&dev, &cfg, trial);
        }
        eprintln!("--- trial {trial} f32 ({mode}) ---");
        if mode == "extra" {
            suite_f32::run_extra(&dev, &cfg, trial);
        } else if mode == "cliff" {
            suite_f32::run_cliff(&dev, &cfg, trial);
        } else {
            suite_f32::run(&dev, &cfg, trial);
        }
    }
}
