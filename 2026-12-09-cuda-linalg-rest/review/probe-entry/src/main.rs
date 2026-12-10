//! Entry-layer probes: (1) the batch order of `det`/`slogdet` on a 2-D batch
//! under a column-major device, (2) the documented singularity policy of
//! `det`/`slogdet`/`inv`/`matrix_power`.
use rstsr::cuda::prelude::*;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::RSTSRResultAPI;
use rstsr_linalg_traits::traits_def::NormOrd;

fn host<'a, T, Tr, D>(t: &'a TensorAny<Tr, T, DeviceCuda, D>) -> Vec<T>
where
    T: rstsr_cuda::dtype::CudaDType,
    Tr: DataAPI<Data = <DeviceCuda as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
{
    let contig = t.to_contig(RowMajor);
    let v = DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap();
    let offset = contig.layout().offset();
    let size = contig.layout().size();
    v[offset..offset + size].to_vec()
}

/// Batch `[2, 3]` of 2x2 matrices whose determinant is `1 + 10 * index`.
/// `slices[i * 3 + j]` is the matrix of batch element `(i, j)` in row-major
/// form.
fn batch_values() -> Vec<Vec<f64>> {
    (0..6)
        .map(|k| {
            let d = 1.0 + 10.0 * k as f64;
            vec![d, 0.0, 0.0, 1.0]
        })
        .collect()
}

fn stacked(dev: &DeviceCuda, order: FlagOrder) -> Tensor<f64, DeviceCuda, IxD> {
    let (b0, b1, m) = (2usize, 3usize, 2usize);
    let slices = batch_values();
    let mut flat = vec![0.0; b0 * b1 * m * m];
    for k in 0..b0 * b1 {
        for kk in 0..m * m {
            // row-major into the physical offset of the target layout
            let (i, j, r, c) = (k / b1, k % b1, kk / m, kk % m);
            let idx = match order {
                RowMajor => ((i * b1 + j) * m + r) * m + c,
                ColMajor => r + c * m + i * m * m + j * m * m * b0,
            };
            flat[idx] = slices[k][kk];
        }
    }
    let shape = match order {
        RowMajor => vec![b0, b1, m, m],
        ColMajor => vec![m, m, b0, b1],
    };
    match order {
        RowMajor => rt::asarray((flat, shape.c(), dev)),
        ColMajor => rt::asarray((flat, shape.f(), dev)),
    }
}

fn det_batch_probe() {
    println!("== det/slogdet on a [2, 3] batch");
    let mut dev = DeviceCuda::default();
    for order in [RowMajor, ColMajor] {
        dev.set_default_order(order);
        let a = stacked(&dev, order);
        let det: Vec<f64> = host(&rt::linalg::det(a.view()));
        let res = rt::linalg::slogdet(a.view());
        let (sign, logabs): (Vec<f64>, Vec<f64>) = (host(&res.sign), host(&res.logabsdet));
        println!("  {order:?}: shape {:?}", a.shape());
        println!("    det    (C order log.) {det:?}");
        println!("    sign   (C order log.) {sign:?}");
        println!("    logabs (C order log.) {logabs:?}");
        let expected: Vec<f64> = (0..6).map(|k| 1.0 + 10.0 * k as f64).collect();
        let expected_log: Vec<f64> = expected.iter().map(|v| v.ln()).collect();
        let det_ok = det.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-12);
        let log_ok = logabs.iter().zip(&expected_log).all(|(a, b)| (a - b).abs() < 1e-12);
        println!("    det in batch order: {det_ok}; logabs in batch order: {log_ok}");
    }
}

fn singular_probes() {
    println!("== singularity policy (default: poison, opt-in flag: raise)");
    let mut dev = DeviceCuda::default();
    dev.set_default_order(RowMajor);
    let _ = rt::cuda::linalg::poisoned_f(&dev);
    let a = rt::asarray((vec![1.0f64, 2.0, 2.0, 4.0], [2, 2].c(), &dev)).into_dim::<Ix2>();

    let d = rt::linalg::det_f(a.view());
    println!("  det: is_err={} value={:?}", d.is_err(), d.as_ref().ok().map(|t| host(t)));
    println!("  poison after det: {:?}", rt::cuda::linalg::poisoned_f(&dev).rstsr_unwrap().map(|r| (r.routine, r.slice, r.info)));
    if let Ok(d) = d {
        let v = host(&d);
        println!("    det value is NaN: {}", v[0].is_nan());
    }

    let s = rt::linalg::slogdet_f(a.view());
    println!("  slogdet: is_err={}", s.is_err());
    let _ = rt::cuda::linalg::poisoned_f(&dev);

    let inv = rt::linalg::inv_f(a.view());
    println!("  inv: is_err={} values={:?}", inv.is_err(), inv.as_ref().ok().map(|t| host(t)));
    let _ = rt::cuda::linalg::poisoned_f(&dev);

    let mp = rt::linalg::matrix_power_f((a.view(), -1));
    println!("  matrix_power(-1): is_err={} values={:?}", mp.is_err(), mp.as_ref().ok().map(|t| host(t)));
    println!(
        "  poison after matrix_power: {:?}",
        rt::cuda::linalg::poisoned_f(&dev).rstsr_unwrap().map(|r| (r.routine, r.slice, r.info))
    );

    // the opt-in flag: the calls raise instead
    let mut dev2 = DeviceCuda::default();
    let mut flags = dev2.flags();
    flags.linalg_check_info = true;
    dev2.set_flags_override(Some(flags));
    dev2.set_default_order(RowMajor);
    let b = rt::asarray((vec![1.0f64, 2.0, 2.0, 4.0], [2, 2].c(), &dev2)).into_dim::<Ix2>();
    let d2 = rt::linalg::det_f(b.view());
    println!("  flag det: is_err={} err={:?}", d2.is_err(), d2.as_ref().err());
    let mp2 = rt::linalg::matrix_power_f((b.view(), -1));
    println!("  flag matrix_power(-1): is_err={} err={:?}", mp2.is_err(), mp2.as_ref().err());
}

fn matrix_power_inplace_probe() {
    println!("== matrix_power(-1) on an owned singular base (in place)");
    let mut dev = DeviceCuda::default();
    dev.set_default_order(RowMajor);
    let a = rt::asarray((vec![1.0f64, 2.0, 2.0, 4.0], [2, 2].c(), &dev)).into_dim::<Ix2>();
    let before: Vec<f64> = host(&a);
    let out = rt::linalg::matrix_power_f((a, -1));
    println!("  is_err={} out={:?} (input before {before:?})", out.is_err(), out.as_ref().ok().map(|t| host(t)));
    let _ = rt::cuda::linalg::poisoned_f(&dev);
}

fn main() {
    det_batch_probe();
    singular_probes();
    solve_general_probe();
    norm_keepdims_probe();
    matrix_rank_probe();
    matrix_power_inplace_probe();
}

fn solve_general_probe() {
    println!("== solve_general on a singular system");
    let mut dev = DeviceCuda::default();
    for order in [RowMajor, ColMajor] {
        dev.set_default_order(order);
        let a = rt::asarray((vec![1.0f64, 2.0, 2.0, 4.0], [2, 2].c(), &dev)).into_dim::<Ix2>();
        let b = rt::asarray((vec![1.0f64, 2.0], [2, 1].c(), &dev)).into_dim::<Ix2>();
        let _ = rt::cuda::linalg::poisoned_f(&dev);
        let x = rt::linalg::solve_general_f((a.view(), b.view()));
        println!("  {order:?}: is_err={} x={:?}", x.is_err(), x.as_ref().ok().map(|t| host(t)));
        println!("    poison: {:?}", rt::cuda::linalg::poisoned_f(&dev).rstsr_unwrap().map(|r| (r.routine, r.slice, r.info)));
    }
}

fn norm_keepdims_probe() {
    println!("== matrix_norm keepdims on a [2, 3] batch");
    let mut dev = DeviceCuda::default();
    for order in [RowMajor, ColMajor] {
        dev.set_default_order(order);
        let a = stacked(&dev, order);
        let n = rt::linalg::matrix_norm_f((a.view(), (NormOrd::Fro, true)));
        let v: Vec<f64> = host(n.as_ref().as_ref().unwrap());
        println!("  {order:?}: is_err={} values {v:?}", n.is_err());
    }
}

fn matrix_rank_probe() {
    println!("== matrix_rank on a [2, 3] batch");
    let mut dev = DeviceCuda::default();
    for order in [RowMajor, ColMajor] {
        dev.set_default_order(order);
        let a = stacked(&dev, order);
        let r = rt::linalg::matrix_rank((a.view(), None));
        let v: Vec<usize> = host(&r);
        println!("  {order:?}: shape {:?} ranks {v:?}", r.shape());
    }
}
