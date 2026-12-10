//! Round-2 probe: the complex reduce paths whose plan picks split > 1 (untested in-tree).
use num::Complex;
use rstsr::cuda::prelude::*;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::RSTSRResultAPI;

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

fn data(n: usize) -> Vec<Complex<f64>> {
    (0..n).map(|i| { let x = i as f64; Complex::new((x * 0.37).sin() + 0.5, (x * 0.11).cos() - 0.25) }).collect()
}

fn close(a: &[Complex<f64>], b: &[Complex<f64>], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx} len");
    let scale = b.iter().map(|z| z.norm()).sum::<f64>().max(1.0);
    let diff = a.iter().zip(b).map(|(x, y)| (*x - *y).norm()).sum::<f64>();
    assert!(diff <= 1e-10 * scale, "{ctx}: diff {diff} scale {scale}");
}

fn main() {
    let dev = DeviceCuda::default();
    let cpu = DeviceCpuSerial::default();
    // [1024, 2048] sum axis 1: lanes=32, split=4 (warp combine)
    let v = data(1024 * 2048);
    let g = rt::asarray((v.clone(), [1024usize, 2048].c(), &dev)).into_dim::<Ix2>();
    let c = rt::asarray((v, [1024usize, 2048].c(), &cpu)).into_dim::<Ix2>();
    let got: Vec<Complex<f64>> = host(&rt::sum_with_args_f(g.view(), (1, false)).rstsr_unwrap());
    let want: Vec<Complex<f64>> = rt::sum_with_args_f(c.view(), (1, false)).rstsr_unwrap().to_vec();
    eprintln!("step1 ok");
    close(&got, &want, "[1024,2048] sum axis1");
    // [131072, 8] sum axis 0: lanes=1, split=512 (thread combine)
    let v = data(131072 * 8);
    let g = rt::asarray((v.clone(), [131072usize, 8].c(), &dev)).into_dim::<Ix2>();
    let c = rt::asarray((v, [131072usize, 8].c(), &cpu)).into_dim::<Ix2>();
    let got: Vec<Complex<f64>> = host(&rt::sum_with_args_f(g.view(), (0, false)).rstsr_unwrap());
    let want: Vec<Complex<f64>> = rt::sum_with_args_f(c.view(), (0, false)).rstsr_unwrap().to_vec();
    eprintln!("step2 ok");
    close(&got, &want, "[131072,8] sum axis0");
    // complex l2_norm over the big array (real output)
    let v = data(1024 * 2048);
    let g = rt::asarray((v.clone(), [1024usize, 2048].c(), &dev)).into_dim::<Ix2>();
    let c = rt::asarray((v, [1024usize, 2048].c(), &cpu)).into_dim::<Ix2>();
    eprintln!("step3 start");
    let got = host(&rt::l2_norm_axes_f(g.view(), 1).rstsr_unwrap());
    let want = rt::l2_norm_axes_f(c.view(), 1).rstsr_unwrap().to_vec();
    assert_eq!(got.len(), want.len());
    for (i, (x, y)) in got.iter().zip(&want).enumerate() {
        assert!((x - y).abs() <= 1e-10 * y.abs().max(1.0), "l2 {i}: {x} vs {y}");
    }
    // complex var/std with correction on a big shape
    let v = data(4096 * 128);
    let g = rt::asarray((v.clone(), [4096usize, 128].c(), &dev)).into_dim::<Ix2>();
    let c = rt::asarray((v, [4096usize, 128].c(), &cpu)).into_dim::<Ix2>();
    eprintln!("step4 start");
    let got = host(&rt::var_axes_f(g.view(), 0).rstsr_unwrap());
    let want = rt::var_axes_f(c.view(), 0).rstsr_unwrap().to_vec();
    assert_eq!(got.len(), want.len());
    for (i, (x, y)) in got.iter().zip(&want).enumerate() {
        assert!((x - y).abs() <= 1e-10 * y.abs().max(1.0), "var {i}: {x} vs {y}");
    }
    println!("big complex reductions ok");
}
