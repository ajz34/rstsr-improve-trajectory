//! Minimal poison-record check: a stack whose second slice is exactly singular.
use num::{Complex, One};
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

fn main() {
    let dev = DeviceCuda::default();
    let n = 5usize;
    // stack of three slices; the singular one (a zero row) is slice 1
    let mut v: Vec<f64> = Vec::new();
    for k in 0..3 {
        for i in 0..n {
            for j in 0..n {
                v.push(if i == j { 3.0 + k as f64 } else { 0.1 * ((i * 7 + j * 3 + k) % 5) as f64 });
            }
        }
    }
    for j in 0..n {
        v[n * n + 4 * n + j] = 0.0;
    }
    let st = rt::asarray((v, [3, n, n].c(), &dev)).into_dim::<Ix3>();
    println!("poison before: {:?}", rt::cuda::linalg::poisoned_f(&dev).rstsr_unwrap().map(|r| (r.slice, r.info)));
    let d = rt::linalg::det_f(st.view()).rstsr_unwrap();
    let dv = host(&d);
    println!("det per slice: {:?}", dv);
    println!("record after det: {:?}", rt::cuda::linalg::poisoned_f(&dev).rstsr_unwrap().map(|r| (r.slice, r.info)));
    let inv = rt::linalg::inv_f(st.view()).rstsr_unwrap();
    let iv: Vec<f64> = host(&inv).iter().map(|x| if x.is_nan() { f64::NAN } else { 1.0 }).collect();
    println!("inv nan pattern (1.0 = finite): {:?}", iv.chunks(n * n).map(|c| c.iter().fold(0.0, |a, &x| if x.is_nan() { a } else { a + 1.0 })).collect::<Vec<_>>());
    println!("record after inv: {:?}", rt::cuda::linalg::poisoned_f(&dev).rstsr_unwrap().map(|r| (r.slice, r.info)));
    let sl = rt::linalg::slogdet_f(st.view()).rstsr_unwrap();
    let sv = host(&sl.logabsdet);
    println!("slogdet logabsdet: {:?}", sv);
    println!("record after slogdet: {:?}", rt::cuda::linalg::poisoned_f(&dev).rstsr_unwrap().map(|r| (r.slice, r.info)));
    // complex, batch of two axes
    let mut w: Vec<Complex<f64>> = Vec::new();
    for k in 0..4 {
        for i in 0..n {
            for j in 0..n {
                w.push(if i == j { Complex::new(3.0 + k as f64, 0.0) } else { Complex::new(0.1 * ((i * 7 + j * 3 + k) % 5) as f64, 0.0) });
            }
        }
    }
    for j in 0..n {
        w[3 * n * n + 4 * n + j] = Complex::new(0.0, 0.0);
    }
    let st = rt::asarray((w, [2, 2, n, n].c(), &dev)).into_dim::<Ix4>();
    let d = rt::linalg::det_f(st.view()).rstsr_unwrap();
    let dv: Vec<f64> = host(&d).iter().map(|x| x.norm()).collect();
    println!("c64 det per slice (|.|): {:?}", dv);
    println!("record after c64 det: {:?}", rt::cuda::linalg::poisoned_f(&dev).rstsr_unwrap().map(|r| (r.slice, r.info)));
}
