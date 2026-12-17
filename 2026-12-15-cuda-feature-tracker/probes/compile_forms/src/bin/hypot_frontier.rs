use num::Complex;
use rstsr::cuda::prelude::DeviceCuda;
use rstsr::prelude::*;

macro_rules! real_cases {
    ($t:ty, $max:expr, $small:expr, $band:expr, $over:expr) => {{
        let cuda = DeviceCuda::new(0);
        let blas = DeviceOpenBLAS::default();
        let xs: Vec<$t> = vec![$max, -$max, $max, $max, $max, $max, $max, $max, $max];
        let ys: Vec<$t> = vec![0.0, 1.0, -2.0, $small, $band, $over, $max, <$t>::INFINITY, <$t>::NAN];
        let xg = rt::asarray((xs.clone(), &cuda));
        let yg = rt::asarray((ys.clone(), &cuda));
        let xb = rt::asarray((xs.clone(), &blas));
        let yb = rt::asarray((ys.clone(), &blas));
        let hg = rt::hypot(&xg, &yg).to_vec();
        let hb = rt::hypot(&xb, &yb).to_vec();
        for i in 0..xs.len() {
            println!("{} hypot({:e}, {:e}): cuda={:e} [{:#x}] blas={:e} [{:#x}]", stringify!($t), xs[i], ys[i], hg[i], hg[i].to_bits(), hb[i], hb[i].to_bits());
        }
        let scale: $t = 0.5;
        let xsg = rt::asarray((xs.iter().map(|x| x * scale).collect::<Vec<_>>(), &cuda));
        let ysg = rt::asarray((ys.iter().map(|y| y * scale).collect::<Vec<_>>(), &cuda));
        let scaled = rt::hypot(&xsg, &ysg).to_vec();
        for i in 0..xs.len() {
            println!("{} half-scale retry ({:e}, {:e}): {:?}", stringify!($t), xs[i], ys[i], scaled[i] * (2.0 as $t));
        }
        let z = Complex::new($max, 1.0);
        let zg = rt::asarray((vec![z], &cuda));
        let zb = rt::asarray((vec![z], &blas));
        println!("{} complex abs: cuda={:?} blas={:?}", stringify!($t), rt::abs(&zg).to_vec(), rt::abs(&zb).to_vec());
        println!("{} complex sign: cuda={:?} blas={:?}", stringify!($t), rt::sign(&zg).to_vec(), rt::sign(&zb).to_vec());
    }};
}

fn main() {
    real_cases!(f64, f64::MAX, 1e300, 1.8e300, 2.0e300);
    let cuda = DeviceCuda::new(0);
    let ys = [0.0, 1.0, 1e300, 1.8e300, 1.9e300, 2.0e300, 3.0e300, f64::MAX];
    for exp in [-2, -256, -512] {
        let scale = 2.0f64.powi(exp);
        let unscale = 2.0f64.powi(-exp);
        let xs = rt::asarray((vec![f64::MAX * scale; ys.len()], &cuda));
        let ys_gpu = rt::asarray((ys.map(|y| y * scale).to_vec(), &cuda));
        let got = rt::hypot(&xs, &ys_gpu).to_vec();
        for (y, h) in ys.into_iter().zip(got) {
            println!("f64 scale 2^{exp}: hypot(MAX, {y:e}) scaled={:?}", h * unscale);
        }
    }
    real_cases!(f32, f32::MAX, 1e30, 1.8e30, 2.0e30);
}
