use rstsr::prelude::*;
use rstsr::cuda::prelude::DeviceCuda;

fn main() {
    let d = DeviceCuda::new(0);
    use num::Complex;
    let a: Tensor<Complex<f64>, _, _> = rt::asarray((vec![Complex::new(1.0, 0.0), Complex::new(2.0, 1.0)], &d));
    let _ = rt::cumulative_sum(&a, 0);
    let _ = rt::cumulative_prod(&a, 0);
}
