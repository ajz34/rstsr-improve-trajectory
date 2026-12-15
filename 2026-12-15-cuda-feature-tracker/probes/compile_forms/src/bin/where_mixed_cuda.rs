use rstsr::prelude::*;
use rstsr::cuda::prelude::DeviceCuda;

fn main() {
    let d = DeviceCuda::new(0);
    let c: Tensor<bool, _, _> = rt::asarray((vec![true, false], &d));
    let x: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2], &d));
    let y: Tensor<f64, _, _> = rt::asarray((vec![0.5f64, 1.5], &d));
    let _ = rt::r#where(&c, &x, &y);
}
