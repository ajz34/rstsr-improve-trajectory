use rstsr::prelude::*;
use rstsr::cuda::prelude::DeviceCuda;

fn main() {
    let d = DeviceCuda::new(0);
    let x: Tensor<i32, _, _> = rt::asarray((vec![-2i32, 0, 5], &d));
    let _ = rt::clip(&x, (1.0f64, 3.0f64));
}
