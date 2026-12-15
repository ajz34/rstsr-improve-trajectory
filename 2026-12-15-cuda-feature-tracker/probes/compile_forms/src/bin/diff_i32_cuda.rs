use rstsr::prelude::*;
use rstsr::cuda::prelude::DeviceCuda;

fn main() {
    let d = DeviceCuda::new(0);
    let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 4, 6, 7, 12], &d));
    let _ = rt::diff(&a, 0, 1, None, None);
}
