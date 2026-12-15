use rstsr::prelude::*;
use rstsr::cuda::prelude::DeviceCuda;

fn main() {
    let d = DeviceCuda::new(0);
    let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2, 3], &d));
    let _ = a.min();
    let _ = a.max();
}
