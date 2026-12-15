use rstsr::prelude::*;
use rstsr::cuda::prelude::DeviceCuda;

fn main() {
    let d = DeviceCuda::new(0);
    let a: Tensor<i128, _, _> = rt::asarray((vec![1i128, 2], &d));
    let _ = &a + &a;
}
