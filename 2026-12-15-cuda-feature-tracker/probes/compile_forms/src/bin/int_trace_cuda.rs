use rstsr::prelude::*;
use rstsr::cuda::prelude::DeviceCuda;

fn main() {
    let d = DeviceCuda::new(0);
    let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2, 3, 4], [2usize, 2], &d)).into_dim::<Ix2>();
    let _ = rt::trace(&a, ());
}
