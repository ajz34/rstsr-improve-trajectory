use rstsr::prelude::*;
use rstsr::cuda::prelude::DeviceCuda;

fn main() {
    let d = DeviceCuda::new(0);
    let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2, 3], &d));
    let _ = rt::cumulative_sum_with_dtype::<i32, f64, _, _>(&a, 0);
    let _ = rt::cumulative_prod_with_dtype::<i32, f64, _, _>(&a, 0);
}
