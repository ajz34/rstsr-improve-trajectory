use rstsr::prelude::*;

fn main() {
    let d = DeviceOpenBLAS::default();
    let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2, 3, 4], [2usize, 2], &d)).into_dim::<Ix2>();
    let _ = rt::trace(&a, ());
}
