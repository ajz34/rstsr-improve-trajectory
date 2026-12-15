use rstsr::prelude::*;

fn main() {
    let d = DeviceOpenBLAS::default();
    let c: Tensor<bool, _, _> = rt::asarray((vec![true, false], &d));
    let x: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2], &d));
    let y: Tensor<i32, _, _> = rt::asarray((vec![3i32, 4], &d));
    let _ = rt::r#where(&c, &x, &y);
}
