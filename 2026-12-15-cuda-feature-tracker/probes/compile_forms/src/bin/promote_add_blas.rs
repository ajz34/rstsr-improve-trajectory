use rstsr::prelude::*;

fn main() {
    let d = DeviceOpenBLAS::default();
    let x: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2], &d));
    let y: Tensor<f64, _, _> = rt::asarray((vec![0.5f64, 1.5], &d));
    let _ = rt::ext_add(&x, &y);
}
