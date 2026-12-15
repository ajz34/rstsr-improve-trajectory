use rstsr::prelude::*;

fn main() {
    let d = DeviceOpenBLAS::default();
    let x: Tensor<i32, _, _> = rt::asarray((vec![-2i32, 0, 5], &d));
    let _ = rt::clip(&x, (-1i32, 3i32));
}
