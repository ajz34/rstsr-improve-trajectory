use rstsr::prelude::*;

fn main() {
    let d = DeviceOpenBLAS::default();
    let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2, 3], &d));
    let _ = a.min();
    let _ = a.max();
}
