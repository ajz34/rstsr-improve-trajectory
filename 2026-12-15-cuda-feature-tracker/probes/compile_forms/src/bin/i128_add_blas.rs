use rstsr::prelude::*;

fn main() {
    let d = DeviceOpenBLAS::default();
    let a: Tensor<i128, _, _> = rt::asarray((vec![1i128, 2], &d));
    let _ = &a + &a;
}
