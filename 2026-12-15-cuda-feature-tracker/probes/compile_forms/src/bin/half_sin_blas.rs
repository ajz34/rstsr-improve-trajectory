use rstsr::prelude::*;

fn main() {
    let d = DeviceOpenBLAS::default();
    use half::f16;
    let a: Tensor<f16, _, _> = rt::asarray((vec![f16::from_f32(1.0), f16::from_f32(2.0)], &d));
    let _ = rt::sin(&a);
}
