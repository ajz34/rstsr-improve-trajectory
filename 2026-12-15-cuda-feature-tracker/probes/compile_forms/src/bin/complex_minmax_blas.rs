use rstsr::prelude::*;

fn main() {
    let d = DeviceOpenBLAS::default();
    use num::Complex;
    let a: Tensor<Complex<f64>, _, _> = rt::asarray((vec![Complex::new(1.0, 0.0), Complex::new(2.0, 1.0)], &d));
    let _ = a.min();
    let _ = a.max();
}
