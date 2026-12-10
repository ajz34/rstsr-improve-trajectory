//! Round-2 probe: the R-12 residual dtype-bound cases (compile-time and runtime).
use num::Complex;
use rstsr::cuda::prelude::*;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::RSTSRResultAPI;

fn main() {
    let dev = DeviceCuda::default();
    // 1. bool operand with f64 accumulator: R-12's reported case.
    let b: Tensor<bool, DeviceCuda, Ix1> = rt::asarray((vec![true, false, true, true], [4usize].c(), &dev)).into_dim::<Ix1>();
    let s: f64 = b.sum_with_dtype_f::<f64>(()).rstsr_unwrap().to_scalar();
    println!("bool -> f64 sum_with_dtype: {s}");
    // 2. complex operand with real accumulator: compiles (T: CudaDType) then fails at NVRTC.
    let z: Tensor<Complex<f64>, DeviceCuda, Ix1> =
        rt::asarray((vec![Complex::new(1.0, 2.0), Complex::new(3.0, 4.0)], [2usize].c(), &dev)).into_dim::<Ix1>();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| z.sum_with_dtype_f::<f64>(()).map(|t| t.to_scalar())));
    match r {
        Ok(Ok(v)) => println!("complex -> f64 sum_with_dtype: Ok {v}"),
        Ok(Err(e)) => println!("complex -> f64 sum_with_dtype: Err {e:?}"),
        Err(_) => println!("complex -> f64 sum_with_dtype: PANIC"),
    }
    // 3. complex accumulator for a real operand needs `TOut: CudaReal`, so it is a Rust
    //    compile error (CPU's `DTypeCastAPI` allows it): see the record.
}
