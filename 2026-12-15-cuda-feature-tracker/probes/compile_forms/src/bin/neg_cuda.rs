use rstsr::prelude::*;
use rstsr::cuda::prelude::DeviceCuda;

fn main() {
    let d = DeviceCuda::new(0);
    let a = rt::arange((4., &d));
    let _ = -&a;
    let _ = rt::neg(&a);
}
