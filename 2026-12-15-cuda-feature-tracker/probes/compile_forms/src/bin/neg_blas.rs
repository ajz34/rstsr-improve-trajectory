use rstsr::prelude::*;

fn main() {
    let d = DeviceOpenBLAS::default();
    let a = rt::arange((4., &d));
    let _ = -&a;
    let _ = rt::neg(&a);
}
