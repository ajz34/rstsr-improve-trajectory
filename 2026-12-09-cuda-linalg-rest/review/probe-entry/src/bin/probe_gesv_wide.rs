//! Round-2 probe: wide right-hand side (nrhs > n) solves.
use rstsr::cuda::prelude::*;
use rstsr::prelude::*;
use rstsr_cuda::linalg::lapack_solve::gesv::DGESV;
use rstsr_cuda::prelude_dev::RSTSRResultAPI;

fn try_entry(dev: &DeviceCuda, label: &str, a_f: bool, b_f: bool) {
    let a = rt::asarray((vec![2.0f64, 1.0, 1.0, 3.0], if a_f { [2, 2].f() } else { [2, 2].c() }, dev)).into_dim::<Ix2>();
    let b = rt::asarray((vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], if b_f { [2, 3].f() } else { [2, 3].c() }, dev)).into_dim::<Ix2>();
    let out = rt::linalg::solve_general_f((a.view(), b.view()));
    match out {
        Ok(x) => println!("{label}: ok"),
        Err(e) => println!("{label}: ERR {e}"),
    }
}

fn try_builder(dev: &DeviceCuda, label: &str, b_f: bool) {
    let a = rt::asarray((vec![2.0f64, 1.0, 1.0, 3.0], [2, 2].c(), dev)).into_dim::<Ix2>();
    let b = rt::asarray((vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], if b_f { [2, 3].f() } else { [2, 3].c() }, dev)).into_dim::<Ix2>();
    let out = DGESV::default().a(a.view()).b(b.view()).build().rstsr_unwrap().run();
    match out {
        Ok((_, _, x)) => println!("{label}: ok"),
        Err(e) => println!("{label}: ERR {e}"),
    }
}

fn main() {
    let dev = DeviceCuda::default();
    println!("device default order: {:?}", dev.default_order());
    try_builder(&dev, "builder rowmajor a.c x b.c", false);
    try_builder(&dev, "builder rowmajor a.c x b.f", true);
    let mut dev_c = DeviceCuda::default();
    dev_c.set_default_order(ColMajor);
    println!("col-major device order: {:?}", dev_c.default_order());
    try_entry(&dev_c, "colmaj entry a.c x b.c", false, false);
    try_entry(&dev_c, "colmaj entry a.f x b.f", true, true);
    // solve_symmetric: same wide RHS
    for (order_name, dev) in [("C", DeviceCuda::default()), ("F", dev_c.clone())] {
        let a = rt::asarray((vec![2.0f64, 1.0, 1.0, 3.0], [2, 2].c(), &dev)).into_dim::<Ix2>();
        let b = rt::asarray((vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3].c(), &dev)).into_dim::<Ix2>();
        let out = rt::linalg::solve_symmetric_f((a.view(), b.view()));
        match out {
            Ok(x) => println!("solve_symmetric {order_name}: ok, shape {:?}", x.shape()),
            Err(e) => println!("solve_symmetric {order_name}: ERR {e}"),
        }
    }
}
