#![cfg(feature = "dynamic_loading")]
use rstsr_accelerate_ffi::lapack::lapack_int;
use std::panic::AssertUnwindSafe;

#[test]
fn review_stub() {
    std::panic::set_hook(Box::new(|_| {}));
    let stub = std::env::var("REVIEW_STUB").unwrap();
    std::env::set_var("RSTSR_DYLOAD_ACCELERATE", &stub);
    std::env::remove_var("RSTSR_DYLOAD");
    let (mut n, mut nrhs, mut lda, mut ldb) = (0 as lapack_int, 0, 0, 0);
    let (mut a, mut b) = ([0.0f64; 1], [0.0f64; 1]);
    let mut ipiv = [0 as lapack_int; 1];
    let mut info: lapack_int = 0;
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| unsafe {
        rstsr_accelerate_ffi::lapack::dgesv_(
            &n, &nrhs, a.as_mut_ptr(), &lda, ipiv.as_mut_ptr(), b.as_mut_ptr(), &ldb, &mut info,
        );
        info
    }));
    match r {
        Ok(v) => println!("RESULT ok info={} loaded={:?}", v, rstsr_accelerate_ffi::lapack::loaded_library_paths()),
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            let head: Vec<&str> = msg.lines().filter(|l| !l.trim().is_empty()).take(3).collect();
            println!("RESULT panic: {}", head.join(" / "));
        }
    }
}
