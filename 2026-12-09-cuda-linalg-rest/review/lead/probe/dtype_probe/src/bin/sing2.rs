//! Poison-record slice index through the new entries, and the raised message under the flag.
use rstsr::cuda::prelude::*;
use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::RSTSRResultAPI;

fn rec(dev: &DeviceCuda) -> String {
    format!("{:?}", rt::cuda::linalg::poisoned_f(dev).rstsr_unwrap().map(|r| (r.routine, r.slice, r.info)))
}

fn main() {
    let n = 5usize;
    let mut v: Vec<f64> = Vec::new();
    for k in 0..3 {
        for i in 0..n {
            for j in 0..n {
                v.push(if i == j { 3.0 + k as f64 } else { 0.1 * ((i * 7 + j * 3 + k) % 5) as f64 });
            }
        }
    }
    for j in 0..n {
        v[n * n + 4 * n + j] = 0.0;
    }
    // a symmetric stack with the same singular middle slice
    let mut s: Vec<f64> = Vec::new();
    for k in 0..3 {
        for i in 0..n {
            for j in 0..n {
                let x = v[k * n * n + i.min(j) * n + i.max(j)];
                s.push(x);
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            s[n * n + i * n + j] = 0.0;
        }
    }
    let dev = DeviceCuda::default();
    let st = rt::asarray((v.clone(), [3, n, n].c(), &dev)).into_dim::<Ix3>();
    let sy = rt::asarray((s, [3, n, n].c(), &dev)).into_dim::<Ix3>();
    let b = rt::asarray((vec![1.0f64; 3 * n], [3, n].c(), &dev)).into_dim::<Ix2>();

    rt::linalg::det_f(st.view()).rstsr_unwrap();
    println!("det          -> record {}", rec(&dev));
    rt::linalg::slogdet_f(st.view()).rstsr_unwrap();
    println!("slogdet      -> record {}", rec(&dev));
    rt::linalg::inv_f(st.view()).rstsr_unwrap();
    println!("inv          -> record {}", rec(&dev));
    let _ = rt::linalg::solve_general_f((st.view(), b.view())).rstsr_unwrap();
    println!("solve_general-> record {}", rec(&dev));
    let _ = rt::linalg::solve_symmetric_f((sy.view(), b.view(), true, None::<FlagUpLo>)).rstsr_unwrap();
    println!("solve_symmetr-> record {}", rec(&dev));
    let _ = rt::linalg::matrix_power_f((st.view(), -1)).rstsr_unwrap();
    println!("matrix_power -> record {}", rec(&dev));
    let fac = rt::linalg::lu_factor_f(st.view()).rstsr_unwrap();
    let _ = rt::linalg::lu_solve_f((&fac, b.view())).rstsr_unwrap();
    println!("lu_solve     -> record {}", rec(&dev));

    // the flag path: the raised message names the slice
    let mut flags = rstsr_cuda::prelude::CudaRuntimeFlags::default();
    flags.linalg_check_info = true;
    let dev_ci = dev.clone().with_flags(flags);
    let st2 = rt::asarray((v, [3, n, n].c(), &dev_ci)).into_dim::<Ix3>();
    for (name, r) in [
        ("det", format!("{:?}", rt::linalg::det_f(st2.view()).err())),
        ("inv", format!("{:?}", rt::linalg::inv_f(st2.view()).err())),
        ("solve_general", format!("{:?}", rt::linalg::solve_general_f((st2.view(), b.view())).err())),
    ] {
        let msg = r.replace("Some(RSTSR Error (backtrace disabled): ", "\n    ").replace(')', "");
        println!("flag {name}: {msg}");
    }
}
