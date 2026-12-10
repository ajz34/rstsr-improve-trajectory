//! Round-2 probe: empty-input paths of the new `rt::linalg` surface (R-33).
//! A panic is a bug; an `Err` may be a documented refusal, reported for review.
use rstsr::cuda::prelude::*;
use rstsr::prelude::linalg::QrMode;
use rstsr::prelude::*;

macro_rules! probe {
    ($name:expr, $e:expr) => {{
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let v = $e;
            match v {
                Ok(s) => s,
                Err(e) => format!("Err {e:?}"),
            }
        }));
        match r {
            Ok(s) => println!("{:<26} {}", $name, s),
            Err(_) => println!("{:<26} PANIC", $name),
        }
    }};
}

fn shape_str<T, B, D>(t: &Tensor<T, B, D>) -> String
where
    B: DeviceAPI<T>,
    D: DimAPI,
{
    format!("Ok shape {:?}", t.shape())
}

fn main() {
    let dev = DeviceCuda::default();
    let a00: Tensor<f64, DeviceCuda, Ix2> = rt::zeros_f(([0usize, 0], &dev)).unwrap().into_dim::<Ix2>();
    let a03: Tensor<f64, DeviceCuda, Ix2> = rt::zeros_f(([0usize, 3], &dev)).unwrap().into_dim::<Ix2>();
    let a30: Tensor<f64, DeviceCuda, Ix2> = rt::zeros_f(([3usize, 0], &dev)).unwrap().into_dim::<Ix2>();
    let b00: Tensor<f64, DeviceCuda, Ix2> = rt::zeros_f(([0usize, 0], &dev)).unwrap().into_dim::<Ix2>();
    let batch0: Tensor<f64, DeviceCuda, Ix3> = rt::zeros_f(([0usize, 3, 3], &dev)).unwrap().into_dim::<Ix3>();
    let rhs0: Tensor<f64, DeviceCuda, Ix3> = rt::zeros_f(([0usize, 3, 1], &dev)).unwrap().into_dim::<Ix3>();

    probe!("det 0x0", rt::linalg::det_f(a00.view()).map(|t| shape_str(&t)));
    probe!("slogdet 0x0", rt::linalg::slogdet_f(a00.view()).map(|r| format!("Ok sign {:?}", r.sign.shape())));
    probe!("inv 0x0", rt::linalg::inv_f(a00.view()).map(|t| shape_str(&t)));
    probe!("ldl 0x0", rt::linalg::ldl_f(a00.view()).map(|r| format!("Ok lu {:?}", r.lu.shape())));
    probe!("cholesky 0x0", rt::linalg::cholesky_f(a00.view()).map(|t| shape_str(&t)));
    probe!("cho_factor 0x0", rt::linalg::cho_factor_f(a00.view()).map(|_| String::from("Ok")));
    probe!("lu 0x0", rt::linalg::lu_f(a00.view()).map(|_| String::from("Ok")));
    probe!("lu_factor 0x0", rt::linalg::lu_factor_f(a00.view()).map(|_| String::from("Ok")));
    probe!("qr 0x0", rt::linalg::qr_f((a00.view(), QrMode::Reduced)).map(|_| String::from("Ok")));
    probe!("qr 0x3", rt::linalg::qr_f((a03.view(), QrMode::Reduced)).map(|_| String::from("Ok")));
    probe!("eigh 0x0", rt::linalg::eigh_f(a00.view()).map(|_| String::from("Ok")));
    probe!("eigvalsh 0x0", rt::linalg::eigvalsh_f(a00.view()).map(|t| shape_str(&t)));
    probe!("svd 0x0", rt::linalg::svd_f(a00.view()).map(|_| String::from("Ok")));
    probe!("svd 0x3", rt::linalg::svd_f(a03.view()).map(|_| String::from("Ok")));
    probe!("svd 3x0", rt::linalg::svd_f(a30.view()).map(|_| String::from("Ok")));
    probe!("svdvals 0x3", rt::linalg::svdvals_f(a03.view()).map(|t| shape_str(&t)));
    probe!("pinv 0x3", rt::linalg::pinv_f(a03.view()).map(|_| String::from("Ok")));
    probe!("pinv 3x0", rt::linalg::pinv_f(a30.view()).map(|_| String::from("Ok")));
    probe!("matrix_rank 0x3", rt::linalg::matrix_rank_f(a03.view()).map(|t| shape_str(&t)));
    probe!("matrix_rank 3x0", rt::linalg::matrix_rank_f(a30.view()).map(|t| shape_str(&t)));
    probe!("matrix_power 0x0", rt::linalg::matrix_power_f((a00.view(), 2)).map(|t| shape_str(&t)));
    probe!("solve_general 0x0", rt::linalg::solve_general_f((a00.view(), b00.view())).map(|t| shape_str(&t)));
    probe!("solve_symmetric 0x0", rt::linalg::solve_symmetric_f((a00.view(), b00.view())).map(|t| shape_str(&t)));
    probe!("solve_triangular 0x0", rt::linalg::solve_triangular_f((a00.view(), b00.view())).map(|t| shape_str(&t)));
    probe!("vector_norm 0x0", rt::linalg::vector_norm_f(a00.view()).map(|t| shape_str(&t)));
    probe!("matrix_norm 0x3", rt::linalg::matrix_norm_f((a03.view(), 2)).map(|t| shape_str(&t)));

    probe!("det batch[0,3,3]", rt::linalg::det_f(batch0.view()).map(|t| shape_str(&t)));
    probe!("inv batch[0,3,3]", rt::linalg::inv_f(batch0.view()).map(|t| shape_str(&t)));
    probe!(
        "solve batch[0,3,3]",
        rt::linalg::solve_general_f((batch0.view(), rhs0.view())).map(|t| shape_str(&t))
    );
}
