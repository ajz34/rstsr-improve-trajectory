//! Probe: time cholesky's pieces separately — the entry conversion, the
//! POTRF driver call, and the tril/triu zeroing — per device order, to find
//! where the col-major device loses ~3 ms against the row-major one.
use std::time::Instant;
use rstsr::prelude::*;
use rstsr_blas_traits::lapack_solve::*;
use rstsr_core::prelude_dev::*;

fn spd(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| {
            let (i, j) = (k / n, k % n);
            if i == j {
                1.0e4 + i as f64
            } else {
                let (i, j) = if i < j { (i, j) } else { (j, i) };
                ((3 * i + 7 * j) % 13) as f64 * 0.25
            }
        })
        .collect()
}

fn best<F: FnMut()>(mut f: F, rounds: usize) -> f64 {
    f(); // warmup
    let mut best = f64::INFINITY;
    for _ in 0..rounds {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    best
}

fn main() {
    let n = 1024usize;
    let data = spd(n);
    for order in [RowMajor, ColMajor] {
        let mut device = DeviceBLAS::default();
        device.set_default_order(order);
        let dev = if order == RowMajor { "row" } else { "col" };
        let base = rt::asarray((data.clone(), [n, n].c(), &device)).into_dim::<Ix2>();
        let base_f = base.view().to_contig_f(ColMajor).unwrap().into_owned().into_dim::<Ix2>();

        // (1) the POTRF driver builder on the device-order-native buffer
        let t_potrf = best(
            || {
                let c = DPOTRF::default().a(base.view()).build().unwrap().run().unwrap();
                drop(c.clone_to_mut());
            },
            5,
        );
        let t_potrf_f = best(
            || {
                let c = DPOTRF::default().a(base_f.view()).build().unwrap().run().unwrap();
                drop(c.clone_to_mut());
            },
            5,
        );

        // (2) the entry-level conversion of a c-contig view
        let t_conv = best(
            || {
                let c = base.view().to_dyn().into_contig_f(order)
                    .unwrap();
                drop(c);
            },
            5,
        );

        // (3) the zeroing quadrants: {tril, triu} x {c-contig, f-contig}
        let mut buf_c = base.clone();
        let mut buf_f = base_f.clone();
        let t_tril_c = best(|| { tril(buf_c.view_mut()); }, 5);
        let t_triu_c = best(|| { triu(buf_c.view_mut()); }, 5);
        let t_tril_f = best(|| { tril(buf_f.view_mut()); }, 5);
        let t_triu_f = best(|| { triu(buf_f.view_mut()); }, 5);
        let mut buf_c2 = base.clone();
        let t_tril_c2 = best(|| { tril(buf_c2.view_mut().t().into_dim::<Ix2>()); }, 5);

        // (4) the bare driver call on a raw vec buffer (no rstsr wrappers)
        let mut raw = data.clone();
        let t_raw = best(
            || {
                let ptr = raw.as_mut_ptr();
                let info = unsafe {
                    <DeviceBLAS as POTRFDriverAPI<f64>>::driver_potrf(ColMajor, Upper, n, ptr, n)
                };
                assert_eq!(info, 0);
            },
            5,
        );

        println!(
            "{dev} device: potrf(c) {t_potrf:5.2} | potrf(f) {t_potrf_f:5.2} | conv {t_conv:5.2} | raw {t_raw:5.2} || tril/c {t_tril_c:5.2} | triu/c {t_triu_c:5.2} | tril/f {t_tril_f:5.2} | triu/f {t_triu_f:5.2} | tril/reversed-view {t_tril_c2:5.2} ms"
        );
    }
}
