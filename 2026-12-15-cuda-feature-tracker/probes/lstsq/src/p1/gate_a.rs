//! Gate A: mandatory normal-range / edge / semantic cells.
//!
//! Every line is a PASS/FAIL cell. Any failure makes the process exit nonzero
//! (`gate-a` mode) so a GO decision cannot be taken from a partially green log.

use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;
use rstsr_linalg_traits::stack::lstsq_plan;

use super::a6;
use super::a7;
use super::a8;
use super::a10;
use super::a11;
use super::a12;
use super::a9;
use super::dtypes::{C32Dtype, C64Dtype, F32Dtype, F64Dtype, ProbeDtype};
use super::mirror::host_flat;
use super::*;

pub fn run(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    rep.begin("A1-MATRIX");
    run_a1::<F32Dtype>(rep)?;
    run_a1::<F64Dtype>(rep)?;
    run_a1::<C32Dtype>(rep)?;
    run_a1::<C64Dtype>(rep)?;
    rep.section_counts("A1-MATRIX");

    rep.begin("A2-VECTOR");
    run_a2::<F32Dtype>(rep)?;
    run_a2::<F64Dtype>(rep)?;
    run_a2::<C32Dtype>(rep)?;
    run_a2::<C64Dtype>(rep)?;
    rep.section_counts("A2-VECTOR");

    rep.begin("A3-K0");
    run_a3::<F32Dtype>(rep)?;
    run_a3::<F64Dtype>(rep)?;
    run_a3::<C32Dtype>(rep)?;
    run_a3::<C64Dtype>(rep)?;
    rep.section_counts("A3-K0");

    rep.begin("A4-MAX-FINITE");
    run_a4::<F32Dtype>(rep)?;
    run_a4::<F64Dtype>(rep)?;
    run_a4::<C32Dtype>(rep)?;
    run_a4::<C64Dtype>(rep)?;
    rep.section_counts("A4-MAX-FINITE");

    rep.begin("A5-INDEPENDENT-A-B");
    run_a5::<F32Dtype>(rep)?;
    run_a5::<F64Dtype>(rep)?;
    run_a5::<C32Dtype>(rep)?;
    run_a5::<C64Dtype>(rep)?;
    rep.section_counts("A5-INDEPENDENT-A-B");

    a6::run(rep)?;
    a7::run(rep)?;
    a8::run(rep)?;
    a9::run(rep)?;
    a10::run(rep)?;
    a11::run(rep)?;
    a12::run(rep)?;
    Ok(())
}

fn run_a1<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    ordinary_a1_a2::<D>(rep, false)
}

fn run_a2<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    ordinary_a1_a2::<D>(rep, true)
}

fn ordinary_a1_a2<D: ProbeDtype>(rep: &mut Report, is_vec: bool) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let suite = if is_vec { "A2" } else { "A1" };
    let k = if is_vec { 1 } else { 2 };
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        for (m, n) in [(8usize, 4usize), (4, 8)] {
            for scale in scales_for(D::LABEL) {
                for kind in [Kind::Full, Kind::Deficient, Kind::Zero] {
                    let f = fixture_k("", m, n, k, *scale, D::EPS, kind, Nonfinite::None, D::IS_COMPLEX);
                    let tag = format!(
                        "{suite} dtype={} shape={}x{} scale={scale:.0e} kind={}",
                        D::LABEL,
                        m,
                        n,
                        kind.name()
                    );
                    let (ok, line) = ordinary_cell::<D>(&dev, &f, order, is_vec, true, &tag)?;
                    rep.line(ok, &line);
                }
            }
        }
    }
    Ok(())
}

fn run_a3<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        for (m, n) in [(8usize, 4usize), (4, 8)] {
            for kind in [Kind::Full, Kind::Deficient] {
                let f = fixture_k("", m, n, 0, 1.0, D::EPS, kind, Nonfinite::None, D::IS_COMPLEX);
                let tag = format!("A3 dtype={} shape={}x{} k=0 kind={}", D::LABEL, m, n, kind.name());
                let (ok, line) = ordinary_cell::<D>(&dev, &f, order, false, true, &tag)?;
                rep.line(ok, &line);
            }
        }
    }
    Ok(())
}

fn run_a5<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        for (m, n) in [(8usize, 4usize), (4, 8)] {
            for &(sa, sb) in a5_pairs(D::LABEL) {
                for kind in [Kind::Full, Kind::Deficient] {
                    let base = fixture_k("", m, n, 2, sa, D::EPS, kind, Nonfinite::None, D::IS_COMPLEX);
                    let f = rescale_fixture_b(base, sb / sa);
                    let tag = format!(
                        "A5 dtype={} shape={}x{} kind={} scale_a={sa:.0e} scale_b={sb:.0e}",
                        D::LABEL,
                        m,
                        n,
                        kind.name()
                    );
                    let (ok, line) = ordinary_cell::<D>(&dev, &f, order, false, true, &tag)?;
                    rep.line(ok, &line);
                }
            }
        }
    }
    Ok(())
}

/// A4: 2x2 `A = B = MAX * I`, unscaled. Rank 2, s ~ MAX, x ~ I, empty residual.
fn run_a4<D: ProbeDtype>(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    for order in [RowMajor, ColMajor] {
        let mut dev = DeviceCuda::new(0);
        dev.set_default_order(order);
        let f = max_finite_identity(D::MAX_FINITE, D::EPS, 2);
        let mut a = upload_2d::<D>(&f.a, 2, 2, order, &dev);
        let b = upload_2d::<D>(&f.b, 2, 2, order, &dev);
        let out = D::mirror(
            TensorReference::from(a.view_mut().into_dim::<IxD>()),
            TensorReference::from(b.view().into_dim::<IxD>()),
            None,
        )?;
        // Flush the a reference before host checks.
        let _ = &mut a;

        let plan = lstsq_plan(&[2, 2], &[2, 2], order, "lstsq")?;
        let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
            && out.s.shape() == plan.s_shape(order).as_slice()
            && out.rank.shape() == plan.rank_shape().as_slice()
            && out.residuals.shape() == plan.residual_shape(order).as_slice();

        let x_h = host_flat(&out.x);
        let x_c: Vec<C> = x_h.iter().map(|v| D::parts_t(*v)).collect();
        let x_finite = x_c.iter().all(|v| v.0.is_finite() && v.1.is_finite());
        let exp = f.x_expected.clone();
        let x_err = rel_err_c(&x_c, &exp);
        let s_h: Vec<f64> = host_flat(&out.s).iter().map(|v| D::real_r(*v)).collect();
        let s_finite = s_h.iter().all(|v| v.is_finite());
        let s_err = s_h
            .iter()
            .zip(&f.singular_ideal)
            .map(|(g, e)| (g - e).abs() / e.abs().max(1e-300))
            .fold(0.0, f64::max);
        let ranks = host_rank(&out.rank);
        let res_h: Vec<f64> = host_flat(&out.residuals).iter().map(|v| D::real_r(*v)).collect();
        let res_empty = res_h.is_empty() && out.residuals.shape() == plan.residual_shape(order).as_slice();
        let rank_ok = ranks == vec![2];
        let xtol = if D::LABEL.contains("f64") || D::LABEL.contains("c64") { 2e-11 } else { 2e-4 };
        let stol = if D::LABEL.contains("f64") || D::LABEL.contains("c64") { 2e-12 } else { 2e-6 };
        let ok = shapes_ok
            && x_finite
            && s_finite
            && rank_ok
            && res_empty
            && x_err <= xtol
            && s_err <= stol;
        rep.line(
            ok,
            &format!(
                "A4 dtype={} order={} expected_rank=2 rank={ranks:?} s_rel={s_err:.3e} x_rel={x_err:.3e} res_empty={res_empty} shapes_ok={shapes_ok} finite_s={s_finite} finite_x={x_finite}",
                D::LABEL,
                order_name(order)
            ),
        );
    }
    Ok(())
}

fn scales_for(label: &str) -> &'static [f64] {
    if label.contains("64") { &[1.0, 1e150, 1e-150] } else { &[1.0, 1e15, 1e-15] }
}

fn a5_pairs(label: &str) -> &'static [(f64, f64)] {
    if label.contains("64") { &[(1e-50, 1e50), (1e50, 1e-50)] } else { &[(1e-5, 1e5), (1e5, 1e-5)] }
}

pub(crate) fn tol_pair(label: &str) -> (f64, f64, f64) {
    if label.contains("64") {
        (2e-11, 2e-12, 2e-10)
    } else {
        (2e-4, 2e-6, 2e-3)
    }
}

fn recon_err_host(gc: &crate::p1::dtypes::GesvdCheck, f: &Fixture, sscale: f64) -> f64 {
    let r = f.m.min(f.n);
    let mut max_diff = 0.0f64;
    for i in 0..f.m {
        for j in 0..f.n {
            let mut got = (0.0, 0.0);
            for l in 0..r {
                let u = gc.u[i * r + l];
                let v = gc.vt[l * f.n + j];
                got = cadd(got, cscale(cmul(u, v), gc.s[l]));
            }
            let diff = cabs(csub(got, f.a[i * f.n + j]));
            max_diff = max_diff.max(diff);
        }
    }
    max_diff / sscale
}

/// Evaluate one ordinary fixture cell (A1/A2/A3/A5) against the mirror route.
/// Returns the full PASS/FAIL line body (without the PASS/FAIL prefix).
fn ordinary_cell<D: ProbeDtype>(
    dev: &DeviceCuda,
    f: &Fixture,
    order: FlagOrder,
    is_vec: bool,
    expect_recon: bool,
    tag: &str,
) -> std::result::Result<(bool, String), Box<dyn std::error::Error>> {
    let eps = D::EPS;
    let xtol = if D::LABEL.contains("64") { 2e-11 } else { 2e-4 };
    let stol = if D::LABEL.contains("64") { 2e-12 } else { 2e-6 };
    let rtol = if D::LABEL.contains("64") { 2e-10 } else { 2e-3 };

    let a_shape = vec![f.m, f.n];
    let b_shape = if is_vec { vec![f.m] } else { vec![f.m, f.k] };
    let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
    let mut a = upload_2d::<D>(&f.a, f.m, f.n, order, dev).into_dim::<IxD>();
    let b_data: Vec<C> = if is_vec { f.b[..f.m].to_vec() } else { f.b.clone() };
    let mut b = if is_vec {
        upload_vec::<D>(&b_data, dev).into_dim::<IxD>()
    } else {
        upload_2d::<D>(&b_data, f.m, f.k, order, dev).into_dim::<IxD>()
    };
    let out = match D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None) {
        Ok(o) => o,
        Err(e) => return Ok((false, format!("{tag} mirror_err={e}"))),
    };
    let shapes_ok = out.x.shape() == plan.x_shape(order).as_slice()
        && out.s.shape() == plan.s_shape(order).as_slice()
        && out.rank.shape() == plan.rank_shape().as_slice()
        && out.residuals.shape() == plan.residual_shape(order).as_slice();

    let x_c: Vec<C> = host_flat(&out.x).iter().map(|v| D::parts_t(*v)).collect();
    let x_finite = x_c.iter().all(|v| v.0.is_finite() && v.1.is_finite());
    let x_err = rel_err_c(&x_c, &f.x_expected);

    let s_h: Vec<f64> = host_flat(&out.s).iter().map(|v| D::real_r(*v)).collect();
    let s_finite = s_h.iter().all(|v| v.is_finite());
    let s_ordered = s_h.windows(2).all(|w| w[0] >= w[1]);
    let s0 = f.singular_ideal.first().copied().unwrap_or(0.0).max(0.0);
    let sscale = if s0 > 0.0 { s0 } else { 1.0 };
    let s_err = s_h
        .iter()
        .zip(&f.singular_ideal)
        .map(|(g, e)| (g - e).abs() / sscale)
        .fold(0.0, f64::max);

    let ranks = host_rank(&out.rank);
    let rank_ok = ranks.len() == 1 && ranks[0] == f.rank_expected;

    let res_h: Vec<f64> = host_flat(&out.residuals).iter().map(|v| D::real_r(*v)).collect();
    let (res_contract, res_rel) = residual_metrics(f, &res_h);

    let mut recon_rel = f64::NAN;
    let mut gc_ok = true;
    if expect_recon {
        let gc = D::gesvd_check(dev, f, order)?;
        let r = f.m.min(f.n);
        let gc_s_finite = gc.s.iter().all(|v| v.is_finite());
        let gc_s_ordered = gc.s.windows(2).all(|w| w[0] >= w[1]);
        let gc_uvt_finite = gc.u.iter().chain(&gc.vt).all(|v| v.0.is_finite() && v.1.is_finite());
        let gc_s_err = gc
            .s
            .iter()
            .zip(&f.singular_ideal)
            .map(|(g, e)| (g - e).abs() / sscale)
            .fold(0.0, f64::max);
        recon_rel = recon_err_host(&gc, f, sscale);
        gc_ok = gc.s.len() == r && gc_s_finite && gc_s_ordered && gc_uvt_finite && gc_s_err <= stol && recon_rel <= stol;
    }
    let _ = eps;
    let ok = shapes_ok
        && x_finite
        && s_finite
        && s_ordered
        && rank_ok
        && res_contract
        && x_err <= xtol
        && s_err <= stol
        && (res_rel <= rtol)
        && gc_ok;
    let k_label = if f.k == 0 { "k0" } else if is_vec { "vector" } else { "matrix" };
    let _ = k_label;
    let fmt_res = if res_contract {
        if res_h.is_empty() {
            "empty".to_string()
        } else if res_h.iter().all(|v| v.is_nan()) {
            "NaN".to_string()
        } else {
            format!("rel={res_rel:.3e}")
        }
    } else {
        format!("BAD[{res_h:?}] rel={res_rel:.3e}")
    };
    let line = format!(
        "{tag} shape={}x{} k={} order={} shapes_ok={shapes_ok} rank={ranks:?} exp_rank={} x_rel={x_err:.3e} s_rel={s_err:.3e} recon_rel={recon_rel:.3e} res={fmt_res} finite_s={s_finite} ordered_s={s_ordered} finite_x={x_finite} gc_ok={gc_ok}",
        f.m,
        f.n,
        f.k,
        order_name(order),
        f.rank_expected
    );
    Ok((ok, line))
}

/// Residual contract + max relative error against the ideal residual oracle.
pub(crate) fn residual_metrics(f: &Fixture, res_h: &[f64]) -> (bool, f64) {
    if f.k == 0 || f.m <= f.n {
        return (res_h.is_empty(), 0.0);
    }
    if f.rank_expected < f.n {
        let ok = res_h.len() == f.k && res_h.iter().all(|v| v.is_nan());
        return (ok, 0.0);
    }
    let ok = res_h.len() == f.k && res_h.iter().all(|v| v.is_finite());
    let rel = res_h
        .iter()
        .zip(&f.residual_expected)
        .map(|(g, e)| {
            if e.abs() > 0.0 {
                (g - e).abs() / e.abs()
            } else {
                g.abs()
            }
        })
        .fold(0.0, f64::max);
    (ok, rel)
}

/// Relative complex L2 error, matching the legacy probe's denominator.
pub(crate) fn rel_err_c(got: &[C], exp: &[C]) -> f64 {
    let num = got
        .iter()
        .zip(exp)
        .map(|(g, e)| cnorm2(csub(*g, *e)))
        .sum::<f64>()
        .sqrt();
    let den = exp.iter().map(|e| cnorm2(*e)).sum::<f64>().sqrt().max(1e-300);
    num / den
}
