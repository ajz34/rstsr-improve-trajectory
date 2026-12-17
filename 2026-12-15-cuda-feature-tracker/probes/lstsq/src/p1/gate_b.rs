//! Gate B: subnormal diagnostics (known expected failures; non-gating).
//!
//! Standard, unweakened Gate A tolerances are applied to the subnormal
//! fixtures. The expected pattern is:
//! - Full and Deficient matrices (nonzero, even if all entries are subnormal
//!   or zero after rounding) FAIL the standard accuracy contract;
//! - Zero matrices PASS (s = 0, x = 0, rank 0).
//!
//! Gate B lines are diagnostic only: they must never contribute to the Gate A
//! exit status or totals. `--gate-b` always exits 0 unless the probe itself
//! errors.

use std::collections::BTreeMap;

use rstsr::prelude::*;
use rstsr_cuda::prelude_dev::*;
use rstsr_linalg_traits::stack::lstsq_plan;

use super::dtypes::{C32Dtype, C64Dtype, F32Dtype, F64Dtype, ProbeDtype};
use super::gate_a::{rel_err_c, residual_metrics, tol_pair};
use super::mirror::host_flat;
use super::*;

struct KindStats {
    cells: usize,
    fails: usize,
    class_counts: BTreeMap<&'static str, usize>,
    x_rel: (f64, f64, usize), // min, max, nan count
    s_rel: (f64, f64, usize),
    recon_rel: (f64, f64, usize),
    res_rel: (f64, f64, usize),
    finite_s: usize,
    ordered_s: usize,
    finite_x: usize,
    rank_ok: usize,
    gc_ok: usize,
    res_contract: usize,
}

impl Default for KindStats {
    fn default() -> Self {
        Self {
            cells: 0,
            fails: 0,
            class_counts: BTreeMap::new(),
            x_rel: (f64::INFINITY, f64::NEG_INFINITY, 0),
            s_rel: (f64::INFINITY, f64::NEG_INFINITY, 0),
            recon_rel: (f64::INFINITY, f64::NEG_INFINITY, 0),
            res_rel: (f64::INFINITY, f64::NEG_INFINITY, 0),
            finite_s: 0,
            ordered_s: 0,
            finite_x: 0,
            rank_ok: 0,
            gc_ok: 0,
            res_contract: 0,
        }
    }
}

impl KindStats {
    fn add(&mut self, ok: bool, classes: &[&'static str], x: f64, s: f64, recon: f64, res: f64, flags: [bool; 6]) {
        self.cells += 1;
        if !ok {
            self.fails += 1;
        }
        for c in classes {
            *self.class_counts.entry(c).or_insert(0) += 1;
        }
        fn upd(slot: &mut (f64, f64, usize), v: f64) {
            if v.is_nan() {
                slot.2 += 1;
            } else {
                slot.0 = slot.0.min(v);
                slot.1 = slot.1.max(v);
            }
        }
        upd(&mut self.x_rel, x);
        upd(&mut self.s_rel, s);
        upd(&mut self.recon_rel, recon);
        upd(&mut self.res_rel, res);
        self.finite_s += flags[0] as usize;
        self.ordered_s += flags[1] as usize;
        self.finite_x += flags[2] as usize;
        self.rank_ok += flags[3] as usize;
        self.gc_ok += flags[4] as usize;
        self.res_contract += flags[5] as usize;
    }
}

fn fmt_range(r: &(f64, f64, usize)) -> String {
    if r.0.is_infinite() && r.1.is_infinite() {
        format!("nan={}", r.2)
    } else {
        format!("[{:.3e},{:.3e}]nan={}", r.0, r.1, r.2)
    }
}

fn subnormal_scale(label: &str) -> f64 {
    if label.contains("64") { 1e-310 } else { 1e-40 }
}

fn run_b_dtype<D: ProbeDtype>(
    rep: &mut Report,
    order: FlagOrder,
    is_vec: bool,
    tag: &'static str,
    stats: &mut BTreeMap<(String, String), KindStats>,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut dev = DeviceCuda::new(0);
    dev.set_default_order(order);
    let (xtol, stol, rtol) = tol_pair(D::LABEL);
    let k = if is_vec { 1 } else { 2 };
    let scale = subnormal_scale(D::LABEL);
    for (m, n) in [(8usize, 4usize), (4, 8)] {
        for kind in [Kind::Full, Kind::Deficient, Kind::Zero] {
            let f = fixture_k("", m, n, k, scale, D::EPS, kind, Nonfinite::None, D::IS_COMPLEX);
            let tagline = format!(
                "{tag} dtype={} order={} shape={}x{} kind={} scale={scale:.0e}",
                D::LABEL,
                order_name(order),
                m,
                n,
                kind.name()
            );
            let a_shape = vec![f.m, f.n];
            let b_shape = if is_vec { vec![f.m] } else { vec![f.m, f.k] };
            let plan = lstsq_plan(&a_shape, &b_shape, order, "lstsq")?;
            let mut a = upload_2d::<D>(&f.a, f.m, f.n, order, &dev).into_dim::<IxD>();
            let b_data: Vec<C> = if is_vec { f.b[..f.m].to_vec() } else { f.b.clone() };
            let mut b = if is_vec {
                upload_vec::<D>(&b_data, &dev).into_dim::<IxD>()
            } else {
                upload_2d::<D>(&b_data, f.m, f.k, order, &dev).into_dim::<IxD>()
            };
            let out = match D::mirror(TensorReference::from(a.view_mut()), TensorReference::from(b.view()), None) {
                Ok(o) => o,
                Err(e) => {
                    let key = (D::LABEL.to_string(), kind.name().to_string());
                    let st = stats.entry(key).or_default();
                    st.add(false, &["mirror_err"], f64::NAN, f64::NAN, f64::NAN, f64::NAN, [false; 6]);
                    rep.line(false, &format!("{tagline} mirror_err={e} classes=[mirror_err]"));
                    continue;
                },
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
            let (res_contract, res_rel) = residual_metrics(&f, &res_h);

            // Direct GESVD factors: the same check Gate A's ordinary_cell applies.
            let (gc_ok, recon_rel, gc_s_err, gc_note) = match D::gesvd_check(&dev, &f, order) {
                Ok(gc) => {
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
                    let mut recon_rel = f64::NAN;
                    let gc_ok = if gc.s.len() == r && gc_s_finite && gc_s_ordered && gc_uvt_finite {
                        // same reconstruction metric as ordinary_cell
                        let mut max_diff = 0.0f64;
                        for i in 0..f.m {
                            for j in 0..f.n {
                                let mut got = (0.0, 0.0);
                                for l in 0..r {
                                    got = cadd(got, cscale(cmul(gc.u[i * r + l], gc.vt[l * f.n + j]), gc.s[l]));
                                }
                                max_diff = max_diff.max(cabs(csub(got, f.a[i * f.n + j])));
                            }
                        }
                        recon_rel = max_diff / sscale;
                        gc_s_err <= stol && recon_rel <= stol
                    } else {
                        false
                    };
                    (gc_ok, recon_rel, gc_s_err, "ok".to_string())
                },
                Err(e) => (false, f64::NAN, f64::NAN, format!("err={e}")),
            };

            let mut classes: Vec<&'static str> = Vec::new();
            if !s_finite || !s_ordered || s_err > stol {
                classes.push("s");
            }
            if !rank_ok {
                classes.push("rank");
            }
            if !x_finite || x_err > xtol {
                classes.push("x");
            }
            if !gc_ok {
                classes.push("recon");
            }
            if !res_contract || res_rel > rtol {
                classes.push("res");
            }
            if !shapes_ok {
                classes.push("shape");
            }
            let ok = classes.is_empty();
            let key = (D::LABEL.to_string(), kind.name().to_string());
            stats.entry(key).or_default().add(
                ok,
                &classes,
                x_err,
                s_err,
                recon_rel,
                res_rel,
                [s_finite, s_ordered, x_finite, rank_ok, gc_ok, res_contract],
            );
            let res_txt = if res_contract {
                if res_h.is_empty() {
                    "empty".to_string()
                } else if res_h.iter().all(|v| v.is_nan()) {
                    "NaN".to_string()
                } else {
                    format!("rel={res_rel:.3e}")
                }
            } else {
                format!("bad_rel={res_rel:.3e}")
            };
            rep.line(
                ok,
                &format!(
                    "{tagline} rank={ranks:?}/{} s_rel={s_err:.3e} x_rel={x_err:.3e} recon_rel={recon_rel:.3e} res={res_txt} finite_s={s_finite} ordered_s={s_ordered} finite_x={x_finite} gc_ok={gc_ok} gc={gc_note} fmt_s_err={gc_s_err:.3e} tol=[x={xtol:.0e},s={stol:.0e},r={rtol:.0e}] classes=[{}]",
                    f.rank_expected,
                    classes.join("+"),
                ),
            );
        }
    }
    Ok(())
}

fn run_pattern_section(
    rep: &mut Report,
    is_vec: bool,
    tag: &'static str,
    section: &str,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    rep.begin(section);
    let mut stats: BTreeMap<(String, String), KindStats> = BTreeMap::new();
    for order in [RowMajor, ColMajor] {
        run_b_dtype::<F32Dtype>(rep, order, is_vec, tag, &mut stats)?;
        run_b_dtype::<F64Dtype>(rep, order, is_vec, tag, &mut stats)?;
        run_b_dtype::<C32Dtype>(rep, order, is_vec, tag, &mut stats)?;
        run_b_dtype::<C64Dtype>(rep, order, is_vec, tag, &mut stats)?;
    }
    let mut total = 0usize;
    let mut fails = 0usize;
    let mut expected_fails = 0usize;
    let mut expected_passes = 0usize;
    for ((dtype, kind), st) in &stats {
        total += st.cells;
        fails += st.fails;
        if kind == "Full" || kind == "Deficient" {
            expected_fails += st.cells;
        } else {
            expected_passes += st.cells;
        }
        let mut classes: Vec<String> = st.class_counts.iter().map(|(c, n)| format!("{c}:{n}")).collect();
        classes.sort();
        rep.note(&format!(
            "RANGE {tag} dtype={dtype} kind={kind} cells={} fails={} x_rel={} s_rel={} recon_rel={} res_rel={} finite_s={}/{} ordered_s={}/{} finite_x={}/{} rank_ok={}/{} gc_ok={}/{} res_contract={}/{} classes={{{}}}",
            st.cells,
            st.fails,
            fmt_range(&st.x_rel),
            fmt_range(&st.s_rel),
            fmt_range(&st.recon_rel),
            fmt_range(&st.res_rel),
            st.finite_s,
            st.cells,
            st.ordered_s,
            st.cells,
            st.finite_x,
            st.cells,
            st.rank_ok,
            st.cells,
            st.gc_ok,
            st.cells,
            st.res_contract,
            st.cells,
            classes.join(",")
        ));
    }
    let passes = total - fails;
    let pattern_ok = fails == expected_fails && passes == expected_passes;
    rep.note(&format!(
        "PATTERN {tag} cells={total} actual_fail={fails} actual_pass={passes} expected_fail={expected_fails} expected_pass={expected_passes} pattern_expected_ok={pattern_ok} (Full+Deficient expected FAIL, Zero expected PASS; standard tolerances x=2e-11/2e-4, s=2e-12/2e-6, r=2e-10/2e-3; diagnostic only, never gates Gate A)"
    ));
    rep.note(&format!(
        "ACCOUNTING {tag} section pass={passes} fail={fails} (diagnostic only; excluded from Gate A pass/fail totals and exit status)"
    ));
    rep.section_counts(section);
    Ok(())
}

pub fn run(rep: &mut Report) -> std::result::Result<(), Box<dyn std::error::Error>> {
    run_pattern_section(rep, false, "B-matrix", "B-SUBNORMAL-MATRIX")?;
    // Optional separate vector diagnostic (k = 1), deliberately labelled and
    // not part of the 48-cell matrix pattern.
    run_pattern_section(rep, true, "B-vector-diag", "B-VECTOR-DIAGNOSTIC")?;
    rep.note("Gate B is diagnostic only: the 48 matrix cells are the required subnormal pattern (32 expected FAIL, 16 expected PASS); the 48 vector cells are an optional separately-labelled diagnostic. Neither contributes to Gate A totals or exit status.");
    Ok(())
}
