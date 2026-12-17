//! Route-neutral F32 (`LstsqAPI`) pre-implementation probe (P1).
//!
//! The probe mirrors the adopted normal-range thin-GESVD composition route
//! using only public APIs, and separates:
//!
//! - **Gate A**: normal-range / edge / semantic cells that must pass 100%
//!   before tracked implementation;
//! - **Gate B**: subnormal diagnostics (known expected failures; non-gating).
//!
//! It lives only in the trajectory probe and writes no `rstsr` source.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use num::Complex;
use rstsr::prelude::*;
use rstsr_cuda::dtype::{CudaArith, CudaBlasFloat, CudaDType, CudaReal};
use rstsr_cuda::prelude_dev::*;
use rstsr_linalg_traits::stack::lstsq_plan;

pub mod a6;
pub mod a7;
pub mod a8;
pub mod a10;
pub mod a11;
pub mod a12;
pub mod a9;
pub mod dtypes;
pub mod gate_a;
pub mod gate_b;
pub mod mirror;

pub use dtypes::ProbeDtype;

/// Host complex value used by the analytic fixtures.
pub type C = (f64, f64);

pub fn cadd(a: C, b: C) -> C {
    (a.0 + b.0, a.1 + b.1)
}
pub fn csub(a: C, b: C) -> C {
    (a.0 - b.0, a.1 - b.1)
}
pub fn cmul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
pub fn cconj(a: C) -> C {
    (a.0, -a.1)
}
pub fn cscale(a: C, s: f64) -> C {
    (a.0 * s, a.1 * s)
}
pub fn cnorm2(a: C) -> f64 {
    a.0 * a.0 + a.1 * a.1
}
pub fn cabs(a: C) -> f64 {
    a.0.hypot(a.1)
}
pub fn cdiv(a: C, b: C) -> C {
    if b.1 == 0.0 {
        return (a.0 / b.0, a.1 / b.0);
    }
    let d = cnorm2(b);
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

pub fn hadamard(i: usize, j: usize, size: usize) -> f64 {
    let parity = (i & j).count_ones() & 1;
    (if parity == 0 { 1.0 } else { -1.0 }) / (size as f64).sqrt()
}

pub fn phase(i: usize, j: usize, salt: usize) -> C {
    let q = ((i * 5 + j * 7 + salt * 3) % 8) as f64;
    let angle = q * std::f64::consts::FRAC_PI_4;
    (angle.cos(), angle.sin())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Full,
    Deficient,
    Zero,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nonfinite {
    None,
    ANaN,
    AInf,
    BNaN,
    BInf,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Full => "Full",
            Kind::Deficient => "Deficient",
            Kind::Zero => "Zero",
        }
    }
}

/// Host analytic fixture: `A = P diag(s) Q^H` with orthonormal Hadamard factors
/// and nonzero phases, `b` built from a known `x*` plus an analytic left-null
/// residual component, and the exact minimum-norm / residual oracle.
#[derive(Clone)]
pub struct Fixture {
    pub a: Vec<C>,
    pub b: Vec<C>,
    pub singular_ideal: Vec<f64>,
    pub x_expected: Vec<C>,
    pub residual_expected: Vec<f64>,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub rank_expected: usize,
    pub rcond: f64,
    pub nonfinite: Nonfinite,
    pub kind: Kind,
}

pub fn fixture_k(
    _name: &str,
    m: usize,
    n: usize,
    k: usize,
    scale: f64,
    eps: f64,
    kind: Kind,
    nonfinite: Nonfinite,
    complex: bool,
) -> Fixture {
    let r = m.min(n);
    let ph = |i: usize, j: usize, salt: usize| {
        let p = phase(i, j, salt);
        if complex { p } else { (1.0, 0.0) }
    };
    let mut singular: Vec<f64> = (0..r).map(|i| 0.7 + 0.31 * i as f64).collect();
    match kind {
        Kind::Full => {},
        Kind::Deficient => singular[r - 1] = 0.0,
        Kind::Zero => singular.fill(0.0),
    }
    let singular: Vec<f64> = singular.into_iter().map(|s| s * scale).collect();
    let mut singular_n = vec![0.0; n];
    singular_n[..r].copy_from_slice(&singular);
    let xstar: Vec<C> = (0..n)
        .flat_map(|j| {
            (0..k).map(move |q| {
                let re = 0.4 + ((j * 3 + q * 5) % 7) as f64 / 9.0;
                let im = if complex { ((j * 5 + q * 2) % 6) as f64 / 11.0 - 0.2 } else { 0.0 };
                (re, im)
            })
        })
        .collect();
    let mut xexpected = vec![(0.0, 0.0); n * k];
    let qb = |j: usize, i: usize| cscale(ph(j, i, 2), hadamard(j, i, n));
    let mut a = vec![(0.0, 0.0); m * n];
    for i in 0..m {
        for j in 0..n {
            let mut value = (0.0, 0.0);
            for kk in 0..r {
                let p = cscale(ph(i, kk, 1), hadamard(i, kk, m));
                let q = cscale(ph(j, kk, 2), hadamard(j, kk, n));
                value = cadd(value, cscale(cmul(p, cconj(q)), singular[kk]));
            }
            a[i * n + j] = value;
        }
    }
    let retained = match kind {
        Kind::Full => r,
        Kind::Deficient => r - 1,
        Kind::Zero => 0,
    };
    for ki in 0..retained {
        for q in 0..k {
            let mut coeff = (0.0, 0.0);
            for l in 0..n {
                coeff = cadd(coeff, cmul(cconj(qb(l, ki)), xstar[l * k + q]));
            }
            for j in 0..n {
                xexpected[j * k + q] = cadd(xexpected[j * k + q], cmul(qb(j, ki), coeff));
            }
        }
    }
    let mut b = vec![(0.0, 0.0); m * k];
    for i in 0..m {
        for q in 0..k {
            let mut z = (0.0, 0.0);
            for j in 0..n {
                z = cadd(z, cmul(a[i * n + j], xstar[j * k + q]));
            }
            let mut orth = z;
            for kk in r..m {
                let amp = scale * (0.13 + 0.07 * ((kk + q) % 3) as f64);
                orth = cadd(orth, cscale(cscale(ph(i, kk, 3), hadamard(i, kk, m)), amp));
            }
            b[i * k + q] = orth;
        }
    }
    let residual_expected: Vec<f64> = if m > n && matches!(kind, Kind::Full) {
        (0..k)
            .map(|q| {
                (r..m)
                    .map(|i| {
                        let amp = scale * (0.13 + 0.07 * ((i + q) % 3) as f64);
                        amp * amp
                    })
                    .sum()
            })
            .collect()
    } else {
        vec![]
    };
    let rank_expected = match kind {
        Kind::Full => r,
        Kind::Deficient => r - 1,
        Kind::Zero => 0,
    };
    match nonfinite {
        Nonfinite::ANaN => a[0] = (f64::NAN, 0.0),
        Nonfinite::AInf => a[0] = (f64::INFINITY, 0.0),
        Nonfinite::BNaN => b[0] = (f64::NAN, 0.0),
        Nonfinite::BInf => b[0] = (f64::INFINITY, 0.0),
        Nonfinite::None => {},
    }
    singular_n.sort_by(|a, b| b.partial_cmp(a).unwrap());
    Fixture {
        a,
        b,
        singular_ideal: singular_n,
        x_expected: xexpected,
        residual_expected,
        m,
        n,
        k,
        rank_expected,
        rcond: eps * m.max(n) as f64,
        nonfinite,
        kind,
    }
}

pub fn fixture(
    name: &str,
    m: usize,
    n: usize,
    scale: f64,
    eps: f64,
    kind: Kind,
    nonfinite: Nonfinite,
    complex: bool,
) -> Fixture {
    fixture_k(name, m, n, 2, scale, eps, kind, nonfinite, complex)
}

/// Scale a fixture's right-hand side (and its oracle) by `ratio`, keeping `A`.
pub fn rescale_fixture_b(mut f: Fixture, ratio: f64) -> Fixture {
    for value in &mut f.b {
        *value = cscale(*value, ratio);
    }
    for value in &mut f.x_expected {
        *value = cscale(*value, ratio);
    }
    for value in &mut f.residual_expected {
        *value *= ratio * ratio;
    }
    f
}

pub fn max_finite_identity(max: f64, eps: f64, k: usize) -> Fixture {
    let mut a = vec![(0.0, 0.0); 4];
    let mut b = vec![(0.0, 0.0); 2 * k];
    for i in 0..2 {
        a[i * 2 + i] = (max, 0.0);
        for q in 0..k {
            if i == q % 2 {
                b[i * k + q] = (max, 0.0);
            }
        }
    }
    let mut x_expected = vec![(0.0, 0.0); 2 * k];
    for q in 0..k {
        x_expected[q * 2 + (q % 2)] = (1.0, 0.0);
    }
    Fixture {
        a,
        b,
        singular_ideal: vec![max, max],
        x_expected,
        residual_expected: vec![],
        m: 2,
        n: 2,
        k,
        rank_expected: 2,
        rcond: eps * 2.0,
        nonfinite: Nonfinite::None,
        kind: Kind::Full,
    }
}

pub fn zero_rhs_fixture(f: &Fixture) -> Fixture {
    Fixture { b: vec![], x_expected: vec![], residual_expected: vec![], k: 0, ..f.clone() }
}

/* #region device upload / layout helpers */

/// C-order element strides for `shape` (negative strides are not used).
pub fn c_strides(shape: &[usize]) -> Vec<isize> {
    let mut s = vec![0isize; shape.len()];
    let mut acc = 1isize;
    for d in (0..shape.len()).rev() {
        s[d] = acc;
        acc *= shape[d] as isize;
    }
    s
}

/// Fortran-order element strides for `shape`.
pub fn f_strides(shape: &[usize]) -> Vec<isize> {
    let mut s = vec![0isize; shape.len()];
    let mut acc = 1isize;
    for d in 0..shape.len() {
        s[d] = acc;
        acc *= shape[d] as isize;
    }
    s
}

pub fn contiguous_strides(shape: &[usize], order: FlagOrder) -> Vec<isize> {
    match order {
        RowMajor => c_strides(shape),
        ColMajor => f_strides(shape),
    }
}

/// Element count of a shape.
pub fn shape_size(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Decode a C-order flat index into coordinates.
pub fn decode_c(mut index: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0usize; shape.len()];
    for d in (0..shape.len()).rev() {
        let s = shape[d];
        if s == 0 {
            coords[d] = 0;
        } else {
            coords[d] = index % s;
            index /= s;
        }
    }
    coords
}

/// Convert C-order logical values for `shape` into memory order `order`.
pub fn c_to_memory<T: Clone>(data_c: &[T], shape: &[usize], order: FlagOrder) -> Vec<T> {
    if order == RowMajor {
        return data_c.to_vec();
    }
    let strides = contiguous_strides(shape, order);
    let n = shape_size(shape);
    assert_eq!(n, data_c.len(), "c_to_memory: data length must match shape");
    let mut out = data_c.to_vec();
    for c_idx in 0..n {
        let coords = decode_c(c_idx, shape);
        let mut mem_idx = 0usize;
        for d in 0..shape.len() {
            mem_idx = (mem_idx as isize + coords[d] as isize * strides[d]) as usize;
        }
        out[mem_idx] = data_c[c_idx].clone();
    }
    out
}

/// Build a host layout for `shape` contiguous in `order`.
pub fn layout_for(shape: &[usize], order: FlagOrder) -> Layout<IxD> {
    Layout::<IxD>::new(shape.to_vec(), contiguous_strides(shape, order), 0).rstsr_unwrap()
}

/// Upload C-order logical data for `shape` into a tensor whose memory order is
/// `mem_order`. `mem_order` may differ from `dev.default_order()` for
/// off-order cells.
pub fn upload_logical<D: ProbeDtype>(
    data_c: &[C],
    shape: &[usize],
    mem_order: FlagOrder,
    dev: &DeviceCuda,
) -> Tensor<D::T, DeviceCuda, IxD> {
    let raw_c: Vec<D::T> = data_c.iter().map(|c| D::make_t(*c)).collect();
    let raw = c_to_memory(&raw_c, shape, mem_order);
    let layout = layout_for(shape, mem_order);
    rt::asarray((raw, layout, dev))
}

pub fn upload_2d<D: ProbeDtype>(
    data_c: &[C],
    rows: usize,
    cols: usize,
    mem_order: FlagOrder,
    dev: &DeviceCuda,
) -> Tensor<D::T, DeviceCuda, Ix2> {
    upload_logical::<D>(data_c, &[rows, cols], mem_order, dev).into_dim::<Ix2>()
}

pub fn upload_vec<D: ProbeDtype>(data_c: &[C], dev: &DeviceCuda) -> Tensor<D::T, DeviceCuda, Ix1> {
    upload_logical::<D>(data_c, &[data_c.len()], RowMajor, dev).into_dim::<Ix1>()
}

pub fn upload_zeros<D: ProbeDtype>(shape: &[usize], _order: FlagOrder, dev: &DeviceCuda) -> Tensor<D::T, DeviceCuda, IxD> {
    zeros_f((shape.to_vec(), dev)).rstsr_unwrap()
}

/// Type-dependent sentinel that never occurs in the analytic fixtures.
pub fn sentinel<D: ProbeDtype>() -> D::T {
    D::make_t((-98765.4321, if D::IS_COMPLEX { 12345.6789 } else { 0.0 }))
}

/// Build a padded (strided, non-overlapping) tensor from C-order logical data.
/// Returns the tensor and the expected full host buffer (padding sentinel).
pub fn make_padded<D: ProbeDtype>(
    data_c: &[C],
    shape: &[usize],
    mem_order: FlagOrder,
    ld: usize,
    dev: &DeviceCuda,
) -> (Tensor<D::T, DeviceCuda, Ix2>, Vec<D::T>, Vec<bool>) {
    let strides: Vec<isize> = match mem_order {
        RowMajor => {
            assert_eq!(shape.len(), 2, "padded helper only handles matrices");
            vec![ld as isize, 1]
        },
        ColMajor => {
            assert_eq!(shape.len(), 2, "padded helper only handles matrices");
            vec![1, ld as isize]
        },
    };
    let mut logical_offsets = Vec::with_capacity(shape_size(shape));
    let mut len = 0usize;
    let n = shape_size(shape);
    for c_idx in 0..n {
        let coords = decode_c(c_idx, shape);
        let mut off = 0isize;
        for d in 0..shape.len() {
            off += coords[d] as isize * strides[d];
        }
        let off = off as usize;
        len = len.max(off + 1);
        logical_offsets.push(off);
    }
    for s in &strides {
        assert!(*s > 0, "padded helper expects nonnegative strides");
    }
    let sentinel = sentinel::<D>();
    let mut raw = vec![sentinel; len];
    let mut logical_mask = vec![false; len];
    for (c_idx, e) in data_c.iter().enumerate() {
        let off = logical_offsets[c_idx];
        raw[off] = D::make_t(*e);
        logical_mask[off] = true;
    }
    let layout = Layout::<IxD>::new(shape.to_vec(), strides, 0).rstsr_unwrap();
    let tensor = rt::asarray((raw.clone(), layout, dev)).into_dim::<Ix2>();
    (tensor, raw, logical_mask)
}

/* #endregion */

/* #region host result extraction */

/// Gather batch element `batch_idx` of a logical stack from C-order host data.
/// `shape` must be the logical shape, `batch`/`inner` its split under `order`.
pub fn gather_slice<T: Clone>(
    host_c: &[T],
    shape: &[usize],
    batch: &[usize],
    inner: &[usize],
    order: FlagOrder,
    batch_idx: usize,
) -> Vec<T> {
    let strides = c_strides(shape);
    let batch_coords = decode_c(batch_idx, batch);
    let (batch_axes, inner_axes): (Vec<usize>, Vec<usize>) = match order {
        RowMajor => ((0..batch.len()).collect(), (batch.len()..shape.len()).collect()),
        ColMajor => ((inner.len()..shape.len()).collect(), (0..inner.len()).collect()),
    };
    let mut base = 0isize;
    for (d, &axis) in batch_axes.iter().enumerate() {
        base += batch_coords[d] as isize * strides[axis];
    }
    let mut out = Vec::with_capacity(shape_size(inner));
    let inner_n = shape_size(inner);
    for i_idx in 0..inner_n {
        let coords = decode_c(i_idx, inner);
        let mut off = base;
        for (d, &axis) in inner_axes.iter().enumerate() {
            off += coords[d] as isize * strides[axis];
        }
        out.push(host_c[off as usize].clone());
    }
    out
}

pub fn host_flat_t<T: CudaDType + Clone + Send + Sync + 'static>(t: &Tensor<T, DeviceCuda, IxD>) -> Vec<T> {
    mirror::host_flat(t)
}

pub fn order_name(order: FlagOrder) -> &'static str {
    match order {
        RowMajor => "RowMajor",
        ColMajor => "ColMajor",
    }
}

pub fn host_rank(t: &Tensor<usize, DeviceCuda, IxD>) -> Vec<usize> {
    mirror::host_usize(t)
}


/* #endregion */

/* #region reporting */

pub struct Section {
    pub name: String,
    pub pass: usize,
    pub fail: usize,
}

pub struct Report {
    pub log: String,
    pub pass: usize,
    pub fail: usize,
    pub sections: Vec<Section>,
    pub section_notes: Vec<String>,
    pub fail_lines: Vec<String>,
}

impl Report {
    pub fn new() -> Self {
        Self { log: String::new(), pass: 0, fail: 0, sections: Vec::new(), section_notes: Vec::new(), fail_lines: Vec::new() }
    }

    pub fn raw(&mut self, line: &str) {
        writeln!(self.log, "{line}").unwrap();
    }

    pub fn begin(&mut self, name: &str) {
        self.sections.push(Section { name: name.to_string(), pass: 0, fail: 0 });
        writeln!(self.log, "\n===== {name} =====").unwrap();
    }

    pub fn note(&mut self, line: &str) {
        writeln!(self.log, "NOTE {line}").unwrap();
        self.section_notes.push(line.to_string());
    }

    pub fn line(&mut self, ok: bool, text: &str) {
        if ok {
            self.pass += 1;
            if let Some(s) = self.sections.last_mut() {
                s.pass += 1;
            }
            writeln!(self.log, "PASS {text}").unwrap();
        } else {
            self.fail += 1;
            if let Some(s) = self.sections.last_mut() {
                s.fail += 1;
            }
            self.fail_lines.push(text.to_string());
            writeln!(self.log, "FAIL {text}").unwrap();
        }
    }

    pub fn section_counts(&mut self, name: &str) -> (usize, usize) {
        // close current section's counts into a summary line for logs
        if let Some(s) = self.sections.last() {
            let (p, f) = (s.pass, s.fail);
            writeln!(self.log, "SECTION {name} pass={p} fail={f}").unwrap();
            return (p, f);
        }
        (0, 0)
    }

    pub fn summary(&mut self, label: &str) {
        writeln!(self.log, "SUMMARY {label} pass={} fail={}", self.pass, self.fail).unwrap();
        for s in &self.sections {
            writeln!(self.log, "SECTION-SUMMARY {} pass={} fail={}", s.name, s.pass, s.fail).unwrap();
        }
    }
}

impl Default for Report {
    fn default() -> Self {
        Self::new()
    }
}

pub fn fmt_duration(d: Duration) -> String {
    format!("{:.3} ms", d.as_secs_f64() * 1e3)
}

pub fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

/* #endregion */

/* #region environment header */

pub fn env_header(mode: &str) -> String {
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| "<unset>".to_string());
    format!(
        "CUDA F32 lstsq route-neutral P1 probe\n\
         mode={mode}\n\
         date_utc={}\n\
         host={}\n\
         rstsr_commit={}\n\
         rstsr_checkout={}\n\
         probe_base_commit={}\n\
         probe_tree={}\n\
         gpu={}\n\
         driver={}\n\
         cuda_toolkit={}\n\
         rustc={}\n\
         cargo={}\n\
         route=unscaled thin GESVD (direct mutable a) + host S fold (clamp + strict prefix) + z=U^H b + x=V_r z_r/s_r + projection residual + entry stack writes\n\
         notes=probe-only local mirror of planned ref_impl_lstsq_f/entry using public APIs; no rstsr source edits",
        var("P1_DATE_UTC"),
        var("P1_HOST"),
        var("P1_RSTSR_COMMIT"),
        var("P1_RSTSR_CHECKOUT"),
        var("P1_PROBE_BASE"),
        var("P1_PROBE_TREE"),
        var("P1_GPU"),
        var("P1_DRIVER"),
        var("P1_TOOLKIT"),
        var("P1_RUSTC"),
        var("P1_CARGO"),
    )
}

/* #endregion */

/// Run the P1 probe. `mode` is "gate-a", "gate-b", "all", or "negative-control".
pub fn run(mode: &str) -> std::result::Result<bool, Box<dyn std::error::Error>> {
    match mode {
        "gate-a" => {
            let mut report = Report::new();
            report.raw(&env_header(mode));
            gate_a::run(&mut report)?;
            report.summary("GATE-A");
            print!("{}", report.log);
            Ok(report.fail == 0)
        },
        "gate-b" => {
            let mut report = Report::new();
            report.raw(&env_header(mode));
            gate_b::run(&mut report)?;
            report.summary("GATE-B-DIAGNOSTIC");
            print!("{}", report.log);
            Ok(true)
        },
        "negative-control" => {
            print!("{}", env_header(mode));
            print!("scope=host-only negative control for the projection-residual scaling choice; not part of Gate A\n");
            a7::run_negative_control()?;
            Ok(true)
        },
        "all" => {
            // Gate A and Gate B are accounted in separate reports: Gate B
            // diagnostic failures must never change the Gate A exit status or
            // totals.
            let mut gate_a_report = Report::new();
            gate_a_report.raw(&env_header(mode));
            gate_a::run(&mut gate_a_report)?;
            gate_a_report.summary("GATE-A");
            let mut gate_b_report = Report::new();
            gate_b::run(&mut gate_b_report)?;
            gate_b_report.summary("GATE-B-DIAGNOSTIC");
            print!("{}", gate_a_report.log);
            print!("{}", gate_b_report.log);
            Ok(gate_a_report.fail == 0)
        },
        _ => Err(format!("unknown p1 mode: {mode}").into()),
    }
}

/// Unused helper retained for future diagnostics (`lstsq_plan` re-export check).
pub fn plan_shapes(a_shape: &[usize], b_shape: &[usize], order: FlagOrder) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let plan = lstsq_plan(a_shape, b_shape, order, "lstsq").rstsr_unwrap();
    (plan.x_shape(order), plan.s_shape(order), plan.rank_shape(), plan.residual_shape(order))
}

// Re-exported for the dtype trait implementations.
pub use mirror::MirrorOut;

// Silence unused-import warnings for concrete scalar bounds used in generic
// signatures of the dtype impls.
#[allow(dead_code)]
fn _bound_markers<T, R>()
where
    T: CudaBlasFloat<Real = R> + CudaDType + rstsr_cuda::cusolver_wrap::scalar::CusolverScalar + Clone + Send + Sync + 'static,
    R: CudaBlasFloat + CudaReal + CudaDType + CudaArith + num::Float + Clone + Send + Sync + 'static,
{
}
