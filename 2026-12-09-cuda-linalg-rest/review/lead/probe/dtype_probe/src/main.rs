//! Dtype probe for rstsr-cuda's new linalg entries: every entry on f32/f64/c32/c64,
//! compared with a host reference computed in f64 / Complex<f64> from the same input.
//!
//! Scratch probe of the review of branch `261209/cuda-linalg-rest`; not a test of record.

use num::{Complex, One, Zero};
use rstsr::cuda::prelude::*;
use rstsr::prelude::*;
use rstsr_cuda::dtype::CudaDType;
use rstsr_cuda::prelude_dev::RSTSRResultAPI;
use rstsr::prelude::linalg::{NormOrd, QrMode};
use std::collections::BTreeMap;

// ---------------------------------------------------------------- host scalar

trait HostScalar:
    Copy
    + Zero
    + One
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::AddAssign
    + std::ops::SubAssign
    + std::ops::MulAssign
    + std::ops::Neg<Output = Self>
{
    fn conj(self) -> Self;
    fn mag(self) -> f64;
    fn splat(x: f64) -> Self;
    fn of(re: f64, im: f64) -> Self;
    fn re(self) -> f64;
}

impl HostScalar for f64 {
    fn conj(self) -> Self { self }
    fn mag(self) -> f64 { self.abs() }
    fn splat(x: f64) -> Self { x }
    fn of(re: f64, _im: f64) -> Self { re }
    fn re(self) -> f64 { self }
}

impl HostScalar for Complex<f64> {
    fn conj(self) -> Self { Complex::<f64>::conj(&self) }
    fn mag(self) -> f64 { self.norm() }
    fn splat(x: f64) -> Self { Complex::new(x, 0.0) }
    fn of(re: f64, im: f64) -> Self { Complex::new(re, im) }
    fn re(self) -> f64 { self.re }
}

fn matmul<S: HostScalar>(a: &[S], b: &[S], m: usize, k: usize, n: usize) -> Vec<S> {
    let mut c = vec![S::zero(); m * n];
    for i in 0..m {
        for l in 0..k {
            let ail = a[i * k + l];
            for j in 0..n {
                c[i * n + j] += ail * b[l * n + j];
            }
        }
    }
    c
}

fn transpose<S: HostScalar>(a: &[S], m: usize, n: usize) -> Vec<S> {
    let mut c = vec![S::zero(); m * n];
    for i in 0..m {
        for j in 0..n {
            c[j * m + i] = a[i * n + j];
        }
    }
    c
}

fn conj_transpose<S: HostScalar>(a: &[S], m: usize, n: usize) -> Vec<S> {
    transpose(a, m, n).into_iter().map(|x| x.conj()).collect()
}

fn eye<S: HostScalar>(n: usize) -> Vec<S> {
    let mut c = vec![S::zero(); n * n];
    for i in 0..n {
        c[i * n + i] = S::one();
    }
    c
}

/// Gaussian elimination with partial pivoting; `None` on an exactly zero pivot.
/// Returns the compact `LU`, the row permutation (`lu[i, :]` is original row `perm[i]`) and the determinant.
fn lu_factor_host<S: HostScalar>(a: &[S], n: usize) -> Option<(Vec<S>, Vec<usize>, S)> {
    let mut lu = a.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut sign = S::one();
    for k in 0..n {
        let p = (k..n).max_by(|&x, &y| lu[x * n + k].mag().partial_cmp(&lu[y * n + k].mag()).unwrap())?;
        if lu[p * n + k].mag() == 0.0 {
            return None;
        }
        if p != k {
            for j in 0..n {
                lu.swap(k * n + j, p * n + j);
            }
            perm.swap(k, p);
            sign = -sign;
        }
        let piv = lu[k * n + k];
        for i in (k + 1)..n {
            let f = lu[i * n + k] / piv;
            lu[i * n + k] = f;
            for j in (k + 1)..n {
                let t = f * lu[k * n + j];
                lu[i * n + j] -= t;
            }
        }
    }
    let mut det = sign;
    for i in 0..n {
        det *= lu[i * n + i];
    }
    Some((lu, perm, det))
}

fn lu_solve_host<S: HostScalar>(lu: &[S], perm: &[usize], n: usize, b: &[S], nrhs: usize) -> Vec<S> {
    let mut x = vec![S::zero(); n * nrhs];
    for i in 0..n {
        for j in 0..nrhs {
            x[i * nrhs + j] = b[perm[i] * nrhs + j];
        }
    }
    for i in 0..n {
        for j in 0..nrhs {
            let mut s = x[i * nrhs + j];
            for l in 0..i {
                s -= lu[i * n + l] * x[l * nrhs + j];
            }
            x[i * nrhs + j] = s;
        }
    }
    for i in (0..n).rev() {
        for j in 0..nrhs {
            let mut s = x[i * nrhs + j];
            for l in (i + 1)..n {
                s -= lu[i * n + l] * x[l * nrhs + j];
            }
            x[i * nrhs + j] = s / lu[i * n + i];
        }
    }
    x
}

fn inverse_host<S: HostScalar>(a: &[S], n: usize) -> Vec<S> {
    let (lu, perm, _) = lu_factor_host(a, n).expect("the host factorization");
    lu_solve_host(&lu, &perm, n, &eye::<S>(n), n)
}

fn solve_host<S: HostScalar>(a: &[S], n: usize, b: &[S], nrhs: usize) -> Vec<S> {
    let (lu, perm, _) = lu_factor_host(a, n).expect("the host factorization");
    lu_solve_host(&lu, &perm, n, b, nrhs)
}

/// `max |got - ref| / max(1, max |ref|)`.
fn deviation<S: HostScalar>(got: &[S], reference: &[S]) -> f64 {
    if got.len() != reference.len() {
        return f64::INFINITY;
    }
    let scale = reference.iter().map(|x| x.mag()).fold(0.0, f64::max).max(1.0);
    got.iter().zip(reference).map(|(g, r)| (*g - *r).mag()).fold(0.0, f64::max) / scale
}

fn relative(x: f64, reference: f64) -> f64 {
    if x.is_nan() && reference.is_nan() {
        return 0.0;
    }
    (x - reference).abs() / reference.abs().max(1.0)
}

trait AsF64 {
    fn f64(self) -> f64;
}
impl AsF64 for f32 {
    fn f64(self) -> f64 { self as f64 }
}
impl AsF64 for f64 {
    fn f64(self) -> f64 { self }
}
impl AsF64 for usize {
    fn f64(self) -> f64 { self as f64 }
}

// ---------------------------------------------------------------- device helpers

fn host_nd<'a, T, Tr, D>(t: &TensorAny<Tr, T, DeviceCuda, D>) -> Vec<T>
where
    T: CudaDType,
    Tr: DataAPI<Data = <DeviceCuda as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
{
    let contig = t.to_contig(RowMajor);
    let v = DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap();
    let offset = contig.layout().offset();
    let size = contig.layout().size();
    v[offset..offset + size].to_vec()
}

fn up<T>(v: Vec<T>, shape: [usize; 2], dev: &DeviceCuda) -> Tensor<T, DeviceCuda, Ix2>
where
    T: CudaDType,
{
    rt::asarray((v, shape.c(), dev)).into_dim::<Ix2>()
}

fn up3<T>(v: Vec<T>, shape: [usize; 3], dev: &DeviceCuda) -> Tensor<T, DeviceCuda, Ix3>
where
    T: CudaDType,
{
    rt::asarray((v, shape.c(), dev)).into_dim::<Ix3>()
}

fn lcg(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn check(fails: &mut Vec<String>, name: &str, dev: f64, tol: f64) {
    let status = if dev.is_finite() && dev <= tol { "ok  " } else { "FAIL" };
    CHECKS.with(|c| c.set(c.get() + 1));
    println!("  {status} {name:<62} dev={dev:.2e} (tol {tol:.0e})");
    if status == "FAIL" {
        fails.push(format!("{name}: deviation {dev:.2e} > {tol:.0e}"));
    }
}

trait Probe: Copy + Clone + Send + Sync + 'static + CudaDType {
    type W: HostScalar;
    fn wide(self) -> Self::W;
    fn narrow(w: Self::W) -> Self;
    fn is_complex() -> bool;
    fn is_narrow() -> bool;
}

impl Probe for f32 {
    type W = f64;
    fn wide(self) -> f64 { self as f64 }
    fn narrow(w: f64) -> Self { w as f32 }
    fn is_complex() -> bool { false }
    fn is_narrow() -> bool { true }
}

impl Probe for f64 {
    type W = f64;
    fn wide(self) -> f64 { self }
    fn narrow(w: f64) -> Self { w }
    fn is_complex() -> bool { false }
    fn is_narrow() -> bool { false }
}

impl Probe for Complex<f32> {
    type W = Complex<f64>;
    fn wide(self) -> Complex<f64> { Complex::new(self.re as f64, self.im as f64) }
    fn narrow(w: Complex<f64>) -> Self { Complex::new(w.re as f32, w.im as f32) }
    fn is_complex() -> bool { true }
    fn is_narrow() -> bool { true }
}

impl Probe for Complex<f64> {
    type W = Complex<f64>;
    fn wide(self) -> Complex<f64> { self }
    fn narrow(w: Complex<f64>) -> Self { w }
    fn is_complex() -> bool { true }
    fn is_narrow() -> bool { false }
}

thread_local! {
    static FAILED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    static CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CHECKS_DTYPE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SUMMARY: std::cell::RefCell<BTreeMap<String, (usize, usize)>> =
        const { std::cell::RefCell::new(BTreeMap::new()) };
}

/// The body is expanded per concrete dtype: the entry impls carry `pub(crate)` bounds
/// (`ReduceAcc`) an outside crate cannot name.
macro_rules! probe {
    ($t:ty, $r:ty, $label:literal) => {{
        type T = $t;
        type R = $r;
        type W = <T as Probe>::W;
        println!("== {}", $label);
        let checks_before = CHECKS.with(|c| c.get());
        let mut fails: Vec<String> = Vec::new();
        let tol = if <T as Probe>::is_narrow() { 5e-3 } else { 1e-8 };
        let dev = DeviceCuda::default();
        let n = 7usize;
        let kw = 9usize;

        fn wide_vec(v: Vec<T>) -> Vec<W> {
            v.into_iter().map(|x| x.wide()).collect()
        }
        fn narrow_vec(v: Vec<W>) -> Vec<T> {
            v.into_iter().map(T::narrow).collect()
        }
        fn real_vec(v: Vec<R>) -> Vec<f64> {
            v.into_iter().map(|x| AsF64::f64(x)).collect()
        }
        fn val<'a, Tr, D>(t: &'a TensorAny<Tr, T, DeviceCuda, D>) -> Vec<W>
        where
            Tr: DataAPI<Data = <DeviceCuda as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
            D: DimAPI,
        {
            wide_vec(host_nd(t))
        }
        fn real<'a, Tr, D>(t: &'a TensorAny<Tr, R, DeviceCuda, D>) -> Vec<f64>
        where
            R: CudaDType,
            Tr: DataAPI<Data = <DeviceCuda as DeviceRawAPI<R>>::Raw> + DataIntoCowAPI<'a>,
            D: DimAPI,
        {
            real_vec(host_nd(t))
        }

        // inputs (f64 host values, cast into the dtype)
        let aw: Vec<W> = if <T as Probe>::is_complex() {
            let (re, im) = (lcg(11, n * n), lcg(7, n * n));
            (0..n * n).map(|i| W::of(re[i], im[i])).collect()
        } else {
            lcg(11, n * n).into_iter().map(W::splat).collect()
        };
        let bw: Vec<W> = if <T as Probe>::is_complex() {
            let (re, im) = (lcg(3, n * kw), lcg(5, n * kw));
            (0..n * kw).map(|i| W::of(re[i], im[i])).collect()
        } else {
            lcg(3, n * kw).into_iter().map(W::splat).collect()
        };
        // Hermitian positive definite: h = a a^H + n i
        let mut hw = matmul(&aw, &conj_transpose(&aw, n, n), n, n, n);
        for i in 0..n {
            hw[i * n + i] += W::splat(n as f64);
        }
        // indefinite Hermitian 6x6 with two 2x2 blocks (a zero diagonal in each)
        let block = |re: f64, im: f64| vec![W::zero(), W::of(re, im), W::of(re, -im), W::zero()];
        let mut h2w = vec![W::zero(); 36];
        for (start, b) in [(0usize, block(1.0, 2.0)), (2, block(3.0, 0.0)), (4, vec![W::splat(2.0), W::zero(), W::zero(), W::splat(3.0)])] {
            for i in 0..2 {
                for j in 0..2 {
                    h2w[(start + i) * 6 + start + j] = b[i * 2 + j];
                }
            }
        }
        // complex symmetric (transpose-symmetric; a real diagonal), not Hermitian for complex
        let mut sw = vec![W::zero(); n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = if i == j { W::splat(aw[i * n + j].re() + 8.0) } else { aw[i * n + j] };
                sw[i * n + j] = v;
                sw[j * n + i] = v;
            }
        }
        // rank-3 matrix: columns 3.. are combinations of the first three
        let mut rw = vec![W::zero(); n * n];
        for i in 0..n {
            for j in 0..3 {
                rw[i * n + j] = aw[i * n + j];
            }
            rw[i * n + 3] = W::splat(2.0) * aw[i * n] - aw[i * n + 1];
            rw[i * n + 4] = aw[i * n + 2];
            rw[i * n + 5] = W::splat(-1.5) * aw[i * n + 1];
            rw[i * n + 6] = aw[i * n] + aw[i * n + 2];
        }
        let tw: Vec<W> = (0..7 * 5).map(|i| aw[(i * 3) % (n * n)]).collect();
        let ww: Vec<W> = (0..5 * 8).map(|i| aw[(i * 5 + 1) % (n * n)]).collect();

        let a = up(narrow_vec(aw.clone()), [n, n], &dev);
        let b = up(narrow_vec(bw.clone()), [n, kw], &dev);
        let h = up(narrow_vec(hw.clone()), [n, n], &dev);
        let h2 = up(narrow_vec(h2w.clone()), [6, 6], &dev);
        let s = up(narrow_vec(sw.clone()), [n, n], &dev);
        let r = up(narrow_vec(rw.clone()), [n, n], &dev);
        let t = up(narrow_vec(tw.clone()), [7, 5], &dev);
        let w = up(narrow_vec(ww.clone()), [5, 8], &dev);
        let (lu_ref, perm_ref, det_ref) = lu_factor_host(&aw, n).unwrap();
        let x_ref = lu_solve_host(&lu_ref, &perm_ref, n, &bw, kw);
        let xh_ref = solve_host(&hw, n, &bw, kw);
        let xs_ref = solve_host(&sw, n, &bw, kw);
        let inv_ref = inverse_host(&aw, n);
        let invh_ref = inverse_host(&hw, n);
        let at_ref = conj_transpose(&aw, n, n);

        // ---- lu, lu_factor, lu_solve
        let pl = rt::linalg::lu_f((a.view(), true)).rstsr_unwrap();
        let (l, u) = (val(&pl.l), val(&pl.u));
        check(&mut fails, "lu(permute_l=true): l @ u == a", deviation(&matmul(&l, &u, n, n, n), &aw), tol);
        let pl0 = rt::linalg::lu_f((a.view(), false)).rstsr_unwrap();
        let p0 = host_nd(pl0.p.as_ref().unwrap());
        let (l0, u0) = (val(&pl0.l), val(&pl0.u));
        let mut lg = vec![W::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                lg[i * n + j] = l0[p0[i] * n + j];
            }
        }
        check(&mut fails, "lu(permute_l=false): l[p, :] @ u == a", deviation(&matmul(&lg, &u0, n, n, n), &aw), tol);

        let fac = rt::linalg::lu_factor_f(a.view()).rstsr_unwrap();
        let x = val(&(rt::linalg::lu_solve_f((fac.lu.view(), fac.piv.view(), b.view()))).rstsr_unwrap());
        check(&mut fails, "lu_solve((lu, piv), b): a x == b", deviation(&matmul(&aw, &x, n, n, kw), &bw), 20.0 * tol);
        check(&mut fails, "lu_solve((lu, piv), b) against the host LU", deviation(&x, &x_ref), 50.0 * tol);
        let x3 = val(&(rt::linalg::lu_solve_f((&pl0, b.view()))).rstsr_unwrap());
        check(&mut fails, "lu_solve((p, l, u), b): a x == b", deviation(&matmul(&aw, &x3, n, n, kw), &bw), 20.0 * tol);
        for trans in [FlagTrans::T, FlagTrans::C] {
            let xt = val(&(rt::linalg::lu_solve_f((fac.lu.view(), fac.piv.view(), b.view(), trans))).rstsr_unwrap());
            let dev_t = deviation(&matmul(&transpose(&aw, n, n), &xt, n, n, kw), &bw);
            let dev_c = deviation(&matmul(&at_ref, &xt, n, n, kw), &bw);
            let (name, d) = match (trans, <T as Probe>::is_complex()) {
                (FlagTrans::T, false) => ("lu_solve(T): a^T x == b", dev_t),
                (FlagTrans::T, true) => ("lu_solve(T): a^T x == b (plain transpose)", dev_t),
                (_, true) => ("lu_solve(C): a^H x == b (conjugate transpose)", dev_c),
                (_, false) => ("lu_solve(C): a^H x == b (real: same as T)", dev_c),
            };
            check(&mut fails, name, d, 20.0 * tol);
        }

        // stacked [a, 2a]: the batch walk in the narrow dtype
        let mut stackw = aw.clone();
        stackw.extend(aw.iter().map(|v| *v * W::splat(2.0)));
        let st = up3(narrow_vec(stackw.clone()), [2, n, n], &dev);
        let pst = rt::linalg::lu_f((st.view(), true)).rstsr_unwrap();
        let (l_st, u_st) = (val(&pst.l), val(&pst.u));
        check(&mut fails, "lu stacked [2, n, n]: l @ u == a", deviation(&matmul(&l_st[..n * n], &u_st[..n * n], n, n, n), &aw).max(deviation(&matmul(&l_st[n * n..], &u_st[n * n..], n, n, n), &stackw[n * n..])), tol);
        let inv_st = val(&(rt::linalg::inv_f(st.view())).rstsr_unwrap());
        check(&mut fails, "inv stacked [2, n, n]", deviation(&inv_st[..n * n], &inv_ref).max(deviation(&inv_st[n * n..], &inv_ref.iter().map(|v| *v * W::splat(0.5)).collect::<Vec<_>>())), 50.0 * tol);
        let det_st = val(&(rt::linalg::det_f(st.view())).rstsr_unwrap());
        let d2 = det_ref * W::splat(128.0);
        check(&mut fails, "det stacked [2, n, n]", relative(det_st[0].mag(), det_ref.mag()).max(relative(det_st[1].mag(), d2.mag())), 200.0 * tol);

        // ---- ldl
        for (m, hm, tag) in [(n, &hw, "h"), (6usize, &h2w, "h2 (2x2 blocks)")] {
            let hm_dev = if m == n { &h } else { &h2 };
            let ld = rt::linalg::ldl_f((hm_dev.view(), true, None::<FlagUpLo>)).rstsr_unwrap();
            let (l, d) = (val(&ld.lu), val(&ld.d));
            check(&mut fails, &format!("ldl({tag}, hermitian, Lower): lu d lu^H == h"), deviation(&matmul(&matmul(&l, &d, m, m, m), &conj_transpose(&l, m, m), m, m, m), hm), 50.0 * tol);
            let ld_up = rt::linalg::ldl_f((hm_dev.view(), true, Some(Upper))).rstsr_unwrap();
            let (lu_up, d_up) = (val(&ld_up.lu), val(&ld_up.d));
            check(&mut fails, &format!("ldl({tag}, hermitian, Upper): lu d lu^H == h"), deviation(&matmul(&matmul(&lu_up, &d_up, m, m, m), &conj_transpose(&lu_up, m, m), m, m, m), hm), 50.0 * tol);
        }
        let lds = rt::linalg::ldl_f((s.view(), false, None::<FlagUpLo>)).rstsr_unwrap();
        let (ls, ds) = (val(&lds.lu), val(&lds.d));
        check(&mut fails, "ldl(symmetric form): lu d lu^T == s", deviation(&matmul(&matmul(&ls, &ds, n, n, n), &transpose(&ls, n, n), n, n, n), &sw), 50.0 * tol);

        // ---- solves
        for (m, hm_dev, hm, tag) in [(n, &h, &hw, "h"), (6usize, &h2, &h2w, "h2")] {
            let bw_m: Vec<W> = (0..m * kw).map(|i| bw[(i * 2) % (n * kw)]).collect();
            let b_m = up(narrow_vec(bw_m.clone()), [m, kw], &dev);
            let xg = val(&(rt::linalg::solve_general_f((hm_dev.view(), b_m.view()))).rstsr_unwrap());
            check(&mut fails, &format!("solve_general({tag}): h x == b"), deviation(&matmul(hm, &xg, m, m, kw), &bw_m), 50.0 * tol);
            let xsy = val(&(rt::linalg::solve_symmetric_f((hm_dev.view(), b_m.view(), true, None::<FlagUpLo>))).rstsr_unwrap());
            check(&mut fails, &format!("solve_symmetric({tag}, hermitian): h x == b"), deviation(&matmul(hm, &xsy, m, m, kw), &bw_m), 50.0 * tol);
            let xsy_up = val(&(rt::linalg::solve_symmetric_f((hm_dev.view(), b_m.view(), true, Some(Upper)))).rstsr_unwrap());
            check(&mut fails, &format!("solve_symmetric({tag}, hermitian, Upper): h x == b"), deviation(&matmul(hm, &xsy_up, m, m, kw), &bw_m), 50.0 * tol);
        }
        let xsy_s = val(&(rt::linalg::solve_symmetric_f((s.view(), b.view(), false, None::<FlagUpLo>))).rstsr_unwrap());
        check(&mut fails, "solve_symmetric(symmetric form): s x == b", deviation(&matmul(&sw, &xsy_s, n, n, kw), &bw), 50.0 * tol);
        check(&mut fails, "solve_symmetric(symmetric form) against the host LU", deviation(&xsy_s, &xs_ref), 50.0 * tol);
        check(&mut fails, "solve_symmetric(h) against the host LU", deviation(&val(&(rt::linalg::solve_symmetric_f((h.view(), b.view(), true, None::<FlagUpLo>))).rstsr_unwrap()), &xh_ref), 50.0 * tol);

        // ---- inv, det, slogdet
        let xinv = val(&(rt::linalg::inv_f(a.view())).rstsr_unwrap());
        check(&mut fails, "inv(a): a x == i", deviation(&matmul(&aw, &xinv, n, n, n), &eye::<W>(n)), 50.0 * tol);
        check(&mut fails, "inv(a) against the host inverse", deviation(&xinv, &inv_ref), 50.0 * tol);
        check(&mut fails, "inv(h) against the host inverse", deviation(&val(&(rt::linalg::inv_f(h.view())).rstsr_unwrap()), &invh_ref), 50.0 * tol);
        let dgot = val(&(rt::linalg::det_f(a.view())).rstsr_unwrap());
        check(&mut fails, "det(a) against the host LU", (dgot[0] - det_ref).mag() / det_ref.mag(), 200.0 * tol);
        let d0 = rt::linalg::det_f(a.view()).rstsr_unwrap();
        check(&mut fails, "det(a) is 0-d", if d0.shape().as_slice().is_empty() { 0.0 } else { f64::INFINITY }, 0.0);
        let sl = rt::linalg::slogdet_f(a.view()).rstsr_unwrap();
        let sign = wide_vec(host_nd(&sl.sign))[0];
        let logabs = real_vec(host_nd(&sl.logabsdet))[0];
        check(&mut fails, "slogdet(a): sign * exp(logabsdet) == det", (sign * W::splat(logabs.exp()) - det_ref).mag() / det_ref.mag(), 500.0 * tol);
        check(&mut fails, "slogdet(a): |sign| == 1", (sign.mag() - 1.0).abs(), 20.0 * tol);

        // ---- matrix_power
        let p3 = val(&(rt::linalg::matrix_power_f((h.view(), 3))).rstsr_unwrap());
        check(&mut fails, "matrix_power(h, 3) against the host product", deviation(&p3, &matmul(&matmul(&hw, &hw, n, n, n), &hw, n, n, n)), 200.0 * tol);
        let pm1 = val(&(rt::linalg::matrix_power_f((h.view(), -1))).rstsr_unwrap());
        check(&mut fails, "matrix_power(h, -1): h x == i", deviation(&matmul(&hw, &pm1, n, n, n), &eye::<W>(n)), 50.0 * tol);
        let p0 = val(&(rt::linalg::matrix_power_f((h.view(), 0))).rstsr_unwrap());
        check(&mut fails, "matrix_power(h, 0) == i", deviation(&p0, &eye::<W>(n)), tol);

        // ---- qr
        for (m, k, mat, mdev, tag) in [(7usize, 5usize, &tw, &t, "7x5"), (n, n, &aw, &a, "7x7")] {
            let qr = rt::linalg::qr_f((mdev.view(), QrMode::Reduced)).rstsr_unwrap();
            let (q, r) = (val(&qr.q), val(&qr.r));
            println!("     shapes qr({tag}, Reduced): q {:?} r {:?}", qr.q.shape(), qr.r.shape());
            check(&mut fails, &format!("qr({tag}, Reduced): q r == a"), deviation(&matmul(&q, &r, m, k, k), mat), 50.0 * tol);
            check(&mut fails, &format!("qr({tag}, Reduced): q^H q == i"), deviation(&matmul(&conj_transpose(&q, m, k), &q, k, m, k), &eye::<W>(k)), 50.0 * tol);
            let qrf = rt::linalg::qr_f((mdev.view(), QrMode::Complete)).rstsr_unwrap();
            let (qf, rf) = (val(&qrf.q), val(&qrf.r));
            check(&mut fails, &format!("qr({tag}, Complete): q r == a"), deviation(&matmul(&qf, &rf, m, m, k), mat), 50.0 * tol);
            check(&mut fails, &format!("qr({tag}, Complete): q^H q == i"), deviation(&matmul(&conj_transpose(&qf, m, m), &qf, m, m, m), &eye::<W>(m)), 50.0 * tol);
        }

        // ---- svd, svdvals
        for (m, k, mat, mdev, tag) in [(7usize, 5usize, &tw, &t, "tall 7x5"), (5usize, 8usize, &ww, &w, "wide 5x8"), (n, n, &aw, &a, "square 7x7")] {
            let mu = m.min(k);
            for full in [false, true] {
                let svd = rt::linalg::svd_f((mdev.view(), full)).rstsr_unwrap();
                let (u, s, vt) = (val(&svd.u), real(&svd.s), val(&svd.vt));
                println!("     shapes svd({tag}, full={full}): u {:?} s {:?} vt {:?}", svd.u.shape(), svd.s.shape(), svd.vt.shape());
                let (ucols, vrows) = if full { (m, k) } else { (mu, mu) };
                let ok_shape = u.len() == m * ucols && vt.len() == vrows * k && s.len() == mu;
                check(&mut fails, &format!("svd({tag}, full={full}) shapes"), if ok_shape { 0.0 } else { f64::INFINITY }, 0.0);
                let mut us = vec![W::zero(); m * mu];
                for i in 0..m {
                    for j in 0..mu {
                        us[i * mu + j] = u[i * ucols + j] * W::splat(s[j]);
                    }
                }
                let vt_k: Vec<W> = (0..mu).flat_map(|i| vt[i * k..(i + 1) * k].iter().copied()).collect();
                check(&mut fails, &format!("svd({tag}, full={full}): u s vt == a"), deviation(&matmul(&us, &vt_k, m, mu, k), mat), 100.0 * tol);
                check(&mut fails, &format!("svd({tag}, full={full}): u^H u == i"), deviation(&matmul(&conj_transpose(&u, m, ucols), &u, ucols, m, ucols), &eye::<W>(ucols)), 100.0 * tol);
                check(&mut fails, &format!("svd({tag}, full={full}): vt vt^H == i"), deviation(&matmul(&vt, &conj_transpose(&vt, vrows, k), vrows, k, vrows), &eye::<W>(vrows)), 100.0 * tol);
                let mono = s.windows(2).all(|w| w[0] >= w[1] - 1e-9) && s.iter().all(|x| *x >= -1e-12);
                check(&mut fails, &format!("svd({tag}, full={full}): s >= 0 descending"), if mono { 0.0 } else { f64::INFINITY }, 0.0);
            }
            let sv = real(&(rt::linalg::svdvals_f(mdev.view())).rstsr_unwrap());
            let svd = rt::linalg::svd_f((mdev.view(), false)).rstsr_unwrap();
            let s = real(&svd.s);
            check(&mut fails, &format!("svdvals({tag}) == svd's s"), deviation_f(&sv, &s), 50.0 * tol);
        }

        // ---- pinv, matrix_rank
        let pa = val(&(rt::linalg::pinv_f(a.view())).rstsr_unwrap().pinv);
        check(&mut fails, "pinv(a): a p a == a", deviation(&matmul(&matmul(&aw, &pa, n, n, n), &aw, n, n, n), &aw), 500.0 * tol);
        check(&mut fails, "pinv(a): p a p == p", deviation(&matmul(&matmul(&pa, &aw, n, n, n), &pa, n, n, n), &pa), 500.0 * tol);
        let pr = rt::linalg::pinv_f(r.view()).rstsr_unwrap();
        check(&mut fails, "pinv(rank-3): rank == 3", if pr.rank == 3 { 0.0 } else { f64::INFINITY }, 0.0);
        let pt = val(&(rt::linalg::pinv_f(t.view())).rstsr_unwrap().pinv);
        check(&mut fails, "pinv(7x5): a p a == a", deviation(&matmul(&matmul(&tw, &pt, 7, 5, 7), &tw, 7, 7, 5), &tw), 500.0 * tol);
        let pw = val(&(rt::linalg::pinv_f(w.view())).rstsr_unwrap().pinv);
        check(&mut fails, "pinv(5x8): a p a == a", deviation(&matmul(&matmul(&ww, &pw, 5, 8, 5), &ww, 5, 5, 8), &ww), 500.0 * tol);
        let rk = host_nd(&(rt::linalg::matrix_rank_f(r.view())).rstsr_unwrap()).into_iter().map(|x| x as f64).collect::<Vec<f64>>();
        check(&mut fails, "matrix_rank(rank-3 matrix) == 3", if rk[0] == 3.0 { 0.0 } else { f64::INFINITY }, 0.0);
        let rk_full = host_nd(&(rt::linalg::matrix_rank_f(a.view())).rstsr_unwrap()).into_iter().map(|x| x as f64).collect::<Vec<f64>>();
        check(&mut fails, "matrix_rank(a) == 7", if rk_full[0] == 7.0 { 0.0 } else { f64::INFINITY }, 0.0);
        let rk_tol = host_nd(&(rt::linalg::matrix_rank_f((r.view(), 1e-5))).rstsr_unwrap()).into_iter().map(|x| x as f64).collect::<Vec<f64>>();
        check(&mut fails, "matrix_rank((rank-3, 1e-5)) == 3", if rk_tol[0] == 3.0 { 0.0 } else { f64::INFINITY }, 0.0);

        // ---- norms
        let fro = aw.iter().map(|x| x.mag() * x.mag()).sum::<f64>().sqrt();
        let n1 = (0..n).map(|j| (0..n).map(|i| aw[i * n + j].mag()).sum::<f64>()).fold(0.0, f64::max);
        let ninf = (0..n).map(|i| (0..n).map(|j| aw[i * n + j].mag()).sum::<f64>()).fold(0.0, f64::max);
        // NumPy: `1` / `-1` are the max / min column sums, `inf` / `-inf` the max / min row sums
        let ncol_sums: Vec<f64> = (0..n).map(|j| (0..n).map(|i| aw[i * n + j].mag()).sum()).collect();
        let nmincol = ncol_sums.iter().cloned().fold(f64::INFINITY, f64::min);
        let nminrow = (0..n).map(|i| (0..n).map(|j| aw[i * n + j].mag()).sum::<f64>()).fold(f64::INFINITY, f64::min);
        let svals = real(&(rt::linalg::svdvals_f(a.view())).rstsr_unwrap());
        let nuc: f64 = svals.iter().sum();
        for (ord, reference, tag) in [
            (NormOrd::Fro, fro, "fro"),
            (NormOrd::P(1.0), n1, "1"),
            (NormOrd::P(-1.0), nmincol, "-1"),
            (NormOrd::Inf, ninf, "inf"),
            (NormOrd::NegInf, nminrow, "-inf"),
            (NormOrd::Nuc, nuc, "nuc"),
            (NormOrd::P(2.0), svals[0], "2"),
            (NormOrd::P(-2.0), svals[n - 1], "-2"),
        ] {
            let got = real(&(rt::linalg::matrix_norm_f((a.view(), ord))).rstsr_unwrap())[0];
            check(&mut fails, &format!("matrix_norm(a, {tag})"), relative(got, reference), if tag == "nuc" || tag == "2" || tag == "-2" { 100.0 * tol } else { 50.0 * tol });
            let gotk = rt::linalg::matrix_norm_f((a.view(), (ord, true))).rstsr_unwrap();
            check(&mut fails, &format!("matrix_norm(a, ({tag}, keepdims)) shape [1, 1]"), if gotk.shape().as_slice() == [1usize, 1] { 0.0 } else { f64::INFINITY }, 0.0);
        }
        let row_l2: Vec<f64> = (0..n).map(|i| aw[i * n..(i + 1) * n].iter().map(|x| x.mag() * x.mag()).sum::<f64>().sqrt()).collect();
        let row_l1: Vec<f64> = (0..n).map(|i| aw[i * n..(i + 1) * n].iter().map(|x| x.mag()).sum()).collect();
        let row_linf: Vec<f64> = (0..n).map(|i| aw[i * n..(i + 1) * n].iter().map(|x| x.mag()).fold(0.0, f64::max)).collect();
        // NumPy vector norm with `ord = -1` takes the general branch: (sum |x|^-1)^-1
        let row_lneg1: Vec<f64> = (0..n).map(|i| 1.0 / aw[i * n..(i + 1) * n].iter().map(|x| 1.0 / x.mag()).sum::<f64>()).collect();
        let row_lmin: Vec<f64> = (0..n).map(|i| aw[i * n..(i + 1) * n].iter().map(|x| x.mag()).fold(f64::INFINITY, f64::min)).collect();
        for (ord, expect, tag) in [(NormOrd::P(2.0), &row_l2, "2"), (NormOrd::P(1.0), &row_l1, "1"), (NormOrd::P(-1.0), &row_lneg1, "-1"), (NormOrd::Inf, &row_linf, "inf"), (NormOrd::NegInf, &row_lmin, "-inf")] {
            let got = real(&(rt::linalg::vector_norm_f((a.view(), (ord, AxesIndex::Val(1))))).rstsr_unwrap());
            check(&mut fails, &format!("vector_norm(a, ({tag}, axis=1)))"), deviation_f(&got, expect), 50.0 * tol);
        }
        let got = real(&(rt::linalg::vector_norm_f(a.view())).rstsr_unwrap())[0];
        check(&mut fails, "vector_norm(a) (all axes) == fro", relative(got, fro), 50.0 * tol);

        // ---- the failure policy: an exactly singular slice (two identical rows) is data
        // for `lu`, NaN + a record for `det` and `inv`
        let mut swsing = aw.clone();
        // a zero row: the last pivot is exactly zero whatever the elimination order
        for j in 0..n {
            swsing[6 * n + j] = W::zero();
        }
        let mut stackr = aw.clone();
        stackr.extend(swsing.iter().copied());
        let str_ = up3(narrow_vec(stackr.clone()), [2, n, n], &dev);
        let lus = rt::linalg::lu_f((str_.view(), true)).rstsr_unwrap();
        let us = val(&lus.u);
        let last_pivot = us[n * n + (n - 1) * n + (n - 1)].mag();
        check(&mut fails, "lu(stack with an exactly singular slice): the zero pivot is data", if last_pivot == 0.0 { 0.0 } else { f64::INFINITY }, 0.0);
        let _ = rt::cuda::linalg::poisoned_f(&dev).rstsr_unwrap();
        let dets = val(&(rt::linalg::det_f(str_.view())).rstsr_unwrap());
        check(&mut fails, "det(stack with a singular slice): slice 1 is NaN, slice 0 is not", if dets[1].mag().is_nan() && !dets[0].mag().is_nan() { 0.0 } else { f64::INFINITY }, 0.0);
        let record = rt::cuda::linalg::poisoned_f(&dev).rstsr_unwrap();
        println!("     poison record after det: {:?}", record.as_ref().map(|r| (r.slice, r.info)));
        check(&mut fails, "det(stack with a singular slice): the record names slice 1", if record.as_ref().map(|r| r.slice == 1).unwrap_or(false) { 0.0 } else { f64::INFINITY }, 0.0);
        let invs = val(&(rt::linalg::inv_f(str_.view())).rstsr_unwrap());
        check(&mut fails, "inv(stack with a singular slice): slice 1 is NaN, slice 0 is not", if invs[n * n..].iter().all(|x| x.mag().is_nan()) && !invs[..n * n].iter().any(|x| x.mag().is_nan()) { 0.0 } else { f64::INFINITY }, 0.0);
        let _ = (&lu_ref, &inv_ref, &h2, &t, &w, &at_ref, &bw, &s);

        let checks_here = CHECKS.with(|c| c.get()) - checks_before;
        CHECKS_DTYPE.with(|c| c.set(c.get() + checks_here));
        FAILED.with(|f| f.borrow_mut().extend(fails.iter().cloned()));
        SUMMARY.with(|m| {
            let mut m = m.borrow_mut();
            let e = m.entry($label.to_string()).or_insert((0usize, 0usize));
            e.0 += checks_here;
            e.1 += fails.len();
        });
    }};
}

fn deviation_f(got: &[f64], reference: &[f64]) -> f64 {
    if got.len() != reference.len() {
        return f64::INFINITY;
    }
    let scale = reference.iter().cloned().fold(0.0, f64::max).max(1e-12);
    got.iter().zip(reference).map(|(g, r)| (g - r).abs()).fold(0.0, f64::max) / scale
}

fn main() {
    probe!(f32, f32, "f32");
    probe!(f64, f64, "f64");
    probe!(Complex<f32>, f32, "c32");
    probe!(Complex<f64>, f64, "c64");
    println!();
    println!("== per dtype: checks, failures (total checks {})", CHECKS.with(|c| c.get()));
    SUMMARY.with(|m| {
        for (k, (c, f)) in m.borrow().iter() {
            println!("  {k}: {c} checks, {f} failures");
        }
    });
    let failed = FAILED.with(|f| f.borrow().len());
    if failed > 0 {
        println!("== FAILED CHECKS");
        FAILED.with(|f| {
            for line in f.borrow().iter() {
                println!("  {line}");
            }
        });
        std::process::exit(1);
    }
}
