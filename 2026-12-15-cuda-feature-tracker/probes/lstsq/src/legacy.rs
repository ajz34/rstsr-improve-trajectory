//! Numerical go/no-go probe for the proposed CUDA GESVD least-squares route.

use num::{Complex, Float};
use rstsr::prelude::*;
use rstsr_cuda::cusolver_wrap::scalar::CusolverScalar;
use rstsr_cuda::dtype::CudaDType;
use rstsr_cuda::linalg::lapack_svd::gesvd::GESVD;
use rstsr_cuda::linalg::poisoned_f;
use rstsr_cuda::prelude_dev::*;

type C = (f64, f64);

fn cadd(a: C, b: C) -> C {
    (a.0 + b.0, a.1 + b.1)
}
fn cmul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn cconj(a: C) -> C {
    (a.0, -a.1)
}
fn cscale(a: C, s: f64) -> C {
    (a.0 * s, a.1 * s)
}
fn cnorm2(a: C) -> f64 {
    a.0 * a.0 + a.1 * a.1
}
fn cabs(a: C) -> f64 {
    a.0.hypot(a.1)
}
fn cdiv(a: C, b: C) -> C {
    if b.1 == 0.0 {
        return (a.0 / b.0, a.1 / b.0);
    }
    let d = cnorm2(b);
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Full,
    Deficient,
    Zero,
}

#[derive(Clone, Copy, Debug)]
enum Nonfinite {
    None,
    ANaN,
    AInf,
    BNaN,
    BInf,
}

#[derive(Clone)]
struct Fixture {
    a: Vec<C>,
    b: Vec<C>,
    singular_ideal: Vec<f64>,
    x_expected: Vec<C>,
    residual_expected: Vec<f64>,
    m: usize,
    n: usize,
    k: usize,
    rank_expected: usize,
    rcond: f64,
    nonfinite: Nonfinite,
    kind: Kind,
}

fn hadamard(i: usize, j: usize, size: usize) -> f64 {
    let parity = (i & j).count_ones() & 1;
    (if parity == 0 { 1.0 } else { -1.0 }) / (size as f64).sqrt()
}

fn phase(i: usize, j: usize, salt: usize) -> C {
    let q = ((i * 5 + j * 7 + salt * 3) % 8) as f64;
    let angle = q * std::f64::consts::FRAC_PI_4;
    (angle.cos(), angle.sin())
}

fn upload<T: CudaDType>(
    data: &[C],
    m: usize,
    n: usize,
    order: FlagOrder,
    dev: &DeviceCuda,
    make: fn(C) -> T,
) -> Tensor<T, DeviceCuda, Ix2> {
    let raw: Vec<T> = (0..m * n)
        .map(|p| match order {
            RowMajor => make(data[(p / n) * n + p % n]),
            ColMajor => make(data[(p % m) * n + p / m]),
        })
        .collect();
    let layout = match order {
        RowMajor => [m, n].c(),
        ColMajor => [m, n].f(),
    };
    rt::asarray((raw, layout, dev)).into_dim::<Ix2>()
}

fn host_nd<'a, T: Clone + Send + Sync + 'static, Tr, B, D>(t: &TensorAny<Tr, T, B, D>) -> Vec<T>
where
    Tr: DataAPI<Data = <B as DeviceRawAPI<T>>::Raw> + DataIntoCowAPI<'a>,
    D: DimAPI,
    B: DeviceAPI<T> + DeviceToCpuAPI<T> + DeviceCreationAnyAPI<T> + OpAssignArbitaryAPI<T, D, D>,
{
    let contig = t.to_contig(RowMajor);
    let v = DeviceToCpuAPI::<T>::to_cpu_vec(contig.storage()).rstsr_unwrap();
    let offset = contig.layout().offset();
    let size = contig.layout().size();
    v[offset..offset + size].to_vec()
}

fn fixture(
    _name: &str,
    m: usize,
    n: usize,
    scale: f64,
    eps: f64,
    kind: Kind,
    nonfinite: Nonfinite,
    complex: bool,
) -> Fixture {
    let r = m.min(n);
    let k = 2;
    let ph = |i: usize, j: usize, salt: usize| {
        let p = phase(i, j, salt);
        if complex {
            p
        } else {
            (1.0, 0.0)
        }
    };
    let mut singular: Vec<f64> = (0..r).map(|i| 0.7 + 0.31 * i as f64).collect();
    match kind {
        Kind::Full => {}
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
                let im = if complex {
                    ((j * 5 + q * 2) % 6) as f64 / 11.0 - 0.2
                } else {
                    0.0
                };
                (re, im)
            })
        })
        .collect();
    let mut xexpected = Vec::with_capacity(n * k);
    for j in 0..n {
        for q in 0..k {
            xexpected.push(xstar[j * k + q]);
        }
    }
    let qb = |j: usize, k: usize| cscale(ph(j, k, 2), hadamard(j, k, n));
    let mut a = vec![(0.0, 0.0); m * n];
    for i in 0..m {
        for j in 0..n {
            let mut value = (0.0, 0.0);
            for k in 0..r {
                let p = cscale(ph(i, k, 1), hadamard(i, k, m));
                let q = cscale(ph(j, k, 2), hadamard(j, k, n));
                value = cadd(value, cscale(cmul(p, cconj(q)), singular[k]));
            }
            a[i * n + j] = value;
        }
    }
    let retained = match kind {
        Kind::Full => r,
        Kind::Deficient => r - 1,
        Kind::Zero => 0,
    };
    xexpected.fill((0.0, 0.0));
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
            for k in r..m {
                let amp = scale * (0.13 + 0.07 * ((k + q) % 3) as f64);
                orth = cadd(orth, cscale(cscale(ph(i, k, 3), hadamard(i, k, m)), amp));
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
        Nonfinite::None => {}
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

fn rank_prefix(s: &[f64], rcond: f64) -> usize {
    if s.is_empty() || !s[0].is_finite() {
        return 0;
    }
    let cutoff = rcond * s[0];
    s.iter()
        .take_while(|v| v.is_finite() && **v > cutoff)
        .count()
}

fn rescale_fixture_b(mut f: Fixture, ratio: f64) -> Fixture {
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

fn max_finite_identity(max: f64, eps: f64) -> Fixture {
    let mut a = vec![(0.0, 0.0); 4];
    let mut b = vec![(0.0, 0.0); 4];
    for i in 0..2 {
        a[i * 2 + i] = (max, 0.0);
        b[i * 2 + i] = (max, 0.0);
    }
    Fixture {
        a,
        b,
        singular_ideal: vec![max, max],
        x_expected: vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)],
        residual_expected: vec![],
        m: 2,
        n: 2,
        k: 2,
        rank_expected: 2,
        rcond: eps * 2.0,
        nonfinite: Nonfinite::None,
        kind: Kind::Full,
    }
}

fn zero_rhs_fixture(f: &Fixture) -> Fixture {
    Fixture {
        b: vec![],
        x_expected: vec![],
        residual_expected: vec![],
        k: 0,
        ..f.clone()
    }
}

struct Metrics {
    order_ok: bool,
    finite_s: bool,
    finite_u: bool,
    finite_vt: bool,
    rank: usize,
    s_err: f64,
    recon_err: f64,
    z_relerr: f64,
    host_x_err: f64,
    x_finite: bool,
    x_err: f64,
    residual_abs: f64,
    residual_rel: f64,
    residual_contract_ok: bool,
    naive_wrong_finite: bool,
    k_a: i32,
    k_b: i32,
    rank_expected: usize,
}

struct SubnormalOracle {
    rank: usize,
    s: Vec<f64>,
    x: Vec<C>,
    residuals: Vec<f64>,
}

fn subnormal_oracle(dtype: &str, shape: &str, kind: Kind) -> Option<SubnormalOracle> {
    let kind_name = match kind {
        Kind::Full => "Full",
        Kind::Deficient => "Deficient",
        Kind::Zero => "Zero",
    };
    for line in include_str!("../data/subnormal-oracles.tsv")
        .lines()
        .skip(1)
    {
        let fields = line.split(',').collect::<Vec<_>>();
        if fields[0] == dtype && fields[1] == shape && fields[2] == kind_name {
            let s = fields[4..8].iter().map(|v| v.parse().unwrap()).collect();
            let x = (0..8)
                .map(|i| {
                    (
                        fields[8 + 2 * i].parse().unwrap(),
                        fields[9 + 2 * i].parse().unwrap(),
                    )
                })
                .collect();
            let residuals = if shape.starts_with("4x") {
                vec![]
            } else {
                fields[24..26].iter().map(|v| v.parse().unwrap()).collect()
            };
            return Some(SubnormalOracle {
                rank: fields[3].parse().unwrap(),
                s,
                x,
                residuals,
            });
        }
    }
    None
}

fn floor_log2<T: Float>(value: T) -> i32 {
    let (mantissa, exponent, _) = value.integer_decode();
    let bits = 64u32 - 1 - mantissa.leading_zeros();
    exponent as i32 + bits as i32
}

fn power_f32(exponent: i32) -> f32 {
    let e = exponent.clamp(-149, 127);
    if e >= -126 {
        f32::from_bits(((e + 127) as u32) << 23)
    } else {
        f32::from_bits(1u32 << (e + 149) as u32)
    }
}

fn power_f64(exponent: i32) -> f64 {
    let e = exponent.clamp(-1074, 1023);
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (e + 1074) as u32)
    }
}

fn scaling_exponent<T: Float>(max_abs: T, lo: T, hi: T, emax: i32) -> i32 {
    if !max_abs.is_finite() || max_abs <= T::zero() || (max_abs >= lo && max_abs <= hi) {
        0
    } else {
        (-floor_log2(max_abs)).clamp(-(emax - 1), emax - 1)
    }
}

fn rescale_device<T: CudaDType + num::Num + rstsr_cuda::dtype::CudaArith, D: DimAPI>(
    tensor: &Tensor<T, DeviceCuda, D>,
    exponent: i32,
    emax: i32,
    make_power: impl Fn(i32) -> T,
) -> Tensor<T, DeviceCuda, D> {
    let mut out = tensor.clone();
    let mut remaining = exponent;
    while remaining != 0 {
        let step = remaining.clamp(-(emax - 1), emax - 1);
        out = out * make_power(step);
        remaining -= step;
    }
    out
}

fn rescale_host(value: C, exponent: i32, emax: i32) -> C {
    let mut out = value;
    let mut remaining = exponent;
    while remaining != 0 {
        let step = remaining.clamp(-(emax - 1), emax - 1);
        let power = power_f64(step);
        out = cscale(out, power);
        remaining -= step;
    }
    out
}

fn run_case<T, R>(
    dev: &DeviceCuda,
    f: &Fixture,
    order: FlagOrder,
    dtype_label: &str,
    make_t: fn(C) -> T,
    parts_t: fn(T) -> C,
    make_r: fn(f64) -> R,
    real_r: fn(R) -> f64,
    scaled: bool,
    emax: i32,
    power_r: fn(i32) -> R,
) -> std::result::Result<Metrics, String>
where
    T: CudaBlasFloat<Real = R> + CudaDType + CusolverScalar + Clone + Send + Sync + 'static,
    R: CudaDType
        + rstsr_cuda::dtype::CudaArith
        + Float
        + DTypeCastAPI<T>
        + Clone
        + Send
        + Sync
        + 'static,
{
    let eps = real_r(R::epsilon());
    let rcond = f.rcond;
    let a = upload(&f.a, f.m, f.n, order, dev, make_t);
    let b = upload(&f.b, f.m, f.k, order, dev, make_t);
    let uploaded = host_nd(&a).iter().copied().map(parts_t).collect::<Vec<_>>();
    let expected_upload = f.a.iter().map(|c| parts_t(make_t(*c))).collect::<Vec<_>>();
    let upload_err = uploaded
        .iter()
        .zip(&expected_upload)
        .map(|(g, e)| {
            if (g.0.is_nan() && e.0.is_nan()) || (*g == *e) {
                0.0
            } else {
                cabs(cadd(*g, cscale(*e, -1.0)))
            }
        })
        .fold(0.0, f64::max);
    if upload_err != 0.0 {
        return Err(format!(
            "upload mismatch {upload_err:e} got={:?} expected={:?}",
            &uploaded[..4],
            &f.a[..4]
        ));
    }
    let expected_b_upload = f.b.iter().map(|c| parts_t(make_t(*c))).collect::<Vec<_>>();
    let max_a = expected_upload.iter().map(|v| cabs(*v)).fold(0.0, f64::max);
    let max_b = expected_b_upload
        .iter()
        .map(|v| cabs(*v))
        .fold(0.0, f64::max);
    let nonfinite_input = expected_upload
        .iter()
        .chain(&expected_b_upload)
        .any(|v| !v.0.is_finite() || !v.1.is_finite());
    let lo = R::min_positive_value().sqrt();
    let hi = R::max_value().sqrt();
    let k_a = if scaled && !nonfinite_input {
        scaling_exponent(make_r(max_a), lo, hi, emax)
    } else {
        0
    };
    let k_b = if scaled && !nonfinite_input {
        scaling_exponent(make_r(max_b), lo, hi, emax)
    } else {
        0
    };
    let a = if k_a == 0 {
        a
    } else {
        a * make_t((real_r(power_r(k_a)), 0.0))
    };
    let b = if k_b == 0 {
        b
    } else {
        b * make_t((real_r(power_r(k_b)), 0.0))
    };
    let expected_a_scaled = expected_upload
        .iter()
        .map(|v| rescale_host(*v, k_a, emax))
        .collect::<Vec<_>>();
    let expected_b_scaled = expected_b_upload
        .iter()
        .map(|v| rescale_host(*v, k_b, emax))
        .collect::<Vec<_>>();
    let mut rank_expected = f.rank_expected;
    let mut singular_expected = f.singular_ideal.clone();
    let mut x_expected = f.x_expected.clone();
    let mut residual_expected = f.residual_expected.clone();
    if scaled && max_a > 0.0 && max_a < real_r(lo) && max_b < real_r(lo) {
        if let Some(oracle) = subnormal_oracle(dtype_label, &format!("{}x{}", f.m, f.n), f.kind) {
            rank_expected = oracle.rank;
            singular_expected = oracle.s;
            if f.k > 0 {
                x_expected = oracle.x;
            }
            residual_expected = oracle.residuals;
        }
    }
    let (s, u, vt, _) = GESVD::default()
        .a(a.view())
        .compute_uv(true)
        .full_matrices(false)
        .build()
        .map_err(|e| format!("build {e}"))?
        .run()
        .map_err(|e| format!("gesvd {e}"))?;
    let u = u.unwrap();
    let vt = vt.unwrap();
    let _poison = poisoned_f(dev).map_err(|e| format!("poison {e}"))?;
    let sh = host_nd(&s);
    let uh = host_nd(&u);
    let vth = host_nd(&vt);
    let sr: Vec<f64> = sh.iter().copied().map(real_r).collect();
    let s_out = rescale_device(&s, -k_a, emax, power_r);
    let so = host_nd(&s_out)
        .iter()
        .copied()
        .map(real_r)
        .collect::<Vec<_>>();
    let finite_s = sr.iter().chain(&so).all(|v| v.is_finite());
    let finite_u = uh.iter().all(|v| {
        let p = parts_t(*v);
        p.0.is_finite() && p.1.is_finite()
    });
    let finite_vt = vth.iter().all(|v| {
        let p = parts_t(*v);
        p.0.is_finite() && p.1.is_finite()
    });
    let order_ok = sr.windows(2).all(|w| w[0] >= w[1]);
    let rank = rank_prefix(&sr, rcond);
    let singular_expected_scaled = singular_expected
        .iter()
        .map(|v| rescale_host((*v, 0.0), k_a, emax).0)
        .collect::<Vec<_>>();
    let s0 = singular_expected_scaled
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    let sscale = if s0 > 0.0 { s0 } else { 1.0 };
    let s_err = sr
        .iter()
        .zip(&singular_expected_scaled)
        .map(|(got, exp)| (got - exp).abs() / sscale)
        .fold(0.0, f64::max);
    let r = f.m.min(f.n);
    let recon_err = (0..f.m)
        .flat_map(|i| (0..f.n).map(move |j| (i, j)))
        .map(|(i, j)| {
            let mut got = (0.0, 0.0);
            for k in 0..r {
                got = cadd(
                    got,
                    cmul(
                        parts_t(uh[i * r + k]),
                        cmul((sr[k], 0.0), parts_t(vth[k * f.n + j])),
                    ),
                );
            }
            cabs(cadd(got, cscale(expected_a_scaled[i * f.n + j], -1.0)))
        })
        .fold(0.0, f64::max)
        / sscale;
    let invalid_a = matches!(f.nonfinite, Nonfinite::ANaN | Nonfinite::AInf);
    let naive_wrong_finite = invalid_a && finite_s && rank == 0 && rank_expected != 0;
    let nonfinite_s = !finite_s;

    let mut z_gpu_host = None;
    let (x, residuals): (Vec<C>, Vec<f64>) = if nonfinite_s {
        (
            vec![(f64::NAN, f64::NAN); f.n * f.k],
            if f.m > f.n {
                vec![f64::NAN; f.k]
            } else {
                vec![]
            },
        )
    } else if f.k == 0 {
        (vec![], vec![])
    } else if rank == 0 {
        (
            vec![(0.0, 0.0); f.n * f.k],
            if f.m > f.n {
                vec![f64::NAN; f.k]
            } else {
                vec![]
            },
        )
    } else {
        let uh_dev = u.view().into_reverse_axes().conj();
        let z = rt::matmul(uh_dev, b.view());
        z_gpu_host = Some(host_nd(&z).iter().copied().map(parts_t).collect::<Vec<_>>());
        let vr_dev = vt.i((..rank, ..)).into_reverse_axes().conj();
        let s_t = s.astype::<T>();
        let z_scaled = z.i((..rank, ..)) / s_t.i((..rank, None));
        let x = rt::matmul(vr_dev, z_scaled);
        let x = rescale_device(&x, k_a - k_b, emax, |e| make_t((real_r(power_r(e)), 0.0)));
        let x = host_nd(&x).iter().copied().map(parts_t).collect();
        let residuals = if f.m > f.n && rank == f.n {
            let un_dev = u.i((.., ..rank));
            let r = b.view() - rt::matmul(un_dev, z.i((..rank, ..)));
            let r = rescale_device(&r, -k_b, emax, |e| make_t((real_r(power_r(e)), 0.0)));
            let r = host_nd(&r);
            let mut res = vec![0.0; f.k];
            for i in 0..f.m {
                for q in 0..f.k {
                    res[q] += cnorm2(parts_t(r[i * f.k + q]));
                }
            }
            res.into_iter().map(|v| real_r(make_r(v))).collect()
        } else if f.m > f.n {
            vec![f64::NAN; f.k]
        } else {
            vec![]
        };
        (x, residuals)
    };
    let x_err = x
        .iter()
        .zip(&x_expected)
        .map(|(got, exp)| cnorm2(cadd(*got, cscale(*exp, -1.0))))
        .sum::<f64>()
        .sqrt()
        / x_expected
            .iter()
            .map(|e| cnorm2(*e))
            .sum::<f64>()
            .sqrt()
            .max(1e-300);
    let b_upload = expected_b_scaled;
    let mut x_host = vec![(0.0, 0.0); f.n * f.k];
    if finite_s && rank > 0 {
        for i in 0..rank {
            for q in 0..f.k {
                let mut z = (0.0, 0.0);
                for m in 0..f.m {
                    z = cadd(
                        z,
                        cmul(cconj(parts_t(uh[m * r + i])), b_upload[m * f.k + q]),
                    );
                }
                let scaled = cdiv(z, (sr[i], 0.0));
                for j in 0..f.n {
                    x_host[j * f.k + q] = cadd(
                        x_host[j * f.k + q],
                        cmul(cconj(parts_t(vth[i * f.n + j])), scaled),
                    );
                }
            }
        }
    }
    for value in &mut x_host {
        *value = rescale_host(*value, k_a - k_b, emax);
    }
    let host_x_err = x_host
        .iter()
        .zip(&x_expected)
        .map(|(got, exp)| cnorm2(cadd(*got, cscale(*exp, -1.0))))
        .sum::<f64>()
        .sqrt()
        / x_expected
            .iter()
            .map(|e| cnorm2(*e))
            .sum::<f64>()
            .sqrt()
            .max(1e-300);
    let z_relerr = z_gpu_host
        .as_ref()
        .map(|zg| {
            let mut zh = vec![(0.0, 0.0); r * f.k];
            for i in 0..r {
                for q in 0..f.k {
                    for m in 0..f.m {
                        zh[i * f.k + q] = cadd(
                            zh[i * f.k + q],
                            cmul(cconj(parts_t(uh[m * r + i])), b_upload[m * f.k + q]),
                        );
                    }
                }
            }
            let zmax = zh.iter().map(|e| cabs(*e)).fold(0.0, f64::max);
            let zscale = if zmax > 0.0 { zmax } else { 1.0 };
            zg.iter()
                .zip(&zh)
                .map(|(g, e)| {
                    cnorm2(cadd(
                        (g.0 / zscale, g.1 / zscale),
                        (-e.0 / zscale, -e.1 / zscale),
                    ))
                })
                .sum::<f64>()
                .sqrt()
                / zh.iter()
                    .map(|e| cnorm2((e.0 / zscale, e.1 / zscale)))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-300)
        })
        .unwrap_or(f64::NAN);
    let x_finite = x.iter().all(|v| v.0.is_finite() && v.1.is_finite());
    let residual_abs = residuals
        .iter()
        .zip(
            &residual_expected
                .iter()
                .map(|v| real_r(make_r(*v)))
                .collect::<Vec<_>>(),
        )
        .map(|(g, e)| (g - e).abs())
        .fold(0.0, f64::max);
    let residual_rel = residuals
        .iter()
        .zip(
            &residual_expected
                .iter()
                .map(|v| real_r(make_r(*v)))
                .collect::<Vec<_>>(),
        )
        .map(|(g, e)| {
            if e.abs() > 0.0 {
                (g - e).abs() / e.abs()
            } else {
                g.abs()
            }
        })
        .fold(0.0, f64::max);
    let residual_contract_ok = if f.m <= f.n {
        residuals.is_empty()
    } else if rank < f.n || nonfinite_s {
        residuals.len() == f.k && residuals.iter().all(|v| v.is_nan())
    } else {
        residuals.len() == f.k && residuals.iter().all(|v| v.is_finite())
    };
    let _ = eps;
    Ok(Metrics {
        order_ok,
        finite_s,
        finite_u,
        finite_vt,
        rank,
        s_err,
        recon_err,
        z_relerr,
        host_x_err,
        x_finite,
        x_err,
        residual_abs,
        residual_rel,
        residual_contract_ok,
        naive_wrong_finite,
        k_a,
        k_b,
        rank_expected,
    })
}

fn nonfinite_info<T, R>(
    dev: &DeviceCuda,
    f: &Fixture,
    order: FlagOrder,
    make_t: fn(C) -> T,
    make_r: fn(f64) -> R,
    real_r: fn(R) -> f64,
) -> String
where
    T: CudaBlasFloat<Real = R> + CudaDType + CusolverScalar,
    R: CudaDType,
{
    let a = upload(&f.a, f.m, f.n, order, dev, make_t);
    let result = GESVD::default()
        .a(a.view())
        .compute_uv(true)
        .full_matrices(false)
        .build()
        .unwrap()
        .run();
    let poison = poisoned_f(dev).ok().flatten();
    let mut flags = CudaRuntimeFlags::default();
    flags.linalg_check_info = true;
    let checked_dev = DeviceCuda::default().with_flags(flags);
    let a2 = upload(&f.a, f.m, f.n, order, &checked_dev, make_t);
    let checked = GESVD::default()
        .a(a2.view())
        .compute_uv(true)
        .full_matrices(false)
        .build()
        .unwrap()
        .run();
    let checked = match checked {
        Ok((s, _, _, _)) => format!(
            "ok s={:?}",
            host_nd(&s).iter().copied().map(real_r).collect::<Vec<_>>()
        ),
        Err(e) => format!("err {e}"),
    };
    let default = match result {
        Ok((s, _, _, _)) => format!(
            "ok s={:?}",
            host_nd(&s).iter().copied().map(real_r).collect::<Vec<_>>()
        ),
        Err(e) => format!("err {e}"),
    };
    let _ = make_r;
    format!("poison={poison:?} default={default} checked={checked}")
}

/// Legacy (pre-P1) unscaled / scaled numerical probe. Preserved for its
/// historical 225/32 and 293/8 evidence; P1 lives in `src/p1/`.
pub fn run_legacy(scaled: bool) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut log = String::new();
    writeln!(log, "CUDA GESVD lstsq numerical probe")?;
    writeln!(log, "rstsr_commit=8b7c9a38ffc2dd771401fab75f5582e65ee325d6")?;
    writeln!(
        log,
        "hardware=NVIDIA GeForce RTX 5070 Laptop GPU sm_120 driver=595.112.07"
    )?;
    writeln!(
        log,
        "route=public GESVD thin U/VT + public rt::matmul; host S read; no FFI"
    )?;
    writeln!(
        log,
        "mode={}",
        if scaled {
            "power-of-two-scaled-prototype"
        } else {
            "unscaled-baseline"
        }
    )?;
    let dev = DeviceCuda::default();
    let mut pass = 0usize;
    let mut fail = 0usize;
    let mut run = |line: String, ok: bool| {
        writeln!(log, "{} {line}", if ok { "PASS" } else { "FAIL" }).unwrap();
        if ok {
            pass += 1;
        } else {
            fail += 1;
        }
    };
    macro_rules! dtype {
        ($label:literal, $t:ty, $r:ty, $mt:expr, $pt:expr, $mr:expr, $rr:expr, $eps:expr, $scales:expr, $emax:expr, $power:expr) => {{
            for order in [RowMajor, ColMajor] {
                for (m, n) in [(8, 4), (4, 8)] {
                    for scale in $scales {
                        for kind in [Kind::Full, Kind::Deficient, Kind::Zero] {
                            let f = fixture(&format!("{} {order:?} {m}x{n} {scale:e} {kind:?}", $label), m, n, scale, $eps, kind, Nonfinite::None, $label.starts_with("c"));
                            match run_case::<$t, $r>(&dev, &f, order, $label, $mt, $pt, $mr, $rr, scaled, $emax, $power) {
                                Ok(v) => {
                                    let xtol = if $label.contains("64") { 2e-11 } else if !scaled && scale == 1e-40 { 3e-3 } else { 2e-4 };
                                    let rtol = if $label.contains("64") { 2e-10 } else if !scaled && scale == 1e-40 { 0.2 } else { 2e-3 };
                                    let stol = if $label.contains("64") { 2e-12 } else if !scaled && scale == 1e-40 { 3e-3 } else { 2e-6 };
                                    let ok = v.order_ok && v.finite_s && v.finite_u && v.finite_vt && v.rank == v.rank_expected && v.s_err <= stol && v.recon_err <= stol && v.x_err <= xtol && v.residual_rel <= rtol && v.residual_contract_ok;
                                    run(format!("{} order={order:?} scale={scale:e} {kind:?} rank={}/{} kA={} kB={} s_finite={} uv_finite={}/{} ordered={} s_relerr={:.3e} recon_abs={:.3e} z_relerr={:.3e} host_x_relerr={:.3e} x_relerr={:.3e} res_abs={:.3e} res_rel={:.3e} res_contract={}", $label, v.rank, v.rank_expected, v.k_a, v.k_b, v.finite_s, v.finite_u, v.finite_vt, v.order_ok, v.s_err, v.recon_err, v.z_relerr, v.host_x_err, v.x_err, v.residual_abs, v.residual_rel, v.residual_contract_ok), ok);
                                },
                                Err(e) => run(format!("{} {order:?} {m}x{n} {scale:e} {kind:?} ERROR {e}", $label), false),
                            }
                        }
                    }
                    for nf in [Nonfinite::ANaN, Nonfinite::AInf, Nonfinite::BNaN, Nonfinite::BInf] {
                        let f = fixture(&format!("{} nonfinite {nf:?}", $label), m, n, 1.0, $eps, Kind::Full, nf, $label.starts_with("c"));
                        match run_case::<$t, $r>(&dev, &f, order, $label, $mt, $pt, $mr, $rr, scaled, $emax, $power) {
                            Ok(v) => {
                                let invalid_a = matches!(nf, Nonfinite::ANaN | Nonfinite::AInf);
                                let invalid_b = matches!(nf, Nonfinite::BNaN | Nonfinite::BInf);
                                let safe = !v.naive_wrong_finite && (!invalid_a || !v.finite_s) && (!invalid_b || v.rank == 0 || !v.x_finite);
                                run(format!("{} nonfinite={nf:?} {order:?} {m}x{n} rank={} s_finite={} ordered={} x_finite={} x_relerr={:.3e} wrong_finite={} detail={}", $label, v.rank, v.finite_s, v.order_ok, v.x_finite, v.x_err, v.naive_wrong_finite, nonfinite_info::<$t, $r>(&dev, &f, order, $mt, $mr, $rr)), safe);
                            },
                            Err(e) => run(format!("{} nonfinite={nf:?} ERROR {e}", $label), false),
                        }
                    }
                    let subnormal = if $label.contains("64") { 1e-310 } else { 1e-40 };
                    let k0 = zero_rhs_fixture(&fixture("k0", m, n, subnormal, $eps, Kind::Full, Nonfinite::None, $label.starts_with("c")));
                    match run_case::<$t, $r>(&dev, &k0, order, $label, $mt, $pt, $mr, $rr, scaled, $emax, $power) {
                        Ok(v) => {
                            let stol = if $label.contains("64") { 2e-12 } else { 2e-6 };
                            let ok = v.order_ok && v.finite_s && v.rank == v.rank_expected && v.s_err <= stol && v.recon_err <= stol && v.x_err.abs() == 0.0 && v.residual_contract_ok;
                            run(format!("{} K0 order={order:?} {m}x{n} rank={}/{} kA={} kB={} x_relerr={:.3e} res_contract={}", $label, v.rank, v.rank_expected, v.k_a, v.k_b, v.x_err, v.residual_contract_ok), ok);
                        },
                        Err(e) => run(format!("{} K0 {order:?} {m}x{n} ERROR {e}", $label), false),
                    }
                    if $label == "f32" || $label == "c32" {
                        let a_scale = (f32::MIN_POSITIVE.sqrt() * 0.75) as f64;
                        let b_scale = (f32::MAX.sqrt() * 1.5) as f64;
                        for (a_scale, b_scale) in [(a_scale, b_scale), (b_scale, a_scale)] {
                            let base = fixture("independent", m, n, a_scale, $eps, Kind::Deficient, Nonfinite::None, $label.starts_with("c"));
                            let f = rescale_fixture_b(base, b_scale / a_scale);
                            let f = rescale_fixture_b(f, 0.9);
                            match run_case::<$t, $r>(&dev, &f, order, $label, $mt, $pt, $mr, $rr, scaled, $emax, $power) {
                                Ok(v) => {
                                    let ok = v.order_ok && v.finite_s && v.rank == v.rank_expected && v.s_err <= 2e-6 && v.recon_err <= 2e-6 && v.x_err <= 2e-4 && v.residual_rel <= 2e-3 && v.residual_contract_ok;
                                    run(format!("{} independent A={a_scale:e} B={b_scale:e} order={order:?} {m}x{n} rank={}/{} kA={} kB={} split={} x_relerr={:.3e} res_rel={:.3e}", $label, v.rank, v.rank_expected, v.k_a, v.k_b, v.k_a - v.k_b, v.x_err, v.residual_rel), ok);
                                },
                                Err(e) => run(format!("{} independent A={a_scale:e} B={b_scale:e} ERROR {e}", $label), false),
                            }
                        }
                    }
                }
            let max = if $label.contains("64") { f64::MAX } else { f32::MAX as f64 };
            let f = max_finite_identity(max, $eps);
            match run_case::<$t, $r>(&dev, &f, order, $label, $mt, $pt, $mr, $rr, scaled, $emax, $power) {
                Ok(v) => {
                    let stol = if $label.contains("64") { 2e-12 } else { 2e-6 };
                    let ok = v.order_ok && v.finite_s && v.rank == 2 && v.s_err <= stol && v.recon_err <= stol && v.x_err <= if $label.contains("64") { 2e-11 } else { 2e-4 } && v.k_a == -($emax - 1) && v.k_b == -($emax - 1);
                    run(format!("{} max-finite order={order:?} rank={} kA={} kB={} s_relerr={:.3e} x_relerr={:.3e}", $label, v.rank, v.k_a, v.k_b, v.s_err, v.x_err), ok);
                },
                Err(e) => run(format!("{} max-finite {order:?} ERROR {e}", $label), false),
            }
            }
        }};
    }
    dtype!(
        "f32",
        f32,
        f32,
        |c| c.0 as f32,
        |v| (v as f64, 0.0),
        |v| v as f32,
        |v| v as f64,
        f32::EPSILON as f64,
        [1.0, 1e15, 1e-15, 1e-40],
        128,
        power_f32
    );
    dtype!(
        "f64",
        f64,
        f64,
        |c| c.0,
        |v| (v, 0.0),
        |v| v,
        |v| v,
        f64::EPSILON,
        [1.0, 1e150, 1e-150, 1e-310],
        1024,
        power_f64
    );
    dtype!(
        "c32",
        Complex<f32>,
        f32,
        |c| Complex::new(c.0 as f32, c.1 as f32),
        |v| (v.re as f64, v.im as f64),
        |v| v as f32,
        |v| v as f64,
        f32::EPSILON as f64,
        [1.0, 1e15, 1e-15, 1e-40],
        128,
        power_f32
    );
    dtype!(
        "c64",
        Complex<f64>,
        f64,
        |c| Complex::new(c.0, c.1),
        |v| (v.re, v.im),
        |v| v,
        |v| v,
        f64::EPSILON,
        [1.0, 1e150, 1e-150, 1e-310],
        1024,
        power_f64
    );
    let mut powers_ok = true;
    for e in [-149, -127, -126, -1, 0, 1, 126, 127] {
        powers_ok &= floor_log2(power_f32(e)) == e;
    }
    for e in [-1074, -1023, -1022, -1, 0, 1, 1022, 1023] {
        powers_ok &= floor_log2(power_f64(e)) == e;
    }
    run(
        format!("exact-power/floor-log2 f32/f64 boundaries={powers_ok}"),
        powers_ok,
    );
    let lo32 = f32::MIN_POSITIVE.sqrt();
    let hi32 = f32::MAX.sqrt();
    let lo64 = f64::MIN_POSITIVE.sqrt();
    let hi64 = f64::MAX.sqrt();
    let boundary_ok = scaling_exponent(lo32, lo32, hi32, 128) == 0
        && scaling_exponent(hi32, lo32, hi32, 128) == 0
        && scaling_exponent(f32::from_bits(lo32.to_bits() - 1), lo32, hi32, 128) != 0
        && scaling_exponent(f32::from_bits(hi32.to_bits() + 1), lo32, hi32, 128) != 0
        && scaling_exponent(lo64, lo64, hi64, 1024) == 0
        && scaling_exponent(hi64, lo64, hi64, 1024) == 0
        && scaling_exponent(f64::from_bits(lo64.to_bits() - 1), lo64, hi64, 1024) != 0
        && scaling_exponent(f64::from_bits(hi64.to_bits() + 1), lo64, hi64, 1024) != 0
        && scaling_exponent(f32::from_bits(1), lo32, hi32, 128) == 127
        && scaling_exponent(f64::from_bits(1), lo64, hi64, 1024) == 1023
        && scaling_exponent(f32::MAX, lo32, hi32, 128) == -127
        && scaling_exponent(f64::MAX, lo64, hi64, 1024) == -1023;
    run(
        format!("closed-interval/clamp boundaries={boundary_ok}"),
        boundary_ok,
    );
    let split32 = rt::asarray((vec![f32::from_bits(1)], [1, 1].c(), &dev)).into_dim::<Ix2>();
    let split32 = rescale_device(&split32, 254, 128, power_f32);
    let split32_ok = host_nd(&split32)[0].to_bits() == power_f32(105).to_bits();
    run(
        format!("device split-rescale f32 exponent=254 result=2^105 exact={split32_ok}"),
        split32_ok,
    );
    let split64 = rt::asarray((vec![f64::from_bits(1)], [1, 1].c(), &dev)).into_dim::<Ix2>();
    let split64 = rescale_device(&split64, 2046, 1024, power_f64);
    let split64_ok = host_nd(&split64)[0].to_bits() == power_f64(972).to_bits();
    run(
        format!("device split-rescale f64 exponent=2046 result=2^972 exact={split64_ok}"),
        split64_ok,
    );
    let cutoff = f32::EPSILON as f64 * 8.0;
    run(
        format!(
            "strict-prefix synthetic rank={} expected=2",
            rank_prefix(&[1.0, 4.0 * cutoff, cutoff, 0.25 * cutoff], cutoff)
        ),
        rank_prefix(&[1.0, 4.0 * cutoff, cutoff, 0.25 * cutoff], cutoff) == 2,
    );
    writeln!(log, "SUMMARY pass={pass} fail={fail}")?;
    print!("{log}");
    std::fs::write(
        if scaled {
            "data/lstsq-scaled-probe.log"
        } else {
            "data/lstsq-probe.log"
        },
        log,
    )?;
    if fail != 0 {
        std::process::exit(2);
    }
    Ok(())
}
