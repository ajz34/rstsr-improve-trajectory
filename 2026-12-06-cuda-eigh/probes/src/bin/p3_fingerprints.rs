//! P3 — accuracy (random and clustered spectra, syevd vs syevj vs NumPy) and
//! the rstsr shared-test fingerprints on the manifest matrices 'a' and 'b'
//! (`rstsr_test_manifest::get_vec::<f64/c64>` data, reproduced by reading the
//! `.npy` resources directly).

use cudarc::cusolver::sys as cs;
use eigh_probe::*;

/// Residual / orthogonality of one driver on one matrix (+ NumPy).
unsafe fn accuracy<T: Ev>(g: &mut Gpu, label: &str, n: usize, a: &[C], exact: Option<&[f64]>, jinfo: cs::syevjInfo_t) {
    let a = T::dec(&T::enc(a));
    let complex = T::COMPLEX;
    let (w_np, v_np) = numpy_std("p3", &a, n, complex, true);
    let cn = check_std::<T>(n, &a, &w_np, &v_np, None);
    println!("| {label} | NumPy (OpenBLAS) | {} | {:.2e} | {:.2e} |", lam_err(&w_np, &a, n, exact), cn.residual, cn.orth);
    for kind in [Kind::Evd, Kind::Evj] {
        let o = run::<T>(g, &Spec::new(kind, true, false), n, &a, &[], &[], if kind.is_jacobi() { jinfo } else { std::ptr::null_mut() });
        let c = check_std::<T>(n, &a, &o.w, &o.a, None);
        println!(
            "| {label} | cuSOLVER {} | {} | {:.2e} | {:.2e} |",
            kind.name(),
            lam_err(&o.w, &a, n, exact),
            c.residual,
            c.orth
        );
    }
}

/// max |λ - λref| (relative to max|λref|), λref = exact spectrum or NumPy's.
fn lam_err(w: &[f64], _a: &[C], n: usize, exact: Option<&[f64]>) -> String {
    let _ = n;
    match exact {
        Some(e) => {
            let abs = w.iter().zip(e).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
            let small = w.iter().zip(e).take(4).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
            format!("{abs:.1e} abs (4-fold λ=1: {small:.1e})")
        },
        None => "n/a".into(),
    }
}

/// diag(1,1,1,1,2,…,n-3) conjugated by a random unitary: exactly Hermitian.
fn clustered(rng: &mut Xs, n: usize, complex: bool) -> (Vec<C>, Vec<f64>) {
    let u = orthonormalize(&rand_mat(rng, n, complex), n);
    let d: Vec<f64> = (0..n).map(|i| if i < 4 { 1.0 } else { (i - 1) as f64 }).collect();
    (conjugate_diag(&u, &d, n), d)
}

// ---------------------------------------------------------------- fingerprints

fn sym_lower(a: &[C], n: usize) -> Vec<C> {
    let mut s = vec![C::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            let v = if i > j {
                a[i * n + j]
            } else if i == j {
                C::real(a[i * n + i].re)
            } else {
                a[j * n + i].conj()
            };
            s[i + j * n] = v;
        }
    }
    s
}

fn sym_upper(a: &[C], n: usize) -> Vec<C> {
    let mut s = vec![C::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            let v = if i < j {
                a[i * n + j]
            } else if i == j {
                C::real(a[i * n + i].re)
            } else {
                a[j * n + i].conj()
            };
            s[i + j * n] = v;
        }
    }
    s
}

/// fingerprint of |V| where V is the col-major eigenvector matrix read into
/// the row-major rstsr tensor v (v[i][k] = V[i][k]): sum |V[i][k]| cos(i*n + k).
fn fp_v_rowmajor(v: &[C], n: usize) -> f64 {
    let mut s = 0.0;
    for k in 0..n {
        for i in 0..n {
            s += v[i + k * n].abs() * ((i * n + k) as f64).cos();
        }
    }
    s
}

/// Same through the literal route: conj-transpose the col-major buffer in place,
/// then fingerprint the storage order.
fn fp_v_via_conj_transpose(z: &[C], n: usize) -> (f64, f64) {
    let mut z = z.to_vec();
    for j in 0..n {
        z[j + j * n] = z[j + j * n].conj();
        for i in (j + 1)..n {
            let a = z[i + j * n];
            let b = z[j + i * n];
            z[i + j * n] = b.conj();
            z[j + i * n] = a.conj();
        }
    }
    let plain = fp_abs(&z).re;
    (plain, fingerprint_kahan(&z.iter().map(|x| C::real(x.abs())).collect::<Vec<_>>()).re)
}

struct FpCase {
    name: &'static str,
    gen: bool,
    itype: i32,
    upper: bool,
    gw: f64,
    gv: f64,
}

unsafe fn fingerprints<T: Ev>(g: &mut Gpu, suffix: &str) {
    let n = 1024usize;
    let read = |c: &str| -> Vec<C> {
        let f = read_npy(&format!("{MANIFEST_DIR}/{c}-{suffix}.npy"));
        assert_eq!(f.dtype, if T::COMPLEX { "<c16" } else { "<f8" });
        assert_eq!(f.shape, vec![n * n]);
        T::dec(&f.data)
    };
    let a_raw = read("a");
    let b_raw = read("b");
    let cases: Vec<FpCase> = if T::COMPLEX {
        vec![
            FpCase { name: "default (Lower)", gen: false, itype: 1, upper: false, gw: -100.79793355894122, gv: -7.450761195788254 },
            FpCase { name: "Upper", gen: false, itype: 1, upper: true, gw: -103.99103522434956, gv: -12.184946930165328 },
            FpCase { name: "(a, b) default Lower, itype 1", gen: true, itype: 1, upper: false, gw: -97.43376763322635, gv: -4.3181177983574255 },
            FpCase { name: "(a, b, Upper, 3)", gen: true, itype: 3, upper: true, gw: -4656.824753078057, gv: -0.15861903557045487 },
        ]
    } else {
        vec![
            FpCase { name: "default (Lower)", gen: false, itype: 1, upper: false, gw: -71.4747209499407, gv: -9.903934930318247 },
            FpCase { name: "Upper", gen: false, itype: 1, upper: true, gw: -71.4902453763506, gv: 6.973792268793419 },
            FpCase { name: "(a, b) default Lower, itype 1", gen: true, itype: 1, upper: false, gw: -89.60433120129908, gv: -5.243112559130817 },
            FpCase { name: "(a, b, Upper, 3)", gen: true, itype: 3, upper: true, gw: -2503.84161931662, gv: 152.17700520642055 },
        ]
    };
    for c in &cases {
        // the planned CUDA route: raw row-major bytes, uplo flipped
        let s = if c.gen { Spec::gen(Kind::Gvd, c.itype, true, !c.upper) } else { Spec::new(Kind::Evd, true, !c.upper) };
        let o = run::<T>(g, &s, n, &a_raw, if c.gen { &b_raw } else { &[] }, &[], std::ptr::null_mut());
        let fw = fp_reals(&o.w);
        let (fv, fv_kahan) = fp_v_via_conj_transpose(&o.a, n);
        let fv_direct = fp_v_rowmajor(&o.a, n);
        // NumPy on the symmetrized logical matrix (the same triangle)
        let (sa, sb) = if c.upper { (sym_upper(&a_raw, n), sym_upper(&b_raw, n)) } else { (sym_lower(&a_raw, n), sym_lower(&b_raw, n)) };
        let (w_np, v_np) = if c.gen { numpy_gen("p3", &sa, &sb, n, T::COMPLEX, c.itype, !c.upper) } else { numpy_std("p3", &sa, n, T::COMPLEX, !c.upper) };
        let fw_np = fp_reals(&w_np);
        let fv_np = fp_v_rowmajor(&v_np, n);
        let pw = (fw - c.gw).abs();
        let pv = (fv - c.gv).abs();
        println!(
            "| {} {} | fp(w): GPU {fw:.9}, golden {:.9}, Δ {pw:.1e} {} | fp(|V|): GPU {fv:.9}, golden {:.9}, Δ {pv:.1e} {} | NumPy fp(w) {fw_np:.9}, fp(|V|) {fv_np:.9} | λ GPU [{:.6}, {:.6}, {:.6}, …, {:.6}] NumPy [{:.6}, {:.6}, {:.6}, …, {:.6}] | status {} info {} |",
            T::NAME,
            c.name,
            c.gw,
            if pw < 1e-8 { "PASS" } else { "FAIL" },
            c.gv,
            if pv < 1e-8 { "PASS" } else { "FAIL" },
            o.w[0],
            o.w[1],
            o.w[2],
            o.w[n - 1],
            w_np[0],
            w_np[1],
            w_np[2],
            w_np[n - 1],
            o.status as u32,
            o.info
        );
        if c.name.starts_with("default") {
            println!(
                "| {} summation-order check (default case) | fp(|V|) direct-sum {:.13} vs conj-transpose-then-sum {:.13} (Δ {:.1e}) vs Kahan {:.13} (Δ {:.1e}) | | | | |",
                T::NAME,
                fv_direct,
                fv,
                (fv_direct - fv).abs(),
                fv_kahan,
                (fv_kahan - fv).abs()
            );
        }
    }
    if T::COMPLEX {
        // cuSOLVER must ignore the imaginary part of the diagonal of the raw 'a'
        let mut az = a_raw.clone();
        for i in 0..n {
            az[i * n + i] = C::real(az[i * n + i].re);
        }
        let max_im = (0..n).map(|i| a_raw[i * n + i].im.abs()).fold(0.0f64, f64::max);
        let o1 = run::<T>(g, &Spec::new(Kind::Evd, true, true), n, &a_raw, &[], &[], std::ptr::null_mut());
        let o2 = run::<T>(g, &Spec::new(Kind::Evd, true, true), n, &az, &[], &[], std::ptr::null_mut());
        let same_w = o1.w.iter().zip(&o2.w).all(|(x, y)| x.to_bits() == y.to_bits());
        let max_dw = o1.w.iter().zip(&o2.w).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        println!(
            "| c64 raw diagonal has max |Im| {max_im:.3}: w with the diagonal imaginary part zeroed | w bitwise identical: {same_w} (max |Δλ| {max_dw:.1e}) | | | | | |"
        );
    }
}

fn main() {
    let mut g = Gpu::new();
    unsafe {
        let mut jinfo: cs::syevjInfo_t = std::ptr::null_mut();
        cs::cusolverDnCreateSyevjInfo(&mut jinfo);
        print_head("P3: accuracy and the shared-test fingerprints");
        println!("\n**(a) Residual ‖AV−VΛ‖/‖A‖ and orthogonality ‖VᴴV−I‖ (host f64 checks on the downloaded results); clustered: A = U diag(1,1,1,1,2,…,n−3) Uᴴ, n=256**\n");
        println!("| matrix | driver | λ error | residual | orthogonality |");
        println!("|---|---|---|---|---|");
        for dt in ["f32", "f64", "c64"] {
            macro_rules! acc {
                ($t:ty, $complex:expr, $seed:expr) => {{
                    let (a, _) = rand_pair(&mut Xs::new($seed), 1024, $complex);
                    accuracy::<$t>(&mut g, &format!("{} random n=1024", <$t as Ev>::NAME), 1024, &a, None, jinfo);
                    let (cl, d) = clustered(&mut Xs::new($seed + 1), 256, $complex);
                    accuracy::<$t>(&mut g, &format!("{} clustered n=256", <$t as Ev>::NAME), 256, &cl, Some(&d), jinfo);
                }};
            }
            match dt {
                "f32" => acc!(F32, false, 3001),
                "f64" => acc!(F64, false, 3002),
                _ => acc!(C64, true, 3003),
            }
        }

        println!("\n**(b) Shared-test fingerprints: manifest 'a'/'b' raw row-major bytes uploaded as is, `uplo` flipped (RowMajor Lower → cuSOLVER UPPER); fp(w) = Σ w[i]·cos(i), fp(|V|) = Σ |V[i][k]|·cos(i·n+k) with V read into the row-major rstsr tensor; tolerance 1e-8**\n");
        println!("| case | fp(w) GPU / golden / Δ | fp(|V|) GPU / golden / Δ | NumPy reference | first eigenvalues GPU vs NumPy | status |");
        println!("|---|---|---|---|---|---|");
        fingerprints::<F64>(&mut g, "f64");
        fingerprints::<C64>(&mut g, "c64");
        cs::cusolverDnDestroySyevjInfo(jinfo);
    }
}
