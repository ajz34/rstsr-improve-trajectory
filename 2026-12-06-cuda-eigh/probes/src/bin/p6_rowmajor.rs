//! P6 — the row-major view claim: a row-major Hermitian buffer uploaded as is
//! and solved with `uplo = UPPER` (the `uplo.flip()` of a row-major `Lower`
//! request) comes back as `Vᵀ` (real) resp. `Vᴴ` (complex) when read
//! row-major; one in-place conjugate-transpose restores `V`.

use eigh_probe::*;

fn n2() -> usize {
    64
}

/// Logical row-major Hermitian matrix stored flat (H[i][j] = flat[i*n+j]),
/// built from the strict lower part of a random matrix.
fn rowmajor_hermitian(rng: &mut Xs, n: usize, complex: bool) -> Vec<C> {
    let m = rand_mat(rng, n, complex);
    let mut h = vec![C::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            h[i * n + j] = if i > j {
                m[i * n + j]
            } else if i == j {
                C::real(m[i * n + j].re)
            } else {
                m[j * n + i].conj()
            };
        }
    }
    h
}

/// Logical row-major SPD matrix: X^H X / n + I with X row-major random.
fn rowmajor_spd(rng: &mut Xs, n: usize, complex: bool) -> Vec<C> {
    let x = rand_mat(rng, n, complex);
    let mut b = vec![C::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = C::ZERO;
            for k in 0..n {
                s = s + x[k * n + i].conj() * x[k * n + j];
            }
            let mut v = s.scale(1.0 / n as f64);
            v = C::real(v.re);
            if i == j {
                v = v + C::ONE;
            }
            b[i * n + j] = v;
        }
    }
    b
}

/// Col-major copy of a logical row-major matrix: out[i + j*n] = flat[i*n + j].
fn to_colmajor(flat: &[C], n: usize) -> Vec<C> {
    let mut o = vec![C::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            o[i + j * n] = flat[i * n + j];
        }
    }
    o
}

/// In-place conjugate-transpose of a logical row-major square matrix.
fn conj_transpose_inplace(flat: &mut [C], n: usize) {
    for i in 0..n {
        flat[i * n + i] = flat[i * n + i].conj();
        for j in (i + 1)..n {
            let a = flat[i * n + j];
            let b = flat[j * n + i];
            flat[i * n + j] = b.conj();
            flat[j * n + i] = a.conj();
        }
    }
}

fn transpose_inplace(flat: &mut [C], n: usize) {
    for i in 0..n {
        for j in (i + 1)..n {
            flat.swap(i * n + j, j * n + i);
        }
    }
}

fn maxabsdiff(a: &[C], b: &[C]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x.abs() - y.abs()).abs()).fold(0.0f64, f64::max)
}

/// Logical row-major layout of V^H (`conj`: out[k*n+j] = conj(v[j + k*n]))
/// resp. V (out[k*n+j] = v[k + j*n]) from the col-major eigenvector matrix.
fn reindex(v: &[C], n: usize, conj: bool) -> Vec<C> {
    (0..n * n).map(|p| { let (k, j) = (p / n, p % n); let x = v[if conj { j + k * n } else { k + j * n }]; if conj { x.conj() } else { x } }).collect()
}

unsafe fn run_dtype<T: Ev>(g: &mut Gpu, name: &str) {
    let n = n2();
    let complex = T::COMPLEX;
    let tol = if T::SINGLE { 1e-4 } else { 1e-12 };
    let mut rng = Xs::new(6000 + if complex { 1 } else { 0 });
    let h = rowmajor_hermitian(&mut rng, n, complex);
    let s = rowmajor_spd(&mut rng, n, complex);
    let h = T::dec(&T::enc(&h));
    let s = T::dec(&T::enc(&s));
    let h_col = to_colmajor(&h, n);
    let s_col = to_colmajor(&s, n);
    let (w_np, v_np) = numpy_std("p6", &h_col, n, complex, true);
    let (wg_np, vg_np) = numpy_gen("p6", &h_col, &s_col, n, complex, 1, true);

    // standard: upload the row-major bytes as they are, uplo = UPPER
    let o = run::<T>(g, &Spec::new(Kind::Evd, true, true), n, &h, &[], &[], std::ptr::null_mut());
    let raw = o.a.clone();
    // row-major reading R[k][j] = raw[k*n+j] must equal V^H[k][j] = conj(V[j][k]) = conj(v_np[j + k*n])
    let vh_flat = reindex(&v_np, n, true);
    let v_flat = reindex(&v_np, n, false);
    let d_raw = maxabsdiff(&raw, &vh_flat);
    let d_notranspose = maxabsdiff(&raw, &v_flat);
    let mut restored = raw.clone();
    if complex {
        conj_transpose_inplace(&mut restored, n);
    } else {
        transpose_inplace(&mut restored, n);
    }
    let d_restored = maxabsdiff(&restored, &v_flat);
    // residual of the restored (row-major V) against the logical row-major H
    let v_col = to_colmajor(&restored, n);
    let c = check_std::<T>(n, &h_col, &o.w, &v_col, Some(&w_np));
    println!(
        "| {} n={n} syevd V U (row-major bytes) | status {} info {} | λerr {:.1e} | max‖|buf| − |V.{}ᵀ|‖ = {:.1e} | max‖|buf| − |V|‖ (no transpose) = {:.2} | max‖|conjᵀ(buf)| − |V|‖ = {:.1e} | restored residual {:.1e}, orth {:.1e} | {} |",
        T::NAME,
        o.status as u32,
        o.info,
        c.ev_err,
        if complex { "conj()" } else { "" },
        d_raw,
        d_notranspose,
        d_restored,
        c.residual,
        c.orth,
        ver(o.status as u32 == 0 && o.info == 0 && d_raw < tol && d_restored < tol)
    );

    // generalized itype 1: A and B row-major bytes, uplo = UPPER
    let o = run::<T>(g, &Spec::gen(Kind::Gvd, 1, true, true), n, &h, &s, &[], std::ptr::null_mut());
    let raw = o.a.clone();
    let vgh_flat = reindex(&vg_np, n, true);
    let vg_flat = reindex(&vg_np, n, false);
    let d_raw = maxabsdiff(&raw, &vgh_flat);
    let d_notranspose = maxabsdiff(&raw, &vg_flat);
    let mut restored = raw.clone();
    if complex {
        conj_transpose_inplace(&mut restored, n);
    } else {
        transpose_inplace(&mut restored, n);
    }
    let d_restored = maxabsdiff(&restored, &vg_flat);
    let v_col = to_colmajor(&restored, n);
    let cg = check_gen(n, &h_col, &s_col, 1, &o.w, &v_col, Some(&wg_np));
    println!(
        "| {} sygvd itype 1 V U (row-major bytes) | status {} info {} | λerr {:.1e} | max‖|buf| − |V.{}ᵀ|‖ = {:.1e} | max‖|buf| − |V|‖ (no transpose) = {:.2} | max‖|conjᵀ(buf)| − |V|‖ = {:.1e} | restored residual {:.1e}, ‖VᴴBV−I‖ {:.1e} | {} |",
        T::NAME,
        o.status as u32,
        o.info,
        cg.ev_err,
        if complex { "conj()" } else { "" },
        d_raw,
        d_notranspose,
        d_restored,
        cg.residual,
        cg.orth,
        ver(o.status as u32 == 0 && o.info == 0 && d_raw < tol && d_restored < tol)
    );
    let _ = name;
}

fn main() {
    let mut g = Gpu::new();
    unsafe {
        print_head("P6: row-major view claim (n=64; V = NumPy/SciPy eigenvectors, columns = eigenvectors; |·| compared elementwise in the row-major reading)");
        println!("| case | status info | λ vs NumPy | raw buffer read row-major | after in-place conj-transpose | checks | verdict |");
        println!("|---|---|---|---|---|---|---|");
        run_dtype::<F64>(&mut g, "f64");
        run_dtype::<C64>(&mut g, "c64");
        run_dtype::<F32>(&mut g, "f32");
        run_dtype::<C32>(&mut g, "c32");
    }
}
