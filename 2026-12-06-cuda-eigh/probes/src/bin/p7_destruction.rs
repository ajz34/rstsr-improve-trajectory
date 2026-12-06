//! P7 — destruction: which input buffers the routines overwrite. Pattern
//! checks against the original content, per triangle for `A`.

use cudarc::cusolver::sys as cs;
use eigh_probe::*;

/// (unchanged, changed, NaN/Inf) counts, optionally restricted to a triangle of the col-major view.
fn count(out: &[C], pre: &[C], n: usize, tri: Option<bool>) -> (usize, usize, usize) {
    let mut same = 0;
    let mut changed = 0;
    let mut bad = 0;
    for j in 0..n {
        for i in 0..n {
            if let Some(lower) = tri {
                if lower != (i >= j) {
                    continue;
                }
            }
            let o = out[i + j * n];
            let p = pre[i + j * n];
            if o.re.is_nan() || o.im.is_nan() || o.re.is_infinite() || o.im.is_infinite() {
                bad += 1;
            } else if o.re.to_bits() == p.re.to_bits() && o.im.to_bits() == p.im.to_bits() {
                same += 1;
            } else {
                changed += 1;
            }
        }
    }
    (same, changed, bad)
}

fn fmt(c: (usize, usize, usize)) -> String {
    let (s, ch, b) = c;
    let tot = s + ch + b;
    if ch + b == 0 {
        "unchanged".into()
    } else if s == 0 {
        if b == 0 {
            format!("all {tot} overwritten")
        } else {
            format!("all {tot} overwritten ({b} NaN/Inf)")
        }
    } else {
        format!("{ch}/{tot} changed")
    }
}

unsafe fn rows<T: Ev>(g: &mut Gpu, n: usize, jinfo: cs::syevjInfo_t) {
    let complex = T::COMPLEX;
    let (a0, b0) = rand_pair(&mut Xs::new(7000 + n as u64), n, complex);
    let a = T::dec(&T::enc(&a0));
    let b = T::dec(&T::enc(&b0));
    // recognizable garbage in the triangle that the routine must not read
    let mut a = a;
    for j in 0..n {
        for i in 0..j {
            let k = (i + j * n) as f64;
            a[i + j * n] = C::new(1e4 + k, if complex { -7e3 - k } else { 0.0 });
        }
    }
    let specs = [
        Spec::new(Kind::Evd, true, false),
        Spec::new(Kind::Evd, false, false),
        Spec::new(Kind::Evj, true, false),
        Spec::new(Kind::Evj, false, false),
        Spec::new(Kind::Evd, true, true),
        Spec::new(Kind::Evd, false, true),
        Spec::gen(Kind::Gvd, 1, true, false),
        Spec::gen(Kind::Gvd, 1, false, false),
        Spec::gen(Kind::Gvj, 1, true, false),
        Spec::gen(Kind::Gvj, 1, false, false),
    ];
    for s in specs {
        let gen = s.kind.is_general();
        let o = run::<T>(g, &s, n, &a, if gen { &b } else { &[] }, &[], if s.kind.is_jacobi() { jinfo } else { std::ptr::null_mut() });
        let lower = !s.upper;
        let a_ref = count(&o.a, &a, n, Some(lower));
        let a_opp = count(&o.a, &a, n, Some(!lower));
        let btxt = if gen { format!("B: {}", fmt(count(&o.b, &b, n, None))) } else { "—".into() };
        println!(
            "| {} {} | {} | A {}: {} | A opposite triangle: {} | {btxt} |",
            T::NAME,
            s.tag(),
            ver(o.status as u32 == 0 && o.info == 0),
            if lower { "lower (read)" } else { "upper (read)" },
            fmt(a_ref),
            fmt(a_opp)
        );
    }
}

fn main() {
    let mut g = Gpu::new();
    unsafe {
        let mut jinfo: cs::syevjInfo_t = std::ptr::null_mut();
        cs::cusolverDnCreateSyevjInfo(&mut jinfo);
        print_head("P7: destruction (n=64; random Hermitian A, SPD B; the UPLO-opposite triangle of A pre-filled with 1e4+k − i·(7e3+k); `read` = the triangle the routine was told to read)");
        println!("| case | status/info ok | A read triangle | A opposite triangle | B |");
        println!("|---|---|---|---|---|");
        rows::<F64>(&mut g, 64, jinfo);
        rows::<C64>(&mut g, 64, jinfo);
        cs::cusolverDnDestroySyevjInfo(jinfo);
    }
}
