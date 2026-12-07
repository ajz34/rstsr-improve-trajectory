//! The quick A/B of the 2026-12-07 tier retrofit: the entry paths that reach
//! the seam and the `potrf`/`trsm`/`syevd` tiers, one median per case, fixed
//! order and fixed reps. It is deliberately not the criterion harness of
//! `benches/linalg.rs`: it exists to answer "did the retrofit move the
//! numbers" in one short run per tree, not to publish medians.
//!
//! `cargo run --release --bin quick` on the tree to measure.

use std::time::{Duration, Instant};

use linalg_bench::spd_host;
use rstsr::prelude::*;

/// Sustained device work so the GPU clocks leave idle before the cases.
fn warm_clocks(dev: &rt::cuda::DeviceCuda, ms: u64) {
    let cpu = DeviceCpuSerial::default();
    let a = rt::asarray((vec![0.5f64; 1 << 20], &cpu)).to_device(dev);
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(ms) {
        let mut y = rt::sin(&a);
        for _ in 0..8 {
            y = rt::sin(&y);
        }
        dev.synchronize();
    }
}

/// The SM clock of the run, for the record.
fn clock_mhz() -> String {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=clocks.sm", "--format=csv,noheader,nounits"])
        .output();
    match out {
        Ok(out) => String::from_utf8_lossy(&out.stdout).trim().to_string(),
        Err(_) => "?".to_string(),
    }
}

/// One case: 5 warm-up calls, then `reps` timed calls; the caller times its
/// own call (`Instant` around it, device synchronized inside), as the
/// criterion cases do.
fn case(name: &str, reps: usize, mut f: impl FnMut() -> Duration) {
    for _ in 0..5 {
        f();
    }
    let mut xs: Vec<f64> = (0..reps).map(|_| f().as_secs_f64() * 1e6).collect();
    xs.sort_by(f64::total_cmp);
    let med = xs[xs.len() / 2];
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    println!(
        "{name:44} median {med:9.1} us   min {:9.1}   mean {mean:9.1}   n = {reps}",
        xs[0]
    );
}

fn main() {
    let dev = rt::cuda::DeviceCuda::default();
    let n = 256usize;
    let (a_host, _) = spd_host::<f64>(n, 3);
    let a = rt::asarray((a_host, [n, n].c(), &dev));
    let (b_host, _) = spd_host::<f64>(n, 4);
    let b = rt::asarray((b_host, [n, n].c(), &dev));
    let rhs = rt::asarray((vec![1.0f64; n * 32], [n, 32].c(), &dev));
    // the large case: the wave-1 cholesky order where the call is ms-scale
    let big = 1024usize;
    let (big_host, _) = spd_host::<f64>(big, 5);
    let a_big = rt::asarray((big_host, [big, big].c(), &dev));
    let rt::linalg::ChoFactorResult { c: l, uplo } = rt::linalg::cho_factor(a.view());

    let sync = || dev.synchronize();
    println!("GPU clock before: {} MHz", clock_mhz());
    warm_clocks(&dev, 1500);

    case("cho_factor/in_place/n256", 200, || {
        let mut w = a.clone();
        let t0 = Instant::now();
        let _ = rt::linalg::cho_factor(w.view_mut());
        sync();
        t0.elapsed()
    });
    case("cholesky/in_place/n256", 200, || {
        let mut w = a.clone();
        let t0 = Instant::now();
        let _ = rt::linalg::cholesky(w.view_mut());
        sync();
        t0.elapsed()
    });
    case("cholesky/read_only/n256", 200, || {
        let t0 = Instant::now();
        let _ = rt::linalg::cholesky(a.view());
        sync();
        t0.elapsed()
    });
    case("cholesky/off_order/n256", 200, || {
        let t0 = Instant::now();
        let _ = rt::linalg::cholesky(a.view().t());
        sync();
        t0.elapsed()
    });
    case("cholesky/in_place/n1024", 40, || {
        let mut w = a_big.clone();
        let t0 = Instant::now();
        let _ = rt::linalg::cholesky(w.view_mut());
        sync();
        t0.elapsed()
    });
    case("solve_triangular/in_place/n256/rhs32", 200, || {
        let mut w = rhs.clone();
        let t0 = Instant::now();
        let _ = rt::linalg::solve_triangular((l.view(), w.view_mut(), uplo));
        sync();
        t0.elapsed()
    });
    case("solve_triangular/read_only/n256/rhs32", 200, || {
        let t0 = Instant::now();
        let _ = rt::linalg::solve_triangular((l.view(), rhs.view(), uplo));
        sync();
        t0.elapsed()
    });
    case("eigh/read_only/n256", 30, || {
        let t0 = Instant::now();
        let _ = rt::linalg::eigh(a.view());
        sync();
        t0.elapsed()
    });
    case("eigvalsh/read_only/n256", 30, || {
        let t0 = Instant::now();
        let _ = rt::linalg::eigvalsh(a.view());
        sync();
        t0.elapsed()
    });
    case("eigh/generalized/n256", 20, || {
        let t0 = Instant::now();
        let _ = rt::linalg::eigh((a.view(), b.view()));
        sync();
        t0.elapsed()
    });

    println!("GPU clock after: {} MHz", clock_mhz());
}
