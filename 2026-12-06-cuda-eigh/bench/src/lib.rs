//! Shared pieces of the phase-5 benchmark: the Hermitian fixtures, the
//! criterion runner (warm-up and sample count scaled to the call, so the
//! 1.5 s `eigh` cases do not run 100 samples), the marker log and the GPU
//! clock sampler. Adapted from the phase-7 harness of
//! `2026-12-03-cuda-linalg/bench`.

use std::io::Write;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use criterion::Criterion;
use num::Complex;
use rstsr::prelude::*;

/// xorshift64*: a deterministic fixture without a dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniform in `[-0.5, 0.5]`.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

/// `f32` has no `From<f64>`; the fixtures build both dtypes through this.
pub trait FromF64: Clone {
    fn of(v: f64) -> Self;
}

impl FromF64 for f32 {
    fn of(v: f64) -> Self {
        v as f32
    }
}

impl FromF64 for f64 {
    fn of(v: f64) -> Self {
        v
    }
}

/// A real symmetric matrix of order `n`, row-major: `S/8 + n*I` with `S`
/// symmetric and uniform in `[-0.5, 0.5]` (the SPD fixture of the phase-7
/// harness, used here as a well-conditioned symmetric matrix; the
/// eigensolver's cost does not depend on the spectrum).
pub fn sym_host<T: FromF64>(n: usize, seed: u64) -> Vec<T> {
    let mut rng = Rng::new(seed);
    let mut a = vec![T::of(0.0); n * n];
    for i in 0..n {
        for j in i..n {
            let v = if i == j { n as f64 } else { rng.uniform() / 8.0 };
            a[i * n + j] = T::of(v);
            a[j * n + i] = T::of(v);
        }
    }
    a
}

/// A Hermitian `c64` matrix of order `n`, row-major: the real part of
/// [`sym_host`], the imaginary part antisymmetric and uniform in
/// `[-var, var]`, the diagonal real.
pub fn herm_host(n: usize, seed: u64) -> Vec<Complex<f64>> {
    let re = sym_host::<f64>(n, seed);
    let mut rng = Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut a = vec![Complex::new(0.0, 0.0); n * n];
    for i in 0..n {
        for j in i..n {
            let (v, c) = if i == j {
                (re[i * n + j], 0.0)
            } else {
                let v = re[i * n + j];
                (v, rng.uniform() / 8.0)
            };
            a[i * n + j] = Complex::new(v, c);
            a[j * n + i] = Complex::new(v, -c);
        }
    }
    a
}

/// The generalized pair `(a, b)` of order `n`, row-major: a symmetric `a`
/// and an SPD `b`, from two seeds.
pub fn generalized_host<T: FromF64>(n: usize, seed_a: u64, seed_b: u64) -> (Vec<T>, Vec<T>) {
    (sym_host(n, seed_a), sym_host(n, seed_b))
}

pub fn unix_ms() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis()
}

fn log_path(key: &str) -> Option<std::path::PathBuf> {
    std::env::var(key).ok().map(std::path::PathBuf::from)
}

/// Note the start of benchmark `id` in the marker log (`BENCH_MARKERS`), so
/// the clock log can be attributed per benchmark.
pub fn marker(id: &str) {
    eprintln!("[{}] {id}", unix_ms());
    if let Some(path) = log_path("BENCH_MARKERS") {
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{},{}", unix_ms(), id);
        }
    }
}

/// Sample the GPU clock, power, temperature and utilization once a second
/// into the CSV named by `BENCH_CLOCKS` (nothing runs without the variable).
pub fn start_clock_sampler() {
    let Some(path) = log_path("BENCH_CLOCKS") else { return };
    std::thread::spawn(move || loop {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ])
            .output();
        if let Ok(out) = out {
            let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                let _ = writeln!(f, "{},{}", unix_ms(), line);
            }
        }
        std::thread::sleep(Duration::from_millis(1000));
    });
}

/// True when `cargo bench -- <filter>` names cases; the calibration calls
/// of the cases the filter drops are then skipped.
pub fn filtered_run() -> bool {
    let mut args = std::env::args().skip_while(|a| a != "--").skip(1);
    args.any(|a| !a.starts_with('-'))
}

/// Run one benchmark. A calibration call sizes the group: short calls get
/// the phase-7 protocol (100 samples, 20 warm-ups' worth of time), a call of
/// seconds the few samples its price allows — `eigh` at n = 4096 costs
/// 0.3–1.5 s on the GPU and ≈ 4 s on the CPU, so 100 samples would spend
/// minutes per case. The median is read from `estimates.json` afterwards;
/// `routine` returns the timed part only.
pub fn run(c: &mut Criterion, id: &str, mut routine: impl FnMut() -> Duration) {
    let per_call = if filtered_run() {
        Duration::from_millis(10)
    } else {
        routine().max(Duration::from_micros(50))
    };
    let samples = if per_call < Duration::from_millis(5) {
        100
    } else if per_call < Duration::from_millis(50) {
        30
    } else if per_call < Duration::from_millis(500) {
        15
    } else {
        10
    };
    let warm_up = (per_call * 20 + Duration::from_millis(60)).min(Duration::from_secs(4));
    let measurement = (per_call * 40 + Duration::from_millis(120)).min(Duration::from_secs(20));
    let mut group = c.benchmark_group(id);
    group.sample_size(samples);
    group.warm_up_time(warm_up);
    group.measurement_time(measurement);
    marker(id);
    group.bench_function("call", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                total += routine();
            }
            total
        })
    });
    group.finish();
}
