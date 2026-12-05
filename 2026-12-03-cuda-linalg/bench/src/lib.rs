//! Shared pieces of the phase-7 benchmark: the SPD fixture, the criterion
//! runner (about 20 warm-ups, 100 timed calls, the median read from
//! `estimates.json` afterwards), the marker log and the GPU clock sampler.

use std::io::Write;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use criterion::Criterion;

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

/// `f32` has no `From<f64>`; the fixture builds both dtypes through this.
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

/// A symmetric positive definite matrix of order `n`, row-major:
/// `S/8 + n*I` with `S` symmetric and uniform in `[-0.5, 0.5]`; the
/// eigenvalues lie in `[15n/16, 17n/16]` (well conditioned, off-diagonals of
/// order 0.1, nothing subnormal). The second element is a right-hand side of
/// ones with 64 columns.
pub fn spd_host<T: FromF64>(n: usize, seed: u64) -> (Vec<T>, Vec<T>) {
    let mut rng = Rng::new(seed);
    let mut a = vec![T::of(0.0); n * n];
    for i in 0..n {
        for j in i..n {
            let v = if i == j { n as f64 } else { rng.uniform() / 8.0 };
            a[i * n + j] = T::of(v);
            a[j * n + i] = T::of(v);
        }
    }
    (a, vec![T::of(1.0); n * 64])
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

/// Run one benchmark. A calibration call sizes the group so that the warm-up
/// holds about 20 calls; criterion then takes 100 samples of at least one call
/// each (one call per sample once a call lasts about 1.3 ms or longer), so
/// never fewer than 100 timed calls. The median is read from `estimates.json`
/// afterwards; `routine` returns the timed part only.
pub fn run(c: &mut Criterion, id: &str, mut routine: impl FnMut() -> Duration) {
    let per_call = if filtered_run() {
        Duration::from_millis(10)
    } else {
        routine().max(Duration::from_micros(50))
    };
    let mut group = c.benchmark_group(id);
    group.sample_size(100);
    group.warm_up_time(per_call * 20 + Duration::from_millis(60));
    group.measurement_time(per_call * 40 + Duration::from_millis(120));
    // criterion calls the closure once per sample; the marker is written once
    let marked = std::cell::Cell::new(false);
    group.bench_function("run", |b| {
        if !marked.replace(true) {
            marker(id);
        }
        b.iter_custom(|iters| (0..iters).map(|_| routine()).sum())
    });
    group.finish();
}
