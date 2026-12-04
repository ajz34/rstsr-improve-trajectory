//! Shared helpers for the cusolver probes (P1/P4/P8).

use cudarc::cublas::sys as cb;
use cudarc::cusolver::sys as cs;
use cudarc::driver::sys as cu;
use std::time::Instant;

pub struct Gpu {
    pub ctx: cu::CUcontext,
    pub stream: cu::CUstream,
    pub blas: cb::cublasHandle_t,
    pub solver: cs::cusolverDnHandle_t,
}

impl Gpu {
    pub fn new() -> Gpu {
        unsafe {
            chk_cu(cu::cuInit(0));
            let mut dev: cu::CUdevice = 0 as cu::CUdevice;
            chk_cu(cu::cuDeviceGet(&mut dev, 0));
            let mut ctx: cu::CUcontext = std::ptr::null_mut();
            chk_cu(cu::cuDevicePrimaryCtxRetain(&mut ctx, dev));
            chk_cu(cu::cuCtxSetCurrent(ctx));
            let mut stream: cu::CUstream = std::ptr::null_mut();
            chk_cu(cu::cuStreamCreate(&mut stream, 0));
            let mut blas: cb::cublasHandle_t = std::ptr::null_mut();
            chk_cb(cb::cublasCreate_v2(&mut blas));
            chk_cb(cb::cublasSetStream_v2(blas, stream as _));
            let mut solver: cs::cusolverDnHandle_t = std::ptr::null_mut();
            chk_cs(cs::cusolverDnCreate(&mut solver));
            chk_cs(cs::cusolverDnSetStream(solver, stream as _));
            Gpu { ctx, stream, blas, solver }
        }
    }

    pub fn alloc<T>(&self, n: usize) -> cu::CUdeviceptr {
        unsafe {
            let mut p: cu::CUdeviceptr = 0;
            chk_cu(cu::cuMemAlloc_v2(&mut p, n * std::mem::size_of::<T>()));
            p
        }
    }

    pub fn htod_f64(&self, dev: cu::CUdeviceptr, src: &[f64]) {
        unsafe {
            chk_cu(cu::cuMemcpyHtoD_v2(dev as _, src.as_ptr() as _, src.len() * 8));
        }
    }

    pub fn htod_f32(&self, dev: cu::CUdeviceptr, src: &[f32]) {
        unsafe {
            chk_cu(cu::cuMemcpyHtoD_v2(dev as _, src.as_ptr() as _, src.len() * 4));
        }
    }

    pub fn htod_i64(&self, dev: cu::CUdeviceptr, src: &[i64]) {
        unsafe {
            chk_cu(cu::cuMemcpyHtoD_v2(dev as _, src.as_ptr() as _, src.len() * 8));
        }
    }

    pub fn dtoh_f64(&self, dev: cu::CUdeviceptr, len: usize) -> Vec<f64> {
        unsafe {
            let mut v = vec![0.0f64; len];
            chk_cu(cu::cuMemcpyDtoH_v2(v.as_mut_ptr() as _, dev as _, len * 8));
            v
        }
    }

    pub fn dtoh_f32(&self, dev: cu::CUdeviceptr, len: usize) -> Vec<f32> {
        unsafe {
            let mut v = vec![0.0f32; len];
            chk_cu(cu::cuMemcpyDtoH_v2(v.as_mut_ptr() as _, dev as _, len * 4));
            v
        }
    }

    pub fn dtoh_i32(&self, dev: cu::CUdeviceptr, len: usize) -> Vec<i32> {
        unsafe {
            let mut v = vec![0i32; len];
            chk_cu(cu::cuMemcpyDtoH_v2(v.as_mut_ptr() as _, dev as _, len * 4));
            v
        }
    }

    pub fn sync(&self) {
        unsafe { chk_cu(cu::cuStreamSynchronize(self.stream)) }
    }
}

pub fn chk_cu(r: cu::CUresult) {
    if r as u32 != 0 {
        panic!("CUDA driver error: {:?}", r);
    }
}

pub fn chk_cb(r: cb::cublasStatus_t) {
    if r as u32 != 0 {
        panic!("cuBLAS error: {:?}", r);
    }
}

pub fn chk_cs(r: cs::cusolverStatus_t) {
    if r as u32 != 0 {
        panic!("cuSOLVER error: {:?}", r);
    }
}

/// Device pointer cast (CUdeviceptr is c_ulonglong).
pub fn ptr<T>(dev: cu::CUdeviceptr) -> *mut T {
    dev as usize as *mut T
}

/// Minimum-of-reps wall time in ms, host-synced around the closure.
pub fn timed<F: FnMut()>(g: &Gpu, warm: usize, reps: usize, mut f: F) -> f64 {
    for _ in 0..warm {
        f();
    }
    g.sync();
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        g.sync();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if ms < best {
            best = ms;
        }
    }
    best
}

/// Deterministic xorshift64* RNG producing f64 in [-1, 1).
pub struct Xs(u64);

impl Xs {
    pub fn new(seed: u64) -> Xs {
        Xs(seed | 1)
    }

    pub fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545F4914F6CDD1D);
        ((v >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Row-major A = R R^T / n + shift * I (symmetric: same bytes as column-major).
pub fn gram(r: &[f64], n: usize, shift: f64) -> Vec<f64> {
    let mut a = vec![0.0f64; n * n];
    for i in 0..n {
        a[i * n + i] = shift;
    }
    let bs = 64;
    for ib in (0..n).step_by(bs) {
        let ie = (ib + bs).min(n);
        for jb in (0..n).step_by(bs) {
            let je = (jb + bs).min(n);
            for kb in (0..n).step_by(bs) {
                let ke = (kb + bs).min(n);
                for i in ib..ie {
                    for j in jb..je {
                        let mut s = 0.0f64;
                        for k in kb..ke {
                            s += r[i * n + k] * r[j * n + k];
                        }
                        a[i * n + j] += s / n as f64;
                    }
                }
            }
        }
    }
    a
}

/// Frobenius norm of (a - b) restricted to the upper triangle (i <= j), row or col-major alike.
pub fn upper_diff_norm(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut s = 0.0f64;
    for j in 0..n {
        for i in 0..=j {
            let d = a[i + j * n] - b[i + j * n];
            s += d * d;
        }
    }
    s.sqrt()
}

pub fn upper_norm(a: &[f64], n: usize) -> f64 {
    let mut s = 0.0f64;
    for j in 0..n {
        for i in 0..=j {
            s += a[i + j * n] * a[i + j * n];
        }
    }
    s.sqrt()
}

/// Exact bit equality over the upper triangle.
pub fn upper_bit_eq(a: &[f64], b: &[f64], n: usize) -> bool {
    for j in 0..n {
        for i in 0..=j {
            if a[i + j * n].to_bits() != b[i + j * n].to_bits() {
                return false;
            }
        }
    }
    true
}

pub fn print_head(title: &str) {
    println!("\n== {title} ==");
    println!("| item | result |");
    println!("|---|---|");
}
