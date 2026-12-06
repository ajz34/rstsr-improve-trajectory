//! Shared helpers for the 2026-12-06-cuda-eigh probes (P1..P7): raw cuSOLVER
//! calls through cudarc 0.19.10, device buffers, host-side checks in f64 /
//! complex, a minimal `.npy` reader/writer and the NumPy reference bridge.

#![allow(dead_code)]

use cudarc::cusolver::sys as cs;
use cudarc::driver::sys as cu;
use std::time::Instant;

pub const PROBE_DIR: &str = env!("CARGO_MANIFEST_DIR");
pub const MANIFEST_DIR: &str = "/scratch/rstsr_pack/rstsr/rstsr-test-manifest/resources";

// ---------------------------------------------------------------- status

pub fn cu_ok(r: cu::CUresult) {
    if r as u32 != 0 {
        panic!("CUDA driver error {:?}", r);
    }
}

pub fn cs_name(r: cs::cusolverStatus_t) -> String {
    format!("{:?} ({})", r, r as u32)
}

pub fn cs_ok(r: cs::cusolverStatus_t) {
    if r as u32 != 0 {
        panic!("cuSOLVER error {:?}", r);
    }
}

// ---------------------------------------------------------------- device

pub struct Gpu {
    _ctx: cu::CUcontext,
    pub stream: cu::CUstream,
    pub solver: cs::cusolverDnHandle_t,
    ws: Option<(cu::CUdeviceptr, usize)>,
}

impl Gpu {
    pub fn new() -> Gpu {
        unsafe {
            cu_ok(cu::cuInit(0));
            let mut dev: cu::CUdevice = 0;
            cu_ok(cu::cuDeviceGet(&mut dev, 0));
            let mut ctx: cu::CUcontext = std::ptr::null_mut();
            cu_ok(cu::cuDevicePrimaryCtxRetain(&mut ctx, dev));
            cu_ok(cu::cuCtxSetCurrent(ctx));
            let mut stream: cu::CUstream = std::ptr::null_mut();
            cu_ok(cu::cuStreamCreate(&mut stream, 0));
            let mut solver: cs::cusolverDnHandle_t = std::ptr::null_mut();
            cs_ok(cs::cusolverDnCreate(&mut solver));
            cs_ok(cs::cusolverDnSetStream(solver, stream as _));
            Gpu { _ctx: ctx, stream, solver, ws: None }
        }
    }

    pub fn alloc(&self, bytes: usize) -> cu::CUdeviceptr {
        let bytes = bytes.max(16);
        unsafe {
            let mut p: cu::CUdeviceptr = 0;
            cu_ok(cu::cuMemAlloc_v2(&mut p, bytes));
            p
        }
    }

    pub fn free(&self, p: cu::CUdeviceptr) {
        unsafe { cu_ok(cu::cuMemFree_v2(p)) }
    }

    pub fn upload(&self, p: cu::CUdeviceptr, bytes: &[u8]) {
        if !bytes.is_empty() {
            unsafe { cu_ok(cu::cuMemcpyHtoD_v2(p as _, bytes.as_ptr() as _, bytes.len())) }
        }
    }

    pub fn download(&self, p: cu::CUdeviceptr, bytes: usize) -> Vec<u8> {
        let mut v = vec![0u8; bytes];
        unsafe { cu_ok(cu::cuMemcpyDtoH_v2(v.as_mut_ptr() as _, p as _, bytes)) }
        v
    }

    pub fn sync(&self) {
        unsafe { cu_ok(cu::cuStreamSynchronize(self.stream)) }
    }

    /// Workspace of at least `bytes`, grown on demand (never shrunk).
    pub fn workspace(&mut self, bytes: usize) -> cu::CUdeviceptr {
        if let Some((p, n)) = self.ws {
            if n >= bytes {
                return p;
            }
            self.free(p);
        }
        let n = (bytes * 5 / 4).max(1 << 20);
        let p = self.alloc(n);
        self.ws = Some((p, n));
        p
    }

    /// Path of the loaded cuSOLVER library (from /proc/self/maps), if any.
    pub fn loaded_cusolver() -> Option<String> {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        maps.lines().find(|l| l.contains("libcusolver.so")).map(|l| {
            l.rsplit(' ').next().unwrap_or("").to_string()
        })
    }
}

// ---------------------------------------------------------------- host complex

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct C {
    pub re: f64,
    pub im: f64,
}

impl C {
    pub const ZERO: C = C { re: 0.0, im: 0.0 };
    pub const ONE: C = C { re: 1.0, im: 0.0 };

    pub fn new(re: f64, im: f64) -> C {
        C { re, im }
    }

    pub fn real(re: f64) -> C {
        C { re, im: 0.0 }
    }

    pub fn conj(self) -> C {
        C { re: self.re, im: -self.im }
    }

    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    pub fn scale(self, s: f64) -> C {
        C { re: self.re * s, im: self.im * s }
    }
}

impl std::ops::Add for C {
    type Output = C;
    fn add(self, o: C) -> C {
        C { re: self.re + o.re, im: self.im + o.im }
    }
}

impl std::ops::Sub for C {
    type Output = C;
    fn sub(self, o: C) -> C {
        C { re: self.re - o.re, im: self.im - o.im }
    }
}

impl std::ops::Mul for C {
    type Output = C;
    fn mul(self, o: C) -> C {
        C { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }
}

// ---------------------------------------------------------------- dtype abstraction

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Evd,
    Evj,
    Gvd,
    Gvj,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Evd => "syevd",
            Kind::Evj => "syevj",
            Kind::Gvd => "sygvd",
            Kind::Gvj => "sygvj",
        }
    }

    pub fn is_general(self) -> bool {
        matches!(self, Kind::Gvd | Kind::Gvj)
    }

    pub fn is_jacobi(self) -> bool {
        matches!(self, Kind::Evj | Kind::Gvj)
    }
}

/// Which library routine set; `W` is always real.
pub trait Ev: Copy + 'static {
    const NAME: &'static str;
    const COMPLEX: bool;
    const SINGLE: bool;
    const ESIZE: usize;
    fn enc(a: &[C]) -> Vec<u8>;
    fn dec(bytes: &[u8]) -> Vec<C>;
    fn enc_w(w: &[f64]) -> Vec<u8>;
    fn dec_w(bytes: &[u8]) -> Vec<f64>;
    /// Workspace query; `b`, `ldb`, `itype` only used by the generalized kinds.
    unsafe fn qs(
        kind: Kind,
        h: cs::cusolverDnHandle_t,
        itype: cs::cusolverEigType_t,
        jobz: cs::cusolverEigMode_t,
        uplo: cs::cublasFillMode_t,
        n: i32,
        a: *mut std::ffi::c_void,
        lda: i32,
        b: *mut std::ffi::c_void,
        ldb: i32,
        w: *mut std::ffi::c_void,
        lwork: *mut i32,
        params: cs::syevjInfo_t,
    ) -> cs::cusolverStatus_t;
    /// The call itself.
    unsafe fn call(
        kind: Kind,
        h: cs::cusolverDnHandle_t,
        itype: cs::cusolverEigType_t,
        jobz: cs::cusolverEigMode_t,
        uplo: cs::cublasFillMode_t,
        n: i32,
        a: *mut std::ffi::c_void,
        lda: i32,
        b: *mut std::ffi::c_void,
        ldb: i32,
        w: *mut std::ffi::c_void,
        work: *mut std::ffi::c_void,
        lwork: i32,
        info: *mut i32,
        params: cs::syevjInfo_t,
    ) -> cs::cusolverStatus_t;
}

macro_rules! impl_ev_real {
    ($t:ty, $marker:ty, $name:literal, $st:ty, $w:ty,
     $evd:ident, $evdqs:ident, $evj:ident, $evjqs:ident, $gvd:ident, $gvdqs:ident, $gvj:ident, $gvjqs:ident) => {
        impl Ev for $marker {
            const NAME: &'static str = $name;
            const COMPLEX: bool = false;
            const SINGLE: bool = std::mem::size_of::<$st>() == 4;
            const ESIZE: usize = std::mem::size_of::<$st>();
            fn enc(a: &[C]) -> Vec<u8> {
                assert!(a.iter().all(|x| x.im == 0.0), "imaginary part in real dtype");
                let v: Vec<$st> = a.iter().map(|x| x.re as $st).collect();
                to_bytes(&v)
            }
            fn dec(bytes: &[u8]) -> Vec<C> {
                bytes.chunks_exact(Self::ESIZE).map(|c| C::real(<$st>::from_le_bytes(c.try_into().unwrap()) as f64)).collect()
            }
            fn enc_w(w: &[f64]) -> Vec<u8> {
                let v: Vec<$w> = w.iter().map(|x| *x as $w).collect();
                to_bytes(&v)
            }
            fn dec_w(bytes: &[u8]) -> Vec<f64> {
                bytes.chunks_exact(Self::ESIZE).map(|c| <$w>::from_le_bytes(c.try_into().unwrap()) as f64).collect()
            }
            unsafe fn qs(kind: Kind, h: cs::cusolverDnHandle_t, itype: cs::cusolverEigType_t, jobz: cs::cusolverEigMode_t,
                uplo: cs::cublasFillMode_t, n: i32, a: *mut std::ffi::c_void, lda: i32, b: *mut std::ffi::c_void, ldb: i32,
                w: *mut std::ffi::c_void, lwork: *mut i32, params: cs::syevjInfo_t) -> cs::cusolverStatus_t {
                let (a, b, w) = (a as *const $st, b as *const $st, w as *const $w);
                match kind {
                    Kind::Evd => cs::$evdqs(h, jobz, uplo, n, a, lda, w, lwork),
                    Kind::Evj => cs::$evjqs(h, jobz, uplo, n, a, lda, w, lwork, params),
                    Kind::Gvd => cs::$gvdqs(h, itype, jobz, uplo, n, a, lda, b, ldb, w, lwork),
                    Kind::Gvj => cs::$gvjqs(h, itype, jobz, uplo, n, a, lda, b, ldb, w, lwork, params),
                }
            }
            unsafe fn call(kind: Kind, h: cs::cusolverDnHandle_t, itype: cs::cusolverEigType_t, jobz: cs::cusolverEigMode_t,
                uplo: cs::cublasFillMode_t, n: i32, a: *mut std::ffi::c_void, lda: i32, b: *mut std::ffi::c_void, ldb: i32,
                w: *mut std::ffi::c_void, work: *mut std::ffi::c_void, lwork: i32, info: *mut i32, params: cs::syevjInfo_t) -> cs::cusolverStatus_t {
                let (a, b, w, work) = (a as *mut $st, b as *mut $st, w as *mut $w, work as *mut $st);
                match kind {
                    Kind::Evd => cs::$evd(h, jobz, uplo, n, a, lda, w, work, lwork, info),
                    Kind::Evj => cs::$evj(h, jobz, uplo, n, a, lda, w, work, lwork, info, params),
                    Kind::Gvd => cs::$gvd(h, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, info),
                    Kind::Gvj => cs::$gvj(h, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, info, params),
                }
            }
        }
    };
}

impl_ev_real!(f32, F32, "f32", f32, f32,
    cusolverDnSsyevd, cusolverDnSsyevd_bufferSize, cusolverDnSsyevj, cusolverDnSsyevj_bufferSize,
    cusolverDnSsygvd, cusolverDnSsygvd_bufferSize, cusolverDnSsygvj, cusolverDnSsygvj_bufferSize);
impl_ev_real!(f64, F64, "f64", f64, f64,
    cusolverDnDsyevd, cusolverDnDsyevd_bufferSize, cusolverDnDsyevj, cusolverDnDsyevj_bufferSize,
    cusolverDnDsygvd, cusolverDnDsygvd_bufferSize, cusolverDnDsygvj, cusolverDnDsygvj_bufferSize);

macro_rules! impl_ev_cplx {
    ($marker:ty, $name:literal, $st:path, $w:ty,
     $evd:ident, $evdqs:ident, $evj:ident, $evjqs:ident, $gvd:ident, $gvdqs:ident, $gvj:ident, $gvjqs:ident) => {
        impl Ev for $marker {
            const NAME: &'static str = $name;
            const COMPLEX: bool = true;
            const SINGLE: bool = std::mem::size_of::<$st>() == 8;
            const ESIZE: usize = std::mem::size_of::<$st>();
            fn enc(a: &[C]) -> Vec<u8> {
                type Z = $st;
                let v: Vec<Z> = a.iter().map(|x| Z { x: x.re as _, y: x.im as _ }).collect();
                to_bytes(&v)
            }
            fn dec(bytes: &[u8]) -> Vec<C> {
                type Z = $st;
                let h = std::mem::size_of::<$w>();
                bytes.chunks_exact(Self::ESIZE).map(|c| {
                    let z = Z {
                        x: <$w>::from_le_bytes(c[..h].try_into().unwrap()),
                        y: <$w>::from_le_bytes(c[h..2 * h].try_into().unwrap()),
                    };
                    C::new(z.x as f64, z.y as f64)
                }).collect()
            }
            fn enc_w(w: &[f64]) -> Vec<u8> {
                let v: Vec<$w> = w.iter().map(|x| *x as $w).collect();
                to_bytes(&v)
            }
            fn dec_w(bytes: &[u8]) -> Vec<f64> {
                bytes.chunks_exact(std::mem::size_of::<$w>()).map(|c| <$w>::from_le_bytes(c.try_into().unwrap()) as f64).collect()
            }
            unsafe fn qs(kind: Kind, h: cs::cusolverDnHandle_t, itype: cs::cusolverEigType_t, jobz: cs::cusolverEigMode_t,
                uplo: cs::cublasFillMode_t, n: i32, a: *mut std::ffi::c_void, lda: i32, b: *mut std::ffi::c_void, ldb: i32,
                w: *mut std::ffi::c_void, lwork: *mut i32, params: cs::syevjInfo_t) -> cs::cusolverStatus_t {
                let (a, b, w) = (a as *const $st, b as *const $st, w as *const $w);
                match kind {
                    Kind::Evd => cs::$evdqs(h, jobz, uplo, n, a, lda, w, lwork),
                    Kind::Evj => cs::$evjqs(h, jobz, uplo, n, a, lda, w, lwork, params),
                    Kind::Gvd => cs::$gvdqs(h, itype, jobz, uplo, n, a, lda, b, ldb, w, lwork),
                    Kind::Gvj => cs::$gvjqs(h, itype, jobz, uplo, n, a, lda, b, ldb, w, lwork, params),
                }
            }
            unsafe fn call(kind: Kind, h: cs::cusolverDnHandle_t, itype: cs::cusolverEigType_t, jobz: cs::cusolverEigMode_t,
                uplo: cs::cublasFillMode_t, n: i32, a: *mut std::ffi::c_void, lda: i32, b: *mut std::ffi::c_void, ldb: i32,
                w: *mut std::ffi::c_void, work: *mut std::ffi::c_void, lwork: i32, info: *mut i32, params: cs::syevjInfo_t) -> cs::cusolverStatus_t {
                let (a, b, w, work) = (a as *mut $st, b as *mut $st, w as *mut $w, work as *mut $st);
                match kind {
                    Kind::Evd => cs::$evd(h, jobz, uplo, n, a, lda, w, work, lwork, info),
                    Kind::Evj => cs::$evj(h, jobz, uplo, n, a, lda, w, work, lwork, info, params),
                    Kind::Gvd => cs::$gvd(h, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, info),
                    Kind::Gvj => cs::$gvj(h, itype, jobz, uplo, n, a, lda, b, ldb, w, work, lwork, info, params),
                }
            }
        }
    };
}

#[derive(Clone, Copy)]
pub struct F32;
#[derive(Clone, Copy)]
pub struct F64;
#[derive(Clone, Copy)]
pub struct C32;
#[derive(Clone, Copy)]
pub struct C64;

impl_ev_cplx!(C32, "c32", cs::float2, f32,
    cusolverDnCheevd, cusolverDnCheevd_bufferSize, cusolverDnCheevj, cusolverDnCheevj_bufferSize,
    cusolverDnChegvd, cusolverDnChegvd_bufferSize, cusolverDnChegvj, cusolverDnChegvj_bufferSize);
impl_ev_cplx!(C64, "c64", cs::double2, f64,
    cusolverDnZheevd, cusolverDnZheevd_bufferSize, cusolverDnZheevj, cusolverDnZheevj_bufferSize,
    cusolverDnZhegvd, cusolverDnZhegvd_bufferSize, cusolverDnZhegvj, cusolverDnZhegvj_bufferSize);

fn to_bytes<T>(v: &[T]) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * std::mem::size_of::<T>()) }.to_vec()
}

// ---------------------------------------------------------------- one library call

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub kind: Kind,
    /// 1..=3; ignored by the standard kinds.
    pub itype: i32,
    /// true = vectors (CUSOLVER_EIG_MODE_VECTOR).
    pub vectors: bool,
    /// true = CUBLAS_FILL_MODE_UPPER.
    pub upper: bool,
}

impl Spec {
    pub fn new(kind: Kind, vectors: bool, upper: bool) -> Spec {
        Spec { kind, itype: 1, vectors, upper }
    }

    pub fn gen(kind: Kind, itype: i32, vectors: bool, upper: bool) -> Spec {
        Spec { kind, itype, vectors, upper }
    }

    pub fn jobz(&self) -> cs::cusolverEigMode_t {
        if self.vectors {
            cs::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR
        } else {
            cs::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR
        }
    }

    pub fn uplo(&self) -> cs::cublasFillMode_t {
        if self.upper {
            cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER
        } else {
            cs::cublasFillMode_t::CUBLAS_FILL_MODE_LOWER
        }
    }

    pub fn itype(&self) -> cs::cusolverEigType_t {
        match self.itype {
            2 => cs::cusolverEigType_t::CUSOLVER_EIG_TYPE_2,
            3 => cs::cusolverEigType_t::CUSOLVER_EIG_TYPE_3,
            _ => cs::cusolverEigType_t::CUSOLVER_EIG_TYPE_1,
        }
    }

    pub fn tag(&self) -> String {
        let uplo = if self.upper { "U" } else { "L" };
        let jobz = if self.vectors { "V" } else { "N" };
        if self.kind.is_general() {
            format!("{}(itype {}) {} {}", self.kind.name(), self.itype, jobz, uplo)
        } else {
            format!("{} {} {}", self.kind.name(), jobz, uplo)
        }
    }
}

pub struct Outcome {
    pub status: cs::cusolverStatus_t,
    pub info: i32,
    pub lwork: i32,
    pub w: Vec<f64>,
    pub a: Vec<C>,
    pub b: Vec<C>,
}

/// Upload `a` (and `b` for the generalized kinds, and the `w` fill), query the
/// workspace with real pointers, allocate, call once, synchronize, download.
/// Empty `w_init` fills W with zeros.
pub fn run<T: Ev>(
    g: &mut Gpu,
    s: &Spec,
    n: usize,
    a_in: &[C],
    b_in: &[C],
    w_init: &[f64],
    params: cs::syevjInfo_t,
) -> Outcome {
    assert_eq!(a_in.len(), n * n);
    assert!(b_in.is_empty() || b_in.len() == n * n);
    let ngen = s.kind.is_general();
    assert_eq!(b_in.len(), if ngen { n * n } else { 0 });
    let nn = n * n;
    let a_bytes = T::enc(a_in);
    let b_bytes = if ngen { T::enc(b_in) } else { Vec::new() };
    let w_esize = w_esize::<T>();
    let w_bytes = if w_init.is_empty() { vec![0u8; n * w_esize] } else { T::enc_w(w_init) };
    assert_eq!(w_bytes.len(), n * w_esize);
    let da = g.alloc(a_bytes.len());
    let db = if ngen { g.alloc(b_bytes.len()) } else { 0 };
    let dw = g.alloc(w_bytes.len());
    let dinfo = g.alloc(4);
    g.upload(da, &a_bytes);
    if ngen {
        g.upload(db, &b_bytes);
    }
    g.upload(dw, &w_bytes);
    g.upload(dinfo, &(-12345i32).to_le_bytes());
    let ni = n as i32;
    let mut lwork: i32 = 0;
    let st = unsafe {
        T::qs(s.kind, g.solver, s.itype(), s.jobz(), s.uplo(), ni, da as _, ni, db as _, ni, dw as _, &mut lwork, params)
    };
    if st as u32 != 0 {
        g.free(da);
        if ngen {
            g.free(db);
        }
        g.free(dw);
        g.free(dinfo);
        return Outcome { status: st, info: -1, lwork: 0, w: vec![], a: vec![], b: vec![] };
    }
    let dwork = g.workspace(lwork as usize * T::ESIZE);
    let st = unsafe {
        T::call(s.kind, g.solver, s.itype(), s.jobz(), s.uplo(), ni, da as _, ni, db as _, ni, dw as _, dwork as _, lwork, dinfo as _, params)
    };
    g.sync();
    let info = i32::from_le_bytes(g.download(dinfo, 4)[..4].try_into().unwrap());
    let w = T::dec_w(&g.download(dw, n * w_esize));
    let a = T::dec(&g.download(da, nn * T::ESIZE));
    let b = if ngen { T::dec(&g.download(db, nn * T::ESIZE)) } else { Vec::new() };
    g.free(da);
    if ngen {
        g.free(db);
    }
    g.free(dw);
    g.free(dinfo);
    Outcome { status: st, info, lwork, w, a, b }
}

/// Plain workspace query on host-allocated dummy device pointers (real, but
/// never read); returns (lwork, status).
pub fn query<T: Ev>(g: &mut Gpu, s: &Spec, n: usize, params: cs::syevjInfo_t) -> (i32, cs::cusolverStatus_t) {
    let ngen = s.kind.is_general();
    let da = g.alloc(16 * T::ESIZE);
    let db = if ngen { g.alloc(16 * T::ESIZE) } else { 0 };
    let dw = g.alloc(16 * T::ESIZE);
    let ni = n as i32;
    let mut lwork: i32 = 0;
    let st = unsafe {
        T::qs(s.kind, g.solver, s.itype(), s.jobz(), s.uplo(), ni, da as _, ni.max(1), db as _, ni.max(1), dw as _, &mut lwork, params)
    };
    g.free(da);
    if ngen {
        g.free(db);
    }
    g.free(dw);
    (lwork, st)
}

// ---------------------------------------------------------------- host linear algebra (col-major f64/complex)

pub fn nthreads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Op {
    N,
    T,
    C,
}

/// `op(A) * op(B)`, square n x n col-major inputs, multithreaded.
pub fn matmul(opa: Op, a: &[C], opb: Op, b: &[C], n: usize) -> Vec<C> {
    let get = |m: &[C], op: Op, i: usize, k: usize| -> C {
        match op {
            Op::N => m[i + k * n],
            Op::T => m[k + i * n],
            Op::C => m[k + i * n].conj(),
        }
    };
    let mut c = vec![C::ZERO; n * n];
    let nt = nthreads().min(n);
    let chunk = |c: &mut [C], j0: usize, j1: usize| {
        for j in j0..j1 {
            for k in 0..n {
                let bv = get(b, opb, k, j);
                if bv == C::ZERO {
                    continue;
                }
                let cj = &mut c[(j - j0) * n..(j - j0 + 1) * n];
                for i in 0..n {
                    cj[i] = cj[i] + get(a, opa, i, k) * bv;
                }
            }
        }
    };
    if nt <= 1 || n < 64 {
        chunk(&mut c, 0, n);
        return c;
    }
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let per = (n + nt - 1) / nt;
        let mut rest: &mut [C] = &mut c;
        let mut j0 = 0;
        for _ in 0..nt {
            let j1 = (j0 + per).min(n);
            if j0 >= n {
                break;
            }
            let (head, tail) = rest.split_at_mut((j1 - j0) * n);
            rest = tail;
            let j0c = j0;
            handles.push(s.spawn(move || chunk(head, j0c, j1)));
            j0 = j1;
        }
        for h in handles {
            h.join().unwrap();
        }
    });
    c
}

pub fn frob(a: &[C]) -> f64 {
    a.iter().map(|x| x.re * x.re + x.im * x.im).sum::<f64>().sqrt()
}

pub fn maxabs(a: &[C]) -> f64 {
    a.iter().map(|x| x.abs()).fold(0.0f64, f64::max)
}

pub struct StdCheck {
    /// max |w_gpu - w_ref| / max |w_ref| (NaN if no reference).
    pub ev_err: f64,
    /// ||A V - V diag(w)||_F / ||A||_F
    pub residual: f64,
    /// ||V^H V - I||_max
    pub orth: f64,
    pub ascending: bool,
    /// max deviation of the column 2-norms from 1
    pub unit_dev: f64,
}

pub fn check_std<T: Ev>(n: usize, a: &[C], w: &[f64], v: &[C], w_ref: Option<&[f64]>) -> StdCheck {
    let av = matmul(Op::N, a, Op::N, v, n);
    let mut r = av;
    for j in 0..n {
        for i in 0..n {
            r[i + j * n] = r[i + j * n] - v[i + j * n].scale(w[j]);
        }
    }
    let vhv = matmul(Op::C, v, Op::N, v, n);
    let mut orth: f64 = 0.0;
    let mut unit_dev: f64 = 0.0;
    for j in 0..n {
        let mut nrm: f64 = 0.0;
        for i in 0..n {
            let mut g = vhv[i + j * n];
            if i == j {
                g = g - C::ONE;
                nrm = vhv[i + j * n].re.max(0.0).sqrt();
            }
            orth = orth.max(g.abs());
        }
        unit_dev = unit_dev.max((nrm - 1.0).abs());
    }
    let _ = T::NAME;
    let anorm = frob(a);
    StdCheck {
        ev_err: w_ref.map(|wr| (0..n).map(|i| (w[i] - wr[i]).abs()).fold(0.0f64, f64::max) / (0..n).map(|i| wr[i].abs()).fold(0.0f64, f64::max)).unwrap_or(f64::NAN),
        residual: frob(&r) / anorm,
        orth,
        ascending: w.windows(2).all(|p| p[0] <= p[1] + 0.0),
        unit_dev,
    }
}

pub struct GenCheck {
    pub ev_err: f64,
    /// itype 1: ||A V - B V diag(w)||_F / ||A||_F
    /// itype 2: ||A B V - V diag(w)||_F / (||A||_F ||B||_F)
    /// itype 3: ||B A V - V diag(w)||_F / (||A||_F ||B||_F)
    pub residual: f64,
    /// LAPACK normalization: itype 1/2: max|V^H B V - I|; itype 3: max|V V^H - B| / max|B|
    pub orth: f64,
    pub ascending: bool,
}

pub fn check_gen(n: usize, a: &[C], b: &[C], itype: i32, w: &[f64], v: &[C], w_ref: Option<&[f64]>) -> GenCheck {
    let bv = matmul(Op::N, b, Op::N, v, n);
    let av = matmul(Op::N, a, Op::N, v, n);
    let (mut r, scale) = match itype {
        2 => (matmul(Op::N, a, Op::N, &bv, n), frob(a) * frob(b)),
        3 => (matmul(Op::N, b, Op::N, &av, n), frob(a) * frob(b)),
        _ => (av, frob(a)),
    };
    for j in 0..n {
        for i in 0..n {
            let base = if itype == 1 { bv[i + j * n] } else { v[i + j * n] };
            r[i + j * n] = r[i + j * n] - base.scale(w[j]);
        }
    }
    let orth = if itype == 3 {
        let vvh = matmul(Op::N, v, Op::C, v, n);
        (0..n * n).map(|k| (vvh[k] - b[k]).abs()).fold(0.0f64, f64::max) / maxabs(b)
    } else {
        let g = matmul(Op::C, v, Op::N, &bv, n);
        let mut orth: f64 = 0.0;
        for j in 0..n {
            for i in 0..n {
                let mut x = g[i + j * n];
                if i == j {
                    x = x - C::ONE;
                }
                orth = orth.max(x.abs());
            }
        }
        orth
    };
    GenCheck {
        ev_err: w_ref
            .map(|wr| {
                (0..n).map(|i| (w[i] - wr[i]).abs()).fold(0.0f64, f64::max)
                    / (0..n).map(|i| wr[i].abs()).fold(0.0f64, f64::max)
            })
            .unwrap_or(f64::NAN),
        residual: frob(&r) / scale,
        orth,
        ascending: w.windows(2).all(|p| p[0] <= p[1]),
    }
}

// ---------------------------------------------------------------- random matrices

/// xorshift64* RNG: u64, f64 in [0, 1), standard normal (Box-Muller).
pub struct Xs(pub u64);

impl Xs {
    pub fn new(seed: u64) -> Xs {
        Xs(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let u = self.next_f64().max(1e-300);
        let v = self.next_f64();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// Random n x n matrix, col-major.
pub fn rand_mat(rng: &mut Xs, n: usize, complex: bool) -> Vec<C> {
    (0..n * n).map(|_| if complex { C::new(rng.normal(), rng.normal()) } else { C::real(rng.normal()) }).collect()
}

/// Hermitian (symmetric) matrix: the strict lower triangle of `m`, mirrored
/// with conjugation; real diagonal. Exactly Hermitian in floating point.
pub fn hermitize(m: &[C], n: usize) -> Vec<C> {
    let mut a = m.to_vec();
    for j in 0..n {
        a[j + j * n] = C::real(a[j + j * n].re);
        for i in (j + 1)..n {
            a[j + i * n] = a[i + j * n].conj();
        }
    }
    a
}

/// Random Hermitian A and an SPD B = M^H M / n + I (both exactly Hermitian).
pub fn rand_pair(rng: &mut Xs, n: usize, complex: bool) -> (Vec<C>, Vec<C>) {
    let a = hermitize(&rand_mat(rng, n, complex), n);
    let m = rand_mat(rng, n, complex);
    let mut b = matmul(Op::C, &m, Op::N, &m, n);
    for j in 0..n {
        for i in 0..n {
            b[i + j * n] = C::real(b[i + j * n].re / n as f64 + if i == j { 1.0 } else { 0.0 });
        }
    }
    (a, b)
}

/// Orthonormalize the columns of `m` (modified Gram-Schmidt), col-major.
pub fn orthonormalize(m: &[C], n: usize) -> Vec<C> {
    let mut q = m.to_vec();
    for k in 0..n {
        for _ in 0..2 {
            for j in 0..k {
                let mut s = C::ZERO;
                for i in 0..n {
                    s = s + q[i + j * n].conj() * q[i + k * n];
                }
                for i in 0..n {
                    q[i + k * n] = q[i + k * n] - q[i + j * n] * s;
                }
            }
        }
        let mut nrm: f64 = 0.0;
        for i in 0..n {
            nrm += q[i + k * n].re * q[i + k * n].re + q[i + k * n].im * q[i + k * n].im;
        }
        let nrm = nrm.sqrt();
        for i in 0..n {
            q[i + k * n] = q[i + k * n].scale(1.0 / nrm);
        }
    }
    q
}

/// U diag(d) U^H, exactly Hermitian (upper triangle computed, mirrored).
pub fn conjugate_diag(u: &[C], d: &[f64], n: usize) -> Vec<C> {
    let mut ud = u.to_vec();
    for j in 0..n {
        for i in 0..n {
            ud[i + j * n] = ud[i + j * n].scale(d[j]);
        }
    }
    let a = matmul(Op::N, &ud, Op::C, u, n);
    let mut h = vec![C::ZERO; n * n];
    for j in 0..n {
        for i in 0..=j {
            let x = C::new((a[i + j * n].re + a[j + i * n].re) * 0.5, (a[i + j * n].im - a[j + i * n].im) * 0.5);
            h[i + j * n] = x;
            h[j + i * n] = x.conj();
        }
    }
    h
}

// ---------------------------------------------------------------- fingerprint (rstsr-core dev_utilities)

/// sum_k x[k] * cos(k): plain sequential f64 sum.
pub fn fingerprint(x: &[C]) -> C {
    let mut s = C::ZERO;
    for (k, x) in x.iter().enumerate() {
        s = s + *x * C::real((k as f64).cos());
    }
    s
}

pub fn fp_reals(w: &[f64]) -> f64 {
    fingerprint(&w.iter().map(|x| C::real(*x)).collect::<Vec<_>>()).re
}

/// Neumaier-compensated companion, to show the summation-order sensitivity.
pub fn fingerprint_kahan(x: &[C]) -> C {
    let mut s = (0.0f64, 0.0f64);
    let mut c = (0.0f64, 0.0f64);
    for (k, x) in x.iter().enumerate() {
        let ck = (k as f64).cos();
        for (acc, comp, v) in [(&mut s.0, &mut c.0, x.re * ck), (&mut s.1, &mut c.1, x.im * ck)] {
            let t = *acc + v;
            if acc.abs() >= v.abs() {
                *comp += (*acc - t) + v;
            } else {
                *comp += (v - t) + *acc;
            }
            *acc = t;
        }
    }
    C::new(s.0 + c.0, s.1 + c.1)
}

pub fn fp_abs(a: &[C]) -> C {
    fingerprint(&a.iter().map(|x| C::real(x.abs())).collect::<Vec<_>>())
}

// ---------------------------------------------------------------- .npy (version 1.0/2.0, little endian)

pub struct Npy {
    pub dtype: String,
    pub fortran: bool,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub fn read_npy(path: &str) -> Npy {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert_eq!(&bytes[..6], b"\x93NUMPY", "not an npy file: {path}");
    let major = bytes[6];
    let (hlen, h0) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize, 12)
    };
    let header = String::from_utf8_lossy(&bytes[h0..h0 + hlen]).to_string();
    let field = |key: &str| -> String {
        let i = header.find(&format!("'{key}'")).expect(key) + key.len() + 2;
        let rest = &header[i..];
        let rest = rest.strip_prefix(':').unwrap_or(rest).trim_start();
        rest.split(',').next().unwrap_or("").trim().trim_matches('\'').to_string()
    };
    let dtype = field("descr");
    let fortran = field("fortran_order") == "True";
    let shape_s = header[header.find("'shape'").unwrap()..].to_string();
    let shape_s = shape_s[shape_s.find('(').unwrap()..shape_s.rfind(')').map(|i| i + 1).unwrap_or(shape_s.len())].to_string();
    let shape: Vec<usize> = shape_s.trim_matches(|c| c == '(' || c == ')').split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
    let data = bytes[h0 + hlen..].to_vec();
    Npy { dtype, fortran, shape, data }
}

/// Write a little-endian `.npy` of `<f8`/`<c16` data; `fortran` marks the layout.
pub fn write_npy(path: &str, complex: bool, fortran: bool, shape: &[usize], data: &[u8]) {
    let descr = if complex { "<c16" } else { "<f8" };
    let shape_s = format!("({})", shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", "));
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': {}, 'shape': {}, }}",
        descr,
        if fortran { "True" } else { "False" },
        shape_s
    );
    while (header.len() + 10) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::new();
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    std::fs::write(path, out).unwrap();
}

pub fn write_mat_npy(path: &str, a: &[C], n: usize, complex: bool) {
    let bytes: Vec<u8> = if complex {
        a.iter().flat_map(|x| [x.re.to_le_bytes(), x.im.to_le_bytes()].concat()).collect()
    } else {
        assert!(a.iter().all(|x| x.im == 0.0));
        a.iter().flat_map(|x| x.re.to_le_bytes().to_vec()).collect()
    };
    // host matrices are col-major: flag them Fortran-ordered
    write_npy(path, complex, true, &[n, n], &bytes);
}

pub fn read_mat_npy(path: &str) -> Vec<C> {
    let f = read_npy(path);
    assert!(!f.fortran);
    assert_eq!(f.shape.len(), 2);
    match f.dtype.as_str() {
        "<f8" => f.data.chunks_exact(8).map(|c| C::real(f64::from_le_bytes(c.try_into().unwrap()))).collect(),
        "<c16" => f.data.chunks_exact(16).map(|c| C::new(f64::from_le_bytes(c[..8].try_into().unwrap()), f64::from_le_bytes(c[8..].try_into().unwrap()))).collect(),
        d => panic!("dtype {d}"),
    }
}

pub fn read_vec_npy(path: &str) -> Vec<f64> {
    let f = read_npy(path);
    assert_eq!(f.dtype, "<f8");
    f.data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

// ---------------------------------------------------------------- NumPy reference bridge

pub fn tmp_dir() -> String {
    let d = format!("{PROBE_DIR}/target/probe-tmp");
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub fn python() -> String {
    std::env::var("EIGH_PROBE_PY").unwrap_or_else(|_| "/home/a/miniconda3/envs/torch-gpu4pyscf/bin/python".to_string())
}

/// Run the NumPy/SciPy reference over a job list; each line is
/// `std <a.npy> <UPLO> <w.npy> <v.npy>` or
/// `gen <a.npy> <b.npy> <itype> <UPLO> <w.npy> <v.npy>`.
pub fn numpy_ref(jobs: &[String]) {
    let dir = tmp_dir();
    let jobfile = format!("{dir}/jobs.txt");
    std::fs::write(&jobfile, jobs.join("\n")).unwrap();
    let out = std::process::Command::new(python())
        .arg(format!("{PROBE_DIR}/python/ref_eigh.py"))
        .arg(&jobfile)
        .output()
        .expect("spawn python");
    if !out.status.success() {
        panic!("ref_eigh.py failed: {}", String::from_utf8_lossy(&out.stderr));
    }
}

/// Standard reference: writes `tag_a.npy`, runs NumPy, returns (w, V col-major).
pub fn numpy_std(tag: &str, a: &[C], n: usize, complex: bool, uplo_upper: bool) -> (Vec<f64>, Vec<C>) {
    let dir = tmp_dir();
    write_mat_npy(&format!("{dir}/{tag}_a.npy"), a, n, complex);
    numpy_ref(&[format!("std {dir}/{tag}_a.npy {} {dir}/{tag}_w.npy {dir}/{tag}_v.npy", if uplo_upper { "U" } else { "L" })]);
    (read_vec_npy(&format!("{dir}/{tag}_w.npy")), read_mat_npy(&format!("{dir}/{tag}_v.npy")))
}

pub fn numpy_gen(tag: &str, a: &[C], b: &[C], n: usize, complex: bool, itype: i32, uplo_upper: bool) -> (Vec<f64>, Vec<C>) {
    let dir = tmp_dir();
    write_mat_npy(&format!("{dir}/{tag}_a.npy"), a, n, complex);
    write_mat_npy(&format!("{dir}/{tag}_b.npy"), b, n, complex);
    numpy_ref(&[format!("gen {dir}/{tag}_a.npy {dir}/{tag}_b.npy {itype} {} {dir}/{tag}_w.npy {dir}/{tag}_v.npy", if uplo_upper { "U" } else { "L" })]);
    (read_vec_npy(&format!("{dir}/{tag}_w.npy")), read_mat_npy(&format!("{dir}/{tag}_v.npy")))
}

// ---------------------------------------------------------------- child process for risky calls

/// In a `--child <name` invocation returns the name.
pub fn child_arg() -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 3 && args[1] == "--child" {
        Some(args[2].clone())
    } else {
        None
    }
}

/// Re-run this binary as `--child <name>`, streaming its output; returns the
/// child's status description ("exit status: 0" or "signal: 11 (SIGSEGV)").
pub fn run_child(name: &str) -> String {
    let exe = std::env::current_exe().unwrap();
    let st = std::process::Command::new(exe).arg("--child").arg(name).status().expect("spawn child");
    format!("{st}")
}

/// Spawn `--child <name>` and wait at most `secs`; returns (status, elapsed s, finished).
pub fn run_child_timeout(name: &str, secs: f64) -> (String, f64, bool) {
    let exe = std::env::current_exe().unwrap();
    let mut child = std::process::Command::new(exe)
        .arg("--child")
        .arg(name)
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .expect("spawn child");
    let t = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(st)) => return (format!("{st}"), t.elapsed().as_secs_f64(), true),
            Ok(None) => {
                if t.elapsed().as_secs_f64() >= secs {
                    let _ = child.kill();
                    let _ = child.wait();
                    return ("killed after the cap".into(), t.elapsed().as_secs_f64(), false);
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            },
            Err(e) => panic!("try_wait: {e}"),
        }
    }
}

/// W element size in bytes (real of the matrix dtype).
pub fn w_esize<T: Ev>() -> usize {
    if T::COMPLEX {
        T::ESIZE / 2
    } else {
        T::ESIZE
    }
}

// ---------------------------------------------------------------- timing / printing

pub fn timed_ms<F: FnMut()>(g: &Gpu, warm: usize, reps: usize, mut f: F) -> f64 {
    for _ in 0..warm {
        f();
    }
    g.sync();
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        g.sync();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    best
}

pub fn print_head(title: &str) {
    println!("\n== {title} ==");
    println!("| item | result |");
    println!("|---|---|");
}

pub fn ver(p: bool) -> &'static str {
    if p {
        "ok"
    } else {
        "FAIL"
    }
}
