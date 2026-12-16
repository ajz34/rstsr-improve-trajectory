//! Bounded cudarc-only runtime probe for cuSOLVER 13.4 cusolverDnXgeev.
//!
//! Sources: /usr/local/cuda/include/cusolverDn.h and NVIDIA
//! CUDALibrarySamples/cuSOLVER/Xgeev/cusolver_Xgeev_example{1,2,3}.cu.
//! This is evidence, not an RSTSR implementation or a benchmark.

use cudarc::cusolver::{sys, DnHandle};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, DeviceRepr, PinnedHostSlice,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
struct C<T> {
    re: T,
    im: T,
}

impl<T> C<T> {
    fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
}

impl<T: Copy + Default> From<T> for C<T> {
    fn from(re: T) -> Self {
        Self {
            re,
            im: T::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    S,
    D,
    C,
    Z,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WMode {
    Split,
    Complex,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::S => "f32",
            Self::D => "f64",
            Self::C => "c32",
            Self::Z => "c64",
        }
    }

    fn complex(self) -> bool {
        matches!(self, Self::C | Self::Z)
    }

    fn a_type(self) -> sys::cudaDataType_t {
        match self {
            Self::S => sys::cudaDataType_t::CUDA_R_32F,
            Self::D => sys::cudaDataType_t::CUDA_R_64F,
            Self::C => sys::cudaDataType_t::CUDA_C_32F,
            Self::Z => sys::cudaDataType_t::CUDA_C_64F,
        }
    }

    fn w_type(self, mode: WMode) -> sys::cudaDataType_t {
        if mode == WMode::Complex {
            match self {
                Self::S => sys::cudaDataType_t::CUDA_C_32F,
                Self::D | Self::Z => sys::cudaDataType_t::CUDA_C_64F,
                Self::C => sys::cudaDataType_t::CUDA_C_32F,
            }
        } else {
            self.a_type()
        }
    }

    fn vr_type(self) -> sys::cudaDataType_t {
        match self {
            Self::S => sys::cudaDataType_t::CUDA_R_32F,
            Self::D => sys::cudaDataType_t::CUDA_R_64F,
            Self::C => sys::cudaDataType_t::CUDA_C_32F,
            Self::Z => sys::cudaDataType_t::CUDA_C_64F,
        }
    }

    fn scalar_bytes(self) -> usize {
        match self {
            Self::S | Self::C => 4,
            Self::D | Self::Z => 8,
        }
    }

    fn a_bytes(self) -> usize {
        self.scalar_bytes() * if self.complex() { 2 } else { 1 }
    }

    fn w_bytes(self, mode: WMode) -> usize {
        if self.complex() {
            self.a_bytes()
        } else {
            self.scalar_bytes() * if mode == WMode::Complex { 2 } else { 1 }
        }
    }

    fn vr_bytes(self) -> usize {
        if self.complex() {
            self.a_bytes()
        } else {
            self.scalar_bytes()
        }
    }

    fn tol(self) -> f64 {
        match self {
            Self::S | Self::C => 2.0e-5,
            Self::D | Self::Z => 2.0e-12,
        }
    }
}

struct Params(sys::cusolverDnParams_t);

impl Drop for Params {
    fn drop(&mut self) {
        unsafe { sys::cusolverDnDestroyParams(self.0) };
    }
}

#[derive(Debug)]
struct Run {
    kind: Kind,
    vectors: bool,
    lda: i64,
    ldvr: i64,
    device_ws: usize,
    host_ws: usize,
    status: String,
    info: i32,
    w_mode: WMode,
    w: Vec<C<f64>>,
    wr: Vec<f64>,
    wi: Vec<f64>,
    vr: Vec<C<f64>>,
    padding_ok: bool,
    padding: Vec<C<f64>>,
}

fn put_real(out: &mut Vec<u8>, x: f64, kind: Kind) {
    match kind {
        Kind::S => out.extend_from_slice(&(x as f32).to_le_bytes()),
        Kind::D => out.extend_from_slice(&x.to_le_bytes()),
        _ => panic!("real scalar expected"),
    }
}

fn put_complex(out: &mut Vec<u8>, z: C<f64>, kind: Kind) {
    match kind {
        Kind::S | Kind::C => {
            out.extend_from_slice(&(z.re as f32).to_le_bytes());
            out.extend_from_slice(&(z.im as f32).to_le_bytes());
        }
        Kind::D | Kind::Z => {
            out.extend_from_slice(&z.re.to_le_bytes());
            out.extend_from_slice(&z.im.to_le_bytes());
        }
    }
}

fn get_real(bytes: &[u8], at: usize, kind: Kind) -> f64 {
    match kind {
        Kind::S => f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as f64,
        Kind::D => f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()),
        _ => panic!("real scalar expected"),
    }
}

fn get_complex(bytes: &[u8], at: usize, kind: Kind) -> C<f64> {
    match kind {
        Kind::S | Kind::C => {
            let re = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as f64;
            let im = f32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as f64;
            C::new(re, im)
        }
        Kind::D | Kind::Z => {
            let re = f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
            let im = f64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap());
            C::new(re, im)
        }
    }
}

fn encode_matrix(a: &[C<f64>], n: usize, ld: i64, kind: Kind) -> Vec<u8> {
    let mut out = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let z = a[j * n + i];
            if kind.complex() {
                put_complex(&mut out, z, kind);
            } else {
                assert_eq!(z.im, 0.0, "real fixture has imaginary part");
                put_real(&mut out, z.re, kind);
            }
        }
        for _ in n..ld as usize {
            if kind.complex() {
                put_complex(&mut out, C::new(-9876.0, -9876.0), kind);
            } else {
                put_real(&mut out, -9876.0, kind);
            }
        }
    }
    out
}

fn encode_sentinel(len: usize, kind: Kind) -> Vec<u8> {
    let mut out = Vec::new();
    for _ in 0..len {
        if kind.complex() {
            put_complex(&mut out, C::new(-9876.0, -9876.0), kind);
        } else {
            put_real(&mut out, -9876.0, kind);
        }
    }
    out
}

fn encode_complex_sentinel(len: usize, kind: Kind) -> Vec<u8> {
    let mut out = Vec::new();
    for _ in 0..len {
        put_complex(&mut out, C::new(-9876.0, -9876.0), kind);
    }
    out
}

fn cmul(a: C<f64>, b: C<f64>) -> C<f64> {
    C::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

fn csub(a: C<f64>, b: C<f64>) -> C<f64> {
    C::new(a.re - b.re, a.im - b.im)
}

fn cadd(a: C<f64>, b: C<f64>) -> C<f64> {
    C::new(a.re + b.re, a.im + b.im)
}

fn cscale(a: C<f64>, s: f64) -> C<f64> {
    C::new(a.re * s, a.im * s)
}

fn cabs(a: C<f64>) -> f64 {
    a.re.hypot(a.im)
}

fn real_fixture() -> Vec<C<f64>> {
    // Column-major [[0,-4,0],[4,0,0],[0,0,10]]; eigenvalues 10,-4i,+4i.
    vec![
        C::from(0.0),
        C::from(4.0),
        C::from(0.0),
        C::from(-4.0),
        C::from(0.0),
        C::from(0.0),
        C::from(0.0),
        C::from(0.0),
        C::from(10.0),
    ]
}

fn complex_fixture() -> Vec<C<f64>> {
    // NVIDIA Xgeev example3, column-major.
    vec![
        C::new(2.0, 1.0),
        C::new(2.0, 1.0),
        C::new(1.0, 2.0),
        C::new(-1.0, 0.0),
        C::new(-3.0, 1.0),
        C::new(-1.0, 2.0),
        C::new(1.0, 2.0),
        C::new(2.0, 3.0),
        C::new(0.0, 1.0),
    ]
}

fn complex_fixture_n(n: usize) -> Vec<C<f64>> {
    if n == 3 {
        return complex_fixture();
    }
    let mut a = vec![C::from(0.0); n * n];
    for i in 0..n {
        a[i * n + i] = C::new(20.0 + i as f64, 1.0);
    }
    let sample = complex_fixture();
    for j in 0..3 {
        for i in 0..3 {
            a[j * n + i] = sample[j * 3 + i];
        }
    }
    a
}

fn ptr<T: DeviceRepr>(slice: &CudaSlice<T>) -> *mut core::ffi::c_void {
    DevicePtr::device_ptr(slice, slice.stream()).0 as *mut core::ffi::c_void
}

#[allow(clippy::too_many_arguments)]
fn query(
    handle: &DnHandle,
    params: &Params,
    kind: Kind,
    w_mode: WMode,
    jobvl: sys::cusolverEigMode_t,
    jobvr: sys::cusolverEigMode_t,
    n: i64,
    a: *const core::ffi::c_void,
    lda: i64,
    w: *const core::ffi::c_void,
    vl: *const core::ffi::c_void,
    ldvl: i64,
    vr: *const core::ffi::c_void,
    ldvr: i64,
) -> (String, usize, usize) {
    let mut device_ws = 777usize;
    let mut host_ws = 888usize;
    let status = unsafe {
        sys::cusolverDnXgeev_bufferSize(
            handle.cu(),
            params.0,
            jobvl,
            jobvr,
            n,
            kind.a_type(),
            a,
            lda,
            kind.w_type(w_mode),
            w,
            kind.vr_type(),
            vl,
            ldvl,
            kind.vr_type(),
            vr,
            ldvr,
            kind.a_type(),
            &mut device_ws,
            &mut host_ws,
        )
    };
    (format!("{status:?}"), device_ws, host_ws)
}

type Decoded = (
    Vec<C<f64>>,
    Vec<f64>,
    Vec<f64>,
    Vec<C<f64>>,
    bool,
    Vec<C<f64>>,
);

fn decode_output(
    kind: Kind,
    w_mode: WMode,
    vectors: bool,
    n: usize,
    ldvr: i64,
    w: &[u8],
    vr: &[u8],
) -> Decoded {
    let mut eigenvalues = Vec::new();
    let mut wr = Vec::new();
    let mut wi = Vec::new();
    if kind.complex() || w_mode == WMode::Complex {
        for k in 0..n {
            let z = get_complex(w, k * kind.w_bytes(w_mode), kind);
            eigenvalues.push(z);
            wr.push(z.re);
            wi.push(z.im);
        }
    } else {
        for k in 0..n {
            wr.push(get_real(w, k * kind.w_bytes(w_mode), kind));
            wi.push(get_real(w, (n + k) * kind.w_bytes(w_mode), kind));
            eigenvalues.push(C::new(wr[k], wi[k]));
        }
    }
    let mut columns = Vec::new();
    let mut padding = Vec::new();
    let mut padding_ok = true;
    if vectors {
        for j in 0..n {
            for i in 0..n {
                let at = (j * ldvr as usize + i) * kind.vr_bytes();
                if kind.complex() {
                    columns.push(get_complex(vr, at, kind));
                } else {
                    columns.push(C::new(get_real(vr, at, kind), 0.0));
                }
            }
            for i in n..ldvr as usize {
                let at = (j * ldvr as usize + i) * kind.vr_bytes();
                let sentinel = if kind.complex() {
                    get_complex(vr, at, kind)
                } else {
                    C::new(get_real(vr, at, kind), 0.0)
                };
                padding.push(sentinel);
                let expected = if kind.complex() {
                    C::new(-9876.0, -9876.0)
                } else {
                    C::new(-9876.0, 0.0)
                };
                padding_ok &= sentinel == expected;
            }
        }
    }
    (eigenvalues, wr, wi, columns, padding_ok, padding)
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    handle: &DnHandle,
    params: &Params,
    stream: &Arc<CudaStream>,
    kind: Kind,
    w_mode: WMode,
    fixture: &str,
    n: usize,
    vectors: bool,
    pad: bool,
    supplied_host: Option<&mut PinnedHostSlice<u8>>,
    poison_host: bool,
) -> Run {
    let a = if kind.complex() {
        complex_fixture_n(n)
    } else {
        real_fixture()
    };
    assert_eq!(
        fixture,
        if kind.complex() {
            "nvidia-example3"
        } else {
            "known-3pm4i"
        }
    );
    let lda = if pad { n as i64 + 2 } else { n as i64 };
    let ldvr = if vectors {
        if pad {
            n as i64 + 2
        } else {
            n as i64
        }
    } else {
        1
    };
    let a_host = encode_matrix(&a, n, lda, kind);
    let w_len = if kind.complex() || w_mode == WMode::Complex {
        n
    } else {
        2 * n
    };
    let w_host = if kind.complex() || w_mode == WMode::Complex {
        encode_complex_sentinel(w_len, kind)
    } else {
        encode_sentinel(w_len, kind)
    };
    let vr_len = if vectors { ldvr as usize * n } else { 0 };
    let vr_host = encode_sentinel(vr_len, kind);
    let d_a = stream.clone_htod(&a_host).unwrap();
    let d_w = stream.clone_htod(&w_host).unwrap();
    let d_vr = stream.clone_htod(&vr_host).unwrap();
    let d_info = stream.alloc_zeros::<i32>(1).unwrap();
    let vl_ptr = std::ptr::null_mut();
    let vr_ptr = if vectors {
        ptr(&d_vr)
    } else {
        std::ptr::null_mut()
    };
    let (query_status, device_ws, host_ws) = query(
        handle,
        params,
        kind,
        w_mode,
        sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
        if vectors {
            sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR
        } else {
            sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR
        },
        n as i64,
        ptr(&d_a),
        lda,
        ptr(&d_w),
        vl_ptr,
        1,
        vr_ptr,
        ldvr,
    );
    assert_eq!(
        query_status, "CUSOLVER_STATUS_SUCCESS",
        "workspace query failed"
    );
    let mut owned_host = None;
    let host_ptr = if host_ws == 0 {
        std::ptr::null_mut()
    } else if let Some(host) = supplied_host {
        assert!(host.len() >= host_ws, "supplied host workspace too small");
        host.as_mut_ptr().unwrap() as *mut core::ffi::c_void
    } else {
        let host = unsafe { stream.context().alloc_pinned_with_flags::<u8>(host_ws, 0) }.unwrap();
        let p = host.as_ptr().unwrap() as *mut core::ffi::c_void;
        owned_host = Some(host);
        p
    };
    let d_work = stream.alloc_zeros::<u8>(device_ws.max(1)).unwrap();
    if let Some(host) = &mut owned_host {
        host.as_mut_slice().unwrap().fill(0xCC);
    }
    let status = unsafe {
        sys::cusolverDnXgeev(
            handle.cu(),
            params.0,
            sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
            if vectors {
                sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR
            } else {
                sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR
            },
            n as i64,
            kind.a_type(),
            ptr(&d_a),
            lda,
            kind.w_type(w_mode),
            ptr(&d_w),
            kind.vr_type(),
            vl_ptr,
            1,
            kind.vr_type(),
            vr_ptr,
            ldvr,
            kind.a_type(),
            ptr(&d_work),
            device_ws,
            host_ptr,
            host_ws,
            ptr(&d_info) as *mut i32,
        )
    };
    if poison_host && host_ws != 0 {
        if let Some(host) = &mut owned_host {
            host.as_mut_slice().unwrap().fill(0xA5);
        }
    }
    stream.synchronize().unwrap();
    let w_out = stream.clone_dtoh(&d_w).unwrap();
    let vr_out = stream.clone_dtoh(&d_vr).unwrap();
    if !kind.complex() && w_mode == WMode::Complex {
        let raw = (0..2 * n)
            .map(|k| get_real(&w_out, k * kind.scalar_bytes(), kind))
            .collect::<Vec<_>>();
        println!("  RAW_W_REAL_SCALARS={raw:?}");
    }
    let info = stream.clone_dtoh(&d_info).unwrap()[0];
    let (eigenvalues, wr, wi, vr, padding_ok, padding) =
        decode_output(kind, w_mode, vectors, n, ldvr, &w_out, &vr_out);
    let _ = fixture;
    Run {
        kind,
        w_mode,
        vectors,
        lda,
        ldvr,
        device_ws,
        host_ws,
        status: format!("{status:?}"),
        info,
        w: eigenvalues,
        wr,
        wi,
        vr,
        padding_ok,
        padding,
    }
}

fn residual(a: &[C<f64>], n: usize, r: &Run) -> f64 {
    if !r.vectors {
        return f64::NAN;
    }
    let mut worst = 0.0f64;
    let mut k = 0;
    while k < n {
        if !r.kind.complex() && r.wi[k].abs() > r.kind.tol() {
            assert!(k + 1 < n, "unpaired imaginary eigenvalue");
            assert!(
                (r.wi[k] + r.wi[k + 1]).abs() <= r.kind.tol(),
                "pair signs are not opposite"
            );
            assert!(
                (r.wr[k] - r.wr[k + 1]).abs() <= r.kind.tol(),
                "pair real parts differ"
            );
            for i in 0..n {
                let mut ax0 = C::from(0.0);
                let mut ax1 = C::from(0.0);
                for j in 0..n {
                    let x0j = C::new(r.vr[k * n + j].re, 0.0);
                    let x1j = C::new(r.vr[(k + 1) * n + j].re, 0.0);
                    ax0 = cadd(ax0, cmul(a[j * n + i], x0j));
                    ax1 = cadd(ax1, cmul(a[j * n + i], x1j));
                }
                let x0 = C::new(r.vr[k * n + i].re, 0.0);
                let x1 = C::new(r.vr[(k + 1) * n + i].re, 0.0);
                let alpha = C::new(r.wr[k], 0.0);
                let r0 = cadd(csub(ax0, cmul(alpha, x0)), cscale(x1, r.wi[k]));
                let r1 = csub(csub(ax1, cmul(alpha, x1)), cscale(x0, r.wi[k]));
                worst = worst.max(cabs(r0)).max(cabs(r1));
            }
            k += 2;
        } else {
            for i in 0..n {
                let mut ax = C::from(0.0);
                for j in 0..n {
                    ax = cadd(ax, cmul(a[j * n + i], r.vr[k * n + j]));
                }
                let rr = csub(ax, cmul(r.w[k], r.vr[k * n + i]));
                worst = worst.max(cabs(rr));
            }
            k += 1;
        }
    }
    worst
}

fn fmt_c(z: C<f64>) -> String {
    format!("{:+.6}{:+.6}i", z.re, z.im)
}

fn print_run(label: &str, r: &Run) {
    let w = r.w.iter().map(|z| fmt_c(*z)).collect::<Vec<_>>().join(", ");
    println!(
        "CASE {label} | kind={} W={} vectors={} lda={} ldvr={} status={} info={} d_ws={} h_ws={} padding_ok={}",
        r.kind.name(), if r.w_mode == WMode::Complex { "complex-W" } else { "split-W" }, r.vectors, r.lda, r.ldvr, r.status, r.info, r.device_ws, r.host_ws, r.padding_ok
    );
    println!("  W=[{w}]");
    if r.kind.complex() || r.w_mode == WMode::Complex {
        println!("  W_is_complex=true WR/WI_separate=false");
    } else {
        println!("  WR={:?} WI={:?} W_is_complex=true", r.wr, r.wi);
    }
    if r.vectors {
        for j in 0..3 {
            let col = (0..3)
                .map(|i| fmt_c(r.vr[j * 3 + i]))
                .collect::<Vec<_>>()
                .join(", ");
            println!("  VR_col{j}=[{col}]");
        }
        if !r.padding.is_empty() {
            let values = r
                .padding
                .iter()
                .map(|z| fmt_c(*z))
                .collect::<Vec<_>>()
                .join(", ");
            println!("  VR_padding=[{values}]");
        }
    } else {
        println!("  VR=null");
    }
}

fn expected_known(r: &Run) -> bool {
    let expected = [C::new(10.0, 0.0), C::new(0.0, -4.0), C::new(0.0, 4.0)];
    let mut got = r.w.clone();
    let mut want = expected.to_vec();
    let tol = r.kind.tol();
    got.sort_by(|a, b| {
        a.re.partial_cmp(&b.re)
            .unwrap()
            .then(a.im.partial_cmp(&b.im).unwrap())
    });
    want.sort_by(|a, b| {
        a.re.partial_cmp(&b.re)
            .unwrap()
            .then(a.im.partial_cmp(&b.im).unwrap())
    });
    got.iter().zip(want).all(|(a, b)| cabs(csub(*a, b)) <= tol)
}

fn max_w_difference(a: &[C<f64>], b: &[C<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| cabs(csub(*a, *b)))
        .fold(0.0, f64::max)
}

fn max_vr_difference(a: &[C<f64>], b: &[C<f64>]) -> f64 {
    max_w_difference(a, b)
}

fn pointer_query_probe(handle: &DnHandle, params: &Params, stream: &Arc<CudaStream>, kind: Kind) {
    let n = 3i64;
    let modes = if kind.complex() {
        vec![WMode::Split]
    } else {
        vec![WMode::Split, WMode::Complex]
    };
    for w_mode in modes {
        for vectors in [false, true] {
            let mut rows = Vec::new();
            for pad in [false, true] {
                let ld = if pad { n + 2 } else { n };
                let ldvr = if vectors { ld } else { 1 };
                let a = vec![0u8; (n * ld) as usize * kind.a_bytes()];
                let wlen = if kind.complex() || w_mode == WMode::Complex {
                    n
                } else {
                    2 * n
                };
                let w = vec![0u8; wlen as usize * kind.w_bytes(w_mode)];
                let vr = if vectors {
                    vec![0u8; (n * ldvr) as usize * kind.vr_bytes()]
                } else {
                    Vec::new()
                };
                let d_a = stream.clone_htod(&a).unwrap();
                let d_w = stream.clone_htod(&w).unwrap();
                let d_vr = stream.clone_htod(&vr).unwrap();
                let jobvr = if vectors {
                    sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR
                } else {
                    sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR
                };
                let valid = query(
                    handle,
                    params,
                    kind,
                    w_mode,
                    sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
                    jobvr,
                    n,
                    ptr(&d_a),
                    ld,
                    ptr(&d_w),
                    std::ptr::null(),
                    1,
                    if vectors {
                        ptr(&d_vr)
                    } else {
                        std::ptr::null()
                    },
                    ldvr,
                );
                let null = query(
                    handle,
                    params,
                    kind,
                    w_mode,
                    sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
                    jobvr,
                    n,
                    std::ptr::null(),
                    ld,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    std::ptr::null(),
                    ldvr,
                );
                rows.push(format!(
                    "lda={ld},ldvr={ldvr}: valid={valid:?} null={null:?}"
                ));
            }
            println!(
                "QUERY_POINTERS kind={} W={w_mode:?} vectors={vectors} | {}",
                kind.name(),
                rows.join(" | ")
            );
        }
    }
    let left = query(
        handle,
        params,
        kind,
        WMode::Split,
        sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
        sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
        n,
        std::ptr::null(),
        n,
        std::ptr::null(),
        std::ptr::null(),
        n,
        std::ptr::null(),
        n,
    );
    println!(
        "NEGATIVE jobvl=V,null_VL | kind={} status={} d_ws={} h_ws={} (query only; no compute)",
        kind.name(),
        left.0,
        left.1,
        left.2
    );
    let bad = query(
        handle,
        params,
        kind,
        WMode::Split,
        sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
        sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
        n,
        std::ptr::null(),
        n - 1,
        std::ptr::null(),
        std::ptr::null(),
        1,
        std::ptr::null(),
        1,
    );
    println!(
        "NEGATIVE lda<n | kind={} status={} d_ws={} h_ws={}",
        kind.name(),
        bad.0,
        bad.1,
        bad.2
    );
}

fn invalid_compute_probe(handle: &DnHandle, params: &Params, stream: &Arc<CudaStream>) {
    let kind = Kind::D;
    let n = 3i64;
    let a = encode_matrix(&real_fixture(), n as usize, n, kind);
    let w = encode_sentinel(2 * n as usize, kind);
    let vr = encode_sentinel((n * n) as usize, kind);
    let d_a = stream.clone_htod(&a).unwrap();
    let d_w = stream.clone_htod(&w).unwrap();
    let d_vr = stream.clone_htod(&vr).unwrap();
    let d_info = stream.clone_htod(&[-12345i32]).unwrap();
    let (status, dsize, hsize) = query(
        handle,
        params,
        kind,
        WMode::Split,
        sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
        sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
        n,
        ptr(&d_a),
        n,
        ptr(&d_w),
        std::ptr::null(),
        1,
        ptr(&d_vr),
        n,
    );
    assert_eq!(status, "CUSOLVER_STATUS_SUCCESS");
    let mut host = if hsize == 0 {
        None
    } else {
        Some(unsafe { stream.context().alloc_pinned_with_flags::<u8>(hsize, 0) }.unwrap())
    };
    let host_ptr = host
        .as_mut()
        .map_or(std::ptr::null_mut(), |h| h.as_mut_ptr().unwrap() as *mut _);
    let d_work = stream.alloc_zeros::<u8>(dsize.max(1)).unwrap();
    let compute = unsafe {
        sys::cusolverDnXgeev(
            handle.cu(),
            params.0,
            sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
            sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
            n,
            kind.a_type(),
            ptr(&d_a),
            n - 1,
            kind.w_type(WMode::Split),
            ptr(&d_w),
            kind.vr_type(),
            std::ptr::null_mut(),
            1,
            kind.vr_type(),
            ptr(&d_vr),
            n,
            kind.a_type(),
            ptr(&d_work),
            dsize,
            host_ptr,
            hsize,
            ptr(&d_info) as *mut i32,
        )
    };
    stream.synchronize().unwrap();
    let info = stream.clone_dtoh(&d_info).unwrap()[0];
    let w_out = stream.clone_dtoh(&d_w).unwrap();
    let vr_out = stream.clone_dtoh(&d_vr).unwrap();
    println!("FAILURE_PROBE invalid_compute_lda=2 | status={compute:?} info={info} info_unchanged={} W_unchanged={} VR_unchanged={}",
        info == -12345, w_out == w, vr_out == vr);
}

fn host_lifetime_probe(handle: &DnHandle, params: &Params, stream: &Arc<CudaStream>) {
    let kind = Kind::Z;
    let n = 64i64;
    let (query_status, device_ws, host_ws) = query(
        handle,
        params,
        kind,
        WMode::Complex,
        sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
        sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
        n,
        std::ptr::null(),
        n,
        std::ptr::null(),
        std::ptr::null(),
        1,
        std::ptr::null(),
        n,
    );
    assert_eq!(query_status, "CUSOLVER_STATUS_SUCCESS");
    println!("HOST_LIFETIME c64_n{n} | queried_device_ws={device_ws} queried_host_ws={host_ws}");
    if host_ws == 0 {
        println!("HOST_LIFETIME skipped | no host workspace; NULL is required by this path");
        return;
    }
    let clean = run_case(
        handle,
        params,
        stream,
        kind,
        WMode::Complex,
        "nvidia-example3",
        n as usize,
        true,
        false,
        None,
        false,
    );
    let mut host = unsafe { stream.context().alloc_pinned_with_flags::<u8>(host_ws, 0) }.unwrap();
    let poisoned = run_case(
        handle,
        params,
        stream,
        kind,
        WMode::Complex,
        "nvidia-example3",
        n as usize,
        true,
        false,
        Some(&mut host),
        true,
    );
    let reused1 = run_case(
        handle,
        params,
        stream,
        kind,
        WMode::Complex,
        "nvidia-example3",
        n as usize,
        true,
        false,
        Some(&mut host),
        true,
    );
    let reused2 = run_case(
        handle,
        params,
        stream,
        kind,
        WMode::Complex,
        "nvidia-example3",
        n as usize,
        true,
        false,
        Some(&mut host),
        true,
    );
    println!(
        "HOST_LIFETIME poison_after_return | info={} max_W_delta={:.3e} max_VR_delta={:.3e}",
        poisoned.info,
        max_w_difference(&clean.w, &poisoned.w),
        max_vr_difference(&clean.vr, &poisoned.vr)
    );
    println!("HOST_LIFETIME same_buffer_two_sequential_calls | info=({},{}) max_W_delta=({:.3e},{:.3e}) max_VR_delta=({:.3e},{:.3e})",
        reused1.info, reused2.info,
        max_w_difference(&clean.w, &reused1.w), max_w_difference(&clean.w, &reused2.w),
        max_vr_difference(&clean.vr, &reused1.vr), max_vr_difference(&clean.vr, &reused2.vr));

    struct Pending {
        w: CudaSlice<u8>,
        vr: CudaSlice<u8>,
        info: CudaSlice<i32>,
        event: CudaEvent,
    }
    fn enqueue(
        handle: &DnHandle,
        params: &Params,
        stream: &Arc<CudaStream>,
        host: &mut PinnedHostSlice<u8>,
        n: i64,
    ) -> (Pending, bool) {
        let kind = Kind::Z;
        let a_host = encode_matrix(&complex_fixture_n(n as usize), n as usize, n, kind);
        let w_host = encode_sentinel(n as usize, kind);
        let vr_host = encode_sentinel((n * n) as usize, kind);
        let d_a = stream.clone_htod(&a_host).unwrap();
        let d_w = stream.clone_htod(&w_host).unwrap();
        let d_vr = stream.clone_htod(&vr_host).unwrap();
        let d_info = stream.clone_htod(&[-12345i32]).unwrap();
        let (status, dsize, hsize) = query(
            handle,
            params,
            kind,
            WMode::Complex,
            sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
            sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
            n,
            ptr(&d_a),
            n,
            ptr(&d_w),
            std::ptr::null(),
            1,
            ptr(&d_vr),
            n,
        );
        assert_eq!(status, "CUSOLVER_STATUS_SUCCESS");
        assert_eq!(hsize, host.len());
        let d_work = stream.alloc_zeros::<u8>(dsize).unwrap();
        let compute = unsafe {
            sys::cusolverDnXgeev(
                handle.cu(),
                params.0,
                sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_NOVECTOR,
                sys::cusolverEigMode_t::CUSOLVER_EIG_MODE_VECTOR,
                n,
                kind.a_type(),
                ptr(&d_a),
                n,
                kind.w_type(WMode::Complex),
                ptr(&d_w),
                kind.vr_type(),
                std::ptr::null_mut(),
                1,
                kind.vr_type(),
                ptr(&d_vr),
                n,
                kind.a_type(),
                ptr(&d_work),
                dsize,
                host.as_mut_ptr().unwrap() as *mut core::ffi::c_void,
                hsize,
                ptr(&d_info) as *mut i32,
            )
        };
        assert_eq!(compute, sys::cusolverStatus_t::CUSOLVER_STATUS_SUCCESS);
        let event = stream.record_event(None).unwrap();
        let pending = !event.try_is_complete().unwrap();
        host.as_mut_slice().unwrap().fill(0xA5);
        (
            Pending {
                w: d_w,
                vr: d_vr,
                info: d_info,
                event,
            },
            pending,
        )
    }
    let (p1, pending1) = enqueue(handle, params, stream, &mut host, n);
    let (p2, pending2) = enqueue(handle, params, stream, &mut host, n);
    println!("HOST_LIFETIME overlapping_enqueues | pending_after_first={pending1} pending_after_second={pending2}");
    stream.synchronize().unwrap();
    let collect = |p: &Pending| {
        assert!(p.event.try_is_complete().unwrap());
        let w = stream.clone_dtoh(&p.w).unwrap();
        let vr = stream.clone_dtoh(&p.vr).unwrap();
        let info = stream.clone_dtoh(&p.info).unwrap()[0];
        let (eigenvalues, _, _, columns, _, _) =
            decode_output(Kind::Z, WMode::Complex, true, 64, 64, &w, &vr);
        (info, eigenvalues, columns)
    };
    let (i1, w1, v1) = collect(&p1);
    let (i2, w2, v2) = collect(&p2);
    println!("HOST_LIFETIME overlapping_same_host_buffer | info=({i1},{i2}) max_W_delta=({:.3e},{:.3e}) max_VR_delta=({:.3e},{:.3e})",
        max_w_difference(&clean.w, &w1), max_w_difference(&clean.w, &w2),
        max_vr_difference(&clean.vr, &v1), max_vr_difference(&clean.vr, &v2));
}

fn main() {
    let dev = CudaContext::new(0).unwrap();
    println!(
        "ENV cudarc=0.19.10 cuda_feature=cuda-13040 device={:?} name={}",
        dev.ordinal(),
        dev.name().unwrap()
    );
    let mut cusolver_version = 0i32;
    let version_status = unsafe { sys::cusolverGetVersion(&mut cusolver_version) };
    println!("ENV cusolverGetVersion={version_status:?} version={cusolver_version}");
    let stream = dev.new_stream().unwrap();
    let handle = DnHandle::new(stream.clone()).unwrap();
    let mut params_ptr = std::ptr::null_mut();
    unsafe { sys::cusolverDnCreateParams(&mut params_ptr) }
        .result()
        .unwrap();
    let params = Params(params_ptr);
    let n = 3usize;
    let mut failures = 0usize;

    for kind in [Kind::S, Kind::D, Kind::C, Kind::Z] {
        pointer_query_probe(&handle, &params, &stream, kind);
        let tight_v = run_case(
            &handle,
            &params,
            &stream,
            kind,
            WMode::Split,
            if kind.complex() {
                "nvidia-example3"
            } else {
                "known-3pm4i"
            },
            n,
            true,
            false,
            None,
            false,
        );
        let tight_n = run_case(
            &handle,
            &params,
            &stream,
            kind,
            WMode::Split,
            if kind.complex() {
                "nvidia-example3"
            } else {
                "known-3pm4i"
            },
            n,
            false,
            false,
            None,
            false,
        );
        let padded_v = run_case(
            &handle,
            &params,
            &stream,
            kind,
            WMode::Split,
            if kind.complex() {
                "nvidia-example3"
            } else {
                "known-3pm4i"
            },
            n,
            true,
            true,
            None,
            false,
        );
        let padded_n = run_case(
            &handle,
            &params,
            &stream,
            kind,
            WMode::Split,
            if kind.complex() {
                "nvidia-example3"
            } else {
                "known-3pm4i"
            },
            n,
            false,
            true,
            None,
            false,
        );
        for (label, r) in [
            ("tight_V", &tight_v),
            ("tight_N", &tight_n),
            ("padded_V", &padded_v),
            ("padded_N", &padded_n),
        ] {
            print_run(&format!("{}_{label}", kind.name()), r);
        }
        let a = if kind.complex() {
            complex_fixture()
        } else {
            real_fixture()
        };
        let rv = residual(&a, n, &tight_v);
        let rvp = residual(&a, n, &padded_v);
        let w_nv = max_w_difference(&tight_v.w, &tight_n.w);
        let w_pad = max_w_difference(&tight_v.w, &padded_v.w);
        let known = if kind.complex() {
            true
        } else {
            expected_known(&tight_v)
        };
        let promoted = if kind.complex() {
            None
        } else {
            let v = run_case(
                &handle,
                &params,
                &stream,
                kind,
                WMode::Complex,
                "known-3pm4i",
                n,
                true,
                false,
                None,
                false,
            );
            let only_w = run_case(
                &handle,
                &params,
                &stream,
                kind,
                WMode::Complex,
                "known-3pm4i",
                n,
                false,
                false,
                None,
                false,
            );
            print_run(&format!("{}_tight_V_complexW", kind.name()), &v);
            print_run(&format!("{}_tight_N_complexW", kind.name()), &only_w);
            let residual_v = residual(&a, n, &v);
            let delta = max_w_difference(&tight_v.w, &v.w);
            let nv = max_w_difference(&v.w, &only_w.w);
            println!("CHECK {}_complexW | residual={residual_v:.3e} split_vs_complex_W={delta:.3e} N_vs_V_W={nv:.3e} known_fixture={}",
                kind.name(), expected_known(&v));
            if !(v.status == "CUSOLVER_STATUS_SUCCESS"
                && only_w.status == "CUSOLVER_STATUS_SUCCESS"
                && v.info == 0
                && only_w.info == 0
                && residual_v <= kind.tol()
                && delta <= kind.tol()
                && nv <= kind.tol()
                && expected_known(&v))
            {
                failures += 1;
            }
            Some(v)
        };
        let _ = promoted;
        println!("CHECK {} | tight_residual={rv:.3e} padded_residual={rvp:.3e} N_vs_V_W={w_nv:.3e} tight_vs_padded_W={w_pad:.3e} known_fixture={known}",
            kind.name());
        if !(tight_v.status == "CUSOLVER_STATUS_SUCCESS"
            && tight_n.status == "CUSOLVER_STATUS_SUCCESS"
            && padded_v.status == "CUSOLVER_STATUS_SUCCESS"
            && padded_n.status == "CUSOLVER_STATUS_SUCCESS"
            && tight_v.info == 0
            && tight_n.info == 0
            && padded_v.info == 0
            && padded_n.info == 0
            && rv <= kind.tol()
            && rvp <= kind.tol()
            && w_nv <= kind.tol()
            && w_pad <= kind.tol()
            && known)
        {
            failures += 1;
        }
    }
    invalid_compute_probe(&handle, &params, &stream);
    host_lifetime_probe(&handle, &params, &stream);
    stream.synchronize().unwrap();
    println!("SUMMARY unexpected_case_failures={failures}");
    println!(
        "SYMBOLS cusolverDnXgeev+cusolverDnXgeev_bufferSize=resolved_by_successful_dynamic_calls"
    );
    if failures != 0 {
        std::process::exit(1);
    }
}
