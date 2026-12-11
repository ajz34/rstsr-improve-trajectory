//! Runs cudarc-shaped code (names from `cudarc::…`) on HIP through the
//! prototype, without any HIP-specific spelling on this side except the
//! architecture string hipRTC needs.
use cudarc::driver::{result as dr, sys, CudaContext, DevicePtr, DevicePtrMut};
use core::ffi::c_void;

const SRC: &str = r#"
extern "C" __global__ void axpy(int n, double a, const double* x, double* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = y[i] + a * x[i]; }
}
"#;

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> R<()> {
    let ctx = CudaContext::new(0)?;
    println!("device 0: {:?}, compute capability {:?}", ctx.name()?, ctx.compute_capability()?);
    let stream = ctx.default_stream();

    let n = 1usize << 20;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut dx = stream.alloc_zeros::<f64>(n)?;
    stream.memcpy_htod(&x, &mut dx)?;
    let mut dy = stream.alloc_zeros::<f64>(n)?;
    stream.memcpy_htod(&x, &mut dy)?;

    let opts = cudarc::nvrtc::CompileOptions { arch: Some("gfx1201"), ..Default::default() };
    let image = cudarc::nvrtc::compile_ptx_with_opts(SRC, opts).map_err(|e| format!("nvrtc: {e:?}"))?;
    let module = ctx.load_module(image).map_err(|e| format!("load_module: {e:?}"))?;
    let f = module.load_function("axpy").map_err(|e| format!("load_function: {e:?}"))?;
    println!("kernel loaded: {}", f.name());

    {
        let (mut n_i, mut a) = (n as i32, 2.0f64);
        let (mut px, _gx) = DevicePtr::<f64>::device_ptr(&dx, &stream);
        let (mut py, _gy) = DevicePtrMut::<f64>::device_ptr_mut(&mut dy, &stream);
        let mut args: Vec<*mut c_void> = vec![
            (&mut n_i as *mut i32).cast(),
            (&mut a as *mut f64).cast(),
            (&mut px as *mut *mut c_void).cast(),
            (&mut py as *mut *mut c_void).cast(),
        ];
        let block = 256u32;
        let grid = (n as u32 + block - 1) / block;
        unsafe { dr::launch_kernel(f.cu_function(), (grid, 1, 1), (block, 1, 1), 0, stream.cu_stream(), &mut args)? };
    }

    // cudarc-named event flags through the result tier
    let ev = dr::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)?;
    unsafe { dr::event::record(ev, stream.cu_stream())? };
    unsafe { dr::event::destroy(ev)? };
    stream.synchronize()?;

    let mut y = vec![0.0f64; n];
    stream.memcpy_dtoh(&dy, &mut y)?;
    let err = (0..n).map(|i| (y[i] - 3.0 * i as f64).abs()).fold(0.0f64, f64::max);
    println!("axpy max abs error: {err:e}");
    assert_eq!(err, 0.0, "axpy result");

    let blas = cudarc::cublas::CudaBlas::new(stream.clone()).map_err(|e| format!("cublas: {e:?}"))?;
    println!("cublas handle created: {}", !blas.handle().is_null());
    let dn = cudarc::cusolver::safe::DnHandle::new(stream.clone()).map_err(|e| format!("cusolver: {e:?}"))?;
    println!("cusolver handle created: {}", !dn.cu().is_null());
    println!("culib present: nvrtc={} cusolver={}", cudarc::nvrtc::is_culib_present(), cudarc::cusolver::is_culib_present());
    println!("nvrtc version: {:?}", unsafe {
        let (mut ma, mut mi) = (0i32, 0i32);
        cudarc::nvrtc::sys::nvrtcVersion(&mut ma, &mut mi).result()?;
        (ma, mi)
    });
    println!("OK");
    Ok(())
}
