//! Coexistence probe: one downstream crate depending on BOTH devices.

// both device types resolve without collision: each crate's prelude is its own
use rstsr_cuda::prelude as cuda_prelude;
use rstsr_hip::DeviceHip;

/// The two device types are distinct nominal types (no trait/symbol clash).
pub fn device_names() -> (String, String) {
    let cuda_name = cuda_prelude::DeviceCuda::default();
    let hip: DeviceHip = Default::default();
    let _ = hip;
    (format!("{:?}", cuda_name.default_order()), format!("{:?}", hip.default_order()))
}

/// Each crate's `cudarc` re-export names a different backend module tree.
pub fn backend_modules() -> (&'static str, &'static str) {
    let _ = rstsr_cuda::cudarc::driver::sys::CUresult::CUDA_SUCCESS;
    let _ = rstsr_hip::cudarc::driver::sys::CUresult::HIP_SUCCESS;
    ("rstsr_cuda::cudarc = cudarc", "rstsr_hip::cudarc = hiprc::import_as_cuda")
}
