//! CUDA-named `sys` aliases of `hiprtc::sys`, generated; then the NVRTC-only
//! entries emulated on top of the HIP runtime.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

include!("sys_gen.rs");

use core::ffi::c_int;

fn current_device_arch_code() -> Option<i32> {
    let (mut major, mut minor) = (0i32, 0i32);
    let (ok_m, ok_n) = unsafe {
        (
            crate::hip::sys::hipDeviceGetAttribute(
                &mut major,
                crate::hip::sys::hipDeviceAttribute_t::hipDeviceAttributeComputeCapabilityMajor,
                0,
            ),
            crate::hip::sys::hipDeviceGetAttribute(
                &mut minor,
                crate::hip::sys::hipDeviceAttribute_t::hipDeviceAttributeComputeCapabilityMinor,
                0,
            ),
        )
    };
    (ok_m == crate::hip::sys::hipError_t::hipSuccess && ok_n == crate::hip::sys::hipError_t::hipSuccess)
        .then_some(10 * major + minor)
}

/// Not part of hipRTC: emulated with the current device's GCN generation
/// (`10 * major + minor`, the numbering NVRTC uses for `sm_`).
pub unsafe fn nvrtcGetNumSupportedArchs(num_archs: *mut c_int) -> nvrtcResult {
    if current_device_arch_code().is_none() {
        return nvrtcResult::HIPRTC_ERROR_INTERNAL_ERROR;
    }
    unsafe { *num_archs = 1 };
    nvrtcResult::HIPRTC_SUCCESS
}

/// Not part of hipRTC: see [`nvrtcGetNumSupportedArchs`].
pub unsafe fn nvrtcGetSupportedArchs(supported_archs: *mut c_int) -> nvrtcResult {
    match current_device_arch_code() {
        Some(code) => {
            unsafe { *supported_archs = code };
            nvrtcResult::HIPRTC_SUCCESS
        }
        None => nvrtcResult::HIPRTC_ERROR_INTERNAL_ERROR,
    }
}
