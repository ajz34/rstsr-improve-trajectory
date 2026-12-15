//! CUDA-named `sys` aliases of `hiptensor::sys`, generated; then the few
//! signatures that need a wrapper.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

include!("sys_gen.rs");

/// hipTensor reports the HIP runtime version where cuTENSOR reports the CUDA
/// runtime's; cudarc declares the result as `usize`.
pub unsafe fn cutensorGetCudartVersion() -> usize {
    unsafe { crate::hiptensor::sys::hiptensorGetHiprtVersion() as usize }
}
