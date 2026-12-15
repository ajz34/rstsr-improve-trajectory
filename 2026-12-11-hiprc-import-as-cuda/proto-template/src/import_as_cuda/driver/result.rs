//! cudarc's `driver::result` function signatures over `hip::result`.
//!
//! hiprc's `result` tier keeps the C-level `void *` signatures; these
//! adapters restore cudarc's `CUdeviceptr` / slice / flag-enum spellings.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

pub use crate::hip::result::HipError as DriverError;

// cudarc's inherent `.result()` on the status enum (hiprc's is a trait method)
impl sys::CUresult {
    pub fn result(self) -> Result<(), DriverError> {
        DriverError(self).result()
    }
}
use super::sys;
use crate::hip::result::HipErrorCheck;
use core::ffi::{c_uchar, c_uint, c_void};

pub unsafe fn malloc_async(stream: sys::CUstream, num_bytes: usize) -> Result<sys::CUdeviceptr, DriverError> {
    unsafe { crate::hip::result::malloc_async(stream, num_bytes) }
}
pub unsafe fn free_async(dptr: sys::CUdeviceptr, stream: sys::CUstream) -> Result<(), DriverError> {
    unsafe { crate::hip::result::free_async(dptr, stream) }
}
pub use crate::hip::result::{free_host, launch_cooperative_kernel, launch_kernel, malloc_host};

pub unsafe fn memset_d8_async(
    dptr: sys::CUdeviceptr,
    uc: c_uchar,
    num_bytes: usize,
    stream: sys::CUstream,
) -> Result<(), DriverError> {
    // cuMemsetD8 takes a byte, hipMemset an int used per byte: equal for 0..=255
    unsafe { crate::hip::result::memset_async(dptr, uc as i32, num_bytes, stream) }
}
pub unsafe fn memset_d8_sync(dptr: sys::CUdeviceptr, uc: c_uchar, num_bytes: usize) -> Result<(), DriverError> {
    unsafe { crate::hip::result::memset(dptr, uc as i32, num_bytes) }
}
pub unsafe fn memcpy_htod_async<T>(dst: sys::CUdeviceptr, src: &[T], stream: sys::CUstream) -> Result<(), DriverError> {
    unsafe { crate::hip::result::memcpy_htod_async(dst, src.as_ptr().cast(), core::mem::size_of_val(src), stream) }
}
pub unsafe fn memcpy_dtoh_async<T>(dst: &mut [T], src: sys::CUdeviceptr, stream: sys::CUstream) -> Result<(), DriverError> {
    unsafe { crate::hip::result::memcpy_dtoh_async(dst.as_mut_ptr().cast(), src, core::mem::size_of_val(dst), stream) }
}
pub unsafe fn memcpy_dtod_async(
    dst: sys::CUdeviceptr,
    src: sys::CUdeviceptr,
    num_bytes: usize,
    stream: sys::CUstream,
) -> Result<(), DriverError> {
    unsafe { crate::hip::result::memcpy_dtod_async(dst, src, num_bytes, stream) }
}

pub mod event {
    use super::*;

    pub fn create(flags: sys::CUevent_flags) -> Result<sys::CUevent, DriverError> {
        let mut event = core::mem::MaybeUninit::uninit();
        let status = unsafe { crate::hip::sys::hipEventCreateWithFlags(event.as_mut_ptr(), flags as c_uint) };
        status.result()?;
        Ok(unsafe { event.assume_init() })
    }
    pub unsafe fn record(event: sys::CUevent, stream: sys::CUstream) -> Result<(), DriverError> {
        unsafe { crate::hip::result::event::record(event, stream) }
    }
    pub unsafe fn destroy(event: sys::CUevent) -> Result<(), DriverError> {
        unsafe { crate::hip::result::event::destroy(event) }
    }
}

pub mod stream {
    use super::*;

    pub unsafe fn wait_event(
        stream: sys::CUstream,
        event: sys::CUevent,
        flags: sys::CUevent_wait_flags,
    ) -> Result<(), DriverError> {
        unsafe { crate::hip::result::stream::wait_event(stream, event, flags as c_uint) }
    }
    pub unsafe fn destroy(stream: sys::CUstream) -> Result<(), DriverError> {
        unsafe { crate::hip::result::stream::destroy(stream) }
    }
}

