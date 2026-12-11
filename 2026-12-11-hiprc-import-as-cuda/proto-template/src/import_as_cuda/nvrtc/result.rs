//! cudarc's `nvrtc::result` function signatures over `hiprtc`.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

use super::sys;
use core::ffi::{c_char, c_int, CStr};
use crate::hiprtc::result::HipRtcErrorCheck;
use std::ffi::CString;

/// A hipRTC status: hiprc's error type has cudarc's shape (`NvrtcError(pub nvrtcResult)`).
pub use crate::hiprtc::result::HipRtcError as NvrtcError;

// cudarc exposes `.result()` as an inherent method; hiprc as a trait method
// that has to be imported. The inherent one takes precedence for both styles.
impl sys::nvrtcResult {
    pub fn result(self) -> Result<(), NvrtcError> {
        crate::hiprtc::result::HipRtcError(self).result()
    }
}

pub fn create_program(src: &CStr, name: Option<&CStr>) -> Result<sys::nvrtcProgram, NvrtcError> {
    let mut prog = core::mem::MaybeUninit::uninit();
    unsafe {
        sys::nvrtcCreateProgram(
            prog.as_mut_ptr(),
            src.as_ptr(),
            name.map_or(core::ptr::null(), |n| n.as_ptr()),
            0,
            core::ptr::null(),
            core::ptr::null(),
        )
    }
    .result()?;
    Ok(unsafe { prog.assume_init() })
}

pub unsafe fn compile_program<O: Clone + Into<Vec<u8>>>(
    prog: sys::nvrtcProgram,
    options: &[O],
) -> Result<(), NvrtcError> {
    let owned: Vec<CString> = options
        .iter()
        .map(|o| CString::new(o.clone().into()).expect("nvrtc option contains a NUL byte"))
        .collect();
    let ptrs: Vec<*const c_char> = owned.iter().map(|o| o.as_ptr()).collect();
    let ptr = if ptrs.is_empty() { core::ptr::null() } else { ptrs.as_ptr() };
    unsafe { sys::nvrtcCompileProgram(prog, ptrs.len() as c_int, ptr) }.result()
}

pub unsafe fn destroy_program(prog: sys::nvrtcProgram) -> Result<(), NvrtcError> {
    let mut prog = prog;
    unsafe { sys::nvrtcDestroyProgram(&mut prog) }.result()
}

pub unsafe fn get_program_log(prog: sys::nvrtcProgram) -> Result<Vec<c_char>, NvrtcError> {
    let mut size = 0usize;
    unsafe { sys::nvrtcGetProgramLogSize(prog, &mut size) }.result()?;
    let mut log = vec![0 as c_char; size];
    if size > 0 {
        unsafe { sys::nvrtcGetProgramLog(prog, log.as_mut_ptr()) }.result()?;
    }
    Ok(log)
}
