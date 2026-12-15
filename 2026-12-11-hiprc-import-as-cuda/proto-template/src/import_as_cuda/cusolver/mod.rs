//! `cudarc::cusolver`: `hipsolver` under cudarc's names.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

pub mod result;
pub mod safe;
pub mod sys;
pub use safe::*;

/// The loaded hipSOLVER library (cudarc's `cusolver::culib`).
pub fn culib() -> &'static ::libloading::Library {
    unsafe { crate::hipsolver::sys::lib() }
}

/// Whether the hipSOLVER library could be loaded.
pub fn is_culib_present() -> bool {
    unsafe { crate::hipsolver::sys::is_lib_present() }
}
