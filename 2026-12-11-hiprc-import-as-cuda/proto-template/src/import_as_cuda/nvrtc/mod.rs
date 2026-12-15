//! `cudarc::nvrtc`: hipRTC. `sys` names follow AMD's HIPIFY table; the
//! `result`/`safe` tiers are adapters, because hipRTC's API is narrower than
//! NVRTC's (code objects instead of PTX, no supported-arch query).
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

pub mod result;
pub mod safe;
pub mod sys;
pub use safe::*;

/// Whether the hipRTC library could be loaded.
pub fn is_culib_present() -> bool {
    unsafe { sys::is_culib_present() }
}
