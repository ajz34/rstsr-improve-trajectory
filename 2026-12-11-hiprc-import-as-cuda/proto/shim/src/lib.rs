//! PROTOTYPE: a crate named `cudarc` that forwards every path to
//! `hiprc::import_as_cuda`, so that a consumer's `cudarc::…` imports resolve
//! to HIP bindings through a cargo `[patch]` with no source change.
//!
//! Feasibility study only; not a published crate.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

pub use hiprc::import_as_cuda::*;

/// The underlying bindings, for consumers that `pub use cudarc;`.
pub use hiprc;
