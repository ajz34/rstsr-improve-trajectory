//! CUDA-named `sys` aliases of `hip::sys` (CUDA driver API), generated.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

include!("sys_gen.rs");

/// cudarc's compile-time CUDA version, used by consumers for feature gates.
/// HIP has no such number; the prototype reports the API level of the
/// selected ABI node as `0` ("unknown"), so version-gated code takes its
/// fallback paths. A production module needs an explicit policy here.
pub const CUDA_VERSION: u32 = 0;
