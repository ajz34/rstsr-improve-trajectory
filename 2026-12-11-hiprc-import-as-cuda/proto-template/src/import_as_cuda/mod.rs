//! CUDA-named aliases of the hiprc bindings: the surface of `cudarc` 0.19,
//! resolved to HIP by `use … as …` instead of regenerated FFI bindings.
//!
//! `sys` tiers are generated (`sys_gen.rs`, included by `sys.rs`), the
//! `safe`/`result` tiers are hand-written: aliases where hiprc already
//! mirrors cudarc, thin adapters where it does not.
//!
//! PROTOTYPE: computed for one ABI node (rocm-10020) and cudarc 0.19.10.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

pub mod types;

mod variant_consts;

#[cfg(feature = "hip")]
pub mod driver;
#[cfg(feature = "hip")]
pub mod runtime;
#[cfg(feature = "hipblas")]
pub mod cublas;
#[cfg(feature = "hipblaslt")]
pub mod cublaslt;
#[cfg(feature = "hipsolver")]
pub mod cusolver;
#[cfg(feature = "hipsparse")]
pub mod cusparse;
#[cfg(feature = "hiprand")]
pub mod curand;
#[cfg(feature = "hipfft")]
pub mod cufft;
#[cfg(feature = "hiptensor")]
pub mod cutensor;
#[cfg(feature = "hiprtc")]
pub mod nvrtc;
#[cfg(feature = "rccl")]
pub mod nccl;
