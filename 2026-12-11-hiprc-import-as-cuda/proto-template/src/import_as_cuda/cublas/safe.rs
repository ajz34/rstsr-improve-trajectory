//! cudarc's `cublas::safe` names for `hipblas::safe`.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

pub use crate::hipblas::result::HipblasError as CublasError;
pub use crate::hipblas::safe::*;
pub use crate::hipblas::safe::HipBlas as CudaBlas;
