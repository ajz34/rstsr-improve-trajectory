//! cudarc's `cusolver::safe` names for `hipsolver::safe`.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

pub use crate::hipsolver::result::HipsolverError as CusolverError;
pub use crate::hipsolver::safe::HipsolverHandle as DnHandle;

// cudarc's name for the raw handle accessor.
impl DnHandle {
    pub fn cu(&self) -> super::sys::cusolverDnHandle_t {
        self.raw_handle()
    }
}

// cudarc derives `Debug` on its handles
impl core::fmt::Debug for DnHandle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DnHandle").field("handle", &self.raw_handle()).finish()
    }
}
