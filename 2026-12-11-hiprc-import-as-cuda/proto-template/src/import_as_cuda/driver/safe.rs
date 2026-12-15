//! cudarc's `driver::safe` names for the `hip::safe` types.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

pub use super::result::DriverError;
pub use crate::hip::safe::{
    DevicePtr, DevicePtrMut, DeviceSlice, ExternalMemory, HostSlice, LaunchArgs, LaunchConfig,
    MappedBuffer, PinnedHostSlice, Profiler, PushKernelArg, SyncOnDrop, UnifiedSlice, UnifiedView,
    UnifiedViewMut, ValidAsZeroBits, profiler_start, profiler_stop,
};
pub use crate::hip::safe::{
    HipContext as CudaContext, HipEvent as CudaEvent, HipFunction as CudaFunction,
    HipGraph as CudaGraph, HipModule as CudaModule, HipSlice as CudaSlice,
    HipStream as CudaStream, HipView as CudaView, HipViewMut as CudaViewMut,
};
pub use crate::types::DeviceRepr;

// Raw handle accessors under their cudarc names (hiprc spells them `hip_*`).
// Only names hiprc lacks can be added: an existing method cannot be overridden.
impl CudaStream {
    pub fn cu_stream(&self) -> super::sys::CUstream {
        self.hip_stream()
    }
}
impl CudaEvent {
    pub fn cu_event(&self) -> super::sys::CUevent {
        self.hip_event()
    }
}
impl CudaFunction {
    pub fn cu_function(&self) -> super::sys::CUfunction {
        self.hip_function()
    }
}
