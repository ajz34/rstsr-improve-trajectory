//! cudarc's `nvrtc::safe` names.
//!
//! `Ptx` is hiprc's [`CodeObject`](crate::hip::safe::CodeObject): HIP loads
//! code objects, not PTX, so the image a kernel is compiled from is bytes.
//! [`compile_ptx_with_opts`] forwards the compiler options to hipRTC as
//! given; architecture names must already be HIP (`gfx…`) ones.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

use super::result::NvrtcError;
use std::ffi::CString;

pub use crate::hip::safe::CodeObject as Ptx;

impl Ptx {
    /// Code object from HIP C++ source.
    pub fn from_src<S: Into<String>>(src: S) -> Self {
        Ptx::Src(src.into())
    }
    /// Code object from precompiled bytes.
    pub fn from_binary(data: Vec<u8>) -> Self {
        Ptx::Bytes(data)
    }
    /// Code object from a code-object or fat-binary file.
    pub fn from_file<P: Into<std::path::PathBuf>>(path: P) -> Self {
        Ptx::File(path.into())
    }
    /// The source text; panics for bytes (as cudarc does for CUBIN).
    pub fn to_src(&self) -> String {
        match self {
            Ptx::Src(src) => src.clone(),
            Ptx::File(path) => std::fs::read_to_string(path).expect("Unable to read ptx from file."),
            Ptx::Bytes(_) => panic!("Cannot convert binary CUBIN data to string. Use from_src() or from_file() for PTX data."),
        }
    }
    /// The precompiled bytes, if this is not source or a path.
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Ptx::Bytes(bytes) => Some(bytes),
            _ => None,
        }
    }
}

/// cudarc's option set; the fields keep their meaning, the architecture is
/// spelled the HIP way.
#[derive(Debug, Clone, Default)]
pub struct CompileOptions {
    pub ftz: Option<bool>,
    pub prec_sqrt: Option<bool>,
    pub prec_div: Option<bool>,
    pub fmad: Option<bool>,
    pub options: Vec<String>,
    pub use_fast_math: Option<bool>,
    pub maxrregcount: Option<usize>,
    pub include_paths: Vec<String>,
    /// Target as hipRTC names it (`gfx942`, `gfx1100`, …), not `sm_XX`.
    pub arch: Option<&'static str>,
    /// Accepted for source compatibility; hipRTC takes no program name here.
    pub name: Option<String>,
}

/// Compilation failure: the status and the compiler log.
#[derive(Debug, Clone)]
pub enum CompileError {
    CreationError(NvrtcError),
    CompileError {
        nvrtc: NvrtcError,
        options: Vec<String>,
        log: CString,
    },
    GetPtxError(NvrtcError),
}

impl CompileOptions {
    fn build(&self) -> Vec<String> {
        let mut out = Vec::new();
        let flag = |out: &mut Vec<String>, name: &str, v: &Option<bool>| {
            if let Some(v) = v {
                out.push(format!("--{name}={v}"));
            }
        };
        flag(&mut out, "ftz", &self.ftz);
        flag(&mut out, "prec-sqrt", &self.prec_sqrt);
        flag(&mut out, "prec-div", &self.prec_div);
        flag(&mut out, "fmad", &self.fmad);
        if let Some(n) = self.maxrregcount {
            out.push(format!("--maxrregcount={n}"));
        }
        if self.use_fast_math == Some(true) {
            out.push("-ffast-math".to_string());
        }
        out.extend(self.include_paths.iter().map(|p| format!("-I{p}")));
        out.extend(self.options.iter().cloned());
        if let Some(arch) = self.arch {
            out.push(format!("--gpu-architecture={arch}"));
        }
        out
    }
}

/// Compiles HIP C++ `src` into a code object.
pub fn compile_ptx_with_opts<S: AsRef<str>>(
    src: S,
    opts: CompileOptions,
) -> Result<Ptx, CompileError> {
    let options = opts.build();
    crate::hiprtc::safe::compile_with_options(src.as_ref(), &options, &[])
        .map_err(|e| CompileError::CompileError {
            nvrtc: e.error,
            options: Vec::new(),
            log: CString::new(e.log.replace('\0', "")).unwrap_or_default(),
        })
}
