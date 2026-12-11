//! `cudarc::driver`: the `hip` module split into cudarc's three tiers.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

pub mod result;
pub mod safe;
pub mod sys;
pub use safe::*;
