//! `cudarc::runtime`: `sys` aliases only. hiprc folds the CUDA runtime API
//! into `hip`, so there is no separate `result` tier to alias.
#![allow(non_camel_case_types, non_upper_case_globals, non_snake_case, unused_imports, dead_code)]

pub mod sys;
