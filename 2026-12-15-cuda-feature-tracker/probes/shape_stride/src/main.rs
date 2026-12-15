//! Runtime shape/stride and dtype-form probe for the 2026-12-15 CUDA audit.
//!
//! Every case runs the same public-API expression on `DeviceCuda` and on
//! `DeviceOpenBLAS` (the BLAS device), printing `ok[...]`, `ERR[...]` or
//! `PANIC`. Run with `LD_LIBRARY_PATH` pointing at OpenBLAS and libcutensor.
//! This is evidence, not a test; the assertions live in the rstsr test suite.

use rstsr::cuda::prelude::DeviceCuda;
use rstsr::prelude::*;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[derive(Debug)]
struct E(String);

impl From<rstsr::prelude::rt::Error> for E {
    fn from(e: rstsr::prelude::rt::Error) -> Self {
        E(format!("{e}"))
    }
}

impl std::fmt::Display for E {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

macro_rules! hostvec {
    ($t:expr) => {{
        let t = &$t;
        let c = t.to_contig(RowMajor).into_owned();
        let n = c.layout().size();
        c.into_shape([n]).to_vec()
    }};
}

macro_rules! attempt {
    ($d:ident, $dev:expr, $body:expr) => {{
        let $d = &$dev;
        let r = catch_unwind(AssertUnwindSafe(|| -> Result<String, E> { $body }));
        match r {
            Ok(Ok(s)) => format!("ok[{s}]"),
            Ok(Err(e)) => format!("ERR[{e}]"),
            Err(_) => "PANIC".to_string(),
        }
    }};
}

fn main() {
    // Use `DeviceOpenBLAS` as the BLAS reference; CPU serial would do for core
    // ops (which share `feature_rayon/auto_impl`), OpenBLAS is what the parity
    // question names.
    let mut cuda = DeviceCuda::new(0);
    cuda.set_default_order(RowMajor);
    let mut blas = DeviceOpenBLAS::default();
    blas.set_default_order(RowMajor);

    println!("=== reductions / arg / scans ===");

    // 1. Middle axis of a rank-3 C-order array: this was the old B4 refusal.
    println!(
        "reduce_middle_axis_1      | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a: Tensor<f64, _, Ix3> = rt::asarray((exact(24, 3), [2, 3, 4], d)).into_dim::<Ix3>();
            Ok(format!("{:?}", hostvec!(rt::sum_axes_f(&a, 1)?)))
        }),
        attempt!(d, blas, {
            let a: Tensor<f64, _, Ix3> = rt::asarray((exact(24, 3), [2, 3, 4], d)).into_dim::<Ix3>();
            Ok(format!("{:?}", hostvec!(rt::sum_axes_f(&a, 1)?)))
        })
    );

    // 2. Contracted axes [0, 2] are two runs rather than one block.
    println!(
        "reduce_gapped_axes_0_2    | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a: Tensor<f64, _, Ix3> = rt::asarray((exact(24, 3), [2, 3, 4], d)).into_dim::<Ix3>();
            Ok(format!("{:?}", hostvec!(rt::sum_axes_f(&a, [0isize, 2])?)))
        }),
        attempt!(d, blas, {
            let a: Tensor<f64, _, Ix3> = rt::asarray((exact(24, 3), [2, 3, 4], d)).into_dim::<Ix3>();
            Ok(format!("{:?}", hostvec!(rt::sum_axes_f(&a, [0isize, 2])?)))
        })
    );

    // 3. Broadcast keep axis and broadcast contracted axis.
    println!(
        "reduce_broadcast_keep     | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::asarray((vec![1.0, 2.0, 3.0], [3usize], d));
            let bc = rt::broadcast_to(&base, vec![4usize, 3]);
            Ok(format!("{:?}", hostvec!(rt::sum_axes_f(&bc, 1)?)))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::asarray((vec![1.0, 2.0, 3.0], [3usize], d));
            let bc = rt::broadcast_to(&base, vec![4usize, 3]);
            Ok(format!("{:?}", hostvec!(rt::sum_axes_f(&bc, 1)?)))
        })
    );
    println!(
        "reduce_broadcast_contract | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::asarray((vec![1.0, 2.0, 3.0], [3usize], d));
            let bc = rt::broadcast_to(&base, vec![4usize, 3]);
            Ok(format!("{:?}", hostvec!(rt::sum_axes_f(&bc, 0)?)))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::asarray((vec![1.0, 2.0, 3.0], [3usize], d));
            let bc = rt::broadcast_to(&base, vec![4usize, 3]);
            Ok(format!("{:?}", hostvec!(rt::sum_axes_f(&bc, 0)?)))
        })
    );

    // 3b. Zero-size reductions (no elements along the contracted or kept axis).
    println!(
        "reduce_zero_contract      | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a: Tensor<f64, _, _> = rt::zeros(([2usize, 0usize], d));
            Ok(format!("shape={:?} vals={:?}", rt::sum_axes_f(&a, 1)?.shape(), hostvec!(rt::sum_axes_f(&a, 1)?)))
        }),
        attempt!(d, blas, {
            let a: Tensor<f64, _, _> = rt::zeros(([2usize, 0usize], d));
            Ok(format!("shape={:?} vals={:?}", rt::sum_axes_f(&a, 1)?.shape(), hostvec!(rt::sum_axes_f(&a, 1)?)))
        })
    );
    println!(
        "reduce_zero_keep          | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a: Tensor<f64, _, _> = rt::zeros(([0usize, 3usize], d));
            let out = rt::sum_axes_f(&a, 0)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)))
        }),
        attempt!(d, blas, {
            let a: Tensor<f64, _, _> = rt::zeros(([0usize, 3usize], d));
            let out = rt::sum_axes_f(&a, 0)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)))
        })
    );

    // 4. argmax: transposed full contraction (fast axis is axis 0, logical order is axis 1).
    println!(
        "argmax_transposed_full    | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::asarray((exact(6, 7), [3usize, 2], d)).into_dim::<Ix2>();
            let t = base.swapaxes(0, 1);
            Ok(format!("{:?}", rt::argmax_f(&t)?))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::asarray((exact(6, 7), [3usize, 2], d)).into_dim::<Ix2>();
            let t = base.swapaxes(0, 1);
            Ok(format!("{:?}", rt::argmax_f(&t)?))
        })
    );
    println!(
        "argmax_transposed_axis    | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::asarray((exact(6, 7), [3usize, 2], d)).into_dim::<Ix2>();
            let t = base.swapaxes(0, 1);
            Ok(format!("{:?}", hostvec!(rt::argmax_axes_f(&t, 1)?)))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::asarray((exact(6, 7), [3usize, 2], d)).into_dim::<Ix2>();
            let t = base.swapaxes(0, 1);
            Ok(format!("{:?}", hostvec!(rt::argmax_axes_f(&t, 1)?)))
        })
    );

    println!("=== manipulation ===");

    // diff on integer tensors: the test exclusion says the integer assignment
    // path is missing; check whether it compiles AND computes now.
    println!(
        "diff_i32                  | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 4, 6, 7, 12], [5usize], d));
            let out = rt::diff(&a, 0, 1, None, None);
            Ok(format!("{:?}", hostvec!(out)))
        }),
        attempt!(d, blas, {
            let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 4, 6, 7, 12], [5usize], d));
            let out = rt::diff(&a, 0, 1, None, None);
            Ok(format!("{:?}", hostvec!(out)))
        })
    );

    // cross with a rank-6 permuted view: five unsquashable non-cross axes.
    println!(
        "cross_rank_generic        | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::arange((0., 96., 1., d)).into_shape([2, 2, 2, 2, 2, 3]);
            let p = base.into_permute_dims((1, 0, 3, 2, 5, 4));
            let out = rt::cross(&p, &p, 4);
            Ok(format!("shape={:?}", out.shape()))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::arange((0., 96., 1., d)).into_shape([2, 2, 2, 2, 2, 3]);
            let p = base.into_permute_dims((1, 0, 3, 2, 5, 4));
            let out = rt::cross(&p, &p, 4);
            Ok(format!("shape={:?}", out.shape()))
        })
    );

    println!("=== vecdot ===");

    // 5. Stepped on both axes: no unit-stride run anywhere.
    println!(
        "vecdot_stepped_both_axes  | cuda={} | blas={}",
        attempt!(d, cuda, {
            let r = SliceI::new(None::<isize>, None::<isize>, Some(2isize));
            let a = rt::arange((0., 512. * 512., 1., d)).into_shape([512, 512]).into_dyn();
            let b = rt::arange((1., 512. * 512. + 1., 1., d)).into_shape([512, 512]).into_dyn();
            let out = rt::vecdot_f(a.i((r, r)), b.i((r, r)), 0)?;
            Ok(format!("{:?}", hostvec!(out)[..4].to_vec()))
        }),
        attempt!(d, blas, {
            let r = SliceI::new(None::<isize>, None::<isize>, Some(2isize));
            let a = rt::arange((0., 512. * 512., 1., d)).into_shape([512, 512]).into_dyn();
            let b = rt::arange((1., 512. * 512. + 1., 1., d)).into_shape([512, 512]).into_dyn();
            let out = rt::vecdot_f(a.i((r, r)), b.i((r, r)), 0)?;
            Ok(format!("{:?}", hostvec!(out)[..4].to_vec()))
        })
    );

    // 6. Gapped multi-axis contracted block ([0, 2] of a rank-3 C-order array).
    println!(
        "vecdot_gapped_block       | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a = rt::asarray((exact(24, 9), [2, 3, 4], d)).into_dyn();
            let b = rt::asarray((exact(24, 10), [2, 3, 4], d)).into_dyn();
            let axes = || (AxesIndex::Vec(vec![0isize, 2]), AxesIndex::Vec(vec![0isize, 2]));
            let out = rt::vecdot_f(&a, &b, axes())?;
            Ok(format!("{:?}", hostvec!(out)))
        }),
        attempt!(d, blas, {
            let a = rt::asarray((exact(24, 9), [2, 3, 4], d)).into_dyn();
            let b = rt::asarray((exact(24, 10), [2, 3, 4], d)).into_dyn();
            let axes = || (AxesIndex::Vec(vec![0isize, 2]), AxesIndex::Vec(vec![0isize, 2]));
            let out = rt::vecdot_f(&a, &b, axes())?;
            Ok(format!("{:?}", hostvec!(out)))
        })
    );

    // 7. Contracted blocks enumerated in different memory orders.
    println!(
        "vecdot_enum_mismatch      | cuda={} | blas={}",
        attempt!(d, cuda, {
            let (p, i, j) = (2usize, 2usize, 3usize);
            let ac = rt::asarray((exact(p * i * j, 17), [p, i, j], d)).into_dyn();
            let bj = rt::asarray((exact(p * j * i, 18), [p, j, i], d)).into_dyn();
            let bt = bj.swapaxes(1, 2);
            let axes = || (AxesIndex::Vec(vec![1isize, 2]), AxesIndex::Vec(vec![1isize, 2]));
            let out = rt::vecdot_f(&ac, &bt, axes())?;
            Ok(format!("{:?}", hostvec!(out)))
        }),
        attempt!(d, blas, {
            let (p, i, j) = (2usize, 2usize, 3usize);
            let ac = rt::asarray((exact(p * i * j, 17), [p, i, j], d)).into_dyn();
            let bj = rt::asarray((exact(p * j * i, 18), [p, j, i], d)).into_dyn();
            let bt = bj.swapaxes(1, 2);
            let axes = || (AxesIndex::Vec(vec![1isize, 2]), AxesIndex::Vec(vec![1isize, 2]));
            let out = rt::vecdot_f(&ac, &bt, axes())?;
            Ok(format!("{:?}", hostvec!(out)))
        })
    );

    // 8. Broadcast operands in vecdot (a [2,1,2] x b [1,2,2], contract axis 2).
    println!(
        "vecdot_broadcast_inputs   | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a = rt::asarray((exact(4, 11), [2, 1, 2], d)).into_dyn();
            let b = rt::asarray((exact(6, 12), [1, 3, 2], d)).into_dyn();
            let ab = rt::broadcast_to(&a, vec![2usize, 3, 2]);
            let bb = rt::broadcast_to(&b, vec![2usize, 3, 2]);
            let out = rt::vecdot_f(&ab, &bb, 2)?;
            Ok(format!("{:?}", hostvec!(out)))
        }),
        attempt!(d, blas, {
            let a = rt::asarray((exact(4, 11), [2, 1, 2], d)).into_dyn();
            let b = rt::asarray((exact(6, 12), [1, 3, 2], d)).into_dyn();
            let ab = rt::broadcast_to(&a, vec![2usize, 3, 2]);
            let bb = rt::broadcast_to(&b, vec![2usize, 3, 2]);
            let out = rt::vecdot_f(&ab, &bb, 2)?;
            Ok(format!("{:?}", hostvec!(out)))
        })
    );

    // 9. Complex vecdot: does CUDA conjugate the first argument like the CPU?
    println!(
        "vecdot_complex_conj       | cuda={} | blas={}",
        attempt!(d, cuda, {
            use num::Complex;
            let a = vec![Complex::new(1.0, 1.0), Complex::new(2.0, -1.0), Complex::new(0.0, 3.0)];
            let b = vec![Complex::new(1.0, 0.0), Complex::new(0.0, 2.0), Complex::new(3.0, -1.0)];
            let ta: Tensor<Complex<f64>, _, _> = rt::asarray((a, [3usize], d));
            let tb: Tensor<Complex<f64>, _, _> = rt::asarray((b, [3usize], d));
            let out = rt::vecdot(&ta, &tb, 0);
            Ok(format!("{:?}", out.to_scalar()))
        }),
        attempt!(d, blas, {
            use num::Complex;
            let a = vec![Complex::new(1.0, 1.0), Complex::new(2.0, -1.0), Complex::new(0.0, 3.0)];
            let b = vec![Complex::new(1.0, 0.0), Complex::new(0.0, 2.0), Complex::new(3.0, -1.0)];
            let ta: Tensor<Complex<f64>, _, _> = rt::asarray((a, [3usize], d));
            let tb: Tensor<Complex<f64>, _, _> = rt::asarray((b, [3usize], d));
            let out = rt::vecdot(&ta, &tb, 0);
            Ok(format!("{:?}", hostvec!(out)))
        })
    );

    // 9a. Broadcast operand/output layouts from the shared `test_vecdot` cases.
    println!(
        "vecdot_basic_operand_bcast| cuda={} | blas={}",
        attempt!(d, cuda, {
            let a = rt::arange((6., d)).into_shape([2, 3]).into_dyn();
            let b = rt::arange((3., d)).into_shape([1, 3]).into_dyn();
            let out = rt::vecdot_f(&a, &b, None)?;
            Ok(format!("{:?}", hostvec!(out)))
        }),
        attempt!(d, blas, {
            let a = rt::arange((6., d)).into_shape([2, 3]).into_dyn();
            let b = rt::arange((3., d)).into_shape([1, 3]).into_dyn();
            let out = rt::vecdot_f(&a, &b, None)?;
            Ok(format!("{:?}", hostvec!(out)))
        })
    );
    println!(
        "vecdot_shared_broadcast   | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a = rt::arange((4., d)).into_shape([2, 1, 2]).into_dyn();
            let b = rt::arange((4., d)).into_shape([1, 2, 2]).into_dyn();
            let out = rt::vecdot_f(&a, &b, None)?;
            Ok(format!("{:?}", hostvec!(out)))
        }),
        attempt!(d, blas, {
            let a = rt::arange((4., d)).into_shape([2, 1, 2]).into_dyn();
            let b = rt::arange((4., d)).into_shape([1, 2, 2]).into_dyn();
            let out = rt::vecdot_f(&a, &b, None)?;
            Ok(format!("{:?}", hostvec!(out)))
        })
    );

    // 9a1. The rest of the shared `test_vecdot` cases: non-contiguous columns,
    //      2-D full contraction (i32), and the empty i32 product.
    println!(
        "vecdot_shared_non_contig | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a = rt::arange((12., d)).into_shape([3, 4]).into_dyn();
            let b = rt::arange((8., 20., d)).into_shape([3, 4]).into_dyn();
            let r = SliceI::new(None::<isize>, None::<isize>, Some(2isize));
            let out = rt::vecdot_f(a.i((.., r)), b.i((.., r)), None)?;
            Ok(format!("{:?}", hostvec!(out)))
        }),
        attempt!(d, blas, {
            let a = rt::arange((12., d)).into_shape([3, 4]).into_dyn();
            let b = rt::arange((8., 20., d)).into_shape([3, 4]).into_dyn();
            let r = SliceI::new(None::<isize>, None::<isize>, Some(2isize));
            let out = rt::vecdot_f(a.i((.., r)), b.i((.., r)), None)?;
            Ok(format!("{:?}", hostvec!(out)))
        })
    );
    println!(
        "vecdot_shared_i32_full   | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2, 3, 4], [2usize, 2], d)).into_dyn();
            let b: Tensor<i32, _, _> = rt::asarray((vec![5i32, 6, 7, 8], [2usize, 2], d)).into_dyn();
            Ok(format!("{:?}", rt::vecdot_f(&a, &b, [0isize, 1])?.to_scalar()))
        }),
        attempt!(d, blas, {
            let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2, 3, 4], [2usize, 2], d)).into_dyn();
            let b: Tensor<i32, _, _> = rt::asarray((vec![5i32, 6, 7, 8], [2usize, 2], d)).into_dyn();
            Ok(format!("{:?}", rt::vecdot_f(&a, &b, [0isize, 1])?.to_scalar()))
        })
    );
    println!(
        "vecdot_shared_empty_i32  | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a: Tensor<i32, _, _> = rt::zeros(([0usize], d));
            let b: Tensor<i32, _, _> = rt::zeros(([0usize], d));
            let out = rt::vecdot_f(&a, &b, None)?;
            Ok(format!("shape={:?} val={:?}", out.shape(), out.to_scalar()))
        }),
        attempt!(d, blas, {
            let a: Tensor<i32, _, _> = rt::zeros(([0usize], d));
            let b: Tensor<i32, _, _> = rt::zeros(([0usize], d));
            let out = rt::vecdot_f(&a, &b, None)?;
            Ok(format!("shape={:?} val={:?}", out.shape(), out.to_scalar()))
        })
    );

    // 9a1b. Zero-length contraction with a non-empty output ([2, 0] x [2, 0] -> [2]).
    println!(
        "vecdot_zero_contract_2d  | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a: Tensor<i32, _, _> = rt::zeros(([2usize, 0usize], d));
            let b: Tensor<i32, _, _> = rt::zeros(([2usize, 0usize], d));
            let out = rt::vecdot_f(&a, &b, 1)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)))
        }),
        attempt!(d, blas, {
            let a: Tensor<i32, _, _> = rt::zeros(([2usize, 0usize], d));
            let b: Tensor<i32, _, _> = rt::zeros(([2usize, 0usize], d));
            let out = rt::vecdot_f(&a, &b, 1)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)))
        })
    );

    // 9a2. f16 / bf16 vecdot: `CudaDType` includes them, the kernel is a scalar C
    //      template that shuffles `@T@` — check whether the bound over-promises.
    println!(
        "vecdot_1d_f16             | cuda={} | blas={}",
        attempt!(d, cuda, {
            use half::f16;
            let a: Tensor<f16, _, _> = rt::asarray((vec![f16::from_f32(1.0), f16::from_f32(2.0)], [2usize], d));
            let b: Tensor<f16, _, _> = rt::asarray((vec![f16::from_f32(3.0), f16::from_f32(4.0)], [2usize], d));
            Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
        }),
        attempt!(d, blas, {
            use half::f16;
            let a: Tensor<f16, _, _> = rt::asarray((vec![f16::from_f32(1.0), f16::from_f32(2.0)], [2usize], d));
            let b: Tensor<f16, _, _> = rt::asarray((vec![f16::from_f32(3.0), f16::from_f32(4.0)], [2usize], d));
            Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
        })
    );
    println!(
        "vecdot_1d_bf16            | cuda={} | blas={}",
        attempt!(d, cuda, {
            use half::bf16;
            let a: Tensor<bf16, _, _> = rt::asarray((vec![bf16::from_f32(1.0), bf16::from_f32(2.0)], [2usize], d));
            let b: Tensor<bf16, _, _> = rt::asarray((vec![bf16::from_f32(3.0), bf16::from_f32(4.0)], [2usize], d));
            Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
        }),
        attempt!(d, blas, {
            use half::bf16;
            let a: Tensor<bf16, _, _> = rt::asarray((vec![bf16::from_f32(1.0), bf16::from_f32(2.0)], [2usize], d));
            let b: Tensor<bf16, _, _> = rt::asarray((vec![bf16::from_f32(3.0), bf16::from_f32(4.0)], [2usize], d));
            Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
        })
    );

    // 9a3. Long f16/bf16 vecdot: forces LANES > 32, i.e. the cross-warp stage
    //      and the shared-memory buffer in the kernel template.
    for (label, kind) in [("f16", 0), ("bf16", 1)] {
        println!(
            "vecdot_long_{:<13} | cuda={} | blas={}",
            label,
            match kind {
                0 => attempt!(d, cuda, {
                    use half::f16;
                    let a: Tensor<f16, _, _> = rt::asarray((vec![f16::from_f32(1.0); 100], [100usize], d));
                    let b: Tensor<f16, _, _> = rt::asarray((vec![f16::from_f32(2.0); 100], [100usize], d));
                    Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
                }),
                _ => attempt!(d, cuda, {
                    use half::bf16;
                    let a: Tensor<bf16, _, _> = rt::asarray((vec![bf16::from_f32(1.0); 100], [100usize], d));
                    let b: Tensor<bf16, _, _> = rt::asarray((vec![bf16::from_f32(2.0); 100], [100usize], d));
                    Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
                }),
            },
            match kind {
                0 => attempt!(d, blas, {
                    use half::f16;
                    let a: Tensor<f16, _, _> = rt::asarray((vec![f16::from_f32(1.0); 100], [100usize], d));
                    let b: Tensor<f16, _, _> = rt::asarray((vec![f16::from_f32(2.0); 100], [100usize], d));
                    Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
                }),
                _ => attempt!(d, blas, {
                    use half::bf16;
                    let a: Tensor<bf16, _, _> = rt::asarray((vec![bf16::from_f32(1.0); 100], [100usize], d));
                    let b: Tensor<bf16, _, _> = rt::asarray((vec![bf16::from_f32(2.0); 100], [100usize], d));
                    Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
                }),
            }
        );
    }

    // 9b. vecdot on plain 1-D f64 / f32 / i32 (the kernel's working dtypes).
    for (label, kind) in [("f64", 0), ("f32", 1), ("i32", 2)] {
        println!(
            "vecdot_1d_{:<15} | cuda={} | blas={}",
            label,
            match kind {
                0 => attempt!(d, cuda, {
                    let a: Tensor<f64, _, _> = rt::asarray((vec![1.0, 2.0, 3.0], [3usize], d));
                    let b: Tensor<f64, _, _> = rt::asarray((vec![4.0, 5.0, 6.0], [3usize], d));
                    Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
                }),
                1 => attempt!(d, cuda, {
                    let a: Tensor<f32, _, _> = rt::asarray((vec![1.0f32, 2.0, 3.0], [3usize], d));
                    let b: Tensor<f32, _, _> = rt::asarray((vec![4.0f32, 5.0, 6.0], [3usize], d));
                    Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
                }),
                _ => attempt!(d, cuda, {
                    let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2, 3], [3usize], d));
                    let b: Tensor<i32, _, _> = rt::asarray((vec![4i32, 5, 6], [3usize], d));
                    Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
                }),
            },
            match kind {
                0 => attempt!(d, blas, {
                    let a: Tensor<f64, _, _> = rt::asarray((vec![1.0, 2.0, 3.0], [3usize], d));
                    let b: Tensor<f64, _, _> = rt::asarray((vec![4.0, 5.0, 6.0], [3usize], d));
                    Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
                }),
                1 => attempt!(d, blas, {
                    let a: Tensor<f32, _, _> = rt::asarray((vec![1.0f32, 2.0, 3.0], [3usize], d));
                    let b: Tensor<f32, _, _> = rt::asarray((vec![4.0f32, 5.0, 6.0], [3usize], d));
                    Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
                }),
                _ => attempt!(d, blas, {
                    let a: Tensor<i32, _, _> = rt::asarray((vec![1i32, 2, 3], [3usize], d));
                    let b: Tensor<i32, _, _> = rt::asarray((vec![4i32, 5, 6], [3usize], d));
                    Ok(format!("{:?}", rt::vecdot_f(&a, &b, 0)?.to_scalar()))
                }),
            }
        );
    }

    // 10. Complex trace (diagonal view + sum over a single axis).
    println!(
        "trace_complex             | cuda={} | blas={}",
        attempt!(d, cuda, {
            use num::Complex;
            let vals: Vec<Complex<f64>> =
                (0..9).map(|k| Complex::new(k as f64, (k as f64) * 0.5)).collect();
            let a: Tensor<Complex<f64>, _, Ix2> = rt::asarray((vals, [3usize, 3], d)).into_dim::<Ix2>();
            Ok(format!("{:?}", rt::trace_f(&a, ())?.to_scalar()))
        }),
        attempt!(d, blas, {
            use num::Complex;
            let vals: Vec<Complex<f64>> =
                (0..9).map(|k| Complex::new(k as f64, (k as f64) * 0.5)).collect();
            let a: Tensor<Complex<f64>, _, Ix2> = rt::asarray((vals, [3usize, 3], d)).into_dim::<Ix2>();
            Ok(format!("{:?}", rt::trace_f(&a, ())?.to_scalar()))
        })
    );

    println!("=== matmul ===");

    // 11. Batch rank 17. Integer matmul can only take the naive driver, whose
    //     RANK_MAX is 16; f64 may be served by cuBLAS before the naive refusal.
    println!(
        "matmul_batch_rank17_i32   | cuda={} | blas={}",
        attempt!(d, cuda, {
            let mut sa = vec![1usize; 17];
            sa.extend([2usize, 3]);
            let mut sb = vec![1usize; 17];
            sb.extend([3usize, 4]);
            let a: Tensor<i32, _, IxD> = rt::asarray((vec![1i32; 6], sa, d));
            let b: Tensor<i32, _, IxD> = rt::asarray((vec![2i32; 12], sb, d));
            let out = rt::matmul_f(&a, &b)?;
            Ok(format!("shape={:?}", out.shape()))
        }),
        attempt!(d, blas, {
            let mut sa = vec![1usize; 17];
            sa.extend([2usize, 3]);
            let mut sb = vec![1usize; 17];
            sb.extend([3usize, 4]);
            let a: Tensor<i32, _, IxD> = rt::asarray((vec![1i32; 6], sa, d));
            let b: Tensor<i32, _, IxD> = rt::asarray((vec![2i32; 12], sb, d));
            let out = rt::matmul_f(&a, &b)?;
            Ok(format!("shape={:?}", out.shape()))
        })
    );
    println!(
        "matmul_batch_rank17_f64   | cuda={} | blas={}",
        attempt!(d, cuda, {
            let mut sa = vec![1usize; 17];
            sa.extend([2usize, 3]);
            let mut sb = vec![1usize; 17];
            sb.extend([3usize, 4]);
            let a: Tensor<f64, _, IxD> = rt::asarray((vec![1.0; 6], sa, d));
            let b: Tensor<f64, _, IxD> = rt::asarray((vec![2.0; 12], sb, d));
            let out = rt::matmul_f(&a, &b)?;
            Ok(format!("shape={:?}", out.shape()))
        }),
        attempt!(d, blas, {
            let mut sa = vec![1usize; 17];
            sa.extend([2usize, 3]);
            let mut sb = vec![1usize; 17];
            sb.extend([3usize, 4]);
            let a: Tensor<f64, _, IxD> = rt::asarray((vec![1.0; 6], sa, d));
            let b: Tensor<f64, _, IxD> = rt::asarray((vec![2.0; 12], sb, d));
            let out = rt::matmul_f(&a, &b)?;
            Ok(format!("shape={:?}", out.shape()))
        })
    );

    // 12. Stepped matrix axes (stride 2 on both), batched.
    println!(
        "matmul_stepped_batched    | cuda={} | blas={}",
        attempt!(d, cuda, {
            let r = SliceI::new(None::<isize>, None::<isize>, Some(2isize));
            let a: Tensor<f64, _, _> = rt::arange((0., 2. * 6. * 8., 1., d)).into_shape([2, 6, 8]);
            let b: Tensor<f64, _, _> = rt::arange((0., 4. * 6., 1., d)).into_shape([4, 6]);
            let out = rt::matmul_f(&a.i((.., r, r)), &b)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..6].to_vec()))
        }),
        attempt!(d, blas, {
            let r = SliceI::new(None::<isize>, None::<isize>, Some(2isize));
            let a: Tensor<f64, _, _> = rt::arange((0., 2. * 6. * 8., 1., d)).into_shape([2, 6, 8]);
            let b: Tensor<f64, _, _> = rt::arange((0., 4. * 6., 1., d)).into_shape([4, 6]);
            let out = rt::matmul_f(&a.i((.., r, r)), &b)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..6].to_vec()))
        })
    );

    // 13. Broadcast batch axis (stride 0).
    println!(
        "matmul_broadcast_batch    | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::asarray((exact(12, 13), [3usize, 4], d)).into_dim::<Ix2>();
            let b: Tensor<f64, _, _> = rt::asarray((exact(20, 14), [4usize, 5], d)).into_dim::<Ix2>();
            let a = rt::broadcast_to(&base, vec![2usize, 3, 4]);
            let out = rt::matmul_f(&a, &b)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..4].to_vec()))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::asarray((exact(12, 13), [3usize, 4], d)).into_dim::<Ix2>();
            let b: Tensor<f64, _, _> = rt::asarray((exact(20, 14), [4usize, 5], d)).into_dim::<Ix2>();
            let a = rt::broadcast_to(&base, vec![2usize, 3, 4]);
            let out = rt::matmul_f(&a, &b)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..4].to_vec()))
        })
    );

    println!("=== tensordot ===");

    // 14. Non-contiguous (transposed) operand.
    println!(
        "tensordot_transposed_view | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::asarray((exact(20, 15), [4usize, 5], d)).into_dim::<Ix2>();
            let at = base.swapaxes(0, 1); // [5, 4]
            let b: Tensor<f64, _, _> = rt::asarray((exact(24, 16), [4usize, 6], d)).into_dim::<Ix2>();
            let out = rt::tensordot_f(&at, &b, 1)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..4].to_vec()))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::asarray((exact(20, 15), [4usize, 5], d)).into_dim::<Ix2>();
            let at = base.swapaxes(0, 1); // [5, 4]
            let b: Tensor<f64, _, _> = rt::asarray((exact(24, 16), [4usize, 6], d)).into_dim::<Ix2>();
            let out = rt::tensordot_f(&at, &b, 1)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..4].to_vec()))
        })
    );

    // 15. tensordot with an offset (non-zero base pointer) input view.
    println!(
        "tensordot_offset_view     | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::arange((0., 5. * 6., 1., d)).into_shape([5, 6]);
            let a = base.i(1..); // [4, 6], offset 6
            let b: Tensor<f64, _, _> = rt::asarray((exact(24, 18), [6usize, 4], d)).into_dim::<Ix2>();
            let out = rt::tensordot_f(&a, &b, 1)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..4].to_vec()))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::arange((0., 5. * 6., 1., d)).into_shape([5, 6]);
            let a = base.i(1..); // [4, 6], offset 6
            let b: Tensor<f64, _, _> = rt::asarray((exact(24, 18), [6usize, 4], d)).into_dim::<Ix2>();
            let out = rt::tensordot_f(&a, &b, 1)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..4].to_vec()))
        })
    );

    // 15b. tensordot with a negative-stride (flipped) operand: cuTENSOR's
    //      descriptor refuses negative strides; BLAS handles them.
    println!(
        "tensordot_negative_stride | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::asarray((exact(12, 15), [3usize, 4], d)).into_dim::<Ix2>();
            let a = rt::flip(&base, 0);
            let b: Tensor<f64, _, _> = rt::asarray((exact(20, 16), [4usize, 5], d)).into_dim::<Ix2>();
            let out = rt::tensordot_f(&a, &b, 1)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..4].to_vec()))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::asarray((exact(12, 15), [3usize, 4], d)).into_dim::<Ix2>();
            let a = rt::flip(&base, 0);
            let b: Tensor<f64, _, _> = rt::asarray((exact(20, 16), [4usize, 5], d)).into_dim::<Ix2>();
            let out = rt::tensordot_f(&a, &b, 1)?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..4].to_vec()))
        })
    );

    // 15c. CUDA einsum: NoOptimize with 3 operands (allowed) and 4 operands
    //      (refused). The BLAS device has no einsum entry, so only CUDA runs.
    let cuda_einsum = |n_ops: usize| -> String {
        let r = catch_unwind(AssertUnwindSafe(|| -> Result<String, E> {
            let a: Tensor<f64, _, _> = rt::asarray((exact(4, 1), [2usize, 2], &cuda)).into_dim::<Ix2>();
            let b: Tensor<f64, _, _> = rt::asarray((exact(4, 2), [2usize, 2], &cuda)).into_dim::<Ix2>();
            let c: Tensor<f64, _, _> = rt::asarray((exact(4, 3), [2usize, 2], &cuda)).into_dim::<Ix2>();
            let e: Tensor<f64, _, _> = rt::asarray((exact(4, 4), [2usize, 2], &cuda)).into_dim::<Ix2>();
            let out = if n_ops == 3 {
                rt::cuda::einsum_f("ij,jk,kl->il", (&a, &b, &c), false, None)?
            } else {
                rt::cuda::einsum_f("ij,jk,kl,lm->im", (&a, &b, &c, &e), false, None)?
            };
            Ok(format!("shape={:?}", out.shape()))
        }));
        match r {
            Ok(Ok(s)) => format!("ok[{s}]"),
            Ok(Err(e)) => format!("ERR[{e}]"),
            Err(_) => "PANIC".into(),
        }
    };
    println!("einsum_noopt_3_operands   | cuda={}", cuda_einsum(3));
    println!("einsum_noopt_4_operands   | cuda={}", cuda_einsum(4));

    // 15d. trace on a stacked [2,3,3] tensor: diagonal view [2,3] has strides
    //      [9,4] over the last two axes -> summing the last axis has contracted
    //      step 4 and output step 9.  (2-D trace sums to a scalar and works.)
    println!(
        "trace_stacked_f64         | cuda={} | blas={}",
        attempt!(d, cuda, {
            let a: Tensor<f64, _, _> = rt::asarray((exact(18, 1), [2usize, 3, 3], d));
            let out = rt::trace(&a, ());
            Ok(format!("vals={:?}", hostvec!(out)))
        }),
        attempt!(d, blas, {
            let a: Tensor<f64, _, _> = rt::asarray((exact(18, 1), [2usize, 3, 3], d));
            let out = rt::trace(&a, ());
            Ok(format!("vals={:?}", hostvec!(out)))
        })
    );
    println!(
        "trace_stacked_c64         | cuda={} | blas={}",
        attempt!(d, cuda, {
            use num::Complex;
            let vals: Vec<Complex<f64>> = (0..18).map(|i| Complex::new(i as f64, 1.0)).collect();
            let a: Tensor<Complex<f64>, _, _> = rt::asarray((vals, [2usize, 3, 3], d));
            let out = rt::trace(&a, ());
            Ok(format!("vals={:?}", hostvec!(out)))
        }),
        attempt!(d, blas, {
            use num::Complex;
            let vals: Vec<Complex<f64>> = (0..18).map(|i| Complex::new(i as f64, 1.0)).collect();
            let a: Tensor<Complex<f64>, _, _> = rt::asarray((vals, [2usize, 3, 3], d));
            let out = rt::trace(&a, ());
            Ok(format!("vals={:?}", hostvec!(out)))
        })
    );

    println!("=== linalg shape/stride ===");

    // 16. cholesky on a strided view of an identity matrix (SPD).
    println!(
        "cholesky_strided_view     | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::eye((8usize, d)).into_dim::<Ix2>();
            let s = || SliceI::new(Some(0), Some(8), Some(2));
            let a = base.i((s(), s()));
            let out = rt::linalg::cholesky_f(a.view())?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..8].to_vec()))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::eye((8usize, d)).into_dim::<Ix2>();
            let s = || SliceI::new(Some(0), Some(8), Some(2));
            let a = base.i((s(), s()));
            let out = rt::linalg::cholesky_f(a.view())?;
            Ok(format!("shape={:?} vals={:?}", out.shape(), hostvec!(out)[..8].to_vec()))
        })
    );

    // 17. eigh on a transposed/offset strided view (diagonal matrix).
    println!(
        "eigh_transposed_offset    | cuda={} | blas={}",
        attempt!(d, cuda, {
            let base: Tensor<f64, _, _> = rt::eye((6usize, d)).into_dim::<Ix2>();
            let s = || SliceI::new(Some(0), Some(6), Some(2));
            let sv = base.i((s(), s()));
            let a = sv.swapaxes(0, 1);
            let out = rt::linalg::eigh_f(a.view())?;
            Ok(format!("w={:?}", hostvec!(out.eigenvalues)))
        }),
        attempt!(d, blas, {
            let base: Tensor<f64, _, _> = rt::eye((6usize, d)).into_dim::<Ix2>();
            let s = || SliceI::new(Some(0), Some(6), Some(2));
            let sv = base.i((s(), s()));
            let a = sv.swapaxes(0, 1);
            let out = rt::linalg::eigh_f(a.view())?;
            Ok(format!("w={:?}", hostvec!(out.eigenvalues)))
        })
    );

    // 18. svd on a strided view.
    println!(
        "svd_strided_view          | cuda={} | blas={}",
        attempt!(d, cuda, {
            let r = SliceI::new(None::<isize>, None::<isize>, Some(2isize));
            let base: Tensor<f64, _, _> = rt::arange((0., 8. * 10., 1., d)).into_shape([8, 10]);
            let out = rt::linalg::svd_f((base.i((r, r)), false))?;
            Ok(format!("s={:?}", hostvec!(out.s)))
        }),
        attempt!(d, blas, {
            let r = SliceI::new(None::<isize>, None::<isize>, Some(2isize));
            let base: Tensor<f64, _, _> = rt::arange((0., 8. * 10., 1., d)).into_shape([8, 10]);
            let out = rt::linalg::svd_f((base.i((r, r)), false))?;
            Ok(format!("s={:?}", hostvec!(out.s)))
        })
    );

    println!("=== linalg driver options ===");

    // 19. svd: default and explicit drivers.
    for drv in ["gesvd", "gesdd"] {
        println!(
            "svd_driver_{:<10}    | cuda={} | blas={}",
            drv,
            attempt!(d, cuda, {
                let a: Tensor<f64, _, _> = rt::asarray((exact(12, 21), [3usize, 4], d)).into_dim::<Ix2>();
                let args = rt::linalg::SVDArgs::default().a(a.view()).driver(drv).build()?;
                let out = rt::linalg::svd_f(args)?;
                Ok(format!("s={:?}", hostvec!(out.s)))
            }),
            attempt!(d, blas, {
                let a: Tensor<f64, _, _> = rt::asarray((exact(12, 21), [3usize, 4], d)).into_dim::<Ix2>();
                let args = rt::linalg::SVDArgs::default().a(a.view()).driver(drv).build()?;
                let out = rt::linalg::svd_f(args)?;
                Ok(format!("s={:?}", hostvec!(out.s)))
            })
        );
    }

    // 20. eigh: default and explicit drivers.
    for drv in ["evd", "ev"] {
        println!(
            "eigh_driver_{:<9}    | cuda={} | blas={}",
            drv,
            attempt!(d, cuda, {
                let a: Tensor<f64, _, _> = rt::asarray((exact(12, 22), [3usize, 4], d)).into_dim::<Ix2>();
                let _ = a;
                // symmetric 3x3 matrix
                let s: Tensor<f64, _, Ix2> =
                    rt::asarray((vec![2.0, 0.3, 0.1, 0.3, 3.0, 0.2, 0.1, 0.2, 4.0], [3usize, 3], d)).into_dim::<Ix2>();
                let args = rt::linalg::EighArgs::default().a(s.view()).driver(drv).build()?;
                let out = rt::linalg::eigh_f(args)?;
                Ok(format!("w={:?}", hostvec!(out.eigenvalues)))
            }),
            attempt!(d, blas, {
                let s: Tensor<f64, _, Ix2> =
                    rt::asarray((vec![2.0, 0.3, 0.1, 0.3, 3.0, 0.2, 0.1, 0.2, 4.0], [3usize, 3], d)).into_dim::<Ix2>();
                let args = rt::linalg::EighArgs::default().a(s.view()).driver(drv).build()?;
                let out = rt::linalg::eigh_f(args)?;
                Ok(format!("w={:?}", hostvec!(out.eigenvalues)))
            })
        );
    }

    // 21. Complex Hermitian ldl/solve_symmetric: route gate (CUDA >= 13.4 Xhetrf).
    println!(
        "ldl_complex_hermitian     | cuda={} | blas={}",
        attempt!(d, cuda, {
            use num::Complex;
            let a: Tensor<Complex<f64>, _, Ix2> = rt::asarray((
                vec![
                    Complex::new(2.0, 0.0),
                    Complex::new(0.5, -0.5),
                    Complex::new(0.5, 0.5),
                    Complex::new(3.0, 0.0),
                ],
                [2usize, 2],
                d,
            ))
            .into_dim::<Ix2>();
            let out = rt::linalg::ldl_f(a.view())?;
            Ok(format!("{:?}", hostvec!(out.lu)))
        }),
        attempt!(d, blas, {
            use num::Complex;
            let a: Tensor<Complex<f64>, _, Ix2> = rt::asarray((
                vec![
                    Complex::new(2.0, 0.0),
                    Complex::new(0.5, -0.5),
                    Complex::new(0.5, 0.5),
                    Complex::new(3.0, 0.0),
                ],
                [2usize, 2],
                d,
            ))
            .into_dim::<Ix2>();
            let out = rt::linalg::ldl_f(a.view())?;
            Ok(format!("{:?}", hostvec!(out.lu)))
        })
    );
}

/// Deterministic exact values (integers stored as `f64`).
fn exact(n: usize, seed: usize) -> Vec<f64> {
    (0..n).map(|k| ((k * seed + 3) % 17) as f64 - 8.0).collect()
}
