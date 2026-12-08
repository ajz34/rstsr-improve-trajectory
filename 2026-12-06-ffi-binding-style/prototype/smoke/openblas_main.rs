use rstsr_openblas_ffi::blas::{dgemm_, dgemv_};

fn main() {
    // column-major A(3x2) = [[1,4],[2,5],[3,6]], B(3x2) = [[1,2],[3,4],[5,6]]
    let mut a: [f64; 6] = [1., 2., 3., 4., 5., 6.];
    let mut b: [f64; 6] = [1., 3., 5., 2., 4., 6.];
    let (mut m, mut n, mut k, mut lda, mut ldb) = (2i32, 2i32, 3i32, 3i32, 3i32);
    let (mut one, mut zero, mut l) = (1.0f64, 0.0f64, 3i32);
    let (mut ta, mut tb) = (b"T\0".to_vec(), b"N\0".to_vec());
    let mut c = [0.0f64; 4];
    unsafe {
        dgemm_(ta.as_mut_ptr() as _, tb.as_mut_ptr() as _, &mut m, &mut n, &mut k, &mut one,
               a.as_mut_ptr(), &mut lda, b.as_mut_ptr(), &mut ldb, &mut zero, c.as_mut_ptr(), &mut n);
    }
    assert_eq!(c, [22., 49., 28., 64.], "dgemm_");

    // y = A^T x with x = [1, 1, 1]  ->  column sums [6, 15]
    let mut x: [f64; 3] = [1., 1., 1.];
    let mut y = [0.0f64; 2];
    let mut inc = 1i32;
    unsafe {
        dgemv_(ta.as_mut_ptr() as _, &mut l, &mut n, &mut one, a.as_mut_ptr(), &mut lda,
               x.as_mut_ptr(), &mut inc, &mut zero, y.as_mut_ptr(), &mut inc);
    }
    assert_eq!(y, [6., 15.], "dgemv_");
    println!("ok: dgemm_ and dgemv_ through lazy per-symbol lookup; library = {:?}",
             rstsr_openblas_ffi::blas::loaded_library_paths());
}
