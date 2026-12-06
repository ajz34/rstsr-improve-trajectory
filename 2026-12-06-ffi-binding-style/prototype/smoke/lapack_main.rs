use rstsr_lapack_ffi::lapack::lsame_;
fn main() {
    let a = b"A\0";
    let b = b"a\0";
    let r = unsafe { lsame_(a.as_ptr() as *const _, b.as_ptr() as *const _) };
    println!("ok: lsame_('A','a') = {r}; library = {:?}", rstsr_lapack_ffi::lapack::loaded_library_paths());
}
