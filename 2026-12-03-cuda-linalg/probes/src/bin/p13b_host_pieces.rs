//! P13b — the host cost of the driver pieces the entry's per-slice machinery
//! is made of (PROBES.md P13): a stream-ordered allocation, its free, an async
//! memset, an 8-byte H2D upload, an event record, one trivial kernel launch,
//! and the pieces added one by one around a bare `potrf` (the entry's model).
//!
//! Everything is enqueued behind a blocker (a 4096 x 4096 `potrf`, ~10 ms) so
//! the stream is busy as it is inside the entry loop; an idle stream prices
//! the stream-ordered allocation differently.

use cusolver_probe::*;
use cudarc::driver::sys as cu;
use cudarc::cusolver::sys as cs;
use std::time::Instant;

/// An empty kernel: the price of a launch and nothing else.
const PTX: &str = r#"
.version 8.7
.target sm_120
.address_size 64
.visible .entry nop_kernel()
{
    ret;
}
"#;

struct Blocker {
    a: cu::CUdeviceptr,
    ws: cu::CUdeviceptr,
    info: cu::CUdeviceptr,
    lwork: i32,
}

impl Blocker {
    fn new(g: &Gpu) -> Blocker {
        let n = 4096usize;
        let a = g.alloc::<f32>(n * n);
        // diag-dominant: n on the diagonal, 0.125 off it
        let mut host = vec![0.125f32; n * n];
        for i in 0..n {
            host[i * n + i] = n as f32;
        }
        g.htod_f32(a, &host);
        let uplo = cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER;
        let mut lwork = 0i32;
        unsafe {
            chk_cs(cs::cusolverDnSpotrf_bufferSize(g.solver, uplo, n as i32, ptr(a), n as i32, &mut lwork));
        }
        Blocker { a, ws: g.alloc::<f32>(lwork as usize), info: g.alloc::<i32>(1), lwork }
    }

    fn run(&self, g: &Gpu) {
        let n = 4096;
        unsafe {
            chk_cs(cs::cusolverDnSpotrf(
                g.solver,
                cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
                n,
                ptr(self.a),
                n,
                ptr(self.ws),
                self.lwork,
                ptr(self.info),
            ));
        }
    }
}

/// Median over 300 reps of 16 calls, enqueued behind the blocker.
fn bench(g: &Gpu, blocker: &Blocker, name: &str, mut f: impl FnMut(usize)) {
    for i in 0..16 {
        f(i);
    }
    g.sync();
    let mut v: Vec<f64> = (0..300)
        .map(|_| {
            g.sync();
            blocker.run(g);
            let t0 = Instant::now();
            for i in 0..16 {
                f(i);
            }
            let dt = t0.elapsed().as_secs_f64() * 1e6 / 16.0;
            g.sync();
            dt
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("| {} | {:.2} |", name, v[v.len() / 2]);
}

fn main() {
    let g = Gpu::new();
    let blocker = Blocker::new(&g);
    unsafe {
        let mut ctx: cu::CUcontext = std::ptr::null_mut();
        chk_cu(cu::cuCtxGetCurrent(&mut ctx));
        let mut has_async = 0i32;
        chk_cu(cu::cuDeviceGetAttribute(
            &mut has_async,
            cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
            0,
        ));
        println!("| piece | µs per call (median, stream busy) |");
        println!("|---|---|");
        println!("| memory pools supported (cuMemAllocAsync available) | {} |", has_async);
        let mut acc = 0u64;
        bench(&g, &blocker, "empty closure (timer floor)", |_| acc = acc.wrapping_add(1));
        let _ = acc;

        let mut p: cu::CUdeviceptr = 0;
        // 64 pointers allocated up front, freed 16 at a time in the timed part
        let mut pre: Vec<cu::CUdeviceptr> = Vec::new();
        for _ in 0..64 {
            chk_cu(cu::cuMemAllocAsync(&mut p, 192, g.stream));
            pre.push(p);
        }
        g.sync();
        let mut leaked: Vec<cu::CUdeviceptr> = Vec::new();
        bench(&g, &blocker, "cuMemAllocAsync(192 B) alone", |_| {
            chk_cu(cu::cuMemAllocAsync(&mut p, 192, g.stream));
            leaked.push(p);
        });
        for q in leaked {
            chk_cu(cu::cuMemFreeAsync(q, g.stream));
        }
        // the pre-allocated pointers are consumed 16 per rep and refilled
        // outside the timed part
        let pre: std::cell::RefCell<Vec<cu::CUdeviceptr>> = std::cell::RefCell::new(pre);
        bench(&g, &blocker, "cuMemFreeAsync(192 B) alone (pre-allocated outside the timed part)", |i| {
            let q = pre.borrow_mut().pop().expect("a pre-allocated pointer");
            chk_cu(cu::cuMemFreeAsync(q, g.stream));
            if i == 15 {
                for _ in 0..16 {
                    chk_cu(cu::cuMemAllocAsync(&mut p, 192, g.stream));
                    pre.borrow_mut().push(p);
                }
            }
        });
        for q in pre.into_inner() {
            chk_cu(cu::cuMemFreeAsync(q, g.stream));
        }
        bench(&g, &blocker, "cuMemAllocAsync(192 B) + cuMemFreeAsync, same position in the stream", |_| {
            chk_cu(cu::cuMemAllocAsync(&mut p, 192, g.stream));
            chk_cu(cu::cuMemFreeAsync(p, g.stream));
        });
        let mut e: cu::CUevent = std::ptr::null_mut();
        bench(&g, &blocker, "2 x (cuEventCreate + cuEventDestroy) — cudarc's per-allocation tracking events", |_| {
            for _ in 0..2 {
                chk_cu(cu::cuEventCreate(&mut e, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32));
                chk_cu(cu::cuEventDestroy_v2(e));
            }
        });
        bench(&g, &blocker, "allocation as cudarc makes it: alloc + 2 events + free + 2 destroys", |_| {
            chk_cu(cu::cuMemAllocAsync(&mut p, 192, g.stream));
            let (mut e1, mut e2) = (std::ptr::null_mut(), std::ptr::null_mut());
            chk_cu(cu::cuEventCreate(&mut e1, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32));
            chk_cu(cu::cuEventCreate(&mut e2, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32));
            chk_cu(cu::cuMemFreeAsync(p, g.stream));
            chk_cu(cu::cuEventDestroy_v2(e1));
            chk_cu(cu::cuEventDestroy_v2(e2));
        });
        let mut q: cu::CUdeviceptr = 0;
        chk_cu(cu::cuMemAlloc_v2(&mut q, 4096));
        bench(&g, &blocker, "cuMemsetD8Async(4 B) — the info zero-fill", |_| {
            chk_cu(cu::cuMemsetD8Async(q, 0, 4, g.stream));
        });
        let bytes = [0u8; 8];
        bench(&g, &blocker, "cuMemcpyHtoDAsync(8 B) — one offsets upload", |_| {
            chk_cu(cu::cuMemcpyHtoDAsync_v2(q, bytes.as_ptr() as _, 8, g.stream));
        });
        chk_cu(cu::cuEventCreate(&mut e, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32));
        bench(&g, &blocker, "cuEventRecord — cudarc's read/write guards", |_| {
            chk_cu(cu::cuEventRecord(e, g.stream));
        });
        let mut mod_: cu::CUmodule = std::ptr::null_mut();
        // the loader wants a NUL-terminated PTX text
        let ptx = std::ffi::CString::new(PTX).unwrap();
        chk_cu(cu::cuModuleLoadData(&mut mod_, ptx.as_ptr() as *const _));
        let mut f: cu::CUfunction = std::ptr::null_mut();
        chk_cu(cu::cuModuleGetFunction(&mut f, mod_, "nop_kernel\0".as_ptr() as _));
        let launch = || {
            chk_cu(cu::cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, g.stream, std::ptr::null_mut(), std::ptr::null_mut()));
        };
        bench(&g, &blocker, "cuLaunchKernel (empty kernel, 1 thread)", |_| launch());

        // the entry's model: a bare potrf, then the pieces added one by one
        let n = 16usize;
        let a = g.alloc::<f64>(16 * n * n);
        let host: Vec<f64> = (0..16 * n * n).map(|i| if i % (n + 1) == 0 { n as f64 } else { 0.0 }).collect();
        g.htod_f64(a, &host);
        let uplo = cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER;
        let mut lwork = 0i32;
        chk_cs(cs::cusolverDnDpotrf_bufferSize(g.solver, uplo, n as i32, ptr(a), n as i32, &mut lwork));
        let ws = g.alloc::<f64>(lwork as usize);
        let info = g.alloc::<i32>(16);
        let potrf = |b: usize| {
            chk_cs(cs::cusolverDnDpotrf(g.solver, uplo, n as i32, ptr::<f64>(a).add(b * n * n), n as i32, ptr(ws), lwork, ptr::<i32>(info).add(b)));
        };
        println!();
        println!("| the entry's per-slice model (f64, n = 16) | µs per slice (median, stream busy) |");
        println!("|---|---|");
        bench(&g, &blocker, "A. bare potrf", potrf);
        bench(&g, &blocker, "B. A + workspace alloc + free", |b| {
            chk_cu(cu::cuMemAllocAsync(&mut p, 192, g.stream));
            potrf(b);
            chk_cu(cu::cuMemFreeAsync(p, g.stream));
        });
        bench(&g, &blocker, "C. B + info alloc + memset + free", |b| {
            let mut p2: cu::CUdeviceptr = 0;
            chk_cu(cu::cuMemAllocAsync(&mut p, 192, g.stream));
            chk_cu(cu::cuMemAllocAsync(&mut p2, 4, g.stream));
            chk_cu(cu::cuMemsetD8Async(p2, 0, 4, g.stream));
            potrf(b);
            chk_cu(cu::cuMemFreeAsync(p, g.stream));
            chk_cu(cu::cuMemFreeAsync(p2, g.stream));
        });
        bench(&g, &blocker, "D. C + the poison launch (8 B scratch: alloc + H2D + free, and one kernel)", |b| {
            let (mut p2, mut p3) = (0 as cu::CUdeviceptr, 0 as cu::CUdeviceptr);
            chk_cu(cu::cuMemAllocAsync(&mut p, 192, g.stream));
            chk_cu(cu::cuMemAllocAsync(&mut p2, 4, g.stream));
            chk_cu(cu::cuMemsetD8Async(p2, 0, 4, g.stream));
            potrf(b);
            chk_cu(cu::cuMemAllocAsync(&mut p3, 8, g.stream));
            chk_cu(cu::cuMemcpyHtoDAsync_v2(p3, bytes.as_ptr() as _, 8, g.stream));
            launch();
            chk_cu(cu::cuMemFreeAsync(p, g.stream));
            chk_cu(cu::cuMemFreeAsync(p2, g.stream));
            chk_cu(cu::cuMemFreeAsync(p3, g.stream));
        });
        bench(&g, &blocker, "E. D + the tril launch (8 B scratch: alloc + H2D + free, and one kernel)", |b| {
            let (mut p2, mut p3, mut p4) = (0 as cu::CUdeviceptr, 0 as cu::CUdeviceptr, 0 as cu::CUdeviceptr);
            chk_cu(cu::cuMemAllocAsync(&mut p, 192, g.stream));
            chk_cu(cu::cuMemAllocAsync(&mut p2, 4, g.stream));
            chk_cu(cu::cuMemsetD8Async(p2, 0, 4, g.stream));
            potrf(b);
            chk_cu(cu::cuMemAllocAsync(&mut p3, 8, g.stream));
            chk_cu(cu::cuMemcpyHtoDAsync_v2(p3, bytes.as_ptr() as _, 8, g.stream));
            launch();
            chk_cu(cu::cuMemAllocAsync(&mut p4, 8, g.stream));
            chk_cu(cu::cuMemcpyHtoDAsync_v2(p4, bytes.as_ptr() as _, 8, g.stream));
            launch();
            chk_cu(cu::cuMemFreeAsync(p, g.stream));
            chk_cu(cu::cuMemFreeAsync(p2, g.stream));
            chk_cu(cu::cuMemFreeAsync(p3, g.stream));
            chk_cu(cu::cuMemFreeAsync(p4, g.stream));
        });
        bench(&g, &blocker, "F. E with the four buffers allocated once before the loop (the hoisted form)", |b| {
            let mut p5: cu::CUdeviceptr = 0;
            if b == 0 {
                chk_cu(cu::cuMemAllocAsync(&mut p, 192, g.stream));
                chk_cu(cu::cuMemAllocAsync(&mut p5, 4, g.stream));
                chk_cu(cu::cuMemsetD8Async(p5, 0, 4, g.stream));
            }
            potrf(b);
            if b == 15 {
                launch();
                launch();
                chk_cu(cu::cuMemFreeAsync(p, g.stream));
                chk_cu(cu::cuMemFreeAsync(p5, g.stream));
            }
        });
        chk_cu(cu::cuMemFree_v2(a));
        chk_cu(cu::cuMemFree_v2(ws));
        chk_cu(cu::cuMemFree_v2(info));
        chk_cu(cu::cuMemFree_v2(q));
        chk_cu(cu::cuModuleUnload(mod_));
    }
}
