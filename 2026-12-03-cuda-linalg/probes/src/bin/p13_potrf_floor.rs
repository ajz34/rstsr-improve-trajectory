//! P13 — the floor of the per-slice loop: the bare `cusolverDn<t>potrf` call
//! at n = 16 and n = 64, its host enqueue time, its device time and the
//! sync-closed time of a loop of bare calls (PROBES.md P13).

use cusolver_probe::*;
use cudarc::driver::sys as cu;
use cudarc::cusolver::sys as cs;
use std::time::Instant;

/// Matrices of the stack.
const N: usize = 1000;

/// A 4096 x 4096 f32 SPD matrix and its workspace: the clock warm-up and the
/// blocker that keeps the device busy while a loop is enqueued.
struct Blocker {
    a: cu::CUdeviceptr,
    ws: cu::CUdeviceptr,
    info: cu::CUdeviceptr,
    lwork: i32,
}

impl Blocker {
    fn new(g: &Gpu) -> Blocker {
        let n = 4096usize;
        let mut rng = Xs::new(11);
        let mut h = vec![0.0f32; n * n];
        for i in 0..n {
            for j in i..n {
                let v = if i == j { n as f32 } else { rng.next_f64() as f32 / 8.0 };
                h[i * n + j] = v;
                h[j * n + i] = v;
            }
        }
        let a = g.alloc::<f32>(n * n);
        g.htod_f32(a, &h);
        let uplo = cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER;
        let mut lwork = 0i32;
        unsafe {
            chk_cs(cs::cusolverDnSpotrf_bufferSize(g.solver, uplo, n as i32, ptr(a), n as i32, &mut lwork));
        }
        Blocker { a, ws: g.alloc::<f32>(lwork as usize), info: g.alloc::<i32>(1), lwork }
    }

    fn run(&self, g: &Gpu) {
        let n = 4096;
        let uplo = cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER;
        unsafe {
            chk_cs(cs::cusolverDnSpotrf(g.solver, uplo, n, ptr(self.a), n, ptr(self.ws), self.lwork, ptr(self.info)));
        }
    }

    /// Three seconds of the blocker: the GPU at its linalg clock.
    fn warm(&self, g: &Gpu) {
        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < 3.0 {
            self.run(g);
            g.sync();
        }
    }
}

macro_rules! floor {
    ($g:ident, $blocker:ident, $t:ty, $tname:literal, $potrf:ident, $bufsize:ident, $htod:ident) => {{
        let g = &$g;
        let uplo = cs::cublasFillMode_t::CUBLAS_FILL_MODE_UPPER;
        for n in [16usize, 64] {
            let nn = n * n;
            let mut rng = Xs::new(7);
            let mut h = vec![0.0 as $t; N * nn];
            for b in 0..N {
                for i in 0..n {
                    for j in i..n {
                        let v = if i == j { n as f64 } else { rng.next_f64() / 8.0 };
                        h[b * nn + i * n + j] = v as $t;
                        h[b * nn + j * n + i] = v as $t;
                    }
                }
            }
            let a = g.alloc::<$t>(N * nn);
            g.$htod(a, &h);
            let mut lwork = 0i32;
            unsafe {
                chk_cs(cs::$bufsize(g.solver, uplo, n as i32, ptr(a), n as i32, &mut lwork));
            }
            let ws = g.alloc::<$t>(lwork.max(1) as usize);
            let info = g.alloc::<i32>(N);
            let one = |b: usize| unsafe {
                chk_cs(cs::$potrf(
                    g.solver,
                    uplo,
                    n as i32,
                    ptr::<$t>(a).add(b * nn),
                    n as i32,
                    ptr(ws),
                    lwork,
                    ptr::<i32>(info).add(b),
                ));
            };

            for b in 0..N {
                one(b);
            }
            g.sync();
            let info_h = g.dtoh_i32(info, N);
            assert!(info_h.iter().all(|&v| v == 0), "info != 0");

            // host enqueue per call: 16 calls behind a sync, the queue never fills
            let mut host: Vec<f64> = (0..200)
                .map(|_| {
                    g.sync();
                    let t0 = Instant::now();
                    for b in 0..16 {
                        one(b);
                    }
                    let dt = t0.elapsed().as_secs_f64() * 1e6 / 16.0;
                    g.sync();
                    dt
                })
                .collect();
            host.sort_by(|x, y| x.partial_cmp(y).unwrap());

            // device time per call: 200 calls enqueued behind the blocker,
            // events around them (no gap once the whole loop is queued)
            let mut start: cu::CUevent = std::ptr::null_mut();
            let mut stop: cu::CUevent = std::ptr::null_mut();
            unsafe {
                chk_cu(cu::cuEventCreate(&mut start, 0));
                chk_cu(cu::cuEventCreate(&mut stop, 0));
            }
            let mut dev: Vec<(f64, f64)> = Vec::new();
            for _ in 0..10 {
                $blocker.run(&g);
                unsafe {
                    chk_cu(cu::cuEventRecord(start, g.stream));
                    for b in 0..200 {
                        one(b);
                    }
                    chk_cu(cu::cuEventRecord(stop, g.stream));
                }
                let t0 = Instant::now();
                $blocker.run(&g);
                let block_ms = {
                    g.sync();
                    t0.elapsed().as_secs_f64() * 1e3
                };
                let mut ms = 0.0f32;
                unsafe {
                    chk_cu(cu::cuEventElapsedTime_v2(&mut ms, start, stop));
                }
                dev.push((ms as f64 * 1e3 / 200.0, block_ms));
            }
            let mut dev_us: Vec<f64> = dev.iter().map(|d| d.0).collect();
            dev_us.sort_by(|x, y| x.partial_cmp(y).unwrap());

            // a loop of 1000 bare calls closed by the sync, per matrix
            let call = {
                let mut reps: Vec<f64> = (0..30)
                    .map(|_| {
                        g.sync();
                        let t0 = Instant::now();
                        for b in 0..N {
                            one(b);
                        }
                        g.sync();
                        t0.elapsed().as_secs_f64() * 1e6 / N as f64
                    })
                    .collect();
                reps.sort_by(|x, y| x.partial_cmp(y).unwrap());
                reps[reps.len() / 2]
            };
            let enq200 = host[host.len() / 2] * 200.0 / 1e3;
            println!(
                "| {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {} |",
                $tname,
                n,
                host[host.len() / 2],
                host[0],
                dev_us[dev_us.len() / 2],
                call,
                format!("blocker {:.1} ms vs enqueue of 200 {:.1} ms", dev[0].1, enq200),
            );
            unsafe {
                cu::cuEventDestroy_v2(start);
                cu::cuEventDestroy_v2(stop);
                cu::cuMemFree_v2(a);
                cu::cuMemFree_v2(ws);
                cu::cuMemFree_v2(info);
            }
        }
    }};
}

fn main() {
    let g = Gpu::new();
    let blocker = Blocker::new(&g);
    blocker.warm(&g);
    println!("| dtype | n | host enqueue, µs/call (median) | host min | device, µs/call (events) | loop of 1000, µs/matrix | check |");
    println!("|---|---|---|---|---|---|---|");
    floor!(g, blocker, f32, "f32", cusolverDnSpotrf, cusolverDnSpotrf_bufferSize, htod_f32);
    blocker.warm(&g);
    floor!(g, blocker, f64, "f64", cusolverDnDpotrf, cusolverDnDpotrf_bufferSize, htod_f64);
}
