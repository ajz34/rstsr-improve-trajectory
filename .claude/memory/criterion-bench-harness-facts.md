---
name: criterion-bench-harness-facts
description: criterion 0.8 / current cargo as a GPU bench harness — executable path, one CLI filter, directory names, how many calls a group really makes, iter_custom + sync; and linking the OpenBLAS device from a crate outside the rstsr workspace
metadata:
  type: reference
---

Learned 2026-12-05 writing `2026-12-03-cuda-linalg/bench/`.

- With the current stable cargo, `cargo build --release --benches` leaves no
  `target/release/deps/`; the executable is under
  `target/release/build/<package>/<hash>/out/<bench>-<hash>`. Run through
  `cargo bench --bench <name> -- <filter>` or ask `cargo bench --no-run` for
  the path.
- criterion 0.8 accepts **one** positional filter after `--` (substring); two
  give "unexpected argument found". A group id `a/b/c` is stored as
  `target/criterion/a_b_c/run/new/{estimates,sample,benchmark}.json`
  (slashes become underscores); `estimates.json` has `median` and
  `median_abs_dev` in ns.
- A group's total iterations ≈ `measurement_time / per-call time`, spread
  linearly over `sample_size` samples — not `measurement/warm-up`. For ≥ 100
  timed calls with one call per long sample: `sample_size(100)`,
  `measurement_time` ≈ 40–90 calls, `warm_up_time` ≈ 20 calls (calibrate
  once). Filtered runs still execute code *outside* `bench_function`
  (fixtures, calibration) for every case, and criterion prints nothing for
  filtered-out groups — write markers inside the `bench_function` closure.
- GPU timing: `b.iter_custom(|iters| sum of (call + synchronize))`, inputs
  restored outside the timed part. An "enqueue only" measurement of a long
  loop is not a host measurement: once the launch queue fills the host blocks
  (1000 cuSOLVER calls ≈ 15 000 launches). Use a stack short enough that the
  queue never fills (16 matrices).
- A crate outside the rstsr workspace that path-depends on the facade with
  `openblas` needs `RSTSR_DEV=1` and `LD_LIBRARY_PATH=<OpenBLAS lib dir>` at
  build time (the device crate's build.rs links the system library and bakes
  the rpath); the rpath alone did not suffice in a fresh shell — keep the
  variable set when running too.
- `nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu
  --format=csv,noheader,nounits` once a second is a cheap clock log; the
  laptop GPU sits at 2790 MHz under linalg load and at 2.3–2.6 GHz, ~115 W,
  under f32 matmul/trsm.
- Run directly, the executable needs `--bench` before the filter
  (`<bin> --bench stack`): without it criterion runs every selected case
  once, prints "Success" and saves nothing under `target/criterion` — a
  `perf record` of such a run profiles the fixtures, not the cases. The
  direct run is how two binaries (before/after a change) are compared:
  copy the executable out, `CARGO_TARGET_DIR` or a copied-away
  `target/criterion` per run.
