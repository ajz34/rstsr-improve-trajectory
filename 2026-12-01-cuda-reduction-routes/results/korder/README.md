# K-order reduction: final old-vs-new data

Same idle/base-clock protocol as the primary matrix: each round waits for
`temperature <= 45 C` and `SM clock <= 400 MHz`, then runs one 3-trial x 20 ms
benchmark. Three rounds per implementation; `old_round*.csv` is the pre-patch
`reduce_routes` binary, `new_round*.csv` is the branch
`261201/cuda-reduce-korder` build.

- `medians.txt`: per-case median over the three rounds, old/new and speedup.
  `nan` means the old binary refused the case (no time).
- `any_round*.csv`: the `any` case, measured separately because the old
  benchmark binary did not have it; same 3 trials x 20 ms, 3 base-clock rounds.
  Values: f64 0.0166 ms, f32 0.0163 ms (bool input, so the two are the same
  kernel; the difference is noise).
- `clock_trace.csv`: `clocks.sm, temperature` samples before and after each run
  (two lines per run, in round order old/new alternating).
- The two extra `_copy` rows in the CSVs are the old workaround timings; they are
  excluded from `medians.txt` because the new binary needs no copy.

New full f64 is 0.484 ms (old 10.552), f32 0.250 (old 4.227). The f64 rows that
are within 3-11% of CUB are the remaining tuning headroom; see
`../../notes/improve-plan.md`.
