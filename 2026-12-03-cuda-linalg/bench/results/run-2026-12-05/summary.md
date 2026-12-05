<!-- tools/summarize.py results/run-2026-12-05 -->

## CUDA against PyTorch and CuPy

Median of the timed calls (Rust: ± the median absolute deviation). PyTorch and CuPy always allocate the factor or the solution, which the `from a view` column matches.

| dtype | case | rstsr in place | rstsr from a view | rstsr off-order view | PyTorch 2.13.0+cu132 | CuPy 14.1.1 | CuPy `linalg='ignore'` | rstsr / PyTorch |
|---|---|---|---|---|---|---|---|---|
| f32 | matmul, n = 4096 | 10.6 ms ± 244 µs | — | — | 9.59 ms | 9.48 ms | 9.47 ms | 1.10× |
| f32 | cholesky, n = 256 | 122 µs ± 0.398 µs | 125 µs ± 0.296 µs | 125 µs ± 0.453 µs | 75 µs | 122 µs | 122 µs | 1.67× |
| f32 | cholesky, n = 1024 | 668 µs ± 1.61 µs | 672 µs ± 1.01 µs | 684 µs ± 1.72 µs | 299 µs | 683 µs | 683 µs | 2.25× |
| f32 | cholesky, n = 4096 | 7.52 ms ± 140 µs | 7.66 ms ± 124 µs | 7.84 ms ± 133 µs | 4.48 ms | 7.4 ms | 7.4 ms | 1.71× |
| f32 | solve_triangular, n = 4096, 32 columns | 1.06 ms ± 14.2 µs | 1.06 ms ± 14.2 µs | — | 908 µs | 1.39 ms | 1.39 ms | 1.17× |
| f32 | solve_triangular, n = 4096, 4096 columns | 8.55 ms ± 239 µs | 8.77 ms ± 249 µs | — | 9.95 ms | 10.2 ms | 10.2 ms | 0.88× |
| f32 | cho_factor, stack 1000 × 16 × 16 | 17.2 ms ± 47 µs | — | — | 49 µs | 77.4 µs | 76.9 µs | 349.93× |
| f32 | cho_factor, stack 1000 × 64 × 64 | 33.1 ms ± 143 µs | — | — | 322 µs | 400 µs | 400 µs | 102.68× |
| f64 | matmul, n = 4096 | 408 ms ± 257 µs | — | — | 391 ms | 391 ms | 391 ms | 1.04× |
| f64 | cholesky, n = 256 | 348 µs ± 0.434 µs | 352 µs ± 0.707 µs | 352 µs ± 0.746 µs | 581 µs | 349 µs | 349 µs | 0.61× |
| f64 | cholesky, n = 1024 | 2.97 ms ± 30.2 µs | 2.97 ms ± 29.6 µs | 2.99 ms ± 39.4 µs | 2.72 ms | 2.95 ms | 2.97 ms | 1.09× |
| f64 | cholesky, n = 4096 | 91.7 ms ± 150 µs | 92.1 ms ± 224 µs | 92.2 ms ± 276 µs | 70.4 ms | 88.4 ms | 93.5 ms | 1.31× |
| f64 | solve_triangular, n = 4096, 32 columns | 5.11 ms ± 211 µs | 5.12 ms ± 208 µs | — | 4.99 ms | 5.78 ms | 5.97 ms | 1.02× |
| f64 | solve_triangular, n = 4096, 4096 columns | 223 ms ± 590 µs | 225 ms ± 409 µs | — | 228 ms | 228 ms | 239 ms | 0.99× |
| f64 | cho_factor, stack 1000 × 16 × 16 | 17.8 ms ± 185 µs | — | — | 98.2 µs | 128 µs | 127 µs | 181.10× |
| f64 | cho_factor, stack 1000 × 64 × 64 | 77 ms ± 185 µs | — | — | 1.01 ms | 1.27 ms | 1.27 ms | 76.03× |

## CUDA against the CPU OpenBLAS device of the same build

In-place forms (median): the library call plus the entry's own kernels.

| dtype | case | CUDA | CPU OpenBLAS | CPU / CUDA |
|---|---|---|---|---|
| f32 | `matmul/n4096` | 10.6 ms | 67 ms | 6.35× |
| f32 | `cho_factor/n1024` | 663 µs | 710 µs | 1.07× |
| f32 | `cho_factor/n256` | 119 µs | 68.7 µs | 0.58× |
| f32 | `cho_factor/n4096` | 7.38 ms | 19.7 ms | 2.67× |
| f32 | `cho_factor/stack_1000x16` | 17.2 ms | 1.43 ms | 0.08× |
| f32 | `cho_factor/stack_1000x64` | 33.1 ms | 6.6 ms | 0.20× |
| f32 | `cholesky/in_place/n1024` | 668 µs | 822 µs | 1.23× |
| f32 | `cholesky/in_place/n256` | 122 µs | 77.3 µs | 0.64× |
| f32 | `cholesky/in_place/n4096` | 7.52 ms | 23.1 ms | 3.07× |
| f32 | `solve_triangular/in_place/n4096/rhs32` | 1.06 ms | 17.7 ms | 16.70× |
| f32 | `solve_triangular/in_place/n4096/rhs4096` | 8.55 ms | 34.7 ms | 4.06× |
| f64 | `matmul/n4096` | 408 ms | 120 ms | 0.29× |
| f64 | `cho_factor/n1024` | 2.97 ms | 1.6 ms | 0.54× |
| f64 | `cho_factor/n256` | 345 µs | 71.8 µs | 0.21× |
| f64 | `cho_factor/n4096` | 91.5 ms | 30.4 ms | 0.33× |
| f64 | `cho_factor/stack_1000x16` | 17.8 ms | 1.44 ms | 0.08× |
| f64 | `cho_factor/stack_1000x64` | 77 ms | 9.43 ms | 0.12× |
| f64 | `cholesky/in_place/n1024` | 2.97 ms | 1.81 ms | 0.61× |
| f64 | `cholesky/in_place/n256` | 348 µs | 80.5 µs | 0.23× |
| f64 | `cholesky/in_place/n4096` | 91.7 ms | 34.8 ms | 0.38× |
| f64 | `solve_triangular/in_place/n4096/rhs32` | 5.11 ms | 34.3 ms | 6.70× |
| f64 | `solve_triangular/in_place/n4096/rhs4096` | 223 ms | 71.6 ms | 0.32× |

## The entry loop over a stack: time per matrix

A stack of 1000 matrices, the call closed by the sync, against the entry's enqueue time on a stack of 16 (the host cost; the launch queue never fills there).

| dtype | m | call, µs per matrix | enqueue, µs per matrix | beyond the host, µs | PyTorch batched, µs per matrix | loop / batched |
|---|---|---|---|---|---|---|
| f32 | 16 | 17.2 | 16.6 | 0.6 | 0.049 | 349.93× |
| f32 | 64 | 33.1 | 21.7 | 11.4 | 0.322 | 102.68× |
| f64 | 16 | 17.8 | 16.4 | 1.4 | 0.0982 | 181.10× |
| f64 | 64 | 77.0 | 21.5 | 55.5 | 1.01 | 76.03× |

## Rates from the medians

matmul 2n³, potrf n³/3, trsm 2n²·(columns) flops; the PyTorch column is its allocating `cholesky` / `solve_triangular`.

| case | CUDA f32 | CUDA f64 | CPU f32 | CPU f64 | PyTorch f32 | PyTorch f64 |
|---|---|---|---|---|---|---|
| `matmul/n4096` | 13 TF | 0.337 TF | 2.05 TF | 1.15 TF | 14.3 TF | 0.351 TF |
| `cholesky/in_place/n256` | 0.046 TF | 0.0161 TF | 0.0723 TF | 0.0694 TF | 0.0745 TF | 0.00962 TF |
| `cholesky/in_place/n1024` | 0.536 TF | 0.121 TF | 0.435 TF | 0.198 TF | 1.2 TF | 0.132 TF |
| `cholesky/in_place/n4096` | 3.04 TF | 0.25 TF | 0.991 TF | 0.658 TF | 5.12 TF | 0.326 TF |
| `cho_factor/stack_1000x16` | 7.96e-05 TF | 7.67e-05 TF | 0.000954 TF | 0.000949 TF | 0.0278 TF | 0.0139 TF |
| `cho_factor/stack_1000x64` | 0.00264 TF | 0.00114 TF | 0.0132 TF | 0.00926 TF | 0.271 TF | 0.0863 TF |
| `solve_triangular/in_place/n4096/rhs32` | 1.01 TF | 0.21 TF | 0.0607 TF | 0.0313 TF | 1.18 TF | 0.215 TF |
| `solve_triangular/in_place/n4096/rhs4096` | 16.1 TF | 0.617 TF | 3.96 TF | 1.92 TF | 13.8 TF | 0.603 TF |

## GPU clock while a case ran

SM clock min/median/max in MHz, median power, maximum temperature, samples (one per second).

| case | SM clock | power W | max °C | samples |
|---|---|---|---|---|
| `cpu/f32/cho_factor/n1024` | 1672/1672/1672 | 13 | 48 | 1 |
| `cpu/f32/cho_factor/n4096` | 1665/1680/1702 | 14 | 49 | 5 |
| `cpu/f32/cho_factor/stack_1000x64` | 180/180/180 | 5 | 51 | 1 |
| `cpu/f32/cholesky/in_place/n256` | 1672/1672/1672 | 12 | 49 | 1 |
| `cpu/f32/cholesky/in_place/n4096` | 682/757/810 | 11 | 49 | 5 |
| `cpu/f32/cholesky/off_order/n4096` | 337/727/772 | 11 | 51 | 9 |
| `cpu/f32/cholesky/read_only/n1024` | 1665/1665/1665 | 13 | 48 | 1 |
| `cpu/f32/cholesky/read_only/n4096` | 667/697/757 | 11 | 50 | 5 |
| `cpu/f32/matmul/n4096` | 1665/1695/1912 | 13 | 48 | 9 |
| `cpu/f32/solve_triangular/in_place/n4096/rhs32` | 472/656/840 | 11 | 51 | 2 |
| `cpu/f32/solve_triangular/in_place/n4096/rhs4096` | 180/217/442 | 6 | 51 | 7 |
| `cpu/f32/solve_triangular/read_only/n4096/rhs32` | 180/180/180 | 8 | 51 | 2 |
| `cpu/f32/solve_triangular/read_only/n4096/rhs4096` | 180/180/195 | 5 | 51 | 7 |
| `cpu/f64/cho_factor/n4096` | 180/180/180 | 5 | 53 | 6 |
| `cpu/f64/cho_factor/stack_1000x64` | 180/1417/2775 | 11 | 58 | 9 |
| `cpu/f64/cholesky/in_place/n1024` | 180/180/180 | 5 | 54 | 1 |
| `cpu/f64/cholesky/in_place/n256` | 225/225/225 | 10 | 54 | 1 |
| `cpu/f64/cholesky/in_place/n4096` | 180/180/180 | 5 | 53 | 8 |
| `cpu/f64/cholesky/off_order/n1024` | 180/180/180 | 5 | 53 | 2 |
| `cpu/f64/cholesky/off_order/n256` | 180/180/180 | 8 | 54 | 1 |
| `cpu/f64/cholesky/off_order/n4096` | 180/180/180 | 5 | 52 | 11 |
| `cpu/f64/cholesky/read_only/n1024` | 180/180/180 | 5 | 54 | 1 |
| `cpu/f64/cholesky/read_only/n4096` | 180/180/292 | 5 | 52 | 10 |
| `cpu/f64/matmul/n4096` | 180/378/1845 | 9 | 55 | 16 |
| `cpu/f64/solve_triangular/in_place/n4096/rhs32` | 180/180/180 | 5 | 52 | 4 |
| `cpu/f64/solve_triangular/in_place/n4096/rhs4096` | 180/180/180 | 5 | 52 | 12 |
| `cpu/f64/solve_triangular/read_only/n4096/rhs32` | 180/180/180 | 5 | 52 | 5 |
| `cpu/f64/solve_triangular/read_only/n4096/rhs4096` | 180/180/420 | 5 | 53 | 13 |
| `cuda/f32/cho_factor/n1024` | 2662/2662/2662 | 40 | 54 | 1 |
| `cuda/f32/cho_factor/n256` | 2242/2242/2242 | 68 | 51 | 1 |
| `cuda/f32/cho_factor/n4096` | 2707/2707/2707 | 69 | 61 | 1 |
| `cuda/f32/cho_factor/stack_1000x16` | 2775/2790/2790 | 29 | 54 | 3 |
| `cuda/f32/cho_factor/stack_1000x64` | 2332/2790/2790 | 29 | 51 | 5 |
| `cuda/f32/cholesky/in_place/n1024` | 2220/2220/2220 | 44 | 54 | 1 |
| `cuda/f32/cholesky/in_place/n4096` | 2707/2707/2707 | 75 | 61 | 1 |
| `cuda/f32/cholesky/off_order/n1024` | 2775/2775/2775 | 47 | 51 | 1 |
| `cuda/f32/cholesky/off_order/n4096` | 2707/2707/2707 | 76 | 61 | 1 |
| `cuda/f32/cholesky/read_only/n256` | 2460/2460/2460 | 36 | 51 | 1 |
| `cuda/f32/cholesky/read_only/n4096` | 2325/2516/2707 | 82 | 55 | 2 |
| `cuda/f32/matmul/n4096` | 2265/2265/2385 | 115 | 65 | 6 |
| `cuda/f32/solve_triangular/in_place/n4096/rhs32` | 2767/2767/2767 | 61 | 54 | 1 |
| `cuda/f32/solve_triangular/in_place/n4096/rhs4096` | 2160/2358/2557 | 78 | 65 | 2 |
| `cuda/f32/solve_triangular/read_only/n4096/rhs4096` | 2580/2580/2580 | 89 | 65 | 1 |
| `cuda/f64/cho_factor/n1024` | 2782/2782/2782 | 40 | 51 | 1 |
| `cuda/f64/cho_factor/n4096` | 2790/2790/2790 | 42 | 51 | 12 |
| `cuda/f64/cho_factor/stack_1000x16` | 2790/2790/2790 | 30 | 48 | 2 |
| `cuda/f64/cho_factor/stack_1000x64` | 2790/2790/2790 | 28 | 48 | 10 |
| `cuda/f64/cholesky/in_place/n1024` | 2670/2670/2670 | 39 | 49 | 1 |
| `cuda/f64/cholesky/in_place/n256` | 2302/2302/2302 | 38 | 52 | 1 |
| `cuda/f64/cholesky/in_place/n4096` | 2790/2790/2790 | 42 | 51 | 12 |
| `cuda/f64/cholesky/off_order/n1024` | 2130/2130/2130 | 37 | 50 | 1 |
| `cuda/f64/cholesky/off_order/n4096` | 2775/2790/2790 | 42 | 50 | 12 |
| `cuda/f64/cholesky/read_only/n1024` | 2242/2242/2242 | 37 | 47 | 1 |
| `cuda/f64/cholesky/read_only/n256` | 2790/2790/2790 | 36 | 51 | 1 |
| `cuda/f64/cholesky/read_only/n4096` | 2475/2790/2790 | 42 | 51 | 13 |
| `cuda/f64/matmul/n4096` | 2775/2790/2790 | 43 | 53 | 53 |
| `cuda/f64/solve_triangular/in_place/n4096/rhs32` | 2790/2790/2790 | 37 | 49 | 1 |
| `cuda/f64/solve_triangular/in_place/n4096/rhs4096` | 2790/2790/2790 | 42 | 51 | 29 |
| `cuda/f64/solve_triangular/read_only/n4096/rhs32` | 2790/2790/2790 | 35 | 50 | 2 |
| `cuda/f64/solve_triangular/read_only/n4096/rhs4096` | 2227/2790/2790 | 42 | 51 | 30 |
| `cupy/default/f32/cho_factor/stack_1000x64` | 1417/1417/2617 | 17 | 53 | 3 |
| `cupy/default/f32/cholesky/read_only/n1024` | 1417/1417/1417 | 31 | 46 | 1 |
| `cupy/default/f32/cholesky/read_only/n256` | 1890/1890/1890 | 113 | 61 | 1 |
| `cupy/default/f32/cholesky/read_only/n4096` | 2242/2242/2242 | 28 | 56 | 1 |
| `cupy/default/f32/matmul/n4096` | 2535/2535/2535 | 33 | 61 | 1 |
| `cupy/default/f32/solve_triangular/read_only/n4096/rhs32` | 2722/2722/2722 | 85 | 53 | 1 |
| `cupy/default/f32/solve_triangular/read_only/n4096/rhs4096` | 2640/2640/2640 | 94 | 63 | 1 |
| `cupy/default/f64/cho_factor/stack_1000x64` | 1417/2722/2790 | 46 | 51 | 7 |
| `cupy/default/f64/cholesky/read_only/n1024` | 1417/1417/1417 | 34 | 45 | 1 |
| `cupy/default/f64/cholesky/read_only/n256` | 2790/2790/2790 | 43 | 51 | 1 |
| `cupy/default/f64/cholesky/read_only/n4096` | 1995/2790/2790 | 41 | 49 | 11 |
| `cupy/default/f64/matmul/n4096` | 2790/2790/2790 | 42 | 50 | 46 |
| `cupy/default/f64/solve_triangular/read_only/n4096/rhs32` | 2790/2790/2790 | 44 | 49 | 1 |
| `cupy/default/f64/solve_triangular/read_only/n4096/rhs4096` | 2790/2790/2790 | 45 | 50 | 27 |
| `cupy/ignore/f32/cho_factor/stack_1000x64` | 1417/1417/2572 | 16 | 51 | 3 |
| `cupy/ignore/f32/cholesky/read_only/n1024` | 1417/1417/1417 | 31 | 45 | 1 |
| `cupy/ignore/f32/cholesky/read_only/n256` | 2145/2145/2145 | 114 | 55 | 1 |
| `cupy/ignore/f32/cholesky/read_only/n4096` | 2752/2752/2752 | 31 | 56 | 1 |
| `cupy/ignore/f32/matmul/n4096` | 2272/2272/2272 | 44 | 60 | 1 |
| `cupy/ignore/f32/solve_triangular/read_only/n4096/rhs32` | 2767/2767/2767 | 83 | 52 | 1 |
| `cupy/ignore/f32/solve_triangular/read_only/n4096/rhs4096` | 2647/2647/2647 | 104 | 62 | 1 |
| `cupy/ignore/f64/cho_factor/stack_1000x64` | 2602/2602/2602 | 49 | 53 | 1 |
| `cupy/ignore/f64/cholesky/read_only/n1024` | 1642/2190/2737 | 36 | 52 | 2 |
| `cupy/ignore/f64/cholesky/read_only/n4096` | 2385/2790/2790 | 42 | 50 | 11 |
| `cupy/ignore/f64/matmul/n4096` | 2790/2790/2790 | 42 | 51 | 47 |
| `cupy/ignore/f64/solve_triangular/read_only/n4096/rhs32` | 2790/2790/2790 | 42 | 50 | 1 |
| `cupy/ignore/f64/solve_triangular/read_only/n4096/rhs4096` | 2782/2790/2790 | 46 | 52 | 29 |
| `torch/default/f32/cho_factor/stack_1000x64` | 1417/1417/2557 | 19 | 58 | 3 |
| `torch/default/f32/cholesky/read_only/n1024` | 1417/1984/2550 | 48 | 55 | 2 |
| `torch/default/f32/matmul/n4096` | 2295/2295/2295 | 83 | 68 | 1 |
| `torch/default/f32/solve_triangular/read_only/n4096/rhs32` | 2745/2745/2745 | 73 | 62 | 1 |
| `torch/default/f32/solve_triangular/read_only/n4096/rhs4096` | 2625/2625/2625 | 90 | 68 | 1 |
| `torch/default/f64/cho_factor/stack_1000x64` | 1417/2730/2790 | 41 | 52 | 7 |
| `torch/default/f64/cholesky/read_only/n1024` | 1417/1938/2460 | 26 | 47 | 2 |
| `torch/default/f64/cholesky/read_only/n4096` | 2790/2790/2790 | 44 | 51 | 8 |
| `torch/default/f64/matmul/n4096` | 2722/2790/2790 | 42 | 54 | 47 |
| `torch/default/f64/solve_triangular/read_only/n4096/rhs32` | 2782/2782/2782 | 45 | 50 | 1 |
| `torch/default/f64/solve_triangular/read_only/n4096/rhs4096` | 2790/2790/2790 | 45 | 51 | 27 |

Timed calls per Rust case: 100–10100 (100 samples each); PyTorch and CuPy: 20 warm-up calls and 100 timed calls.
