# Phase-5 run — `run-2026-12-07`

Criterion medians (Rust) and median wall time (Python); the Python cases time one call closed by a synchronize. `—` means the case did not run or the backend cannot express it.

Versions:
- cupy: 14.1.1 / NVIDIA GeForce RTX 5070 Laptop GPU
- scipy: scipy 1.17.1 / numpy 2.4.6 / CPU (scipy.linalg)
- torch: 2.13.0+cu132 / NVIDIA GeForce RTX 5070 Laptop GPU

GPU sm clock over the run: min 180 / median 2752 / max 2790 MHz (727 samples; see `clocks.csv`).

### f32: `eigh` / `eigvalsh` on a view (one matrix)

| case | CUDA | CPU OpenBLAS | PyTorch | CuPy | CPU/CUDA | torch/CUDA | CUDA rate |
|---|---|---|---|---|---|---|---|
| `eigh` n = 256 | 1.39 ms | 1.75 ms | 1.4 ms | 1.38 ms | 1.25× | 1.01× | 0.0161 TF |
| `eigh` n = 1024 | 10.8 ms | 62 ms | 10.3 ms | 10.3 ms | 5.75× | 0.96× | 0.133 TF |
| `eigh` n = 4096 | 281 ms | 1.41e+03 ms | 283 ms | 282 ms | 5.04× | 1.01× | 0.326 TF |
| `eigvalsh` n = 256 | 1.3 ms | 994 µs | 1.3 ms | 1.29 ms | 0.77× | 1.00× | 0.0172 TF |
| `eigvalsh` n = 1024 | 9.98 ms | 26.1 ms | 9.57 ms | 9.59 ms | 2.61× | 0.96× | 0.143 TF |
| `eigvalsh` n = 4096 | 262 ms | 514 ms | 265 ms | 264 ms | 1.96× | 1.01× | 0.35 TF |

### f64: `eigh` / `eigvalsh` on a view (one matrix)

| case | CUDA | CPU OpenBLAS | PyTorch | CuPy | CPU/CUDA | torch/CUDA | CUDA rate |
|---|---|---|---|---|---|---|---|
| `eigh` n = 256 | 6.29 ms | 2.89 ms | 6.24 ms | 6.25 ms | 0.46× | 0.99× | 0.00356 TF |
| `eigh` n = 1024 | 46.8 ms | 67.2 ms | 45.8 ms | 45.9 ms | 1.44× | 0.98× | 0.0306 TF |
| `eigh` n = 4096 | 1.49e+03 ms | 2.19e+03 ms | 1.45e+03 ms | 1.48e+03 ms | 1.48× | 0.98× | 0.0617 TF |
| `eigvalsh` n = 256 | 5.6 ms | 1.63 ms | 5.56 ms | 5.54 ms | 0.29× | 0.99× | 0.00399 TF |
| `eigvalsh` n = 1024 | 31.9 ms | 28.9 ms | 31 ms | 31 ms | 0.91× | 0.97× | 0.0449 TF |
| `eigvalsh` n = 4096 | 853 ms | 905 ms | 832 ms | — | 1.06× | 0.98× | 0.107 TF |

### c64: the complex Hermitian case at n = 1024

| case | CUDA | CPU OpenBLAS | PyTorch | CuPy | CPU/CUDA | torch/CUDA |
|---|---|---|---|---|---|---|
| `eigh` | 106 ms | 152 ms | 104 ms | — | 1.44× | 0.98× |
| `eigvalsh` | 55.8 ms | 66.5 ms | 54.3 ms | — | 1.19× | 0.97× |

### f32: 1000-matrix stacks and the per-matrix host cost

| stack | op | CUDA 1000× | CUDA per matrix | CUDA 16-stack enqueue per matrix | CPU 1000× | CPU per matrix | torch 1000× | cupy 1000× |
|---|---|---|---|---|---|---|---|---|
| 16×16 | `eigh` | 78 ms | 78 µs | 76.7 µs | 14.9 ms | 14.9 µs | 183 µs | 178 µs |
| 16×16 | `eigvalsh` | 70.8 ms | 70.8 µs | 68.6 µs | 8.12 ms | 8.12 µs | 171 µs | 164 µs |
| 64×64 | `eigh` | 402 ms | 402 µs | 395 µs | 157 ms | 157 µs | 6.25 ms | 51.5 ms |
| 64×64 | `eigvalsh` | 192 ms | 192 µs | 180 µs | 64.3 ms | 64.3 µs | 3.8 ms | 50.4 ms |

### f64: 1000-matrix stacks and the per-matrix host cost

| stack | op | CUDA 1000× | CUDA per matrix | CUDA 16-stack enqueue per matrix | CPU 1000× | CPU per matrix | torch 1000× | cupy 1000× |
|---|---|---|---|---|---|---|---|---|
| 16×16 | `eigh` | 324 ms | 324 µs | 305 µs | 16.8 ms | 16.8 µs | 4.13 ms | — |
| 16×16 | `eigvalsh` | 309 ms | 309 µs | 295 µs | 9.33 ms | 9.33 µs | 3.88 ms | — |
| 64×64 | `eigh` | 1.31e+03 ms | 1.31 ms | 1.25 ms | 259 ms | 259 µs | 61.7 ms | — |
| 64×64 | `eigvalsh` | 995 ms | 995 µs | 936 µs | 87.9 ms | 87.9 µs | 50.5 ms | — |

### Generalized `eigh((a, b))` at n = 1024 (itype 1)

| dtype | op | CUDA | CPU OpenBLAS | SciPy | CPU/CUDA |
|---|---|---|---|---|---|
| f32 | `eigh` | 12.2 ms | 54.6 ms | 75.1 ms | 4.47× |
| f32 | `eigvalsh` | 11.1 ms | 48.5 ms | 56.5 ms | 4.38× |
| f64 | `eigh` | 63.3 ms | 128 ms | 109 ms | 2.02× |
| f64 | `eigvalsh` | 43.9 ms | 113 ms | 72 ms | 2.57× |
