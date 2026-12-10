// Round-2 follow-up probe for R2-04: does cuBLAS emulate FP64 under the default
// emulation strategy, or only under EAGER? Both routes F-1 serves: classic cublasDgemm
// under the fixed-point math mode, and cublasGemmEx with the emulated-fixedpoint compute
// type. Reference: host FP64, 512x512, max relative error against exact.
// Build/run (CUDA 13.4, libcublas 13.x): nvcc -O2 -ccbin /usr/bin/g++ probe_emu_strategy.cu
//   -o probe_emu_strategy -lcublas -lcudart && ./probe_emu_strategy

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cublas_v2.h>
#include <cuda_runtime.h>

static double now_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
static const char* strategy_name(cublasEmulationStrategy_t s) {
    switch (s) {
        case CUBLAS_EMULATION_STRATEGY_DEFAULT: return "DEFAULT";
        case CUBLAS_EMULATION_STRATEGY_PERFORMANT: return "PERFORMANT";
        case CUBLAS_EMULATION_STRATEGY_EAGER: return "EAGER";
    }
    return "?";
}

int main() {
    const int n = 512;
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { printf("no handle\n"); return 1; }
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cublasSetStream(h, stream);

    cublasEmulationStrategy_t def = CUBLAS_EMULATION_STRATEGY_DEFAULT;
    cublasGetEmulationStrategy(h, &def);
    printf("default emulation strategy: %s (%d)\n", strategy_name(def), (int)def);

    std::vector<double> A(n * n), B(n * n), C(n * n, 0.0), R(n * n, 0.0);
    for (int i = 0; i < n * n; ++i) {
        A[i] = std::sin(0.001 * i) * 0.7 + 0.1;
        B[i] = std::cos(0.002 * i) * 0.5 - 0.05;
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int kk = 0; kk < n; ++kk) acc += A[i + (size_t)kk * n] * B[kk + (size_t)j * n];
            R[i + (size_t)j * n] = acc;
        }
    printf("host reference: %.1f ms\n", now_ms(t0));

    double *dA, *dB, *dC;
    cudaMalloc(&dA, n * n * sizeof(double));
    cudaMalloc(&dB, n * n * sizeof(double));
    cudaMalloc(&dC, n * n * sizeof(double));
    cudaMemcpy(dA, A.data(), n * n * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), n * n * sizeof(double), cudaMemcpyHostToDevice);

    auto max_rel_err = [&](const std::vector<double>& got) {
        double err = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            double scale = std::max(1e-300, std::fabs(R[i]));
            err = std::max(err, std::fabs(got[i] - R[i]) / scale);
        }
        return err;
    };
    auto run = [&](const char* tag, bool ex, cublasEmulationStrategy_t strategy) {
        cublasSetEmulationStrategy(h, strategy);
        cudaMemset(dC, 0, n * n * sizeof(double));
        if (!ex) {
            cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH);
            const double alpha = 1.0, beta = 0.0;
            cublasStatus_t s = cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n);
            printf("%-18s strategy=%-9s dgemm status=%d", tag, strategy_name(strategy), (int)s);
        } else {
            cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
            const double alpha = 1.0, beta = 0.0;
            cublasStatus_t s = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, CUDA_R_64F, n, dB, CUDA_R_64F, n,
                                            &beta, dC, CUDA_R_64F, n, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT);
            printf("%-18s strategy=%-9s gemmEx status=%d", tag, strategy_name(strategy), (int)s);
        }
        cudaStreamSynchronize(stream);
        cudaMemcpy(C.data(), dC, n * n * sizeof(double), cudaMemcpyDeviceToHost);
        cublasEmulationStrategy_t after = CUBLAS_EMULATION_STRATEGY_DEFAULT;
        cublasGetEmulationStrategy(h, &after);
        printf("  max_rel_err=%.3e (strategy now %s)\n", max_rel_err(C), strategy_name(after));
    };

    run("classic math mode", false, CUBLAS_EMULATION_STRATEGY_DEFAULT);
    run("classic math mode", false, CUBLAS_EMULATION_STRATEGY_EAGER);
    run("classic math mode", false, CUBLAS_EMULATION_STRATEGY_PERFORMANT);
    run("gemmEx compute", true, CUBLAS_EMULATION_STRATEGY_DEFAULT);
    run("gemmEx compute", true, CUBLAS_EMULATION_STRATEGY_EAGER);
    run("gemmEx compute", true, CUBLAS_EMULATION_STRATEGY_PERFORMANT);

    // --- perf at the mode's use-case size: 2048^3, 5 timed iterations per cell ---
    const int big = 2048;
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaMalloc(&dA, sizeof(double) * big * big);
    cudaMalloc(&dB, sizeof(double) * big * big);
    cudaMalloc(&dC, sizeof(double) * big * big);
    cudaMemset(dA, 1, sizeof(double) * big * big);
    cudaMemset(dB, 1, sizeof(double) * big * big);
    auto bench = [&](const char* tag, bool ex, cublasEmulationStrategy_t st) {
        cublasSetEmulationStrategy(h, st);
        cublasSetMathMode(h, ex ? CUBLAS_DEFAULT_MATH : CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH);
        const double alpha = 1.0, beta = 0.0;
        for (int i = 0; i < 2; ++i) {
            if (!ex) cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, big, big, big, &alpha, dA, big, dB, big, &beta, dC, big);
            else cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, big, big, big, &alpha, dA, CUDA_R_64F, big, dB, CUDA_R_64F, big, &beta, dC, CUDA_R_64F, big, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT);
        }
        cudaStreamSynchronize(stream);
        auto t0 = std::chrono::steady_clock::now();
        const int iters = 5;
        for (int i = 0; i < iters; ++i) {
            if (!ex) cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, big, big, big, &alpha, dA, big, dB, big, &beta, dC, big);
            else cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, big, big, big, &alpha, dA, CUDA_R_64F, big, dB, CUDA_R_64F, big, &beta, dC, CUDA_R_64F, big, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT);
        }
        cudaStreamSynchronize(stream);
        double took = now_ms(t0) / iters;
        printf("%-10s strategy=%-9s %.2f ms  %.3f TF/s\n", tag,
               st == CUBLAS_EMULATION_STRATEGY_EAGER ? "EAGER" : st == CUBLAS_EMULATION_STRATEGY_PERFORMANT ? "PERFORMANT" : "DEFAULT",
               took, 2.0 * big * big * big / (took * 1e-3) / 1e12);
    };
    printf("\nperf at %d^3 (emulation use-case size):\n", big);
    bench("dgemm", false, CUBLAS_EMULATION_STRATEGY_DEFAULT);
    bench("dgemm", false, CUBLAS_EMULATION_STRATEGY_PERFORMANT);
    bench("dgemm", false, CUBLAS_EMULATION_STRATEGY_EAGER);
    bench("gemmEx", true, CUBLAS_EMULATION_STRATEGY_DEFAULT);
    bench("gemmEx", true, CUBLAS_EMULATION_STRATEGY_PERFORMANT);
    bench("gemmEx", true, CUBLAS_EMULATION_STRATEGY_EAGER);

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaStreamDestroy(stream);
    cublasDestroy(h);
    return 0;
}
