#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

static const int SENTINEL = -12345;

struct Timer {
    cudaEvent_t a, b;
    Timer() { CHECK_CUDA(cudaEventCreate(&a)); CHECK_CUDA(cudaEventCreate(&b)); }
    ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start() { CHECK_CUDA(cudaEventRecord(a)); }
    float stop() {
        CHECK_CUDA(cudaEventRecord(b));
        CHECK_CUDA(cudaEventSynchronize(b));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

static double prng(size_t i) {
    uint64_t x = (uint64_t)i * 6364136223846793005ULL + 1442695040888963407ULL;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    return ((double)(x >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
}

template <typename T>
static double max_rel_diff(const std::vector<T>& a, const std::vector<T>& b);

template <>
double max_rel_diff<float>(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, std::fabs((double)a[i] - (double)b[i]));
        den = std::max(den, std::fabs((double)b[i]));
    }
    return den > 0 ? num / den : num;
}

template <>
double max_rel_diff<double>(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, std::fabs(a[i] - b[i]));
        den = std::max(den, std::fabs(b[i]));
    }
    return den > 0 ? num / den : num;
}

template <>
double max_rel_diff<cuComplex>(const std::vector<cuComplex>& a, const std::vector<cuComplex>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double dr = (double)a[i].x - (double)b[i].x;
        double di = (double)a[i].y - (double)b[i].y;
        num = std::max(num, std::hypot(dr, di));
        den = std::max(den, std::hypot((double)b[i].x, (double)b[i].y));
    }
    return den > 0 ? num / den : num;
}

template <>
double max_rel_diff<cuDoubleComplex>(const std::vector<cuDoubleComplex>& a, const std::vector<cuDoubleComplex>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double dr = a[i].x - b[i].x;
        double di = a[i].y - b[i].y;
        num = std::max(num, std::hypot(dr, di));
        den = std::max(den, std::hypot(b[i].x, b[i].y));
    }
    return den > 0 ? num / den : num;
}

static void reset_handle(cublasHandle_t h) {
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT);
    cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC);
    cublasSetFixedPointEmulationMaxMantissaBitCount(h, 0);
    cublasSetFixedPointEmulationMantissaBitCountPointer(h, nullptr);
    cublasSetStream(h, 0);
}

// ---------- TRSM probes ----------
static void probe_strsm(cublasHandle_t h, void* ws512, int n, int nrhs) {
    std::vector<float> hA((size_t)n * n, 0.0f), hB((size_t)n * nrhs);
    for (int j = 0; j < n; ++j) {
        hA[(size_t)j * n + j] = 1.0f;
        for (int i = j + 1; i < n; ++i)
            hA[(size_t)j * n + i] = (float)(0.5 / n * prng((size_t)j * n + i));
    }
    for (size_t i = 0; i < hB.size(); ++i) hB[i] = (float)prng(i + 1234567);

    float *dA, *dB;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));

    struct Case { const char* name; cublasMath_t math; cublasEmulationStrategy_t strat; size_t ws; };
    Case cases[] = {
        {"DEFAULT", CUBLAS_DEFAULT_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT, 0},
        {"PEDANTIC", CUBLAS_PEDANTIC_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT, 0},
        {"TF32", CUBLAS_TF32_TENSOR_OP_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT, 0},
        {"BF16X9_EAGER", CUBLAS_FP32_EMULATED_BF16X9_MATH, CUBLAS_EMULATION_STRATEGY_EAGER, 512ULL<<20},
    };

    std::vector<float> ref;
    Timer t;
    float alpha = 1.0f;
    for (auto& c : cases) {
        reset_handle(h);
        if (c.ws > 0) cublasSetWorkspace(h, ws512, c.ws);
        cublasSetMathMode(h, c.math);
        cublasSetEmulationStrategy(h, c.strat);

        // warmup
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));
        cublasStatus_t st = cublasStrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, nrhs, &alpha, dA, n, dB, n);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));
        t.start();
        st = cublasStrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, nrhs, &alpha, dA, n, dB, n);
        float ms = t.stop();

        std::vector<float> out(hB.size());
        CHECK_CUDA(cudaMemcpy(out.data(), dB, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = out;
        double diff = max_rel_diff(out, ref);
        printf("Strsm  N=%-4d RHS=%-4d | %-18s | st=%d | %7.3f ms | diff_vs_def=%.3e\n", n, nrhs, c.name, (int)st, ms, diff);
    }
    cudaFree(dA); cudaFree(dB);
}

static void probe_dtrsm(cublasHandle_t h, void* ws512, int* d_bits, int n, int nrhs) {
    std::vector<double> hA((size_t)n * n, 0.0), hB((size_t)n * nrhs);
    for (int j = 0; j < n; ++j) {
        hA[(size_t)j * n + j] = 1.0;
        for (int i = j + 1; i < n; ++i)
            hA[(size_t)j * n + i] = (0.5 / n) * prng((size_t)j * n + i);
    }
    for (size_t i = 0; i < hB.size(); ++i) hB[i] = prng(i + 1234567);

    double *dA, *dB;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(double)));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));

    struct Case { const char* name; cublasMath_t math; cublasEmulationStrategy_t strat; int fixed_bits; size_t ws; };
    Case cases[] = {
        {"DEFAULT", CUBLAS_DEFAULT_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT, 0, 0},
        {"PEDANTIC", CUBLAS_PEDANTIC_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT, 0, 0},
        {"FP64_PERF_ws0", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_PERFORMANT, 0, 0},
        {"FP64_PERF_ws512", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_PERFORMANT, 0, 512ULL<<20},
        {"FP64_EAGER_ws0", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_EAGER, 0, 0},
        {"FP64_EAGER_ws512", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_EAGER, 0, 512ULL<<20},
        {"FP64_FIX40_ws512", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_EAGER, 40, 512ULL<<20},
    };

    std::vector<double> ref;
    Timer t;
    double alpha = 1.0;
    for (auto& c : cases) {
        reset_handle(h);
        if (c.ws > 0) cublasSetWorkspace(h, ws512, c.ws);
        cublasSetMathMode(h, c.math);
        cublasSetEmulationStrategy(h, c.strat);
        if (c.fixed_bits > 0) {
            cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
            cublasSetFixedPointEmulationMaxMantissaBitCount(h, c.fixed_bits);
        }
        cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_bits);

        // warmup
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice));
        cublasStatus_t st = cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, nrhs, &alpha, dA, n, dB, n);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(d_bits, &SENTINEL, sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        st = cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, nrhs, &alpha, dA, n, dB, n);
        float ms = t.stop();

        int bits = 0;
        CHECK_CUDA(cudaMemcpy(&bits, d_bits, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<double> out(hB.size());
        CHECK_CUDA(cudaMemcpy(out.data(), dB, out.size() * sizeof(double), cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = out;
        double diff = max_rel_diff(out, ref);
        printf("Dtrsm  N=%-4d RHS=%-4d | %-18s | st=%d | %7.3f ms | bits=%-6d | diff_vs_def=%.3e\n", n, nrhs, c.name, (int)st, ms, bits, diff);
    }
    cudaFree(dA); cudaFree(dB);
}

static void probe_ztrsm(cublasHandle_t h, void* ws512, int* d_bits, int n, int nrhs) {
    std::vector<cuDoubleComplex> hA((size_t)n * n, make_cuDoubleComplex(0, 0)), hB((size_t)n * nrhs);
    for (int j = 0; j < n; ++j) {
        hA[(size_t)j * n + j] = make_cuDoubleComplex(1.0, 0.0);
        for (int i = j + 1; i < n; ++i)
            hA[(size_t)j * n + i] = make_cuDoubleComplex((0.35 / n) * prng((size_t)j * n + i), (0.35 / n) * prng((size_t)j * n + i + 999999));
    }
    for (size_t i = 0; i < hB.size(); ++i) hB[i] = make_cuDoubleComplex(prng(i + 123), prng(i + 456789));

    cuDoubleComplex *dA, *dB;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));

    struct Case { const char* name; cublasMath_t math; cublasEmulationStrategy_t strat; int fixed_bits; size_t ws; };
    Case cases[] = {
        {"DEFAULT", CUBLAS_DEFAULT_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT, 0, 0},
        {"FP64_EAGER_ws512", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_EAGER, 0, 512ULL<<20},
        {"FP64_FIX40_ws512", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_EAGER, 40, 512ULL<<20},
    };

    std::vector<cuDoubleComplex> ref;
    Timer t;
    cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
    for (auto& c : cases) {
        reset_handle(h);
        if (c.ws > 0) cublasSetWorkspace(h, ws512, c.ws);
        cublasSetMathMode(h, c.math);
        cublasSetEmulationStrategy(h, c.strat);
        if (c.fixed_bits > 0) {
            cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
            cublasSetFixedPointEmulationMaxMantissaBitCount(h, c.fixed_bits);
        }
        cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_bits);

        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        cublasStatus_t st = cublasZtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, nrhs, &alpha, dA, n, dB, n);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(d_bits, &SENTINEL, sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        t.start();
        st = cublasZtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, nrhs, &alpha, dA, n, dB, n);
        float ms = t.stop();

        int bits = 0;
        CHECK_CUDA(cudaMemcpy(&bits, d_bits, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<cuDoubleComplex> out(hB.size());
        CHECK_CUDA(cudaMemcpy(out.data(), dB, out.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = out;
        double diff = max_rel_diff(out, ref);
        printf("Ztrsm  N=%-4d RHS=%-4d | %-18s | st=%d | %7.3f ms | bits=%-6d | diff_vs_def=%.3e\n", n, nrhs, c.name, (int)st, ms, bits, diff);
    }
    cudaFree(dA); cudaFree(dB);
}

static void probe_ctrsm(cublasHandle_t h, int n, int nrhs) {
    std::vector<cuComplex> hA((size_t)n * n, make_cuComplex(0, 0)), hB((size_t)n * nrhs);
    for (int j = 0; j < n; ++j) {
        hA[(size_t)j * n + j] = make_cuComplex(1.0f, 0.0f);
        for (int i = j + 1; i < n; ++i)
            hA[(size_t)j * n + i] = make_cuComplex((float)((0.35 / n) * prng((size_t)j * n + i)), (float)((0.35 / n) * prng((size_t)j * n + i + 999999)));
    }
    for (size_t i = 0; i < hB.size(); ++i) hB[i] = make_cuComplex((float)prng(i + 123), (float)prng(i + 456789));

    cuComplex *dA, *dB;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(cuComplex)));
    CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(cuComplex)));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));

    cublasMath_t modes[] = {CUBLAS_DEFAULT_MATH, CUBLAS_PEDANTIC_MATH, CUBLAS_TF32_TENSOR_OP_MATH};
    const char* names[] = {"DEFAULT", "PEDANTIC", "TF32"};
    std::vector<cuComplex> ref;
    Timer t;
    cuComplex alpha = make_cuComplex(1.0f, 0.0f);
    for (int k = 0; k < 3; ++k) {
        reset_handle(h);
        cublasSetMathMode(h, modes[k]);
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
        cublasCtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, nrhs, &alpha, dA, n, dB, n);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(cuComplex), cudaMemcpyHostToDevice));
        t.start();
        cublasStatus_t st = cublasCtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, nrhs, &alpha, dA, n, dB, n);
        float ms = t.stop();

        std::vector<cuComplex> out(hB.size());
        CHECK_CUDA(cudaMemcpy(out.data(), dB, out.size() * sizeof(cuComplex), cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = out;
        double diff = max_rel_diff(out, ref);
        printf("Ctrsm  N=%-4d RHS=%-4d | %-18s | st=%d | %7.3f ms | diff_vs_def=%.3e\n", n, nrhs, names[k], (int)st, ms, diff);
    }
    cudaFree(dA); cudaFree(dB);
}

// ---------- SYRK probes (classic + cuBLASLt FILL_MODE) ----------
static void probe_syrk_classic(cublasHandle_t h, void* ws512, int* d_bits, int n) {
    // Ssyrk
    {
        std::vector<float> hA((size_t)n * n);
        for (size_t i = 0; i < hA.size(); ++i) hA[i] = (float)prng(i + 77);
        float *dA, *dC;
        CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dC, hA.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
        float alpha = 1.0f, beta = 0.0f;
        std::vector<float> ref;
        Timer t;
        cublasMath_t modes[] = {CUBLAS_DEFAULT_MATH, CUBLAS_PEDANTIC_MATH, CUBLAS_TF32_TENSOR_OP_MATH};
        const char* names[] = {"DEFAULT", "PEDANTIC", "TF32"};
        for (int k = 0; k < 3; ++k) {
            reset_handle(h);
            cublasSetMathMode(h, modes[k]);
            cublasSsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &alpha, dA, n, &beta, dC, n);
            CHECK_CUDA(cudaDeviceSynchronize());
            t.start();
            cublasStatus_t st = cublasSsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &alpha, dA, n, &beta, dC, n);
            float ms = t.stop();
            std::vector<float> out(hA.size());
            CHECK_CUDA(cudaMemcpy(out.data(), dC, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            // compare lower triangle only
            std::vector<float> tri;
            for (int j = 0; j < n; ++j) for (int i = j; i < n; ++i) tri.push_back(out[(size_t)j * n + i]);
            if (ref.empty()) ref = tri;
            printf("Ssyrk  N=%-4d          | %-18s | st=%d | %7.3f ms | diff_vs_def=%.3e\n", n, names[k], (int)st, ms, max_rel_diff(tri, ref));
        }
        cudaFree(dA); cudaFree(dC);
    }
    // Dsyrk
    {
        std::vector<double> hA((size_t)n * n);
        for (size_t i = 0; i < hA.size(); ++i) hA[i] = prng(i + 77);
        double *dA, *dC;
        CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&dC, hA.size() * sizeof(double)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        double alpha = 1.0, beta = 0.0;
        std::vector<double> ref;
        Timer t;
        struct Case { const char* name; cublasMath_t math; cublasEmulationStrategy_t strat; int fixed_bits; size_t ws; };
        Case cases[] = {
            {"DEFAULT", CUBLAS_DEFAULT_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT, 0, 0},
            {"FP64_PERF_ws512", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_PERFORMANT, 0, 512ULL<<20},
            {"FP64_EAGER_ws0", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_EAGER, 0, 0},
            {"FP64_EAGER_ws512", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_EAGER, 0, 512ULL<<20},
            {"FP64_FIX40_ws512", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_EAGER, 40, 512ULL<<20},
        };
        for (auto& c : cases) {
            reset_handle(h);
            if (c.ws > 0) cublasSetWorkspace(h, ws512, c.ws);
            cublasSetMathMode(h, c.math);
            cublasSetEmulationStrategy(h, c.strat);
            if (c.fixed_bits > 0) {
                cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
                cublasSetFixedPointEmulationMaxMantissaBitCount(h, c.fixed_bits);
            }
            cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_bits);
            cublasDsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &alpha, dA, n, &beta, dC, n);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(d_bits, &SENTINEL, sizeof(int), cudaMemcpyHostToDevice));
            t.start();
            cublasStatus_t st = cublasDsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &alpha, dA, n, &beta, dC, n);
            float ms = t.stop();
            int bits = 0;
            CHECK_CUDA(cudaMemcpy(&bits, d_bits, sizeof(int), cudaMemcpyDeviceToHost));
            std::vector<double> out(hA.size());
            CHECK_CUDA(cudaMemcpy(out.data(), dC, out.size() * sizeof(double), cudaMemcpyDeviceToHost));
            std::vector<double> tri;
            for (int j = 0; j < n; ++j) for (int i = j; i < n; ++i) tri.push_back(out[(size_t)j * n + i]);
            if (ref.empty()) ref = tri;
            printf("Dsyrk  N=%-4d          | %-18s | st=%d | %7.3f ms | bits=%-6d | diff_vs_def=%.3e\n", n, c.name, (int)st, ms, bits, max_rel_diff(tri, ref));
        }
        cudaFree(dA); cudaFree(dC);
    }
    // Zsyrk
    {
        std::vector<cuDoubleComplex> hA((size_t)n * n);
        for (size_t i = 0; i < hA.size(); ++i) hA[i] = make_cuDoubleComplex(prng(i + 77), prng(i + 9999));
        cuDoubleComplex *dA, *dC;
        CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(cuDoubleComplex)));
        CHECK_CUDA(cudaMalloc(&dC, hA.size() * sizeof(cuDoubleComplex)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0), beta = make_cuDoubleComplex(0.0, 0.0);
        std::vector<cuDoubleComplex> ref;
        Timer t;
        struct Case { const char* name; cublasMath_t math; cublasEmulationStrategy_t strat; size_t ws; };
        Case cases[] = {
            {"DEFAULT", CUBLAS_DEFAULT_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT, 0},
            {"FP64_EAGER_ws512", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_EAGER, 512ULL<<20},
        };
        for (auto& c : cases) {
            reset_handle(h);
            if (c.ws > 0) cublasSetWorkspace(h, ws512, c.ws);
            cublasSetMathMode(h, c.math);
            cublasSetEmulationStrategy(h, c.strat);
            cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_bits);
            cublasZsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &alpha, dA, n, &beta, dC, n);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(d_bits, &SENTINEL, sizeof(int), cudaMemcpyHostToDevice));
            t.start();
            cublasStatus_t st = cublasZsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &alpha, dA, n, &beta, dC, n);
            float ms = t.stop();
            int bits = 0;
            CHECK_CUDA(cudaMemcpy(&bits, d_bits, sizeof(int), cudaMemcpyDeviceToHost));
            std::vector<cuDoubleComplex> out(hA.size());
            CHECK_CUDA(cudaMemcpy(out.data(), dC, out.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
            std::vector<cuDoubleComplex> tri;
            for (int j = 0; j < n; ++j) for (int i = j; i < n; ++i) tri.push_back(out[(size_t)j * n + i]);
            if (ref.empty()) ref = tri;
            printf("Zsyrk  N=%-4d          | %-18s | st=%d | %7.3f ms | bits=%-6d | diff_vs_def=%.3e\n", n, c.name, (int)st, ms, bits, max_rel_diff(tri, ref));
        }
        cudaFree(dA); cudaFree(dC);
    }
}

static void probe_lt_syrk(cublasLtHandle_t lt, void* ws512, int n) {
    struct Case { const char* name; cudaDataType_t dtype; cublasComputeType_t ctype; bool eager; size_t ws; };
    Case cases[] = {
        {"Lt_SYRK_f32_TF32", CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32, false, 32ULL<<20},
        {"Lt_SYRK_f64_64F", CUDA_R_64F, CUBLAS_COMPUTE_64F, false, 32ULL<<20},
        {"Lt_SYRK_f64_EMU_512M", CUDA_R_64F, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, true, 512ULL<<20},
        {"Lt_SYRK_c64_EMU_512M", CUDA_C_64F, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, true, 512ULL<<20},
    };
    for (auto& c : cases) {
        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, c.ctype, c.dtype);
        cublasOperation_t opN = CUBLAS_OP_N, opT = CUBLAS_OP_T;
        cublasFillMode_t fill = CUBLAS_FILL_MODE_LOWER;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT));
        cublasStatus_t st_fill = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FILL_MODE, &fill, sizeof(fill));
        cublasLtEmulationDesc_t edesc = nullptr;
        if (c.eager) {
            cublasLtEmulationDescCreate(&edesc);
            cudaEmulationStrategy_t strat = CUDA_EMULATION_STRATEGY_EAGER;
            cublasLtEmulationDescSetAttribute(edesc, CUBLASLT_EMULATION_DESC_STRATEGY, &strat, sizeof(strat));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, &edesc, sizeof(edesc));
        }
        cublasLtMatrixLayout_t layA, layB, layC;
        cublasLtMatrixLayoutCreate(&layA, c.dtype, n, n, n);
        cublasLtMatrixLayoutCreate(&layB, c.dtype, n, n, n);
        cublasLtMatrixLayoutCreate(&layC, c.dtype, n, n, n);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &c.ws, sizeof(c.ws));
        cublasLtMatmulHeuristicResult_t res[8];
        int returned = 0;
        cublasStatus_t st_h = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, 8, res, &returned);
        int emu_cnt = 0, uplo_cnt = 0;
        size_t min_ws = 0;
        for (int i = 0; i < returned; ++i) {
            int32_t cap_emu = 0, cap_uplo = 0;
            size_t sz = 0;
            cublasLtMatmulAlgoCapGetAttribute(&res[i].algo, CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT, &cap_emu, sizeof(cap_emu), &sz);
            cublasLtMatmulAlgoCapGetAttribute(&res[i].algo, CUBLASLT_ALGO_CAP_UPLO_SUPPORT, &cap_uplo, sizeof(cap_uplo), &sz);
            if (cap_emu) emu_cnt++;
            if (cap_uplo) uplo_cnt++;
            if (i == 0) min_ws = res[i].workspaceSize;
        }
        printf("%-22s N=%-4d | fill_st=%d heur_st=%d n=%d uplo=%d emu=%d ws0=%.2fMiB\n",
               c.name, n, (int)st_fill, (int)st_h, returned, uplo_cnt, emu_cnt, (double)min_ws / (1024.0 * 1024.0));
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(layA); cublasLtMatrixLayoutDestroy(layB); cublasLtMatrixLayoutDestroy(layC);
        if (edesc) cublasLtEmulationDescDestroy(edesc);
        cublasLtMatmulDescDestroy(desc);
    }
    (void)ws512;
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    cublasHandle_t h;
    cublasLtHandle_t lt;
    cublasCreate(&h);
    cublasLtCreate(&lt);
    int v = 0;
    cublasGetVersion(h, &v);
    printf("GPU: %s (CC %d.%d), cuBLAS=%d, cuBLASLt=%zu\n\n", prop.name, prop.major, prop.minor, v, cublasLtGetVersion());

    void* ws512 = nullptr;
    int* d_bits = nullptr;
    CHECK_CUDA(cudaMalloc(&ws512, 512ULL << 20));
    CHECK_CUDA(cudaMalloc(&d_bits, sizeof(int)));

    printf("=== TRSM PROBES ===\n");
    int trsm_cases[][2] = {{256, 32}, {256, 256}, {1024, 32}, {1024, 1024}, {2048, 2048}, {4096, 32}, {4096, 4096}};
    for (auto& tc : trsm_cases) {
        probe_strsm(h, ws512, tc[0], tc[1]);
        probe_dtrsm(h, ws512, d_bits, tc[0], tc[1]);
        if (tc[0] == 256 || tc[0] == 2048) {
            probe_ctrsm(h, tc[0], tc[1]);
            probe_ztrsm(h, ws512, d_bits, tc[0], tc[1]);
        }
        printf("\n");
    }

    printf("=== CLASSIC SYRK PROBES ===\n");
    for (int n : {512, 2048, 4096}) {
        probe_syrk_classic(h, ws512, d_bits, n);
        printf("\n");
    }

    printf("=== CUBLASLT FILL_MODE SYRK PROBES ===\n");
    for (int n : {512, 2048}) {
        probe_lt_syrk(lt, ws512, n);
    }

    cudaFree(ws512);
    cudaFree(d_bits);
    cublasLtDestroy(lt);
    cublasDestroy(h);
    return 0;
}
