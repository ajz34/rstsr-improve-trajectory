// Compute-family probe: which typed cuBLAS entries honor the handle math modes.
// For each (routine, dtype, mode): two calls on freshly restored inputs; relative difference of
// the second call against DEFAULT, its time, and the retained-mantissa readback (sentinel -12345
// untouched => the vendor ran native arithmetic).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <functional>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %d %s\n",__LINE__,cudaGetErrorString(e));exit(1);} } while(0)

static double prng(size_t i) {
    uint64_t x = (uint64_t)i * 6364136223846793005ULL + 1442695040888963407ULL;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    return ((double)(x >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
}

template <typename T> static double rel(const std::vector<T>& a, const std::vector<T>& b);
template <> double rel<double>(const std::vector<double>& a, const std::vector<double>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n = std::max(n, std::fabs(a[i] - b[i])); d = std::max(d, std::fabs(b[i])); }
    return d > 0 ? n / d : n;
}
template <> double rel<float>(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n = std::max(n, std::fabs((double)a[i] - (double)b[i])); d = std::max(d, std::fabs((double)b[i])); }
    return d > 0 ? n / d : n;
}
template <> double rel<cuDoubleComplex>(const std::vector<cuDoubleComplex>& a, const std::vector<cuDoubleComplex>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n = std::max(n, std::hypot(a[i].x - b[i].x, a[i].y - b[i].y)); d = std::max(d, std::hypot(b[i].x, b[i].y)); }
    return d > 0 ? n / d : n;
}
template <> double rel<cuComplex>(const std::vector<cuComplex>& a, const std::vector<cuComplex>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n = std::max(n, std::hypot((double)a[i].x - b[i].x, (double)a[i].y - b[i].y)); d = std::max(d, std::hypot((double)b[i].x, (double)b[i].y)); }
    return d > 0 ? n / d : n;
}

static const int SENT = -12345;
struct Mode { const char* name; cublasMath_t math; cublasEmulationStrategy_t strat; };
static const Mode MODES[] = {
    {"DEFAULT ", CUBLAS_DEFAULT_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT},
    {"F64_EAGR", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_EAGER},
    {"F64_PERF", CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, CUBLAS_EMULATION_STRATEGY_PERFORMANT},
    {"TF32    ", CUBLAS_TF32_TENSOR_OP_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT},
    {"BF16X9E ", CUBLAS_FP32_EMULATED_BF16X9_MATH, CUBLAS_EMULATION_STRATEGY_EAGER},
    {"PEDANTIC", CUBLAS_PEDANTIC_MATH, CUBLAS_EMULATION_STRATEGY_DEFAULT},
};
static const int NM = 6;

static cublasHandle_t H;
static int* BITS;
static void* WS;
static cudaEvent_t EA, EB;

static void setmode(int m) {
    cublasSetMathMode(H, CUBLAS_DEFAULT_MATH);
    cublasSetEmulationStrategy(H, CUBLAS_EMULATION_STRATEGY_DEFAULT);
    cublasSetFixedPointEmulationMantissaControl(H, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC);
    cublasSetFixedPointEmulationMaxMantissaBitCount(H, 0);
    cublasSetWorkspace(H, WS, 512ULL << 20);
    cublasSetFixedPointEmulationMantissaBitCountPointer(H, BITS);
    cublasSetMathMode(H, MODES[m].math);
    cublasSetEmulationStrategy(H, MODES[m].strat);
}

// Timing of the call made between `start()` and `stop()`; the restore copy lies before `start()`.
static void start() { CK(cudaEventRecord(EA)); }
static float stop() {
    CK(cudaEventRecord(EB));
    CK(cudaEventSynchronize(EB));
    float ms;
    CK(cudaEventElapsedTime(&ms, EA, EB));
    return ms;
}

// One case: `restore` re-establishes the inputs, `call` runs the routine once, the result is
// `nel` elements of `T` at `dc`. Every mode runs the call twice (warmup + timed) on restored
// inputs, so an in-place routine never reads a clobbered operand.
template <typename T>
static void run(const char* routine, T* dc, size_t nel, const std::function<void()>& restore, const std::function<void()>& call) {
    std::vector<T> ref;
    for (int m = 0; m < NM; ++m) {
        setmode(m);
        CK(cudaMemcpy(BITS, &SENT, sizeof(int), cudaMemcpyHostToDevice));
        restore();
        call();
        CK(cudaDeviceSynchronize());
        std::vector<T> out(nel);
        CK(cudaMemcpy(out.data(), dc, nel * sizeof(T), cudaMemcpyDeviceToHost));
        int bits = 0;
        CK(cudaMemcpy(&bits, BITS, 4, cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = out;
        restore();
        CK(cudaDeviceSynchronize());
        start();
        call();
        float ms = stop();
        printf("%-18s %-8s | %8.3f ms | bits=%-6d | diff_vs_default=%.3e\n", routine, MODES[m].name, ms, bits, rel(out, ref));
    }
    printf("\n");
}

int main() {
    int N = 2048;
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    cublasCreate(&H);
    int v = 0; cublasGetVersion(H, &v);
    printf("GPU: %s (CC %d.%d), cuBLAS=%d; N=%d\n\n", prop.name, prop.major, prop.minor, v, N);
    CK(cudaMalloc(&BITS, 4));
    CK(cudaMalloc(&WS, 512ULL << 20));
    cudaEventCreate(&EA); cudaEventCreate(&EB);

    size_t nn = (size_t)N * N;
    std::vector<double> A(nn), B(nn), L(nn, 0.0), b(N);
    std::vector<float> Af(nn), Bf(nn), bf(N);
    std::vector<cuDoubleComplex> Z(nn), ZL(nn);
    std::vector<cuComplex> C(nn);
    for (size_t i = 0; i < nn; ++i) {
        A[i] = 0.05 * prng(i + 1);
        B[i] = 0.05 * prng(i + 777777);
        Af[i] = (float)(0.5 * prng(i + 5));
        Bf[i] = (float)(0.5 * prng(i + 9));
        Z[i] = make_cuDoubleComplex(0.03 * prng(i + 3), 0.03 * prng(i + 999999));
        ZL[i] = make_cuDoubleComplex(0, 0);
        C[i] = make_cuComplex((float)prng(i + 31), (float)prng(i + 41));
    }
    for (int i = 0; i < N; ++i) { b[i] = prng(i + 4242); bf[i] = (float)prng(i + 4243); }
    for (int j = 0; j < N; ++j) {
        L[(size_t)j * N + j] = 1.0;
        ZL[(size_t)j * N + j] = make_cuDoubleComplex(1.0, 0.0);
        for (int i = j + 1; i < N; ++i) {
            L[(size_t)j * N + i] = 0.3 / N * prng((size_t)j * N + i);
            ZL[(size_t)j * N + i] = make_cuDoubleComplex(0.2 / N * prng((size_t)j * N + i), 0.2 / N * prng((size_t)j * N + i + 55555));
        }
    }

    double *dA, *dB, *dL, *dC, *db, *dx; float *dAf, *dCf; cuDoubleComplex *dZ, *dZL, *dZC, *dZx; cuComplex *dCc;
    CK(cudaMalloc(&dA, nn * 8)); CK(cudaMalloc(&dB, nn * 8)); CK(cudaMalloc(&dL, nn * 8)); CK(cudaMalloc(&dC, nn * 8)); CK(cudaMalloc(&db, N * 8)); CK(cudaMalloc(&dx, N * 8));
    CK(cudaMalloc(&dAf, nn * 4)); CK(cudaMalloc(&dCf, nn * 4));
    CK(cudaMalloc(&dZ, nn * 16)); CK(cudaMalloc(&dZL, nn * 16)); CK(cudaMalloc(&dZC, nn * 16)); CK(cudaMalloc(&dZx, N * 16)); CK(cudaMalloc(&dCc, nn * 8));
    CK(cudaMemcpy(dA, A.data(), nn * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dL, L.data(), nn * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dAf, Af.data(), nn * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dZ, Z.data(), nn * 16, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dZL, ZL.data(), nn * 16, cudaMemcpyHostToDevice));
    double one = 1.0, zero = 0.0;
    float onef = 1.0f, zerof = 0.0f;
    cuDoubleComplex zone = make_cuDoubleComplex(1.0, 0.0), zzero = make_cuDoubleComplex(0.0, 0.0);
    cuComplex cone = make_cuComplex(1.0f, 0.0f), czero = make_cuComplex(0.0f, 0.0f);
    auto h2d = [](void* dst, const void* src, size_t bytes) { CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice)); };
    auto nothing = [] {};

    printf("=== BLAS-3 typed entries (handle math mode), f64 ===\n");
    run<double>("Dgemm", dC, nn, [&] { h2d(dB, B.data(), nn * 8); }, [&] { cublasDgemm(H, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dA, N, dB, N, &zero, dC, N); });
    run<double>("Dtrmm", dC, nn, [&] { h2d(dB, B.data(), nn * 8); }, [&] { cublasDtrmm(H, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, N, N, &one, dL, N, dB, N, dC, N); });
    run<double>("Dtrsm", dC, nn, [&] { h2d(dC, B.data(), nn * 8); }, [&] { cublasDtrsm(H, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, N, N, &one, dL, N, dC, N); });
    run<double>("Dsymm", dC, nn, [&] { h2d(dB, B.data(), nn * 8); }, [&] { cublasDsymm(H, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, N, N, &one, dA, N, dB, N, &zero, dC, N); });
    run<double>("Dsyrk", dC, nn, nothing, [&] { cublasDsyrk(H, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &one, dA, N, &zero, dC, N); });
    run<double>("Dsyr2k", dC, nn, nothing, [&] { cublasDsyr2k(H, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &one, dA, N, dB, N, &zero, dC, N); });
    run<double>("Dsyrkx", dC, nn, nothing, [&] { cublasDsyrkx(H, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &one, dA, N, dB, N, &zero, dC, N); });
    printf("=== BLAS-3 typed entries, c64 ===\n");
    run<cuDoubleComplex>("Zgemm", dZC, nn, nothing, [&] { cublasZgemm(H, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &zone, dZ, N, dZL, N, &zzero, dZC, N); });
    run<cuDoubleComplex>("Ztrmm", dZC, nn, nothing, [&] { cublasZtrmm(H, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, N, N, &zone, dZL, N, dZ, N, dZC, N); });
    run<cuDoubleComplex>("Zhemm", dZC, nn, nothing, [&] { cublasZhemm(H, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, N, N, &zone, dZ, N, dZL, N, &zzero, dZC, N); });
    run<cuDoubleComplex>("Zherk", dZC, nn, nothing, [&] { cublasZherk(H, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &one, dZ, N, &zero, dZC, N); });
    run<cuDoubleComplex>("Zher2k", dZC, nn, nothing, [&] { cublasZher2k(H, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &zone, dZ, N, dZL, N, &zero, dZC, N); });
    run<cuDoubleComplex>("Zsyrk", dZC, nn, nothing, [&] { cublasZsyrk(H, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &zone, dZ, N, &zzero, dZC, N); });
    printf("=== BLAS-2 boundary (matrix-vector), f64 / c64 ===\n");
    run<double>("Dtrsv", db, N, [&] { h2d(db, b.data(), N * 8); }, [&] { cublasDtrsv(H, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, N, dL, N, db, 1); });
    run<double>("Dgemv", db, N, [&] { h2d(dx, b.data(), N * 8); }, [&] { cublasDgemv(H, CUBLAS_OP_N, N, N, &one, dA, N, dx, 1, &zero, db, 1); });
    run<double>("Dgemv_T", db, N, [&] { h2d(dx, b.data(), N * 8); }, [&] { cublasDgemv(H, CUBLAS_OP_T, N, N, &one, dA, N, dx, 1, &zero, db, 1); });
    run<cuDoubleComplex>("Zgemv", dZC, N, [&] { h2d(dZx, Z.data(), N * 16); }, [&] { cublasZgemv(H, CUBLAS_OP_N, N, N, &zone, dZ, N, dZx, 1, &zzero, dZC, 1); });
    printf("=== BLAS-3 typed entries, f32 / c32 ===\n");
    run<float>("Sgemm", dCf, nn, nothing, [&] { cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &onef, dAf, N, dAf, N, &zerof, dCf, N); });
    run<float>("Strmm", dCf, nn, nothing, [&] { cublasStrmm(H, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, N, N, &onef, dAf, N, dAf, N, dCf, N); });
    run<float>("Strsm", dCf, nn, [&] { h2d(dCf, Bf.data(), nn * 4); }, [&] { cublasStrsm(H, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, N, N, &onef, dAf, N, dCf, N); });
    run<float>("Ssymm", dCf, nn, nothing, [&] { cublasSsymm(H, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, N, N, &onef, dAf, N, dAf, N, &zerof, dCf, N); });
    run<float>("Ssyrk", dCf, nn, nothing, [&] { cublasSsyrk(H, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &onef, dAf, N, &zerof, dCf, N); });
    run<float>("Ssyr2k", dCf, nn, nothing, [&] { cublasSsyr2k(H, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &onef, dAf, N, dAf, N, &zerof, dCf, N); });
    run<float>("Sgemv", dCf, N, [&] { h2d(dx, bf.data(), N * 4); }, [&] { cublasSgemv(H, CUBLAS_OP_N, N, N, &onef, dAf, N, (const float*)dx, 1, &zerof, dCf, 1); });
    // c32 operands: reinterpret the c64 fixture buffers (same width), results in dCc.
    run<cuComplex>("Cgemm", dCc, nn, nothing, [&] { cublasCgemm(H, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &cone, (const cuComplex*)dZ, N, (const cuComplex*)dZL, N, &czero, dCc, N); });
    run<cuComplex>("Csyrk", dCc, nn, nothing, [&] { cublasCsyrk(H, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, N, &cone, (const cuComplex*)dZ, N, &czero, dCc, N); });
    run<cuComplex>("Ctrsm", dCc, nn, [&] { h2d(dCc, Z.data(), nn * 8); }, [&] { cublasCtrsm(H, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT, N, N, &cone, (const cuComplex*)dZL, N, dCc, N); });
    run<cuComplex>("Cgemv", dCc, N, [&] { h2d(dZx, Z.data(), N * 16); }, [&] { cublasCgemv(H, CUBLAS_OP_N, N, N, &cone, (const cuComplex*)dZL, N, (const cuComplex*)dZx, 1, &czero, dCc, 1); });

    cudaFree(dA); cudaFree(dB); cudaFree(dL); cudaFree(dC); cudaFree(db); cudaFree(dx); cudaFree(dAf); cudaFree(dCf);
    cudaFree(dZ); cudaFree(dZL); cudaFree(dZC); cudaFree(dZx); cudaFree(dCc);
    cudaFree(BITS); cudaFree(WS);
    cublasDestroy(H);
    return 0;
}
