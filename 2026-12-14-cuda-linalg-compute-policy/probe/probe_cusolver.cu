#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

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

static double max_rel_diff_d(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, std::fabs(a[i] - b[i]));
        den = std::max(den, std::fabs(b[i]));
    }
    return den > 0 ? num / den : num;
}

static double max_rel_diff_f(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, std::fabs((double)a[i] - (double)b[i]));
        den = std::max(den, std::fabs((double)b[i]));
    }
    return den > 0 ? num / den : num;
}

static double max_rel_diff_z(const std::vector<cuDoubleComplex>& a, const std::vector<cuDoubleComplex>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, std::hypot(a[i].x - b[i].x, a[i].y - b[i].y));
        den = std::max(den, std::hypot(b[i].x, b[i].y));
    }
    return den > 0 ? num / den : num;
}

struct ModeCfg {
    const char* name;
    cusolverMathMode_t math;
    cudaEmulationStrategy_t strat;
    int fixed_bits; // 0 = dynamic
};

static const ModeCfg F64_MODES[] = {
    {"DEFAULT", CUSOLVER_DEFAULT_MATH, CUDA_EMULATION_STRATEGY_DEFAULT, 0},
    {"FP64_PERF", CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH, CUDA_EMULATION_STRATEGY_PERFORMANT, 0},
    {"FP64_EAGER", CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH, CUDA_EMULATION_STRATEGY_EAGER, 0},
    {"FP64_FIX40", CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH, CUDA_EMULATION_STRATEGY_EAGER, 40},
    {"FP64_FIX55", CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH, CUDA_EMULATION_STRATEGY_EAGER, 55},
};

static void apply_mode(cusolverDnHandle_t h, const ModeCfg& m) {
    cusolverDnSetMathMode(h, m.math);
    cusolverDnSetEmulationStrategy(h, m.strat);
    if (m.fixed_bits > 0) {
        cusolverDnSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
        cusolverDnSetFixedPointEmulationMaxMantissaBitCount(h, m.fixed_bits);
    } else {
        cusolverDnSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC);
        cusolverDnSetFixedPointEmulationMaxMantissaBitCount(h, 0);
    }
}

static std::vector<double> make_spd_d(int n, uint64_t seed) {
    std::vector<double> a((size_t)n * n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            double v = prng(seed + (size_t)j * n + i) * 0.5 / std::sqrt((double)n);
            a[(size_t)j * n + i] = v;
            a[(size_t)i * n + j] = v;
        }
        a[(size_t)j * n + j] += 2.0 * n;
    }
    return a;
}

static std::vector<cuDoubleComplex> make_hpd_z(int n, uint64_t seed) {
    std::vector<cuDoubleComplex> a((size_t)n * n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) {
            double re = prng(seed + (size_t)j * n + i) * 0.35 / std::sqrt((double)n);
            double im = prng(seed + 9999999 + (size_t)j * n + i) * 0.35 / std::sqrt((double)n);
            a[(size_t)j * n + i] = make_cuDoubleComplex(re, im);
            a[(size_t)i * n + j] = make_cuDoubleComplex(re, -im);
        }
        a[(size_t)j * n + j] = make_cuDoubleComplex(2.0 * n, 0.0);
    }
    return a;
}

static std::vector<double> make_gen_d(int n, uint64_t seed) {
    std::vector<double> a((size_t)n * n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) a[(size_t)j * n + i] = prng(seed + (size_t)j * n + i);
        a[(size_t)j * n + j] += 2.0 * std::sqrt((double)n);
    }
    return a;
}

static std::vector<cuDoubleComplex> make_gen_z(int n, uint64_t seed) {
    std::vector<cuDoubleComplex> a((size_t)n * n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i)
            a[(size_t)j * n + i] = make_cuDoubleComplex(prng(seed + (size_t)j * n + i), prng(seed + 7777777 + (size_t)j * n + i));
        a[(size_t)j * n + j].x += 2.0 * std::sqrt((double)n);
    }
    return a;
}

// Generic workspace helper
struct Ws {
    void* d = nullptr;
    void* h = nullptr;
    size_t db = 0, hb = 0;
    void alloc(size_t dbytes, size_t hbytes) {
        db = dbytes; hb = hbytes;
        CHECK_CUDA(cudaMalloc(&d, std::max<size_t>(1, dbytes)));
        if (hbytes > 0) CHECK_CUDA(cudaMallocHost(&h, hbytes));
    }
    ~Ws() { if (d) cudaFree(d); if (h) cudaFreeHost(h); }
};

// 1. Xpotrf (f64 + c64)
static void probe_xpotrf_d(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hA = make_spd_d(n, 100);
    double* dA; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    std::vector<double> ref;
    Timer t;
    for (auto& m : F64_MODES) {
        apply_mode(h, m);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXpotrf_bufferSize(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        // warmup
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        cusolverStatus_t st = cusolverDnXpotrf(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        CHECK_CUDA(cudaDeviceSynchronize());
        // timed
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        st = cusolverDnXpotrf(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        int info = -999; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<double> out(hA.size());
        CHECK_CUDA(cudaMemcpy(out.data(), dA, out.size() * sizeof(double), cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = out;
        printf("Xpotrf_f64   N=%-4d | %-11s | st=%d/%d info=%d | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)st0, (int)st, info, db / 1048576.0, hb / 1024.0, ms, max_rel_diff_d(out, ref));
    }
    cudaFree(dA); cudaFree(dInfo);
}

static void probe_xpotrf_z(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hA = make_hpd_z(n, 200);
    cuDoubleComplex* dA; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    std::vector<cuDoubleComplex> ref;
    Timer t;
    for (auto& m : F64_MODES) {
        apply_mode(h, m);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXpotrf_bufferSize(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_C_64F, dA, n, CUDA_C_64F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        cusolverStatus_t st = cusolverDnXpotrf(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_C_64F, dA, n, CUDA_C_64F, ws.d, db, ws.h, hb, dInfo);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        t.start();
        st = cusolverDnXpotrf(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_C_64F, dA, n, CUDA_C_64F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        int info = -999; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<cuDoubleComplex> out(hA.size());
        CHECK_CUDA(cudaMemcpy(out.data(), dA, out.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = out;
        printf("Xpotrf_c64   N=%-4d | %-11s | st=%d/%d info=%d | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)st0, (int)st, info, db / 1048576.0, hb / 1024.0, ms, max_rel_diff_z(out, ref));
    }
    cudaFree(dA); cudaFree(dInfo);
}

// 2. Xgetrf + Xgetrs (f64 + c64)
static void probe_xgetrf_getrs_d(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hA = make_gen_d(n, 300);
    auto hB = make_gen_d(n, 400); // nrhs = n (like inv!)
    double *dA, *dB; int64_t* dIpiv; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dIpiv, n * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    std::vector<double> refLU, refX;
    Timer t;
    for (auto& m : F64_MODES) {
        apply_mode(h, m);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXgetrf_bufferSize(h, p, n, n, CUDA_R_64F, dA, n, CUDA_R_64F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        cusolverDnXgetrf(h, p, n, n, CUDA_R_64F, dA, n, dIpiv, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st = cusolverDnXgetrf(h, p, n, n, CUDA_R_64F, dA, n, dIpiv, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        int info = -999; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<double> outLU(hA.size());
        CHECK_CUDA(cudaMemcpy(outLU.data(), dA, outLU.size() * sizeof(double), cudaMemcpyDeviceToHost));
        if (refLU.empty()) refLU = outLU;
        printf("Xgetrf_f64   N=%-4d | %-11s | st=%d/%d info=%d | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)st0, (int)st, info, db / 1048576.0, hb / 1024.0, ms, max_rel_diff_d(outLU, refLU));

        // Now test Xgetrs using the DEFAULT LU factor so we isolate Xgetrs itself!
        CHECK_CUDA(cudaMemcpy(dA, refLU.data(), refLU.size() * sizeof(double), cudaMemcpyHostToDevice));
        // (re-run default ipiv once into dIpiv? actually for diagonally dominant matrix pivots match, verify)
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st_s = cusolverDnXgetrs(h, p, CUBLAS_OP_N, n, n, CUDA_R_64F, dA, n, dIpiv, CUDA_R_64F, dB, n, dInfo);
        float ms_s = t.stop();
        std::vector<double> outX(hB.size());
        CHECK_CUDA(cudaMemcpy(outX.data(), dB, outX.size() * sizeof(double), cudaMemcpyDeviceToHost));
        if (refX.empty()) refX = outX;
        printf("Xgetrs_f64   N=%-4d | %-11s | st=%d          | d_ws=     n/a    h_ws=    n/a    | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)st_s, ms_s, max_rel_diff_d(outX, refX));
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dIpiv); cudaFree(dInfo);
}

static void probe_xgetrf_z(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hA = make_gen_z(n, 350);
    cuDoubleComplex* dA; int64_t* dIpiv; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&dIpiv, n * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    std::vector<cuDoubleComplex> ref;
    Timer t;
    for (auto& m : F64_MODES) {
        apply_mode(h, m);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXgetrf_bufferSize(h, p, n, n, CUDA_C_64F, dA, n, CUDA_C_64F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        cusolverDnXgetrf(h, p, n, n, CUDA_C_64F, dA, n, dIpiv, CUDA_C_64F, ws.d, db, ws.h, hb, dInfo);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st = cusolverDnXgetrf(h, p, n, n, CUDA_C_64F, dA, n, dIpiv, CUDA_C_64F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        int info = -999; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<cuDoubleComplex> out(hA.size());
        CHECK_CUDA(cudaMemcpy(out.data(), dA, out.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = out;
        printf("Xgetrf_c64   N=%-4d | %-11s | st=%d/%d info=%d | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)st0, (int)st, info, db / 1048576.0, hb / 1024.0, ms, max_rel_diff_z(out, ref));
    }
    cudaFree(dA); cudaFree(dIpiv); cudaFree(dInfo);
}

// 3. Xgeqrf + legacy Dorgqr (f64 + c64)
static void probe_qr_d(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hA = make_gen_d(n, 500);
    double *dA, *dTau; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dTau, n * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    std::vector<double> refQR, refTau, refQ;
    Timer t;
    for (auto& m : F64_MODES) {
        apply_mode(h, m);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXgeqrf_bufferSize(h, p, n, n, CUDA_R_64F, dA, n, CUDA_R_64F, dTau, CUDA_R_64F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        cusolverDnXgeqrf(h, p, n, n, CUDA_R_64F, dA, n, CUDA_R_64F, dTau, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st = cusolverDnXgeqrf(h, p, n, n, CUDA_R_64F, dA, n, CUDA_R_64F, dTau, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        int info = -999; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<double> outQR(hA.size()), outTau(n);
        CHECK_CUDA(cudaMemcpy(outQR.data(), dA, outQR.size() * sizeof(double), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(outTau.data(), dTau, outTau.size() * sizeof(double), cudaMemcpyDeviceToHost));
        if (refQR.empty()) { refQR = outQR; refTau = outTau; }
        printf("Xgeqrf_f64   N=%-4d | %-11s | st=%d/%d info=%d | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)st0, (int)st, info, db / 1048576.0, hb / 1024.0, ms, max_rel_diff_d(outQR, refQR));

        // Now legacy Dorgqr on the fixed DEFAULT QR factors
        int lwork = 0;
        cusolverDnDorgqr_bufferSize(h, n, n, n, dA, n, dTau, &lwork);
        double* dWork = nullptr;
        CHECK_CUDA(cudaMalloc(&dWork, std::max(1, lwork) * sizeof(double)));
        CHECK_CUDA(cudaMemcpy(dA, refQR.data(), refQR.size() * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dTau, refTau.data(), refTau.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st_q = cusolverDnDorgqr(h, n, n, n, dA, n, dTau, dWork, lwork, dInfo);
        float ms_q = t.stop();
        std::vector<double> outQ(hA.size());
        CHECK_CUDA(cudaMemcpy(outQ.data(), dA, outQ.size() * sizeof(double), cudaMemcpyDeviceToHost));
        if (refQ.empty()) refQ = outQ;
        printf("Dorgqr_f64   N=%-4d | %-11s | st=%d          | d_ws=%8.2f MiB h_ws=    n/a    | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)st_q, (lwork * sizeof(double)) / 1048576.0, ms_q, max_rel_diff_d(outQ, refQ));
        cudaFree(dWork);
    }
    cudaFree(dA); cudaFree(dTau); cudaFree(dInfo);
}

// 4. Xsyevd (f64 + c64)
static void probe_xsyevd_d(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hA = make_spd_d(n, 600);
    double *dA, *dW; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dW, n * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    std::vector<double> refW;
    Timer t;
    for (auto& m : F64_MODES) {
        apply_mode(h, m);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXsyevd_bufferSize(h, p, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, dW, CUDA_R_64F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        cusolverDnXsyevd(h, p, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, dW, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st = cusolverDnXsyevd(h, p, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, dW, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        int info = -999; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<double> outW(n);
        CHECK_CUDA(cudaMemcpy(outW.data(), dW, n * sizeof(double), cudaMemcpyDeviceToHost));
        if (refW.empty()) refW = outW;
        printf("Xsyevd_f64   N=%-4d | %-11s | st=%d/%d info=%d | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diffW=%.3e\n",
               n, m.name, (int)st0, (int)st, info, db / 1048576.0, hb / 1024.0, ms, max_rel_diff_d(outW, refW));
    }
    cudaFree(dA); cudaFree(dW); cudaFree(dInfo);
}

// 5. Xsygvd vs legacy Dsygvd (f64)
static void probe_xsygvd_d(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hA = make_spd_d(n, 700);
    auto hB = make_spd_d(n, 750);
    double *dA, *dB, *dW; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dW, n * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    std::vector<double> refW;
    Timer t;
    for (auto& m : F64_MODES) {
        apply_mode(h, m);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXsygvd_bufferSize(h, p, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, dB, n, CUDA_R_64F, dW, CUDA_R_64F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice));
        cusolverDnXsygvd(h, p, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, dB, n, CUDA_R_64F, dW, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st = cusolverDnXsygvd(h, p, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, CUDA_R_64F, dB, n, CUDA_R_64F, dW, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        int info = -999; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<double> outW(n);
        CHECK_CUDA(cudaMemcpy(outW.data(), dW, n * sizeof(double), cudaMemcpyDeviceToHost));
        if (refW.empty()) refW = outW;
        printf("Xsygvd_f64   N=%-4d | %-11s | st=%d/%d info=%d | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diffW=%.3e\n",
               n, m.name, (int)st0, (int)st, info, db / 1048576.0, hb / 1024.0, ms, max_rel_diff_d(outW, refW));
    }
    // Also check legacy Dsygvd under EAGER
    {
        apply_mode(h, F64_MODES[2]); // EAGER
        int lwork = 0;
        cusolverDnDsygvd_bufferSize(h, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dB, n, dW, &lwork);
        double* dWork = nullptr;
        CHECK_CUDA(cudaMalloc(&dWork, std::max(1, lwork) * sizeof(double)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st = cusolverDnDsygvd(h, CUSOLVER_EIG_TYPE_1, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dA, n, dB, n, dW, dWork, lwork, dInfo);
        float ms = t.stop();
        std::vector<double> outW(n);
        CHECK_CUDA(cudaMemcpy(outW.data(), dW, n * sizeof(double), cudaMemcpyDeviceToHost));
        printf("Dsygvd_leg   N=%-4d | FP64_EAGER  | st=%d          | d_ws=%8.2f MiB h_ws=    n/a    | %7.2f ms | diffW=%.3e\n",
               n, (int)st, (lwork * sizeof(double)) / 1048576.0, ms, max_rel_diff_d(outW, refW));
        cudaFree(dWork);
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dW); cudaFree(dInfo);
}

// 6. Xgesvd (f64)
static void probe_xgesvd_d(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hA = make_gen_d(n, 800);
    double *dA, *dS, *dU, *dVT; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dS, n * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dU, hA.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dVT, hA.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    std::vector<double> refS;
    Timer t;
    for (auto& m : F64_MODES) {
        apply_mode(h, m);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXgesvd_bufferSize(h, p, 'S', 'S', n, n, CUDA_R_64F, dA, n, CUDA_R_64F, dS, CUDA_R_64F, dU, n, CUDA_R_64F, dVT, n, CUDA_R_64F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        cusolverDnXgesvd(h, p, 'S', 'S', n, n, CUDA_R_64F, dA, n, CUDA_R_64F, dS, CUDA_R_64F, dU, n, CUDA_R_64F, dVT, n, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st = cusolverDnXgesvd(h, p, 'S', 'S', n, n, CUDA_R_64F, dA, n, CUDA_R_64F, dS, CUDA_R_64F, dU, n, CUDA_R_64F, dVT, n, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        int info = -999; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<double> outS(n);
        CHECK_CUDA(cudaMemcpy(outS.data(), dS, n * sizeof(double), cudaMemcpyDeviceToHost));
        if (refS.empty()) refS = outS;
        printf("Xgesvd_f64   N=%-4d | %-11s | st=%d/%d info=%d | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diffS=%.3e\n",
               n, m.name, (int)st0, (int)st, info, db / 1048576.0, hb / 1024.0, ms, max_rel_diff_d(outS, refS));
    }
    cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dVT); cudaFree(dInfo);
}

// 7. Xsytrf + Xsytrs (f64) and Xhetrf + Xhetrs (c64)
static void probe_xsytrf_sytrs_d(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hA = make_spd_d(n, 900);
    auto hB = make_gen_d(n, 950);
    double *dA, *dB; int64_t* dIpiv; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dIpiv, n * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    std::vector<double> refF, refX;
    Timer t;
    for (auto& m : F64_MODES) {
        apply_mode(h, m);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXsytrf_bufferSize(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, dIpiv, CUDA_R_64F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        cusolverDnXsytrf(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, dIpiv, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st = cusolverDnXsytrf(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, dA, n, dIpiv, CUDA_R_64F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        int info = -999; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<double> outF(hA.size());
        CHECK_CUDA(cudaMemcpy(outF.data(), dA, outF.size() * sizeof(double), cudaMemcpyDeviceToHost));
        if (refF.empty()) refF = outF;
        printf("Xsytrf_f64   N=%-4d | %-11s | st=%d/%d info=%d | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)st0, (int)st, info, db / 1048576.0, hb / 1024.0, ms, max_rel_diff_d(outF, refF));

        // Xsytrs on fixed refF
        size_t sdb = 0, shb = 0;
        CHECK_CUDA(cudaMemcpy(dA, refF.data(), refF.size() * sizeof(double), cudaMemcpyHostToDevice));
        cusolverDnXsytrs_bufferSize(h, CUBLAS_FILL_MODE_LOWER, n, n, CUDA_R_64F, dA, n, dIpiv, CUDA_R_64F, dB, n, &sdb, &shb);
        Ws sws; sws.alloc(sdb, shb);
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t sts = cusolverDnXsytrs(h, CUBLAS_FILL_MODE_LOWER, n, n, CUDA_R_64F, dA, n, dIpiv, CUDA_R_64F, dB, n, sws.d, sdb, sws.h, shb, dInfo);
        float mss = t.stop();
        std::vector<double> outX(hB.size());
        CHECK_CUDA(cudaMemcpy(outX.data(), dB, outX.size() * sizeof(double), cudaMemcpyDeviceToHost));
        if (refX.empty()) refX = outX;
        printf("Xsytrs_f64   N=%-4d | %-11s | st=%d          | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)sts, sdb / 1048576.0, shb / 1024.0, mss, max_rel_diff_d(outX, refX));
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dIpiv); cudaFree(dInfo);
}

static void probe_xhetrf_hetrs_z(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hA = make_hpd_z(n, 910);
    auto hB = make_gen_z(n, 960);
    cuDoubleComplex *dA, *dB; int64_t* dIpiv; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&dIpiv, n * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    std::vector<cuDoubleComplex> refF, refX;
    Timer t;
    for (auto& m : F64_MODES) {
        apply_mode(h, m);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXhetrf_bufferSize(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_C_64F, dA, n, dIpiv, CUDA_C_64F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        cusolverDnXhetrf(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_C_64F, dA, n, dIpiv, CUDA_C_64F, ws.d, db, ws.h, hb, dInfo);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st = cusolverDnXhetrf(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_C_64F, dA, n, dIpiv, CUDA_C_64F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        int info = -999; CHECK_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<cuDoubleComplex> outF(hA.size());
        CHECK_CUDA(cudaMemcpy(outF.data(), dA, outF.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
        if (refF.empty()) refF = outF;
        printf("Xhetrf_c64   N=%-4d | %-11s | st=%d/%d info=%d | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)st0, (int)st, info, db / 1048576.0, hb / 1024.0, ms, max_rel_diff_z(outF, refF));

        size_t sdb = 0, shb = 0;
        CHECK_CUDA(cudaMemcpy(dA, refF.data(), refF.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        cusolverDnXhetrs_bufferSize(h, p, CUBLAS_FILL_MODE_LOWER, n, n, CUDA_C_64F, dA, n, dIpiv, CUDA_C_64F, dB, n, &sdb, &shb);
        Ws sws; sws.alloc(sdb, shb);
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t sts = cusolverDnXhetrs(h, p, CUBLAS_FILL_MODE_LOWER, n, n, CUDA_C_64F, dA, n, dIpiv, CUDA_C_64F, dB, n, sws.d, sdb, sws.h, shb, dInfo);
        float mss = t.stop();
        std::vector<cuDoubleComplex> outX(hB.size());
        CHECK_CUDA(cudaMemcpy(outX.data(), dB, outX.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
        if (refX.empty()) refX = outX;
        printf("Xhetrs_c64   N=%-4d | %-11s | st=%d          | d_ws=%8.2f MiB h_ws=%6.2f KiB | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)sts, sdb / 1048576.0, shb / 1024.0, mss, max_rel_diff_z(outX, refX));
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dIpiv); cudaFree(dInfo);
}

// 8. f32 BF16x9 behavior on CC 12.0
static void probe_f32_bf16x9(cusolverDnHandle_t h, cusolverDnParams_t p, int n) {
    auto hAd = make_spd_d(n, 1000);
    std::vector<float> hA(hAd.size());
    for (size_t i = 0; i < hAd.size(); ++i) hA[i] = (float)hAd[i];
    float* dA; int* dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dInfo, sizeof(int)));
    ModeCfg modes[] = {
        {"DEFAULT", CUSOLVER_DEFAULT_MATH, CUDA_EMULATION_STRATEGY_DEFAULT, 0},
        {"BF16X9_EAG", CUSOLVER_FP32_EMULATED_BF16X9_MATH, CUDA_EMULATION_STRATEGY_EAGER, 0},
    };
    std::vector<float> ref;
    Timer t;
    for (auto& m : modes) {
        cusolverStatus_t st_m = cusolverDnSetMathMode(h, m.math);
        cusolverStatus_t st_s = cusolverDnSetEmulationStrategy(h, m.strat);
        size_t db = 0, hb = 0;
        cusolverStatus_t st0 = cusolverDnXpotrf_bufferSize(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_32F, dA, n, CUDA_R_32F, &db, &hb);
        Ws ws; ws.alloc(db, hb);
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
        t.start();
        cusolverStatus_t st = cusolverDnXpotrf(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_32F, dA, n, CUDA_R_32F, ws.d, db, ws.h, hb, dInfo);
        float ms = t.stop();
        std::vector<float> out(hA.size());
        CHECK_CUDA(cudaMemcpy(out.data(), dA, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = out;
        printf("Xpotrf_f32   N=%-4d | %-11s | set=%d/%d st=%d/%d | d_ws=%8.2f MiB | %7.2f ms | diff=%.3e\n",
               n, m.name, (int)st_m, (int)st_s, (int)st0, (int)st, db / 1048576.0, ms, max_rel_diff_f(out, ref));
    }
    cudaFree(dA); cudaFree(dInfo);
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    int ver = 0;
    cusolverGetVersion(&ver);
    printf("GPU: %s (CC %d.%d), cuSOLVER=%d\n\n", prop.name, prop.major, prop.minor, ver);

    cusolverDnHandle_t h;
    cusolverDnParams_t p;
    cusolverDnCreate(&h);
    cusolverDnCreateParams(&p);

    printf("=== XPOTRF ===\n");
    for (int n : {512, 2048, 4096}) { probe_xpotrf_d(h, p, n); printf("\n"); }
    probe_xpotrf_z(h, p, 2048); printf("\n");

    printf("=== XGETRF + XGETRS ===\n");
    for (int n : {512, 2048, 4096}) { probe_xgetrf_getrs_d(h, p, n); printf("\n"); }
    probe_xgetrf_z(h, p, 2048); printf("\n");

    printf("=== XGEQRF + LEGACY DORGQR ===\n");
    for (int n : {512, 2048, 4096}) { probe_qr_d(h, p, n); printf("\n"); }

    printf("=== XSYEVD ===\n");
    for (int n : {512, 2048}) { probe_xsyevd_d(h, p, n); printf("\n"); }

    printf("=== XSYGVD + LEGACY DSYGVD ===\n");
    for (int n : {512, 2048}) { probe_xsygvd_d(h, p, n); printf("\n"); }

    printf("=== XGESVD ===\n");
    for (int n : {512, 1024}) { probe_xgesvd_d(h, p, n); printf("\n"); }

    printf("=== XSYTRF/XSYTRS (f64) + XHETRF/XHETRS (c64) ===\n");
    for (int n : {512, 2048}) { probe_xsytrf_sytrs_d(h, p, n); printf("\n"); }
    probe_xhetrf_hetrs_z(h, p, 2048); printf("\n");

    printf("=== F32 BF16X9 ON CC 12.0 ===\n");
    probe_f32_bf16x9(h, p, 2048);

    cusolverDnDestroyParams(p);
    cusolverDnDestroy(h);
    return 0;
}
