#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cusolverDn.h>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

static const int SENTINEL = -12345;

static double prng(size_t i) {
    uint64_t x = (uint64_t)i * 6364136223846793005ULL + 1442695040888963407ULL;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    return ((double)(x >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
}

static double max_rel_diff_z(const std::vector<cuDoubleComplex>& a, const std::vector<cuDoubleComplex>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double dr = a[i].x - b[i].x, di = a[i].y - b[i].y;
        num = std::max(num, std::hypot(dr, di));
        den = std::max(den, std::hypot(b[i].x, b[i].y));
    }
    return den > 0 ? num / den : num;
}

static void reset_cublas(cublasHandle_t h) {
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT);
    cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC);
    cublasSetFixedPointEmulationMaxMantissaBitCount(h, 0);
    cublasSetFixedPointEmulationMantissaBitCountPointer(h, nullptr);
    cublasSetEmulationSpecialValuesSupport(h, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT);
    cublasSetStream(h, 0);
}

// Part 1: c64 FIXED mantissa erratum probe (Zgemm, GemmEx, cuBLASLt)
static void probe_c64_fixed_erratum(cublasHandle_t h, cublasLtHandle_t lt, void* ws512, int* d_bits, int n) {
    std::vector<cuDoubleComplex> hA((size_t)n * n), hB((size_t)n * n);
    // Use varied magnitudes (not just [-1,1]) + standard [-1,1]
    for (size_t i = 0; i < hA.size(); ++i) {
        hA[i] = make_cuDoubleComplex(prng(i + 1), prng(i + 1000001));
        hB[i] = make_cuDoubleComplex(prng(i + 2000001), prng(i + 3000001));
    }
    cuDoubleComplex *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMalloc(&dC, hA.size() * sizeof(cuDoubleComplex)));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice));

    cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0), beta = make_cuDoubleComplex(0.0, 0.0);
    reset_cublas(h);
    cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<cuDoubleComplex> ref(hA.size());
    CHECK_CUDA(cudaMemcpy(ref.data(), dC, ref.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));

    int bit_list[] = {0, 40, 53, 55, 61};
    for (int req : bit_list) {
        const char* label = req == 0 ? "DYNAMIC" : "FIXED";
        // 1. Classic Zgemm
        reset_cublas(h);
        cublasSetWorkspace(h, ws512, 512ULL << 20);
        cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH);
        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
        if (req > 0) {
            cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
            cublasSetFixedPointEmulationMaxMantissaBitCount(h, req);
        }
        cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_bits);
        CHECK_CUDA(cudaMemcpy(d_bits, &SENTINEL, sizeof(int), cudaMemcpyHostToDevice));
        cublasStatus_t st = cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n);
        CHECK_CUDA(cudaDeviceSynchronize());
        int bits = 0; CHECK_CUDA(cudaMemcpy(&bits, d_bits, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<cuDoubleComplex> out(hA.size());
        CHECK_CUDA(cudaMemcpy(out.data(), dC, out.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
        printf("c64 Zgemm    N=%-4d %-7s(%2d) | st=%d | bits=%-6d | max_rel_err=%.3e\n", n, label, req, (int)st, bits, max_rel_diff_z(out, ref));

        // 2. cublasGemmEx
        reset_cublas(h);
        cublasSetWorkspace(h, ws512, 512ULL << 20);
        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
        if (req > 0) {
            cublasSetFixedPointEmulationMantissaControl(h, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
            cublasSetFixedPointEmulationMaxMantissaBitCount(h, req);
        }
        cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_bits);
        CHECK_CUDA(cudaMemcpy(d_bits, &SENTINEL, sizeof(int), cudaMemcpyHostToDevice));
        st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, CUDA_C_64F, n, dB, CUDA_C_64F, n, &beta, dC, CUDA_C_64F, n, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(&bits, d_bits, sizeof(int), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(out.data(), dC, out.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
        printf("c64 GemmEx   N=%-4d %-7s(%2d) | st=%d | bits=%-6d | max_rel_err=%.3e\n", n, label, req, (int)st, bits, max_rel_diff_z(out, ref));

        // 3. cuBLASLt
        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_C_64F);
        cublasLtEmulationDesc_t edesc;
        cublasLtEmulationDescCreate(&edesc);
        cudaEmulationStrategy_t strat = CUDA_EMULATION_STRATEGY_EAGER;
        cublasLtEmulationDescSetAttribute(edesc, CUBLASLT_EMULATION_DESC_STRATEGY, &strat, sizeof(strat));
        if (req > 0) {
            cudaEmulationMantissaControl_t mc = CUDA_EMULATION_MANTISSA_CONTROL_FIXED;
            cublasLtEmulationDescSetAttribute(edesc, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL, &mc, sizeof(mc));
            cublasLtEmulationDescSetAttribute(edesc, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT, &req, sizeof(req));
        }
        cublasLtEmulationDescSetAttribute(edesc, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, &d_bits, sizeof(d_bits));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, &edesc, sizeof(edesc));
        cublasLtMatrixLayout_t lay;
        cublasLtMatrixLayoutCreate(&lay, CUDA_C_64F, n, n, n);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t cap = 512ULL << 20;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap, sizeof(cap));
        cublasLtMatmulHeuristicResult_t res[4];
        int ret = 0;
        cublasLtMatmulAlgoGetHeuristic(lt, desc, lay, lay, lay, lay, pref, 4, res, &ret);
        if (ret > 0) {
            CHECK_CUDA(cudaMemcpy(d_bits, &SENTINEL, sizeof(int), cudaMemcpyHostToDevice));
            st = cublasLtMatmul(lt, desc, &alpha, dA, lay, dB, lay, &beta, dC, lay, dC, lay, &res[0].algo, ws512, cap, 0);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(&bits, d_bits, sizeof(int), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(out.data(), dC, out.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
            printf("c64 cuBLASLt N=%-4d %-7s(%2d) | st=%d | bits=%-6d | max_rel_err=%.3e\n", n, label, req, (int)st, bits, max_rel_diff_z(out, ref));
        } else {
            printf("c64 cuBLASLt N=%-4d %-7s(%2d) | no algo\n", n, label, req);
        }
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(lay);
        cublasLtEmulationDescDestroy(edesc);
        cublasLtMatmulDescDestroy(desc);
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}

// Part 2: Special values (NaN, Inf, subnormal, large scale, cancellation) on emulated f64 GEMM
static void probe_special_values(cublasHandle_t h, void* ws512, int* d_bits) {
    const int n = 64;
    double *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc(&dA, n * n * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dB, n * n * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dC, n * n * sizeof(double)));
    double alpha = 1.0, beta = 0.0;

    auto run_pair = [&](const char* name, const std::vector<double>& hA, const std::vector<double>& hB, cudaEmulationSpecialValuesSupport_t sv) {
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), n * n * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), n * n * sizeof(double), cudaMemcpyHostToDevice));
        // Native
        reset_cublas(h);
        cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> ref(n * n);
        CHECK_CUDA(cudaMemcpy(ref.data(), dC, n * n * sizeof(double), cudaMemcpyDeviceToHost));

        // Emulated (GemmEx)
        reset_cublas(h);
        cublasSetWorkspace(h, ws512, 512ULL << 20);
        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
        cublasSetEmulationSpecialValuesSupport(h, sv);
        cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_bits);
        CHECK_CUDA(cudaMemcpy(d_bits, &SENTINEL, sizeof(int), cudaMemcpyHostToDevice));
        cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, CUDA_R_64F, n, dB, CUDA_R_64F, n, &beta, dC, CUDA_R_64F, n, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT);
        CHECK_CUDA(cudaDeviceSynchronize());
        int bits = 0; CHECK_CUDA(cudaMemcpy(&bits, d_bits, sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<double> emu(n * n);
        CHECK_CUDA(cudaMemcpy(emu.data(), dC, n * n * sizeof(double), cudaMemcpyDeviceToHost));

        int nan_ref = 0, nan_emu = 0, inf_ref = 0, inf_emu = 0;
        double max_rel = 0.0;
        for (int i = 0; i < n * n; ++i) {
            if (std::isnan(ref[i])) nan_ref++;
            if (std::isnan(emu[i])) nan_emu++;
            if (std::isinf(ref[i])) inf_ref++;
            if (std::isinf(emu[i])) inf_emu++;
            if (std::isfinite(ref[i]) && std::isfinite(emu[i])) {
                double d = std::fabs(emu[i] - ref[i]);
                double r = std::fabs(ref[i]) > 0 ? d / std::fabs(ref[i]) : d;
                max_rel = std::max(max_rel, r);
            }
        }
        printf("Special %-16s sv=0x%04x | st=%d bits=%-6d | NaN %d/%d Inf %d/%d | finite_rel=%.3e | c0 ref=%.3e emu=%.3e\n",
               name, (unsigned)sv, (int)st, bits, nan_emu, nan_ref, inf_emu, inf_ref, max_rel, ref[0], emu[0]);
    };

    // 1. Single NaN in A[0,0]
    {
        std::vector<double> a(n * n, 1.0), b(n * n, 1.0);
        a[0] = std::numeric_limits<double>::quiet_NaN();
        run_pair("NaN_single", a, b, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT);
        run_pair("NaN_single", a, b, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE);
    }
    // 2. Single +Inf in A[0,0]
    {
        std::vector<double> a(n * n, 1.0), b(n * n, 1.0);
        a[0] = std::numeric_limits<double>::infinity();
        run_pair("Inf_single", a, b, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT);
        run_pair("Inf_single", a, b, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE);
    }
    // 3. Inf * 0 => NaN
    {
        std::vector<double> a(n * n, 0.0), b(n * n, 0.0);
        a[0] = std::numeric_limits<double>::infinity();
        run_pair("Inf_times_zero", a, b, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT);
    }
    // 4. Subnormal (1e-310)
    {
        std::vector<double> a(n * n, 1e-310), b(n * n, 1.0);
        run_pair("Subnormal", a, b, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT);
    }
    // 5. Large near-overflow (1e153 * 1e153)
    {
        std::vector<double> a(n * n, 1e153), b(n * n, 1e153);
        run_pair("NearOverflow", a, b, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT);
    }
    // 6. Catastrophic cancellation: a[0,0]=1e12, a[0,1]=-1e12, a[0,2]=1.0
    {
        std::vector<double> a(n * n, 0.0), b(n * n, 1.0);
        a[0 * n + 0] = 1e12;
        a[1 * n + 0] = -1e12;
        a[2 * n + 0] = 1.0;
        run_pair("Cancel_1e12", a, b, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT);
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}

int main() {
    cublasHandle_t h; cublasLtHandle_t lt;
    cublasCreate(&h); cublasLtCreate(&lt);
    int v = 0; cublasGetVersion(h, &v);
    printf("cuBLAS=%d, cuBLASLt=%zu\n\n", v, cublasLtGetVersion());

    void* ws512 = nullptr; int* d_bits = nullptr;
    CHECK_CUDA(cudaMalloc(&ws512, 512ULL << 20));
    CHECK_CUDA(cudaMalloc(&d_bits, sizeof(int)));

    printf("=== C64 FIXED-MANTISSA ERRATUM PROBE ===\n");
    probe_c64_fixed_erratum(h, lt, ws512, d_bits, 512);
    printf("\n");
    probe_c64_fixed_erratum(h, lt, ws512, d_bits, 1024);

    printf("\n=== SPECIAL VALUES CALIBRATION (F64 EMULATED) ===\n");
    probe_special_values(h, ws512, d_bits);

    cudaFree(ws512); cudaFree(d_bits);
    cublasLtDestroy(lt); cublasDestroy(h);
    return 0;
}
