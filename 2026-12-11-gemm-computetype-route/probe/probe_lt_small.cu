// Mechanical probe: minimum cuBLASLt workspace of the eager FP64 fixed-point
// emulation on tiny shapes, and whether `cublasGemmEx` emulates tiny shapes
// when the handle owns a 512 MiB workspace.
//
// Build:  nvcc -O3 -std=c++17 -arch=sm_120 probe_lt_small.cu -o probe_lt_small -lcublas -lcublasLt

#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

int main() {
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    cublasHandle_t h; cublasCreate(&h);
    cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
    int32_t *d_mant = nullptr; cudaMalloc(&d_mant, sizeof(int32_t));
    cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_mant);
    void *ws = nullptr; cudaMalloc(&ws, 512ull << 20);
    cublasSetWorkspace(h, ws, 512ull << 20);

    int shapes[][3] = {{2,2,2}, {16,16,16}, {64,64,64}, {200,180,300}, {512,512,512}};
    for (auto &s : shapes) {
        int m = s[0], n = s[1], k = s[2];
        cublasLtMatmulDesc_t op;
        cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F);
        cublasLtEmulationDesc_t emu; cublasLtEmulationDescCreate(&emu);
        int32_t strat = 2; // EAGER
        cublasLtEmulationDescSetAttribute(emu, CUBLASLT_EMULATION_DESC_STRATEGY, &strat, sizeof(strat));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, &emu, sizeof(emu));
        cublasLtMatrixLayout_t la, lb, lc;
        cublasLtMatrixLayoutCreate(&la, CUDA_R_64F, m, k, m);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_64F, k, n, k);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_64F, m, n, m);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        uint64_t cap = 512ull << 20;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap, sizeof(cap));
        cublasLtMatmulHeuristicResult_t res[16]; int count = 0;
        auto st = cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 16, res, &count);
        int cap0 = -1; size_t sw = 0;
        if (count > 0) cublasLtMatmulAlgoCapGetAttribute(&res[0].algo, CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT, &cap0, sizeof(cap0), &sw);

        double *A, *B, *C;
        cudaMalloc(&A, (size_t)m*k*8); cudaMalloc(&B, (size_t)k*n*8); cudaMalloc(&C, (size_t)m*n*8);
        cudaMemset(A, 0x3f, (size_t)m*k*8); cudaMemset(B, 0x3f, (size_t)k*n*8);
        int32_t sent = -12345; cudaMemcpy(d_mant, &sent, 4, cudaMemcpyHostToDevice);
        double alpha = 1.0, beta = 0.0;
        auto st_ex = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
            &alpha, A, CUDA_R_64F, m, B, CUDA_R_64F, k, &beta, C, CUDA_R_64F, m,
            CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT);
        cudaDeviceSynchronize();
        int32_t out_ex = -99999; cudaMemcpy(&out_ex, d_mant, 4, cudaMemcpyDeviceToHost);

        printf("%dx%dx%d: Lt heur=%d cnt=%d cap0=%d ws0=%.2f MiB | Ex st=%d mant=%d\n",
               m, n, k, (int)st, count, cap0, count > 0 ? res[0].workspaceSize / 1048576.0 : 0.0,
               (int)st_ex, out_ex);
        cudaFree(A); cudaFree(B); cudaFree(C);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
        cublasLtEmulationDescDestroy(emu); cublasLtMatmulDescDestroy(op);
    }
    cudaFree(ws); cudaFree(d_mant); cublasDestroy(h); cublasLtDestroy(lt);
    return 0;
}
