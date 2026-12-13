// Mechanical probe: does `cublasGemmEx` FP64 fixed-point emulation depend on the
// handle workspace, and does cuBLASLt offer an emulation-capable algorithm for the
// f32 BF16x9 compute type on this GPU?
//
// Build:  nvcc -O3 -std=c++17 -arch=sm_120 probe_ex_ws.cu -o probe_ex_ws -lcublas -lcublasLt

#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

int main() {
    cublasHandle_t h; cublasCreate(&h);
    cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
    int32_t *d_mant = nullptr;
    cudaMalloc(&d_mant, sizeof(int32_t));
    cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_mant);

    int n = 2048;
    double *A, *B, *C;
    cudaMalloc(&A, (size_t)n*n*sizeof(double));
    cudaMalloc(&B, (size_t)n*n*sizeof(double));
    cudaMalloc(&C, (size_t)n*n*sizeof(double));
    cudaMemset(A, 0x3f, (size_t)n*n*sizeof(double));
    cudaMemset(B, 0x3f, (size_t)n*n*sizeof(double));
    cudaMemset(C, 0, (size_t)n*n*sizeof(double));
    double alpha = 1.0, beta = 0.0;

    for (size_t ws_mb : {0ul, 32ul, 128ul, 512ul}) {
        void *ws = nullptr;
        if (ws_mb > 0) cudaMalloc(&ws, ws_mb << 20);
        cublasSetWorkspace(h, ws, ws_mb << 20);
        int32_t sentinel = -12345;
        cudaMemcpy(d_mant, &sentinel, sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
        cudaEventRecord(t0);
        auto st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
            &alpha, A, CUDA_R_64F, n, B, CUDA_R_64F, n, &beta, C, CUDA_R_64F, n,
            CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUBLAS_GEMM_DEFAULT);
        cudaEventRecord(t1);
        cudaDeviceSynchronize();
        float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
        int32_t out_mant = -99999;
        cudaMemcpy(&out_mant, d_mant, sizeof(int32_t), cudaMemcpyDeviceToHost);
        printf("Ex 2048^3 ws=%zu MiB: status=%d ms=%.3f mant=%d\n", ws_mb, (int)st, ms, out_mant);
        cudaEventDestroy(t0); cudaEventDestroy(t1);
        if (ws) { cublasSetWorkspace(h, nullptr, 0); cudaFree(ws); }
    }

    // f32 + BF16x9 on Lt with PERFORMANT and EAGER
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    for (int strat : {1, 2}) {
        cublasLtMatmulDesc_t op;
        auto st_d = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F_EMULATED_16BFX9, CUDA_R_32F);
        cublasLtEmulationDesc_t emu; cublasLtEmulationDescCreate(&emu);
        cublasLtEmulationDescSetAttribute(emu, CUBLASLT_EMULATION_DESC_STRATEGY, &strat, sizeof(strat));
        auto st_a = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, &emu, sizeof(emu));
        cublasLtMatrixLayout_t la, lb, lc;
        cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, 512, 512, 512);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, 512, 512, 512);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, 512, 512, 512);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        uint64_t ws_max = 512ull << 20;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_max, sizeof(ws_max));
        cublasLtMatmulHeuristicResult_t res[16]; int count = 0;
        auto st_h = cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 16, res, &count);
        int cap0 = -1; size_t sw = 0;
        if (count > 0) cublasLtMatmulAlgoCapGetAttribute(&res[0].algo, CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT, &cap0, sizeof(cap0), &sw);
        printf("Lt f32 BF16x9 strat=%d: desc=%d attach=%d heur=%d count=%d cap0=%d ws0=%zu\n",
               strat, (int)st_d, (int)st_a, (int)st_h, count, cap0, count > 0 ? res[0].workspaceSize : 0);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
        cublasLtEmulationDescDestroy(emu); cublasLtMatmulDescDestroy(op);
    }

    cublasLtDestroy(lt);
    cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(d_mant);
    cublasDestroy(h);
    return 0;
}
