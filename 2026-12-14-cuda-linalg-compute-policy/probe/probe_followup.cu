#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cutensor.h>
#include <cusolverDn.h>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

struct Timer {
    cudaEvent_t a, b;
    Timer() { CHECK_CUDA(cudaEventCreate(&a)); CHECK_CUDA(cudaEventCreate(&b)); }
    ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start() { CHECK_CUDA(cudaEventRecord(a)); }
    float stop() { CHECK_CUDA(cudaEventRecord(b)); CHECK_CUDA(cudaEventSynchronize(b)); float ms=0; CHECK_CUDA(cudaEventElapsedTime(&ms,a,b)); return ms; }
};

static double prng(size_t i) {
    uint64_t x = (uint64_t)i * 6364136223846793005ULL + 1442695040888963407ULL;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    return ((double)(x >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
}

static double max_rel_d(const std::vector<double>& a, const std::vector<double>& b) {
    double n=0, d=0;
    for (size_t i=0;i<a.size();++i) { n=std::max(n,std::fabs(a[i]-b[i])); d=std::max(d,std::fabs(b[i])); }
    return d>0 ? n/d : n;
}
static double max_rel_f(const std::vector<float>& a, const std::vector<float>& b) {
    double n=0, d=0;
    for (size_t i=0;i<a.size();++i) { n=std::max(n,std::fabs((double)a[i]-(double)b[i])); d=std::max(d,std::fabs((double)b[i])); }
    return d>0 ? n/d : n;
}

// Check cuTENSOR with 512 MiB workspace & non-trivial 4D permute-contraction (i,k,j,l) * (l,m,k,n) -> (i,m,j,n)
static void probe_cutensor_deep() {
    printf("=== CUTENSOR DEEP PROBE (ws=512MiB, 2D & non-GEMM 4D, algos) ===\n");
    cutensorHandle_t h; cutensorCreate(&h);
    void* dWs = nullptr;
    size_t ws_cap = 512ULL << 20;
    CHECK_CUDA(cudaMalloc(&dWs, ws_cap));
    Timer t;

    // 1. f64 2D N=2048 & 4096 with 512 MiB workspace and different algos
    for (int n : {2048, 4096}) {
        size_t elems = (size_t)n * n;
        std::vector<double> hA(elems), hB(elems);
        for (size_t i=0;i<elems;++i) { hA[i]=prng(i+1); hB[i]=prng(i+900001); }
        double *dA, *dB, *dC;
        CHECK_CUDA(cudaMalloc(&dA, elems*8)); CHECK_CUDA(cudaMalloc(&dB, elems*8)); CHECK_CUDA(cudaMalloc(&dC, elems*8));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), elems*8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), elems*8, cudaMemcpyHostToDevice));
        int64_t ext[2] = {n, n}; int32_t mA[2]={'i','k'}, mB[2]={'k','j'}, mC[2]={'i','j'};
        cutensorTensorDescriptor_t tA, tB, tC;
        cutensorCreateTensorDescriptor(h, &tA, 2, ext, nullptr, CUTENSOR_R_64F, 128);
        cutensorCreateTensorDescriptor(h, &tB, 2, ext, nullptr, CUTENSOR_R_64F, 128);
        cutensorCreateTensorDescriptor(h, &tC, 2, ext, nullptr, CUTENSOR_R_64F, 128);
        double alpha=1.0, beta=0.0;
        std::vector<double> ref;

        struct C { const char* name; cutensorComputeDescriptor_t d; cutensorAlgo_t algo; };
        C cases[] = {
            {"64F/DEF", CUTENSOR_COMPUTE_DESC_64F, CUTENSOR_ALGO_DEFAULT},
            {"8XINT8/DEF", CUTENSOR_COMPUTE_DESC_8XINT8, CUTENSOR_ALGO_DEFAULT},
            {"8XINT8/GETT", CUTENSOR_COMPUTE_DESC_8XINT8, CUTENSOR_ALGO_GETT},
            {"8XINT8/TTGT", CUTENSOR_COMPUTE_DESC_8XINT8, CUTENSOR_ALGO_TTGT},
            {"8XINT8/TGETT", CUTENSOR_COMPUTE_DESC_8XINT8, CUTENSOR_ALGO_TGETT},
            {"32F/DEF", CUTENSOR_COMPUTE_DESC_32F, CUTENSOR_ALGO_DEFAULT},
            {"32F/TTGT", CUTENSOR_COMPUTE_DESC_32F, CUTENSOR_ALGO_TTGT},
        };
        for (auto& c : cases) {
            cutensorOperationDescriptor_t op;
            auto st_op = cutensorCreateContraction(h, &op, tA, mA, CUTENSOR_OP_IDENTITY, tB, mB, CUTENSOR_OP_IDENTITY, tC, mC, CUTENSOR_OP_IDENTITY, tC, mC, c.d);
            if (st_op != CUTENSOR_STATUS_SUCCESS) { printf("f64 2D N=%d %-12s op_err=%s\n", n, c.name, cutensorGetErrorString(st_op)); continue; }
            cutensorPlanPreference_t pref;
            cutensorCreatePlanPreference(h, &pref, c.algo, CUTENSOR_JIT_MODE_NONE);
            uint64_t wmin=0, wdef=0, wmax=0;
            cutensorEstimateWorkspaceSize(h, op, pref, CUTENSOR_WORKSPACE_MIN, &wmin);
            cutensorEstimateWorkspaceSize(h, op, pref, CUTENSOR_WORKSPACE_DEFAULT, &wdef);
            cutensorEstimateWorkspaceSize(h, op, pref, CUTENSOR_WORKSPACE_MAX, &wmax);
            cutensorPlan_t plan;
            auto st_pl = cutensorCreatePlan(h, &plan, op, pref, ws_cap);
            if (st_pl != CUTENSOR_STATUS_SUCCESS) {
                printf("f64 2D N=%d %-12s ws=%.1f/%.1f/%.1fMiB plan_err=%s\n", n, c.name, wmin/1048576.0, wdef/1048576.0, wmax/1048576.0, cutensorGetErrorString(st_pl));
            } else {
                uint64_t wact=0;
                cutensorPlanGetAttribute(h, plan, CUTENSOR_PLAN_REQUIRED_WORKSPACE, &wact, sizeof(wact));
                cutensorContract(h, plan, &alpha, dA, dB, &beta, dC, dC, dWs, ws_cap, 0);
                CHECK_CUDA(cudaDeviceSynchronize());
                t.start();
                auto st_ex = cutensorContract(h, plan, &alpha, dA, dB, &beta, dC, dC, dWs, ws_cap, 0);
                float ms = t.stop();
                std::vector<double> out(elems);
                CHECK_CUDA(cudaMemcpy(out.data(), dC, elems*8, cudaMemcpyDeviceToHost));
                if (ref.empty()) ref = out;
                printf("f64 2D N=%d %-12s st=%d ws(min/def/max/act)=%.1f/%.1f/%.1f/%.1fMiB | %7.2f ms | diff=%.3e\n",
                       n, c.name, (int)st_ex, wmin/1048576.0, wdef/1048576.0, wmax/1048576.0, wact/1048576.0, ms, max_rel_d(out, ref));
                cutensorDestroyPlan(plan);
            }
            cutensorDestroyPlanPreference(pref);
            cutensorDestroyOperationDescriptor(op);
        }
        cutensorDestroyTensorDescriptor(tA); cutensorDestroyTensorDescriptor(tB); cutensorDestroyTensorDescriptor(tC);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        printf("\n");
    }

    // 2. f32 2D N=2048: check 16F/16BF/4X16F/9X16BF with GETT vs TTGT vs DEF, and compare against TF32!
    {
        int n = 2048; size_t elems = (size_t)n * n;
        std::vector<float> hA(elems), hB(elems);
        for (size_t i=0;i<elems;++i) { hA[i]=(float)prng(i+1); hB[i]=(float)prng(i+900001); }
        float *dA, *dB, *dC;
        CHECK_CUDA(cudaMalloc(&dA, elems*4)); CHECK_CUDA(cudaMalloc(&dB, elems*4)); CHECK_CUDA(cudaMalloc(&dC, elems*4));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), elems*4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), elems*4, cudaMemcpyHostToDevice));
        int64_t ext[2] = {n, n}; int32_t mA[2]={'i','k'}, mB[2]={'k','j'}, mC[2]={'i','j'};
        cutensorTensorDescriptor_t tA, tB, tC;
        cutensorCreateTensorDescriptor(h, &tA, 2, ext, nullptr, CUTENSOR_R_32F, 128);
        cutensorCreateTensorDescriptor(h, &tB, 2, ext, nullptr, CUTENSOR_R_32F, 128);
        cutensorCreateTensorDescriptor(h, &tC, 2, ext, nullptr, CUTENSOR_R_32F, 128);
        float alpha=1.0f, beta=0.0f;
        std::vector<float> ref32, refTF32;
        struct C { const char* name; cutensorComputeDescriptor_t d; cutensorAlgo_t algo; };
        C cases[] = {
            {"32F/DEF", CUTENSOR_COMPUTE_DESC_32F, CUTENSOR_ALGO_DEFAULT},
            {"TF32/DEF", CUTENSOR_COMPUTE_DESC_TF32, CUTENSOR_ALGO_DEFAULT},
            {"3XTF32/DEF", CUTENSOR_COMPUTE_DESC_3XTF32, CUTENSOR_ALGO_DEFAULT},
            {"3XTF32/GETT", CUTENSOR_COMPUTE_DESC_3XTF32, CUTENSOR_ALGO_GETT},
            {"16F/DEF", CUTENSOR_COMPUTE_DESC_16F, CUTENSOR_ALGO_DEFAULT},
            {"16F/GETT", CUTENSOR_COMPUTE_DESC_16F, CUTENSOR_ALGO_GETT},
            {"16BF/DEF", CUTENSOR_COMPUTE_DESC_16BF, CUTENSOR_ALGO_DEFAULT},
            {"16BF/GETT", CUTENSOR_COMPUTE_DESC_16BF, CUTENSOR_ALGO_GETT},
            {"4X16F/DEF", CUTENSOR_COMPUTE_DESC_4X16F, CUTENSOR_ALGO_DEFAULT},
            {"4X16F/GETT", CUTENSOR_COMPUTE_DESC_4X16F, CUTENSOR_ALGO_GETT},
            {"9X16BF/DEF", CUTENSOR_COMPUTE_DESC_9X16BF, CUTENSOR_ALGO_DEFAULT},
            {"9X16BF/GETT", CUTENSOR_COMPUTE_DESC_9X16BF, CUTENSOR_ALGO_GETT},
        };
        for (auto& c : cases) {
            cutensorOperationDescriptor_t op;
            auto st_op = cutensorCreateContraction(h, &op, tA, mA, CUTENSOR_OP_IDENTITY, tB, mB, CUTENSOR_OP_IDENTITY, tC, mC, CUTENSOR_OP_IDENTITY, tC, mC, c.d);
            if (st_op != CUTENSOR_STATUS_SUCCESS) { printf("f32 2D %-12s op_err=%s\n", c.name, cutensorGetErrorString(st_op)); continue; }
            cutensorPlanPreference_t pref;
            cutensorCreatePlanPreference(h, &pref, c.algo, CUTENSOR_JIT_MODE_NONE);
            cutensorPlan_t plan;
            auto st_pl = cutensorCreatePlan(h, &plan, op, pref, ws_cap);
            if (st_pl != CUTENSOR_STATUS_SUCCESS) {
                printf("f32 2D %-12s plan_err=%s\n", c.name, cutensorGetErrorString(st_pl));
            } else {
                cutensorContract(h, plan, &alpha, dA, dB, &beta, dC, dC, dWs, ws_cap, 0);
                CHECK_CUDA(cudaDeviceSynchronize());
                t.start();
                cutensorContract(h, plan, &alpha, dA, dB, &beta, dC, dC, dWs, ws_cap, 0);
                float ms = t.stop();
                std::vector<float> out(elems);
                CHECK_CUDA(cudaMemcpy(out.data(), dC, elems*4, cudaMemcpyDeviceToHost));
                if (ref32.empty()) ref32 = out;
                else if (refTF32.empty()) refTF32 = out;
                double d_tf32 = refTF32.empty() ? 0.0 : max_rel_f(out, refTF32);
                printf("f32 2D %-12s | %6.3f ms | diff_32F=%.3e | diff_TF32=%.3e\n", c.name, ms, max_rel_f(out, ref32), d_tf32);
                cutensorDestroyPlan(plan);
            }
            cutensorDestroyPlanPreference(pref);
            cutensorDestroyOperationDescriptor(op);
        }
        cutensorDestroyTensorDescriptor(tA); cutensorDestroyTensorDescriptor(tB); cutensorDestroyTensorDescriptor(tC);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    // 3. Also check non-GEMM 4D contraction ikjl,lmkn->imjn (cannot lower directly to GEMM without permute)
    {
        int m = 32; size_t elems = (size_t)m*m*m*m;
        std::vector<double> hA(elems), hB(elems);
        for (size_t i=0;i<elems;++i) { hA[i]=prng(i+1); hB[i]=prng(i+900001); }
        double *dA, *dB, *dC;
        CHECK_CUDA(cudaMalloc(&dA, elems*8)); CHECK_CUDA(cudaMalloc(&dB, elems*8)); CHECK_CUDA(cudaMalloc(&dC, elems*8));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), elems*8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dB, hB.data(), elems*8, cudaMemcpyHostToDevice));
        int64_t ext[4] = {m, m, m, m};
        int32_t mA[4]={'i','k','j','l'}, mB[4]={'l','m','k','n'}, mC[4]={'i','m','j','n'};
        cutensorTensorDescriptor_t tA, tB, tC;
        cutensorCreateTensorDescriptor(h, &tA, 4, ext, nullptr, CUTENSOR_R_64F, 128);
        cutensorCreateTensorDescriptor(h, &tB, 4, ext, nullptr, CUTENSOR_R_64F, 128);
        cutensorCreateTensorDescriptor(h, &tC, 4, ext, nullptr, CUTENSOR_R_64F, 128);
        double alpha=1.0, beta=0.0;
        std::vector<double> ref;
        printf("\n=== CUTENSOR 4D NON-GEMM (ikjl,lmkn->imjn, 32^4) ===\n");
        for (auto& p : std::vector<std::pair<const char*, cutensorComputeDescriptor_t>>{{"64F", CUTENSOR_COMPUTE_DESC_64F}, {"8XINT8", CUTENSOR_COMPUTE_DESC_8XINT8}, {"32F", CUTENSOR_COMPUTE_DESC_32F}}) {
            cutensorOperationDescriptor_t op;
            cutensorCreateContraction(h, &op, tA, mA, CUTENSOR_OP_IDENTITY, tB, mB, CUTENSOR_OP_IDENTITY, tC, mC, CUTENSOR_OP_IDENTITY, tC, mC, p.second);
            cutensorPlanPreference_t pref;
            cutensorCreatePlanPreference(h, &pref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE);
            cutensorPlan_t plan;
            auto st_pl = cutensorCreatePlan(h, &plan, op, pref, ws_cap);
            if (st_pl == CUTENSOR_STATUS_SUCCESS) {
                uint64_t wact=0; cutensorPlanGetAttribute(h, plan, CUTENSOR_PLAN_REQUIRED_WORKSPACE, &wact, sizeof(wact));
                cutensorContract(h, plan, &alpha, dA, dB, &beta, dC, dC, dWs, ws_cap, 0);
                CHECK_CUDA(cudaDeviceSynchronize());
                t.start();
                cutensorContract(h, plan, &alpha, dA, dB, &beta, dC, dC, dWs, ws_cap, 0);
                float ms = t.stop();
                std::vector<double> out(elems);
                CHECK_CUDA(cudaMemcpy(out.data(), dC, elems*8, cudaMemcpyDeviceToHost));
                if (ref.empty()) ref = out;
                printf("f64 4D-NG %-8s | ws_act=%5.1f MiB | %7.2f ms | diff=%.3e\n", p.first, wact/1048576.0, ms, max_rel_d(out, ref));
                cutensorDestroyPlan(plan);
            } else {
                printf("f64 4D-NG %-8s | plan_err=%s\n", p.first, cutensorGetErrorString(st_pl));
            }
            cutensorDestroyPlanPreference(pref);
            cutensorDestroyOperationDescriptor(op);
        }
        cutensorDestroyTensorDescriptor(tA); cutensorDestroyTensorDescriptor(tB); cutensorDestroyTensorDescriptor(tC);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    cudaFree(dWs);
    cutensorDestroy(h);
}

// Check Xpotrf UPPER vs LOWER (well-conditioned non-diag-dominant SPD: A = B^T B / n + I) AND Xsyevd eigenvector diff
static void probe_xpotrf_syevd_followup() {
    printf("\n=== XPOTRF (UPPER vs LOWER, general SPD) & XSYEVD EIGENVECTOR CHECK ===\n");
    cusolverDnHandle_t h; cusolverDnParams_t p;
    cusolverDnCreate(&h); cusolverDnCreateParams(&p);
    Timer t;

    int n = 4096;
    // Build general SPD with realistic condition number (not diag-dominant): A = I + Q
    std::vector<double> hA((size_t)n*n);
    for (int j=0;j<n;++j) {
        for (int i=0;i<=j;++i) {
            double v = prng((size_t)j*n + i) / std::sqrt((double)n);
            hA[(size_t)j*n + i] = v;
            hA[(size_t)i*n + j] = v;
        }
        hA[(size_t)j*n + j] += 3.0;
    }
    double *dA; int *dInfo;
    CHECK_CUDA(cudaMalloc(&dA, hA.size()*8));
    CHECK_CUDA(cudaMalloc(&dInfo, 4));
    for (auto uplo : {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER}) {
        const char* un = uplo == CUBLAS_FILL_MODE_LOWER ? "LOWER" : "UPPER";
        std::vector<double> ref;
        for (int m=0; m<4; ++m) {
            const char* mn = m==0?"DEFAULT":m==1?"PERF":m==2?"EAGER":"FIX40";
            cusolverDnSetMathMode(h, m==0 ? CUSOLVER_DEFAULT_MATH : CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH);
            cusolverDnSetEmulationStrategy(h, m==1 ? CUDA_EMULATION_STRATEGY_PERFORMANT : CUDA_EMULATION_STRATEGY_EAGER);
            cusolverDnSetFixedPointEmulationMantissaControl(h, m==3 ? CUDA_EMULATION_MANTISSA_CONTROL_FIXED : CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC);
            cusolverDnSetFixedPointEmulationMaxMantissaBitCount(h, m==3 ? 40 : 0);
            size_t db=0, hb=0;
            cusolverDnXpotrf_bufferSize(h, p, uplo, n, CUDA_R_64F, dA, n, CUDA_R_64F, &db, &hb);
            void* dws; CHECK_CUDA(cudaMalloc(&dws, std::max<size_t>(1, db)));
            CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size()*8, cudaMemcpyHostToDevice));
            cusolverDnXpotrf(h, p, uplo, n, CUDA_R_64F, dA, n, CUDA_R_64F, dws, db, nullptr, 0, dInfo);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size()*8, cudaMemcpyHostToDevice));
            t.start();
            cusolverDnXpotrf(h, p, uplo, n, CUDA_R_64F, dA, n, CUDA_R_64F, dws, db, nullptr, 0, dInfo);
            float ms = t.stop();
            int info=0; CHECK_CUDA(cudaMemcpy(&info, dInfo, 4, cudaMemcpyDeviceToHost));
            std::vector<double> out(hA.size());
            CHECK_CUDA(cudaMemcpy(out.data(), dA, out.size()*8, cudaMemcpyDeviceToHost));
            if (ref.empty()) ref = out;
            printf("Xpotrf_f64 %-5s N=%d | %-7s | info=%d d_ws=%.2fMiB | %6.2f ms | diff=%.3e\n", un, n, mn, info, db/1048576.0, ms, max_rel_d(out, ref));
            cudaFree(dws);
        }
        printf("\n");
    }
    cudaFree(dA); cudaFree(dInfo);

    // Xsyevd N=2048: check BOTH eigenvalues W AND eigenvectors V (dA)
    {
        int ns = 2048;
        std::vector<double> hS((size_t)ns*ns);
        for (int j=0;j<ns;++j) {
            for (int i=0;i<=j;++i) {
                double v = prng(555 + (size_t)j*ns + i) / std::sqrt((double)ns);
                hS[(size_t)j*ns + i] = v; hS[(size_t)i*ns + j] = v;
            }
            hS[(size_t)j*ns + j] += 3.0;
        }
        double *dS, *dW; int *dI;
        CHECK_CUDA(cudaMalloc(&dS, hS.size()*8)); CHECK_CUDA(cudaMalloc(&dW, ns*8)); CHECK_CUDA(cudaMalloc(&dI, 4));
        std::vector<double> refW, refV;
        for (int m=0; m<4; ++m) {
            const char* mn = m==0?"DEFAULT":m==1?"PERF":m==2?"EAGER":"FIX40";
            cusolverDnSetMathMode(h, m==0 ? CUSOLVER_DEFAULT_MATH : CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH);
            cusolverDnSetEmulationStrategy(h, m==1 ? CUDA_EMULATION_STRATEGY_PERFORMANT : CUDA_EMULATION_STRATEGY_EAGER);
            cusolverDnSetFixedPointEmulationMantissaControl(h, m==3 ? CUDA_EMULATION_MANTISSA_CONTROL_FIXED : CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC);
            cusolverDnSetFixedPointEmulationMaxMantissaBitCount(h, m==3 ? 40 : 0);
            size_t db=0, hb=0;
            cusolverDnXsyevd_bufferSize(h, p, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, ns, CUDA_R_64F, dS, ns, CUDA_R_64F, dW, CUDA_R_64F, &db, &hb);
            void* dws; CHECK_CUDA(cudaMalloc(&dws, std::max<size_t>(1, db)));
            CHECK_CUDA(cudaMemcpy(dS, hS.data(), hS.size()*8, cudaMemcpyHostToDevice));
            t.start();
            cusolverDnXsyevd(h, p, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, ns, CUDA_R_64F, dS, ns, CUDA_R_64F, dW, CUDA_R_64F, dws, db, nullptr, 0, dI);
            float ms = t.stop();
            std::vector<double> outW(ns), outV(hS.size());
            CHECK_CUDA(cudaMemcpy(outW.data(), dW, ns*8, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(outV.data(), dS, outV.size()*8, cudaMemcpyDeviceToHost));
            if (refW.empty()) { refW = outW; refV = outV; }
            printf("Xsyevd_f64 N=%d | %-7s | d_ws=%.2fMiB | %6.2f ms | diffW=%.3e | diffV=%.3e\n",
                   ns, mn, db/1048576.0, ms, max_rel_d(outW, refW), max_rel_d(outV, refV));
            cudaFree(dws);
        }
        cudaFree(dS); cudaFree(dW); cudaFree(dI);
    }

    cusolverDnDestroyParams(p);
    cusolverDnDestroy(h);
}

int main() {
    probe_cutensor_deep();
    probe_xpotrf_syevd_followup();
    return 0;
}
