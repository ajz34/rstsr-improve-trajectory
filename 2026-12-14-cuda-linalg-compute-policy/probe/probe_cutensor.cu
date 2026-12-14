#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuComplex.h>
#include <cutensor.h>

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

template <typename T>
static double max_rel(const std::vector<T>& a, const std::vector<T>& b);
template <> double max_rel<float>(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n = std::max(n, std::fabs((double)a[i] - (double)b[i])); d = std::max(d, std::fabs((double)b[i])); }
    return d > 0 ? n / d : n;
}
template <> double max_rel<double>(const std::vector<double>& a, const std::vector<double>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n = std::max(n, std::fabs(a[i] - b[i])); d = std::max(d, std::fabs(b[i])); }
    return d > 0 ? n / d : n;
}
template <> double max_rel<cuComplex>(const std::vector<cuComplex>& a, const std::vector<cuComplex>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n = std::max(n, std::hypot((double)a[i].x - b[i].x, (double)a[i].y - b[i].y)); d = std::max(d, std::hypot((double)b[i].x, (double)b[i].y)); }
    return d > 0 ? n / d : n;
}
template <> double max_rel<cuDoubleComplex>(const std::vector<cuDoubleComplex>& a, const std::vector<cuDoubleComplex>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n = std::max(n, std::hypot(a[i].x - b[i].x, a[i].y - b[i].y)); d = std::max(d, std::hypot(b[i].x, b[i].y)); }
    return d > 0 ? n / d : n;
}

struct DescItem { const char* name; cutensorComputeDescriptor_t desc; };

template <typename T>
static void test_family(cutensorHandle_t handle, const char* fam, cutensorDataType_t dtype,
                        const std::vector<DescItem>& descs, int n, bool four_d) {
    std::vector<int64_t> extA, extB, extC;
    std::vector<int32_t> modeA, modeB, modeC;
    size_t elems;
    if (!four_d) {
        extA = {n, n}; extB = {n, n}; extC = {n, n};
        modeA = {'i', 'k'}; modeB = {'k', 'j'}; modeC = {'i', 'j'};
        elems = (size_t)n * n;
    } else {
        int m = (int)std::round(std::sqrt((double)n)); // e.g. 32^4 for n=1024
        extA = {m, m, m, m}; extB = {m, m, m, m}; extC = {m, m, m, m};
        modeA = {'i', 'j', 'k', 'l'}; modeB = {'k', 'l', 'm', 'n'}; modeC = {'i', 'j', 'm', 'n'};
        elems = (size_t)m * m * m * m;
    }

    std::vector<T> hA(elems), hB(elems);
    for (size_t i = 0; i < elems; ++i) {
        if constexpr (std::is_same_v<T, float>) { hA[i] = (float)prng(i + 1); hB[i] = (float)prng(i + 500001); }
        else if constexpr (std::is_same_v<T, double>) { hA[i] = prng(i + 1); hB[i] = prng(i + 500001); }
        else if constexpr (std::is_same_v<T, cuComplex>) { hA[i] = make_cuComplex((float)prng(i + 1), (float)prng(i + 200001)); hB[i] = make_cuComplex((float)prng(i + 500001), (float)prng(i + 700001)); }
        else if constexpr (std::is_same_v<T, cuDoubleComplex>) { hA[i] = make_cuDoubleComplex(prng(i + 1), prng(i + 200001)); hB[i] = make_cuDoubleComplex(prng(i + 500001), prng(i + 700001)); }
    }
    T *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc(&dA, elems * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dB, elems * sizeof(T)));
    CHECK_CUDA(cudaMalloc(&dC, elems * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), elems * sizeof(T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), elems * sizeof(T), cudaMemcpyHostToDevice));

    cutensorTensorDescriptor_t tA, tB, tC;
    cutensorCreateTensorDescriptor(handle, &tA, extA.size(), extA.data(), nullptr, dtype, 128);
    cutensorCreateTensorDescriptor(handle, &tB, extB.size(), extB.data(), nullptr, dtype, 128);
    cutensorCreateTensorDescriptor(handle, &tC, extC.size(), extC.data(), nullptr, dtype, 128);

    std::vector<T> ref;
    Timer timer;
    T alpha, beta;
    if constexpr (std::is_same_v<T, float>) { alpha = 1.0f; beta = 0.0f; }
    else if constexpr (std::is_same_v<T, double>) { alpha = 1.0; beta = 0.0; }
    else if constexpr (std::is_same_v<T, cuComplex>) { alpha = make_cuComplex(1.0f, 0.0f); beta = make_cuComplex(0.0f, 0.0f); }
    else if constexpr (std::is_same_v<T, cuDoubleComplex>) { alpha = make_cuDoubleComplex(1.0, 0.0); beta = make_cuDoubleComplex(0.0, 0.0); }

    for (auto& di : descs) {
        cutensorOperationDescriptor_t op;
        cutensorStatus_t st_op = cutensorCreateContraction(
            handle, &op,
            tA, modeA.data(), CUTENSOR_OP_IDENTITY,
            tB, modeB.data(), CUTENSOR_OP_IDENTITY,
            tC, modeC.data(), CUTENSOR_OP_IDENTITY,
            tC, modeC.data(), di.desc);
        if (st_op != CUTENSOR_STATUS_SUCCESS) {
            printf("%-6s %-4s N=%-4d | %-8s | op_err=%s\n", fam, four_d ? "4D" : "2D", n, di.name, cutensorGetErrorString(st_op));
            continue;
        }
        cutensorPlanPreference_t pref;
        cutensorCreatePlanPreference(handle, &pref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE);
        uint64_t ws_min = 0, ws_def = 0, ws_max = 0;
        cutensorStatus_t st_w1 = cutensorEstimateWorkspaceSize(handle, op, pref, CUTENSOR_WORKSPACE_MIN, &ws_min);
        cutensorStatus_t st_w2 = cutensorEstimateWorkspaceSize(handle, op, pref, CUTENSOR_WORKSPACE_DEFAULT, &ws_def);
        cutensorStatus_t st_w3 = cutensorEstimateWorkspaceSize(handle, op, pref, CUTENSOR_WORKSPACE_MAX, &ws_max);

        cutensorPlan_t plan;
        uint64_t ws_use = std::min<uint64_t>(ws_def, 512ULL << 20);
        cutensorStatus_t st_pl = cutensorCreatePlan(handle, &plan, op, pref, ws_use);
        if (st_pl != CUTENSOR_STATUS_SUCCESS) {
            printf("%-6s %-4s N=%-4d | %-8s | ws(min/def/max)=%.1f/%.1f/%.1fMiB | plan_err=%s\n",
                   fam, four_d ? "4D" : "2D", n, di.name,
                   ws_min / 1048576.0, ws_def / 1048576.0, ws_max / 1048576.0,
                   cutensorGetErrorString(st_pl));
            cutensorDestroyPlanPreference(pref);
            cutensorDestroyOperationDescriptor(op);
            continue;
        }
        uint64_t ws_act = 0;
        cutensorPlanGetAttribute(handle, plan, CUTENSOR_PLAN_REQUIRED_WORKSPACE, &ws_act, sizeof(ws_act));
        void* dWs = nullptr;
        if (ws_act > 0) CHECK_CUDA(cudaMalloc(&dWs, ws_act));

        // warmup
        cutensorStatus_t st_ex = cutensorContract(handle, plan, &alpha, dA, dB, &beta, dC, dC, dWs, ws_act, 0);
        CHECK_CUDA(cudaDeviceSynchronize());
        timer.start();
        st_ex = cutensorContract(handle, plan, &alpha, dA, dB, &beta, dC, dC, dWs, ws_act, 0);
        float ms = timer.stop();

        std::vector<T> out(elems);
        CHECK_CUDA(cudaMemcpy(out.data(), dC, elems * sizeof(T), cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = out;
        printf("%-6s %-4s N=%-4d | %-8s | st=%d | ws(min/def/act)=%5.1f/%5.1f/%5.1f MiB | %7.3f ms | diff=%.3e\n",
               fam, four_d ? "4D" : "2D", n, di.name, (int)st_ex,
               ws_min / 1048576.0, ws_def / 1048576.0, ws_act / 1048576.0, ms, max_rel(out, ref));

        if (dWs) cudaFree(dWs);
        cutensorDestroyPlan(plan);
        cutensorDestroyPlanPreference(pref);
        cutensorDestroyOperationDescriptor(op);
        (void)st_w1; (void)st_w2; (void)st_w3;
    }

    cutensorDestroyTensorDescriptor(tA);
    cutensorDestroyTensorDescriptor(tB);
    cutensorDestroyTensorDescriptor(tC);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (CC %d.%d), cuTENSOR version=%zu\n\n", prop.name, prop.major, prop.minor, cutensorGetVersion());

    cutensorHandle_t handle;
    cutensorCreate(&handle);

    std::vector<DescItem> f32_descs = {
        {"32F", CUTENSOR_COMPUTE_DESC_32F},
        {"TF32", CUTENSOR_COMPUTE_DESC_TF32},
        {"3XTF32", CUTENSOR_COMPUTE_DESC_3XTF32},
        {"16F", CUTENSOR_COMPUTE_DESC_16F},
        {"16BF", CUTENSOR_COMPUTE_DESC_16BF},
        {"4X16F", CUTENSOR_COMPUTE_DESC_4X16F},
        {"9X16BF", CUTENSOR_COMPUTE_DESC_9X16BF},
    };
    std::vector<DescItem> f64_descs = {
        {"64F", CUTENSOR_COMPUTE_DESC_64F},
        {"32F", CUTENSOR_COMPUTE_DESC_32F},
        {"8XINT8", CUTENSOR_COMPUTE_DESC_8XINT8},
    };

    printf("=== CUTENSOR 2D (N=2048) ===\n");
    test_family<float>(handle, "f32", CUTENSOR_R_32F, f32_descs, 2048, false); printf("\n");
    test_family<cuComplex>(handle, "c32", CUTENSOR_C_32F, f32_descs, 2048, false); printf("\n");
    test_family<double>(handle, "f64", CUTENSOR_R_64F, f64_descs, 2048, false); printf("\n");
    test_family<cuDoubleComplex>(handle, "c64", CUTENSOR_C_64F, f64_descs, 2048, false); printf("\n");

    printf("=== CUTENSOR 4D (32^4 = 1024x1024 equiv) ===\n");
    test_family<float>(handle, "f32", CUTENSOR_R_32F, f32_descs, 1024, true); printf("\n");
    test_family<double>(handle, "f64", CUTENSOR_R_64F, f64_descs, 1024, true); printf("\n");
    test_family<cuDoubleComplex>(handle, "c64", CUTENSOR_C_64F, f64_descs, 1024, true); printf("\n");

    cutensorDestroy(handle);
    return 0;
}
