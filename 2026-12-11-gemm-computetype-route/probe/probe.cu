// Mechanical probe of the cuBLAS / cuBLASLt floating-point-emulation routes.
//
// Build:  nvcc -O3 -std=c++17 -arch=sm_120 probe.cu -o probe -lcublas -lcublasLt
//
// All symbol names used below were read out of the CUDA 13.4 headers:
//   /usr/local/cuda/include/library_types.h
//   /usr/local/cuda/include/cublas_api.h
//   /usr/local/cuda/include/cublasLt.h

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

// ---------------------------------------------------------------- helpers --

static const char* st_name(cublasStatus_t s) {
    const char* n = cublasGetStatusName(s);
    return n ? n : "?";
}
static const char* st_str(cublasStatus_t s) {
    const char* n = cublasGetStatusString(s);
    return n ? n : "?";
}
static void pr_st(const char* tag, cublasStatus_t s) {
    printf("%s status=%d name=%s string=\"%s\"\n", tag, (int)s, st_name(s), st_str(s));
}
static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) printf("  [cuda error] %s -> %s\n", what, cudaGetErrorString(e));
}
static double mib(size_t bytes) { return (double)bytes / (1024.0 * 1024.0); }

struct Shape {
    const char* label;
    int m, n, k, batch;
};

// ------------------------------------------------------- (a) heuristic query --

struct HeurRes {
    cublasStatus_t desc_st;      // cublasLtMatmulDescCreate
    cublasStatus_t attach_st;    // CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR set
    cublasStatus_t heur_st;      // cublasLtMatmulAlgoGetHeuristic
    int n;                       // algorithms returned
    int n_emu;                   // how many advertise emulation support
    size_t ws0;                  // first algo workspaceSize (bytes)
    int cap0;                    // first algo CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT
    int32_t algo_id0;            // first algo CUBLASLT_ALGO_CONFIG_ID
    float waves0;                // first algo wavesCount
    cublasStatus_t state0;       // first algo heuristic state
    size_t ws_max;               // max workspaceSize over returned algos
};

static HeurRes lt_heur(cublasLtHandle_t lt, cublasComputeType_t ct, cudaDataType_t scale, cudaDataType_t dt,
                       const Shape& s, bool attach_emu, int32_t strategy, uint64_t ws_budget, int req) {
    HeurRes o;
    memset(&o, 0, sizeof(o));
    o.desc_st = o.attach_st = o.heur_st = CUBLAS_STATUS_NOT_INITIALIZED;
    o.state0 = CUBLAS_STATUS_NOT_INITIALIZED;
    o.cap0 = -1;
    o.algo_id0 = -1;

    cublasLtMatmulDesc_t op = nullptr;
    o.desc_st = cublasLtMatmulDescCreate(&op, ct, scale);
    if (o.desc_st != CUBLAS_STATUS_SUCCESS) return o;

    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtEmulationDesc_t emu = nullptr;
    if (attach_emu) {
        cublasStatus_t es = cublasLtEmulationDescCreate(&emu);
        if (es != CUBLAS_STATUS_SUCCESS) { o.attach_st = es; cublasLtMatmulDescDestroy(op); return o; }
        cublasLtEmulationDescSetAttribute(emu, CUBLASLT_EMULATION_DESC_STRATEGY, &strategy, sizeof(strategy));
        o.attach_st = cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR,
                                                     &emu, sizeof(emu));
        if (o.attach_st != CUBLAS_STATUS_SUCCESS) {
            cublasLtEmulationDescDestroy(emu); cublasLtMatmulDescDestroy(op); return o;
        }
    }

    cublasLtMatrixLayout_t A, B, C, D;
    cublasLtMatrixLayoutCreate(&A, dt, s.m, s.k, s.m);
    cublasLtMatrixLayoutCreate(&B, dt, s.k, s.n, s.k);
    cublasLtMatrixLayoutCreate(&C, dt, s.m, s.n, s.m);
    cublasLtMatrixLayoutCreate(&D, dt, s.m, s.n, s.m);
    if (s.batch > 1) {
        int32_t bc = s.batch;
        int64_t sa = (int64_t)s.m * s.k, sb = (int64_t)s.k * s.n, sc = (int64_t)s.m * s.n;
        cublasLtMatrixLayoutSetAttribute(A, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(B, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(C, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(D, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(A, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
        cublasLtMatrixLayoutSetAttribute(B, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
        cublasLtMatrixLayoutSetAttribute(C, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
        cublasLtMatrixLayoutSetAttribute(D, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
    }

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &ws_budget, sizeof(ws_budget));

    std::vector<cublasLtMatmulHeuristicResult_t> res((size_t)req);
    int n = 0;
    o.heur_st = cublasLtMatmulAlgoGetHeuristic(lt, op, A, B, C, D, pref, req, res.data(), &n);
    o.n = n;
    if (o.heur_st == CUBLAS_STATUS_SUCCESS && n > 0) {
        o.ws0 = res[0].workspaceSize;
        o.waves0 = res[0].wavesCount;
        o.state0 = res[0].state;
        size_t sw = 0;
        int32_t cap = -1;
        cublasLtMatmulAlgoCapGetAttribute(&res[0].algo,
                                          CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT,
                                          &cap, sizeof(cap), &sw);
        o.cap0 = cap;
        int32_t id = -1; size_t si = 0;
        cublasLtMatmulAlgoConfigGetAttribute(&res[0].algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &si);
        o.algo_id0 = id;
        for (int i = 0; i < n; ++i) {
            int32_t c2 = -1; size_t s2 = 0;
            cublasLtMatmulAlgoCapGetAttribute(&res[i].algo,
                                              CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT,
                                              &c2, sizeof(c2), &s2);
            if (c2 != 0) o.n_emu++;
            if (res[i].workspaceSize > o.ws_max) o.ws_max = res[i].workspaceSize;
        }
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(A); cublasLtMatrixLayoutDestroy(B);
    cublasLtMatrixLayoutDestroy(C); cublasLtMatrixLayoutDestroy(D);
    if (emu) cublasLtEmulationDescDestroy(emu);
    cublasLtMatmulDescDestroy(op);
    return o;
}

static void print_heur_row(const char* cfg, const Shape& s, const HeurRes& o) {
    printf("A|%-18s|%dx%dx%d b%d|%s|desc=%d(%s)|attach=%d|heur=%d(%s)|n=%d|n_emu=%d|ws0=%zu (%.2f MiB)|"
           "cap0=%d|algo_id0=%d|waves0=%.3f|state0=%d|ws_max=%zu (%.2f MiB)\n",
           s.label, s.m, s.n, s.k, s.batch, cfg,
           (int)o.desc_st, st_name(o.desc_st), (int)o.attach_st,
           (int)o.heur_st, st_name(o.heur_st), o.n, o.n_emu, o.ws0, mib(o.ws0),
           o.cap0, o.algo_id0, o.waves0, (int)o.state0, o.ws_max, mib(o.ws_max));
}

// ------------------------------------------------- (b) execute emulated GEMM --

struct RunRes {
    cublasStatus_t desc_st, heur_st, run_st, sync_err;
    int n, cap0;
    size_t ws0;
    int32_t mant;      // read back from the device mantissa-bit-count pointer
    float ms;
};

static RunRes lt_run(cublasLtHandle_t lt, cublasComputeType_t ct, cudaDataType_t scale, cudaDataType_t dt,
                     const Shape& s, bool attach_emu, int32_t strategy, int32_t mant_ctrl, int32_t max_bits,
                     int32_t* d_mant, void* dA, void* dB, void* dC, void* dD, void* ws, size_t ws_size,
                     const void* alpha, const void* beta,
                     int32_t bit_offset = 0, bool set_offset = false) {
    RunRes r;
    memset(&r, 0, sizeof(r));
    r.desc_st = r.heur_st = r.run_st = CUBLAS_STATUS_NOT_INITIALIZED;
    r.sync_err = CUBLAS_STATUS_SUCCESS;
    r.cap0 = -1;
    r.mant = -99999;

    cublasLtMatmulDesc_t op = nullptr;
    r.desc_st = cublasLtMatmulDescCreate(&op, ct, scale);
    if (r.desc_st != CUBLAS_STATUS_SUCCESS) return r;
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtEmulationDesc_t emu = nullptr;
    if (attach_emu) {
        cublasLtEmulationDescCreate(&emu);
        cublasLtEmulationDescSetAttribute(emu, CUBLASLT_EMULATION_DESC_STRATEGY, &strategy, sizeof(strategy));
        if (mant_ctrl >= 0)
            cublasLtEmulationDescSetAttribute(emu, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL,
                                              &mant_ctrl, sizeof(mant_ctrl));
        if (max_bits > 0)
            cublasLtEmulationDescSetAttribute(emu, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT,
                                              &max_bits, sizeof(max_bits));
        if (set_offset)
            cublasLtEmulationDescSetAttribute(emu, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET,
                                              &bit_offset, sizeof(bit_offset));
        if (d_mant)
            cublasLtEmulationDescSetAttribute(emu, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER,
                                              &d_mant, sizeof(d_mant));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, &emu, sizeof(emu));
    }

    cublasLtMatrixLayout_t A, B, C, D;
    cublasLtMatrixLayoutCreate(&A, dt, s.m, s.k, s.m);
    cublasLtMatrixLayoutCreate(&B, dt, s.k, s.n, s.k);
    cublasLtMatrixLayoutCreate(&C, dt, s.m, s.n, s.m);
    cublasLtMatrixLayoutCreate(&D, dt, s.m, s.n, s.m);

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    uint64_t wsb = (uint64_t)ws_size;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));

    cublasLtMatmulHeuristicResult_t res[4];
    int n = 0;
    r.heur_st = cublasLtMatmulAlgoGetHeuristic(lt, op, A, B, C, D, pref, 4, res, &n);
    r.n = n;
    if (r.heur_st == CUBLAS_STATUS_SUCCESS && n > 0) {
        r.ws0 = res[0].workspaceSize;
        int32_t cap = -1; size_t sw = 0;
        cublasLtMatmulAlgoCapGetAttribute(&res[0].algo, CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT,
                                          &cap, sizeof(cap), &sw);
        r.cap0 = cap;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        r.run_st = cublasLtMatmul(lt, op, alpha, dA, A, dB, B, beta, dC, C, dD, D,
                                  &res[0].algo, ws, ws_size, 0);
        cudaEventRecord(e1);
        cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            printf("  [cuda error] sync after matmul: %s\n", cudaGetErrorString(ce));
            r.sync_err = CUBLAS_STATUS_EXECUTION_FAILED;
        }
        cudaEventElapsedTime(&r.ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    if (d_mant) {
        int32_t h = -99999;
        ck(cudaMemcpy(&h, d_mant, sizeof(int32_t), cudaMemcpyDeviceToHost), "mantissa readback");
        r.mant = h;
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(A); cublasLtMatrixLayoutDestroy(B);
    cublasLtMatrixLayoutDestroy(C); cublasLtMatrixLayoutDestroy(D);
    if (emu) cublasLtEmulationDescDestroy(emu);
    cublasLtMatmulDescDestroy(op);
    return r;
}

// ------------------------------------------------------------------- main --

int main() {
    int dev = 0;
    ck(cudaSetDevice(dev), "cudaSetDevice");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);

    cublasLtHandle_t lt = nullptr;
    cublasLtCreate(&lt);
    cublasHandle_t h = nullptr;
    cublasCreate(&h);
    int cublas_ver = 0;
    cublasGetVersion_v2(h, &cublas_ver);
    size_t lt_ver = cublasLtGetVersion();

    printf("ENV|device=%s|cc=%d.%d|SMs=%d|mem=%.0f MiB|driver=%d|runtime=%d|cublas=%d|cublasLt=%zu\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0), drv, rt, cublas_ver, lt_ver);
    const char* envs[] = {"CUBLAS_EMULATION_STRATEGY", "CUBLAS_WORKSPACE_CONFIG",
                          "CUBLASLT_HEURISTICS_CACHE_CAPACITY", "CUBLAS_VERBOSE"};
    for (const char* e : envs) {
        const char* v = getenv(e);
        printf("ENV|var %s=%s\n", e, v ? v : "<unset>");
    }

    // ------------------------------------------------------------- (a) -----
    printf("\n== (a) cublasLtMatmulAlgoGetHeuristic, real CUDA_R_64F ==\n");
    printf("A|requestedAlgoCount=16 for every row\n");
    Shape shapes[] = {
        {"sq512",  512,  512,  512, 1},
        {"sq1024", 1024, 1024, 1024, 1},
        {"sq2048", 2048, 2048, 2048, 1},
        {"sq4096", 4096, 4096, 4096, 1},
        {"rect4096x2048x1024", 4096, 2048, 1024, 1},
        {"sq2048_b4", 2048, 2048, 2048, 4},
    };
    const size_t WS32 = 32ull << 20, WS512 = 512ull << 20;
    for (const Shape& s : shapes) {
        HeurRes a = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s,
                            true, (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER, WS32, 16);
        print_heur_row("emu-eager-32MiB", s, a);
        HeurRes b = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s,
                            true, (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER, WS512, 16);
        print_heur_row("emu-eager-512MiB", s, b);
        HeurRes c = lt_heur(lt, CUBLAS_COMPUTE_64F, CUDA_R_64F, CUDA_R_64F, s, false, 0, WS32, 16);
        print_heur_row("plain-64F-32MiB", s, c);
        // extra: emulated compute type but no emulation descriptor attached
        HeurRes d = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s,
                            false, 0, WS32, 16);
        print_heur_row("emu-ct-only-32MiB", s, d);
    }

    // ------------------------------------------------------------- (b) -----
    printf("\n== (b) executed emulated DGEMM 2048^3 through cuBLASLt ==\n");
    {
        Shape s = {"sq2048", 2048, 2048, 2048, 1};
        size_t nA = (size_t)s.m * s.k, nB = (size_t)s.k * s.n, nC = (size_t)s.m * s.n;
        std::vector<double> hA(nA), hB(nB);
        unsigned seed = 1u;
        for (size_t i = 0; i < nA; ++i) { seed = seed * 1664525u + 1013904223u;
            hA[i] = (double)((int)(seed >> 8) % 2001 - 1000) / 1000.0; }
        for (size_t i = 0; i < nB; ++i) { seed = seed * 1664525u + 1013904223u;
            hB[i] = (double)((int)(seed >> 8) % 2001 - 1000) / 1000.0; }
        void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *ws = nullptr;
        ck(cudaMalloc(&dA, nA * 8), "malloc A");
        ck(cudaMalloc(&dB, nB * 8), "malloc B");
        ck(cudaMalloc(&dC, nC * 8), "malloc C");
        ck(cudaMalloc(&dD, nC * 8), "malloc D");
        size_t ws_size = 512ull << 20;
        ck(cudaMalloc(&ws, ws_size), "malloc ws");
        ck(cudaMemcpy(dA, hA.data(), nA * 8, cudaMemcpyHostToDevice), "copy A");
        ck(cudaMemcpy(dB, hB.data(), nB * 8, cudaMemcpyHostToDevice), "copy B");
        ck(cudaMemset(dC, 0, nC * 8), "memset C");

        int32_t* d_mant = nullptr;
        ck(cudaMalloc(&d_mant, sizeof(int32_t)), "malloc mant");
        const int32_t SENT = -12345;
        double one = 1.0, zero = 0.0;

        // native reference
        std::vector<double> ref(nC);
        {
            ck(cudaMemset(dD, 0, nC * 8), "memset D");
            RunRes r = lt_run(lt, CUBLAS_COMPUTE_64F, CUDA_R_64F, CUDA_R_64F, s, false, 0, -1, 0,
                              nullptr, dA, dB, dC, dD, ws, ws_size, &one, &zero);
            ck(cudaMemcpy(ref.data(), dD, nC * 8, cudaMemcpyDeviceToHost), "copy D native");
            printf("B|native CUBLAS_COMPUTE_64F|heur=%d(%s)|n=%d|cap0=%d|ws0=%zu|run=%d(%s)|ms=%.3f\n",
                   (int)r.heur_st, st_name(r.heur_st), r.n, r.cap0, r.ws0, (int)r.run_st, st_name(r.run_st), r.ms);
        }

        auto emu_case = [&](const char* tag, cublasComputeType_t ct, int32_t strategy, int32_t ctrl,
                            int32_t maxbits) {
            ck(cudaMemset(dD, 0, nC * 8), "memset D");
            ck(cudaMemcpy(d_mant, &SENT, sizeof(int32_t), cudaMemcpyHostToDevice), "prime mant");
            RunRes r = lt_run(lt, ct, CUDA_R_64F, CUDA_R_64F, s,
                              true, strategy, ctrl, maxbits, d_mant, dA, dB, dC, dD, ws, ws_size, &one, &zero);
            std::vector<double> out(nC);
            ck(cudaMemcpy(out.data(), dD, nC * 8, cudaMemcpyDeviceToHost), "copy D emu");
            double num = 0.0, den = 0.0, maxabs = 0.0;
            size_t same = 0;
            for (size_t i = 0; i < nC; ++i) {
                double df = out[i] - ref[i];
                num += df * df; den += ref[i] * ref[i];
                if (fabs(df) > maxabs) maxabs = fabs(df);
                if (memcmp(&out[i], &ref[i], 8) == 0) ++same;
            }
            printf("B|%-40s|heur=%d(%s)|n=%d|cap0=%d|ws0=%zu|run=%d(%s)|ms=%.3f|mantissa_bits=%d|"
                   "vs_native_rel=%.3e|maxabs=%.3e|identical=%zu/%zu\n",
                   tag, (int)r.heur_st, st_name(r.heur_st), r.n, r.cap0, r.ws0,
                   (int)r.run_st, st_name(r.run_st), r.ms, r.mant,
                   den > 0 ? sqrt(num / den) : -1.0, maxabs, same, nC);
        };
        emu_case("emu eager, dynamic mantissa", CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                 (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER,
                 (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC, 0);
        emu_case("emu eager, fixed maxbits=40", CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                 (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER,
                 (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_FIXED, 40);
        emu_case("emu eager, fixed maxbits=55", CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                 (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER,
                 (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_FIXED, 55);
        emu_case("emu performant, dynamic mantissa", CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                 (int32_t)CUBLAS_EMULATION_STRATEGY_PERFORMANT,
                 (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC, 0);
        // control: plain compute type but an eager emulation descriptor with the
        // mantissa-bit-count pointer wired up -> readback tells whether emulation ran
        emu_case("CONTROL plain 64F + eager emu desc", CUBLAS_COMPUTE_64F,
                 (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER,
                 (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC, 0);

        // emulated compute type + eager descriptor but only a 32 MiB workspace
        // budget: the heuristic returns non-emulation algorithms only, so this is
        // the candidate case for the documented "-1 = emulation not used" readback
        {
            ck(cudaMemset(dD, 0, nC * 8), "memset D");
            ck(cudaMemcpy(d_mant, &SENT, sizeof(int32_t), cudaMemcpyHostToDevice), "prime mant");
            RunRes r = lt_run(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s,
                              true, (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER,
                              (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC, 0, d_mant,
                              dA, dB, dC, dD, ws, 32ull << 20, &one, &zero);
            std::vector<double> out(nC);
            ck(cudaMemcpy(out.data(), dD, nC * 8, cudaMemcpyDeviceToHost), "copy D 32MiB");
            double num = 0.0, den = 0.0; size_t same = 0;
            for (size_t i = 0; i < nC; ++i) {
                double df = out[i] - ref[i];
                num += df * df; den += ref[i] * ref[i];
                if (memcmp(&out[i], &ref[i], 8) == 0) ++same;
            }
            printf("B|%-40s|heur=%d(%s)|n=%d|cap0=%d|ws0=%zu|run=%d(%s)|ms=%.3f|mantissa_bits=%d|"
                   "vs_native_rel=%.3e|identical=%zu/%zu\n",
                   "emu eager, 32 MiB ws budget", (int)r.heur_st, st_name(r.heur_st), r.n, r.cap0,
                   r.ws0, (int)r.run_st, st_name(r.run_st), r.ms, r.mant,
                   den > 0 ? sqrt(num / den) : -1.0, same, nC);
        }

        // a max-mantissa-bit-count below the recommended value should push the
        // library onto the documented "floating-point representation is used"
        // path; does the readback then report -1?
        auto cap_case = [&](const char* tag, int32_t ctrl, int32_t maxbits, int32_t off, bool setoff) {
            ck(cudaMemset(dD, 0, nC * 8), "memset D");
            ck(cudaMemcpy(d_mant, &SENT, sizeof(int32_t), cudaMemcpyHostToDevice), "prime mant");
            RunRes r = lt_run(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s,
                              true, (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER, ctrl, maxbits, d_mant,
                              dA, dB, dC, dD, ws, ws_size, &one, &zero, off, setoff);
            std::vector<double> out(nC);
            ck(cudaMemcpy(out.data(), dD, nC * 8, cudaMemcpyDeviceToHost), "copy D cap");
            double num = 0.0, den = 0.0; size_t same = 0;
            for (size_t i = 0; i < nC; ++i) {
                double df = out[i] - ref[i];
                num += df * df; den += ref[i] * ref[i];
                if (memcmp(&out[i], &ref[i], 8) == 0) ++same;
            }
            printf("B|%-40s|heur=%d(%s)|n=%d|cap0=%d|ws0=%zu|run=%d(%s)|ms=%.3f|mantissa_bits=%d|"
                   "vs_native_rel=%.3e|identical=%zu/%zu\n",
                   tag, (int)r.heur_st, st_name(r.heur_st), r.n, r.cap0, r.ws0,
                   (int)r.run_st, st_name(r.run_st), r.ms, r.mant,
                   den > 0 ? sqrt(num / den) : -1.0, same, nC);
        };
        cap_case("dynamic ctrl, max bits=8", (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC, 8, 0, false);
        cap_case("dynamic ctrl, max bits=20", (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC, 20, 0, false);
        cap_case("fixed ctrl, max bits=8", (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_FIXED, 8, 0, false);
        cap_case("dynamic ctrl, bit offset=-30", (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC, 0,
                 -30, true);

        // emulation descriptor attribute round trip (sizes / defaults)
        {
            cublasLtEmulationDesc_t e = nullptr;
            cublasStatus_t cs = cublasLtEmulationDescCreate(&e);
            size_t need = 0;
            cublasStatus_t gs = cublasLtEmulationDescGetAttribute(
                e, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, nullptr, 0, &need);
            int32_t strat = -1; size_t sw = 0;
            cublasLtEmulationDescGetAttribute(e, CUBLASLT_EMULATION_DESC_STRATEGY, &strat, sizeof(strat), &sw);
            int32_t mc = -1;
            cublasLtEmulationDescGetAttribute(e, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL,
                                              &mc, sizeof(mc), &sw);
            int32_t mb = -1;
            cublasLtEmulationDescGetAttribute(e, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT,
                                              &mb, sizeof(mb), &sw);
            int32_t sv = -1;
            cublasLtEmulationDescGetAttribute(e, CUBLASLT_EMULATION_DESC_SPECIAL_VALUES_SUPPORT,
                                              &sv, sizeof(sv), &sw);
            printf("B|emulation descriptor defaults|create=%d(%s)|ptr_attr_needed_bytes=%zu(get=%d)|"
                   "strategy=%d|mantissa_control=%d|max_mantissa_bits=%d|special_values=0x%x\n",
                   (int)cs, st_name(cs), need, (int)gs, strat, mc, mb, sv);
            cublasLtEmulationDescDestroy(e);
        }

        // handle-setter route: cublasSetFixedPointEmulationMantissaBitCountPointer + cublasGemmEx
        {
            ck(cudaMemset(dD, 0, nC * 8), "memset D");
            ck(cudaMemcpy(d_mant, &SENT, sizeof(int32_t), cudaMemcpyHostToDevice), "prime mant");
            cublasStatus_t s1 = cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
            cublasStatus_t s2 = cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_mant);
            cublasStatus_t s3 = cublasSetWorkspace_v2(h, ws, ws_size);
            double alpha = 1.0, beta = 0.0;
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaDeviceSynchronize(); cudaEventRecord(e0);
            cublasStatus_t g = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, s.m, s.n, s.k, &alpha,
                                            dA, CUDA_R_64F, s.m, dB, CUDA_R_64F, s.k, &beta,
                                            dD, CUDA_R_64F, s.m,
                                            (cublasComputeType_t)CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                                            CUBLAS_GEMM_DEFAULT);
            cudaEventRecord(e1);
            ck(cudaDeviceSynchronize(), "sync after GemmEx");
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            int32_t hv = -99999;
            ck(cudaMemcpy(&hv, d_mant, sizeof(int32_t), cudaMemcpyDeviceToHost), "mant readback");
            printf("B|handle route cublasGemmEx emu 2048^3|setStrategy=%d|setMantPtr=%d|setWorkspace=%d|"
                   "gemmex=%d(%s)|ms=%.3f|mantissa_bits=%d\n",
                   (int)s1, (int)s2, (int)s3, (int)g, st_name(g), ms, hv);
            int32_t* back = nullptr;
            cublasStatus_t gs = cublasGetFixedPointEmulationMantissaBitCountPointer(h, &back);
            printf("B|handle getter cublasGetFixedPointEmulationMantissaBitCountPointer|status=%d(%s)|ptr=%s\n",
                   (int)gs, st_name(gs), (back == d_mant ? "same as set" : (back ? "different" : "NULL")));
            cublasSetFixedPointEmulationMantissaBitCountPointer(h, nullptr);
            cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT);
        }

        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dD); cudaFree(ws); cudaFree(d_mant);
    }

    // ------------------------------------------------------------- (c) -----
    printf("\n== (c) cublasGemmEx acceptance of the emulated FP64 compute type ==\n");
    {
        const int M = 512, N = 512, K = 512;
        void *dbuf = nullptr, *ws = nullptr;
        // three distinct regions, each large enough for the widest element type
        // (complex double = 16 bytes) so that A, B and C never overlap
        size_t region = (size_t)M * N * 16;
        ck(cudaMalloc(&dbuf, 3 * region), "malloc operands");
        ck(cudaMalloc(&ws, 32ull << 20), "malloc ws32");
        ck(cudaMemset(dbuf, 0, 3 * region), "memset operands");
        cublasSetWorkspace_v2(h, ws, 32ull << 20);

        double a = 1.0, b = 0.0;
        cuDoubleComplex ca = {1.0, 0.0}, cb = {0.0, 0.0};
        cuFloatComplex cfa = {1.0f, 0.0f}, cfb = {0.0f, 0.0f};

        auto elem = [](cudaDataType_t dt) -> size_t {
            switch (dt) {
                case CUDA_R_32F: return 4;
                case CUDA_R_64F: return 8;
                case CUDA_C_32F: return 8;
                case CUDA_C_64F: return 16;
                default: return 16;
            }
        };
        auto gemmex = [&](const char* tag, cudaDataType_t dt, cublasComputeType_t ct,
                          const void* alpha, const void* beta) {
            size_t es = elem(dt);
            void* pA = dbuf;
            void* pB = (char*)dbuf + (size_t)M * K * es;
            void* pC = (char*)dbuf + 2 * (size_t)M * N * es;
            cublasStatus_t s = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, alpha,
                                            pA, dt, M, pB, dt, K, beta, pC, dt, M,
                                            ct, CUBLAS_GEMM_DEFAULT);
            printf("C|%-46s|dt=%d|computeType=%d|status=%d name=%s string=\"%s\"\n",
                   tag, (int)dt, (int)ct, (int)s, st_name(s), st_str(s));
            cudaDeviceSynchronize();
            return s;
        };

        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);

        gemmex("baseline real: COMPUTE_64F", CUDA_R_64F, CUBLAS_COMPUTE_64F, &a, &b);
        gemmex("emu real: COMPUTE_64F_EMULATED_FIXEDPOINT", CUDA_R_64F,
               CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, &a, &b);
        gemmex("control complex: COMPUTE_64F", CUDA_C_64F, CUBLAS_COMPUTE_64F, &ca, &cb);
        gemmex("emu complex: COMPUTE_64F_EMULATED_FIXEDPOINT", CUDA_C_64F,
               CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, &ca, &cb);
        gemmex("emu complex fp32: COMPUTE_32F_EMULATED_16BFX9", CUDA_C_32F,
               CUBLAS_COMPUTE_32F_EMULATED_16BFX9, &cfa, &cfb);
        gemmex("control complex fp32: COMPUTE_32F", CUDA_C_32F, CUBLAS_COMPUTE_32F, &cfa, &cfb);

        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT);
        gemmex("emu real, handle strategy DEFAULT", CUDA_R_64F,
               CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, &a, &b);
        gemmex("emu complex, handle strategy DEFAULT", CUDA_C_64F,
               CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, &ca, &cb);

        // classic math-mode route (handle flag instead of compute type)
        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
        cublasStatus_t ms1 = cublasSetMathMode(h, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH);
        double* rA = (double*)dbuf;
        double* rB = (double*)((char*)dbuf + (size_t)M * K * 8);
        double* rC = (double*)((char*)dbuf + 2 * (size_t)M * N * 8);
        cublasStatus_t d1 = cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &a,
                                        rA, M, rB, K, &b, rC, M);
        cudaDeviceSynchronize();
        cuDoubleComplex* zA = (cuDoubleComplex*)dbuf;
        cuDoubleComplex* zB = (cuDoubleComplex*)((char*)dbuf + (size_t)M * K * 16);
        cuDoubleComplex* zC = (cuDoubleComplex*)((char*)dbuf + 2 * (size_t)M * N * 16);
        cublasStatus_t z1 = cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &ca,
                                        zA, M, zB, K, &cb, zC, M);
        cudaDeviceSynchronize();
        printf("C|%-46s|setMathMode=%d|dgemm=%d(%s)|zgemm=%d(%s)\n",
               "classic route: math mode FP64_EMULATED_FIXEDPOINT", (int)ms1,
               (int)d1, st_name(d1), (int)z1, st_name(z1));
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT);

        cudaFree(dbuf); cudaFree(ws);
    }

    // ------------------------------------------------------------- (d) -----
    printf("\n== (d) cuBLASLt heuristic with complex CUDA_C_64F operands ==\n");
    {
        Shape s = {"sq2048", 2048, 2048, 2048, 1};
        HeurRes a = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_C_64F, CUDA_C_64F, s,
                            true, (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER, WS512, 16);
        print_heur_row("cplx-emu-eager-512MiB", s, a);
        HeurRes b = lt_heur(lt, CUBLAS_COMPUTE_64F, CUDA_C_64F, CUDA_C_64F, s, false, 0, WS512, 16);
        print_heur_row("cplx-plain-64F-512MiB", s, b);
        HeurRes c = lt_heur(lt, CUBLAS_COMPUTE_32F_EMULATED_16BFX9, CUDA_C_32F, CUDA_C_32F, s,
                            true, (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER, WS512, 16);
        print_heur_row("cplx-f32-emu-16BFX9-512MiB", s, c);
        HeurRes d = lt_heur(lt, CUBLAS_COMPUTE_32F, CUDA_C_32F, CUDA_C_32F, s, false, 0, WS512, 16);
        print_heur_row("cplx-f32-plain-512MiB", s, d);
        // real reference rows at the same budget, for comparison
        HeurRes e = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s,
                            true, (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER, WS512, 16);
        print_heur_row("real-emu-eager-512MiB", s, e);
    }

    // ------------------------------------------------------------- (e) -----
    printf("\n== (e) extras: workspace sweep, descriptor dependence, complex execution ==\n");
    {
        Shape s4096 = {"sq4096", 4096, 4096, 4096, 1};
        Shape s2048 = {"sq2048", 2048, 2048, 2048, 1};
        const uint64_t budgets[] = {32ull << 20, 128ull << 20, 256ull << 20, 512ull << 20,
                                    1ull << 30, 2ull << 30, 4ull << 30};
        for (uint64_t b : budgets) {
            char tag[64];
            snprintf(tag, sizeof(tag), "emu-eager-%.0fMiB", (double)b / (1024.0 * 1024.0));
            HeurRes r = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s4096,
                                true, (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER, b, 16);
            print_heur_row(tag, s4096, r);
        }
        for (uint64_t b : budgets) {
            char tag[64];
            snprintf(tag, sizeof(tag), "emu-eager-%.0fMiB", (double)b / (1024.0 * 1024.0));
            HeurRes r = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s2048,
                                true, (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER, b, 16);
            print_heur_row(tag, s2048, r);
        }
        // does the emulation descriptor matter, or is the compute type enough?
        HeurRes c1 = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s2048,
                             false, 0, 512ull << 20, 16);
        print_heur_row("emu-ct-only-512MiB", s2048, c1);
        HeurRes c2 = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s4096,
                             false, 0, 4ull << 30, 16);
        print_heur_row("emu-ct-only-4096MiB", s4096, c2);
        HeurRes c3 = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s2048,
                             true, (int32_t)CUBLAS_EMULATION_STRATEGY_PERFORMANT, 512ull << 20, 16);
        print_heur_row("emu-performant-512MiB", s2048, c3);
        HeurRes c4 = lt_heur(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_R_64F, CUDA_R_64F, s2048,
                             true, (int32_t)CUBLAS_EMULATION_STRATEGY_DEFAULT, 512ull << 20, 16);
        print_heur_row("emu-default-strategy-512MiB", s2048, c4);
    }

    // e2: complex double, cublasGemmEx route, non-zero data, mantissa readback
    {
        const int M = 512, N = 512, K = 512;
        size_t nn = (size_t)M * N;
        unsigned seed = 7u;
        auto rnd = [&]() { seed = seed * 1664525u + 1013904223u;
                           return (double)((int)(seed >> 8) % 2001 - 1000) / 1000.0; };
        std::vector<cuDoubleComplex> hA(nn), hB(nn);
        for (size_t i = 0; i < nn; ++i) { hA[i].x = rnd(); hA[i].y = rnd(); }
        for (size_t i = 0; i < nn; ++i) { hB[i].x = rnd(); hB[i].y = rnd(); }
        cuDoubleComplex *dA = nullptr, *dB = nullptr, *dCref = nullptr, *dCemu = nullptr;
        void* ws = nullptr;
        ck(cudaMalloc(&dA, nn * 16), "malloc zA");
        ck(cudaMalloc(&dB, nn * 16), "malloc zB");
        ck(cudaMalloc(&dCref, nn * 16), "malloc zCref");
        ck(cudaMalloc(&dCemu, nn * 16), "malloc zCemu");
        size_t wss = 32ull << 20;
        ck(cudaMalloc(&ws, wss), "malloc ws");
        ck(cudaMemcpy(dA, hA.data(), nn * 16, cudaMemcpyHostToDevice), "copy zA");
        ck(cudaMemcpy(dB, hB.data(), nn * 16, cudaMemcpyHostToDevice), "copy zB");
        int32_t* dm = nullptr;
        ck(cudaMalloc(&dm, sizeof(int32_t)), "malloc mant");
        const int32_t SENT = -12345;
        cuDoubleComplex ca = {1.0, 0.0}, cb = {0.0, 0.0};

        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT);
        cublasSetFixedPointEmulationMantissaBitCountPointer(h, nullptr);
        cublasSetWorkspace_v2(h, ws, wss);
        cublasStatus_t zref = cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &ca,
                                          dA, M, dB, K, &cb, dCref, M);
        ck(cudaDeviceSynchronize(), "sync zgemm");
        std::vector<cuDoubleComplex> ref(nn), out(nn);
        ck(cudaMemcpy(ref.data(), dCref, nn * 16, cudaMemcpyDeviceToHost), "copy zref");

        auto cmp = [&](const char* tag, cublasStatus_t st, int32_t mant, float ms) {
            double num = 0.0, den = 0.0, maxabs = 0.0;
            for (size_t i = 0; i < nn; ++i) {
                double dx = out[i].x - ref[i].x, dy = out[i].y - ref[i].y;
                double d2 = dx * dx + dy * dy;
                num += d2;
                den += ref[i].x * ref[i].x + ref[i].y * ref[i].y;
                if (sqrt(d2) > maxabs) maxabs = sqrt(d2);
            }
            printf("E|%-44s|status=%d(%s)|ms=%.3f|mantissa_bits=%d|vs_zgemm_rel=%.3e|maxabs=%.3e\n",
                   tag, (int)st, st_name(st), ms, mant,
                   den > 0 ? sqrt(num / den) : -1.0, maxabs);
        };

        // emulated complex through cublasGemmEx
        ck(cudaMemset(dCemu, 0, nn * 16), "memset zCemu");
        ck(cudaMemcpy(dm, &SENT, sizeof(int32_t), cudaMemcpyHostToDevice), "prime mant");
        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
        cublasSetFixedPointEmulationMantissaBitCountPointer(h, dm);
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaDeviceSynchronize(); cudaEventRecord(e0);
        cublasStatus_t ge = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &ca,
                                         dA, CUDA_C_64F, M, dB, CUDA_C_64F, K, &cb,
                                         dCemu, CUDA_C_64F, M,
                                         (cublasComputeType_t)CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                                         CUBLAS_GEMM_DEFAULT);
        cudaEventRecord(e1);
        ck(cudaDeviceSynchronize(), "sync emu zgemmex");
        float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        int32_t hv = -99999;
        ck(cudaMemcpy(&hv, dm, sizeof(int32_t), cudaMemcpyDeviceToHost), "mant readback");
        ck(cudaMemcpy(out.data(), dCemu, nn * 16, cudaMemcpyDeviceToHost), "copy zemu");
        printf("E|%-44s|status=%d name=%s string=\"%s\"\n", "cublasGemmEx CUDA_C_64F + COMPUTE_64F_EMULATED_FIXEDPOINT",
               (int)ge, st_name(ge), st_str(ge));
        cmp("complex emu via cublasGemmEx (eager)", ge, hv, ms);

        // real double contrast at the same size, same route
        {
            double* rA = (double*)dA; double* rB = (double*)dB; double* rC = (double*)dCemu;
            std::vector<double> hRA(nn), hRB(nn), hRef(nn), hOut(nn);
            for (size_t i = 0; i < nn; ++i) { hRA[i] = hA[i].x; hRB[i] = hB[i].x; }
            ck(cudaMemcpy(rA, hRA.data(), nn * 8, cudaMemcpyHostToDevice), "copy rA");
            ck(cudaMemcpy(rB, hRB.data(), nn * 8, cudaMemcpyHostToDevice), "copy rB");
            double one = 1.0, zero = 0.0;
            cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT);
            cublasSetFixedPointEmulationMantissaBitCountPointer(h, nullptr);
            cublasStatus_t dr = cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &one, rA, M, rB, K,
                                            &zero, (double*)dCref, M);
            ck(cudaDeviceSynchronize(), "sync dgemm");
            ck(cudaMemcpy(hRef.data(), dCref, nn * 8, cudaMemcpyDeviceToHost), "copy rref");
            ck(cudaMemset(rC, 0, nn * 8), "memset rC");
            ck(cudaMemcpy(dm, &SENT, sizeof(int32_t), cudaMemcpyHostToDevice), "prime mant");
            cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
            cublasSetFixedPointEmulationMantissaBitCountPointer(h, dm);
            cublasStatus_t de = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &one,
                                             rA, CUDA_R_64F, M, rB, CUDA_R_64F, K, &zero,
                                             rC, CUDA_R_64F, M,
                                             (cublasComputeType_t)CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                                             CUBLAS_GEMM_DEFAULT);
            ck(cudaDeviceSynchronize(), "sync emu dgemmex");
            int32_t hv2 = -99999;
            ck(cudaMemcpy(&hv2, dm, sizeof(int32_t), cudaMemcpyDeviceToHost), "mant readback 2");
            ck(cudaMemcpy(hOut.data(), rC, nn * 8, cudaMemcpyDeviceToHost), "copy remu");
            double num = 0.0, den = 0.0, maxabs = 0.0;
            for (size_t i = 0; i < nn; ++i) {
                double d = hOut[i] - hRef[i];
                num += d * d; den += hRef[i] * hRef[i];
                if (fabs(d) > maxabs) maxabs = fabs(d);
            }
            printf("E|%-44s|dgemm_ref=%d|status=%d(%s)|mantissa_bits=%d|vs_dgemm_rel=%.3e|maxabs=%.3e\n",
                   "real emu via cublasGemmEx (eager)", (int)dr, (int)de, st_name(de), hv2,
                   den > 0 ? sqrt(num / den) : -1.0, maxabs);
        }

        cublasSetFixedPointEmulationMantissaBitCountPointer(h, nullptr);
        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT);
        cudaFree(dA); cudaFree(dB); cudaFree(dCref); cudaFree(dCemu); cudaFree(ws); cudaFree(dm);
    }

    // e3: complex double, cuBLASLt route, 2048^3 executed with mantissa readback
    {
        Shape s = {"sq2048", 2048, 2048, 2048, 1};
        size_t nn = (size_t)s.m * s.n;
        unsigned seed = 11u;
        auto rnd = [&]() { seed = seed * 1664525u + 1013904223u;
                           return (double)((int)(seed >> 8) % 2001 - 1000) / 1000.0; };
        std::vector<cuDoubleComplex> hA(nn), hB(nn);
        for (size_t i = 0; i < nn; ++i) { hA[i].x = rnd(); hA[i].y = rnd(); }
        for (size_t i = 0; i < nn; ++i) { hB[i].x = rnd(); hB[i].y = rnd(); }
        void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *ws = nullptr;
        ck(cudaMalloc(&dA, nn * 16), "malloc zA");
        ck(cudaMalloc(&dB, nn * 16), "malloc zB");
        ck(cudaMalloc(&dC, nn * 16), "malloc zC");
        ck(cudaMalloc(&dD, nn * 16), "malloc zD");
        size_t wss = 512ull << 20;
        ck(cudaMalloc(&ws, wss), "malloc ws");
        ck(cudaMemcpy(dA, hA.data(), nn * 16, cudaMemcpyHostToDevice), "copy zA");
        ck(cudaMemcpy(dB, hB.data(), nn * 16, cudaMemcpyHostToDevice), "copy zB");
        ck(cudaMemset(dC, 0, nn * 16), "memset zC");
        int32_t* dm = nullptr;
        ck(cudaMalloc(&dm, sizeof(int32_t)), "malloc mant");
        const int32_t SENT = -12345;
        cuDoubleComplex ca = {1.0, 0.0}, cb = {0.0, 0.0};
        std::vector<cuDoubleComplex> ref(nn), out(nn);

        ck(cudaMemset(dD, 0, nn * 16), "memset zD");
        RunRes r0 = lt_run(lt, CUBLAS_COMPUTE_64F, CUDA_C_64F, CUDA_C_64F, s, false, 0, -1, 0,
                           nullptr, dA, dB, dC, dD, ws, wss, &ca, &cb);
        ck(cudaMemcpy(ref.data(), dD, nn * 16, cudaMemcpyDeviceToHost), "copy zD native");
        printf("E|%-44s|heur=%d(%s)|n=%d|cap0=%d|ws0=%zu|run=%d(%s)|ms=%.3f\n",
               "complex native Lt 2048^3", (int)r0.heur_st, st_name(r0.heur_st), r0.n, r0.cap0,
               r0.ws0, (int)r0.run_st, st_name(r0.run_st), r0.ms);

        auto cplx_case = [&](const char* tag, int32_t ctrl, int32_t maxbits) {
            ck(cudaMemset(dD, 0, nn * 16), "memset zD");
            ck(cudaMemcpy(dm, &SENT, sizeof(int32_t), cudaMemcpyHostToDevice), "prime mant");
            RunRes r = lt_run(lt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT, CUDA_C_64F, CUDA_C_64F, s,
                              true, (int32_t)CUBLAS_EMULATION_STRATEGY_EAGER, ctrl, maxbits, dm,
                              dA, dB, dC, dD, ws, wss, &ca, &cb);
            ck(cudaMemcpy(out.data(), dD, nn * 16, cudaMemcpyDeviceToHost), "copy zD emu");
            double num = 0.0, den = 0.0, maxabs = 0.0;
            for (size_t i = 0; i < nn; ++i) {
                double dx = out[i].x - ref[i].x, dy = out[i].y - ref[i].y;
                double d2 = dx * dx + dy * dy;
                num += d2;
                den += ref[i].x * ref[i].x + ref[i].y * ref[i].y;
                if (sqrt(d2) > maxabs) maxabs = sqrt(d2);
            }
            printf("E|%-44s|heur=%d(%s)|n=%d|cap0=%d|ws0=%zu|run=%d(%s)|ms=%.3f|mantissa_bits=%d|"
                   "vs_native_rel=%.3e|maxabs=%.3e\n",
                   tag, (int)r.heur_st, st_name(r.heur_st), r.n, r.cap0, r.ws0,
                   (int)r.run_st, st_name(r.run_st), r.ms, r.mant,
                   den > 0 ? sqrt(num / den) : -1.0, maxabs);
        };
        cplx_case("complex emu Lt 2048^3, dynamic", (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC, 0);
        cplx_case("complex emu Lt 2048^3, fixed 40", (int32_t)CUDA_EMULATION_MANTISSA_CONTROL_FIXED, 40);

        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dD); cudaFree(ws); cudaFree(dm);
    }

    cublasLtDestroy(lt);
    cublasDestroy(h);
    printf("\nDONE\n");
    return 0;
}
