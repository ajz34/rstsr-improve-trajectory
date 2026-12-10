// Round-2 experiment: does cusolverDnXgesvd return before its host workspace may be reused?
// Reference run (no poison) vs poisoned-host-workspace run; deterministic baseline run between.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#define CK(x) do { auto _s = (x); if (_s != 0) { printf("FAIL %s: %d (%s:%d)\n", #x, (int)_s, __FILE__, __LINE__); exit(1); } } while (0)

int one(int64_t m, int64_t n, char jobu, char jobvt) {
    cusolverDnHandle_t h;
    cusolverDnParams_t p;
    CK(cusolverDnCreate(&h));
    CK(cusolverDnCreateParams(&p));
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    CK(cusolverDnSetStream(h, stream));

    std::vector<double> A(m * n);
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j)
            A[i * n + j] = std::sin(0.1 * i + 0.07 * j) + 0.01 * ((i * 7 + j * 3) % 11);

    double *dA, *dS, *dU, *dVT;
    CK(cudaMalloc(&dA, sizeof(double) * m * n));
    CK(cudaMalloc(&dS, sizeof(double) * n));
    CK(cudaMalloc(&dU, sizeof(double) * m * n)); // jobu='S': m x n
    CK(cudaMalloc(&dVT, sizeof(double) * n * n));
    int *dinfo;
    CK(cudaMalloc(&dinfo, sizeof(int)));

    size_t dev_bytes = 0, host_bytes = 0;
    CK(cusolverDnXgesvd_bufferSize(h, p, 'S', 'S', m, n, CUDA_R_64F, dA, m, CUDA_R_64F, dS, CUDA_R_64F, dU, m,
                                    CUDA_R_64F, dVT, (jobvt == 'A' ? n : n), CUDA_R_64F, &dev_bytes, &host_bytes));
    printf("[%ldx%ld %c%c] workspace: device %zu bytes, host %zu bytes\n", (long)m, (long)n, jobu, jobvt, dev_bytes, host_bytes);

    void *dws = nullptr, *hws = nullptr;
    CK(cudaMalloc(&dws, dev_bytes ? dev_bytes : 1));
    CK(cudaHostAlloc(&hws, host_bytes ? host_bytes : 1, cudaHostAllocDefault));

    std::vector<double> S(n), U(m * n), VT(n * n);
    std::vector<double> S_ref(n), U_ref(m * n), VT_ref(n * n);
    std::vector<double> S_ref2(n), U_ref2(m * n), VT_ref2(n * n);

    auto run = [&](bool poison_host_ws, std::vector<double> &S_out, std::vector<double> &U_out,
                   std::vector<double> &VT_out, int *query_status) {
        CK(cudaMemcpyAsync(dA, A.data(), sizeof(double) * m * n, cudaMemcpyHostToDevice, stream));
        CK(cudaStreamSynchronize(stream));
        int info = -1;
        CK(cusolverDnXgesvd(h, p, jobu, jobvt, m, n, CUDA_R_64F, dA, m, CUDA_R_64F, dS, CUDA_R_64F, dU, m, CUDA_R_64F,
                            dVT, n, CUDA_R_64F, dws, dev_bytes, hws, host_bytes, &info));
        if (query_status) {
            cudaError_t q = cudaStreamQuery(stream);
            *query_status = (q == cudaSuccess) ? 0 : (q == cudaErrorNotReady ? 1 : 2);
        }
        if (poison_host_ws && host_bytes > 0) std::memset(hws, 0xFF, host_bytes);
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(&info, dinfo, sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(S_out.data(), dS, sizeof(double) * n, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(U_out.data(), dU, sizeof(double) * m * n, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(VT_out.data(), dVT, sizeof(double) * n * n, cudaMemcpyDeviceToHost));
        printf("run: info=%d query_status=%s\n", info,
               query_status ? (*query_status == 0 ? "ready(=host may have blocked)" : *query_status == 1 ? "NOT-READY(=async)" : "error") : "n/a");
    };

    int q1 = -1, q2 = -1, q3 = -1;
    run(false, S_ref, U_ref, VT_ref, &q1);
    run(false, S_ref2, U_ref2, VT_ref2, &q2); // determinism baseline
    bool det = S_ref == S_ref2 && U_ref == U_ref2 && VT_ref == VT_ref2;
    printf("determinism baseline equal: %s\n", det ? "yes" : "NO");
    run(true, S, U, VT, &q3); // poison the host workspace immediately after the call returns
    bool same = S_ref == S && U_ref == U && VT_ref == VT;
    printf("poisoned-host-workspace run identical to reference: %s\n", same ? "yes" : "NO (host workspace used after return?)");

    cudaFree(dws); cudaFreeHost(hws);
    cudaFree(dA); cudaFree(dS); cudaFree(dU); cudaFree(dVT); cudaFree(dinfo);
    cusolverDnDestroyParams(p);
    cusolverDnDestroy(h);
    cudaStreamDestroy(stream);
    return same ? 0 : 1;
}

int main() {
    int rc = 0;
    rc |= one(300, 200, 'S', 'S');
    rc |= one(200, 50, 'S', 'S');
    rc |= one(1000, 800, 'S', 'S');
    rc |= one(120, 120, 'A', 'A');
    printf("all shapes: %s\n", rc == 0 ? "no host-workspace effect after return" : "HOST WORKSPACE USED AFTER RETURN");
    return rc;
}
