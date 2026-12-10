// Round-2 follow-up probe for R2-06: what the X (...) workspace query actually asks for,
// whether the host pointer may be NULL when the host size is 0, and what the per-call
// pinned allocation costs. Build/run (CUDA 13.4 toolkit, libcusolver 12.3.4.7):
//   nvcc -O2 -ccbin /usr/bin/g++ xws_host_size.cu -o xws_host_size -lcusolver -lcudart && ./xws_host_size
#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>
#include <cusolverDn.h>

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static void report(const char* tag, cusolverStatus_t s, size_t dev, size_t host) {
    printf("%-24s status=%d device=%9zu host=%8zu\n", tag, (int)s, dev, host);
}

int main() {
    cusolverDnHandle_t h;
    cusolverDnParams_t p;
    cusolverDnCreate(&h);
    cusolverDnCreateParams(&p);
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cusolverDnSetStream(h, stream);
    int* dinfo = nullptr;
    cudaMalloc(&dinfo, sizeof(int));

    // 1) Queried workspace sizes, correctly sequenced (never read the out-params in the same call).
    for (int n : {5, 300, 1000}) {
        char tag[64];
        double* a = nullptr;
        cudaMalloc(&a, sizeof(double) * n * n);
        double* w = nullptr;
        cudaMalloc(&w, sizeof(double) * n);
        double* tau = nullptr;
        cudaMalloc(&tau, sizeof(double) * n);
        size_t dev = 0, host = 0;

        dev = host = 0;
        cusolverStatus_t s = cusolverDnXpotrf_bufferSize(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, a, n, CUDA_R_64F, &dev, &host);
        snprintf(tag, sizeof tag, "Xpotrf n=%d", n);
        report(tag, s, dev, host);

        dev = host = 0;
        s = cusolverDnXgetrf_bufferSize(h, p, n, n, CUDA_R_64F, a, n, CUDA_R_64F, &dev, &host);
        snprintf(tag, sizeof tag, "Xgetrf n=%d", n);
        report(tag, s, dev, host);

        dev = host = 0;
        s = cusolverDnXsyevd_bufferSize(h, p, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, a, n, CUDA_R_64F, w, CUDA_R_64F, &dev, &host);
        snprintf(tag, sizeof tag, "Xsyevd n=%d", n);
        report(tag, s, dev, host);

        dev = host = 0;
        s = cusolverDnXgeqrf_bufferSize(h, p, n, n, CUDA_R_64F, a, n, CUDA_R_64F, tau, CUDA_R_64F, &dev, &host);
        snprintf(tag, sizeof tag, "Xgeqrf n=%d", n);
        report(tag, s, dev, host);

        cudaFree(a);
        cudaFree(w);
        cudaFree(tau);
    }
    // The indefinite factorization is declared in the 13.4 headers; the library exports it.
    for (int n : {5, 300}) {
        double* a = nullptr;
        cudaMalloc(&a, sizeof(double) * n * n);
        int64_t* ipiv = nullptr;
        cudaMalloc(&ipiv, sizeof(int64_t) * n);
        size_t dev = 0, host = 0;
        cusolverStatus_t s = cusolverDnXsytrf_bufferSize(h, p, CUBLAS_FILL_MODE_LOWER, n, CUDA_R_64F, a, n, ipiv, CUDA_R_64F, &dev, &host);
        char tag[64];
        snprintf(tag, sizeof tag, "Xsytrf n=%d", n);
        report(tag, s, dev, host);
        cudaFree(a);
        cudaFree(ipiv);
    }
    // SVD is the exception: its host workspace is real.
    for (int n : {5, 300}) {
        int m = n, nn = n / 2 < 2 ? 2 : n / 2;
        double *a, *sa, *u, *vt;
        cudaMalloc(&a, sizeof(double) * m * nn);
        cudaMalloc(&sa, sizeof(double) * nn);
        cudaMalloc(&u, sizeof(double) * m * nn);
        cudaMalloc(&vt, sizeof(double) * nn * nn);
        size_t dev = 0, host = 0;
        cusolverStatus_t s = cusolverDnXgesvd_bufferSize(h, p, 'S', 'S', m, nn, CUDA_R_64F, a, m, CUDA_R_64F, sa, CUDA_R_64F, u, m, CUDA_R_64F, vt, nn, CUDA_R_64F, &dev, &host);
        char tag[64];
        snprintf(tag, sizeof tag, "Xgesvd %dx%d SS", m, nn);
        report(tag, s, dev, host);
        cudaFree(a);
        cudaFree(sa);
        cudaFree(u);
        cudaFree(vt);
    }

    // 2) NULL host pointer with host size 0: every routine whose query returned host=0.
    //    The device workspace is the queried size, as the real call would pass it.
    printf("\nhost-NULL acceptance (device workspace at the queried size, host size 0):\n");
    int info = -99;
    {
        double host[25];
        for (int i = 0; i < 25; ++i) host[i] = (i % 6 == 0) ? 4.0 : 1.0;
        double* a = nullptr;
        cudaMalloc(&a, sizeof host);
        cudaMemcpy(a, host, sizeof host, cudaMemcpyHostToDevice);
        void* dws = nullptr;
        cudaMalloc(&dws, 160);
        cusolverStatus_t s = cusolverDnXpotrf(h, p, CUBLAS_FILL_MODE_LOWER, 5, CUDA_R_64F, a, 5, CUDA_R_64F, dws, 160, nullptr, 0, dinfo);
        cudaStreamSynchronize(stream);
        cudaMemcpy(&info, dinfo, sizeof info, cudaMemcpyDeviceToHost);
        printf("  Xpotrf n=5 host=NULL: status=%d info=%d\n", (int)s, info);
        cudaFree(a);
        cudaFree(dws);
    }
    {
        double host[25];
        for (int i = 0; i < 25; ++i) host[i] = (i % 6 == 0) ? 4.0 : 1.0;
        double* a = nullptr;
        cudaMalloc(&a, sizeof host);
        cudaMemcpy(a, host, sizeof host, cudaMemcpyHostToDevice);
        int64_t* ipiv = nullptr;
        cudaMalloc(&ipiv, sizeof(int64_t) * 5);
        void* dws = nullptr;
        cudaMalloc(&dws, 672);
        cusolverStatus_t s = cusolverDnXgetrf(h, p, 5, 5, CUDA_R_64F, a, 5, ipiv, CUDA_R_64F, dws, 672, nullptr, 0, dinfo);
        cudaStreamSynchronize(stream);
        cudaMemcpy(&info, dinfo, sizeof info, cudaMemcpyDeviceToHost);
        printf("  Xgetrf n=5 host=NULL: status=%d info=%d\n", (int)s, info);
        cudaFree(a);
        cudaFree(ipiv);
        cudaFree(dws);
    }
    {
        double host[25];
        for (int i = 0; i < 25; ++i) host[i] = (i % 6 == 0) ? 4.0 : 1.0;
        double* a = nullptr;
        cudaMalloc(&a, sizeof host);
        cudaMemcpy(a, host, sizeof host, cudaMemcpyHostToDevice);
        double* w = nullptr;
        cudaMalloc(&w, sizeof(double) * 5);
        void* dws = nullptr;
        cudaMalloc(&dws, 1200);
        cusolverStatus_t s = cusolverDnXsyevd(h, p, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, 5, CUDA_R_64F, a, 5, CUDA_R_64F, w, CUDA_R_64F, dws, 1200, nullptr, 0, dinfo);
        cudaStreamSynchronize(stream);
        cudaMemcpy(&info, dinfo, sizeof info, cudaMemcpyDeviceToHost);
        printf("  Xsyevd n=5 host=NULL: status=%d info=%d\n", (int)s, info);
        cudaFree(a);
        cudaFree(w);
        cudaFree(dws);
    }
    {
        double host[25];
        for (int i = 0; i < 25; ++i) host[i] = 1.0;
        double* a = nullptr;
        cudaMalloc(&a, sizeof host);
        cudaMemcpy(a, host, sizeof host, cudaMemcpyHostToDevice);
        double* tau = nullptr;
        cudaMalloc(&tau, sizeof(double) * 5);
        void* dws = nullptr;
        cudaMalloc(&dws, 31104);
        cusolverStatus_t s = cusolverDnXgeqrf(h, p, 5, 5, CUDA_R_64F, a, 5, CUDA_R_64F, tau, CUDA_R_64F, dws, 31104, nullptr, 0, dinfo);
        cudaStreamSynchronize(stream);
        cudaMemcpy(&info, dinfo, sizeof info, cudaMemcpyDeviceToHost);
        printf("  Xgeqrf n=5 host=NULL: status=%d info=%d\n", (int)s, info);
        cudaFree(a);
        cudaFree(tau);
        cudaFree(dws);
    }

    // 3) The per-call allocation costs: pinned (what XWorkspace::new_f pays) vs device.
    printf("\nper-allocation cost (host pin 8 B vs device 1 KiB):\n");
    for (int round = 0; round < 3; ++round) {
        auto t0 = std::chrono::steady_clock::now();
        void* pinned = nullptr;
        cudaHostAlloc(&pinned, 8, cudaHostAllocDefault);
        double t_pin = ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        void* dev = nullptr;
        cudaMalloc(&dev, 1024);
        double t_dev = ms_since(t0);
        cudaFree(dev);
        cudaFreeHost(pinned);
        printf("  round %d: cudaHostAlloc(8) %6.1f us, cudaMalloc(1 KiB) %5.1f us\n", round, t_pin * 1000.0, t_dev * 1000.0);
    }

    cudaFree(dinfo);
    cudaStreamDestroy(stream);
    cusolverDnDestroyParams(p);
    cusolverDnDestroy(h);
    return 0;
}
