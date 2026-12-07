/* Stub Accelerate libraries; build with -DSCENARIO=<new_only|legacy_only|both|ilp64>. */
#include <stdint.h>

int BLASGetThreading(void) { return 7; }
int BLASSetThreading(int t) { (void)t; return 0; }

#if SCENARIO == 1 || SCENARIO == 3
void dgesv$NEWLAPACK(int32_t *n, int32_t *nrhs, double *a, int32_t *lda, int32_t *ipiv, double *b, int32_t *ldb, int32_t *info) { (void)n; (void)nrhs; (void)a; (void)lda; (void)ipiv; (void)b; (void)ldb; *info = 42; }
void dgemm$NEWLAPACK(void) {}
void cblas_dgemm$NEWLAPACK(void) {}
#endif
#if SCENARIO == 2 || SCENARIO == 3
void dgesv_(void) {}
void dgemm_(void) {}
void cblas_dgemm(void) {}
#endif
#if SCENARIO == 4
void dgesv$NEWLAPACK$ILP64(int64_t *n, int64_t *nrhs, double *a, int64_t *lda, int64_t *ipiv, double *b, int64_t *ldb, int64_t *info) { (void)n; (void)nrhs; (void)a; (void)lda; (void)ipiv; (void)b; (void)ldb; *info = 43; }
void dgemm$NEWLAPACK$ILP64(void) {}
void cblas_dgemm$NEWLAPACK$ILP64(void) {}
void dgesv_(void) {}
void dgemm_(void) {}
void cblas_dgemm(void) {}
#endif
