# API function differences: DTK 26.10 vs ROCm 7.2.4

Extracted from the raw bindgen output of each toolkit (`pub fn` items, filtered by the module API prefix). `only DTK` = declared by DTK headers and not by ROCm 7.2.4; `only ROCm` = the reverse. ABI-equivalent parameter-name differences are not listed. Declaration does not imply export: the three `rocblas_*_gemm_kernel_name` entries below are declared by DTK's rocBLAS header but are not exported by the DTK library (see ../REPORT.md). The ROCm side is 7.2.4; official 7.2.3 bindings are byte-identical, so the same counts apply to 7.2.3 (see rocm-7.2.3-vs-7.2.4.md).

| module | only DTK | only ROCm |
| --- | ---: | ---: |
| hip | 183 | 4 |
| hiprtc | 1 | 0 |
| hipblas | 60 | 0 |
| hipblaslt | 12 | 0 |
| hipfft | 7 | 0 |
| hiprand | 0 | 0 |
| hipsolver | 274 | 0 |
| hipsparse | 17 | 0 |
| rocblas | 37 | 0 |
| rocsolver | 14 | 0 |
| miopen | 18 | 12 |
| rccl | 0 | 0 |
| roctx | 0 | 0 |

## hip

- only DTK (183): `hipArrayGetMemoryRequirements`, `hipBindSurfaceToArray`, `hipChooseDevice`, `hipChooseDevice_v2`, `hipCtxAttach`, `hipCtxDetach`, `hipCtxFromGreenCtx`, `hipCtxGetDevResource`, `hipCtxGetExecAffinity`, `hipCtxGetId`, `hipCtxRecordEvent`, `hipCtxSetFlags`, `hipCtxWaitEvent`, `hipDevResourceGenerateDesc`, `hipDevSmResourceSplitByCount`, `hipDeviceGetAttribute_v2`, `hipDeviceGetDevResource`, `hipDeviceGetProperties`, `hipDeviceRegisterAsyncNotification`, `hipDeviceUnregisterAsyncNotification`, `hipDrvDeviceGetTexture1DLinearMaxWidth`, `hipDrvFuncGetName`, `hipDrvFuncGetParamInfo`, `hipDrvFuncSetAttribute`, `hipDrvGraphAddMemcpyNode_v2`, `hipDrvGraphExecMemcpyNodeSetParams_v2`, `hipDrvGraphMemcpyNodeGetParams_v2`, `hipDrvGraphMemcpyNodeSetParams_v2`, `hipDrvLaunchKernelEx_spt`, `hipDrvMemcpy`, `hipDrvMemcpy2DUnaligned_spt`, `hipDrvMemcpy3DAsync_spt`, `hipDrvMemcpy3DAsync_v2`, `hipDrvMemcpy3DAsync_v2_spt`, `hipDrvMemcpy3DPeer`, `hipDrvMemcpy3DPeerAsync`, `hipDrvMemcpy3DPeerAsync_spt`, `hipDrvMemcpy3DPeer_spt`, `hipDrvMemcpy3D_spt`, `hipDrvMemcpy3D_v2`, `hipDrvMemcpy3D_v2_spt`, `hipDrvMemcpyAsync`, `hipDrvMemcpyAsync_spt`, `hipDrvMemcpy_spt`, `hipEventRecordWithFlags_spt`, `hipExtGetNearstCPU`, `hipExtHostMalloc`, `hipFreeAsync_spt`, `hipFuncGetModule`, `hipFuncGetName`, `hipFuncGetParamInfo`, `hipFuncIsLoaded`, `hipFuncLoad`, `hipFuncSetBlockShape`, `hipFuncSetSharedSize`, `hipGLGetDevices`, `hipGetDeviceProperties`, `hipGetDeviceProperties_v2`, `hipGetGalaxyVersion`, `hipGetKernel`, `hipGetLastError_v2`, `hipGetSurfaceObjectResourceDesc`, `hipGetSurfaceReference`, `hipGraphAddKernelNode_v2`, `hipGraphConditionalHandleCreate`, `hipGraphExecKernelNodeSetParams_v2`, `hipGraphExecUpdate_v2`, `hipGraphInstantiateWithParams_spt`, `hipGraphKernelNodeGetParams_v2`, `hipGraphKernelNodeSetParams_v2`, `hipGraphUpload_spt`, `hipGraphicsGLRegisterBuffer`, `hipGraphicsGLRegisterImage`, `hipGraphicsMapResources_spt`, `hipGraphicsUnmapResources_spt`, `hipGreenCtxCreate`, `hipGreenCtxDestroy`, `hipGreenCtxGetDevResource`, `hipGreenCtxRecordEvent`, `hipGreenCtxStreamCreate`, `hipGreenCtxWaitEvent`, `hipInitDevice`, `hipKernelGetAttribute`, `hipKernelGetFunction`, `hipKernelGetParamInfo`, `hipKernelSetAttribute`, `hipLaunch`, `hipLaunchGrid`, `hipLaunchGridAsync`, `hipLaunchKernelEx`, `hipLaunchKernelExC_spt`, `hipLaunchKernelEx_spt`, `hipLibraryGetGlobal`, `hipLibraryGetManaged`, `hipLibraryGetModule`, `hipMallocAsync_spt`, `hipMallocFromPoolAsync_spt`, `hipMemMapArrayAsync_spt`, `hipMemPrefetchAsync_spt`, `hipMemPrefetchAsync_v2_spt`, `hipMemcpy2DArrayToArray_spt`, `hipMemcpy3DPeerAsync_spt`, `hipMemcpy3DPeer_spt`, `hipMemcpyArrayToArray`, `hipMemcpyArrayToArray_spt`, `hipMemcpyAtoA_spt`, `hipMemcpyAtoD_spt`, `hipMemcpyAtoHAsync_spt`, `hipMemcpyAtoH_spt`, `hipMemcpyDtoA_spt`, `hipMemcpyDtoDAsync_spt`, `hipMemcpyDtoD_spt`, `hipMemcpyDtoHAsync_spt`, `hipMemcpyDtoH_spt`, `hipMemcpyFromArrayAsync`, `hipMemcpyFromArrayAsync_spt`, `hipMemcpyHtoAAsync_spt`, `hipMemcpyHtoA_spt`, `hipMemcpyHtoDAsync_spt`, `hipMemcpyHtoD_spt`, `hipMemcpyParam2DAsync_spt`, `hipMemcpyParam2D_spt`, `hipMemcpyPeerAsync_spt`, `hipMemcpyPeerCtx`, `hipMemcpyPeerCtxAsync`, `hipMemcpyPeerCtxAsync_spt`, `hipMemcpyPeerCtx_spt`, `hipMemcpyPeer_spt`, `hipMemcpyToArrayAsync`, `hipMemcpyToArrayAsync_spt`, `hipMemcpyToArray_spt`, `hipMemsetD16Async_spt`, `hipMemsetD16_spt`, `hipMemsetD2D16Async_spt`, `hipMemsetD2D16_spt`, `hipMemsetD2D32Async_spt`, `hipMemsetD2D32_spt`, `hipMemsetD2D8Async_spt`, `hipMemsetD2D8_spt`, `hipMemsetD32Async_spt`, `hipMemsetD32_spt`, `hipMemsetD8Async_spt`, `hipMemsetD8_spt`, `hipMipmappedArrayGetMemoryRequirements`, `hipModuleEnumerateFunctions`, `hipModuleGetLoadingMode`, `hipModuleGetSurfRef`, `hipModuleLaunchKernel_spt`, `hipParamSetSize`, `hipParamSetTexRef`, `hipParamSetf`, `hipParamSeti`, `hipParamSetv`, `hipPeekAtLastError_v2`, `hipSignalExternalSemaphoresAsync_spt`, `hipStreamAttachMemAsync_spt`, `hipStreamBatchMemOp_spt`, `hipStreamBeginCaptureToGraph_spt`, `hipStreamCopyAttributes_spt`, `hipStreamGetAttribute_spt`, `hipStreamGetCtx`, `hipStreamGetCtx_spt`, `hipStreamGetCtx_v2`, `hipStreamGetCtx_v2_spt`, `hipStreamGetGreenCtx`, `hipStreamGetId_spt`, `hipStreamSetAttribute_spt`, `hipStreamUpdateCaptureDependencies_spt`, `hipStreamWaitValue32_spt`, `hipStreamWaitValue64_spt`, `hipStreamWriteValue32_spt`, `hipStreamWriteValue64_spt`, `hipSurfObjectCreate`, `hipSurfObjectDestroy`, `hipSurfObjectGetResourceDesc`, `hipSurfRefGetArray`, `hipSurfRefSetArray`, `hipTexRefCreate`, `hipTexRefDestroy`, `hipTexRefGetMipmappedArray`, `hipThreadGetLimit`, `hipThreadSetLimit`, `hipWaitExternalSemaphoresAsync_spt`

- only ROCm 7.2.4 (4): `hipChooseDeviceR0600`, `hipGetDevicePropertiesR0600`, `hipOccupancyAvailableDynamicSMemPerBlock`, `hipTexRefGetMipMappedArray`

## hiprtc

- only DTK (1): `hiprtcCreateProgram_internal`

- only ROCm 7.2.4 (0): (none)

## hipblas

- only DTK (60): `hipblasCgemm3m`, `hipblasCgemm3mStridedBatched`, `hipblasCgemm3mStridedBatched_64`, `hipblasCgemm3m_64`, `hipblasCgemmEx`, `hipblasCgemmEx_64`, `hipblasCherk3mEx`, `hipblasCherk3mEx_64`, `hipblasCherkEx`, `hipblasCherkEx_64`, `hipblasCmatinvBatched`, `hipblasCsyrk3mEx`, `hipblasCsyrk3mEx_64`, `hipblasCsyrkEx`, `hipblasCsyrkEx_64`, `hipblasCtpttr`, `hipblasCtrttp`, `hipblasDgemmGroupedBatched`, `hipblasDgemmGroupedBatched_64`, `hipblasDmatinvBatched`, `hipblasDtpttr`, `hipblasDtrttp`, `hipblasGemmGroupedBatchedEx`, `hipblasGemmGroupedBatchedEx_64`, `hipblasGetMatrixAsync_64`, `hipblasGetMatrix_64`, `hipblasGetVectorAsync_64`, `hipblasGetVector_64`, `hipblasHSHgemvBatched`, `hipblasHSHgemvBatched_64`, `hipblasHSHgemvStridedBatched`, `hipblasHSHgemvStridedBatched_64`, `hipblasHSSgemvBatched`, `hipblasHSSgemvBatched_64`, `hipblasHSSgemvStridedBatched`, `hipblasHSSgemvStridedBatched_64`, `hipblasSetMatrixAsync_64`, `hipblasSetMatrix_64`, `hipblasSetVectorAsync_64`, `hipblasSetVector_64`, `hipblasSgemmEx`, `hipblasSgemmEx_64`, `hipblasSgemmGroupedBatched`, `hipblasSgemmGroupedBatched_64`, `hipblasSmatinvBatched`, `hipblasStpttr`, `hipblasStrttp`, `hipblasTSSgemvBatched`, `hipblasTSSgemvBatched_64`, `hipblasTSSgemvStridedBatched`, `hipblasTSSgemvStridedBatched_64`, `hipblasTSTgemvBatched`, `hipblasTSTgemvBatched_64`, `hipblasTSTgemvStridedBatched`, `hipblasTSTgemvStridedBatched_64`, `hipblasZgemm3m`, `hipblasZgemm3m_64`, `hipblasZmatinvBatched`, `hipblasZtpttr`, `hipblasZtrttp`

- only ROCm 7.2.4 (0): (none)

## hipblaslt

- only DTK (12): `hipblasLtGemmExQ`, `hipblasLtMatmulAlgoCapGetAttribute`, `hipblasLtMatmulAlgoCheck`, `hipblasLtMatmulAlgoConfigGetAttribute`, `hipblasLtMatmulAlgoConfigSetAttribute`, `hipblasLtMatmulAlgoGetIds`, `hipblasLtMatmulAlgoInit`, `hipblasLtMatmulDescInit`, `hipblasLtMatmulPreferenceInit`, `hipblasLtMatrixLayoutInit`, `hipblasLtMatrixTransformDescInit`, `hipblasLtStridedBatchedGemmExQ`

- only ROCm 7.2.4 (0): (none)

## hipfft

- only DTK (7): `hipfftGetPlanPropertyInt64`, `hipfftResetPlanProperty`, `hipfftSetPlanPropertyInt64`, `hipfftXtQueryPlan`, `hipfftXtSetJITCallback`, `hipfftXtSetWorkArea`, `hipfftXtSetWorkAreaPolicy`

- only ROCm 7.2.4 (0): (none)

## hiprand

- only DTK (0): (none)

- only ROCm 7.2.4 (0): (none)

## hipsolver

- only DTK (274): `hipsolverCEgels`, `hipsolverCEgels_bufferSize`, `hipsolverCEgesv`, `hipsolverCEgesv_bufferSize`, `hipsolverCKgels`, `hipsolverCKgels_bufferSize`, `hipsolverCKgesv`, `hipsolverCKgesv_bufferSize`, `hipsolverCYgels`, `hipsolverCYgels_bufferSize`, `hipsolverCYgesv`, `hipsolverCYgesv_bufferSize`, `hipsolverDBgels`, `hipsolverDBgels_bufferSize`, `hipsolverDBgesv`, `hipsolverDBgesv_bufferSize`, `hipsolverDHgels`, `hipsolverDHgels_bufferSize`, `hipsolverDHgesv`, `hipsolverDHgesv_bufferSize`, `hipsolverDSgels`, `hipsolverDSgels_bufferSize`, `hipsolverDSgesv`, `hipsolverDSgesv_bufferSize`, `hipsolverDXgels`, `hipsolverDXgels_bufferSize`, `hipsolverDXgesv`, `hipsolverDXgesv_bufferSize`, `hipsolverDnCEgels`, `hipsolverDnCEgels_bufferSize`, `hipsolverDnCEgesv`, `hipsolverDnCEgesv_bufferSize`, `hipsolverDnCKgels`, `hipsolverDnCKgels_bufferSize`, `hipsolverDnCKgesv`, `hipsolverDnCKgesv_bufferSize`, `hipsolverDnCYgels`, `hipsolverDnCYgels_bufferSize`, `hipsolverDnCYgesv`, `hipsolverDnCYgesv_bufferSize`, `hipsolverDnDBgels`, `hipsolverDnDBgels_bufferSize`, `hipsolverDnDBgesv`, `hipsolverDnDBgesv_bufferSize`, `hipsolverDnDHgels`, `hipsolverDnDHgels_bufferSize`, `hipsolverDnDHgesv`, `hipsolverDnDHgesv_bufferSize`, `hipsolverDnDSgels`, `hipsolverDnDSgels_bufferSize`, `hipsolverDnDSgesv`, `hipsolverDnDSgesv_bufferSize`, `hipsolverDnDXgels`, `hipsolverDnDXgels_bufferSize`, `hipsolverDnDXgesv`, `hipsolverDnDXgesv_bufferSize`, `hipsolverDnIRSInfosCreate`, `hipsolverDnIRSInfosDestroy`, `hipsolverDnIRSInfosGetMaxIters`, `hipsolverDnIRSInfosGetNiters`, `hipsolverDnIRSInfosGetOuterNiters`, `hipsolverDnIRSInfosGetResidualHistory`, `hipsolverDnIRSInfosRequestResidual`, `hipsolverDnIRSParamsCreate`, `hipsolverDnIRSParamsDestroy`, `hipsolverDnIRSParamsDisableFallback`, `hipsolverDnIRSParamsEnableFallback`, `hipsolverDnIRSParamsGetMaxIters`, `hipsolverDnIRSParamsSetMaxIters`, `hipsolverDnIRSParamsSetMaxItersInner`, `hipsolverDnIRSParamsSetRefinementSolver`, `hipsolverDnIRSParamsSetSolverLowestPrecision`, `hipsolverDnIRSParamsSetSolverMainPrecision`, `hipsolverDnIRSParamsSetSolverPrecisions`, `hipsolverDnIRSParamsSetTol`, `hipsolverDnIRSParamsSetTolInner`, `hipsolverDnIRSXgels`, `hipsolverDnIRSXgels_bufferSize`, `hipsolverDnIRSXgesv`, `hipsolverDnIRSXgesv_bufferSize`, `hipsolverDnSBgels`, `hipsolverDnSBgels_bufferSize`, `hipsolverDnSBgesv`, `hipsolverDnSBgesv_bufferSize`, `hipsolverDnSHgels`, `hipsolverDnSHgels_bufferSize`, `hipsolverDnSHgesv`, `hipsolverDnSHgesv_bufferSize`, `hipsolverDnSXgels`, `hipsolverDnSXgels_bufferSize`, `hipsolverDnSXgesv`, `hipsolverDnSXgesv_bufferSize`, `hipsolverDnXgeev`, `hipsolverDnXgeev_bufferSize`, `hipsolverDnXgesvd`, `hipsolverDnXgesvd_bufferSize`, `hipsolverDnXgesvdp`, `hipsolverDnXgesvdp_bufferSize`, `hipsolverDnXgesvdr`, `hipsolverDnXgesvdr_bufferSize`, `hipsolverDnXlarft`, `hipsolverDnXlarft_bufferSize`, `hipsolverDnXsyevBatched`, `hipsolverDnXsyevBatched_bufferSize`, `hipsolverDnXsyevd`, `hipsolverDnXsyevd_bufferSize`, `hipsolverDnXsyevdx`, `hipsolverDnXsyevdx_bufferSize`, `hipsolverDnXsytrs`, `hipsolverDnXsytrs_bufferSize`, `hipsolverDnXtrtri`, `hipsolverDnXtrtri_bufferSize`, `hipsolverDnZCgels`, `hipsolverDnZCgels_bufferSize`, `hipsolverDnZCgesv`, `hipsolverDnZCgesv_bufferSize`, `hipsolverDnZEgels`, `hipsolverDnZEgels_bufferSize`, `hipsolverDnZEgesv`, `hipsolverDnZEgesv_bufferSize`, `hipsolverDnZKgels`, `hipsolverDnZKgels_bufferSize`, `hipsolverDnZKgesv`, `hipsolverDnZKgesv_bufferSize`, `hipsolverDnZYgels`, `hipsolverDnZYgels_bufferSize`, `hipsolverDnZYgesv`, `hipsolverDnZYgesv_bufferSize`, `hipsolverIRSInfosCreate`, `hipsolverIRSInfosDestroy`, `hipsolverIRSInfosGetMaxIters`, `hipsolverIRSInfosGetNiters`, `hipsolverIRSInfosGetOuterNiters`, `hipsolverIRSInfosGetResidualHistory`, `hipsolverIRSInfosRequestResidual`, `hipsolverIRSParamsCreate`, `hipsolverIRSParamsDestroy`, `hipsolverIRSParamsDisableFallback`, `hipsolverIRSParamsEnableFallback`, `hipsolverIRSParamsGetMaxIters`, `hipsolverIRSParamsSetMaxIters`, `hipsolverIRSParamsSetMaxItersInner`, `hipsolverIRSParamsSetRefinementSolver`, `hipsolverIRSParamsSetSolverLowestPrecision`, `hipsolverIRSParamsSetSolverMainPrecision`, `hipsolverIRSParamsSetSolverPrecisions`, `hipsolverIRSParamsSetTol`, `hipsolverIRSParamsSetTolInner`, `hipsolverIRSXgels`, `hipsolverIRSXgels_bufferSize`, `hipsolverIRSXgesv`, `hipsolverIRSXgesv_bufferSize`, `hipsolverMgCreate`, `hipsolverMgCreateDeviceGrid`, `hipsolverMgCreateMatrixDesc`, `hipsolverMgDestroy`, `hipsolverMgDestroyGrid`, `hipsolverMgDestroyMatrixDesc`, `hipsolverMgDeviceSelect`, `hipsolverMgGetrf`, `hipsolverMgGetrf_bufferSize`, `hipsolverMgGetrs`, `hipsolverMgGetrs_bufferSize`, `hipsolverMgPotrf`, `hipsolverMgPotrf_bufferSize`, `hipsolverMgPotri`, `hipsolverMgPotri_bufferSize`, `hipsolverMgPotrs`, `hipsolverMgPotrs_bufferSize`, `hipsolverMgSyevd`, `hipsolverMgSyevd_bufferSize`, `hipsolverRfGetAlgs`, `hipsolverSBgels`, `hipsolverSBgels_bufferSize`, `hipsolverSBgesv`, `hipsolverSBgesv_bufferSize`, `hipsolverSHgels`, `hipsolverSHgels_bufferSize`, `hipsolverSHgesv`, `hipsolverSHgesv_bufferSize`, `hipsolverSXgels`, `hipsolverSXgels_bufferSize`, `hipsolverSXgesv`, `hipsolverSXgesv_bufferSize`, `hipsolverSpCcsreigsHost`, `hipsolverSpCcsreigvsi`, `hipsolverSpCcsreigvsiHost`, `hipsolverSpCcsrlsqvqrHost`, `hipsolverSpCcsrlsvchol`, `hipsolverSpCcsrlsvcholHost`, `hipsolverSpCcsrlsvluHost`, `hipsolverSpCcsrlsvqrHost`, `hipsolverSpCcsrqrBufferInfoBatched`, `hipsolverSpCcsrqrsvBatched`, `hipsolverSpCcsrzfdHost`, `hipsolverSpCreateCsrInfo`, `hipsolverSpDcsreigsHost`, `hipsolverSpDcsreigvsi`, `hipsolverSpDcsreigvsiHost`, `hipsolverSpDcsrlsqvqrHost`, `hipsolverSpDcsrlsvluHost`, `hipsolverSpDcsrlsvqrHost`, `hipsolverSpDcsrqrBufferInfoBatched`, `hipsolverSpDcsrqrsvBatched`, `hipsolverSpDcsrzfdHost`, `hipsolverSpDestroyCsrInfo`, `hipsolverSpGetStream`, `hipsolverSpScsreigsHost`, `hipsolverSpScsreigvsi`, `hipsolverSpScsreigvsiHost`, `hipsolverSpScsrlsqvqrHost`, `hipsolverSpScsrlsvluHost`, `hipsolverSpScsrlsvqrHost`, `hipsolverSpScsrqrBufferInfoBatched`, `hipsolverSpScsrqrsvBatched`, `hipsolverSpScsrzfdHost`, `hipsolverSpXcsrmetisndHost`, `hipsolverSpXcsrpermHost`, `hipsolverSpXcsrperm_bufferSizeHost`, `hipsolverSpXcsrqrAnalysisBatched`, `hipsolverSpXcsrsymamdHost`, `hipsolverSpXcsrsymmdqHost`, `hipsolverSpXcsrsymrcmHost`, `hipsolverSpZcsreigsHost`, `hipsolverSpZcsreigvsi`, `hipsolverSpZcsreigvsiHost`, `hipsolverSpZcsrlsqvqrHost`, `hipsolverSpZcsrlsvchol`, `hipsolverSpZcsrlsvcholHost`, `hipsolverSpZcsrlsvluHost`, `hipsolverSpZcsrlsvqrHost`, `hipsolverSpZcsrqrBufferInfoBatched`, `hipsolverSpZcsrqrsvBatched`, `hipsolverSpZcsrzfdHost`, `hipsolverXgeev`, `hipsolverXgeev_bufferSize`, `hipsolverXgesvd`, `hipsolverXgesvd_bufferSize`, `hipsolverXgesvdp`, `hipsolverXgesvdp_bufferSize`, `hipsolverXgesvdr`, `hipsolverXgesvdr_bufferSize`, `hipsolverXlarft`, `hipsolverXlarft_bufferSize`, `hipsolverXpotrf`, `hipsolverXpotrf_bufferSize`, `hipsolverXpotrs`, `hipsolverXpotrs_bufferSize`, `hipsolverXsyevBatched`, `hipsolverXsyevBatched_bufferSize`, `hipsolverXsyevd`, `hipsolverXsyevd_bufferSize`, `hipsolverXsyevdx`, `hipsolverXsyevdx_bufferSize`, `hipsolverXsytrs`, `hipsolverXsytrs_bufferSize`, `hipsolverXtrtri`, `hipsolverXtrtri_bufferSize`, `hipsolverZCgels`, `hipsolverZCgels_bufferSize`, `hipsolverZCgesv`, `hipsolverZCgesv_bufferSize`, `hipsolverZEgels`, `hipsolverZEgels_bufferSize`, `hipsolverZEgesv`, `hipsolverZEgesv_bufferSize`, `hipsolverZKgels`, `hipsolverZKgels_bufferSize`, `hipsolverZKgesv`, `hipsolverZKgesv_bufferSize`, `hipsolverZYgels`, `hipsolverZYgels_bufferSize`, `hipsolverZYgesv`, `hipsolverZYgesv_bufferSize`

- only ROCm 7.2.4 (0): (none)

## hipsparse

- only DTK (17): `hipsparseBsrSetStridedBatch`, `hipsparseConstrainedGeMM`, `hipsparseConstrainedGeMM_bufferSize`, `hipsparseCreateBsr`, `hipsparseCreateConstBsr`, `hipsparseCreateConstSlicedEll`, `hipsparseCreateSlicedEll`, `hipsparseCsrmvEx`, `hipsparseCsrmvEx_bufferSize`, `hipsparseGetProperty`, `hipsparseSpGEMM_estimateMemory`, `hipsparseSpGEMM_getNumProducts`, `hipsparseSpMMOp`, `hipsparseSpMMOp_createPlan`, `hipsparseSpMMOp_destroyPlan`, `hipsparseSpSM_updateMatrix`, `hipsparseSpSV_updateMatrix`

- only ROCm 7.2.4 (0): (none)

## rocblas

- only DTK (37): `rocblas_cgemm_3m`, `rocblas_cgemm_3m_64`, `rocblas_cgemm_3m_strided_batched`, `rocblas_cgemm_3m_strided_batched_64`, `rocblas_cgemm_ex`, `rocblas_cgemm_ex_64`, `rocblas_cherk_3m_ex`, `rocblas_cherk_3m_ex_64`, `rocblas_cherk_ex`, `rocblas_cherk_ex_64`, `rocblas_csyrk_3m_ex`, `rocblas_csyrk_3m_ex_64`, `rocblas_csyrk_ex`, `rocblas_csyrk_ex_64`, `rocblas_ctpttr`, `rocblas_ctrttp`, `rocblas_dgemm_kernel_name`, `rocblas_dtpttr`, `rocblas_dtrttp`, `rocblas_gemm_batched_ex3`, `rocblas_gemm_batched_ex_get_solutions`, `rocblas_gemm_batched_ex_get_solutions_by_type`, `rocblas_gemm_ex3`, `rocblas_gemm_ex_get_solutions`, `rocblas_gemm_ex_get_solutions_by_type`, `rocblas_gemm_strided_batched_ex3`, `rocblas_gemm_strided_batched_ex_get_solutions`, `rocblas_hgemm_kernel_name`, `rocblas_sgemm_ex`, `rocblas_sgemm_ex_64`, `rocblas_sgemm_kernel_name`, `rocblas_stpttr`, `rocblas_strttp`, `rocblas_zgemm_3m`, `rocblas_zgemm_3m_64`, `rocblas_ztpttr`, `rocblas_ztrttp`

- only ROCm 7.2.4 (0): (none)

## rocsolver

- only DTK (14): `rocsolver_cgeev`, `rocsolver_csrperm_host`, `rocsolver_csrsymamd_host`, `rocsolver_csrsymrcm_host`, `rocsolver_csytrs`, `rocsolver_dgeev`, `rocsolver_dsytrs`, `rocsolver_dz_geev`, `rocsolver_get_rfinfo_zero_pivot`, `rocsolver_sc_geev`, `rocsolver_sgeev`, `rocsolver_ssytrs`, `rocsolver_zgeev`, `rocsolver_zsytrs`

- only ROCm 7.2.4 (0): (none)

## miopen

- only DTK (18): `miopenConcatConvolutionForward`, `miopenConcatConvolutionForwardGetWorkSpaceSize`, `miopenConvBiasActivForwardGetWorkSpaceSize`, `miopenConvDepthToSpaceForwardGetWorkSpaceSize`, `miopenConvolutionBiasActivationForwardV2`, `miopenConvolutionDepthToSpaceForward`, `miopenDeformAttBackward`, `miopenDeformAttBackwardGetWorkSpaceSize`, `miopenDeformAttForward`, `miopenDestroyMhaDescriptor`, `miopenGetMoeScatterDynamicQuantForwardWorkspaceSize`, `miopenGetRNNCalculationStyle`, `miopenGetRNNProjectionLayers`, `miopenMoeScatterDynamicQuantForward`, `miopenSetRNNCalculationStyle`, `miopenSetRNNProjectionLayers`, `miopenSetTensorDescriptorWithLayout`, `miopenZoomTensor`

- only ROCm 7.2.4 (12): `miopenBatchNormBackwardActivation`, `miopenBatchNormForwardInferenceActivation`, `miopenBatchNormForwardTrainingActivation`, `miopenBatchNormalizationBackward_V2`, `miopenBatchNormalizationForwardInference_V2`, `miopenBatchNormalizationForwardTraining_V2`, `miopenExecuteFusionPlan_v2`, `miopenGetConvolutionFindMode`, `miopenGetTuningPolicy`, `miopenSetConvolutionFindMode`, `miopenSetFindOptionAttachBinaries`, `miopenSetTuningPolicy`

## rccl

- only DTK (0): (none)

- only ROCm 7.2.4 (0): (none)

## roctx

- only DTK (0): (none)

- only ROCm 7.2.4 (0): (none)
