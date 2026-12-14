NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_120
CUTENSOR_DIR ?= /home/a/Software/libcutensor-2.8.1-cuda13

FLAGS := -O3 -std=c++17 -arch=$(ARCH)

all: probe_trsm_syrk probe_cusolver probe_erratum_special probe_cutensor probe_followup probe_blas3_family

probe_trsm_syrk: probe_trsm_syrk.cu
	$(NVCC) $(FLAGS) $< -o $@ -lcublas -lcublasLt

probe_cusolver: probe_cusolver.cu
	$(NVCC) $(FLAGS) $< -o $@ -lcusolver -lcublas

probe_erratum_special: probe_erratum_special.cu
	$(NVCC) $(FLAGS) $< -o $@ -lcusolver -lcublas -lcublasLt

probe_cutensor: probe_cutensor.cu
	$(NVCC) $(FLAGS) -I$(CUTENSOR_DIR)/include $< -o $@ -L$(CUTENSOR_DIR)/lib -Xlinker -rpath,$(CUTENSOR_DIR)/lib -lcutensor

# Needs the cuTENSOR headers/libraries too (cuSOLVER + cuTENSOR parts).
probe_followup: probe_followup.cu
	$(NVCC) $(FLAGS) -I$(CUTENSOR_DIR)/include $< -o $@ -L$(CUTENSOR_DIR)/lib -Xlinker -rpath,$(CUTENSOR_DIR)/lib -lcutensor -lcusolver -lcublas

probe_blas3_family: probe_blas3_family.cu
	$(NVCC) $(FLAGS) $< -o $@ -lcublas

clean:
	rm -f probe_trsm_syrk probe_cusolver probe_erratum_special probe_cutensor probe_followup probe_blas3_family

.PHONY: all clean
