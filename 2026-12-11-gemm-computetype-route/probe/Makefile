NVCC  ?= /usr/local/cuda/bin/nvcc
ARCH  ?= sm_120
FLAGS := -O3 -std=c++17 -arch=$(ARCH) -lcublas -lcublasLt

all: probe

probe: probe.cu
	$(NVCC) $(FLAGS) $< -o $@

run: probe
	./probe | tee results.txt

clean:
	rm -f probe

.PHONY: all run clean
