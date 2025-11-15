CC = gcc
CXX = g++
CXXFLAGS = -O3
CFLAGS = -O3 -lm
TARGETS = aco_seq aco_gpu acov2
NVFLAGS  := -std=c++14 -O3 -Xptxas="-v" -arch=sm_61

.PHONY: all
all: $(TARGETS)

.PHONY: clean
clean:
	rm -f $(TARGETS)

aco_seq: aco_seq.cc
	g++ $(CXXFLAGS) -o $@ $?

aco_gpu: aco_gpu.cu
	nvcc $(NVFLAGS) -o $@ $?

acov2: acov2.cu
	nvcc $(NVFLAGS) -o $@ $?