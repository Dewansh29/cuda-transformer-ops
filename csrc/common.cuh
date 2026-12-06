#pragma once

#include <cuda_runtime.h>
#include <torch/extension.h>

inline void check_cuda_launch() {
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA kernel launch failed: ", cudaGetErrorString(err));
}
