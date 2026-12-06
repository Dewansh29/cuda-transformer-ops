#include "common.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>

__global__ void vector_add_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ c,
                                  int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        c[idx] = a[idx] + b[idx];
    }
}

__global__ void relu_kernel(const float* __restrict__ inp,
                            float* __restrict__ out,
                            int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        out[idx] = fmaxf(0.0f, inp[idx]);
    }
}

torch::Tensor vector_add_cuda(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "Inputs must reside on the same CUDA device");
    TORCH_CHECK(a.dtype() == torch::kFloat32 && b.dtype() == torch::kFloat32,
                "Expected float32 tensors");
    TORCH_CHECK(a.sizes() == b.sizes(), "Input shapes must match");

    const c10::cuda::CUDAGuard device_guard(a.device());
    a = a.contiguous();
    b = b.contiguous();

    auto out = torch::empty_like(a);
    int64_t total = a.numel();
    if (total == 0) {
        return out;
    }

    constexpr int kThreads = 256;
    int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    vector_add_kernel<<<blocks, kThreads>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), total);
    check_cuda_launch();
    return out;
}

torch::Tensor relu_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Expected float32 tensor");

    const c10::cuda::CUDAGuard device_guard(x.device());
    x = x.contiguous();

    auto out = torch::empty_like(x);
    int64_t total = x.numel();
    if (total == 0) {
        return out;
    }

    constexpr int kThreads = 256;
    int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    relu_kernel<<<blocks, kThreads>>>(x.data_ptr<float>(), out.data_ptr<float>(), total);
    check_cuda_launch();
    return out;
}
