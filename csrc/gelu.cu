#include "common.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>

__device__ __forceinline__ float gelu_exact_scalar(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__device__ __forceinline__ float gelu_tanh_scalar(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kGeluCoeff = 0.044715f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kGeluCoeff * x3)));
}

__global__ void gelu_exact_kernel(const float* __restrict__ inp,
                                  float* __restrict__ out,
                                  int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        out[idx] = gelu_exact_scalar(inp[idx]);
    }
}

__global__ void gelu_tanh_kernel(const float* __restrict__ inp,
                                 float* __restrict__ out,
                                 int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        out[idx] = gelu_tanh_scalar(inp[idx]);
    }
}

__global__ void gelu_tanh_vec4_kernel(const float* __restrict__ inp,
                                      float* __restrict__ out,
                                      int64_t total) {
    int64_t vec_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n_vec = total / 4;

    if (vec_idx < n_vec) {
        const float4* inp4 = reinterpret_cast<const float4*>(inp);
        float4* out4 = reinterpret_cast<float4*>(out);

        float4 v = inp4[vec_idx];
        float4 r;
        r.x = gelu_tanh_scalar(v.x);
        r.y = gelu_tanh_scalar(v.y);
        r.z = gelu_tanh_scalar(v.z);
        r.w = gelu_tanh_scalar(v.w);
        out4[vec_idx] = r;
    }

    int64_t tail_idx = n_vec * 4 + vec_idx;
    if (tail_idx < total) {
        out[tail_idx] = gelu_tanh_scalar(inp[tail_idx]);
    }
}

torch::Tensor gelu_exact_cuda(torch::Tensor x) {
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
    gelu_exact_kernel<<<blocks, kThreads>>>(x.data_ptr<float>(), out.data_ptr<float>(), total);
    check_cuda_launch();
    return out;
}

torch::Tensor gelu_tanh_cuda(torch::Tensor x) {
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
    gelu_tanh_kernel<<<blocks, kThreads>>>(x.data_ptr<float>(), out.data_ptr<float>(), total);
    check_cuda_launch();
    return out;
}

torch::Tensor gelu_tanh_vec4_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Expected float32 tensor");

    const c10::cuda::CUDAGuard device_guard(x.device());
    x = x.contiguous();

    auto out = torch::empty_like(x);
    int64_t total = x.numel();
    if (total == 0) {
        return out;
    }

    const float* inp_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();

    // 128-bit float4 loads/stores require 16-byte pointer alignment (e.g. sliced views can be misaligned).
    bool aligned16 = (reinterpret_cast<std::uintptr_t>(inp_ptr) % 16 == 0) &&
                     (reinterpret_cast<std::uintptr_t>(out_ptr) % 16 == 0);

    constexpr int kThreads = 256;
    if (aligned16) {
        int64_t vec_work = (total + 3) / 4;
        int blocks = static_cast<int>((vec_work + kThreads - 1) / kThreads);
        gelu_tanh_vec4_kernel<<<blocks, kThreads>>>(inp_ptr, out_ptr, total);
    } else {
        int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
        gelu_tanh_kernel<<<blocks, kThreads>>>(inp_ptr, out_ptr, total);
    }
    check_cuda_launch();
    return out;
}
