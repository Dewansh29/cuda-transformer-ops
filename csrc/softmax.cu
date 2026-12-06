#include "common.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>

__global__ void softmax_kernel(const float* __restrict__ inp,
                               float* __restrict__ out,
                               int64_t M, int64_t N) {
    extern __shared__ float smem[];
    int64_t row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= M) {
        return;
    }

    const float* x = inp + row * N;
    float* y = out + row * N;

    float local_max = -INFINITY;
    for (int64_t i = tid; i < N; i += blockDim.x) {
        local_max = fmaxf(local_max, x[i]);
    }
    smem[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        }
        __syncthreads();
    }
    float row_max = smem[0];
    // Prevent pass-2 writes to smem[tid] before all warps read smem[0].
    __syncthreads();

    float local_sum = 0.0f;
    for (int64_t i = tid; i < N; i += blockDim.x) {
        local_sum += expf(x[i] - row_max);
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    float inv_sum = 1.0f / smem[0];

    for (int64_t i = tid; i < N; i += blockDim.x) {
        y[i] = expf(x[i] - row_max) * inv_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(x.dim() >= 1, "Expected tensor with at least 1 dimension");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Expected float32 tensor");

    const c10::cuda::CUDAGuard device_guard(x.device());
    x = x.contiguous();

    auto out = torch::empty_like(x);
    int64_t N = x.size(-1);
    if (out.numel() == 0 || N == 0) {
        return out;
    }
    int64_t M = out.numel() / N;

    // Power-of-two block size required by the binary-tree shared-memory reduction.
    constexpr int kThreads = 256;
    softmax_kernel<<<static_cast<unsigned int>(M), kThreads, kThreads * sizeof(float)>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), M, N);
    check_cuda_launch();
    return out;
}
