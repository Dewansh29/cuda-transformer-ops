#include "common.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

constexpr int kTileSize = 16;

__global__ void naive_matmul_kernel(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C,
                                    int M, int K, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[(int64_t)row * K + k] * B[(int64_t)k * N + col];
        }
        C[(int64_t)row * N + col] = acc;
    }
}

__global__ void tiled_matmul_kernel(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C,
                                    int M, int K, int N) {
    __shared__ float tile_A[kTileSize][kTileSize];
    __shared__ float tile_B[kTileSize][kTileSize];

    int col = blockIdx.x * kTileSize + threadIdx.x;
    int row = blockIdx.y * kTileSize + threadIdx.y;

    float acc = 0.0f;
    int num_tiles = (K + kTileSize - 1) / kTileSize;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * kTileSize + threadIdx.x;
        int b_row = t * kTileSize + threadIdx.y;

        tile_A[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K) ? A[(int64_t)row * K + a_col] : 0.0f;
        tile_B[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N) ? B[(int64_t)b_row * N + col] : 0.0f;

        // Ensure the full shared-memory tile is populated before any warp reads it.
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTileSize; ++k) {
            acc += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];
        }

        // Prevent faster warps from overwriting tiles before slower warps finish the FMA loop (WAR hazard).
        __syncthreads();
    }

    if (row < M && col < N) {
        C[(int64_t)row * N + col] = acc;
    }
}

static torch::Tensor matmul_cuda_impl(torch::Tensor A, torch::Tensor B, bool use_tiled) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(A.device() == B.device(), "Inputs must reside on the same CUDA device");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Expected 2D matrices");
    TORCH_CHECK(A.dtype() == torch::kFloat32 && B.dtype() == torch::kFloat32,
                "Expected float32 tensors");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dimensions must match");

    const c10::cuda::CUDAGuard device_guard(A.device());
    A = A.contiguous();
    B = B.contiguous();

    int M = static_cast<int>(A.size(0));
    int K = static_cast<int>(A.size(1));
    int N = static_cast<int>(B.size(1));

    auto C = torch::empty({M, N}, A.options());
    if (C.numel() == 0) {
        return C;
    }

    dim3 block(kTileSize, kTileSize);
    dim3 grid((N + kTileSize - 1) / kTileSize, (M + kTileSize - 1) / kTileSize);

    if (use_tiled) {
        tiled_matmul_kernel<<<grid, block>>>(
            A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    } else {
        naive_matmul_kernel<<<grid, block>>>(
            A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    }
    check_cuda_launch();
    return C;
}

torch::Tensor naive_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    return matmul_cuda_impl(A, B, false);
}

torch::Tensor tiled_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    return matmul_cuda_impl(A, B, true);
}
