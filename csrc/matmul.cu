#include "common.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

constexpr int kTileSize = 16;

// Parameters for 2D register-blocked GEMM kernels (16x16 threads, 8x8 outputs/thread -> 128x128 CTA tile).
constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 8;
constexpr int kSmemPad = 4;  // 16-byte aligned padding to eliminate shared-memory bank conflicts.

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

template <bool AlignedVec4>
__device__ __forceinline__ float4 load_gmem_tile_a(
    const float* __restrict__ A, int M, int K, int row, int col) {
    if constexpr (AlignedVec4) {
        if (row < M && col < K) {
            return *reinterpret_cast<const float4*>(&A[(int64_t)row * K + col]);
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (row < M) {
            int64_t base = (int64_t)row * K + col;
            if (col < K) v.x = A[base];
            if (col + 1 < K) v.y = A[base + 1];
            if (col + 2 < K) v.z = A[base + 2];
            if (col + 3 < K) v.w = A[base + 3];
        }
        return v;
    }
}

template <bool AlignedVec4>
__device__ __forceinline__ float4 load_gmem_tile_b(
    const float* __restrict__ B, int K, int N, int row, int col) {
    if constexpr (AlignedVec4) {
        if (row < K && col < N) {
            return *reinterpret_cast<const float4*>(&B[(int64_t)row * N + col]);
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (row < K) {
            int64_t base = (int64_t)row * N + col;
            if (col < N) v.x = B[base];
            if (col + 1 < N) v.y = B[base + 1];
            if (col + 2 < N) v.z = B[base + 2];
            if (col + 3 < N) v.w = B[base + 3];
        }
        return v;
    }
}

template <bool AlignedVec4>
__device__ __forceinline__ void store_c_8x8(
    float* __restrict__ C, int M, int N,
    int row0, int row1, int col0, int col1,
    const float acc[8][8]) {
    const int rows[2] = {row0, row1};
    const int cols[2] = {col0, col1};

    #pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int g_row = rows[rb] + r;
            if (g_row >= M) {
                continue;
            }
            #pragma unroll
            for (int cb = 0; cb < 2; ++cb) {
                int g_col = cols[cb];
                if constexpr (AlignedVec4) {
                    if (g_col < N) {
                        float4 out_v = make_float4(
                            acc[rb * 4 + r][cb * 4 + 0],
                            acc[rb * 4 + r][cb * 4 + 1],
                            acc[rb * 4 + r][cb * 4 + 2],
                            acc[rb * 4 + r][cb * 4 + 3]);
                        *reinterpret_cast<float4*>(&C[(int64_t)g_row * N + g_col]) = out_v;
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (g_col + c < N) {
                            C[(int64_t)g_row * N + g_col + c] = acc[rb * 4 + r][cb * 4 + c];
                        }
                    }
                }
            }
        }
    }
}

template <int StrideA, int StrideB>
__device__ __forceinline__ void compute_k_tile_transposed_a(
    const float As[kBK][StrideA],
    const float Bs[kBK][StrideB],
    int r_base0, int r_base1, int c_base0, int c_base1,
    float acc[8][8]) {
    float frag_a[8];
    float frag_b[8];

    #pragma unroll
    for (int k = 0; k < kBK; ++k) {
        float4 a0 = *reinterpret_cast<const float4*>(&As[k][r_base0]);
        float4 a1 = *reinterpret_cast<const float4*>(&As[k][r_base1]);
        frag_a[0] = a0.x; frag_a[1] = a0.y; frag_a[2] = a0.z; frag_a[3] = a0.w;
        frag_a[4] = a1.x; frag_a[5] = a1.y; frag_a[6] = a1.z; frag_a[7] = a1.w;

        float4 b0 = *reinterpret_cast<const float4*>(&Bs[k][c_base0]);
        float4 b1 = *reinterpret_cast<const float4*>(&Bs[k][c_base1]);
        frag_b[0] = b0.x; frag_b[1] = b0.y; frag_b[2] = b0.z; frag_b[3] = b0.w;
        frag_b[4] = b1.x; frag_b[5] = b1.y; frag_b[6] = b1.z; frag_b[7] = b1.w;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[i][j] += frag_a[i] * frag_b[j];
            }
        }
    }
}

// Step 3.1: 2D register blocking (8x8 output tile per thread, scalar global loads).
__global__ void reg_blocked_matmul_kernel(const float* __restrict__ A,
                                          const float* __restrict__ B,
                                          float* __restrict__ C,
                                          int M, int K, int N) {
    __shared__ float As[kBM][kBK];
    __shared__ float Bs[kBK][kBN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int a_tile_row = tid >> 1;
    int a_tile_col = (tid & 1) * 4;
    int b_tile_row = tid >> 5;
    int b_tile_col = (tid & 31) * 4;

    int g_a_row = blockIdx.y * kBM + a_tile_row;
    int g_b_col = blockIdx.x * kBN + b_tile_col;

    int r_base0 = ty * 4;
    int r_base1 = 64 + ty * 4;
    int c_base0 = tx * 4;
    int c_base1 = 64 + tx * 4;

    float acc[8][8] = {0.0f};
    int num_tiles = (K + kBK - 1) / kBK;

    for (int t = 0; t < num_tiles; ++t) {
        int g_a_col = t * kBK + a_tile_col;
        int g_b_row = t * kBK + b_tile_row;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            As[a_tile_row][a_tile_col + i] =
                (g_a_row < M && (g_a_col + i) < K)
                    ? A[(int64_t)g_a_row * K + g_a_col + i]
                    : 0.0f;
            Bs[b_tile_row][b_tile_col + i] =
                (g_b_row < K && (g_b_col + i) < N)
                    ? B[(int64_t)g_b_row * N + g_b_col + i]
                    : 0.0f;
        }

        __syncthreads();

        float frag_a[8];
        float frag_b[8];
        #pragma unroll
        for (int k = 0; k < kBK; ++k) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                frag_a[i] = As[r_base0 + i][k];
                frag_a[4 + i] = As[r_base1 + i][k];
                frag_b[i] = Bs[k][c_base0 + i];
                frag_b[4 + i] = Bs[k][c_base1 + i];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] += frag_a[i] * frag_b[j];
                }
            }
        }

        __syncthreads();
    }

    store_c_8x8<false>(
        C, M, N,
        blockIdx.y * kBM + r_base0, blockIdx.y * kBM + r_base1,
        blockIdx.x * kBN + c_base0, blockIdx.x * kBN + c_base1,
        acc);
}

// Step 3.2: 128-bit float4 global-to-shared loads + 2D register blocking.
template <bool AlignedVec4>
__global__ void vec4_matmul_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C,
                                   int M, int K, int N) {
    __shared__ float As[kBM][kBK];
    __shared__ float Bs[kBK][kBN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int a_tile_row = tid >> 1;
    int a_tile_col = (tid & 1) * 4;
    int b_tile_row = tid >> 5;
    int b_tile_col = (tid & 31) * 4;

    int g_a_row = blockIdx.y * kBM + a_tile_row;
    int g_b_col = blockIdx.x * kBN + b_tile_col;

    int r_base0 = ty * 4;
    int r_base1 = 64 + ty * 4;
    int c_base0 = tx * 4;
    int c_base1 = 64 + tx * 4;

    float acc[8][8] = {0.0f};
    int num_tiles = (K + kBK - 1) / kBK;

    for (int t = 0; t < num_tiles; ++t) {
        int g_a_col = t * kBK + a_tile_col;
        int g_b_row = t * kBK + b_tile_row;

        *reinterpret_cast<float4*>(&As[a_tile_row][a_tile_col]) =
            load_gmem_tile_a<AlignedVec4>(A, M, K, g_a_row, g_a_col);
        *reinterpret_cast<float4*>(&Bs[b_tile_row][b_tile_col]) =
            load_gmem_tile_b<AlignedVec4>(B, K, N, g_b_row, g_b_col);

        __syncthreads();

        float frag_a[8];
        float frag_b[8];
        #pragma unroll
        for (int k = 0; k < kBK; ++k) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                frag_a[i] = As[r_base0 + i][k];
                frag_a[4 + i] = As[r_base1 + i][k];
            }
            float4 b0 = *reinterpret_cast<const float4*>(&Bs[k][c_base0]);
            float4 b1 = *reinterpret_cast<const float4*>(&Bs[k][c_base1]);
            frag_b[0] = b0.x; frag_b[1] = b0.y; frag_b[2] = b0.z; frag_b[3] = b0.w;
            frag_b[4] = b1.x; frag_b[5] = b1.y; frag_b[6] = b1.z; frag_b[7] = b1.w;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] += frag_a[i] * frag_b[j];
                }
            }
        }

        __syncthreads();
    }

    store_c_8x8<AlignedVec4>(
        C, M, N,
        blockIdx.y * kBM + r_base0, blockIdx.y * kBM + r_base1,
        blockIdx.x * kBN + c_base0, blockIdx.x * kBN + c_base1,
        acc);
}

// Step 3.3: Transposed As + 16-byte aligned shared-memory padding to avoid bank conflicts.
template <bool AlignedVec4>
__global__ void smem_padded_matmul_kernel(const float* __restrict__ A,
                                          const float* __restrict__ B,
                                          float* __restrict__ C,
                                          int M, int K, int N) {
    __shared__ float As[kBK][kBM + kSmemPad];
    __shared__ float Bs[kBK][kBN + kSmemPad];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int a_tile_row = tid >> 1;
    int a_tile_col = (tid & 1) * 4;
    int b_tile_row = tid >> 5;
    int b_tile_col = (tid & 31) * 4;

    int g_a_row = blockIdx.y * kBM + a_tile_row;
    int g_b_col = blockIdx.x * kBN + b_tile_col;

    int r_base0 = ty * 4;
    int r_base1 = 64 + ty * 4;
    int c_base0 = tx * 4;
    int c_base1 = 64 + tx * 4;

    float acc[8][8] = {0.0f};
    int num_tiles = (K + kBK - 1) / kBK;

    for (int t = 0; t < num_tiles; ++t) {
        int g_a_col = t * kBK + a_tile_col;
        int g_b_row = t * kBK + b_tile_row;

        float4 a_v = load_gmem_tile_a<AlignedVec4>(A, M, K, g_a_row, g_a_col);
        As[a_tile_col + 0][a_tile_row] = a_v.x;
        As[a_tile_col + 1][a_tile_row] = a_v.y;
        As[a_tile_col + 2][a_tile_row] = a_v.z;
        As[a_tile_col + 3][a_tile_row] = a_v.w;

        *reinterpret_cast<float4*>(&Bs[b_tile_row][b_tile_col]) =
            load_gmem_tile_b<AlignedVec4>(B, K, N, g_b_row, g_b_col);

        __syncthreads();

        compute_k_tile_transposed_a<kBM + kSmemPad, kBN + kSmemPad>(
            As, Bs, r_base0, r_base1, c_base0, c_base1, acc);

        __syncthreads();
    }

    store_c_8x8<AlignedVec4>(
        C, M, N,
        blockIdx.y * kBM + r_base0, blockIdx.y * kBM + r_base1,
        blockIdx.x * kBN + c_base0, blockIdx.x * kBN + c_base1,
        acc);
}

// Step 3.4: Double-buffered shared memory with register prefetching to overlap global loads and FMA compute.
template <bool AlignedVec4>
__global__ void double_buffered_matmul_kernel(const float* __restrict__ A,
                                              const float* __restrict__ B,
                                              float* __restrict__ C,
                                              int M, int K, int N) {
    __shared__ float As[2][kBK][kBM + kSmemPad];
    __shared__ float Bs[2][kBK][kBN + kSmemPad];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int a_tile_row = tid >> 1;
    int a_tile_col = (tid & 1) * 4;
    int b_tile_row = tid >> 5;
    int b_tile_col = (tid & 31) * 4;

    int g_a_row = blockIdx.y * kBM + a_tile_row;
    int g_b_col = blockIdx.x * kBN + b_tile_col;

    int r_base0 = ty * 4;
    int r_base1 = 64 + ty * 4;
    int c_base0 = tx * 4;
    int c_base1 = 64 + tx * 4;

    float acc[8][8] = {0.0f};
    int num_tiles = (K + kBK - 1) / kBK;

    if (num_tiles > 0) {
        float4 a0 = load_gmem_tile_a<AlignedVec4>(A, M, K, g_a_row, a_tile_col);
        As[0][a_tile_col + 0][a_tile_row] = a0.x;
        As[0][a_tile_col + 1][a_tile_row] = a0.y;
        As[0][a_tile_col + 2][a_tile_row] = a0.z;
        As[0][a_tile_col + 3][a_tile_row] = a0.w;

        *reinterpret_cast<float4*>(&Bs[0][b_tile_row][b_tile_col]) =
            load_gmem_tile_b<AlignedVec4>(B, K, N, b_tile_row, g_b_col);
        __syncthreads();
    }

    for (int t = 0; t < num_tiles; ++t) {
        int cur = t & 1;
        int nxt = cur ^ 1;

        float4 next_a;
        float4 next_b;
        bool has_next = (t + 1) < num_tiles;
        if (has_next) {
            next_a = load_gmem_tile_a<AlignedVec4>(
                A, M, K, g_a_row, (t + 1) * kBK + a_tile_col);
            next_b = load_gmem_tile_b<AlignedVec4>(
                B, K, N, (t + 1) * kBK + b_tile_row, g_b_col);
        }

        compute_k_tile_transposed_a<kBM + kSmemPad, kBN + kSmemPad>(
            As[cur], Bs[cur], r_base0, r_base1, c_base0, c_base1, acc);

        if (has_next) {
            As[nxt][a_tile_col + 0][a_tile_row] = next_a.x;
            As[nxt][a_tile_col + 1][a_tile_row] = next_a.y;
            As[nxt][a_tile_col + 2][a_tile_row] = next_a.z;
            As[nxt][a_tile_col + 3][a_tile_row] = next_a.w;
            *reinterpret_cast<float4*>(&Bs[nxt][b_tile_row][b_tile_col]) = next_b;
            __syncthreads();
        }
    }

    store_c_8x8<AlignedVec4>(
        C, M, N,
        blockIdx.y * kBM + r_base0, blockIdx.y * kBM + r_base1,
        blockIdx.x * kBN + c_base0, blockIdx.x * kBN + c_base1,
        acc);
}

enum class MatmulVariant {
    Naive = 0,
    Tiled = 1,
    RegBlocked = 2,
    Vec4 = 3,
    SmemPadded = 4,
    DoubleBuffered = 5,
};

static bool is_vec4_aligned(const torch::Tensor& A,
                            const torch::Tensor& B,
                            const torch::Tensor& C,
                            int K, int N) {
    if ((K % 4 != 0) || (N % 4 != 0)) {
        return false;
    }
    return (reinterpret_cast<std::uintptr_t>(A.data_ptr<float>()) % 16 == 0) &&
           (reinterpret_cast<std::uintptr_t>(B.data_ptr<float>()) % 16 == 0) &&
           (reinterpret_cast<std::uintptr_t>(C.data_ptr<float>()) % 16 == 0);
}

static torch::Tensor matmul_cuda_impl(torch::Tensor A, torch::Tensor B, MatmulVariant variant) {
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

    const float* A_ptr = A.data_ptr<float>();
    const float* B_ptr = B.data_ptr<float>();
    float* C_ptr = C.data_ptr<float>();

    if (variant == MatmulVariant::Naive || variant == MatmulVariant::Tiled) {
        dim3 block(kTileSize, kTileSize);
        dim3 grid((N + kTileSize - 1) / kTileSize, (M + kTileSize - 1) / kTileSize);
        if (variant == MatmulVariant::Tiled) {
            tiled_matmul_kernel<<<grid, block>>>(A_ptr, B_ptr, C_ptr, M, K, N);
        } else {
            naive_matmul_kernel<<<grid, block>>>(A_ptr, B_ptr, C_ptr, M, K, N);
        }
    } else {
        dim3 block(16, 16);
        dim3 grid((N + kBN - 1) / kBN, (M + kBM - 1) / kBM);
        bool aligned = is_vec4_aligned(A, B, C, K, N);

        switch (variant) {
            case MatmulVariant::RegBlocked:
                reg_blocked_matmul_kernel<<<grid, block>>>(A_ptr, B_ptr, C_ptr, M, K, N);
                break;
            case MatmulVariant::Vec4:
                if (aligned) {
                    vec4_matmul_kernel<true><<<grid, block>>>(A_ptr, B_ptr, C_ptr, M, K, N);
                } else {
                    vec4_matmul_kernel<false><<<grid, block>>>(A_ptr, B_ptr, C_ptr, M, K, N);
                }
                break;
            case MatmulVariant::SmemPadded:
                if (aligned) {
                    smem_padded_matmul_kernel<true><<<grid, block>>>(A_ptr, B_ptr, C_ptr, M, K, N);
                } else {
                    smem_padded_matmul_kernel<false><<<grid, block>>>(A_ptr, B_ptr, C_ptr, M, K, N);
                }
                break;
            case MatmulVariant::DoubleBuffered:
                if (aligned) {
                    double_buffered_matmul_kernel<true><<<grid, block>>>(A_ptr, B_ptr, C_ptr, M, K, N);
                } else {
                    double_buffered_matmul_kernel<false><<<grid, block>>>(A_ptr, B_ptr, C_ptr, M, K, N);
                }
                break;
            default:
                break;
        }
    }
    check_cuda_launch();
    return C;
}

torch::Tensor naive_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    return matmul_cuda_impl(A, B, MatmulVariant::Naive);
}

torch::Tensor tiled_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    return matmul_cuda_impl(A, B, MatmulVariant::Tiled);
}

torch::Tensor reg_blocked_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    return matmul_cuda_impl(A, B, MatmulVariant::RegBlocked);
}

torch::Tensor vec4_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    return matmul_cuda_impl(A, B, MatmulVariant::Vec4);
}

torch::Tensor smem_padded_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    return matmul_cuda_impl(A, B, MatmulVariant::SmemPadded);
}

torch::Tensor double_buffered_matmul_cuda(torch::Tensor A, torch::Tensor B) {
    return matmul_cuda_impl(A, B, MatmulVariant::DoubleBuffered);
}
