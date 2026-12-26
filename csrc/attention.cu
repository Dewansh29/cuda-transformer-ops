#include "common.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kBr = 16;          // Query rows per CTA (8 warps x 2 rows/warp)
constexpr int kBc = 32;          // Key/value columns per CTA tile (= warpSize)
constexpr int kThreads = 256;    // 8 warps per CTA
constexpr int kMaxHeadDim = 128; // Supports up to head_dim = 128 (4 x 32 lanes)
constexpr int kMaxChunks = 4;

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return __shfl_sync(0xffffffff, val, 0);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return __shfl_sync(0xffffffff, val, 0);
}

}  // namespace

__global__ void flash_attention_kernel(const float* __restrict__ Q,
                                       const float* __restrict__ K,
                                       const float* __restrict__ V,
                                       float* __restrict__ O,
                                       int N_q, int N_kv, int D, int D_pad,
                                       float scale, bool is_causal) {
    extern __shared__ float smem[];
    float* Q_smem = smem;
    float* K_smem = Q_smem + kBr * D_pad;
    float* V_smem = K_smem + kBc * D_pad;

    int bh = blockIdx.x;  // grid.x carries batch*head (up to 2^31-1), grid.y the query blocks
    int q_block_start = blockIdx.y * kBr;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const float* Q_bh = Q + (int64_t)bh * N_q * D;
    const float* K_bh = K + (int64_t)bh * N_kv * D;
    const float* V_bh = V + (int64_t)bh * N_kv * D;
    float* O_bh = O + (int64_t)bh * N_q * D;

    // Load Q tile into shared memory once per CTA.
    for (int idx = tid; idx < kBr * D; idx += kThreads) {
        int r = idx / D;
        int d = idx % D;
        int g_r = q_block_start + r;
        Q_smem[r * D_pad + d] = (g_r < N_q) ? Q_bh[(int64_t)g_r * D + d] : 0.0f;
    }
    __syncthreads();

    int r0 = warp_id * 2;
    int r1 = r0 + 1;
    int g_q0 = q_block_start + r0;
    int g_q1 = q_block_start + r1;

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o0[kMaxChunks] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[kMaxChunks] = {0.0f, 0.0f, 0.0f, 0.0f};

    int num_chunks = (D + 31) / 32;

    for (int kv_start = 0; kv_start < N_kv; kv_start += kBc) {
        if (is_causal && kv_start > q_block_start + kBr - 1) {
            break;
        }

        int valid_kv = (N_kv - kv_start < kBc) ? (N_kv - kv_start) : kBc;
        for (int idx = tid; idx < kBc * D; idx += kThreads) {
            int r = idx / D;
            int d = idx % D;
            if (r < valid_kv) {
                int64_t kv_off = (int64_t)(kv_start + r) * D + d;
                K_smem[r * D_pad + d] = K_bh[kv_off];
                V_smem[r * D_pad + d] = V_bh[kv_off];
            } else {
                K_smem[r * D_pad + d] = 0.0f;
                V_smem[r * D_pad + d] = 0.0f;
            }
        }
        __syncthreads();

        // Each lane j computes dot(Q[r], K[kv_start + j]) * scale in registers.
        int g_kv = kv_start + lane;
        bool valid_k = (lane < valid_kv);
        float s0 = -INFINITY;
        float s1 = -INFINITY;

        if (valid_k) {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            const float* q_ptr0 = Q_smem + r0 * D_pad;
            const float* q_ptr1 = Q_smem + r1 * D_pad;
            const float* k_ptr = K_smem + lane * D_pad;
            #pragma unroll 4
            for (int d = 0; d < D; ++d) {
                float k_val = k_ptr[d];
                acc0 += q_ptr0[d] * k_val;
                acc1 += q_ptr1[d] * k_val;
            }
            if (!is_causal || g_kv <= g_q0) {
                s0 = acc0 * scale;
            }
            if (!is_causal || g_kv <= g_q1) {
                s1 = acc1 * scale;
            }
        }

        // Online softmax recurrence via warp shuffles.
        float tile_max0 = warp_reduce_max(s0);
        float tile_max1 = warp_reduce_max(s1);

        float m_new0 = fmaxf(m0, tile_max0);
        float m_new1 = fmaxf(m1, tile_max1);

        float alpha0 = (m0 > -INFINITY && m_new0 > -INFINITY) ? expf(m0 - m_new0) : 0.0f;
        float alpha1 = (m1 > -INFINITY && m_new1 > -INFINITY) ? expf(m1 - m_new1) : 0.0f;

        bool active0 = valid_k && (!is_causal || g_kv <= g_q0) && (m_new0 > -INFINITY);
        bool active1 = valid_k && (!is_causal || g_kv <= g_q1) && (m_new1 > -INFINITY);

        float p0 = active0 ? expf(s0 - m_new0) : 0.0f;
        float p1 = active1 ? expf(s1 - m_new1) : 0.0f;

        float tile_sum0 = warp_reduce_sum(p0);
        float tile_sum1 = warp_reduce_sum(p1);

        for (int c = 0; c < num_chunks; ++c) {
            o0[c] *= alpha0;
            o1[c] *= alpha1;
        }
        l0 = alpha0 * l0 + tile_sum0;
        l1 = alpha1 * l1 + tile_sum1;
        m0 = m_new0;
        m1 = m_new1;

        // Accumulate P * V directly into per-lane output registers.
        for (int j = 0; j < valid_kv; ++j) {
            float p0_j = __shfl_sync(0xffffffff, p0, j);
            float p1_j = __shfl_sync(0xffffffff, p1, j);
            const float* v_ptr = V_smem + j * D_pad;
            for (int c = 0; c < num_chunks; ++c) {
                int d = lane + 32 * c;
                if (d < D) {
                    float v_val = v_ptr[d];
                    o0[c] += p0_j * v_val;
                    o1[c] += p1_j * v_val;
                }
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    for (int c = 0; c < num_chunks; ++c) {
        int d = lane + 32 * c;
        if (d < D) {
            if (g_q0 < N_q) {
                O_bh[(int64_t)g_q0 * D + d] = o0[c] * inv_l0;
            }
            if (g_q1 < N_q) {
                O_bh[(int64_t)g_q1 * D + d] = o1[c] * inv_l1;
            }
        }
    }
}

torch::Tensor flash_attention_cuda(torch::Tensor Q,
                                   torch::Tensor K,
                                   torch::Tensor V,
                                   float scale,
                                   bool is_causal) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Q, K, V must be CUDA tensors");
    TORCH_CHECK(Q.device() == K.device() && Q.device() == V.device(),
                "Q, K, V must reside on the same CUDA device");
    TORCH_CHECK(Q.dtype() == torch::kFloat32 && K.dtype() == torch::kFloat32 &&
                    V.dtype() == torch::kFloat32,
                "Expected float32 tensors");
    TORCH_CHECK(Q.dim() == 3 || Q.dim() == 4, "Expected 3D (BH, N, D) or 4D (B, H, N, D) tensors");
    TORCH_CHECK(K.dim() == Q.dim() && V.dim() == Q.dim(),
                "Q, K, V must have the same number of dimensions");

    if (Q.dim() == 4) {
        TORCH_CHECK(Q.size(0) == K.size(0) && Q.size(0) == V.size(0), "Batch size mismatch");
        TORCH_CHECK(Q.size(1) == K.size(1) && Q.size(1) == V.size(1), "Head count mismatch");
    } else {
        TORCH_CHECK(Q.size(0) == K.size(0) && Q.size(0) == V.size(0), "Batch*head size mismatch");
    }

    int D = static_cast<int>(Q.size(-1));
    int N_q = static_cast<int>(Q.size(-2));
    int N_kv = static_cast<int>(K.size(-2));
    TORCH_CHECK(K.size(-1) == D && V.size(-1) == D, "Head dimension mismatch");
    TORCH_CHECK(V.size(-2) == N_kv, "K and V sequence lengths must match");
    TORCH_CHECK(D >= 1 && D <= kMaxHeadDim,
                "flash_attention supports head_dim in [1, 128], got ", D);

    const c10::cuda::CUDAGuard device_guard(Q.device());
    Q = Q.contiguous();
    K = K.contiguous();
    V = V.contiguous();

    auto O = torch::empty_like(Q);
    if (O.numel() == 0) {
        return O;
    }
    if (N_kv == 0) {
        return torch::zeros_like(Q);
    }

    int BH = (Q.dim() == 4) ? static_cast<int>(Q.size(0) * Q.size(1)) : static_cast<int>(Q.size(0));
    if (scale < 0.0f) {
        scale = 1.0f / std::sqrt(static_cast<float>(D));
    }

    // Odd stride guarantees gcd(D_pad, 32) == 1 so K/V shared-memory reads are bank-conflict-free.
    int D_pad = (D % 2 == 0) ? (D + 1) : D;
    size_t smem_bytes = static_cast<size_t>(kBr + 2 * kBc) * D_pad * sizeof(float);

    dim3 block(kThreads);
    dim3 grid(BH, (N_q + kBr - 1) / kBr);

    flash_attention_kernel<<<grid, block, smem_bytes>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        O.data_ptr<float>(),
        N_q, N_kv, D, D_pad, scale, is_causal);
    check_cuda_launch();
    return O;
}
