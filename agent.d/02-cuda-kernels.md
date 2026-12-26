# CUDA Kernels & C++ Bindings (`csrc/`)

## 1. `csrc/common.cuh`
- `inline void check_cuda_launch()`: Calls `cudaGetLastError()` and `TORCH_CHECK(err == cudaSuccess, "CUDA kernel launch failed: ", cudaGetErrorString(err))`.

## 2. `csrc/bindings.cpp`
Single `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` exposing 13 functions on `cuda_ops._C`:
- `vector_add` -> `vector_add_cuda(a, b)`
- `relu` -> `relu_cuda(x)`
- `naive_matmul` -> `naive_matmul_cuda(A, B)`
- `tiled_matmul` -> `tiled_matmul_cuda(A, B)`
- `reg_blocked_matmul` -> `reg_blocked_matmul_cuda(A, B)`
- `vec4_matmul` -> `vec4_matmul_cuda(A, B)`
- `smem_padded_matmul` -> `smem_padded_matmul_cuda(A, B)`
- `double_buffered_matmul` -> `double_buffered_matmul_cuda(A, B)`
- `softmax` -> `softmax_cuda(x)`
- `gelu_exact` -> `gelu_exact_cuda(x)`
- `gelu_tanh` -> `gelu_tanh_cuda(x)`
- `gelu_tanh_vec4` -> `gelu_tanh_vec4_cuda(x)`
- `flash_attention` -> `flash_attention_cuda(Q, K, V, scale, is_causal)`

---

## 3. `csrc/elementwise.cu`

### Kernels (`kThreads = 256`, 1D grid, `int64_t` global index)
- `vector_add_kernel(a, b, c, total)`: `c[idx] = a[idx] + b[idx]` (`__restrict__` pointers).
- `relu_kernel(inp, out, total)`: `out[idx] = fmaxf(0.0f, inp[idx])`.

### Host Wrappers
- `vector_add_cuda(a, b)`:
  - Checks both CUDA, `a.device() == b.device()`, both `kFloat32`, `a.sizes() == b.sizes()`.
  - `CUDAGuard(a.device())`, makes `a` and `b` contiguous.
  - `total == 0` -> returns empty `out` without launching.
- `relu_cuda(x)`:
  - Checks CUDA and `kFloat32`, `CUDAGuard(x.device())`, makes `x` contiguous, `total == 0` early return.

---

## 4. `csrc/matmul.cu`

- Constant: `constexpr int kTileSize = 16;` (256 threads/block: `dim3 block(16, 16)`).
- Grid: `dim3 grid((N + 15) / 16, (M + 15) / 16)`.

### `naive_matmul_kernel(A, B, C, M, K, N)`
- 1 thread per output `(row, col)`. Reads `A[row, k]` and `B[k, col]` directly from global memory (`2K` global reads per output element).

### `tiled_matmul_kernel(A, B, C, M, K, N)`
- Shared memory: `__shared__ float tile_A[16][16]`, `tile_B[16][16]` (2 KB SMEM/block).
- Loops `t = 0 .. ceil(K / 16) - 1`:
  1. Cooperative load with zero-padding on out-of-bounds `(row < M && a_col < K)` and `(b_row < K && col < N)`.
  2. `__syncthreads()` (RAW barrier).
  3. `#pragma unroll` `k = 0..15`: `acc += tile_A[ty][k] * tile_B[k][tx]`.
  4. `__syncthreads()` (WAR barrier before next tile overwrite).
- Stores `C[(int64_t)row * N + col] = acc` if `row < M && col < N`.

### `matmul_cuda_impl(A, B, use_tiled)`
- Checks CUDA, same device, `A.dim() == 2 && B.dim() == 2`, both `kFloat32`, `A.size(1) == B.size(0)`.
- `CUDAGuard(A.device())`, `.contiguous()` on `A` and `B`.
- Casts `M, K, N` to `int`. Allocates `C = torch::empty({M, N}, A.options())`.
- If `C.numel() == 0` returns early. (If `M > 0, N > 0, K == 0`, kernel runs `num_tiles = 0` and writes `0.0f` to `C`.)
- **Progressive 128x128 CTA / 8x8 Thread Register-Blocked GEMM Kernels** (`kBM = 128, kBN = 128, kBK = 8, kSmemPad = 4`, `dim3 block(16, 16)`):
  - `reg_blocked_matmul_kernel`: Each thread computes a `2x2` grid of `4x4` sub-tiles (`8x8` outputs/thread) with scalar global loads into `As[128][8]` and `Bs[8][128]`.
  - `vec4_matmul_kernel<bool AlignedVec4>`: Adds 128-bit `float4` global-to-shared loads and `float4` stores to `C` when `K % 4 == 0 && N % 4 == 0` and pointers are 16-byte aligned; falls back to `AlignedVec4 = false` scalar bounds-guarded loads/stores otherwise.
  - `smem_padded_matmul_kernel<bool AlignedVec4>`: Transposes `As` into `As[8][128 + 4]` and pads `Bs` to `Bs[8][128 + 4]` (`kSmemPad = 4` keeps rows 16-byte aligned for `LDS.128` while eliminating bank conflicts), using `compute_k_tile_transposed_a` with `float4` SMEM fragment loads.
  - `double_buffered_matmul_kernel<bool AlignedVec4>`: Uses `As[2][8][132]` and `Bs[2][8][132]` with prologue tile-0 load and register prefetching (`next_a`, `next_b`) so global loads for `t + 1` overlap with all 64 FMAs on buffer `cur`, reducing main-loop `__syncthreads()` from 2 to 1 per tile.

---

## 5. `csrc/softmax.cu`

### `softmax_kernel(inp, out, M, N)`
- `kThreads = 256` (must remain power-of-2 for binary-tree reduction).
- 1 block per row (`row = blockIdx.x`), dynamic SMEM `256 * sizeof(float)` = 1024 bytes.
- **3-pass row-wise numerically stable Softmax**:
  1. Pass 1: Strided loop (`i = tid; i < N; i += blockDim.x`) computes `local_max` (init `-INFINITY`), binary-tree max reduction in `smem`, extra `__syncthreads()` after reading `row_max = smem[0]` before `smem[tid]` is overwritten.
  2. Pass 2: Strided loop computes `local_sum += expf(x[i] - row_max)`, binary-tree sum reduction in `smem`, sets `inv_sum = 1.0f / smem[0]`.
  3. Pass 3: Strided loop writes `y[i] = expf(x[i] - row_max) * inv_sum`.

### `softmax_cuda(x)`
- Checks CUDA, `dim() >= 1`, `kFloat32`.
- `CUDAGuard`, `.contiguous()`.
- `N = x.size(-1)`, `M = out.numel() / N`. Early return if `out.numel() == 0 || N == 0`.
- Launches `<<<static_cast<unsigned int>(M), 256, 256 * sizeof(float)>>>`.
- Known limitation (from `README.md`): 3 global memory passes + block-wide `__syncthreads()` per tree step + low SM occupancy for small `M` (e.g., `64 x 50257` uses only 64 blocks on 40-SM T4). Upgradable via online 2-pass softmax + `__shfl_down_sync`.

---

## 6. `csrc/gelu.cu`

### Scalar Device Functions
- `gelu_exact_scalar(x)`: `0.5f * x * (1.0f + erff(x * 0.7071067811865475f))`
- `gelu_tanh_scalar(x)`: `0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)))`

### Kernels (`kThreads = 256`)
- `gelu_exact_kernel` & `gelu_tanh_kernel`: 1 element per thread.
- `gelu_tanh_vec4_kernel`:
  - `n_vec = total / 4`. Threads with `vec_idx < n_vec` load/store `float4` (`LDG.E.128` / `STG.E.128`) and apply `gelu_tanh_scalar` per lane.
  - Tail elements (`total % 4`, at most 3): handled by `tail_idx = n_vec * 4 + vec_idx` for `tail_idx < total` (threads `0, 1, 2` handle up to 3 remaining floats).

### `gelu_tanh_vec4_cuda(x)` Alignment Guard
- Checks `uintptr_t(inp_ptr) % 16 == 0 && uintptr_t(out_ptr) % 16 == 0`.
- If aligned: launches `gelu_tanh_vec4_kernel` with `vec_work = (total + 3) / 4` threads.
- If unaligned (e.g., sliced tensor like `x[1:]`): falls back cleanly to scalar `gelu_tanh_kernel` with `total` threads.

---

## 7. `csrc/attention.cu`

- Constants: `kBr = 16`, `kBc = 32` (`= warpSize`), `kThreads = 256` (8 warps, 2 query rows per warp), `kMaxHeadDim = 128` (`kMaxChunks = 4`).
- `flash_attention_kernel(Q, K, V, O, N_q, N_kv, D, D_pad, scale, is_causal)`:
  - Grid `(ceil(N_q / 16), B * H)`, dynamic SMEM `(16 + 2 * 32) * D_pad * sizeof(float)` where `D_pad = (D % 2 == 0) ? (D + 1) : D` (`gcd(D_pad, 32) == 1` eliminates bank conflicts on `K_smem` and `V_smem`).
  - Loads `Q` tile into `Q_smem` once per CTA; loops over `K`/`V` tiles (`kBc = 32`) without materializing the `N x N` score matrix.
  - Each lane `j` (`0..31`) computes scores `s0, s1` for key `kv_start + j`, performs online softmax row reductions (`m`, `l`, rescaling `o0`/`o1`) using `__shfl_down_sync` (`warp_reduce_max` / `warp_reduce_sum`), and accumulates `P * V` directly into per-lane `o0[4], o1[4]` registers via `__shfl_sync`.
  - Supports 3D `(BH, N, D)` or 4D `(B, H, N, D)` FP32 CUDA tensors with `1 <= D <= 128`, arbitrary `N_q`, `N_kv`, and `is_causal`.

