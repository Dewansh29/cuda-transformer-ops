# cuda-transformer-ops

FP32 CUDA kernels for core Transformer primitives packaged as an installable PyTorch C++/CUDA extension (`cuda_ops`). Every operator is verified against PyTorch with TF32 disabled (`allow_tf32=False`) and benchmarked using warmed-up CUDA events on an NVIDIA Tesla T4 (Turing SM 7.5, 8.1 TFLOPS FP32 peak, 320 GB/s GDDR6 peak).

## Implemented Kernels

- **GEMM (`csrc/matmul.cu`)**: General `M x K @ K x N` matrix multiplication in six progressive variants:
  - `naive_matmul`: 1 thread per output element, reading `A` and `B` directly from global memory (`2K` global reads per output element).
  - `tiled_matmul`: `16 x 16` shared-memory (`__shared__`) tiling along `K` with zero-padded boundary guards and two `__syncthreads()` barriers per tile step. Reduces global memory traffic by `16x`.
  - `reg_blocked_matmul`: `128 x 128` CTA tile (`16 x 16` threads, `kBK = 8`) with `8 x 8` 2D register blocking per thread (`2 x 2` grid of `4 x 4` sub-tiles) and scalar global loads.
  - `vec4_matmul`: Adds 128-bit `float4` global-to-shared loads and `float4` stores to `C` (with automatic scalar fallback when unaligned or `K % 4 != 0` / `N % 4 != 0`).
  - `smem_padded_matmul`: Transposes `As` into `As[8][132]` and pads `Bs` to `Bs[8][132]` (`+4` floats = 16-byte aligned padding) for bank-conflict-free `LDS.128` shared-memory fragment loads.
  - `double_buffered_matmul`: Double-buffers `As[2][8][132]` and `Bs[2][8][132]` with register prefetching to overlap next-tile global loads with the 64 FMAs on the current tile (1 `__syncthreads()` per main-loop tile).
- **FlashAttention-Style Fused Attention (`csrc/attention.cu`)**: Single-pass `softmax(QK^T / sqrt(d)) * V` without materializing the `N x N` score matrix. Tiles `Q` in shared memory (`kBr = 16`) and streams `K`/`V` tiles (`kBc = 32`), computing online softmax (`m`, `l`, output rescaling) via `__shfl_down_sync` and accumulating `P * V` via `__shfl_sync` into per-lane registers (`1 <= head_dim <= 128`, optional `is_causal`).
- **Safe Softmax (`csrc/softmax.cu`)**: Row-wise numerically stable Softmax (`1` block of `256` threads per row, 3-pass shared-memory binary-tree reduction for `row_max`, `sum(exp(x - row_max))`, and normalization). Handles arbitrary leading dimensions and non-power-of-2 row widths, including GPT-2 vocabulary width (`N = 50257`).
- **GELU (`csrc/gelu.cu`)**:
  - `gelu_exact`: Exact formulation via `erff`.
  - `gelu_tanh`: Tanh approximation.
  - `gelu_tanh_vec4`: 128-bit `float4` vectorized loads/stores (`LDG.E.128` / `STG.E.128`) with a scalar tail loop. Verifies 16-byte pointer alignment (`uintptr_t % 16 == 0`) on both input and output pointers and falls back to the scalar kernel on unaligned slices (e.g., `x[1:]`).
- **Elementwise (`csrc/elementwise.cu`)**: `vector_add` and `relu` (`fmaxf(0.0f, x)`) with 64-bit element indexing.
- **Transformer Block (`cuda_ops/transformer_block.py`)**: Minimal Pre-LN Attention + MLP forward pass supporting both `tiled_matmul` + `softmax` and `use_flash_attention=True`.

## Test Results (Tesla T4)

| Item | Value |
| :--- | :--- |
| GPU | Tesla T4 (Turing, SM 7.5) |
| Driver / CUDA | 580.82.07 / CUDA 13.0 (`nvcc -O3`) |
| Python | 3.13 |
| TF32 | Disabled (`torch.backends.cuda.matmul.allow_tf32 = False`) |
| Timing | 50 warmup iterations, median over 100 timed iterations (`torch.cuda.Event`) |
| `pytest` | **115 / 115 passed** |

## Benchmark Results (Tesla T4, FP32)

### GEMM Optimization Progression (`N x N`)

| Size (`N`) | Naive (GFLOPS / % Peak) | Tiled (GFLOPS / % Peak) | Reg-Blocked (GFLOPS / % Peak) | Vec4 (GFLOPS / % Peak) | SMEM-Padded (GFLOPS / % Peak) | Double-Buffered (GFLOPS / % Peak) | PyTorch cuBLAS (GFLOPS / % Peak) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1024 | 498.6 / 6.16% (4.307 ms) | 781.1 / 9.64% (2.749 ms) | 2970.5 / 36.67% (0.723 ms) | 3755.3 / 46.36% (0.572 ms) | **3855.1 / 47.59% (0.557 ms)** | 3836.7 / 47.37% (0.560 ms) | 4224.4 / 52.15% (0.508 ms) |
| 2048 | 426.1 / 5.26% (40.323 ms) | 645.6 / 7.97% (26.609 ms) | 3287.8 / 40.59% (5.225 ms) | 4036.3 / 49.83% (4.256 ms) | **4120.3 / 50.87% (4.170 ms)** | 4030.7 / 49.76% (4.262 ms) | 3936.4 / 48.60% (4.364 ms) |
| 4096 | 392.5 / 4.85% (350.147 ms) | 540.7 / 6.68% (254.196 ms) | 2910.5 / 35.93% (47.222 ms) | 3410.3 / 42.10% (40.301 ms) | **3546.6 / 43.79% (38.752 ms)** | 3391.8 / 41.87% (40.521 ms) | 3997.8 / 49.36% (34.379 ms) |

![FP32 GEMM Throughput](assets/matmul_gflops.png)

**Analysis:**
- Moving from `16 x 16` shared-memory tiling (`1.38x`–`1.57x` over naive, 6.7%–9.6% of peak) to `8 x 8` 2D register blocking gives a **3.8x–5.4x** speedup over tiled (35.9%–40.6% of peak).
- Adding `float4` loads/stores and `+4`-float bank-conflict-free padding (`smem_padded`) reaches **91.3% of cuBLAS at N=1024**, **104.7% of cuBLAS at N=2048** (1.05x faster), and **88.7% of cuBLAS at N=4096**. This is a **7.7x–9.7x** speedup over naive.

### FlashAttention vs Naive Path & PyTorch SDPA (`B=4, H=8, D=64`, FP32)

| Seq Len (`N`) | Naive (ms) | FlashAttention (ms) | PyTorch SDPA (ms) | Score Matrix Avoided | Speedup vs Naive | % PyTorch SDPA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 128 | 1.985 | 0.186 | 0.070 | 2.00 MiB | **10.67x** | 37.4% |
| 512 | 4.153 | 3.920 | 0.891 | 32.00 MiB | 1.06x | 22.7% |
| 1024 | 15.593 | 15.925 | 3.214 | 128.00 MiB | 0.98x | 20.2% |
| 2048 | 59.113 | 62.886 | 12.463 | 512.00 MiB | 0.94x | 19.8% |

The 10.67x speedup at `N=128` is inflated by the naive path, which loops over heads in Python. A batched baseline is planned (see `docs/RESEARCH_PLAN.md`).

### Memory-Bound Operators (Safe Softmax, Vectorized GELU, ReLU)

Effective bandwidth uses logical DRAM traffic (`2 * numel * 4` bytes).

| Kernel | Shape / Elements | PyTorch (ms) | Custom CUDA (ms) | Custom Eff. BW (GB/s) | PyTorch Eff. BW (GB/s) | % T4 DRAM Peak (Custom) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Safe Softmax | 1024 x 1024 | 0.041 | 0.048 | 174.9 | 204.8 | 54.7% |
| Safe Softmax | 2048 x 2048 | 0.158 | **0.147** | **227.6** | 212.8 | 71.1% |
| Safe Softmax | 4096 x 4096 | 0.672 | 0.899 | 149.4 | 199.9 | 46.7% |
| Safe Softmax (GPT-2) | 64 x 50257 | 0.228 | 0.252 | 102.1 | 113.1 | 31.9% |
| GELU (`float4`) | 1024 x 1024 | 0.039 | 0.039 | **216.5** | 215.0 | 67.7% |
| GELU (`float4`) | 2048 x 2048 | 0.146 | **0.143** | **234.1** | 229.2 | 73.2% |
| GELU (`float4`) | 4096 x 4096 | 0.570 | **0.558** | **240.7** | 235.3 | 75.2% |
| ReLU | 100,000 | 0.0224 | **0.0200** | **39.9** | 35.7 | 12.5% |
| ReLU | 10,000,000 | 0.3461 | **0.3237** | **247.2** | 231.1 | 77.3% |
| ReLU | 100,000,000 | 3.4185 | **3.1979** | **250.2** | 234.0 | 78.2% |

![Memory-Bound Kernel Bandwidth](assets/memory_bandwidth.png)

**Analysis:**
- **GELU (`float4`)** is slightly faster than PyTorch at all three square shapes, reaching 240.7 GB/s (75.2% of the T4's 320 GB/s DRAM peak) at 4096 x 4096.
- **Safe Softmax** is faster than PyTorch only at 2048 x 2048. Its 3-pass structure reads each row from global memory three times, and at 64 x 50257 only 64 blocks run on 40 SMs.
- **ReLU** is faster than PyTorch at all three sizes.

### What I Tried and What Failed (Preliminary, pending Nsight Compute confirmation)

- **Double-buffered GEMM trailed `smem_padded` at every tested size:** 0.5% slower at N=1024, 2.2% at N=2048, and 4.6% at N=4096. Register prefetching plus doubled shared-memory tiles (16.5 KiB) likely raise register pressure and reduce occupancy on Turing. Next step: confirm register counts with `nvcc --ptxas-options=-v` and occupancy with Nsight Compute.
- **Single-pass FlashAttention regressed against naive for N >= 1024:** the 10.67x win at N=128 is mostly removed launch and Python overhead. Beyond N=512, the kernel reaches only 0.94x–0.98x of naive and about 20% of PyTorch SDPA. Likely causes: small `kBr=16` / `kBc=32` tiles, warp-shuffle P·V overhead, and online-softmax rescaling in FP32 without tensor cores.
- **Safe Softmax loses bandwidth on wide rows** (149.4 GB/s at 4096 x 4096) and when launching few blocks (102.1 GB/s at 64 x 50257).

### Roofline Model & Nsight Compute Profiling

- Generate the Tesla T4 FP32 log-log roofline chart (`8.1 TFLOPS` compute peak, `320 GB/s` DRAM peak, `~25.3 FLOP/byte` ridge point):

```bash
python benchmarks/roofline.py --input results.json --out assets/roofline_t4.png
```

- Capture Nsight Compute (`.ncu-rep`) profiles into `profiles/`:

```bash
./scripts/profile_ncu.sh
```

See [profiles/README.md](profiles/README.md) for the Nsight Compute metrics table. It is not yet filled in.

## Build and Usage

Requirements: Python >= 3.9, PyTorch with CUDA support, `nvcc`, and `ninja` (optional, speeds up builds).

```bash
pip install -e . --no-build-isolation
```

Run correctness tests (covers boundary shapes, misaligned `float4` slices, non-contiguous tensors, Softmax overflow/underflow cases, and `TransformerBlock` end-to-end parity):

```bash
pytest -v
```

Run benchmarks, roofline model, and regenerate plots:

```bash
python benchmarks/bench_kernels.py --json results.json
python benchmarks/plot_results.py --input results.json
python benchmarks/roofline.py --input results.json --out assets/roofline_t4.png
```

Minimal Python API:

```python
import torch
import cuda_ops

x = torch.randn(32, 1024, device="cuda", dtype=torch.float32)
y = cuda_ops.gelu(x, approximate="tanh", vectorized=True)
p = cuda_ops.softmax(x)

q = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.float32)
k = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.float32)
v = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.float32)
attn = cuda_ops.flash_attention(q, k, v, is_causal=False)

block = cuda_ops.TransformerBlock(d_model=256, n_heads=4, use_flash_attention=True).cuda()
out = block(torch.randn(2, 64, 256, device="cuda", dtype=torch.float32))
```

## Repository Structure

```text
cuda-transformer-ops/
├── csrc/
│   ├── common.cuh             # Shared check_cuda_launch() helper
│   ├── bindings.cpp           # Single PYBIND11 module exposing all ops
│   ├── matmul.cu              # Naive, Tiled, Reg-Blocked, Vec4, SMEM-Padded, Double-Buffered GEMM
│   ├── softmax.cu             # Block-level shared-memory safe Softmax
│   ├── gelu.cu                # Exact, Tanh, and 128-bit float4 vectorized GELU
│   ├── elementwise.cu         # ReLU and Vector Add
│   └── attention.cu           # FlashAttention-style single-pass online-softmax fused attention
├── cuda_ops/
│   ├── __init__.py            # Python API wrapping cuda_ops._C
│   └── transformer_block.py   # Pre-LN Attention + MLP forward pass chaining custom ops
├── tests/
│   └── test_correctness.py    # pytest suite covering all kernels + TransformerBlock
├── benchmarks/
│   ├── bench_kernels.py       # Warmed-up CUDA Event benchmarks (ms, GFLOPS, GB/s, Attention)
│   ├── plot_results.py        # Matplotlib bar charts saved to assets/
│   ├── roofline.py            # Tesla T4 FP32 log-log roofline chart generator
│   └── profile_target.py      # Single-launch Nsight Compute target driver
├── scripts/
│   ├── profile_ncu.sh         # Nsight Compute capture script (Linux T4)
│   └── profile_ncu.ps1        # Nsight Compute capture script (Windows)
├── profiles/
│   └── README.md              # Nsight Compute metrics summary table & .ncu-rep artifacts
├── assets/                    # Generated PNG benchmark & roofline charts
├── setup.py                   # Compiles extension via `pip install -e .`
└── README.md
```
