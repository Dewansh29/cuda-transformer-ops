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

## Benchmark Results (Tesla T4, FP32)

Measured with CUDA 13.0 (`nvcc -O3`), `torch.backends.cuda.matmul.allow_tf32 = False`, 50 warmup iterations, and median over 100 timed iterations via `torch.cuda.Event`.

### Matrix Multiplication (`N x N`)

| Size (`N`) | PyTorch (ms) | Naive CUDA (ms) | Tiled CUDA (ms) | Tiled vs Naive | Tiled GFLOPS | PyTorch GFLOPS | % T4 Peak (Tiled) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1024 | 0.829 | 5.092 | 3.260 | 1.56x | 658.7 | 2591.3 | 8.1% |
| 2048 | 5.346 | 49.741 | 35.570 | 1.40x | 483.0 | 3213.4 | 6.0% |
| 4096 | 44.679 | 386.720 | 264.043 | 1.46x | 520.5 | 3076.2 | 6.4% |

![FP32 GEMM Throughput](assets/matmul_gflops.png)

**Analysis**: Shared-memory tiling gives a 1.40x-1.56x speedup over the naive global-memory kernel, but stalls at 6.0%-8.1% of T4 FP32 peak compared to cuBLAS (`~2.6-3.2` TFLOPS). Because each thread computes only one output element per `16 x 16` tile, the inner loop issues two shared-memory loads per FMA (low register arithmetic intensity and high LDS instruction overhead). Closing the gap to cuBLAS requires 2D register blocking (e.g., `8 x 8` outputs per thread), `float4` global-to-shared loads, shared-memory padding to avoid bank conflicts, and double-buffered prefetching.

### GEMM Optimization Progression (Pending T4 Run)

Run `python benchmarks/bench_kernels.py --json results.json` on the Tesla T4 and populate from `results.json`:

| Size (`N`) | Naive (GFLOPS / % Peak) | Tiled (GFLOPS / % Peak) | Reg-Blocked (GFLOPS / % Peak) | Vec4 (GFLOPS / % Peak) | SMEM-Padded (GFLOPS / % Peak) | Double-Buffered (GFLOPS / % Peak) | PyTorch cuBLAS (GFLOPS / % Peak) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1024 | 421.7 / 5.2% | 658.7 / 8.1% | TBD | TBD | TBD | TBD | 2591.3 / 32.0% |
| 2048 | 345.4 / 4.3% | 483.0 / 6.0% | TBD | TBD | TBD | TBD | 3213.4 / 39.7% |
| 4096 | 355.4 / 4.4% | 520.5 / 6.4% | TBD | TBD | TBD | TBD | 3076.2 / 38.0% |

### FlashAttention vs Naive Path & PyTorch SDPA (`B=4, H=8, D=64`, FP32, Pending T4 Run)

| Seq Len (`N`) | Naive (ms) | FlashAttention (ms) | PyTorch SDPA (ms) | Score Matrix Avoided (MB) | Speedup vs Naive | % PyTorch SDPA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 128 | TBD | TBD | TBD | 2.00 MB | TBD | TBD |
| 512 | TBD | TBD | TBD | 32.00 MB | TBD | TBD |
| 1024 | TBD | TBD | TBD | 128.00 MB | TBD | TBD |
| 2048 | TBD | TBD | TBD | 512.00 MB | TBD | TBD |

### Roofline Model & Nsight Compute Profiling

- Generate the Tesla T4 FP32 log-log roofline chart (`8.1 TFLOPS` compute peak, `320 GB/s` DRAM peak, `~25.3 FLOP/byte` ridge point):

```bash
python benchmarks/roofline.py --input results.json --out assets/roofline_t4.png
```

- Capture Nsight Compute (`.ncu-rep`) profiles into `profiles/`:

```bash
./scripts/profile_ncu.sh
```

See [profiles/README.md](profiles/README.md) for the Nsight Compute metrics table (duration, DRAM throughput, FP32 compute, occupancy, and top warp stall reasons).

## What I Tried and What Failed

*(Populate with concrete Nsight Compute stall observations, failed kernel/tiling experiments, and honest tradeoffs once T4 profiling and benchmarks complete.)*

### Memory-Bound Operators (Safe Softmax, Vectorized GELU, ReLU)

Effective bandwidth is computed from logical DRAM traffic (`2 * numel * 4` bytes for Softmax, GELU, and ReLU).

| Kernel | Shape | PyTorch (ms) | Custom CUDA (ms) | Custom Eff. BW (GB/s) | PyTorch Eff. BW (GB/s) | % T4 DRAM Peak |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Safe Softmax | 1024 x 1024 | 0.043 | 0.072 | 117.0 | 194.9 | 36.6% |
| Safe Softmax | 2048 x 2048 | 0.158 | 0.211 | 159.2 | 212.5 | 49.7% |
| Safe Softmax | 4096 x 4096 | 0.680 | 0.926 | 145.0 | 197.3 | 45.3% |
| Safe Softmax (GPT-2) | 64 x 50257 | 0.227 | 0.379 | 68.0 | 113.5 | 21.2% |
| GELU (`float4`) | 1024 x 1024 | 0.044 | 0.040 | 207.3 | 190.7 | 64.8% |
| GELU (`float4`) | 2048 x 2048 | 0.145 | 0.141 | 237.4 | 230.8 | 74.2% |
| GELU (`float4`) | 4096 x 4096 | 0.569 | 0.555 | 241.6 | 236.0 | 75.5% |

![Memory-Bound Kernel Bandwidth](assets/memory_bandwidth.png)

ReLU scaling (standalone `nvcc` binary without warmup vs warmed PyTorch `torch.relu`):

| Elements (`N`) | Data Moved | Custom CUDA (ms) | Custom CUDA BW | PyTorch Median (ms) | PyTorch BW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 100,000 | 0.8 MB | 0.1719 | 4.65 GB/s | 0.0226 | 35.40 GB/s |
| 10,000,000 | 80 MB | 0.4749 | 168.46 GB/s | 0.3389 | 236.06 GB/s |
| 100,000,000 | 800 MB | 3.2705 | 244.61 GB/s | 3.4640 | 230.95 GB/s |

**Analysis**:
- **GELU (`float4`)** reaches **241.6 GB/s** (75.5% of T4 DRAM peak) at `4096 x 4096`, slightly outperforming PyTorch across all three square shapes by issuing 128-bit memory transactions and keeping compute in registers.
- **Safe Softmax** trails PyTorch because the 3-pass structure reads the input row three times from global memory (max, exp-sum, normalize) and uses `__syncthreads()` across all 8 warps at every tree-reduction step. At `64 x 50257`, launching only 64 thread blocks leaves SMs under-utilized on T4 (40 SMs). Switching to online softmax (`2` passes) and warp-shuffle (`__shfl_down_sync`) reductions would eliminate both the extra DRAM pass and most block barriers.
- **ReLU** at `N = 100,000` in the standalone `nvcc` binary reflects un-warmed CUDA launch latency; at `N = 100,000,000` it saturates DRAM at **244.61 GB/s** (76.4% of T4 peak).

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
