# cuda-transformer-ops

FP32 CUDA kernels for core Transformer primitives packaged as an installable PyTorch C++/CUDA extension (`cuda_ops`). Every operator is verified against PyTorch with TF32 disabled (`allow_tf32=False`) and benchmarked using warmed-up CUDA events on an NVIDIA Tesla T4 (Turing SM 7.5, 8.1 TFLOPS FP32 peak, 320 GB/s GDDR6 peak).

## Implemented Kernels

- **GEMM (`csrc/matmul.cu`)**: General `M x K @ K x N` matrix multiplication in two variants:
  - `naive_matmul`: 1 thread per output element, reading `A` and `B` directly from global memory (`2K` global reads per output element).
  - `tiled_matmul`: `16 x 16` shared-memory (`__shared__`) tiling along `K` with zero-padded boundary guards and two `__syncthreads()` barriers per tile step (load-to-compute RAW barrier, compute-to-next-load WAR barrier). Reduces global memory traffic by `16x`.
- **Safe Softmax (`csrc/softmax.cu`)**: Row-wise numerically stable Softmax (`1` block of `256` threads per row, 3-pass shared-memory binary-tree reduction for `row_max`, `sum(exp(x - row_max))`, and normalization). Handles arbitrary leading dimensions and non-power-of-2 row widths, including GPT-2 vocabulary width (`N = 50257`).
- **GELU (`csrc/gelu.cu`)**:
  - `gelu_exact`: Exact formulation via `erff`.
  - `gelu_tanh`: Tanh approximation.
  - `gelu_tanh_vec4`: 128-bit `float4` vectorized loads/stores (`LDG.E.128` / `STG.E.128`) with a scalar tail loop. Verifies 16-byte pointer alignment (`uintptr_t % 16 == 0`) on both input and output pointers and falls back to the scalar kernel on unaligned slices (e.g., `x[1:]`).
- **Elementwise (`csrc/elementwise.cu`)**: `vector_add` and `relu` (`fmaxf(0.0f, x)`) with 64-bit element indexing.
- **Transformer Block (`cuda_ops/transformer_block.py`)**: Minimal Pre-LN Attention + MLP forward pass chaining `tiled_matmul`, `softmax`, `gelu`, and `vector_add`.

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

Run benchmarks and regenerate plots:

```bash
python benchmarks/bench_kernels.py --json results.json
python benchmarks/plot_results.py --input results.json
```

Minimal Python API:

```python
import torch
import cuda_ops

x = torch.randn(32, 1024, device="cuda", dtype=torch.float32)
y = cuda_ops.gelu(x, approximate="tanh", vectorized=True)
p = cuda_ops.softmax(x)

block = cuda_ops.TransformerBlock(d_model=256, n_heads=4).cuda()
out = block(torch.randn(2, 64, 256, device="cuda", dtype=torch.float32))
```

## Repository Structure

```text
cuda-transformer-ops/
├── csrc/
│   ├── common.cuh             # Shared check_cuda_launch() helper
│   ├── bindings.cpp           # Single PYBIND11 module exposing all ops
│   ├── matmul.cu              # Naive + Shared-Memory Tiled GEMM (general M x K x N)
│   ├── softmax.cu             # Block-level shared-memory safe Softmax
│   ├── gelu.cu                # Exact, Tanh, and 128-bit float4 vectorized GELU
│   └── elementwise.cu         # ReLU and Vector Add
├── cuda_ops/
│   ├── __init__.py            # Python API wrapping cuda_ops._C
│   └── transformer_block.py   # Pre-LN Attention + MLP forward pass chaining custom ops
├── tests/
│   └── test_correctness.py    # pytest suite covering all kernels + TransformerBlock
├── benchmarks/
│   ├── bench_kernels.py       # Warmed-up CUDA Event benchmarks (ms, GFLOPS, GB/s)
│   └── plot_results.py        # Matplotlib bar charts saved to assets/
├── assets/                    # Generated PNG benchmark charts
├── setup.py                   # Compiles extension via `pip install -e .`
└── README.md
```
