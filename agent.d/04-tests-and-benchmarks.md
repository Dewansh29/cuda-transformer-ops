# Tests (`tests/`) & Benchmarks (`benchmarks/`, `assets/`)

## 1. Correctness Suite (`tests/test_correctness.py`)

Run with: `pytest -v` (requires compiled `cuda_ops._C` and CUDA GPU; skipped if `not torch.cuda.is_available()`).

- **Fixture `disable_tf32` (`autouse=True`)**: Disables `torch.backends.cuda.matmul.allow_tf32` and `torch.backends.cudnn.allow_tf32` for full FP32 reference parity, restoring values in `finally`.
- **Coverage**:
  - `test_vector_add` + `test_vector_add_non_contiguous`: shapes `(0,), (1,), (255,), (256,), (1024,), (37, 513), (4, 16, 128)` and `.t()`; `atol=1e-6, rtol=1e-6`.
  - `test_relu` + `test_relu_non_contiguous_and_boundaries`: shapes `(0,), (3,), (257,), (100_000,), (19, 37), (8, 64, 128)`, boundary floats `[-1e6, -1e-7, -0.0, 0.0, 1e-7, 1e6]`, and `.t()`; exact `atol=0.0, rtol=0.0`.
  - `test_matmul` + `test_matmul_non_contiguous_and_unaligned`: tests all 6 variants (`naive`, `tiled`, `reg_blocked`, `vec4`, `smem_padded`, `double_buffered`) on `(64,64,64)`, `(256,256,256)`, `(17,35,29)`, `(133,19,131)`, `(128,512,64)`, `(1,64,1)`, `(0,16,8)`, `(8,0,8)`, `.t()`, and misaligned slices; `atol=1e-4, rtol=1e-4`.
  - `test_softmax`: `(32,128)`, `(256,256)`, `(19,13)`, `(16,50257)`, `(4,16,64)`, `+1000.0`, `-1000.0`, uniform `-5.0`, empty `(0,16)`; `atol=1e-6, rtol=1e-5`.
  - `test_gelu`: modes `("none", False)`, `("tanh", False)`, `("tanh", True)` across `(3,)`, misaligned slice `(1025,)[1:]`, `(37,513)`, `(4,128,768)`, `(64,128).t()`, extremes `[-50, 50]`, empty; `atol=1e-6, rtol=1e-5`.
  - `test_transformer_block`: parametrized over `use_flash_attention=[False, True]` on `TransformerBlock(d_model=64, n_heads=4, mlp_ratio=4)` with `(2, 33, 64)` against `_reference_transformer_block`; `atol=1e-4, rtol=1e-4`.
  - `test_flash_attention` + `test_flash_attention_cross_noncontig_and_scale`: compares `cuda_ops.flash_attention` against `F.scaled_dot_product_attention` across `is_causal=[False, True]`, `(2,4,128,64)`, `(1,2,64,128)`, `(2,4,33,16)`, `(2,3,77,48)`, `(1,2,19,37)`, `(1,2,1025,64)`, `(1,1,2048,64)`, empty shapes, cross-attention non-contiguous `N_q != N_kv` with explicit `scale`, and 3D large-magnitude stability; `atol=1e-4, rtol=1e-4`.

---

## 2. Benchmarks (`benchmarks/bench_kernels.py` & `benchmarks/plot_results.py`)

### `benchmarks/bench_kernels.py`
- CLI: `python benchmarks/bench_kernels.py [--warmup 50] [--iters 100] [--attn-batch 4] [--attn-heads 8] [--attn-dim 64] [--json results.json]`
- Timing: `benchmark_fn` runs `warmup` calls + `torch.cuda.synchronize()`, then `iters` CUDA Event pairs (`torch.cuda.Event(enable_timing=True)`), returning `statistics.median(times_ms)`.
- Disables TF32 (`allow_tf32 = False`).
- Suites:
  - MatMul (`N in [1024, 2048, 4096]`): `naive`, `tiled`, `reg_blocked`, `vec4`, `smem_padded`, `double_buffered`, and `torch.matmul` (`flops = 2 * N^3`, `% T4 Peak` vs `8100.0` GFLOPS).
  - Softmax (`(1024,1024), (2048,2048), (4096,4096), (64,50257)`): logical `bytes_moved = 2 * M * N * 4`.
  - GELU Tanh `float4` (`(1024,1024), (2048,2048), (4096,4096)`): `bytes_moved = 2 * M * N * 4`.
  - ReLU (`N in [100_000, 10_000_000, 100_000_000]`): `bytes_moved = 2 * N * 4`.
  - Attention (`seq_len in [128, 512, 1024, 2048]`): naive (`tiled_matmul` + `softmax` + `tiled_matmul`), `cuda_ops.flash_attention`, and `F.scaled_dot_product_attention`, reporting latency, `B*H*N*N*4` score bytes avoided, speedup vs naive, and `% PyTorch SDPA`.

### `benchmarks/plot_results.py`
- CLI: `python benchmarks/plot_results.py [--input results.json] [--out-dir assets]`
- Holds `DEFAULT_RESULTS` (recorded Tesla T4 FP32 baseline: `8100.0` GFLOPS FP32 peak, `320.0` GB/s DRAM peak) and generates:
  - `assets/matmul_gflops.png` (Naive vs Tiled SMEM 16x16 vs PyTorch cuBLAS FP32)
  - `assets/memory_bandwidth.png` (Safe Softmax & GELU Tanh `float4` vs PyTorch and 320 GB/s peak line)

### `benchmarks/roofline.py`
- CLI: `python benchmarks/roofline.py [--input results.json] [--out assets/roofline_t4.png]`
- Plots log-log FP32 Roofline for Tesla T4 (`8100.0` GFLOP/s compute peak, `320.0` GB/s DRAM peak, `~25.3` FLOP/byte ridge point) using either `results.json` or `DEFAULT_RESULTS`.
- Arithmetic intensity models: GEMM `2*N^3 / (3*N^2*4)`, Softmax `5*M*N / (2*M*N*4)`, GELU `9*M*N / (2*M*N*4)`, ReLU `N / (2*N*4)`, FlashAttention/SDPA `(4*B*H*N^2*D + 5*B*H*N^2) / (4*B*H*N*D*4)`.

### `benchmarks/profile_target.py`, `scripts/profile_ncu.sh`, `scripts/profile_ncu.ps1`, `profiles/README.md`
- `profile_target.py`: Warms up and calls `cudaProfilerStart()` / `cudaProfilerStop()` around a single launch of `--op <kernel>` so `ncu --profile-from-start off --set full` captures `.ncu-rep` files into `profiles/` without profiling warmup loops.

### Recorded Baseline Highlights (Tesla T4, CUDA 13.0, FP32)
- **Tiled MatMul**: 658.7 GFLOPS (`N=1024`, 8.1% peak), 483.0 (`N=2048`), 520.5 (`N=4096`); ~1.40x-1.56x faster than Naive, ~5-6x slower than PyTorch cuBLAS.
- **GELU (`float4`)**: 207.3 / 237.4 / 241.6 GB/s (up to 75.5% DRAM peak), slightly faster than PyTorch (`190.7 / 230.8 / 236.0` GB/s).
- **Safe Softmax**: 117.0 / 159.2 / 145.0 / 68.0 GB/s (trails PyTorch `194.9 / 212.5 / 197.3 / 113.5` GB/s due to 3 DRAM passes, block-wide reductions, and small grid on `64x50257`).

