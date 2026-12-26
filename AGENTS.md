# Project Context & Pre-Computed Analysis (`cuda-transformer-ops`)

A complete, pre-computed analysis of this repository is stored in [`agent.d/`](agent.d/):

- [`01-architecture-and-build.md`](agent.d/01-architecture-and-build.md) — Directory layout, `setup.py` build flags, call flow, cross-cutting invariants/gotchas, and checklist for adding ops.
- [`02-cuda-kernels.md`](agent.d/02-cuda-kernels.md) — Detailed specs for `common.cuh`, `bindings.cpp`, `elementwise.cu`, `matmul.cu`, `softmax.cu`, and `gelu.cu`.
- [`03-python-api-and-transformer.md`](agent.d/03-python-api-and-transformer.md) — `cuda_ops/__init__.py` public API and `cuda_ops/transformer_block.py` (`_linear`, `TransformerBlock`).
- [`04-tests-and-benchmarks.md`](agent.d/04-tests-and-benchmarks.md) — `tests/test_correctness.py`, `benchmarks/bench_kernels.py`, `benchmarks/plot_results.py`, and T4 baseline numbers.

**Rule for future turns**: Consult the relevant file(s) in `agent.d/` instead of re-reading the entire project from scratch, and keep `agent.d/` updated whenever you change architecture, kernels, APIs, or tests.

## Quick Reference Map

- **Repo layout**: The git repo root is the project root (with `setup.py`, `csrc/`, `cuda_ops/`, `tests/`, `benchmarks/`).
- **Build**: `pip install -e . --no-build-isolation` (builds `cuda_ops._C` from `csrc/bindings.cpp`, `elementwise.cu`, `matmul.cu`, `softmax.cu`, `gelu.cu`, `attention.cu` with `-O3` nvcc and `/O2` MSVC on Windows).
- **Test**: `pytest -v` (skips if no CUDA; `disable_tf32` autouse fixture).
- **Key invariants**:
  - All ops strictly require **FP32 (`torch::kFloat32`) CUDA** tensors and call `.contiguous()` on inputs.
  - `vector_add` requires identical shapes (no broadcasting).
  - All `matmul` variants (`naive`, `tiled`, `reg_blocked`, `vec4`, `smem_padded`, `double_buffered`) require **2D** tensors; `vec4`+ variants check `K % 4 == 0`, `N % 4 == 0`, and 16-byte pointer alignment and fall back to scalar loads/stores when unaligned.
  - `flash_attention` supports 3D `(BH, N, D)` or 4D `(B, H, N, D)` FP32 CUDA tensors with `1 <= D <= 128` (`kBr=16, kBc=32`, single-pass online softmax + warp shuffles, `is_causal` optional).
  - `softmax` uses 1 block of `256` threads per row (power-of-2 required for tree reduction) and 3 global passes.
  - `gelu_tanh_vec4` checks 16-byte alignment on both input and output pointers and falls back to scalar `gelu_tanh_kernel` if unaligned.
  - Custom ops have **no `autograd.Function` backward pass** (forward-only).

