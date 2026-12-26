# Architecture, Build System, and Cross-Cutting Invariants

## 1. Repository & Workspace Layout

Note the nested workspace structure:
- Workspace root: `d:\Downloads\cuda-transformer-ops-main\`
- Project root: `d:\Downloads\cuda-transformer-ops-main\cuda-transformer-ops-main\` (contains `setup.py`, `README.md`, `csrc/`, `cuda_ops/`, `tests/`, `benchmarks/`, `assets/`, `.gitignore`).
- No `.git` directory is present in the workspace.

```text
cuda-transformer-ops-main/
├── .gitignore
├── README.md
├── setup.py                       # Builds PyTorch C++/CUDA extension `cuda_ops._C`
├── agent.d/                       # Persistent project analysis for AI agents
├── assets/
│   ├── matmul_gflops.png          # Generated FP32 GEMM throughput chart
│   └── memory_bandwidth.png       # Generated Softmax/GELU bandwidth chart
├── benchmarks/
│   ├── bench_kernels.py           # Warmed CUDA Event benchmarks -> stdout / JSON
│   ├── plot_results.py            # Generates PNG charts in assets/
│   ├── roofline.py                # Tesla T4 FP32 log-log roofline chart generator
│   └── profile_target.py          # Single-launch Nsight Compute profiling target
├── profiles/
│   └── README.md                  # Nsight Compute metrics summary table & .ncu-rep artifacts
├── scripts/
│   ├── profile_ncu.sh             # Nsight Compute capture script (Linux T4)
│   └── profile_ncu.ps1            # Nsight Compute capture script (Windows)
├── csrc/
│   ├── common.cuh                 # check_cuda_launch() helper
│   ├── bindings.cpp               # PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
│   ├── elementwise.cu             # vector_add, relu
│   ├── matmul.cu                  # naive, tiled, reg_blocked, vec4, smem_padded, double_buffered
│   ├── softmax.cu                 # 3-pass row-wise safe softmax
│   ├── gelu.cu                    # gelu_exact, gelu_tanh, gelu_tanh_vec4
│   └── attention.cu               # FlashAttention-style single-pass online-softmax fused attention
├── cuda_ops/
│   ├── __init__.py                # Public Python API wrapping cuda_ops._C
│   └── transformer_block.py       # Pre-LN Attention + MLP TransformerBlock
└── tests/
    └── test_correctness.py        # pytest correctness suite (CUDA required)
```

## 2. Build System (`setup.py`)

- **Package**: `cuda-transformer-ops` v`0.1.0`, `python_requires=">=3.9"`.
- **Packages discovered**: `find_packages(include=["cuda_ops", "cuda_ops.*"])`.
- **Extension module**: `CUDAExtension(name="cuda_ops._C", ...)`
  - Sources: `csrc/bindings.cpp`, `csrc/elementwise.cu`, `csrc/matmul.cu`, `csrc/softmax.cu`, `csrc/gelu.cu`, `csrc/attention.cu`.
  - Include dirs: `csrc/`.
  - Compiler flags:
    - Host C++ (`cxx`): `["/O2"]` on Windows (`os.name == "nt"`), `["-O3"]` on POSIX.
    - NVCC (`nvcc`): `["-O3"]`.
- **Build command** (run from `cuda-transformer-ops-main/`):
  - `pip install -e . --no-build-isolation`
  - Any edit to `csrc/*` requires rebuilding the extension (`pip install -e . --no-build-isolation`) before Python/pytest picks up changes.

## 3. Data & Call Flow

```text
User / TransformerBlock (Python)
  └─> cuda_ops/__init__.py (API normalization & option dispatch)
        └─> cuda_ops._C (pybind11 module in csrc/bindings.cpp)
              └─> *_cuda() host wrappers in csrc/*.cu
                    ├─ TORCH_CHECK guards (CUDA, device, float32, shape/dim)
                    ├─ c10::cuda::CUDAGuard device_guard
                    ├─ .contiguous() normalization
                    ├─ empty-tensor fast return
                    └─ kernel<<<grid, block, [smem]>>>(...) + check_cuda_launch()
```

## 4. Cross-Cutting Invariants & Gotchas

1. **FP32 CUDA only**: Every C++ wrapper checks `is_cuda()` and `dtype() == torch::kFloat32`. CPU tensors and FP16/BF16/FP64 tensors are rejected.
2. **Contiguity copies**: Every C++ entrypoint calls `.contiguous()` on inputs. Non-contiguous views (like `weight.t()` or `bias.expand_as(y)` in `TransformerBlock`) allocate a contiguous temporary on device per call.
3. **No broadcasting in `vector_add`**: `vector_add_cuda` enforces `a.sizes() == b.sizes()`. Callers must expand tensors explicitly before calling.
4. **2D-only MatMul**: `naive_matmul_cuda` and `tiled_matmul_cuda` enforce `dim() == 2`. Batched 3D GEMM is not implemented in C++; `TransformerBlock` loops over `bsz * n_heads` in Python.
5. **Forward-only (no Autograd)**: `cuda_ops._C` functions are raw `torch::Tensor` pybind11 ops without `torch.autograd.Function` backward definitions. Gradients do not flow through custom kernels.
6. **Launch error checking**: `check_cuda_launch()` calls `cudaGetLastError()` (catches invalid grid/block config synchronously; asynchronous device faults surface at the next CUDA sync).
7. **Index / grid limits**:
   - `elementwise.cu` & `gelu.cu` use `int64_t` element indices inside kernels, but cast `blocks` to `int` on host.
   - `matmul.cu` casts `M`, `K`, `N` to `int` on host and uses `(int64_t)` inside indexing arithmetic.
   - `softmax.cu` casts row count `M` to `unsigned int` for `gridDim.x`.
8. **TF32**: Tests and benchmarks explicitly set `allow_tf32 = False` on `torch.backends.cuda.matmul` and `torch.backends.cudnn` so PyTorch reference runs full FP32.

## 5. Checklist for Adding a New Kernel / Op

1. Implement the `__global__` kernel and `<op>_cuda(...)` host wrapper in `csrc/<module>.cu` (include `"common.cuh"`, `<c10/cuda/CUDAGuard.h>`, use `TORCH_CHECK`, `CUDAGuard`, `.contiguous()`, empty-input check, `check_cuda_launch()`).
2. If creating a new `.cu` file, add it to `sources` in `setup.py`.
3. Forward-declare `<op>_cuda` and bind it with `m.def(...)` in `csrc/bindings.cpp`.
4. Add a typed Python wrapper function in `cuda_ops/__init__.py` and export it in `__all__`.
5. Add unit tests (including empty, non-contiguous, misaligned/boundary shapes) in `tests/test_correctness.py`.
6. Optionally add benchmark cases in `benchmarks/bench_kernels.py`.
7. Rebuild extension (`pip install -e . --no-build-isolation`) and run `pytest -v`.

