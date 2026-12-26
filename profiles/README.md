# Nsight Compute (`ncu`) Profiles (Tesla T4)

Run `./scripts/profile_ncu.sh` (Linux T4) or `.\scripts\profile_ncu.ps1` (Windows) from the repo root to capture `.ncu-rep` files for every kernel using `benchmarks/profile_target.py` (`--profile-from-start off` after warmup).

After profiling on the Tesla T4, record the extracted Nsight Compute metrics below and commit the `.ncu-rep` files and UI screenshots in this directory.

| Kernel | Shape | Duration (ms) | DRAM Throughput (% Peak / GB/s) | FP32 Compute (% Peak / GFLOP/s) | Achieved Occupancy (%) | Top Warp Stall Reason | Bottleneck Class |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `naive_matmul` | `2048x2048` | TBD | TBD | TBD | TBD | TBD | Memory / Latency |
| `tiled_matmul` | `2048x2048` | TBD | TBD | TBD | TBD | TBD | SMEM / Instruction Overhead |
| `reg_blocked_matmul` | `2048x2048` | TBD | TBD | TBD | TBD | TBD | TBD |
| `vec4_matmul` | `2048x2048` | TBD | TBD | TBD | TBD | TBD | TBD |
| `smem_padded_matmul` | `2048x2048` | TBD | TBD | TBD | TBD | TBD | TBD |
| `double_buffered_matmul` | `2048x2048` | TBD | TBD | TBD | TBD | TBD | TBD |
| `softmax` | `2048x2048` | TBD | TBD | TBD | TBD | TBD | Memory-Bound (3 passes) |
| `gelu` (tanh, vectorized) | `2048x2048` | TBD | TBD | TBD | TBD | TBD | Memory-Bound |
| `flash_attention` | `4x8x2048x64` | TBD | TBD | TBD | TBD | TBD | TBD |

