import argparse
import json
import statistics
import torch
import torch.nn.functional as F

import cuda_ops


def benchmark_fn(fn, *args, warmup: int = 50, iters: int = 100) -> float:
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        starts[i].record()
        fn(*args)
        ends[i].record()
    torch.cuda.synchronize()

    times_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return statistics.median(times_ms)


def run_benchmarks(warmup: int, iters: int) -> dict:
    # Disable TF32 so PyTorch runs full FP32 when compared against custom FP32 kernels.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} (FP32, allow_tf32=False, warmup={warmup}, iters={iters})\n")

    results = {
        "gpu": gpu_name,
        "warmup": warmup,
        "iters": iters,
        "matmul": [],
        "softmax": [],
        "gelu": [],
        "relu": [],
    }

    matmul_sizes = [1024, 2048, 4096]
    print("### MatMul (N x N)")
    print(f"{'N':<8} | {'PyTorch (ms)':>12} | {'Naive (ms)':>10} | {'Tiled (ms)':>10} | {'Tiled/Naive':>11} | {'Tiled GFLOPS':>12} | {'PyTorch GFLOPS':>14}")
    print("-" * 92)

    for n in matmul_sizes:
        a = torch.randn(n, n, device="cuda", dtype=torch.float32)
        b = torch.randn(n, n, device="cuda", dtype=torch.float32)

        t_torch = benchmark_fn(torch.matmul, a, b, warmup=warmup, iters=iters)
        t_naive = benchmark_fn(cuda_ops.naive_matmul, a, b, warmup=warmup, iters=iters)
        t_tiled = benchmark_fn(cuda_ops.tiled_matmul, a, b, warmup=warmup, iters=iters)

        flops = 2.0 * (n ** 3)
        gflops_torch = flops / (t_torch * 1e6)
        gflops_naive = flops / (t_naive * 1e6)
        gflops_tiled = flops / (t_tiled * 1e6)
        speedup = t_naive / t_tiled

        print(
            f"{n:<8} | {t_torch:>12.3f} | {t_naive:>10.3f} | {t_tiled:>10.3f} | "
            f"{speedup:>10.2f}x | {gflops_tiled:>12.1f} | {gflops_torch:>14.1f}"
        )
        results["matmul"].append(
            {
                "n": n,
                "pytorch_ms": round(t_torch, 4),
                "naive_ms": round(t_naive, 4),
                "tiled_ms": round(t_tiled, 4),
                "pytorch_gflops": round(gflops_torch, 1),
                "naive_gflops": round(gflops_naive, 1),
                "tiled_gflops": round(gflops_tiled, 1),
            }
        )
        del a, b
        torch.cuda.empty_cache()

    print("\n### Safe Softmax")
    print(f"{'Shape':<14} | {'PyTorch (ms)':>12} | {'CUDA (ms)':>10} | {'PyTorch GB/s':>12} | {'CUDA GB/s':>10}")
    print("-" * 70)

    softmax_shapes = [(1024, 1024), (2048, 2048), (4096, 4096), (64, 50257)]
    for m, n in softmax_shapes:
        x = torch.randn(m, n, device="cuda", dtype=torch.float32)
        bytes_moved = 2.0 * m * n * 4.0

        t_torch = benchmark_fn(lambda t: torch.softmax(t, dim=-1), x, warmup=warmup, iters=iters)
        t_cuda = benchmark_fn(cuda_ops.softmax, x, warmup=warmup, iters=iters)
        bw_torch = bytes_moved / (t_torch * 1e6)
        bw_cuda = bytes_moved / (t_cuda * 1e6)

        shape_str = f"{m}x{n}"
        print(f"{shape_str:<14} | {t_torch:>12.3f} | {t_cuda:>10.3f} | {bw_torch:>12.1f} | {bw_cuda:>10.1f}")
        results["softmax"].append(
            {
                "shape": shape_str,
                "pytorch_ms": round(t_torch, 4),
                "cuda_ms": round(t_cuda, 4),
                "pytorch_gbs": round(bw_torch, 1),
                "cuda_gbs": round(bw_cuda, 1),
            }
        )
        del x
        torch.cuda.empty_cache()

    print("\n### GELU (Tanh, float4)")
    print(f"{'Shape':<14} | {'PyTorch (ms)':>12} | {'CUDA (ms)':>10} | {'PyTorch GB/s':>12} | {'CUDA GB/s':>10}")
    print("-" * 70)

    gelu_shapes = [(1024, 1024), (2048, 2048), (4096, 4096)]
    for m, n in gelu_shapes:
        x = torch.randn(m, n, device="cuda", dtype=torch.float32)
        bytes_moved = 2.0 * m * n * 4.0

        t_torch = benchmark_fn(lambda t: F.gelu(t, approximate="tanh"), x, warmup=warmup, iters=iters)
        t_cuda = benchmark_fn(lambda t: cuda_ops.gelu(t, approximate="tanh", vectorized=True), x, warmup=warmup, iters=iters)
        bw_torch = bytes_moved / (t_torch * 1e6)
        bw_cuda = bytes_moved / (t_cuda * 1e6)

        shape_str = f"{m}x{n}"
        print(f"{shape_str:<14} | {t_torch:>12.3f} | {t_cuda:>10.3f} | {bw_torch:>12.1f} | {bw_cuda:>10.1f}")
        results["gelu"].append(
            {
                "shape": shape_str,
                "pytorch_ms": round(t_torch, 4),
                "cuda_ms": round(t_cuda, 4),
                "pytorch_gbs": round(bw_torch, 1),
                "cuda_gbs": round(bw_cuda, 1),
            }
        )
        del x
        torch.cuda.empty_cache()

    print("\n### ReLU")
    print(f"{'Elements':<14} | {'PyTorch (ms)':>12} | {'CUDA (ms)':>10} | {'PyTorch GB/s':>12} | {'CUDA GB/s':>10}")
    print("-" * 70)

    for n in [100_000, 10_000_000, 100_000_000]:
        x = torch.randn(n, device="cuda", dtype=torch.float32)
        bytes_moved = 2.0 * n * 4.0

        t_torch = benchmark_fn(torch.relu, x, warmup=warmup, iters=iters)
        t_cuda = benchmark_fn(cuda_ops.relu, x, warmup=warmup, iters=iters)
        bw_torch = bytes_moved / (t_torch * 1e6)
        bw_cuda = bytes_moved / (t_cuda * 1e6)

        print(f"{n:<14,} | {t_torch:>12.4f} | {t_cuda:>10.4f} | {bw_torch:>12.1f} | {bw_cuda:>10.1f}")
        results["relu"].append(
            {
                "n": n,
                "pytorch_ms": round(t_torch, 4),
                "cuda_ms": round(t_cuda, 4),
                "pytorch_gbs": round(bw_torch, 1),
                "cuda_gbs": round(bw_cuda, 1),
            }
        )
        del x
        torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark custom CUDA kernels against PyTorch")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--json", type=str, default="", help="Optional path to save JSON results")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device not detected.")

    results = run_benchmarks(warmup=args.warmup, iters=args.iters)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {args.json}")


if __name__ == "__main__":
    main()
