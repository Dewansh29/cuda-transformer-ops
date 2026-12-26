import argparse
import json
import math
import statistics
import torch
import torch.nn.functional as F

import cuda_ops

T4_PEAK_FP32_GFLOPS = 8100.0


def _naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    bsz, n_heads, seq_len, head_dim = q.shape
    q_bh = q.reshape(-1, seq_len, head_dim)
    k_bh = k.reshape(-1, seq_len, head_dim)
    v_bh = v.reshape(-1, seq_len, head_dim)

    out_heads = []
    for i in range(q_bh.shape[0]):
        scores = cuda_ops.tiled_matmul(q_bh[i], k_bh[i].t()) * scale
        probs = cuda_ops.softmax(scores)
        out_heads.append(cuda_ops.tiled_matmul(probs, v_bh[i]))
    return torch.stack(out_heads, dim=0).view(bsz, n_heads, seq_len, head_dim)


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


def run_benchmarks(
    warmup: int,
    iters: int,
    attn_batch: int = 4,
    attn_heads: int = 8,
    attn_dim: int = 64,
) -> dict:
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
        "attention": [],
    }

    matmul_sizes = [1024, 2048, 4096]
    matmul_variants = [
        ("naive", cuda_ops.naive_matmul),
        ("tiled", cuda_ops.tiled_matmul),
        ("reg_blocked", cuda_ops.reg_blocked_matmul),
        ("vec4", cuda_ops.vec4_matmul),
        ("smem_padded", cuda_ops.smem_padded_matmul),
        ("double_buffered", cuda_ops.double_buffered_matmul),
    ]

    print("### MatMul Progression (N x N)")
    print(
        f"{'N':<6} | {'Variant':<16} | {'Time (ms)':>10} | {'GFLOPS':>10} | {'% T4 Peak':>10}"
    )
    print("-" * 64)

    for n in matmul_sizes:
        a = torch.randn(n, n, device="cuda", dtype=torch.float32)
        b = torch.randn(n, n, device="cuda", dtype=torch.float32)
        flops = 2.0 * (n ** 3)

        t_torch = benchmark_fn(torch.matmul, a, b, warmup=warmup, iters=iters)
        gflops_torch = flops / (t_torch * 1e6)
        pct_torch = 100.0 * gflops_torch / T4_PEAK_FP32_GFLOPS

        row = {
            "n": n,
            "pytorch_ms": round(t_torch, 4),
            "pytorch_gflops": round(gflops_torch, 1),
            "pytorch_pct_peak": round(pct_torch, 2),
        }

        for name, fn in matmul_variants:
            t_ms = benchmark_fn(fn, a, b, warmup=warmup, iters=iters)
            gflops = flops / (t_ms * 1e6)
            pct = 100.0 * gflops / T4_PEAK_FP32_GFLOPS
            row[f"{name}_ms"] = round(t_ms, 4)
            row[f"{name}_gflops"] = round(gflops, 1)
            row[f"{name}_pct_peak"] = round(pct, 2)
            print(f"{n:<6} | {name:<16} | {t_ms:>10.3f} | {gflops:>10.1f} | {pct:>9.2f}%")

        print(
            f"{n:<6} | {'pytorch_cublas':<16} | {t_torch:>10.3f} | {gflops_torch:>10.1f} | {pct_torch:>9.2f}%"
        )
        print("-" * 64)
        results["matmul"].append(row)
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

    print(
        f"\n### Fused Attention (B={attn_batch}, H={attn_heads}, D={attn_dim}, FP32)"
    )
    print(
        f"{'SeqLen':<8} | {'Naive (ms)':>10} | {'Flash (ms)':>10} | {'SDPA (ms)':>10} | "
        f"{'Score Avoided':>13} | {'vs Naive':>8} | {'% SDPA':>8}"
    )
    print("-" * 82)

    scale = 1.0 / math.sqrt(attn_dim)
    for seq_len in [128, 512, 1024, 2048]:
        q = torch.randn(attn_batch, attn_heads, seq_len, attn_dim, device="cuda", dtype=torch.float32)
        k = torch.randn(attn_batch, attn_heads, seq_len, attn_dim, device="cuda", dtype=torch.float32)
        v = torch.randn(attn_batch, attn_heads, seq_len, attn_dim, device="cuda", dtype=torch.float32)

        t_naive = benchmark_fn(_naive_attention, q, k, v, scale, warmup=warmup, iters=iters)
        t_flash = benchmark_fn(cuda_ops.flash_attention, q, k, v, warmup=warmup, iters=iters)
        t_sdpa = benchmark_fn(F.scaled_dot_product_attention, q, k, v, warmup=warmup, iters=iters)

        score_bytes = attn_batch * attn_heads * seq_len * seq_len * 4
        score_mb = score_bytes / (1024.0 * 1024.0)
        speedup_vs_naive = t_naive / t_flash
        pct_sdpa = 100.0 * (t_sdpa / t_flash)

        print(
            f"{seq_len:<8} | {t_naive:>10.3f} | {t_flash:>10.3f} | {t_sdpa:>10.3f} | "
            f"{score_mb:>10.2f} MB | {speedup_vs_naive:>7.2f}x | {pct_sdpa:>7.1f}%"
        )
        results["attention"].append(
            {
                "batch": attn_batch,
                "heads": attn_heads,
                "seq_len": seq_len,
                "head_dim": attn_dim,
                "naive_ms": round(t_naive, 4),
                "flash_ms": round(t_flash, 4),
                "sdpa_ms": round(t_sdpa, 4),
                "score_matrix_bytes_avoided": score_bytes,
                "score_matrix_mb_avoided": round(score_mb, 2),
                "speedup_vs_naive": round(speedup_vs_naive, 2),
                "pct_pytorch_sdpa": round(pct_sdpa, 1),
            }
        )
        del q, k, v
        torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark custom CUDA kernels against PyTorch")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--attn-batch", type=int, default=4)
    parser.add_argument("--attn-heads", type=int, default=8)
    parser.add_argument("--attn-dim", type=int, default=64)
    parser.add_argument("--json", type=str, default="", help="Optional path to save JSON results")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device not detected.")

    results = run_benchmarks(
        warmup=args.warmup,
        iters=args.iters,
        attn_batch=args.attn_batch,
        attn_heads=args.attn_heads,
        attn_dim=args.attn_dim,
    )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {args.json}")


if __name__ == "__main__":
    main()
