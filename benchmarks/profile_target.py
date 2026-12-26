import argparse
import torch

import cuda_ops


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-kernel profiling target for Nsight Compute (`ncu --profile-from-start off`)"
    )
    parser.add_argument(
        "--op",
        required=True,
        choices=[
            "naive_matmul",
            "tiled_matmul",
            "reg_blocked_matmul",
            "vec4_matmul",
            "smem_padded_matmul",
            "double_buffered_matmul",
            "softmax",
            "gelu",
            "flash_attention",
        ],
    )
    parser.add_argument("--size", type=int, default=2048, help="Matrix / square dim N")
    parser.add_argument("--seq-len", type=int, default=2048, help="Sequence length for flash_attention")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA device not detected.")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.op in {
        "naive_matmul",
        "tiled_matmul",
        "reg_blocked_matmul",
        "vec4_matmul",
        "smem_padded_matmul",
        "double_buffered_matmul",
    }:
        a = torch.randn(args.size, args.size, device="cuda", dtype=torch.float32)
        b = torch.randn(args.size, args.size, device="cuda", dtype=torch.float32)
        fn = getattr(cuda_ops, args.op)
        call = lambda: fn(a, b)
    elif args.op == "softmax":
        x = torch.randn(args.size, args.size, device="cuda", dtype=torch.float32)
        call = lambda: cuda_ops.softmax(x)
    elif args.op == "gelu":
        x = torch.randn(args.size, args.size, device="cuda", dtype=torch.float32)
        call = lambda: cuda_ops.gelu(x, approximate="tanh", vectorized=True)
    else:
        q = torch.randn(4, 8, args.seq_len, 64, device="cuda", dtype=torch.float32)
        k = torch.randn(4, 8, args.seq_len, 64, device="cuda", dtype=torch.float32)
        v = torch.randn(4, 8, args.seq_len, 64, device="cuda", dtype=torch.float32)
        call = lambda: cuda_ops.flash_attention(q, k, v)

    for _ in range(args.warmup):
        call()
    torch.cuda.synchronize()

    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    call()
    torch.cuda.synchronize()
    cudart.cudaProfilerStop()


if __name__ == "__main__":
    main()

