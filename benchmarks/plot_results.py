import argparse
import json
import os
import matplotlib.pyplot as plt
import numpy as np


# Recorded Tesla T4 FP32 baseline (allow_tf32=False, 50 warmup / 100 CUDA-event iters).
DEFAULT_RESULTS = {
    "gpu": "Tesla T4",
    "peak_fp32_gflops": 8100.0,
    "peak_bw_gbs": 320.0,
    "matmul": [
        {
            "n": 1024,
            "naive_gflops": 421.7,
            "tiled_gflops": 658.7,
            "pytorch_gflops": 2591.3,
            "naive_ms": 5.092,
            "tiled_ms": 3.260,
            "pytorch_ms": 0.829,
        },
        {
            "n": 2048,
            "naive_gflops": 345.4,
            "tiled_gflops": 483.0,
            "pytorch_gflops": 3213.4,
            "naive_ms": 49.741,
            "tiled_ms": 35.570,
            "pytorch_ms": 5.346,
        },
        {
            "n": 4096,
            "naive_gflops": 355.4,
            "tiled_gflops": 520.5,
            "pytorch_gflops": 3076.2,
            "naive_ms": 386.720,
            "tiled_ms": 264.043,
            "pytorch_ms": 44.679,
        },
    ],
    "softmax": [
        {"shape": "1024x1024", "cuda_gbs": 117.0, "pytorch_gbs": 194.9},
        {"shape": "2048x2048", "cuda_gbs": 159.2, "pytorch_gbs": 212.5},
        {"shape": "4096x4096", "cuda_gbs": 145.0, "pytorch_gbs": 197.3},
        {"shape": "64x50257", "cuda_gbs": 68.0, "pytorch_gbs": 113.5},
    ],
    "gelu": [
        {"shape": "1024x1024", "cuda_gbs": 207.3, "pytorch_gbs": 190.7},
        {"shape": "2048x2048", "cuda_gbs": 237.4, "pytorch_gbs": 230.8},
        {"shape": "4096x4096", "cuda_gbs": 241.6, "pytorch_gbs": 236.0},
    ],
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#e0e0e0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
        }
    )


def plot_matmul(data: dict, out_path: str) -> None:
    rows = data["matmul"]
    labels = [f"{r['n']}x{r['n']}" for r in rows]
    naive = [r["naive_gflops"] for r in rows]
    tiled = [r["tiled_gflops"] for r in rows]
    pytorch = [r["pytorch_gflops"] for r in rows]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=180)
    b1 = ax.bar(x - width, naive, width, label="Naive CUDA", color="#8c96a0")
    b2 = ax.bar(x, tiled, width, label="Tiled SMEM CUDA (16x16)", color="#2b6cb0")
    b3 = ax.bar(x + width, pytorch, width, label="PyTorch (cuBLAS FP32)", color="#2f855a")

    ax.set_ylabel("Throughput (GFLOPS)")
    ax.set_title(f"FP32 GEMM Throughput on {data['gpu']} (allow_tf32=False)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(pytorch) * 1.18)
    ax.legend(frameon=False, loc="upper left")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_bandwidth(data: dict, out_path: str) -> None:
    peak_bw = data.get("peak_bw_gbs", 320.0)
    sm_rows = data["softmax"]
    ge_rows = data["gelu"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=180, sharey=True)

    for ax, rows, title in [
        (ax1, sm_rows, "Safe Softmax (3-Pass SMEM)"),
        (ax2, ge_rows, "GELU Tanh (128-bit float4)"),
    ]:
        labels = [r["shape"] for r in rows]
        cuda_bw = [r["cuda_gbs"] for r in rows]
        torch_bw = [r["pytorch_gbs"] for r in rows]

        x = np.arange(len(labels))
        width = 0.34
        b1 = ax.bar(x - width / 2, cuda_bw, width, label="Custom CUDA", color="#2b6cb0")
        b2 = ax.bar(x + width / 2, torch_bw, width, label="PyTorch", color="#2f855a")
        ax.axhline(peak_bw, color="#c53030", linestyle="--", linewidth=1.1, label=f"T4 Peak ({peak_bw:.0f} GB/s)")

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, ha="right")
        ax.set_axisbelow(True)
        ax.set_ylim(0, peak_bw * 1.15)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.0f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax1.set_ylabel("Effective Memory Bandwidth (GB/s)")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.suptitle(f"Memory-Bound Kernels vs {data['gpu']} DRAM Peak", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark PNG charts into assets/")
    parser.add_argument("--input", type=str, default="", help="Optional JSON file from bench_kernels.py")
    parser.add_argument("--out-dir", type=str, default="assets")
    args = parser.parse_args()

    data = DEFAULT_RESULTS
    if args.input:
        with open(args.input, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        data = {
            **DEFAULT_RESULTS,
            **loaded,
        }

    os.makedirs(args.out_dir, exist_ok=True)
    _configure_style()

    matmul_png = os.path.join(args.out_dir, "matmul_gflops.png")
    bw_png = os.path.join(args.out_dir, "memory_bandwidth.png")
    plot_matmul(data, matmul_png)
    plot_bandwidth(data, bw_png)
    print(f"Wrote {matmul_png} and {bw_png}")


if __name__ == "__main__":
    main()
