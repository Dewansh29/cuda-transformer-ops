import argparse
import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    from benchmarks.plot_results import DEFAULT_RESULTS
except ImportError:
    from plot_results import DEFAULT_RESULTS

T4_PEAK_FP32_GFLOPS = 8100.0
T4_PEAK_DRAM_GBS = 320.0
T4_RIDGE_POINT = T4_PEAK_FP32_GFLOPS / T4_PEAK_DRAM_GBS  # ~25.3125 FLOP/byte


def _parse_shape(shape_str: str) -> Tuple[int, int]:
    parts = shape_str.lower().split("x")
    return int(parts[0]), int(parts[1])


def extract_roofline_points(data: dict) -> List[Dict]:
    points: List[Dict] = []

    matmul_labels = [
        ("naive", "Naive GEMM", "#718096", "o"),
        ("tiled", "Tiled GEMM (16x16)", "#3182ce", "s"),
        ("reg_blocked", "Reg-Blocked GEMM (8x8)", "#805ad5", "^"),
        ("vec4", "Vec4 GEMM (float4)", "#d69e2e", "D"),
        ("smem_padded", "SMEM-Padded GEMM", "#dd6b20", "P"),
        ("double_buffered", "Double-Buffered GEMM", "#e53e3e", "*"),
        ("pytorch", "PyTorch cuBLAS FP32", "#2f855a", "X"),
    ]

    for row in data.get("matmul", []):
        n = int(row["n"])
        flops = 2.0 * (n ** 3)
        ideal_bytes = 3.0 * (n ** 2) * 4.0
        ai = flops / ideal_bytes  # N / 6 FLOP/byte

        for key, label, color, marker in matmul_labels:
            gflops_key = f"{key}_gflops"
            if gflops_key in row:
                points.append(
                    {
                        "group": label,
                        "label": f"{label} ({n})",
                        "ai": ai,
                        "gflops": float(row[gflops_key]),
                        "color": color,
                        "marker": marker,
                    }
                )

    # Safe Softmax: ~5 FLOPs/element, ideal 2 * numel * 4 bytes (read + write)
    for row in data.get("softmax", []):
        m, n = _parse_shape(row["shape"])
        flops = 5.0 * m * n
        ideal_bytes = 2.0 * m * n * 4.0
        ai = flops / ideal_bytes
        if "cuda_ms" in row:
            gflops = flops / (float(row["cuda_ms"]) * 1e6)
        else:
            gflops = ai * float(row["cuda_gbs"])
        points.append(
            {
                "group": "Safe Softmax",
                "label": f"Softmax ({row['shape']})",
                "ai": ai,
                "gflops": gflops,
                "color": "#00b5d8",
                "marker": "v",
            }
        )

    # GELU Tanh float4: ~9 FLOPs/element, ideal 2 * numel * 4 bytes
    for row in data.get("gelu", []):
        m, n = _parse_shape(row["shape"])
        flops = 9.0 * m * n
        ideal_bytes = 2.0 * m * n * 4.0
        ai = flops / ideal_bytes
        if "cuda_ms" in row:
            gflops = flops / (float(row["cuda_ms"]) * 1e6)
        else:
            gflops = ai * float(row["cuda_gbs"])
        points.append(
            {
                "group": "GELU Tanh (float4)",
                "label": f"GELU ({row['shape']})",
                "ai": ai,
                "gflops": gflops,
                "color": "#38a169",
                "marker": "p",
            }
        )

    # ReLU: 1 FLOP/element, ideal 2 * N * 4 bytes
    for row in data.get("relu", []):
        n = int(row["n"])
        flops = float(n)
        ideal_bytes = 2.0 * n * 4.0
        ai = flops / ideal_bytes
        gflops = flops / (float(row["cuda_ms"]) * 1e6)
        points.append(
            {
                "group": "ReLU",
                "label": f"ReLU ({n:,})",
                "ai": ai,
                "gflops": gflops,
                "color": "#a0aec0",
                "marker": "h",
            }
        )

    # FlashAttention & PyTorch SDPA: 4*B*H*N^2*D + 5*B*H*N^2 FLOPs, ideal 4*B*H*N*D*4 bytes
    for row in data.get("attention", []):
        b = int(row["batch"])
        h = int(row["heads"])
        n = int(row["seq_len"])
        d = int(row["head_dim"])
        flops = 4.0 * b * h * (n ** 2) * d + 5.0 * b * h * (n ** 2)
        ideal_bytes = 4.0 * b * h * n * d * 4.0
        ai = flops / ideal_bytes
        points.append(
            {
                "group": "FlashAttention (Custom)",
                "label": f"FlashAttn (N={n})",
                "ai": ai,
                "gflops": flops / (float(row["flash_ms"]) * 1e6),
                "color": "#b83280",
                "marker": "D",
            }
        )
        points.append(
            {
                "group": "PyTorch SDPA",
                "label": f"SDPA (N={n})",
                "ai": ai,
                "gflops": flops / (float(row["sdpa_ms"]) * 1e6),
                "color": "#2b6cb0",
                "marker": "X",
            }
        )

    return points


def plot_roofline(points: List[Dict], gpu_name: str, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)

    ai_grid = np.logspace(-1.2, 3.2, 500)
    mem_roof = T4_PEAK_DRAM_GBS * ai_grid
    roof = np.minimum(T4_PEAK_FP32_GFLOPS, mem_roof)

    ax.loglog(ai_grid, roof, color="#1a202c", linewidth=2.2, label="T4 FP32 Roofline")
    ax.axvline(
        T4_RIDGE_POINT,
        color="#c53030",
        linestyle="--",
        linewidth=1.1,
        label=f"Ridge Point ({T4_RIDGE_POINT:.1f} FLOP/B)",
    )
    ax.axhline(
        T4_PEAK_FP32_GFLOPS,
        color="#a0aec0",
        linestyle=":",
        linewidth=1.0,
        label=f"Compute Peak ({T4_PEAK_FP32_GFLOPS:.0f} GFLOP/s)",
    )

    seen_groups = set()
    for p in points:
        group_label = p["group"] if p["group"] not in seen_groups else None
        seen_groups.add(p["group"])
        ax.scatter(
            p["ai"],
            p["gflops"],
            color=p["color"],
            marker=p["marker"],
            s=85,
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
            label=group_label,
        )
        ax.annotate(
            p["label"],
            xy=(p["ai"], p["gflops"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.2,
            alpha=0.88,
        )

    ax.set_xlabel("Arithmetic Intensity (FLOP / byte)")
    ax.set_ylabel("Achieved Throughput (GFLOP/s)")
    ax.set_title(f"FP32 Roofline Model on {gpu_name} (8.1 TFLOPS / 320 GB/s)")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, color="#e2e8f0")
    ax.set_xlim(ai_grid[0], ai_grid[-1])
    ax.set_ylim(1.0, T4_PEAK_FP32_GFLOPS * 2.2)
    ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Tesla T4 FP32 log-log roofline plot")
    parser.add_argument("--input", type=str, default="", help="Optional JSON from bench_kernels.py")
    parser.add_argument("--out", type=str, default="assets/roofline_t4.png")
    args = parser.parse_args()

    data = DEFAULT_RESULTS
    if args.input:
        with open(args.input, "r", encoding="utf-8") as f:
            data = {**DEFAULT_RESULTS, **json.load(f)}

    points = extract_roofline_points(data)
    print(f"{'Kernel':<34} | {'AI (FLOP/B)':>11} | {'GFLOP/s':>10} | {'% Peak':>8} | {'Regime':<12}")
    print("-" * 86)
    for p in points:
        regime = "Compute-bound" if p["ai"] >= T4_RIDGE_POINT else "Memory-bound"
        pct = 100.0 * p["gflops"] / T4_PEAK_FP32_GFLOPS
        print(
            f"{p['label']:<34} | {p['ai']:>11.2f} | {p['gflops']:>10.1f} | {pct:>7.2f}% | {regime:<12}"
        )

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plot_roofline(points, data.get("gpu", "Tesla T4"), args.out)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
