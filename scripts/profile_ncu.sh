#!/usr/bin/env bash
set -euo pipefail

# Run from the repo root on the Tesla T4 machine.
mkdir -p profiles

OPS=(
  naive_matmul
  tiled_matmul
  reg_blocked_matmul
  vec4_matmul
  smem_padded_matmul
  double_buffered_matmul
  softmax
  gelu
  flash_attention
)

for op in "${OPS[@]}"; do
  echo "=== Profiling ${op} ==="
  ncu \
    --set full \
    --profile-from-start off \
    --force-overwrite \
    --export "profiles/${op}" \
    python benchmarks/profile_target.py --op "${op}"
done

echo ""
echo "Exported .ncu-rep files to profiles/."
echo "Inspect summary metrics in CLI with:"
echo "  ncu --import profiles/tiled_matmul.ncu-rep --page details"
echo "  ncu --import profiles/tiled_matmul.ncu-rep --page raw"

