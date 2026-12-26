# Run from the repo root on Windows with Nsight Compute (`ncu`) installed.
$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path "profiles" | Out-Null

$ops = @(
    "naive_matmul",
    "tiled_matmul",
    "reg_blocked_matmul",
    "vec4_matmul",
    "smem_padded_matmul",
    "double_buffered_matmul",
    "softmax",
    "gelu",
    "flash_attention"
)

foreach ($op in $ops) {
    Write-Host "=== Profiling $op ==="
    ncu `
        --set full `
        --profile-from-start off `
        --force-overwrite `
        --export "profiles\$op" `
        python benchmarks/profile_target.py --op $op
}

Write-Host "`nExported .ncu-rep files to profiles\."

