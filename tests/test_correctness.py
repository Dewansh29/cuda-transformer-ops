import math
import pytest
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device is required"
)


@pytest.fixture(autouse=True)
def disable_tf32():
    # Disable TF32 on Ampere+ GPUs so PyTorch executes full FP32 for fair tolerance checks.
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


@pytest.mark.parametrize(
    "shape",
    [(0,), (1,), (255,), (256,), (1024,), (37, 513), (4, 16, 128)],
)
def test_vector_add(shape):
    import cuda_ops

    a = torch.randn(shape, device="cuda", dtype=torch.float32)
    b = torch.randn(shape, device="cuda", dtype=torch.float32)
    out = cuda_ops.vector_add(a, b)
    torch.testing.assert_close(out, a + b, atol=1e-6, rtol=1e-6)


def test_vector_add_non_contiguous():
    import cuda_ops

    a = torch.randn(64, 128, device="cuda", dtype=torch.float32).t()
    b = torch.randn(64, 128, device="cuda", dtype=torch.float32).t()
    out = cuda_ops.vector_add(a, b)
    torch.testing.assert_close(out, a + b, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "shape",
    [(0,), (3,), (257,), (100_000,), (19, 37), (8, 64, 128)],
)
def test_relu(shape):
    import cuda_ops

    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    out = cuda_ops.relu(x)
    torch.testing.assert_close(out, torch.relu(x), atol=0.0, rtol=0.0)


def test_relu_non_contiguous_and_boundaries():
    import cuda_ops

    x = torch.tensor([-1e6, -1e-7, -0.0, 0.0, 1e-7, 1e6], device="cuda", dtype=torch.float32)
    torch.testing.assert_close(cuda_ops.relu(x), torch.relu(x), atol=0.0, rtol=0.0)

    t = torch.randn(32, 64, device="cuda", dtype=torch.float32).t()
    torch.testing.assert_close(cuda_ops.relu(t), torch.relu(t), atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    "m,k,n",
    [
        (64, 64, 64),
        (256, 256, 256),
        (17, 35, 29),
        (133, 19, 131),
        (128, 512, 64),
        (1, 64, 1),
        (0, 16, 8),
        (8, 0, 8),
    ],
)
@pytest.mark.parametrize(
    "variant",
    ["naive", "tiled", "reg_blocked", "vec4", "smem_padded", "double_buffered"],
)
def test_matmul(m, k, n, variant):
    import cuda_ops

    a = torch.randn(m, k, device="cuda", dtype=torch.float32)
    b = torch.randn(k, n, device="cuda", dtype=torch.float32)
    ref = torch.matmul(a, b)
    out = cuda_ops.matmul(a, b, variant=variant)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_matmul_non_contiguous_and_unaligned():
    import cuda_ops

    a_t = torch.randn(48, 32, device="cuda", dtype=torch.float32).t()
    b_t = torch.randn(64, 48, device="cuda", dtype=torch.float32).t()
    ref_t = torch.matmul(a_t, b_t)

    # Misaligned base pointers (offset by 1 float = 4 bytes) with K, N divisible by 4.
    a_unaligned = torch.randn(128 * 64 + 1, device="cuda", dtype=torch.float32)[1:].view(128, 64)
    b_unaligned = torch.randn(64 * 128 + 1, device="cuda", dtype=torch.float32)[1:].view(64, 128)
    ref_u = torch.matmul(a_unaligned, b_unaligned)

    for variant in ("naive", "tiled", "reg_blocked", "vec4", "smem_padded", "double_buffered"):
        torch.testing.assert_close(
            cuda_ops.matmul(a_t, b_t, variant=variant), ref_t, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            cuda_ops.matmul(a_unaligned, b_unaligned, variant=variant),
            ref_u,
            atol=1e-4,
            rtol=1e-4,
        )


@pytest.mark.parametrize(
    "x_fn",
    [
        lambda: torch.randn(32, 128, device="cuda", dtype=torch.float32),
        lambda: torch.randn(256, 256, device="cuda", dtype=torch.float32),
        lambda: torch.randn(19, 13, device="cuda", dtype=torch.float32),
        lambda: torch.randn(16, 50257, device="cuda", dtype=torch.float32),
        lambda: torch.randn(4, 16, 64, device="cuda", dtype=torch.float32),
        lambda: torch.randn(16, 512, device="cuda", dtype=torch.float32) + 1000.0,
        lambda: torch.randn(16, 512, device="cuda", dtype=torch.float32) - 1000.0,
        lambda: torch.full((8, 300), -5.0, device="cuda", dtype=torch.float32),
        lambda: torch.empty((0, 16), device="cuda", dtype=torch.float32),
    ],
)
def test_softmax(x_fn):
    import cuda_ops

    x = x_fn()
    ref = torch.softmax(x, dim=-1)
    out = cuda_ops.softmax(x)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "x_fn",
    [
        lambda: torch.randn(3, device="cuda", dtype=torch.float32),
        lambda: torch.randn(1025, device="cuda", dtype=torch.float32)[1:],
        lambda: torch.randn(37, 513, device="cuda", dtype=torch.float32),
        lambda: torch.randn(4, 128, 768, device="cuda", dtype=torch.float32),
        lambda: torch.randn(64, 128, device="cuda", dtype=torch.float32).t(),
        lambda: torch.tensor([-50.0, -3.0, -0.75, 0.0, 0.75, 3.0, 50.0], device="cuda", dtype=torch.float32),
        lambda: torch.empty(0, device="cuda", dtype=torch.float32),
    ],
)
@pytest.mark.parametrize(
    "approximate,vectorized",
    [("none", False), ("tanh", False), ("tanh", True)],
)
def test_gelu(x_fn, approximate, vectorized):
    import cuda_ops

    x = x_fn()
    ref = F.gelu(x, approximate=approximate)
    out = cuda_ops.gelu(x, approximate=approximate, vectorized=vectorized)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-5)


def _reference_transformer_block(block, x: torch.Tensor) -> torch.Tensor:
    bsz, seq_len, _ = x.shape
    h = block.ln1(x)
    q = F.linear(h, block.w_q.weight, block.w_q.bias)
    k = F.linear(h, block.w_k.weight, block.w_k.bias)
    v = F.linear(h, block.w_v.weight, block.w_v.bias)

    q = q.view(bsz, seq_len, block.n_heads, block.head_dim).transpose(1, 2)
    k = k.view(bsz, seq_len, block.n_heads, block.head_dim).transpose(1, 2)
    v = v.view(bsz, seq_len, block.n_heads, block.head_dim).transpose(1, 2)

    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(block.head_dim))
    probs = torch.softmax(scores, dim=-1)
    attn_out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, block.d_model)
    x = x + F.linear(attn_out, block.w_o.weight, block.w_o.bias)

    h = block.ln2(x)
    h = F.linear(h, block.fc1.weight, block.fc1.bias)
    h = F.gelu(h, approximate="tanh")
    h = F.linear(h, block.fc2.weight, block.fc2.bias)
    return x + h


@pytest.mark.parametrize("use_flash_attention", [False, True])
def test_transformer_block(use_flash_attention):
    from cuda_ops import TransformerBlock

    torch.manual_seed(0)
    block = (
        TransformerBlock(
            d_model=64,
            n_heads=4,
            mlp_ratio=4,
            use_flash_attention=use_flash_attention,
        )
        .cuda()
        .eval()
    )
    x = torch.randn(2, 33, 64, device="cuda", dtype=torch.float32)

    with torch.no_grad():
        out = block(x)
        ref = _reference_transformer_block(block, x)

    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 128, 64),
        (1, 2, 64, 128),
        (2, 4, 33, 16),
        (2, 3, 77, 48),
        (1, 2, 19, 37),
        (1, 2, 1025, 64),
        (1, 1, 2048, 64),
        (0, 4, 32, 64),
        (2, 4, 0, 64),
    ],
)
@pytest.mark.parametrize("is_causal", [False, True])
def test_flash_attention(shape, is_causal):
    import cuda_ops

    torch.manual_seed(42)
    q = torch.randn(shape, device="cuda", dtype=torch.float32)
    k = torch.randn(shape, device="cuda", dtype=torch.float32)
    v = torch.randn(shape, device="cuda", dtype=torch.float32)

    out = cuda_ops.flash_attention(q, k, v, is_causal=is_causal)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_flash_attention_cross_noncontig_and_scale():
    import cuda_ops

    torch.manual_seed(7)
    # Non-contiguous (B, N, H, D) -> transpose(1, 2) -> (B, H, N, D) with N_q != N_kv.
    q = torch.randn(2, 50, 4, 64, device="cuda", dtype=torch.float32).transpose(1, 2)
    k = torch.randn(2, 90, 4, 64, device="cuda", dtype=torch.float32).transpose(1, 2)
    v = torch.randn(2, 90, 4, 64, device="cuda", dtype=torch.float32).transpose(1, 2)

    out = cuda_ops.flash_attention(q, k, v, scale=0.25, is_causal=False)
    ref = F.scaled_dot_product_attention(q, k, v, scale=0.25, is_causal=False)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)

    # Large magnitude scores to stress online-softmax numerical stability + 3D input.
    q3 = torch.randn(4, 129, 64, device="cuda", dtype=torch.float32) * 10.0
    k3 = torch.randn(4, 129, 64, device="cuda", dtype=torch.float32) * 10.0
    v3 = torch.randn(4, 129, 64, device="cuda", dtype=torch.float32)
    out3 = cuda_ops.flash_attention(q3, k3, v3, is_causal=False)
    ref3 = F.scaled_dot_product_attention(q3, k3, v3, is_causal=False)
    torch.testing.assert_close(out3, ref3, atol=1e-4, rtol=1e-4)
