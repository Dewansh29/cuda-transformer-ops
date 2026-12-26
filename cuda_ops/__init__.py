from typing import Optional
import torch

try:
    from cuda_ops import _C
except ImportError as exc:
    raise ImportError(
        "cuda_ops._C is not built. Install the extension with `pip install -e .`."
    ) from exc


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.vector_add(a, b)


def relu(x: torch.Tensor) -> torch.Tensor:
    return _C.relu(x)


def naive_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.naive_matmul(a, b)


def tiled_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.tiled_matmul(a, b)


def reg_blocked_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.reg_blocked_matmul(a, b)


def vec4_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.vec4_matmul(a, b)


def smem_padded_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.smem_padded_matmul(a, b)


def double_buffered_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.double_buffered_matmul(a, b)


_MATMUL_DISPATCH = {
    "naive": naive_matmul,
    "tiled": tiled_matmul,
    "reg_blocked": reg_blocked_matmul,
    "vec4": vec4_matmul,
    "smem_padded": smem_padded_matmul,
    "double_buffered": double_buffered_matmul,
}


def matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    tiled: bool = True,
    variant: Optional[str] = None,
) -> torch.Tensor:
    if variant is not None:
        if variant not in _MATMUL_DISPATCH:
            raise ValueError(
                f"Unsupported matmul variant {variant!r}; expected one of {tuple(_MATMUL_DISPATCH)}"
            )
        return _MATMUL_DISPATCH[variant](a, b)
    return _C.tiled_matmul(a, b) if tiled else _C.naive_matmul(a, b)


def softmax(x: torch.Tensor) -> torch.Tensor:
    return _C.softmax(x)


def gelu(
    x: torch.Tensor, approximate: str = "tanh", vectorized: bool = True
) -> torch.Tensor:
    if approximate == "none":
        return _C.gelu_exact(x)
    if approximate == "tanh":
        return _C.gelu_tanh_vec4(x) if vectorized else _C.gelu_tanh(x)
    raise ValueError(f"Unsupported approximate mode: {approximate!r}")


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: Optional[float] = None,
    is_causal: bool = False,
) -> torch.Tensor:
    scale_val = -1.0 if scale is None else float(scale)
    return _C.flash_attention(q, k, v, scale_val, is_causal)


from cuda_ops.transformer_block import TransformerBlock

__all__ = [
    "TransformerBlock",
    "double_buffered_matmul",
    "flash_attention",
    "gelu",
    "matmul",
    "naive_matmul",
    "reg_blocked_matmul",
    "relu",
    "smem_padded_matmul",
    "softmax",
    "tiled_matmul",
    "vec4_matmul",
    "vector_add",
]
