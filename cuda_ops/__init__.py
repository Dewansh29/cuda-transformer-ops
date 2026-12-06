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


def matmul(a: torch.Tensor, b: torch.Tensor, tiled: bool = True) -> torch.Tensor:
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


from cuda_ops.transformer_block import TransformerBlock

__all__ = [
    "TransformerBlock",
    "gelu",
    "matmul",
    "naive_matmul",
    "relu",
    "softmax",
    "tiled_matmul",
    "vector_add",
]
