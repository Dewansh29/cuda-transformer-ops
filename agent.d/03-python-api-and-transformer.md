# Python API (`cuda_ops/`)

## 1. `cuda_ops/__init__.py`

Imports `from cuda_ops import _C`; if missing, raises `ImportError` instructing `pip install -e .`.

### Public Functions & Signatures
- `vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor` -> `_C.vector_add(a, b)`
- `relu(x: torch.Tensor) -> torch.Tensor` -> `_C.relu(x)`
- `naive_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor` -> `_C.naive_matmul(a, b)`
- `tiled_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor` -> `_C.tiled_matmul(a, b)`
- `reg_blocked_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor` -> `_C.reg_blocked_matmul(a, b)`
- `vec4_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor` -> `_C.vec4_matmul(a, b)`
- `smem_padded_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor` -> `_C.smem_padded_matmul(a, b)`
- `double_buffered_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor` -> `_C.double_buffered_matmul(a, b)`
- `matmul(a: torch.Tensor, b: torch.Tensor, tiled: bool = True, variant: Optional[str] = None) -> torch.Tensor` -> dispatches by `variant` (`"naive"`, `"tiled"`, `"reg_blocked"`, `"vec4"`, `"smem_padded"`, `"double_buffered"`) if given, else `tiled`.
- `softmax(x: torch.Tensor) -> torch.Tensor` -> `_C.softmax(x)`
- `gelu(x: torch.Tensor, approximate: str = "tanh", vectorized: bool = True) -> torch.Tensor`:
  - `approximate == "none"` -> `_C.gelu_exact(x)` (ignores `vectorized`)
  - `approximate == "tanh"` -> `_C.gelu_tanh_vec4(x)` if `vectorized` else `_C.gelu_tanh(x)`
  - Any other `approximate` -> `ValueError`
- `flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: Optional[float] = None, is_causal: bool = False) -> torch.Tensor` -> `_C.flash_attention(q, k, v, -1.0 if scale is None else float(scale), is_causal)`.
- Exports `TransformerBlock` and all ops in `__all__`.

---

## 2. `cuda_ops/transformer_block.py`

### Helper `_linear(x, weight, bias)`
- Reshapes `x` to `(-1, x.shape[-1])`.
- Calls `tiled_matmul(x_2d, weight.t())`.
- Reshapes back to `(*x.shape[:-1], weight.shape[0])`.
- Returns `vector_add(y, bias.expand_as(y))`.

### `TransformerBlock(nn.Module)`
- `__init__(self, d_model: int, n_heads: int, mlp_ratio: int = 4, use_flash_attention: bool = False)`:
  - Validates `d_model % n_heads == 0`.
  - Stores `d_model`, `n_heads`, `head_dim = d_model // n_heads`, `scale = 1.0 / math.sqrt(head_dim)`, `use_flash_attention`.
  - Layers (standard `nn.Module` parameters, initialized on CPU until `.cuda()`):
    - `self.ln1 = nn.LayerNorm(d_model)`
    - `self.w_q`, `self.w_k`, `self.w_v`, `self.w_o`: `nn.Linear(d_model, d_model)`
    - `self.ln2 = nn.LayerNorm(d_model)`
    - `self.fc1 = nn.Linear(d_model, d_model * mlp_ratio)`
    - `self.fc2 = nn.Linear(d_model * mlp_ratio, d_model)`
- `forward(self, x: torch.Tensor) -> torch.Tensor`:
  - Expects 3D tensor `(bsz, seq_len, d_model)`, FP32, CUDA.
  - **Pre-LN Multi-Head Self-Attention** (unmasked):
    - `h = self.ln1(x)` (uses PyTorch `nn.LayerNorm`).
    - Computes `q`, `k`, `v` via `_linear`.
    - If `use_flash_attention=True`: reshapes to `(bsz, n_heads, seq_len, head_dim)` and calls `flash_attention(q, k, v, scale=self.scale, is_causal=False)` in one fused kernel pass.
    - Else (`use_flash_attention=False`): reshapes each to `(bsz * n_heads, seq_len, head_dim)` and loops per head with `tiled_matmul`, `softmax`, `tiled_matmul`.
    - Reshapes back to `(bsz, seq_len, d_model)` and applies `w_o` + residual `vector_add`.
  - **Pre-LN MLP**:
    - `h = self.ln2(x)`
    - `h = _linear(h, self.fc1.weight, self.fc1.bias)`
    - `h = gelu(h, approximate="tanh", vectorized=True)`
    - `h = _linear(h, self.fc2.weight, self.fc2.bias)`
    - `return vector_add(x, h)`

