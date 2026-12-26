import math
import torch
import torch.nn as nn

from cuda_ops import flash_attention, gelu, softmax, tiled_matmul, vector_add


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    in_features = x.shape[-1]
    out_features = weight.shape[0]
    y = tiled_matmul(x.reshape(-1, in_features), weight.t())
    y = y.reshape(*x.shape[:-1], out_features)
    return vector_add(y, bias.expand_as(y))


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block chaining custom CUDA MatMul, Softmax, GELU, and VectorAdd."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: int = 4,
        use_flash_attention: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_flash_attention = use_flash_attention

        self.ln1 = nn.LayerNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * mlp_ratio)
        self.fc2 = nn.Linear(d_model * mlp_ratio, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        h = self.ln1(x)
        q = _linear(h, self.w_q.weight, self.w_q.bias)
        k = _linear(h, self.w_k.weight, self.w_k.bias)
        v = _linear(h, self.w_v.weight, self.w_v.bias)

        if self.use_flash_attention:
            q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            attn_out = flash_attention(q, k, v, scale=self.scale, is_causal=False)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        else:
            q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2).reshape(-1, seq_len, self.head_dim)
            k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2).reshape(-1, seq_len, self.head_dim)
            v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2).reshape(-1, seq_len, self.head_dim)

            attn_heads = []
            for i in range(q.shape[0]):
                scores = tiled_matmul(q[i], k[i].t()) * self.scale
                probs = softmax(scores)
                attn_heads.append(tiled_matmul(probs, v[i]))

            attn_out = torch.stack(attn_heads, dim=0)
            attn_out = (
                attn_out.view(bsz, self.n_heads, seq_len, self.head_dim)
                .transpose(1, 2)
                .contiguous()
                .view(bsz, seq_len, self.d_model)
            )
        x = vector_add(x, _linear(attn_out, self.w_o.weight, self.w_o.bias))

        h = self.ln2(x)
        h = _linear(h, self.fc1.weight, self.fc1.bias)
        h = gelu(h, approximate="tanh", vectorized=True)
        h = _linear(h, self.fc2.weight, self.fc2.bias)
        return vector_add(x, h)
