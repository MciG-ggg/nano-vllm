from functools import lru_cache

import torch
from torch import nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = hasattr(triton, "jit") and hasattr(tl, "constexpr")
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


if _HAS_TRITON:

    @triton.jit
    def rotary_emb_kernel(
        positions_ptr,
        q_ptr,
        q_stride_n,
        q_stride_h,
        k_ptr,
        k_stride_n,
        k_stride_h,
        cache_ptr,
        cache_stride,
        out_q_ptr,
        out_q_stride_n,
        out_q_stride_h,
        out_k_ptr,
        out_k_stride_n,
        out_k_stride_h,
        num_q_heads: tl.constexpr,
        half: tl.constexpr,
        half_pad: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        pos = tl.load(positions_ptr + tok).to(tl.int64)
        cols = tl.arange(0, half_pad)
        mask = cols < half
        cache_base = pos * cache_stride
        cos = tl.load(cache_ptr + cache_base + cols, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(cache_ptr + cache_base + half + cols, mask=mask, other=0.0).to(tl.float32)
        if head < num_q_heads:
            h = head.to(tl.int64)
            in_base = tok * q_stride_n + h * q_stride_h
            out_base = tok * out_q_stride_n + h * out_q_stride_h
            x1 = tl.load(q_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(q_ptr + in_base + half + cols, mask=mask, other=0.0).to(tl.float32)
            out_dtype = out_q_ptr.dtype.element_ty
            y1 = (x1 * cos - x2 * sin).to(out_dtype)
            y2 = (x2 * cos + x1 * sin).to(out_dtype)
            tl.store(out_q_ptr + out_base + cols, y1, mask=mask)
            tl.store(out_q_ptr + out_base + half + cols, y2, mask=mask)
        else:
            kh = (head - num_q_heads).to(tl.int64)
            in_base = tok * k_stride_n + kh * k_stride_h
            out_base = tok * out_k_stride_n + kh * out_k_stride_h
            x1 = tl.load(k_ptr + in_base + cols, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(k_ptr + in_base + half + cols, mask=mask, other=0.0).to(tl.float32)
            out_dtype = out_k_ptr.dtype.element_ty
            y1 = (x1 * cos - x2 * sin).to(out_dtype)
            y2 = (x2 * cos + x1 * sin).to(out_dtype)
            tl.store(out_k_ptr + out_base + cols, y1, mask=mask)
            tl.store(out_k_ptr + out_base + half + cols, y2, mask=mask)


def _rotary_emb_triton(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if query.stride(-1) != 1:
        query = query.contiguous()
    if key.stride(-1) != 1:
        key = key.contiguous()
    positions = positions.contiguous()
    cache = cos_sin_cache.contiguous()
    num_tokens, num_q_heads, head_dim = query.shape
    num_k_heads = key.shape[1]
    out_q = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    out_k = torch.empty(key.shape, dtype=key.dtype, device=key.device)
    if num_tokens == 0:
        return out_q, out_k
    half = head_dim // 2
    half_pad = _next_pow2(half)
    rotary_emb_kernel[(num_tokens, num_q_heads + num_k_heads)](
        positions,
        query,
        query.stride(0),
        query.stride(1),
        key,
        key.stride(0),
        key.stride(1),
        cache,
        cache.stride(0),
        out_q,
        out_q.stride(0),
        out_q.stride(1),
        out_k,
        out_k.stride(0),
        out_k.stride(1),
        num_q_heads,
        half,
        half_pad,
    )
    return out_q, out_k


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    def _forward_torch(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            _HAS_TRITON
            and query.is_cuda
            and key.is_cuda
            and positions.is_cuda
            and query.ndim == 3
            and key.ndim == 3
            and positions.ndim == 1
        ):
            return _rotary_emb_triton(positions, query, key, self.cos_sin_cache)
        return self._forward_torch(positions, query, key)


@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
):
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
