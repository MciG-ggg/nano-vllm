import torch
import torch.nn.functional as functional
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
    def silu_and_mul_kernel(
        x_ptr,
        x_stride,
        out_ptr,
        out_stride,
        half: tl.constexpr,
        block_size: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        cols = blk * block_size + tl.arange(0, block_size)
        mask = cols < half
        base = row * x_stride
        a = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + base + half + cols, mask=mask, other=0.0).to(tl.float32)
        y = (a * tl.sigmoid(a) * b).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * out_stride + cols, y, mask=mask)


def _silu_and_mul_triton(x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    half = orig_shape[-1] // 2
    out_shape = (*orig_shape[:-1], half)
    x_2d = x if x.ndim == 2 and x.stride(-1) == 1 else x.contiguous().reshape(-1, orig_shape[-1])
    num_rows = x_2d.shape[0]
    out = torch.empty((num_rows, half), dtype=x.dtype, device=x.device)
    if num_rows == 0 or half == 0:
        return out.reshape(out_shape)
    block_size = min(_next_pow2(half), 1024)
    grid = (num_rows, triton.cdiv(half, block_size))
    silu_and_mul_kernel[grid](
        x_2d,
        x_2d.stride(0),
        out,
        out.stride(0),
        half,
        block_size,
    )
    return out.reshape(out_shape)


class SiluAndMul(nn.Module):

    def _forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return functional.silu(x) * y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_TRITON and x.is_cuda:
            return _silu_and_mul_triton(x)
        return self._forward_torch(x)
