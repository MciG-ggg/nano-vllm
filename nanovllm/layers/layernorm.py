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


def _as_2d(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    orig_shape = x.shape
    hidden_size = orig_shape[-1]
    if x.ndim == 2 and x.stride(-1) == 1:
        return x, orig_shape
    return x.contiguous().reshape(-1, hidden_size), orig_shape


if _HAS_TRITON:

    @triton.jit
    def rms_norm_kernel(
        x_ptr,
        x_stride,
        w_ptr,
        out_ptr,
        out_stride,
        hidden_size: tl.constexpr,
        block_size: tl.constexpr,
        eps,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, block_size)
        mask = cols < hidden_size
        x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / hidden_size
        rstd = tl.rsqrt(var + eps)
        out_dtype = out_ptr.dtype.element_ty
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(out_dtype)
        y = (x * rstd).to(out_dtype) * w
        tl.store(out_ptr + row * out_stride + cols, y, mask=mask)

    @triton.jit
    def fused_add_rms_norm_kernel(
        x_ptr,
        x_stride,
        res_ptr,
        res_stride,
        w_ptr,
        out_ptr,
        out_stride,
        res_out_ptr,
        res_out_stride,
        hidden_size: tl.constexpr,
        block_size: tl.constexpr,
        eps,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, block_size)
        mask = cols < hidden_size
        x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + row * res_stride + cols, mask=mask, other=0.0).to(tl.float32)
        summed = x + res
        out_dtype = out_ptr.dtype.element_ty
        tl.store(res_out_ptr + row * res_out_stride + cols, summed.to(out_dtype), mask=mask)
        var = tl.sum(summed * summed, axis=0) / hidden_size
        rstd = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(out_dtype)
        y = (summed * rstd).to(out_dtype) * w
        tl.store(out_ptr + row * out_stride + cols, y, mask=mask)


def _rms_norm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_2d, orig_shape = _as_2d(x)
    num_rows, hidden_size = x_2d.shape
    out = torch.empty((num_rows, hidden_size), dtype=x.dtype, device=x.device)
    if num_rows == 0:
        return out.reshape(orig_shape)
    block_size = _next_pow2(hidden_size)
    rms_norm_kernel[(num_rows,)](
        x_2d,
        x_2d.stride(0),
        weight.contiguous(),
        out,
        out.stride(0),
        hidden_size,
        block_size,
        float(eps),
    )
    return out.reshape(orig_shape)


def _add_rms_norm_triton(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_2d, orig_shape = _as_2d(x)
    res_2d, _ = _as_2d(residual)
    num_rows, hidden_size = x_2d.shape
    out = torch.empty((num_rows, hidden_size), dtype=x.dtype, device=x.device)
    res_out = torch.empty((num_rows, hidden_size), dtype=x.dtype, device=x.device)
    if num_rows == 0:
        return out.reshape(orig_shape), res_out.reshape(orig_shape)
    block_size = _next_pow2(hidden_size)
    fused_add_rms_norm_kernel[(num_rows,)](
        x_2d,
        x_2d.stride(0),
        res_2d,
        res_2d.stride(0),
        weight.contiguous(),
        out,
        out.stride(0),
        res_out,
        res_out.stride(0),
        hidden_size,
        block_size,
        float(eps),
    )
    return out.reshape(orig_shape), res_out.reshape(orig_shape)


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def _rms_forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        # ``x.float()`` returns ``x`` itself when x is already fp32, and the
        # in-place ops below would then destroy the caller's tensor. Copy
        # explicitly; for fp16/bf16 the dtype change already copied, so this
        # is bit-identical there.
        x = x.to(torch.float32, copy=True)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    def _add_rms_forward_torch(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        # Same fp32-aliasing hazard as rms_forward: copy x before the
        # in-place add, and copy the residual so it never shares storage
        # with the normalised output.
        x = x.to(torch.float32, copy=True).add_(residual.float())
        residual = x.to(orig_dtype, copy=True)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if _HAS_TRITON and x.is_cuda and _next_pow2(x.shape[-1]) <= 65536:
            return _rms_norm_triton(x, self.weight, self.eps)
        return self._rms_forward_torch(x)

    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _HAS_TRITON and x.is_cuda and residual.is_cuda and _next_pow2(x.shape[-1]) <= 65536:
            return _add_rms_norm_triton(x, residual, self.weight, self.eps)
        return self._add_rms_forward_torch(x, residual)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
