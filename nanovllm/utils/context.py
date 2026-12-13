from dataclasses import dataclass

import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    # Static Python int upper bound for decode gathers. Replaces the
    # previous ``int(context_lens.max().item())`` inside graph capture,
    # which forced a CUDA->host sync (illegal under torch.cuda.graph).
    # Set on the host side (``prepare_decode`` or ``capture_cudagraph``);
    # read by ``_gather_paged_kv_decode`` as a Python int.
    s_max: int = 0
    # Host copies of the varlen boundaries. ``prepare_prefill`` /
    # ``prepare_mixed`` already hold these as Python lists, so store them
    # here once. Every attention layer would otherwise repeat
    # ``.cpu().tolist()`` (two device->host syncs per layer).
    cu_seqlens_q_host: list[int] | None = None
    cu_seqlens_k_host: list[int] | None = None
    # Host copies for decode. The Ascend backend needs the per-sequence
    # length and first block id to size the fused call and to select its
    # cache; reading them from the device tensors costs one sync per layer.
    context_lens_host: list[int] | None = None
    block_tables_host: list[list[int]] | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    s_max=0,
    *,
    cu_seqlens_q_host=None,
    cu_seqlens_k_host=None,
    context_lens_host=None,
    block_tables_host=None,
):
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill=is_prefill,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        block_tables=block_tables,
        s_max=s_max,
        cu_seqlens_q_host=cu_seqlens_q_host,
        cu_seqlens_k_host=cu_seqlens_k_host,
        context_lens_host=context_lens_host,
        block_tables_host=block_tables_host,
    )

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
