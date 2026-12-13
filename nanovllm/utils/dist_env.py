"""Process-group backend and rendezvous selection.

Shared by the fork's ``ModelRunner`` and nanovllm-omni's
``_ensure_dist`` so the two call sites cannot disagree.

The backend follows the device: CUDA uses NCCL, Ascend NPU uses HCCL,
everything else (CPU/MPS) uses Gloo. The rendezvous URL is one env knob
so multi-process runs can avoid the fixed 2333 port.
"""

from __future__ import annotations

import os

DEFAULT_RENDEZVOUS_URL = "tcp://localhost:2333"
RENDEZVOUS_URL_ENV = "NANOVLLM_RENDEZVOUS_URL"


def dist_backend_for_device(device: str) -> str:
    """The torch.distributed backend that device supports."""
    if device == "cuda":
        return "nccl"
    if device == "npu":
        return "hccl"
    return "gloo"


def rendezvous_url() -> str:
    """The process-group rendezvous URL, overridable for parallel runs."""
    return os.environ.get(RENDEZVOUS_URL_ENV, DEFAULT_RENDEZVOUS_URL)


__all__ = [
    "DEFAULT_RENDEZVOUS_URL",
    "RENDEZVOUS_URL_ENV",
    "dist_backend_for_device",
    "rendezvous_url",
]
