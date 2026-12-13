import pickle
from torch import nn
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.layers.sampler import Sampler
from nanovllm.models.registry import get_model_class
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.dist_env import dist_backend_for_device, rendezvous_url
from nanovllm.utils.loader import load_model


def allocate_paged_kv_cache(
    model: nn.Module,
    block_size: int,
    gpu_memory_utilization: float,
    world_size: int = 1,
    num_blocks: int | None = None,
    device: str = "cuda",
) -> torch.Tensor:
    """Allocate paged KV cache and wire up each layer's ``k_cache``/``v_cache``.

    Walks ``model`` looking for modules that expose both ``k_cache`` and
    ``v_cache`` attributes (fork : ``Attention`` pattern); assigns cache
    slices in layer order. Mutates ``model.config.num_kvcache_blocks``
    with the actual allocation. Returns the allocated tensor of shape
    ``(2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)``.

    Fork's :class:`ModelRunner` calls this from ``allocate_kv_cache``;
    external callers (talker / multi-stage setups) can reuse it
    independently. Pure function — does not read module-level state.

    ponytail: ``gpu_memory_utilization`` is the only knob on the CUDA
    auto-sizing path; non-CUDA devices pass ``num_blocks`` explicitly.
    """
    config = model.config
    # ``model.config`` may be either the fork ``Config`` dataclass (with a
    # nested ``hf_config`` PretrainedConfig) or the PretrainedConfig itself
    # (custom ``trust_remote_code`` models like MiniMind-3o whose HF
    # ``config_class`` IS the model config). Unwrap accordingly.
    hf_config = getattr(config, "hf_config", None)
    if hf_config is None:
        hf_config = config
    num_kv_heads = hf_config.num_key_value_heads // world_size
    head_dim = getattr(
        hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads
    )
    block_bytes = (
        2
        * hf_config.num_hidden_layers
        * block_size
        * num_kv_heads
        * head_dim
        * hf_config.dtype.itemsize
    )
    if num_blocks is not None:
        num_kvcache_blocks = num_blocks
    elif device != "cuda":
        raise ValueError(
            f"allocate_paged_kv_cache needs num_blocks on {device!r}: "
            "automatic sizing reads CUDA memory stats"
        )
    else:
        # On WSL, torch.cuda.mem_get_info() may return system RAM values.
        # Use PyTorch's own tracking for accurate GPU memory accounting.
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory
        stats = torch.cuda.memory_stats()
        used = (
            stats["allocated_bytes.all.current"]
            + stats["reserved_bytes.all.current"]
        )
        available = max(int(total * gpu_memory_utilization) - used, 0)
        n = available // block_bytes
        # WSL CUDA's cuMemGetInfo returns system RAM, so torch.empty()
        # via the CUDA allocator may OOM even when PyTorch stats say OK.
        # Cap to a fraction of actual GPU memory to stay safe.
        safe_cap = int(total * 0.12) // block_bytes
        num_kvcache_blocks = max(1, min(n, safe_cap))
    # Write the block count back onto whichever config object the caller
    # holds. PretrainedConfig allows attribute assignment at runtime.
    setattr(config, "num_kvcache_blocks", num_kvcache_blocks)
    kv_cache = torch.empty(
        2,
        hf_config.num_hidden_layers,
        num_kvcache_blocks,
        block_size,
        num_kv_heads,
        head_dim,
    )
    layer_id = 0
    for module in model.modules():
        if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
            module.k_cache = kv_cache[0, layer_id]
            module.v_cache = kv_cache[1, layer_id]
            layer_id += 1
    return kv_cache


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event], model_class=None, device: str = "cuda"):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        # prefill counts the whole eager return: prefill, enforce_eager, or bs>512.
        self.graph_stats = {
            "prefill": 0,
            "window": 0,
            "missing": 0,
            "bs1": 0,
            "bs2": 0,
            "bs4": 0,
            "bs8": 0,
        }
        self.capture_failed = []
        # Capturing bs 8/4/2/1 compiles one RMS specialization per bucket.
        # The default dynamo cache keeps 8 and then evicts the bs=1
        # reduction, so that graph's bridge row moves and the bs=1 output
        # stops matching eager. 64 is the measured size that keeps the
        # cap=1 bytes; a cap of 1 never fills the cache.
        effective_capture_bs = min(
            getattr(config, "max_capture_bs", 8), min(config.max_num_seqs, 512)
        )
        if not self.enforce_eager and effective_capture_bs > 1:
            limit = torch._dynamo.config.cache_size_limit
            torch._dynamo.config.cache_size_limit = max(limit, 64)
        self.graph_max_seq_len = config.graph_max_seq_len
        # The window the captured graphs serve. ``capture_cudagraph`` sets
        # it; a request that reaches past it runs eager.
        self.graph_s_max = config.graph_max_seq_len
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.device = device

        backend = dist_backend_for_device(device)
        dist.init_process_group(backend, rendezvous_url(), world_size=self.world_size, rank=rank)
        getattr(torch, device).set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device(device)
        # Registry-backed default: no fork-internal Qwen3 import needed.
        # Custom model classes still win via ``model_class=...``.
        self.model = (model_class or get_model_class("qwen3"))(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            if self.device != "cuda":
                raise ValueError(
                    f"CUDA graph capture is CUDA-only; set enforce_eager=True on {self.device!r}"
                )
            try:
                self.capture_cudagraph()
            except Exception as exc:
                # The capture fails on some devices (an old driver on
                # the RTX 3050 invalidates the capture stream). The
                # eager path gives the same tokens, only slower, so the
                # runner keeps working without the graph.
                print(f"[nanovllm] CUDA graph capture failed ({exc}); running eager")
                self.enforce_eager = True
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        getattr(torch, self.device).synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        device_module = getattr(torch, self.device)
        device_module.empty_cache()
        device_module.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        device_module.empty_cache()

    def allocate_kv_cache(self):
        # Delegate to the module-level helper so external callers (multi-stage
        # setups, talker) can reuse the same allocation logic.
        self.kv_cache = allocate_paged_kv_cache(
            self.model,
            self.block_size,
            self.config.gpu_memory_utilization,
            world_size=self.world_size,
            num_blocks=getattr(self.config, "num_blocks", None),
            device=self.device,
        )
        # ``allocate_paged_kv_cache`` writes ``num_kvcache_blocks`` onto
        # ``model.config`` (the HF PretrainedConfig).  The fork ``Config``
        # dataclass (``self.config``) is a *different* object; the
        # Scheduler reads ``config.num_kvcache_blocks`` from the fork, so
        # propagate the value here.
        self.config.num_kvcache_blocks = self.model.config.num_kvcache_blocks

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        return block_tables

    def _slot_mapping(self, seq: Sequence, start: int, end: int) -> list[int]:
        """Paged-cache slots for the token span ``[start, end)`` of ``seq``."""
        slots = []
        start_block = start // self.block_size
        end_block = (end + self.block_size - 1) // self.block_size
        for i in range(start_block, end_block):
            slot_start = seq.block_table[i] * self.block_size
            if i == start_block:
                slot_start += start % self.block_size
            if i != end_block - 1:
                slot_end = seq.block_table[i] * self.block_size + self.block_size
            else:
                slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
            slots.extend(range(slot_start, slot_end))
        return slots

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            slot_mapping.extend(self._slot_mapping(seq, start, end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        cu_q_host = list(cu_seqlens_q)
        cu_k_host = list(cu_seqlens_k)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
            cu_seqlens_q_host=cu_q_host,
            cu_seqlens_k_host=cu_k_host,
        )
        return input_ids, positions

    def prepare_mixed(self, seqs: list[Sequence]):
        """Build one varlen batch holding prefills and decodes together.

        Every scheduled token is written to the paged KV cache through
        ``slot_mapping``, so attention only ever reads K/V from the cache:
        ``cu_seqlens_q`` is each request's width this step and
        ``cu_seqlens_k`` is its full prefix length (cumulative, same
        convention as ``prepare_prefill``). ``block_tables`` is always
        set, which selects the paged varlen branch in ``Attention``.
        """
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + end)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(end, max_seqlen_k)
            slot_mapping.extend(self._slot_mapping(seq, start, end))
        cu_q_host = list(cu_seqlens_q)
        cu_k_host = list(cu_seqlens_k)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
            cu_seqlens_q_host=cu_q_host,
            cu_seqlens_k_host=cu_k_host,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        # Host-side upper bound for this step's gather. Becomes a static
        # Python int inside the captured graph instead of forcing a
        # ``.item()`` sync. ``max(..., default=0)`` covers the empty batch.
        s_max = max(context_lens, default=0)
        context_lens_host = list(context_lens)
        block_tables_host = [list(seq.block_table) for seq in seqs]
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(
            False,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            s_max=s_max,
            context_lens_host=context_lens_host,
            block_tables_host=block_tables_host,
        )
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=(self.device == "cuda")).to(self.device, non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        inputs_embeds: torch.Tensor | None = None,
    ):
        # Inputs_embeds path: caller pre-computed the embedded hidden
        # (e.g. talker with codec_proj + embed_proj). Always direct forward —
        # the captured graph binds to ``input_ids`` and would ignore the
        # alternative entry.
        if inputs_embeds is not None:
            return self.model.compute_logits(
                self.model(input_ids, positions, inputs_embeds=inputs_embeds)
            )
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            self.graph_stats["prefill"] += 1
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            # The captured graph gathers a fixed number of KV positions,
            # so it can only serve a context that fits in that window.
            # A longer context reads past the captured buffers, so it
            # falls back to the eager path.
            if context.s_max > self.graph_s_max:
                self.graph_stats["window"] += 1
                return self.model.compute_logits(self.model(input_ids, positions))
            # ``graph_bs`` may stop below ``bs`` when capture was capped
            # (``Config.max_capture_bs``). Fall back to eager instead of
            # raising StopIteration on the ``next()`` search.
            graph_bs = next((x for x in self.graph_bs if x >= bs), None)
            if graph_bs is None:
                self.graph_stats["missing"] += 1
                return self.model.compute_logits(self.model(input_ids, positions))
            bucket = f"bs{graph_bs}"
            self.graph_stats[bucket] = self.graph_stats.get(bucket, 0) + 1
            graph = self.graphs[graph_bs]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def _is_pure_decode(self, seqs: list[Sequence]) -> bool:
        return bool(seqs) and all(
            (not seq.is_prefill) and seq.num_scheduled_tokens == 1 for seq in seqs
        )

    def prepare_step(self, seqs: list[Sequence]):
        """Prepare one step and say which execution path it takes.

        Pure decode keeps ``prepare_decode`` so the captured CUDA graph
        still serves it. A prefill-only batch whose prefixes are all empty
        uses the legacy ``prepare_prefill`` path: it does not read the
        paged cache, so it skips the per-sequence gather. Anything that
        needs a cached prefix, or mixes prefill with decode, stays on the
        unified paged-varlen path.
        """
        if self._is_pure_decode(seqs):
            input_ids, positions = self.prepare_decode(seqs)
            return input_ids, positions, False
        # No decode row: this step only computes prompt positions.
        if all(seq.is_prefill for seq in seqs):
            if all(seq.num_cached_tokens == 0 for seq in seqs):
                input_ids, positions = self.prepare_prefill(seqs)
                assert get_context().block_tables is None, (
                    "legacy prefill must not read the paged cache"
                )
                return input_ids, positions, True
            input_ids, positions = self.prepare_mixed(seqs)
            return input_ids, positions, True
        # Mixed batch, or a real prefill that must read a cached prefix.
        if all(seq.block_table for seq in seqs):
            input_ids, positions = self.prepare_mixed(seqs)
            return input_ids, positions, True
        input_ids, positions = self.prepare_prefill(seqs)
        return input_ids, positions, True

    def _sample_rows(self, seqs: list[Sequence]) -> list[int]:
        """Row of each request's last scheduled token in the packed batch."""
        rows = []
        total = 0
        for seq in seqs:
            total += seq.num_scheduled_tokens
            rows.append(total - 1)
        return rows

    def select_sample_logits(self, seqs: list[Sequence], logits: torch.Tensor) -> torch.Tensor:
        """Keep one logits row per request: its last scheduled token.

        ``prepare_mixed`` packs every scheduled token, so a chunked
        prefill produces ``sum(width)`` rows while sampling needs one per
        request. Decode rows are one per request already.
        """
        if len(seqs) == logits.shape[0]:
            return logits
        rows = torch.tensor(self._sample_rows(seqs), dtype=torch.long, device=logits.device)
        return logits[rows]

    def run(self, seqs: list[Sequence], is_prefill: bool | None = None) -> list[int]:
        if is_prefill is None:
            input_ids, positions, effective_prefill = self.prepare_step(seqs)
        else:
            input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
            effective_prefill = is_prefill
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, effective_prefill)
        if self.rank == 0:
            logits = self.select_sample_logits(seqs, logits)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        # Cap graph capture at bs=8: each graph holds a static-sized k/v
        # gather of shape ``[bs, H_kv, S_max, D]`` across all layers. At
        # max_model_len=4096 with SmolVLM GQA (H_q=15, H_kv=5) a single
        # bs=512 graph needs ~25 GB; the upstream pattern (capture 1..512
        # by 16) OOMs on a 4 GB card. 8 covers the single-request bench
        # path that actually exercises this code; raise via
        # ``Config.max_capture_bs`` when a multi-request workload arrives.
        max_capture_bs = min(getattr(config, "max_capture_bs", 8), max_bs)
        if max_capture_bs >= 16:
            self.graph_bs = [1, 2, 4, 8] + list(range(16, max_capture_bs + 1, 16))
        else:
            self.graph_bs = [bs for bs in (1, 2, 4, 8) if bs <= max_capture_bs]
        self.graphs = {}
        self.graph_pool = None
        # The captured gather is static, so it covers a window of
        # ``graph_max_seq_len`` positions. A longer context falls back
        # to the eager path (see ``run_model``).
        s_max = min(max_num_blocks * self.block_size, config.graph_max_seq_len)
        # The replay gathers this many KV positions per sequence. A
        # request with a longer context reads past the captured buffer,
        # so ``run_model`` sends it to the eager path.
        self.graph_s_max = s_max

        # One bucket can fail without dropping buckets already captured.
        # Eager only when every bucket failed.
        buckets = tuple(self.graph_bs)
        for bs in reversed(buckets):
            # Capture uses the full block-table capacity as the static
            # ``s_max``; valid mask still filters real positions per
            # replay.
            try:
                graph = torch.cuda.CUDAGraph()
                set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs], s_max=s_max)
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
                with torch.cuda.graph(graph, self.graph_pool):
                    outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
                if self.graph_pool is None:
                    self.graph_pool = graph.pool()
                self.graphs[bs] = graph
                torch.cuda.synchronize()
            except Exception as exc:
                self.graphs.pop(bs, None)
                self.capture_failed.append(bs)
                print(f"[nanovllm] CUDA graph capture failed for bs={bs} ({exc}); skipping bucket")
            finally:
                reset_context()
        self.graph_bs = [bs for bs in buckets if bs in self.graphs]
        if not self.graphs:
            self.enforce_eager = True
            print("[nanovllm] CUDA graph capture failed for every bucket; running eager")

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
