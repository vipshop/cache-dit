import torch
from typing import Dict, List, Tuple

from diffusers import QwenImage21Transformer2DModel
from diffusers.models.transformers.transformer_qwenimage21 import (
  QwenImage21AttnProcessor,
  QwenImage21FlexAttnProcessor,
  QwenImage21KVLayerCache,
  QwenImage21TransformerBlock,
  _qwenimage21_prepare_qkv,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor.parallel import (
  ColwiseParallel,
  ParallelStyle,
  RowwiseParallel,
)

from .register import (
  ContextParallelismPlanner,
  ContextParallelismPlannerRegister,
  TensorParallelismPlanner,
  TensorParallelismPlannerRegister,
)
from ..config import ParallelismConfig
from ..communicate.head_chunk import _All2AllHeadChunkComm
from ..communicate.primitives import _ensure_ordered_collective_effects
from ..tensor_parallel import parallelize_module
from ...attention import _dispatch_attention_fn
from ...logger import init_logger

logger = init_logger(__name__)

_ATTN_PROCESSOR_PATCHED = False


def _qwen21_attention_dispatch(
  query: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
  attention_mask,
  segments: list,
  key_valid: torch.Tensor,
  backend,
) -> torch.Tensor:
  """Run the Qwen-Image 2.1 attention dispatch on already-gathered tensors.

  Shared by the standard Ulysses path and the head-chunk path so the block-causal segments and the
  padding mask keep one implementation. Every call opts out with ``parallel_config=None`` because
  communication is explicit in the caller.

  :param query: Query shaped ``(B, S_GLOBAL, H_LOCAL, D)``.
  :param key: Key shaped like query, including any prefix KV.
  :param value: Value shaped like key.
  :param attention_mask: Optional dense target mask of the cached path.
  :param segments: Optional block-causal segment list for the prefill path.
  :param key_valid: Optional key padding mask.
  :param backend: Attention backend for the dense target path; segment dispatches use the default.
  :returns: Attention output shaped ``(B, S, H_LOCAL, D)``.
  """
  if segments is None:
    return _dispatch_attention_fn(
      query,
      key,
      value,
      attn_mask=attention_mask,
      dropout_p=0.0,
      backend=backend,
      parallel_config=None,
    )
  prefix_len = segments[-1][1] if segments else 0
  outputs = []
  for start, end, is_text in segments:
    seg_mask = None
    if is_text:
      seg_len = end - start
      seg_mask = torch.cat(
        [
          torch.ones(seg_len, start, dtype=torch.bool, device=query.device),
          torch.tril(torch.ones(seg_len, seg_len, dtype=torch.bool, device=query.device)),
        ],
        dim=1,
      )[None, None]
    if key_valid is not None:
      seg_key_valid = key_valid[:, None, None, :end]
      seg_mask = seg_key_valid if seg_mask is None else (seg_mask & seg_key_valid)
    outputs.append(
      _dispatch_attention_fn(
        query[:, start:end],
        key[:, :end],
        value[:, :end],
        attn_mask=seg_mask,
        dropout_p=0.0,
        backend=None,
        parallel_config=None,
      ))
  outputs.append(
    _dispatch_attention_fn(
      query[:, prefix_len:],
      key,
      value,
      attn_mask=None if key_valid is None else key_valid[:, None, None, :],
      dropout_p=0.0,
      backend=None,
      parallel_config=None,
    ))
  return torch.cat(outputs, dim=1)


def _reject_head_chunk_capture() -> None:
  """Reject CUDA Graph capture, which the head-chunk schedule cannot express.

  :raises RuntimeError: When the caller captures a CUDA graph.
  """
  if torch.cuda.is_available(
  ) and not torch.compiler.is_compiling() and torch.cuda.is_current_stream_capturing():
    raise RuntimeError("Qwen-Image 2.1 ulysses_head_chunk does not support CUDA Graph capture.")


# Qwen-Image 2.1 cannot use the generic `UlyssesAttentionHeadChunk` template: its processor drives
# QKVO communication directly and its prefill needs block-causal segments, so the head chunks are
# scheduled here by hand on top of `_All2AllHeadChunkComm`. The group count must be explicit:
# `ulysses_head_chunk_groups=0` (auto) is rejected because the prefill and cached steps can resolve
# different groups while the prefix KV head layout must stay fixed. CP2/CP4 only, CP+TP rejected,
# and mutually exclusive with `ulysses_async`. Measured on CP2 with a 2-step distilled student,
# G2 + quantized communication did not beat async Ulysses (0.589s vs 0.443s denoise). The whole QKVO
# round is eager (`torch.compiler.disable`), so Inductor cannot fuse the head-chunk pack with the
# projections; that is part of why this path stays slower than the async patch. Correctness is
# covered by the tiny parity test (bit-exact).
@torch.compiler.disable
def _qwen21_head_chunk_attention(
  processor,
  attn: "torch.nn.Module",
  hidden_states: torch.Tensor,
  attention_mask,
  rotary_emb,
  layer_cache,
  kv_cache_mode: str,
  cache_write_slice: slice,
  segments: list,
  key_valid,
  cp_pad: int,
  cp_size: int,
  cp_config,
  head_groups: int,
) -> torch.Tensor:
  """Run one head-chunked QKVO round for Qwen-Image 2.1.

  Every QKV collective is posted before the first wait, then each head group is consumed in order
  (attention, output post). The block-causal segments and prefix KV use the same helper as the
  standard path, so head chunk only changes the communication schedule.

  :param processor: ``QwenImage21AttnProcessor`` instance (backend and output projection).
  :param attn: Attention module that owns ``to_out``.
  :param hidden_states: Modulated block input, ``(B, S_LOCAL, H_GLOBAL, D)`` after projection.
  :param attention_mask: Dense target mask of the cached path.
  :param rotary_emb: Rotary embedding of this step.
  :param layer_cache: Prefix KV cache of this layer, or None.
  :param kv_cache_mode: ``extract``, ``cached`` or None.
  :param cache_write_slice: Prefix positions to store on extraction.
  :param segments: Block-causal segments of the prefill path.
  :param key_valid: Optional key padding mask.
  :param cp_pad: Padding appended to the global sequence.
  :param cp_size: Ulysses degree.
  :param cp_config: Runtime CP config carrying the Ulysses mesh and quant options.
  :param head_groups: Number of head groups; must be >= 2.
  :returns: Attention output shaped ``(B, S_LOCAL, inner_dim)``.
  """
  _reject_head_chunk_capture()
  _ensure_ordered_collective_effects()
  query, key, value, _ = _qwenimage21_prepare_qkv(attn, hidden_states, rotary_emb, None, None, None)
  local_heads = query.shape[2]
  if local_heads % cp_size != 0:
    raise NotImplementedError(
      f"Qwen-Image 2.1 CP requires the local attention head count after TP ({local_heads}) "
      f"to be divisible by ulysses_size ({cp_size}).")
  divisor = cp_size * head_groups
  if local_heads % divisor != 0:
    raise ValueError(
      f"ulysses_head_chunk_groups={head_groups} must divide the local head count after Ulysses "
      f"({local_heads // cp_size}).")
  head_chunk = local_heads // divisor
  comm = _All2AllHeadChunkComm(cp_config, head_groups=head_groups)
  if comm.quantized and query.dtype is not torch.bfloat16:
    # RoPE under autocast can leave Q/K in fp32; the FP4/FP6/FP8 head-chunk quantizer only
    # accepts bf16. This cast is confined to the quantized arm, matching the vomni async FP8 arm.
    query = query.to(torch.bfloat16)
    key = key.to(torch.bfloat16)
    value = value.to(torch.bfloat16)
  cached = None
  if layer_cache is not None and kv_cache_mode == "cached":
    cached = layer_cache.get()
    stored_groups = getattr(layer_cache, "head_chunk_groups", None)
    stored_chunk = getattr(layer_cache, "head_chunk_size", None)
    if stored_groups != head_groups or stored_chunk != head_chunk:
      raise RuntimeError("Prefix KV cache was extracted with a different head-chunk layout "
                         f"(stored groups={stored_groups}, chunk={stored_chunk}; "
                         f"requested groups={head_groups}, chunk={head_chunk}).")
  handles = comm.send_qkv(query, key, value)
  store_k, store_v = [], []
  for chunk_id, handle in enumerate(handles):
    q_chunk, k_chunk, v_chunk = handle.wait()
    seq_len = q_chunk.shape[1] - cp_pad
    q_chunk = q_chunk[:, :seq_len]
    k_chunk = k_chunk[:, :seq_len]
    v_chunk = v_chunk[:, :seq_len]
    if layer_cache is not None:
      if kv_cache_mode == "extract" and cache_write_slice is not None:
        store_k.append(k_chunk[:, cache_write_slice])
        store_v.append(v_chunk[:, cache_write_slice])
      elif kv_cache_mode == "cached":
        head_slice = slice(chunk_id * head_chunk, (chunk_id + 1) * head_chunk)
        k_chunk = torch.cat([cached[0][:, :, head_slice], k_chunk], dim=1)
        v_chunk = torch.cat([cached[1][:, :, head_slice], v_chunk], dim=1)
    out = _qwen21_attention_dispatch(
      q_chunk,
      k_chunk,
      v_chunk,
      attention_mask,
      segments,
      key_valid,
      processor._attention_backend,
    )
    out = out.type_as(q_chunk)
    if cp_pad:
      pad_shape = list(out.shape)
      pad_shape[1] = cp_pad
      out = torch.cat([out, out.new_zeros(pad_shape)], dim=1)
    comm.send_o(chunk_id, out)
  if store_k:
    assert len(store_k) == head_groups
    layer_cache.store(torch.cat(store_k, dim=2), torch.cat(store_v, dim=2))
    layer_cache.head_chunk_groups = head_groups
    layer_cache.head_chunk_size = head_chunk
  hidden_states = comm.wait_o()
  hidden_states = hidden_states.flatten(2, 3).type_as(query)
  hidden_states = attn.to_out[0](hidden_states)
  return attn.to_out[1](hidden_states)


def _patch_attn_processor_for_cp() -> None:
  """Run full-sequence Ulysses attention with head-sharded prefix KV caches.

  Q/K/V are projected on local sequence shards, then redistributed from
  `[B, S_LOCAL, H_GLOBAL, D]` to `[B, S_GLOBAL, H_LOCAL, D]`. Block-causal masks and segments keep
  their original global indices. The output all-to-all restores the block's local sequence layout.

  Every dispatch opts out with `parallel_config=None` because communication is explicit here.
  `cp_meta` is `(communicator, global_sequence_padding, ulysses_degree)` for the standard path and
  carries two extra fields `(cp_config, head_groups)` when context parallelism runs head chunk.
  """

  global _ATTN_PROCESSOR_PATCHED
  if _ATTN_PROCESSOR_PATCHED:
    return

  original_call = QwenImage21AttnProcessor.__call__

  def cp_call(
    self,
    attn: "torch.nn.Module",
    hidden_states: torch.Tensor,
    attention_mask=None,
    rotary_emb=None,
    layer_cache: QwenImage21KVLayerCache = None,
    kv_cache_mode: str = None,
    cache_write_slice: slice = None,
    segments: list = None,
    key_valid: torch.Tensor = None,
    cp_meta: tuple = None,
  ) -> torch.Tensor:
    if cp_meta is None:
      return original_call(
        self,
        attn,
        hidden_states,
        attention_mask=attention_mask,
        rotary_emb=rotary_emb,
        layer_cache=layer_cache,
        kv_cache_mode=kv_cache_mode,
        cache_write_slice=cache_write_slice,
        segments=segments,
        key_valid=key_valid,
      )

    comm, cp_pad, cp_size = cp_meta[:3]
    head_groups = int(cp_meta[4]) if len(cp_meta) >= 5 else 0
    if head_groups > 1:
      if torch.compiler.is_compiling():
        import torch._inductor.config as inductor_config
        if inductor_config.triton.cudagraphs:
          raise RuntimeError(
            "Qwen-Image 2.1 ulysses_head_chunk does not support CUDA Graph capture; "
            "compile with cudagraphs disabled.")
      return _qwen21_head_chunk_attention(
        self,
        attn,
        hidden_states,
        attention_mask,
        rotary_emb,
        layer_cache,
        kv_cache_mode,
        cache_write_slice,
        segments,
        key_valid,
        cp_pad,
        cp_size,
        cp_meta[3],
        head_groups,
      )
    query, key, value, _ = _qwenimage21_prepare_qkv(attn, hidden_states, rotary_emb, None, None,
                                                    None)
    local_heads = query.shape[2]
    if local_heads % cp_size != 0:
      raise NotImplementedError(
        f"Qwen-Image 2.1 CP requires the local attention head count after TP ({local_heads}) "
        f"to be divisible by ulysses_size ({cp_size}).")

    # Metadata contains the sequence length on some communication backends; prefill and cached
    # steps have different lengths, so refresh it for every attention call.
    comm.init_meta(query)
    query_wait = comm.send_q(query)
    key_wait = comm.send_k(key)
    value_wait = comm.send_v(value)
    query = query_wait.wait()
    key = key_wait.wait()
    value = value_wait.wait()

    seq_len = query.shape[1] - cp_pad
    query = query[:, :seq_len]
    key = key[:, :seq_len]
    value = value[:, :seq_len]

    if layer_cache is not None:
      if kv_cache_mode == "extract" and cache_write_slice is not None:
        layer_cache.store(key[:, cache_write_slice].clone(), value[:, cache_write_slice].clone())
      elif kv_cache_mode == "cached":
        if getattr(layer_cache, "head_chunk_groups", None):
          raise RuntimeError(
            "Prefix KV cache was produced by the head-chunk path and is stored in a "
            "partition-major head layout; enable ulysses_head_chunk for this run or "
            "rebuild the cache with standard Ulysses.")
        cached_k, cached_v = layer_cache.get()
        key = torch.cat([cached_k, key], dim=1)
        value = torch.cat([cached_v, value], dim=1)

    hidden_states = _qwen21_attention_dispatch(
      query,
      key,
      value,
      attention_mask,
      segments,
      key_valid,
      self._attention_backend,
    )

    if cp_pad:
      pad_shape = list(hidden_states.shape)
      pad_shape[1] = cp_pad
      hidden_states = torch.cat([hidden_states, hidden_states.new_zeros(pad_shape)], dim=1)
    assert hidden_states.shape[1] % cp_size == 0
    hidden_states = comm.send_o(hidden_states).wait()
    hidden_states = hidden_states.flatten(2, 3).type_as(query)
    hidden_states = attn.to_out[0](hidden_states)
    return attn.to_out[1](hidden_states)

  QwenImage21AttnProcessor.__call__ = cp_call
  _ATTN_PROCESSOR_PATCHED = True


@ContextParallelismPlannerRegister.register("QwenImage21")
class QwenImage21ContextParallelismPlanner(ContextParallelismPlanner):
  """Context parallelism for Qwen-Image 2.1 with sharded prefix and target tokens.

  The current sequence is padded and sharded before every block. Attention redistributes Q/K/V to
  full-sequence/local-head layout, so block-causal segments keep their global indices and the prefix
  KV cache stores only this rank's heads. The split/gather lives in `QwenImage21PatchFunctor`, so
  this planner returns an empty hook plan.

  Ring is rejected: it would split the block-causal mask. `ulysses_anything` and flex attention are
  rejected because this model-specific processor implements the standard padded Ulysses path only.
  """

  def patch_functor(self):
    """Return the functor that installs the CP split/gather.

    :returns: The stock Qwen-Image 2.1 patch functor.
    """

    from ...caching.v1.lowering import QwenImage21PatchFunctor

    return QwenImage21PatchFunctor()

  def _apply(
    self,
    transformer: QwenImage21Transformer2DModel,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> Dict:
    if parallelism_config.ring_size is not None and parallelism_config.ring_size > 1:
      raise NotImplementedError(
        "Ring attention is not supported for Qwen-Image 2.1: it would split the block-causal mask. "
        "Use `--parallel-config ulysses=N` instead.")
    if parallelism_config.ulysses_anything:
      raise NotImplementedError(
        "ulysses_anything is not supported for Qwen-Image 2.1: use the standard padded Ulysses "
        "path with `--parallel-config ulysses=N` instead.")
    if parallelism_config.ulysses_head_chunk:
      groups = int(getattr(parallelism_config, "ulysses_head_chunk_groups", 0) or 0)
      if groups == 0:
        raise ValueError(
          "Qwen-Image 2.1 head chunk requires an explicit ulysses_head_chunk_groups (1..4). "
          "Auto grouping is disabled because the prefill and cached steps can resolve different "
          "groups while the prefix KV layout must stay fixed. Set e.g. "
          "ulysses_head_chunk_groups=2.")
      if groups > 1 and int(getattr(parallelism_config, "tp_size", 1) or 1) > 1:
        raise NotImplementedError(
          "Qwen-Image 2.1 head chunk does not support CP+TP: the local head count after TP "
          "changes the head-group layout.")
      if groups > 1 and len(transformer.transformer_blocks):
        heads = int(transformer.transformer_blocks[0].attn.heads)
        ulysses_size = int(parallelism_config.ulysses_size or 1)
        if heads % (ulysses_size * groups) != 0:
          raise ValueError(
            f"ulysses_head_chunk_groups={groups} must divide the local head count after "
            f"Ulysses ({heads // ulysses_size}); got {heads} heads with "
            f"ulysses_size={ulysses_size}.")
    flex_blocks = [
      block for block in transformer.transformer_blocks
      if isinstance(block.attn.processor, QwenImage21FlexAttnProcessor)
    ]
    if flex_blocks:
      raise ValueError(
        "Qwen-Image 2.1 context parallelism requires `QwenImage21AttnProcessor`: the flex "
        "`BlockMask` path describes the full sequence and never communicates. Call "
        "`transformer.set_attn_processor(QwenImage21AttnProcessor())` before enabling parallelism.")

    if not getattr(transformer, "_is_patched", False):
      # Keep the legacy functor path for v1 / standalone CP, while normalized-v2 reuses the
      # pass already applied before cache instrumentation.
      from ...normalization import QWEN_IMAGE21_CP_PASS
      from ...normalization.parallel import ensure_parallel_normalization

      ensure_parallel_normalization(
        transformer,
        QWEN_IMAGE21_CP_PASS,
        legacy_fallback=lambda: self.patch_functor().apply(transformer),
      )

    from ..communicate.primitives import _All2AllComm

    transformer._qwenimage21_cp_comm_factory = _All2AllComm
    _patch_attn_processor_for_cp()
    logger.info("Enabled Qwen-Image 2.1 context parallelism: full-sequence shards with "
                f"head-sharded prefix KV cache (ulysses_size={parallelism_config.ulysses_size}).")

    return {}


@TensorParallelismPlannerRegister.register("QwenImage21Transformer2DModel")
class QwenImage21TensorParallelismPlanner(TensorParallelismPlanner):
  """Tensor parallelism for the single-stream Qwen-Image 2.1 transformer.

  Unlike Qwen-Image 1.x, this model must not shard `attn.heads`: its attention processor
  computes `head_dim = attn.inner_dim // attn.heads`, so a divided head count would multiply
  `head_dim` and break both the QK-norm (`RMSNorm(head_dim)`) and the 3-axis RoPE tables.
  `ColwiseParallel` keeps `use_local_output=True`, so `to_q` returns a local
  `inner_dim / tp` tensor that unflattens into `heads / tp` heads of the full head dim,
  which is what the processor already assumes. The shared `modulation`, `img_in`, `txt_in`,
  `norm_out` and `proj_out` stay replicated.
  """

  def _apply(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    tp_mesh = self.mesh(parallelism_config=parallelism_config)
    transformer, layer_plans = self.parallelize_transformer(
      transformer=transformer,
      tp_mesh=tp_mesh,
    )

    return transformer, layer_plans

  def parallelize_transformer(
    self,
    transformer: QwenImage21Transformer2DModel,
    tp_mesh: DeviceMesh,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    tp_size = tp_mesh.size()
    layer_plans = []

    for _, block in transformer.transformer_blocks.named_children():
      assert isinstance(block, QwenImage21TransformerBlock)
      heads = block.attn.heads
      assert heads % tp_size == 0, (
        f"num_attention_heads ({heads}) must be divisible by tp_size ({tp_size}). "
        f"Available tp sizes: {[size for size in range(1, heads + 1) if heads % size == 0]}. "
        "`attn.heads` is intentionally kept at its full value for this model, so the local "
        "shard is inferred from `inner_dim // tp_size` inside the attention processor.")

      layer_plan = {
        "attn.to_q": ColwiseParallel(),
        "attn.to_k": ColwiseParallel(),
        "attn.to_v": ColwiseParallel(),
        "attn.to_out.0": RowwiseParallel(),
        "img_mlp.proj": ColwiseParallel(),
        "img_mlp.gate_layer": ColwiseParallel(),
        "img_mlp.out": RowwiseParallel(),
      }
      parallelize_module(
        module=block,
        device_mesh=tp_mesh,
        parallelize_plan=layer_plan,
      )
      layer_plans.append(layer_plan)

    return transformer, layer_plans


@ContextParallelismPlannerRegister.register("_QwenImage21")
class _QwenImage21ContextParallelismPlanner(QwenImage21ContextParallelismPlanner):
  """Context parallelism for the cache-dit optimisation pass over Qwen-Image 2.1.

  The split/gather lives in the patch functor, and the fused functor is the only one that
  accepts a transformer whose `__module__` is cache-dit's, so context parallelism has to
  go through it. Everything else is inherited.
  """

  def patch_functor(self):
    """Return the fused functor so the CP split/gather is actually installed.

    :returns: The fused Qwen-Image 2.1 patch functor.
    """

    from ...models.pipelines.qwen_image21.functor import _QwenImage21PatchFunctor

    return _QwenImage21PatchFunctor()


TensorParallelismPlannerRegister.register("_QwenImage21Transformer2DModel")(
  QwenImage21TensorParallelismPlanner)
