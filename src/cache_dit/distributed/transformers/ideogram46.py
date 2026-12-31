"""Ideogram-4.6 distributed parallelism planners (CP + TP).

Ideogram 4.6 packs ``[left-pad][text][reference latents][image]`` into one sequence and
runs a single 34-block ``Ideogram46Transformer2DModel`` stack.  Unlike Ideogram 4, the
text features (``encoder_hidden_states``) and the reference latents
(``reference_hidden_states``) are prefix-aligned tensors that are *shorter* than the packed
sequence (``(B, text_seq_len, D)`` and ``(B, cond_len, D)``) and padded to the packed length
inside the forward.  A plain ``_ContextParallelInput(split_dim=1)`` chunk of those tensors
would therefore mis-align against the hidden-states chunk, so the planner uses a hybrid
plan:

- root hooks split ``hidden_states``, ``position_ids`` and ``indicator`` on the packed
  sequence axis (dim 1);
- a minimal instance-level forward wrapper re-slices the prefix-aligned
  ``encoder_hidden_states`` / ``reference_hidden_states`` to the rank's packed window
  ``[rank * local_len, rank * local_len + local_len)``.  A rank window that lies fully past
  a region receives a zero-length slice (never a zero row: both projections carry a bias);
- ``segment_ids`` is deliberately **not** split.  The ``(B, 1, S, S)`` block-diagonal mask
  has to describe the global key axis, and Ulysses all-to-all concatenates the contiguous
  equipartition chunks in rank order, so the recovered global order equals the original
  packed order and no mask permutation is needed.  (For a single prompt the mask is
  ``None`` because there is no left padding.)
- ``final_layer`` gathers dim 1 back to the packed sequence length.

Non-UAA context parallelism requires the packed sequence length to be divisible by
``cp_size`` (the equipartition sharder asserts it).  Ring attention and
``ulysses_anything`` are rejected for the same reasons as Ideogram 4: the segment mask is
always passed to attention when present, Ring needs ``return_lse`` which the native backend
rejects together with a mask, and uneven shards would desynchronize the mask length from
the all-to-all layout.
"""

import functools
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.distributed import DeviceMesh
from torch.distributed.tensor.parallel import (
  ColwiseParallel,
  ParallelStyle,
  RowwiseParallel,
)

from ...attention import _dispatch_attention_fn
from ...logger import init_logger
from ..config import ParallelismConfig
from ..context_parallel import (
  _ContextParallelInput,
  _ContextParallelModelPlan,
  _ContextParallelOutput,
)
from ..tensor_parallel import parallelize_module
from ..utils import shard_div_attr
from .register import (
  ContextParallelismPlanner,
  ContextParallelismPlannerRegister,
  TensorParallelismPlanner,
  TensorParallelismPlannerRegister,
)

logger = init_logger(__name__)


def _patch_attention_processor_for_cp() -> None:
  """Monkey-patch ``Ideogram46AttnProcessor.__call__`` onto cache-dit's CP dispatch.

  Upstream calls diffusers' ``dispatch_attention_fn`` with ``parallel_config``, which only
  understands diffusers' own ``ParallelConfig``.  The fork keeps the exact upstream math
  order -- Q/K/V projection, ``norm_q``/``norm_k`` RMSNorm, then MRoPE on the
  ``(B, L, H, D)`` layout -- and only swaps the dispatch for
  :func:`cache_dit.attention._dispatch_attention_fn`.  ``_rotate_half`` is imported from
  the diffusers module so a future upstream RoPE change surfaces here instead of silently
  diverging from the reference path.

  The fork is inert while the processor carries no ``_cp_config`` (TP-only or cp-free
  runs) and hands control back to the saved upstream ``__call__``.  The patch is
  class-level and idempotent.
  """
  from diffusers.models.transformers.transformer_ideogram4_6 import (
    Ideogram46AttnProcessor,
    _rotate_half,
  )

  if getattr(Ideogram46AttnProcessor, "_cp_patched", False):
    return

  _original_call = Ideogram46AttnProcessor.__call__

  @functools.wraps(_original_call)
  def _patched_call(
    self,
    attn,
    hidden_states,
    attention_mask,
    image_rotary_emb,
  ):
    cp_config = getattr(self, "_cp_config", None)
    if cp_config is None:
      return _original_call(self, attn, hidden_states, attention_mask, image_rotary_emb)

    query = attn.to_q(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))
    key = attn.to_k(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))
    value = attn.to_v(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))

    query = attn.norm_q(query)
    key = attn.norm_k(key)

    cos, sin = image_rotary_emb
    cos = cos.unsqueeze(2)
    sin = sin.unsqueeze(2)
    query = (query * cos) + (_rotate_half(query) * sin)
    key = (key * cos) + (_rotate_half(key) * sin)

    hidden_states = _dispatch_attention_fn(
      query,
      key,
      value,
      attn_mask=attention_mask,
      backend=getattr(self, "_attention_backend", None),
      cp_config=cp_config,
    )
    hidden_states = hidden_states.flatten(2, 3)
    return attn.to_out[0](hidden_states)

  Ideogram46AttnProcessor.__call__ = _patched_call
  Ideogram46AttnProcessor._cp_patched = True


def _slice_prefix_window(
  tensor: Optional[torch.Tensor],
  start: int,
  local_len: int,
) -> Optional[torch.Tensor]:
  """Slice a prefix-aligned conditioning tensor to one rank's packed window.

  :param tensor: Prefix-aligned tensor of shape ``(B, L, D)``, or ``None``.
  :param start: Zero-based start of the rank's local packed window.
  :param local_len: Length of the rank's local packed window.
  :returns: The slice overlapping the window, or a zero-length slice (never a zero row,
    whose bias would leak through the projection) when the window lies past the region.
  """
  if tensor is None:
    return None
  end = min(tensor.shape[1], start + local_len)
  if start >= end:
    return tensor[:, start:start]
  return tensor[:, start:end]


def _patch_forward_for_prefix_aligned_cp(transformer: torch.nn.Module) -> None:
  """Install the instance-level forward wrapper slicing prefix-aligned CP inputs.

  Only the prefix-aligned ``encoder_hidden_states`` / ``reference_hidden_states`` are
  adjusted; everything else is forwarded unchanged to the original bound method.  The
  wrapper is inert while no CP mesh is attached, and an idempotence marker keeps repeated
  planner application from wrapping the forward twice.

  :param transformer: The ``Ideogram46Transformer2DModel`` instance to wrap.
  """
  if getattr(transformer, "_cache_dit_ideogram46_cp_forward_patched", False):
    return
  original_forward = transformer.forward

  @functools.wraps(original_forward)
  def _cp_forward(
    self,
    hidden_states,
    timestep,
    encoder_hidden_states,
    position_ids,
    segment_ids,
    indicator,
    reference_hidden_states=None,
    attention_kwargs=None,
    return_dict=True,
  ):
    cp_config = getattr(self, "_cp_config", None)
    mesh = getattr(cp_config, "_flattened_mesh", None)
    if mesh is not None and mesh.size() > 1:
      local_len = hidden_states.shape[1]
      start = dist.get_rank(mesh.get_group()) * local_len
      encoder_hidden_states = _slice_prefix_window(encoder_hidden_states, start, local_len)
      reference_hidden_states = _slice_prefix_window(reference_hidden_states, start, local_len)
    return original_forward(
      hidden_states=hidden_states,
      timestep=timestep,
      encoder_hidden_states=encoder_hidden_states,
      position_ids=position_ids,
      segment_ids=segment_ids,
      indicator=indicator,
      reference_hidden_states=reference_hidden_states,
      attention_kwargs=attention_kwargs,
      return_dict=return_dict,
    )

  transformer.forward = _cp_forward.__get__(transformer, type(transformer))
  transformer._cache_dit_ideogram46_cp_forward_patched = True


@ContextParallelismPlannerRegister.register("Ideogram46Transformer2DModel")
class Ideogram46ContextParallelismPlanner(ContextParallelismPlanner):
  """Context-parallel planner for Ideogram 4.6.

  The plan is a single root split plus one gather:

  - root forward: ``hidden_states`` and ``position_ids`` are split on dim 1 with 3 dims,
    ``indicator`` on dim 1 with 2 dims.  Everything the forward derives from them before the
    block loop (token masks, ``input_proj``, ``llm_cond_norm``/``llm_cond_proj``,
    ``embed_image_indicator``, ``reference_latent_indicator``, ``rotary_emb``) is per-token
    and stays local.
  - the prefix-aligned ``encoder_hidden_states`` / ``reference_hidden_states`` are **not**
    in the plan: a minimal instance-level forward wrapper slices them to the rank's packed
    window so they line up with the local ``indicator`` rows.
  - ``segment_ids`` is not split: the ``(B, 1, S, S)`` mask has to describe the global key
    axis, and Ulysses' rank-ordered chunk concat restores the original packed order.
  - ``final_layer`` gathers dim 1 back to the full sequence, so the returned velocity keeps
    the packed layout the pipeline slices the image region from.
  - ``timestep``-derived ``adaln_input`` is ``(B, 1, adaln_dim)``, i.e. sequence
    independent, and is recomputed identically on every rank.

  Non-UAA context parallelism requires the packed sequence length to be divisible by
  ``cp_size``.  Ring attention and ``ulysses_anything`` are rejected (see module docstring).
  """

  def _apply(
    self,
    transformer: Optional[torch.nn.Module] = None,
    parallelism_config: Optional[ParallelismConfig] = None,
    **kwargs,
  ) -> _ContextParallelModelPlan:
    assert transformer is not None, "Transformer must be provided."
    assert parallelism_config is not None, "ParallelismConfig must be provided."

    if parallelism_config.ring_size is not None and parallelism_config.ring_size > 1:
      raise NotImplementedError(
        "Ideogram 4.6 context parallelism does not support Ring attention: the segment mask "
        "is always passed to attention when present, and Ring needs `return_lse`, which the "
        "native backend rejects together with a mask. Use Ulysses (`--parallel-config "
        "ulysses=N`) instead.")
    if parallelism_config.ulysses_anything:
      raise NotImplementedError(
        "Ideogram 4.6 context parallelism does not support `ulysses_anything=true`: the "
        "`(B, 1, S, S)` segment mask describes the equipartitioned global key axis and the "
        "prefix-aligned conditioning is sliced per packed window, so uneven shards would "
        "desynchronize the mask length from the all-to-all layout. Choose a cp_size that "
        "divides the packed sequence length (text/reference condition tokens plus image "
        "tokens).")
    backend = parallelism_config.attention_backend
    if backend not in (None, "native", "_sdpa_cudnn"):
      raise NotImplementedError(
        f"Ideogram 4.6 context parallelism requires a mask-capable native backend, got "
        f"{backend!r}. Use `--attn-config type=native`.")

    _patch_attention_processor_for_cp()
    _patch_forward_for_prefix_aligned_cp(transformer)

    _cp_plan: _ContextParallelModelPlan = {
      "": {
        "hidden_states": _ContextParallelInput(split_dim=1, expected_dims=3),
        "position_ids": _ContextParallelInput(split_dim=1, expected_dims=3),
        "indicator": _ContextParallelInput(split_dim=1, expected_dims=2),
      },
      "final_layer": _ContextParallelOutput(gather_dim=1, expected_dims=3),
    }
    return _cp_plan


@TensorParallelismPlannerRegister.register("Ideogram46Transformer2DModel")
class Ideogram46TensorParallelismPlanner(TensorParallelismPlanner):
  """Tensor-parallel planner for Ideogram 4.6.

  Every block is a plain pre-norm single-stream transformer block: MHA with separate
  ``to_q``/``to_k``/``to_v`` (``num_heads=18``, ``head_dim=256``) and a SwiGLU
  ``feed_forward``.  ``18`` heads divide by ``tp_size=2`` (not by 4), so ``shard_div_attr``
  shrinks ``attention.num_heads`` and the processor's
  ``unflatten(-1, (num_heads, head_dim))`` keeps ``head_dim`` intact for the Q/K RMSNorm
  and MRoPE.  ``to_out.0`` and ``feed_forward.w2`` are ``RowwiseParallel`` and all-reduce
  the partial outputs.

  ``adaln_modulation`` stays replicated on purpose: its output is consumed as
  ``mod.chunk(4, dim=-1)`` into scale/gate pairs, and a contiguous column shard would move
  those chunk boundaries.  The entry/exit projections (``input_proj``, ``ref_latent_proj``,
  ``llm_cond_proj``, ``llm_cond_norm``, ``final_layer``) stay replicated as well.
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
    transformer: torch.nn.Module,
    tp_mesh: DeviceMesh,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    tp_size = tp_mesh.size()
    layer_plans: List[Dict[str, ParallelStyle]] = []
    for _, block in transformer.layers.named_children():
      shard_div_attr(block.attention, "num_heads", tp_size)
      layer_plan: Dict[str, ParallelStyle] = {
        "attention.to_q": ColwiseParallel(),
        "attention.to_k": ColwiseParallel(),
        "attention.to_v": ColwiseParallel(),
        "attention.to_out.0": RowwiseParallel(),
        "feed_forward.w1": ColwiseParallel(),
        "feed_forward.w3": ColwiseParallel(),
        "feed_forward.w2": RowwiseParallel(),
      }
      parallelize_module(module=block, device_mesh=tp_mesh, parallelize_plan=layer_plan)
      layer_plans.append(layer_plan)
    return transformer, layer_plans
