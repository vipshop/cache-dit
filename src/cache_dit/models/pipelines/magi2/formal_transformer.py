"""Formal MAGI-2 transformer: layer stack, block container and outer model.

Mirrors the released ``sand-ai/MAGI-2`` module tree (``pre_adapter``, ``block.layers.N``,
``post_adapter``) and the formal reference forward in
``vllm-omni/vllm_omni/diffusion/models/magi2/modeling.py`` (Apache-2.0, Copyright (c) 2026
SandAI): tokens stay in modality-sorted order through the block, attention handles its own
sequence-order permutation, and the first release supports TP8/SP1 only (no Ulysses/Ring context
parallelism and no sequence splitting inside the model).
"""

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin
from diffusers.models.modeling_utils import ModelMixin

from .formal_configuration import Magi2FormalConfig
from .formal_layers import (
  NUM_MODALITY,
  TEXT,
  Magi2FormalAttention,
  Magi2FormalHyperConnection,
  Magi2FormalMLP,
  Magi2FormalMoELayer,
  Magi2FormalMultiHeadMoE,
  Magi2FormalPostAdapter,
  Magi2FormalPreAdapter,
  Magi2FormalRMSNorm,
)

__all__ = [
  "FormalForwardContext",
  "Magi2FormalTransformer",
  "Magi2FormalTransformerBlock",
  "Magi2FormalTransformerLayer",
  "assert_formal_fp32_whitelist",
]


def _formal_fp32_paths(module: nn.Module) -> tuple:
  """Return every parameter/buffer path covered by the formal FP32 whitelist."""

  paths = set()

  def _add(prefix, name):
    paths.add(f"{prefix}.{name}" if prefix else name)

  for prefix, child in module.named_modules():
    if isinstance(child, (Magi2FormalRMSNorm, Magi2FormalPreAdapter, Magi2FormalPostAdapter)):
      for name, _ in child.named_parameters(recurse=True):
        _add(prefix, name)
    if isinstance(child, Magi2FormalHyperConnection):
      _add(prefix, "bias")
      _add(prefix, "proj.weight")
    if isinstance(child, Magi2FormalAttention):
      _add(prefix, "linear_g.weight")
      _add(prefix, "sinks")
    if isinstance(child, Magi2FormalMultiHeadMoE):
      if child.packed:
        if child.magi2_packed_ready:
          _add(prefix, "bias")
      else:
        _add(prefix, "router.weight")
        _add(prefix, "router.expert_bias")
  return tuple(sorted(paths))


def assert_formal_fp32_whitelist(module: nn.Module) -> None:
  """Assert that every formal FP32-only weight and buffer is present and still FP32.

  Loaders should call this after materialization. It covers q/k and other RMSNorms, mHC
  projections/biases, ``linear_g``, full attention sinks, reference router state, packed expert
  bias, and pre/post adapters without casting any tensor.

  :param module: Formal transformer block or outer transformer.
  :raises ValueError: When a whitelisted tensor is missing or has silently changed dtype.
  """

  tensors = dict(module.named_parameters())
  tensors.update(dict(module.named_buffers()))
  for path in _formal_fp32_paths(module):
    tensor = tensors.get(path)
    if tensor is None:
      raise ValueError(f"formal FP32 whitelist tensor {path!r} is missing")
    if tensor.dtype != torch.float32:
      raise ValueError(f"formal FP32 whitelist tensor {path!r} must stay torch.float32, got "
                       f"{tensor.dtype}")


def _apply_formal_with_fp32_guard(module: nn.Module, fn, recurse: bool, super_apply):
  """Preflight FP32 dtype preservation before recursing, then verify the result."""

  assert_formal_fp32_whitelist(module)
  tensors = dict(module.named_parameters())
  tensors.update(dict(module.named_buffers()))
  devices = {tensors[path].device for path in _formal_fp32_paths(module)}
  for device in devices:
    probe = fn(torch.empty(0, dtype=torch.float32, device=device))
    if not isinstance(probe, torch.Tensor) or probe.dtype != torch.float32:
      raise ValueError("formal MAGI-2 FP32 whitelist tensors cannot be cast; use device-only "
                       "migration and leave q/k norms, mHC, linear_g, adapters and sinks in FP32")
  applied = super_apply(fn, recurse=recurse)
  assert_formal_fp32_whitelist(module)
  return applied


class FormalForwardContext:
  """Request-scoped layout shared by every formal layer of one forward.

  Inside the layers the rows are sorted by modality (video, audio, text), so a per-modality weight
  applies to a contiguous slice; ``sizes`` are the slice lengths. ``split_sizes`` are the
  per-rank row counts (SP1 only: ``[tokens]``); the first ``valid`` rows of the sequence are
  tokens and the rest are padding.

  :param modality: ``[tokens]`` modality ids in sequence order.
  :param valid: Number of leading token rows in sequence order.
  :param split_sizes: Sequence-parallel row counts; only SP1 ``[tokens]`` is accepted.
  :param video_rows: Number of video token rows (carried for parity with the reference context).
  """

  def __init__(self,
               modality: torch.Tensor,
               valid: int,
               split_sizes=None,
               video_rows: int = 0) -> None:
    if modality.ndim != 1:
      raise ValueError("modality must be a one-dimensional tensor")
    if modality.numel() and (bool((modality < 0).any()) or bool((modality >= NUM_MODALITY).any())):
      raise ValueError("modality ids must be in [0, 2] for the formal MAGI-2 network")
    total = int(modality.shape[0])
    valid = int(valid)
    if not 0 <= valid <= total:
      raise ValueError(f"valid rows {valid} outside [0, {total}]")
    if split_sizes is not None and list(split_sizes) != [total]:
      raise NotImplementedError("formal MAGI-2 supports SP=1 only; got split_sizes="
                                f"{list(split_sizes)}")
    self.modality = modality
    self.valid = valid
    self.split_sizes = [total]
    self.video_rows = int(video_rows)
    self.perm = torch.argsort(modality, stable=True)
    self.inv_perm = torch.argsort(self.perm)
    self.sizes = [int(value) for value in torch.bincount(modality, minlength=NUM_MODALITY)]
    self.groups = modality[self.perm].to(torch.int32)


class Magi2FormalTransformerLayer(nn.Module):
  """One formal MAGI-2 layer: attention, mHC hyper-connect and a dense or MoE MLP.

  :param config: Formal architecture config.
  :param layer_index: Zero-based depth index; selects the MoE/dense and multimodal variants.
  :param tp_group: Parameter-parallel group; defaults to the installed group.
  :param packed_experts: Build MoE routed experts as a parameter-free packed FlashInfer shell.
  """

  def __init__(self,
               config: Magi2FormalConfig,
               layer_index: int,
               *,
               tp_group=None,
               packed_experts: bool = False) -> None:
    super().__init__()
    self.config = config
    self.layer_index = layer_index
    num_modality = NUM_MODALITY if layer_index in config.multimodal_layers else 1
    self.num_modality = num_modality
    self.n = config.num_streams
    self.attention = Magi2FormalAttention(config, num_modality=num_modality, tp_group=tp_group)
    if layer_index in config.moe.layers:
      self.mlp = Magi2FormalMoELayer(config, tp_group=tp_group, packed=packed_experts)
    else:
      self.mlp = Magi2FormalMLP(config, num_modality=num_modality, tp_group=tp_group)
    mhc_kwargs = {
      "sinkhorn_iterations": config.sinkhorn_iterations,
      "sinkhorn_epsilon": config.sinkhorn_epsilon,
    }
    self.mhc_attn = Magi2FormalHyperConnection(config.num_streams, config.hidden_size, num_modality,
                                               **mhc_kwargs)
    self.mhc_mlp = Magi2FormalHyperConnection(config.num_streams, config.hidden_size, num_modality,
                                              **mhc_kwargs)

  def shard_for_tp(self, tp_group) -> None:
    """Shard this layer's projections and local expert rows in place.

    :param tp_group: Parameter-parallel group.
    """

    if tp_group.world_size <= 1:
      return
    self.attention.shard_for_tp(tp_group)
    if isinstance(self.mlp, Magi2FormalMoELayer):
      self.mlp.shard_for_tp(tp_group)
    else:
      self.mlp.gate_up_proj.shard_for_tp(tp_group)
      self.mlp.down_proj.shard_for_tp(tp_group)

  def forward(self, hidden_states: torch.Tensor, rope: torch.Tensor,
              ctx: FormalForwardContext) -> torch.Tensor:
    """Run one formal layer on modality-sorted hidden states.

    :param hidden_states: ``[tokens, virtual_width]`` stack input in modality order.
    :param rope: ``[tokens, rope_width]`` FP32 rotary table in sequence order.
    :param ctx: Request-scoped forward context.
    :returns: ``[tokens, virtual_width]`` stack output in modality order.
    """

    rows = hidden_states.shape[0]
    streams = hidden_states.view(rows, self.n, -1)
    h_post, h_res, branch = self.mhc_attn.pre(streams, ctx)
    attention_out = self.attention(branch, rope, ctx)
    streams = Magi2FormalHyperConnection.post(streams, attention_out, h_post, h_res)
    h_post, h_res, branch = self.mhc_mlp.pre(streams, ctx)
    mlp_out = self.mlp(branch, ctx)
    streams = Magi2FormalHyperConnection.post(streams, mlp_out, h_post, h_res)
    return streams.reshape(rows, -1)


class Magi2FormalTransformerBlock(ModelMixin, ConfigMixin):
  """The formal layer stack container; this is the module cache-dit caches and parallelizes.

  Deriving from ``ModelMixin`` lets cache-dit's tensor-parallel dispatch reach the model-owned
  ``shard_for_tp`` and register the formal planner under this exact class name. A generic
  ``_cache_dit_tp_plan`` is rejected on assignment and by the planner, because the grouped/MoE
  layouts cannot be expressed as a DTensor ``parallelize_module`` plan.

  :param config: Formal architecture config or a plain mapping (rebuilt via
    :meth:`Magi2FormalConfig.from_dict`).
  :param packed_experts: Build MoE routed experts as parameter-free packed shells.
  """

  config_name = "config.json"
  _supports_gradient_checkpointing = False
  _repeated_blocks = ["Magi2FormalTransformerLayer"]

  def __init__(self, config=None, *, packed_experts: bool = False) -> None:
    super().__init__()
    if config is None:
      config = Magi2FormalConfig()
    elif isinstance(config, dict):
      config = Magi2FormalConfig.from_dict(config)
    if not isinstance(config, Magi2FormalConfig):
      raise TypeError(f"formal MAGI-2 block needs Magi2FormalConfig, got {type(config).__name__}")
    config.validate()
    self.register_to_config(**config.to_dict())
    self.block_config = config
    self.packed_experts = packed_experts
    self._is_tp_sharded = False
    self.layers = nn.ModuleList(
      Magi2FormalTransformerLayer(config, index, packed_experts=packed_experts)
      for index in range(config.num_layers))

  def __setattr__(self, name, value):
    if name == "_cache_dit_tp_plan" and value:
      raise ValueError(
        "MAGI-2 formal components use the model-owned TP8 sharding; a generic "
        "_cache_dit_tp_plan replay cannot express grouped/MoE shards and is forbidden")
    super().__setattr__(name, value)

  def __iter__(self):
    """Expose the nested layers to layerwise offload backends."""

    return iter(self.layers)

  def _apply(self, fn, recurse: bool = True):
    """Allow device moves but reject any FP32 whitelist cast before child mutation."""

    return _apply_formal_with_fp32_guard(self, fn, recurse, super()._apply)

  @classmethod
  def from_dict(cls, config) -> "Magi2FormalTransformerBlock":
    """Rebuild a block shell from a plain formal config mapping.

    :param config: Mapping accepted by :meth:`Magi2FormalConfig.from_dict`.
    :returns: A newly constructed block.
    """

    return cls(Magi2FormalConfig.from_dict(dict(config)))

  @classmethod
  def from_config(cls, config=None, **kwargs) -> "Magi2FormalTransformerBlock":
    """Rebuild a block shell from a diffusers-style frozen config mapping.

    Overrides ``ConfigMixin.from_config`` so shell construction never loses the formal nested
    config (``moe``).

    :param config: Mapping accepted by :meth:`Magi2FormalConfig.from_dict`.
    :param kwargs: Unused extra keyword arguments.
    :returns: A newly constructed block.
    """

    if config is None:
      raise ValueError("Magi2FormalTransformerBlock.from_config requires a config mapping")
    return cls(Magi2FormalConfig.from_dict(dict(config)))

  def shard_for_tp(self, tp_group) -> None:
    """Shard every layer in place for the formal TP8/SP1 layout.

    :param tp_group: Parameter-parallel group installed by the TP planner.
    :raises RuntimeError: When the block was already sharded.
    """

    from .formal_binding import validate_formal_tp_geometry

    if tp_group.world_size <= 1:
      return
    if self._is_tp_sharded:
      raise RuntimeError("MAGI-2 formal block is already sharded for tensor parallelism")
    validate_formal_tp_geometry(self.block_config, tp_group.world_size, require_formal_tp=True)
    for layer in self.layers:
      layer.shard_for_tp(tp_group)
    self._is_tp_sharded = True

  def forward(self, hidden_states: torch.Tensor, rope: torch.Tensor,
              ctx: FormalForwardContext) -> torch.Tensor:
    """Run the formal layer stack on modality-sorted hidden states.

    :param hidden_states: ``[tokens, virtual_width]`` stack input in modality order.
    :param rope: ``[tokens, rope_width]`` FP32 rotary table in sequence order.
    :param ctx: Request-scoped forward context.
    :returns: ``[tokens, virtual_width]`` stack output in modality order.
    """

    if isinstance(hidden_states, list):
      hidden_states = hidden_states.pop()
    for layer in self.layers:
      hidden_states = layer(hidden_states, rope, ctx)
    return hidden_states


class Magi2FormalTransformer(ModelMixin):
  """Outer formal MAGI-2 transformer matching the released checkpoint tree one-to-one.

  The module tree is ``pre_adapter`` / ``block.layers.*`` / ``post_adapter``, matching the
  released ``model.safetensors`` keys (856 entries for the 40-layer release). The first release
  runs TP8/SP1 only; sequence-parallel splitting is not implemented.

  :param config: Formal architecture config or a plain mapping.
  :param packed_experts: Build MoE routed experts as parameter-free packed shells.
  """

  _repeated_blocks = ["Magi2FormalTransformerLayer"]
  _layerwise_offload_blocks_attrs = ["block"]
  _supports_gradient_checkpointing = False

  def __init__(self, config=None, *, packed_experts: bool = False) -> None:
    super().__init__()
    if config is None:
      config = Magi2FormalConfig()
    elif isinstance(config, dict):
      config = Magi2FormalConfig.from_dict(config)
    if not isinstance(config, Magi2FormalConfig):
      raise TypeError(f"formal MAGI-2 transformer needs Magi2FormalConfig, got "
                      f"{type(config).__name__}")
    config.validate()
    self.config = config
    self.packed_experts = packed_experts
    self.pre_adapter = Magi2FormalPreAdapter(config)
    self.post_adapter = Magi2FormalPostAdapter(config)
    self.block = Magi2FormalTransformerBlock(config, packed_experts=packed_experts)

  @property
  def layers(self) -> nn.ModuleList:
    """Expose the repeated layers for direct access."""

    return self.block.layers

  def _apply(self, fn, recurse: bool = True):
    """Preflight adapters as well as block weights so a rejected cast is atomic."""

    return _apply_formal_with_fp32_guard(self, fn, recurse, super()._apply)

  def prepare_metadata(self,
                       coords: torch.Tensor,
                       modality: torch.Tensor,
                       valid: int,
                       video_rows: int = 0):
    """Compute the request-scoped layout once (SP1: no rank slicing).

    :param coords: ``[tokens, 10]`` (or 9-axis) coordinate rows in sequence order.
    :param modality: ``[tokens]`` modality ids in sequence order.
    :param valid: Number of leading token rows.
    :param video_rows: Number of video token rows.
    :returns: ``(ctx, rope, first_text_row, last_text_row)``.
    """

    total = int(modality.shape[0])
    ctx = FormalForwardContext(modality, valid, [total], video_rows)
    rope = self.pre_adapter.rope(coords)
    is_text = modality == TEXT
    return ctx, rope, 0, int(is_text.sum())

  def shard_for_tp(self, tp_group) -> None:
    """Shard the inner block in place for the formal TP8/SP1 layout.

    :param tp_group: Parameter-parallel group installed by the TP planner.
    """

    self.block.shard_for_tp(tp_group)

  def forward(self,
              x: torch.Tensor,
              text: torch.Tensor,
              coords: torch.Tensor,
              modality: torch.Tensor,
              time_features: torch.Tensor,
              valid: int,
              *,
              video_rows: int = 0,
              packed_metadata=None) -> torch.Tensor:
    """One denoising forward on the whole sequence (SP1 identity, same rows on every rank).

    ``x`` ``[L, max(video_channels, audio_channels)]`` FP32 video/audio latent rows (zeros
    elsewhere); ``text`` ``[n_text, text_in_channels]`` features of the ``TEXT`` rows in row order;
    ``coords`` ``[L, 10]`` (or 9-axis) coordinates; ``modality`` ``[L]``; ``time_features``
    ``[L, time_channel_dim]`` written over the first channels of the modality-sorted embedding.
    The first ``valid`` rows are tokens, the rest padding.

    :param x: Packed noisy latent rows in sequence order.
    :param text: Text feature rows in ``TEXT`` row order.
    :param coords: Coordinate rows in sequence order.
    :param modality: Modality id per row in sequence order.
    :param time_features: Per-row diffusion-time channel written over the leading channels.
    :param valid: Number of leading token rows.
    :param video_rows: Number of video token rows.
    :param packed_metadata: Optional precomputed ``(ctx, rope, first, last)`` tuple.
    :returns: ``[L, max(video_channels, audio_channels)]`` FP32 velocity in sequence order.
    """

    ctx, rope, first, last = (packed_metadata
                              or self.prepare_metadata(coords, modality, valid, video_rows))
    hidden = self.pre_adapter(x, text[first:last], ctx)
    if time_features is not None and time_features.shape[-1] > 0:
      if time_features.shape[-1] > hidden.shape[-1]:
        raise ValueError(f"time_features width {time_features.shape[-1]} exceeds virtual width "
                         f"{hidden.shape[-1]}")
      hidden[:, :time_features.shape[-1]] = time_features[ctx.perm].to(hidden.dtype)
    hidden = self.block(hidden, rope, ctx)
    return self.post_adapter(hidden, ctx)
