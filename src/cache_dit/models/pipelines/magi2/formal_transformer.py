"""Formal MAGI-2 transformer: layer stack, block container and outer model.

Mirrors the released ``sand-ai/MAGI-2`` module tree (``pre_adapter``, ``block.layers.N``,
``post_adapter``) and the formal reference forward in
``vllm-omni/vllm_omni/diffusion/models/magi2/modeling.py`` (Apache-2.0, Copyright (c) 2026
SandAI): tokens stay in modality-sorted order through the block, attention handles its own
sequence-order permutation, and the first release supports TP8/SP1 only (no Ulysses/Ring context
parallelism and no sequence splitting inside the model).
"""

import dataclasses
import json
from pathlib import Path

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin
from diffusers.models.modeling_utils import ModelMixin

from .formal_configuration import Magi2FormalConfig
from .formal_layers import (
  NUM_MODALITY,
  TEXT,
  _apply_formal_with_fp32_guard,
  _FormalFP32GuardMixin,
  Magi2FormalAttention,
  Magi2FormalHyperConnection,
  Magi2FormalMLP,
  Magi2FormalMoELayer,
  Magi2FormalPostAdapter,
  Magi2FormalPreAdapter,
  assert_formal_fp32_whitelist,
)

__all__ = [
  "FormalForwardContext",
  "Magi2FormalTransformer",
  "Magi2FormalTransformerBlock",
  "Magi2FormalTransformerLayer",
  "assert_formal_fp32_whitelist",
]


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


class Magi2FormalTransformerLayer(_FormalFP32GuardMixin, nn.Module):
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
               packed_experts: bool | None = None) -> None:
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

  def __init__(self, config=None, *, packed_experts: bool | None = None) -> None:
    super().__init__()
    if config is None:
      config = Magi2FormalConfig()
    elif isinstance(config, dict):
      config = Magi2FormalConfig.from_dict(config)
    if not isinstance(config, Magi2FormalConfig):
      raise TypeError(f"formal MAGI-2 block needs Magi2FormalConfig, got {type(config).__name__}")
    if packed_experts is not None:
      config = dataclasses.replace(config, packed_experts=packed_experts)
    config.validate()
    self.register_to_config(**config.to_dict())
    self.block_config = config
    self.packed_experts = config.packed_experts
    self._is_tp_sharded = False
    self.layers = nn.ModuleList(
      Magi2FormalTransformerLayer(config, index, packed_experts=config.packed_experts)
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

  config_name = "config.json"
  _repeated_blocks = ["Magi2FormalTransformerLayer"]
  _layerwise_offload_blocks_attrs = ["block"]
  _supports_gradient_checkpointing = False

  def __init__(self, config=None, *, packed_experts: bool | None = None) -> None:
    super().__init__()
    if config is None:
      config = Magi2FormalConfig()
    elif isinstance(config, dict):
      config = Magi2FormalConfig.from_dict(config)
    if not isinstance(config, Magi2FormalConfig):
      raise TypeError(f"formal MAGI-2 transformer needs Magi2FormalConfig, got "
                      f"{type(config).__name__}")
    if packed_experts is not None:
      config = dataclasses.replace(config, packed_experts=packed_experts)
    config.validate()
    self.config = config
    self.packed_experts = config.packed_experts
    self.pre_adapter = Magi2FormalPreAdapter(config)
    self.post_adapter = Magi2FormalPostAdapter(config)
    self.block = Magi2FormalTransformerBlock(config)

  def save_config(self, save_directory) -> None:
    """Save the formal architecture and packed-shell runtime flag as JSON.

    :param save_directory: Directory receiving ``config.json``.
    """

    config = self.config
    payload = dict(config) if isinstance(config, dict) else config.to_dict()
    if not isinstance(config, Magi2FormalConfig):
      payload["packed_experts"] = bool(payload.get("packed_experts", self.packed_experts))
    else:
      payload["packed_experts"] = config.packed_experts
    root = Path(save_directory)
    root.mkdir(parents=True, exist_ok=True)
    with (root / self.config_name).open("w", encoding="utf-8") as handle:
      json.dump(payload, handle, indent=2, sort_keys=True)
      handle.write("\n")

  @classmethod
  def load_config(cls, save_directory):
    """Load a formal JSON config from a component directory or explicit file.

    :param save_directory: Component directory or ``config.json`` path.
    :returns: Plain mapping accepted by :meth:`from_config`.
    """

    path = Path(save_directory)
    if path.is_dir():
      path = path / cls.config_name
    with path.open("r", encoding="utf-8") as handle:
      return json.load(handle)

  @classmethod
  def from_dict(cls, config) -> "Magi2FormalTransformer":
    """Rebuild an outer formal transformer from a plain mapping.

    :param config: Mapping accepted by :meth:`Magi2FormalConfig.from_dict`.
    :returns: A newly constructed outer transformer.
    """

    return cls(Magi2FormalConfig.from_dict(dict(config)))

  @classmethod
  def from_config(cls, config=None, **kwargs) -> "Magi2FormalTransformer":
    """Rebuild an outer formal transformer from its saved component config.

    :param config: Mapping accepted by :meth:`Magi2FormalConfig.from_dict`.
    :param kwargs: Unused extra keyword arguments.
    :returns: A newly constructed outer transformer.
    """

    if config is None:
      raise ValueError("Magi2FormalTransformer.from_config requires a config mapping")
    return cls(Magi2FormalConfig.from_dict(dict(config)))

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
