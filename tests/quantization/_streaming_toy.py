"""Tiny diffusers transformer and TP planner used by streaming conversion tests."""

from __future__ import annotations

import torch
from diffusers import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config
from torch import nn
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

from cache_dit.distributed.tensor_parallel import parallelize_module
from cache_dit.distributed.transformers.register import (
  TensorParallelismPlanner,
  TensorParallelismPlannerRegister,
)
from cache_dit.distributed.utils import shard_div_attr


class StreamingToyAttention(nn.Module):

  def __init__(self, dim: int, heads: int = 2) -> None:
    super().__init__()
    self.heads = heads
    self.to_q = nn.Linear(dim, dim, bias=True)
    self.to_k = nn.Linear(dim, dim, bias=True)
    self.to_v = nn.Linear(dim, dim, bias=True)
    self.to_out = nn.Linear(dim, dim, bias=True)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    q = self.to_q(hidden_states)
    k = self.to_k(hidden_states)
    v = self.to_v(hidden_states)
    combined = q * 0.5 + k * 0.25 + v
    return self.to_out(combined)


class StreamingToyMLP(nn.Module):

  def __init__(self, dim: int, hidden: int) -> None:
    super().__init__()
    self.fc1 = nn.Linear(dim, hidden, bias=True)
    self.fc2 = nn.Linear(hidden, dim, bias=True)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.fc2(torch.nn.functional.gelu(self.fc1(hidden_states)))


class StreamingToyBlock(nn.Module):

  def __init__(self, dim: int, hidden: int, heads: int = 2) -> None:
    super().__init__()
    self.attn = StreamingToyAttention(dim, heads=heads)
    self.mlp = StreamingToyMLP(dim, hidden)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.mlp(self.attn(hidden_states))


class StreamingToyTransformer(ModelMixin, ConfigMixin):

  @register_to_config
  def __init__(
    self,
    dim: int = 128,
    hidden: int = 256,
    num_layers: int = 2,
    heads: int = 2,
  ) -> None:
    super().__init__()
    self.blocks = nn.ModuleList(
      [StreamingToyBlock(dim, hidden, heads=heads) for _ in range(num_layers)])
    self.norm = nn.LayerNorm(dim)
    self.proj_in = nn.Linear(dim, dim, bias=True)
    self.proj_out = nn.Linear(dim, dim, bias=True)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_states = self.proj_in(hidden_states)
    for block in self.blocks:
      hidden_states = block(hidden_states)
    return self.proj_out(self.norm(hidden_states))


@TensorParallelismPlannerRegister.register("StreamingToyTransformer")
class StreamingToyTensorParallelismPlanner(TensorParallelismPlanner):

  def _apply(
    self,
    transformer: torch.nn.Module,
    parallelism_config,
    **kwargs,
  ):
    tp_mesh = self.mesh(parallelism_config=parallelism_config)
    for block in transformer.blocks:
      shard_div_attr(block.attn, "heads", tp_mesh.size())
      parallelize_module(
        block,
        tp_mesh,
        {
          "attn.to_q": ColwiseParallel(),
          "attn.to_k": ColwiseParallel(),
          "attn.to_v": ColwiseParallel(),
          "attn.to_out": RowwiseParallel(),
          "mlp.fc1": ColwiseParallel(),
          "mlp.fc2": RowwiseParallel(),
        },
      )
    return transformer, []


class StreamingPermuteToyTransformer(StreamingToyTransformer):
  """Toy transformer whose bad planner permutes one weight via ``.data =``."""


@TensorParallelismPlannerRegister.register("StreamingPermuteToyTransformer")
class StreamingPermuteTensorParallelismPlanner(StreamingToyTensorParallelismPlanner):

  def _apply(self, transformer, parallelism_config, **kwargs):
    weight = transformer.blocks[0].attn.to_q.weight
    weight.data = weight.data.transpose(0, 1).contiguous()
    return super()._apply(transformer, parallelism_config, **kwargs)


class StreamingCopyToyTransformer(StreamingToyTransformer):
  """Toy transformer whose bad planner mutates weights via ``copy_``."""


@TensorParallelismPlannerRegister.register("StreamingCopyToyTransformer")
class StreamingCopyTensorParallelismPlanner(StreamingToyTensorParallelismPlanner):

  def _apply(self, transformer, parallelism_config, **kwargs):
    weight = transformer.blocks[0].attn.to_q.weight
    weight.data.copy_(torch.zeros_like(weight.data))
    return super()._apply(transformer, parallelism_config, **kwargs)


class StreamingHeadsConfigToyTransformer(StreamingToyTransformer):
  """Toy transformer whose planner mutates the config (anyflow-style heads division)."""


@TensorParallelismPlannerRegister.register("StreamingHeadsConfigToyTransformer")
class StreamingHeadsConfigTensorParallelismPlanner(StreamingToyTensorParallelismPlanner):

  def _apply(self, transformer, parallelism_config, **kwargs):
    from diffusers.configuration_utils import FrozenDict

    tp_mesh = self.mesh(parallelism_config=parallelism_config)
    internal = getattr(transformer, "_internal_dict", None)
    if internal is not None and "heads" in internal:
      mutated = dict(internal)
      mutated["heads"] = max(1, int(mutated["heads"]) // tp_mesh.size())
      transformer._internal_dict = FrozenDict(mutated)
    return super()._apply(transformer, parallelism_config, **kwargs)


class StreamingConfigOnlyToyTransformer(StreamingToyTransformer):
  """Toy transformer whose bad planner rewrites config without a recorded attribute shard."""


@TensorParallelismPlannerRegister.register("StreamingConfigOnlyToyTransformer")
class StreamingConfigOnlyTensorParallelismPlanner(StreamingToyTensorParallelismPlanner):

  def _apply(self, transformer, parallelism_config, **kwargs):
    from diffusers.configuration_utils import FrozenDict

    tp_mesh = self.mesh(parallelism_config=parallelism_config)
    internal = getattr(transformer, "_internal_dict", None)
    if internal is not None and "heads" in internal:
      mutated = dict(internal)
      mutated["heads"] = max(1, int(mutated["heads"]) // tp_mesh.size())
      transformer._internal_dict = FrozenDict(mutated)
    for block in transformer.blocks:
      parallelize_module(
        block,
        tp_mesh,
        {
          "attn.to_q": ColwiseParallel(),
          "attn.to_k": ColwiseParallel(),
          "attn.to_v": ColwiseParallel(),
          "attn.to_out": RowwiseParallel(),
          "mlp.fc1": ColwiseParallel(),
          "mlp.fc2": RowwiseParallel(),
        },
      )
    return transformer, []


class StreamingReturnedConfigToyTransformer(StreamingToyTransformer):
  """Toy planner hides an in-place input config rewrite behind a returned shallow copy."""


@TensorParallelismPlannerRegister.register("StreamingReturnedConfigToyTransformer")
class StreamingReturnedConfigTensorParallelismPlanner(StreamingToyTensorParallelismPlanner):

  def _apply(self, transformer, parallelism_config, **kwargs):
    import copy
    from diffusers.configuration_utils import FrozenDict

    planned, layer_plans = super()._apply(transformer, parallelism_config, **kwargs)
    returned = copy.copy(planned)
    internal = getattr(transformer, "_internal_dict", None)
    if internal is not None and "heads" in internal:
      mutated = dict(internal)
      mutated["heads"] = max(1, int(mutated["heads"]) // 2)
      transformer._internal_dict = FrozenDict(mutated)
    return returned, layer_plans


class StreamingBufferToy(nn.Module):
  """Meta shell carrying a non-persistent buffer; streaming conversion must fail closed."""

  def __init__(self, dim: int = 16) -> None:
    super().__init__()
    self.proj = nn.Linear(dim, dim, bias=True)
    self.register_buffer("rope", torch.empty(4, device="meta"), persistent=False)


class StreamingAttributeToy(nn.Module):
  """Meta shell carrying a plain tensor attribute; streaming conversion must fail closed."""

  def __init__(self, dim: int = 16) -> None:
    super().__init__()
    self.proj = nn.Linear(dim, dim, bias=True)
    self.freqs = torch.empty(4, device="meta")
