"""Local-shard runtime for quantized linear layers under tensor parallelism.

TorchAO inference tensor subclasses (``Float8Tensor`` / ``NVFP4Tensor``) and the
native FP8/NVFP4 modules cannot be sharded by DTensor. Quantized checkpoints are
therefore sharded on the local rank and run with explicit TP collectives,
mirroring ``SVDQW4A4ShardLinear``.
"""

import dataclasses
import types
from collections.abc import Callable
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F


@dataclasses.dataclass
class ShardSpec:
  """TP placement of a quantized linear whose weight is a local shard.

  :param mesh: TP device mesh.
  :param tp_size: TP world size.
  :param tp_rank: Rank inside ``mesh``.
  :param mode: ``col`` (weight sharded on output features), ``row`` (weight
    sharded on input features) or ``replicate``.
  :param input_replicate: Whether the incoming activation is full-width even
    for a rowwise layer (``RowwiseParallel(input_layouts=Replicate())``).
  :param output_replicate: Whether a colwise output must be all-gathered
    (``ColwiseParallel(output_layouts=Replicate())``).
  :param full_in_features: Global input width before TP sharding.
  :param full_out_features: Global output width before TP sharding.
  """

  mesh: object
  tp_size: int
  tp_rank: int
  mode: str
  input_replicate: bool = False
  output_replicate: bool = False
  full_in_features: int = 0
  full_out_features: int = 0

  @property
  def group(self):
    return self.mesh.get_group()

  @property
  def is_colwise(self) -> bool:
    return self.mode == "col"

  @property
  def is_rowwise(self) -> bool:
    return self.mode == "row"

  @property
  def is_replicate(self) -> bool:
    return self.mode == "replicate"


class TpShardLinearMixin:
  """Protocol mixin for TP-sharded quantized linear subclasses supporting SM120 overlap."""

  _cache_dit_tp_spec: ShardSpec
  _overlap_plan: int | dict[int, int] | None

  def _init_tp_shard(self, spec: ShardSpec) -> None:
    self._cache_dit_tp_spec = spec
    self._overlap_plan = None

  def tp_overlap_spec(self) -> tuple[int, int, str] | None:
    """Return ``(Npad, Kpad, mode)`` if this shard supports SM120 rowwise overlap."""
    return None

  def is_tp_overlap_active(self) -> bool:
    return self._overlap_plan is not None

  def bind_tp_overlap(self, plan: int | dict[int, int]) -> Callable[[], None]:
    self._overlap_plan = plan

    def _detach() -> None:
      self._overlap_plan = None

    return _detach

  def _active_overlap_plan(self, rows: int) -> int | None:
    plan = self._overlap_plan
    return plan.get(rows) if isinstance(plan, dict) else plan


def spec_from_dtensor(
  weight: "torch.distributed.tensor.DTensor",
  full_in_features: int,
  full_out_features: int,
  input_replicate: bool = False,
  output_replicate: bool = False,
) -> ShardSpec:
  placement = weight.placements[0]
  if placement.is_shard(0):
    mode = "col"
  elif placement.is_shard(1):
    mode = "row"
  elif placement.is_replicate():
    mode = "replicate"
  else:
    raise NotImplementedError(
      f"Quantized TP supports Shard(0), Shard(1) or Replicate weights, got {placement}.")
  mesh = weight.device_mesh
  return ShardSpec(
    mesh=mesh,
    tp_size=mesh.size(),
    tp_rank=mesh.get_local_rank(),
    mode=mode,
    input_replicate=input_replicate,
    output_replicate=output_replicate,
    full_in_features=full_in_features,
    full_out_features=full_out_features,
  )


def _all_gather_last_dim(tensor: torch.Tensor, spec: ShardSpec) -> torch.Tensor:
  parts = [
    torch.empty_like(tensor, memory_format=torch.contiguous_format) for _ in range(spec.tp_size)
  ]
  dist.all_gather(parts, tensor.contiguous(), group=spec.group)
  return torch.cat(parts, dim=-1)


def slice_rowwise_input(x: torch.Tensor, spec: ShardSpec) -> torch.Tensor:
  """Return the rank-local input slice for a rowwise TP shard."""
  from torch.distributed.tensor import DTensor

  local_x = x.to_local() if isinstance(x, DTensor) else x
  if local_x.shape[-1] == spec.full_in_features:
    chunk = (spec.full_in_features + spec.tp_size - 1) // spec.tp_size
    return local_x[..., spec.tp_rank * chunk:(spec.tp_rank + 1) * chunk]
  return local_x


def prepare_non_rowwise_input(x: torch.Tensor, spec: ShardSpec) -> torch.Tensor:
  """Unwrap DTensor and all-gather sharded activations for colwise/replicate shards."""
  from torch.distributed.tensor import DTensor

  local_x = x.to_local() if isinstance(x, DTensor) else x
  if local_x.shape[-1] != spec.full_in_features:
    return _all_gather_last_dim(local_x, spec)
  return local_x


def finalize_non_rowwise_output(out: torch.Tensor, spec: ShardSpec) -> torch.Tensor:
  """All-gather colwise shard outputs when the TP style requests Replicate output."""
  if spec.is_colwise and spec.output_replicate:
    return _all_gather_last_dim(out, spec)
  return out


def _local_shard_forward(self, x: torch.Tensor) -> torch.Tensor:
  spec: ShardSpec = self._cache_dit_tp_spec
  if spec.is_rowwise:
    local_x = slice_rowwise_input(x, spec).contiguous()
    out = F.linear(local_x, self.weight, None)
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
    return out if self.bias is None else out + self.bias

  local_x = prepare_non_rowwise_input(x, spec)
  out = F.linear(local_x, self.weight, self.bias)
  return finalize_non_rowwise_output(out, spec)


def resolve_style_flags(style_flags: dict, name: str) -> tuple[bool, bool]:
  """Resolve ``(input_replicate, output_replicate)`` for an absolute module path.

  Planners record ``_tp_layer_style_flags`` per block, keyed by names relative to the block, so
  the longest key matching ``name`` on a boundary wins. This keeps ``to_q`` from shadowing
  ``attn.to_q`` when both are present.

  :param style_flags: ``{relative_layer_name: (input_replicate, output_replicate)}``.
  :param name: Absolute module path inside the transformer.
  :returns: The replicate flags, or ``(False, False)`` when no key matches.
  """

  matched = None
  for key in style_flags:
    if name == key or name.endswith(f".{key}"):
      if matched is None or len(key) > len(matched):
        matched = key
  if matched is None:
    return False, False
  return style_flags[matched]


def is_torchao_quantized_weight(weight: object) -> bool:
  """Whether ``weight`` is a TorchAO inference tensor subclass."""
  return (type(weight).__module__.startswith("torchao") and hasattr(weight, "dequantize"))


def dequantize_torchao_weights(module: torch.nn.Module) -> int:
  """Replace quantized TorchAO linear weights with dense bf16 parameters.

  Quantized checkpoints are restored with tensor-subclass weights, which DTensor cannot shard.
  Dequantizing before the TP plan lets PyTorch shard ordinary parameters; the quantizer re-quantizes
  the local shards afterwards.

  :param module: Transformer whose linear weights should be densified.
  :returns: Number of dequantized layers.
  """
  count = 0
  for submodule in module.modules():
    # TODO(tp-sp): Read _parameters directly to skip TensorParallelLinear's read-only weight property.
    weight = submodule._parameters.get("weight")
    if not is_torchao_quantized_weight(weight):
      continue
    dense = weight.dequantize()
    dtype = getattr(weight, "orig_dtype", dense.dtype)
    submodule.weight = torch.nn.Parameter(dense.to(dtype=dtype).contiguous(), requires_grad=False)
    if hasattr(submodule, "_is_inner_quantized"):
      del submodule._is_inner_quantized
    count += 1
  return count


def clear_tp_hooks(module: torch.nn.Module) -> None:
  """Remove the hooks ``distribute_module`` installed on a tensor-parallel layer."""
  for attr in (
      "_forward_pre_hooks",
      "_forward_hooks",
      "_backward_pre_hooks",
      "_backward_hooks",
      "_full_backward_hooks",
      "_state_dict_hooks",
      "_load_state_dict_pre_hooks",
  ):
    hooks = getattr(module, attr, None)
    if isinstance(hooks, dict):
      hooks.clear()


def localize_linear(
  linear: torch.nn.Linear,
  style_flags: dict[str, tuple[bool, bool]],
  full_name: str,
) -> tuple[torch.nn.Linear, ShardSpec | None]:
  """Return a rank-local ``nn.Linear`` shell and its ``ShardSpec`` when ``linear`` is sharded."""
  resolved = resolve_local_weight(linear)
  if resolved is None:
    return linear, None
  local_weight, local_bias, spec = resolved
  local = torch.nn.Linear(
    local_weight.shape[1],
    local_weight.shape[0],
    bias=False,
    device="meta",
  )
  local.weight = torch.nn.Parameter(local_weight, requires_grad=False)
  if local_bias is not None:
    local.bias = torch.nn.Parameter(local_bias, requires_grad=False)
  if spec.tp_size <= 1:
    return local, None
  spec.input_replicate, spec.output_replicate = resolve_style_flags(style_flags, full_name)
  return local, spec


def install_sharded_linear(module: torch.nn.Module, spec: ShardSpec) -> None:
  """Run ``module`` as a local quantized shard with explicit TP collectives."""
  from ..logger import init_logger

  previous = getattr(module, "forward", None)
  if previous is not None and getattr(previous, "__func__",
                                      None) not in (torch.nn.Linear.forward, None):
    init_logger(__name__).warning(
      "Overriding a patched forward on a quantized TP layer (%s); check that no CP/offload hook "
      "depends on it.", module.__class__.__name__)
  clear_tp_hooks(module)
  module._cache_dit_tp_spec = spec
  module.forward = types.MethodType(_local_shard_forward, module)


def resolve_local_weight(
  module: torch.nn.Module,
) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor], Optional[ShardSpec]]]:
  """Return the local bf16 shard of a DTensor weight, or ``None`` for plain weights."""
  from torch.distributed.tensor import DTensor

  weight = getattr(module, "weight", None)
  if not isinstance(weight, DTensor):
    return None
  full_in = getattr(module, "in_features", 0)
  full_out = getattr(module, "out_features", 0)
  spec = spec_from_dtensor(weight, full_in, full_out)
  local_w = weight.to_local().contiguous()
  bias = getattr(module, "bias", None)
  local_b = None
  if bias is not None:
    local_b = bias.to_local().contiguous() if isinstance(bias, DTensor) else bias.contiguous()
  return local_w, local_b, spec
