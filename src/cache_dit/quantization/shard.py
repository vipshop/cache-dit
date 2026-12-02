"""Local-shard runtime for quantized linear layers under tensor parallelism.

TorchAO inference tensor subclasses (``Float8Tensor`` / ``NVFP4Tensor``) and the
native FP8/NVFP4 modules cannot be sharded by DTensor. Quantized checkpoints are
therefore sharded on the local rank and run with explicit TP collectives,
mirroring ``SVDQW4A4ShardLinear``.
"""

import dataclasses
import types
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


def _local_shard_forward(self, x: torch.Tensor) -> torch.Tensor:
  from torch.distributed.tensor import DTensor

  spec: ShardSpec = self._cache_dit_tp_spec
  local_x = x.to_local() if isinstance(x, DTensor) else x

  if spec.is_rowwise:
    if spec.input_replicate or local_x.shape[-1] == spec.full_in_features:
      chunk = spec.full_in_features // spec.tp_size
      local_x = local_x[..., spec.tp_rank * chunk:(spec.tp_rank + 1) * chunk].contiguous()
    out = F.linear(local_x, self.weight, None)
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
    if self.bias is not None:
      out = out + self.bias
    return out

  if local_x.shape[-1] != spec.full_in_features:
    local_x = _all_gather_last_dim(local_x, spec)
  out = F.linear(local_x, self.weight, self.bias)
  if spec.is_colwise and spec.output_replicate:
    out = _all_gather_last_dim(out, spec)
  return out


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
    weight = getattr(submodule, "weight", None)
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
