"""Pure-local quantization helpers for TorchAO and cache-dit native checkpoints under TP."""

from collections.abc import Iterator

import torch

from ..distributed.tp.layers import TensorParallelLinear
from ..distributed.tp.sharding import replace_submodule
from ..logger import init_logger

logger = init_logger(__name__)


def _restore_fused_mlp_forwards(module: torch.nn.Module) -> int:
  """Undo native fused-MLP forward patches before replacing quantized layers."""
  restored = 0
  for submodule in module.modules():
    for prefix in ("fp8", "fp4"):
      original = getattr(submodule, f"_{prefix}_original_forward", None)
      if original is None:
        continue
      submodule.forward = original
      delattr(submodule, f"_{prefix}_original_forward")
      restored += 1
  for prefix in ("fp8", "fp4"):
    if hasattr(module, f"_{prefix}_fused_mlp_targets"):
      delattr(module, f"_{prefix}_fused_mlp_targets")
  return restored


def dequantize_native_weights(module: torch.nn.Module) -> int:
  """Replace native FP8/NVFP4 modules with dense bf16 ``nn.Linear`` layers."""
  from .fp4.linear import NVFP4Linear
  from .fp8.linear import QW8A8Linear

  _restore_fused_mlp_forwards(module)
  replaced = 0
  for name, child in list(module.named_modules()):
    if not name or not isinstance(child, (QW8A8Linear, NVFP4Linear)):
      continue
    dense_weight = child.dequantize_weight()
    dense = torch.nn.Linear(
      child.in_features,
      child.out_features,
      bias=child.bias is not None,
      device=dense_weight.device,
      dtype=torch.bfloat16,
    )
    with torch.no_grad():
      dense.weight.copy_(dense_weight)
      if child.bias is not None:
        dense.bias.copy_(child.bias[:child.out_features])
    is_fp8 = isinstance(child, QW8A8Linear)
    dense._cache_dit_native_kind = "fp8" if is_fp8 else "fp4"
    dense._cache_dit_native_mode = child.mode if is_fp8 else None
    replace_submodule(module, name, dense)
    replaced += 1
  return replaced


def reject_tp_sp_per_tensor_fp8(layer: torch.nn.Module, mode: str) -> None:
  """Fail fast when a sequence-parallel TP layer is assigned per-tensor FP8."""

  if (mode == "per_tensor" and isinstance(layer, TensorParallelLinear)
      and (layer.layout.input_layout == "shard_seq" or layer.layout.output_layout == "shard_seq")):
    from ..distributed.config import validate_tp_compatibility

    validate_tp_compatibility(tp_sequence_parallel=True, quant_type="float8_per_tensor")


def requantize_native_shards(module: torch.nn.Module) -> int:
  """Re-quantize rank-local bf16 shards of densified native FP8/NVFP4 layers."""
  from .fp4.linear import NVFP4Linear
  from .fp4.passes import apply_fused_mlp_passes as apply_fp4_fused_mlp_passes
  from .fp8.linear import QW8A8Linear
  from .fp8.passes import apply_fused_mlp_passes as apply_fp8_fused_mlp_passes

  replaced = 0
  sharded = False
  for name, child in list(module.named_modules()):
    kind = getattr(child, "_cache_dit_native_kind", None) if name else None
    if kind is None:
      continue
    is_tp = isinstance(child, TensorParallelLinear)
    if kind == "fp8":
      reject_tp_sp_per_tensor_fp8(child, child._cache_dit_native_mode)
    if is_tp:
      quantized: QW8A8Linear | NVFP4Linear = (QW8A8Linear.from_linear(
        child.linear, child._cache_dit_native_mode) if kind == "fp8" else NVFP4Linear.from_linear(
          child.linear))
      child.replace_local_linear(quantized)
      delattr(child, "_cache_dit_native_kind")
      delattr(child, "_cache_dit_native_mode")
      sharded = True
      replaced += 1
      continue
    quantized = (QW8A8Linear.from_linear(child, child._cache_dit_native_mode)
                 if kind == "fp8" else NVFP4Linear.from_linear(child))
    replace_submodule(module, name, quantized)
    replaced += 1

  config = getattr(module, "_quantize_config", None)
  if config is not None and config.fp8_fused_mlp:
    module._fp8_fused_mlp_targets = apply_fp8_fused_mlp_passes(module)
  # TODO(tp-sp): support TP-sharded native NVFP4 layers in requantize_native_shards fp4_fused_mlp.
  if config is not None and config.fp4_fused_mlp and sharded:
    logger.warning(
      "FP4 fused MLP passes are disabled for TP-sharded native layers: they call quantized "
      "GEMMs directly and bypass the per-layer collective.")
  elif config is not None and config.fp4_fused_mlp:
    module._fp4_fused_mlp_targets = apply_fp4_fused_mlp_passes(module)
  if replaced:
    module._is_quantized = True
  return replaced


def is_torchao_quantized_weight(weight: object) -> bool:
  """Whether ``weight`` is a TorchAO inference tensor subclass."""
  return type(weight).__module__.startswith("torchao") and hasattr(weight, "dequantize")


def dequantize_torchao_weights(module: torch.nn.Module) -> int:
  """Replace quantized TorchAO linear weights with dense bf16 parameters."""
  count = 0
  for submodule in module.modules():
    if isinstance(submodule, TensorParallelLinear):
      continue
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


def iter_quantizable_linears(
  region: torch.nn.Module,
  prefix: str,
  seen_linears: set[int],
) -> Iterator[tuple[str, str, torch.nn.Module, torch.nn.Linear, tuple[str, ...]]]:
  """Yield ``(local_name, full_name, target, inner_linear, candidate_names)`` once per linear."""
  for local_name, child in list(region.named_modules()):
    is_tp = isinstance(child, TensorParallelLinear)
    inner = child.linear if is_tp else child
    if not isinstance(inner, torch.nn.Linear) or id(inner) in seen_linears:
      continue
    seen_linears.add(id(inner))
    full_name = f"{prefix}.{local_name}" if prefix and local_name else (local_name or prefix)
    candidate_names = (full_name, *child._source_layer_names) if is_tp else (full_name, )
    yield local_name, full_name, child, inner, candidate_names


def resolve_layer_quant_type(
  full_name: str | tuple[str, ...],
  base_type: str,
  precision_plan: dict[str, str] | None,
) -> str:
  """Resolve the effective quantization type for one layer using longest pattern match."""
  if not precision_plan:
    return base_type
  names = (full_name, ) if isinstance(full_name, str) else full_name
  matches = [(pattern, qtype) for pattern, qtype in precision_plan.items()
             if any(pattern in name for name in names)]
  if not matches:
    return base_type
  return max(matches, key=lambda item: len(item[0]))[1]


__all__ = [
  "dequantize_native_weights",
  "dequantize_torchao_weights",
  "is_torchao_quantized_weight",
  "iter_quantizable_linears",
  "reject_tp_sp_per_tensor_fp8",
  "requantize_native_shards",
  "resolve_layer_quant_type",
]
