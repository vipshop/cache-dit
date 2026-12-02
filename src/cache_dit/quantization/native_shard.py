"""Local-shard runtime for cache-dit native FP8/NVFP4 checkpoints under TP.

The native quantized modules (``QW8A8Linear`` / ``NVFP4Linear``) keep packed buffers instead of a
``weight`` parameter, so DTensor cannot shard them. The loader densifies them to bf16, the regular
TP plan shards those weights, and each rank re-quantizes its local shard with the native kernels.
"""

import types

import torch
import torch.distributed as dist

from ..logger import init_logger
from .shard import ShardSpec, resolve_local_weight, resolve_style_flags

logger = init_logger(__name__)

_NATIVE_CLASS_NAMES = ("QW8A8Linear", "NVFP4Linear")


def _iter_named_children(root: torch.nn.Module):
  for name, child in list(root.named_modules()):
    if name == "":
      continue
    parent_name, _, child_name = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    yield name, parent, child_name, child


def _restore_fused_mlp_forwards(module: torch.nn.Module) -> int:
  """Undo the native fused-MLP patches before the layers are replaced.

  The passes overwrite ``forward`` on the block and on the quantized GEMMs (including turning a
  ``GELU`` into an identity) and keep closures over the modules they were installed with. Densifying
  the layers replaces those modules, so the old patches would keep calling the replaced ones (or
  drop the activation entirely) instead of the TP shards.

  :param module: Transformer loaded from a fused-MLP native checkpoint.
  :returns: Number of restored forwards.
  """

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
  """Replace native FP8/NVFP4 modules with dense bf16 ``nn.Linear`` layers.

  :param module: Transformer whose native quantized layers should be densified.
  :returns: Number of replaced modules.
  """

  _restore_fused_mlp_forwards(module)
  replaced = 0
  for _, parent, child_name, child in _iter_named_children(module):
    if child.__class__.__name__ not in _NATIVE_CLASS_NAMES:
      continue
    dense_weight = child.dequantize_weight().to(torch.bfloat16)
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
        dense.bias.copy_(child.bias.to(torch.bfloat16))
    dense._cache_dit_native_kind = ("fp8" if child.__class__.__name__ == "QW8A8Linear" else "fp4")
    dense._cache_dit_native_mode = getattr(child, "mode", None)
    setattr(parent, child_name, dense)
    replaced += 1
  return replaced


def _native_shard_forward(self, x: torch.Tensor) -> torch.Tensor:
  from torch.distributed.tensor import DTensor

  spec: ShardSpec = self._cache_dit_tp_spec
  local_x = x.to_local() if isinstance(x, DTensor) else x
  if spec.is_rowwise:
    if spec.input_replicate or local_x.shape[-1] == spec.full_in_features:
      chunk = spec.full_in_features // spec.tp_size
      local_x = local_x[..., spec.tp_rank * chunk:(spec.tp_rank + 1) * chunk].contiguous()
  elif local_x.shape[-1] != spec.full_in_features:
    parts = [
      torch.empty_like(local_x, memory_format=torch.contiguous_format) for _ in range(spec.tp_size)
    ]
    dist.all_gather(parts, local_x.contiguous(), group=spec.group)
    local_x = torch.cat(parts, dim=-1)

  if spec.is_rowwise:
    bias = self.bias
    self.bias = None
    try:
      out = self._cache_dit_base_forward(local_x)
    finally:
      self.bias = bias
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
    if bias is not None:
      out = out + bias
    return out

  out = self._cache_dit_base_forward(local_x)
  if spec.is_colwise and spec.output_replicate:
    parts = [
      torch.empty_like(out, memory_format=torch.contiguous_format) for _ in range(spec.tp_size)
    ]
    dist.all_gather(parts, out.contiguous(), group=spec.group)
    out = torch.cat(parts, dim=-1)
  return out


def _install_native_shard(module: torch.nn.Module, spec: ShardSpec) -> None:
  module._cache_dit_tp_spec = spec
  module._cache_dit_base_forward = module.forward
  module.forward = types.MethodType(_native_shard_forward, module)


def requantize_native_shards(module: torch.nn.Module) -> int:
  """Quantize the local bf16 shard of every densified native layer.

  :param module: Transformer whose layers were passed through
    :func:`dequantize_native_weights` and then sharded by the TP plan.
  :returns: Number of re-quantized modules.
  """

  from .fp4.linear import NVFP4Linear
  from .fp8.linear import QW8A8Linear

  style_flags = getattr(module, "_tp_layer_style_flags", {})
  replaced = 0
  shards = []
  for full_name, parent, child_name, child in list(_iter_named_children(module)):
    kind = getattr(child, "_cache_dit_native_kind", None)
    if kind is None:
      continue
    resolved = resolve_local_weight(child)
    if resolved is None:
      spec = ShardSpec(
        mesh=None,
        tp_size=1,
        tp_rank=0,
        mode="replicate",
        full_in_features=child.in_features,
        full_out_features=child.out_features,
      )
      local_weight, local_bias = child.weight.detach(), (child.bias.detach()
                                                         if child.bias is not None else None)
    else:
      local_weight, local_bias, spec = resolved
      spec.input_replicate, spec.output_replicate = resolve_style_flags(style_flags, full_name)

    local = torch.nn.Linear(
      local_weight.shape[1],
      local_weight.shape[0],
      bias=local_bias is not None,
      device=local_weight.device,
      dtype=torch.bfloat16,
    )
    with torch.no_grad():
      local.weight.copy_(local_weight)
      if local_bias is not None:
        local.bias.copy_(local_bias)

    if kind == "fp8":
      quantized = QW8A8Linear.from_linear(local,
                                          mode=getattr(child, "_cache_dit_native_mode", "per_row"))
    else:
      quantized = NVFP4Linear.from_linear(local)
    setattr(parent, child_name, quantized)
    shards.append((quantized, spec))
    replaced += 1

  config = getattr(module, "_quantize_config", None)
  sharded = any(spec.tp_size > 1 for _, spec in shards)
  if sharded and config is not None and (getattr(config, "fp8_fused_mlp", False)
                                         or getattr(config, "fp4_fused_mlp", False)):
    # The fused passes patch the block forward to call both GEMMs directly, which would skip the
    # all-reduce installed on the rowwise layer and silently sum partial results.
    logger.warning("Fused MLP passes are disabled for TP-sharded native layers: they call the "
                   "quantized GEMMs directly and bypass the per-layer all-reduce.")
  elif config is not None:
    from .fp4.passes import apply_fused_mlp_passes as apply_fp4_passes
    from .fp8.passes import apply_fused_mlp_passes as apply_fp8_passes

    if getattr(config, "fp8_fused_mlp", False):
      module._fp8_fused_mlp_targets = apply_fp8_passes(module)
    if getattr(config, "fp4_fused_mlp", False):
      module._fp4_fused_mlp_targets = apply_fp4_passes(module)

  for quantized, spec in shards:
    if spec.tp_size > 1:
      _install_native_shard(quantized, spec)
  if shards:
    # The TP planner cleared this flag when it densified the layers; the module is quantized again.
    module._is_quantized = True
  return replaced
