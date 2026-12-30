"""Local-shard lifecycle and online quantization helpers for native TP on DTensor models.

The native quantized modules (``QW8A8Linear`` / ``NVFP4Linear``) keep packed buffers instead of a
``weight`` parameter, so DTensor cannot shard them. For serialized checkpoints the loader densifies
them to bf16, the regular TP plan shards those weights, and each rank re-quantizes its local shard
with the native kernels. For online quantization after TP sharding, :func:`quantize_fp4_linear`
quantizes each rank's local ``DTensor`` shard directly into the same local-shard modules.

This module serves the default legacy PyTorch DTensor TP path; the native zero-DTensor TP runtime
uses ``quantization/shard.py`` for its corresponding helpers.
"""

from collections.abc import Iterator

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..logger import init_logger
from .fp4 import linear as fp4_linear_mod
from .fp4.linear import NVFP4Linear
from .fp4.linear import NVFP4WeightOnlyLinear
from .fp4.passes import apply_fused_mlp_passes as apply_fp4_fused_mlp_passes
from .fp8.dtensor import quantize_fp8_linear
from .fp8.linear import QW8A8Linear
from .fp8.passes import apply_fused_mlp_passes as apply_fp8_fused_mlp_passes
from .shard import (
  TpShardLinearMixin,
  finalize_non_rowwise_output,
  localize_linear,
  prepare_non_rowwise_input,
  slice_rowwise_input,
)

logger = init_logger(__name__)

__all__ = [
  "NVFP4ShardLinear",
  "NVFP4WeightOnlyShardLinear",
  "dequantize_native_weights",
  "quantize_fp4_linear",
  "requantize_native_shards",
]


def _iter_named_children(
  root: torch.nn.Module, ) -> Iterator[tuple[str, torch.nn.Module, str, torch.nn.Module]]:
  for name, child in list(root.named_modules()):
    if name == "":
      continue
    parent_name, _, child_name = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    yield name, parent, child_name, child


def _restore_fused_mlp_forwards(module: torch.nn.Module) -> int:
  """Undo the native fused-MLP patches before the layers are replaced."""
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
    if hasattr(module, f"_{prefix}_fused_mlp_skipped"):
      delattr(module, f"_{prefix}_fused_mlp_skipped")
  return restored


def dequantize_native_weights(module: torch.nn.Module) -> int:
  """Replace native FP8/NVFP4 modules with dense bf16 ``nn.Linear`` layers.

  :param module: Transformer whose native quantized layers should be densified.
  :returns: Number of replaced modules.
  """
  _restore_fused_mlp_forwards(module)
  from ..distributed.tensor_parallel.sharding import replace_submodule

  replaced = 0
  for full_name, parent, child_name, child in _iter_named_children(module):
    if not isinstance(child, (QW8A8Linear, NVFP4Linear)):
      continue
    if isinstance(child, TpShardLinearMixin):
      raise ValueError("Cannot densify TP local-shard native layers for runtime re-sharding; "
                       "re-apply TP from an unquantized model or a pre-sharded checkpoint.")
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
    weight_only = bool(getattr(child, "weight_only", False))
    kind = ("fp8" if is_fp8 else "fp4") + ("_wo" if weight_only else "")
    dense._cache_dit_native_kind = kind
    dense._cache_dit_native_mode = child.mode if is_fp8 and not weight_only else None
    replace_submodule(module, full_name, dense)
    replaced += 1
  return replaced


class NVFP4ShardLinear(NVFP4Linear, TpShardLinearMixin):
  """TP local-shard ``NVFP4Linear`` with explicit collectives and no forward bias mutation."""

  def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    spec = self._cache_dit_tp_spec
    if not spec.is_rowwise:
      local_x = prepare_non_rowwise_input(x, spec)
      out = super().forward(local_x, activation=activation)
      return finalize_non_rowwise_output(out, spec)

    local_x = slice_rowwise_input(x, spec)
    qx, sx, gx = self.quantize_input(local_x)
    padded = fp4_linear_mod.fp4_gemm(qx,
                                     self.qweight,
                                     sx,
                                     self.wscales,
                                     gx,
                                     self.wglobal_scales,
                                     bias=None)
    dist.all_reduce(padded, op=dist.ReduceOp.SUM, group=spec.group)
    out = padded[:, :self.out_features].reshape(*local_x.shape[:-1], self.out_features)
    out = out if self.bias is None else out + self.bias[:self.out_features]
    if activation is None:
      return out
    if activation not in ("gelu", "gelu_tanh"):
      raise ValueError(
        f"Unsupported FP4 activation {activation!r}; expected 'gelu' or 'gelu_tanh'.")
    return F.gelu(out, approximate="tanh" if activation == "gelu_tanh" else "none")


class NVFP4WeightOnlyShardLinear(NVFP4WeightOnlyLinear, TpShardLinearMixin):
  """TP local-shard ``NVFP4WeightOnlyLinear`` with explicit collectives."""

  def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
    if activation is not None:
      raise ValueError("NVFP4 weight-only linear does not support fused activations.")
    spec = self._cache_dit_tp_spec
    if not spec.is_rowwise:
      local_x = prepare_non_rowwise_input(x, spec)
      out = super().forward(local_x)
      return finalize_non_rowwise_output(out, spec)

    local_x = slice_rowwise_input(x, spec)
    out = self._forward_weight_only(local_x, None).contiguous()
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
    bias = None if self.bias is None else self.bias[:self.out_features]
    return out if bias is None else out + bias


def quantize_fp4_linear(
  linear: torch.nn.Linear,
  quant_type: str,
  style_flags: dict[str, tuple[bool, bool]],
  full_name: str,
  *,
  weight_scale_search: str = "rtn",
) -> NVFP4Linear:
  """Quantize a plain or DTensor TP-sharded BF16 ``nn.Linear`` into a native NVFP4 layer.

  :param linear: Source linear layer; a ``DTensor`` weight is localized to its rank-local shard.
  :param quant_type: Either ``"nvfp4"`` (W4A4) or ``"nvfp4_weight_only"``.
  :param style_flags: Per-layer ``(input_replicate, output_replicate)`` flags from the TP planner.
  :param full_name: Absolute module path used to resolve ``style_flags``.
  :param weight_scale_search: Offline NVFP4 block-scale search (``"rtn"`` or ``"4o6"``).
  :returns: ``NVFP4Linear`` / ``NVFP4WeightOnlyLinear`` or their TP local-shard subclass.
  """
  if quant_type not in ("nvfp4", "nvfp4_weight_only"):
    raise ValueError("quantize_fp4_linear expects 'nvfp4' or 'nvfp4_weight_only', "
                     f"got {quant_type!r}.")
  source, spec = localize_linear(linear, style_flags, full_name)
  weight_only = quant_type == "nvfp4_weight_only"
  if spec is None:
    linear_cls = NVFP4WeightOnlyLinear if weight_only else NVFP4Linear
    return linear_cls.from_linear(source, weight_scale_search=weight_scale_search)
  shard_cls = NVFP4WeightOnlyShardLinear if weight_only else NVFP4ShardLinear
  replacement = shard_cls.from_linear(source, weight_scale_search=weight_scale_search)
  replacement._init_tp_shard(spec)
  return replacement


def requantize_native_shards(module: torch.nn.Module) -> int:
  """Quantize the local bf16 shard of every densified native layer.

  :param module: Transformer whose layers were passed through
    :func:`dequantize_native_weights` and then sharded by the TP plan.
  :returns: Number of re-quantized modules.
  """
  style_flags = getattr(module, "_tp_layer_style_flags", {})
  config = getattr(module, "_quantize_config", None)
  weight_scale_search = ((config.get_fp4_kwargs().get("weight_scale_search", "rtn")
                          if config is not None and hasattr(config, "get_fp4_kwargs") else "rtn"))
  from ..distributed.tensor_parallel.sharding import replace_submodule

  replaced = 0
  sharded = False
  for full_name, parent, child_name, child in _iter_named_children(module):
    kind = getattr(child, "_cache_dit_native_kind", None)
    if kind is None:
      continue
    if kind == "fp8":
      quantized = quantize_fp8_linear(child, child._cache_dit_native_mode, style_flags, full_name)
    elif kind == "fp8_wo":
      quantized = quantize_fp8_linear(child, "per_row", style_flags, full_name, weight_only=True)
    elif kind == "fp4_wo":
      quantized = quantize_fp4_linear(child,
                                      "nvfp4_weight_only",
                                      style_flags,
                                      full_name,
                                      weight_scale_search=weight_scale_search)
    else:
      quantized = quantize_fp4_linear(child,
                                      "nvfp4",
                                      style_flags,
                                      full_name,
                                      weight_scale_search=weight_scale_search)
    sharded = sharded or isinstance(quantized, TpShardLinearMixin)
    replace_submodule(module, full_name, quantized)
    replaced += 1

  if config is not None and (config.fp8_fused_mlp or config.fp4_fused_mlp):
    if sharded:
      # Fused passes call quantized GEMMs directly and would bypass the per-layer rowwise all-reduce.
      logger.warning("Fused MLP passes are disabled for TP-sharded native layers: they call the "
                     "quantized GEMMs directly and bypass the per-layer all-reduce.")
    else:
      if config.fp8_fused_mlp:
        module._fp8_fused_mlp_targets = apply_fp8_fused_mlp_passes(module)
      if config.fp4_fused_mlp:
        module._fp4_fused_mlp_targets = apply_fp4_fused_mlp_passes(module)
  if replaced:
    # The TP planner cleared this flag when it densified the layers; the module is quantized again.
    module._is_quantized = True
  return replaced
