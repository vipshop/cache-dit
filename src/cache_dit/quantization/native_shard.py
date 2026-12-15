"""Local-shard lifecycle for cache-dit native FP8/NVFP4 checkpoints under TP.

The native quantized modules (``QW8A8Linear`` / ``NVFP4Linear``) keep packed buffers instead of a
``weight`` parameter, so DTensor cannot shard them. The loader densifies them to bf16, the regular
TP plan shards those weights, and each rank re-quantizes its local shard with the native kernels.
"""

from collections.abc import Iterator

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..logger import init_logger
from .fp4 import linear as fp4_linear_mod
from .fp4.linear import NVFP4Linear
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
  "dequantize_native_weights",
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
    if not isinstance(child, (QW8A8Linear, NVFP4Linear)):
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
    setattr(parent, child_name, dense)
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


def requantize_native_shards(module: torch.nn.Module) -> int:
  """Quantize the local bf16 shard of every densified native layer.

  :param module: Transformer whose layers were passed through
    :func:`dequantize_native_weights` and then sharded by the TP plan.
  :returns: Number of re-quantized modules.
  """
  # TODO(tp-sp): Zero-DTensor native TP stores local nn.Linear inside TensorParallelLinear;
  # re-quantize child.linear in place (FP4 requantization on tp_backend='native' not yet supported).
  from ..distributed.config import tp_linear_class, validate_tp_compatibility

  tp_linear_cls = tp_linear_class()
  style_flags = getattr(module, "_tp_layer_style_flags", {})
  replaced = 0
  sharded_dtensor = False
  for full_name, parent, child_name, child in _iter_named_children(module):
    kind = getattr(child, "_cache_dit_native_kind", None)
    if kind is None:
      continue
    if tp_linear_cls is not None and isinstance(child, tp_linear_cls):
      if kind != "fp8":
        # TODO(tp-sp): Support native FP4 checkpoint requantization on tp_backend='native'.
        raise ValueError(
          f"tp_backend='native' does not yet support {kind!r} requantization; use "
          "tp_backend='dtensor' instead.")
      mode = child._cache_dit_native_mode
      # TODO(tp-sp): float8_per_tensor is not yet supported on shard_seq TP-SP layers.
      if child.is_sequence_parallel:
        validate_tp_compatibility(
          tp_backend="native",
          tp_sequence_parallel=True,
          quant_type=f"float8_{mode}",
        )
      child.replace_local_linear(QW8A8Linear.from_linear(child.linear, mode))
      delattr(child, "_cache_dit_native_kind")
      delattr(child, "_cache_dit_native_mode")
      replaced += 1
      continue
    if kind == "fp8":
      quantized: QW8A8Linear | NVFP4Linear = quantize_fp8_linear(child,
                                                                 child._cache_dit_native_mode,
                                                                 style_flags, full_name)
    else:
      source, spec = localize_linear(child, style_flags, full_name)
      quantized = (NVFP4Linear.from_linear(source)
                   if spec is None else NVFP4ShardLinear.from_linear(source))
      if spec is not None:
        quantized._init_tp_shard(spec)
    sharded_dtensor = sharded_dtensor or isinstance(quantized, TpShardLinearMixin)
    setattr(parent, child_name, quantized)
    replaced += 1

  config = getattr(module, "_quantize_config", None)
  if config is not None and (config.fp8_fused_mlp or config.fp4_fused_mlp):
    if sharded_dtensor:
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
