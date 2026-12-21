"""Structural fused-MLP passes for cache-dit's native FP8 layers."""

from __future__ import annotations

import sys
import types

from torch import nn

from ..shard import TpShardLinearMixin
from .linear import QW8A8Linear


def _is_w8a8_layer(layer: object) -> bool:
  """Return whether ``layer`` is an activation-quantizing FP8 layer."""

  return isinstance(layer, QW8A8Linear) and not getattr(layer, "weight_only", False)


def _match_fp8_mlp_layers(
  up_or_fc1: object,
  down_or_fc2: object,
  gate: object | None = None,
) -> bool:
  """Return whether MLP layers are either all plain or a valid Colwise/Rowwise TP pair."""

  if (_is_w8a8_layer(up_or_fc1) and not isinstance(up_or_fc1, TpShardLinearMixin)
      and _is_w8a8_layer(down_or_fc2) and not isinstance(down_or_fc2, TpShardLinearMixin)
      and (gate is None or (_is_w8a8_layer(gate) and not isinstance(gate, TpShardLinearMixin)))):
    return True
  tp_layers = sys.modules.get("cache_dit.distributed.tensor_parallel.layers")
  if tp_layers is None:
    return False
  col_cls, row_cls = tp_layers.ColumnParallelLinear, tp_layers.RowParallelLinear

  if not (isinstance(up_or_fc1, col_cls) and isinstance(down_or_fc2, row_cls)):
    return False
  if not (_is_w8a8_layer(up_or_fc1.linear) and _is_w8a8_layer(down_or_fc2.linear)):
    return False
  down_group = (down_or_fc2.runtime.tp_group, down_or_fc2.runtime.tp_size)
  if (up_or_fc1.layout.output_layout != "shard_last"
      or down_or_fc2.layout.input_layout != "shard_last"
      or (up_or_fc1.runtime.tp_group, up_or_fc1.runtime.tp_size) != down_group):
    return False
  if gate is None:
    return True
  return (isinstance(gate, col_cls) and _is_w8a8_layer(gate.linear)
          and gate.layout.output_layout == "shard_last"
          and gate.layout.input_layout == up_or_fc1.layout.input_layout
          and (gate.runtime.tp_group, gate.runtime.tp_size) == down_group)


def _patch_gelu_mlp(module: nn.Module) -> int:
  """Patch standard diffusers FeedForward blocks with plain GELU."""

  from .fused import fused_gelu_mlp

  count = 0
  for _, parent in module.named_modules():
    if parent.__class__.__name__ != "FeedForward" or hasattr(parent, "_fp8_original_forward"):
      continue
    net = getattr(parent, "net", None)
    if not isinstance(net, nn.ModuleList) or len(net) < 3:
      continue
    activation = net[0]
    fc1 = getattr(activation, "proj", None)
    fc2 = net[2]
    if (activation.__class__.__name__ != "GELU" or not _match_fp8_mlp_layers(fc1, fc2)):
      continue
    approximate = getattr(activation, "approximate", "none")
    parent._fp8_original_forward = parent.forward

    def _forward(self,
                 hidden_states,
                 *args,
                 _fc1=fc1,
                 _fc2=fc2,
                 _approximate=approximate,
                 **kwargs):
      return fused_gelu_mlp(hidden_states, _fc1, _fc2, approximate=_approximate)

    parent.forward = types.MethodType(_forward, parent)
    count += 1
  return count


def _patch_gelu_projection(module: nn.Module) -> int:
  """Patch single-stream ``proj_mlp -> GELU -> concat`` blocks."""

  from .fused import fused_gelu_proj

  count = 0
  for _, parent in module.named_modules():
    if parent.__class__.__name__ == "FeedForward":
      continue
    gelu = None
    layers = []
    for child in parent.children():
      if isinstance(child, nn.GELU):
        gelu = child
      # TODO(tp-sp): support TensorParallelLinear pairs in single-stream FP8 fused gelu_proj pass.
      if _is_w8a8_layer(child) and not isinstance(child, TpShardLinearMixin):
        layers.append(child)
    if gelu is None or len(layers) < 2 or hasattr(gelu, "_fp8_original_forward"):
      continue

    pair = None
    for fc1 in layers:
      for fc2 in layers:
        if (fc1 is not fc2 and fc1.out_features > fc1.in_features
            and fc2.in_features > fc2.out_features
            and fc2.in_features == fc1.in_features + fc1.out_features):
          pair = (fc1, fc2)
          break
      if pair is not None:
        break
    if pair is None:
      continue
    fc1, _ = pair
    approximate = gelu.approximate
    fc1._fp8_original_forward = fc1.forward
    gelu._fp8_original_forward = gelu.forward

    def _fc1_forward(self, x, activation=None, _approximate=approximate):
      return fused_gelu_proj(x, self, approximate=_approximate)

    def _identity(self, x):
      return x

    fc1.forward = types.MethodType(_fc1_forward, fc1)
    gelu.forward = types.MethodType(_identity, gelu)
    count += 1
  return count


def _detect_swiglu(parent: nn.Module) -> tuple[nn.Module, nn.Module | None, nn.Module] | None:
  """Return up/gate/down for separate-gate or diffusers half-split SwiGLU."""

  up = getattr(parent, "proj", None)
  gate = getattr(parent, "gate_layer", None)
  down = getattr(parent, "out", None)
  # A separate-gate MLP must really own a gate projection; a non-gated MLP that merely exposes
  # `proj`/`out`/`activation_fn=SiLU` would otherwise be patched as a half-split SwiGLU and raise
  # on its first forward.
  if (gate is not None and _match_fp8_mlp_layers(up, down, gate=gate)
      and isinstance(getattr(parent, "activation_fn", None), nn.SiLU)):
    return up, gate, down

  if parent.__class__.__name__ != "FeedForward":
    return None
  net = getattr(parent, "net", None)
  if not isinstance(net, nn.ModuleList) or len(net) < 3:
    return None
  activation = net[0]
  if activation.__class__.__name__ != "SwiGLU":
    return None
  up = getattr(activation, "proj", None)
  down = net[2]
  if _match_fp8_mlp_layers(up, down):
    return up, None, down
  return None


def _patch_swiglu(module: nn.Module) -> int:
  """Patch supported gated MLPs to quantize the gated product directly."""

  from .fused import fused_swiglu_mlp

  count = 0
  for _, parent in module.named_modules():
    if hasattr(parent, "_fp8_original_forward"):
      continue
    target = _detect_swiglu(parent)
    if target is None:
      continue
    up, gate, down = target
    parent._fp8_original_forward = parent.forward

    def _forward(self, hidden_states, *args, _up=up, _gate=gate, _down=down, **kwargs):
      return fused_swiglu_mlp(hidden_states, _up, _down, gate=_gate)

    parent.forward = types.MethodType(_forward, parent)
    count += 1
  return count


def apply_fused_mlp_passes(module: nn.Module) -> dict[str, int]:
  """Install every supported native FP8 fused-MLP pass and return target counts.

  :param module: Root module whose Linear descendants are already quantized.
  :returns: Target counts keyed by ``gelu_mlp``, ``gelu_proj`` and ``swiglu``.
  """

  return {
    "gelu_mlp": _patch_gelu_mlp(module),
    "gelu_proj": _patch_gelu_projection(module),
    "swiglu": _patch_swiglu(module),
  }


__all__ = ["apply_fused_mlp_passes"]
