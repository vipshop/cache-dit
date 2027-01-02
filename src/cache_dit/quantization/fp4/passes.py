"""Structural fused-MLP passes for cache-dit's native FP4 layers."""

from __future__ import annotations

import sys
import types

from torch import nn

from ..shard import TpShardLinearMixin
from .linear import NVFP4Linear


def _is_w4a4_layer(layer: object) -> bool:
  """Return whether ``layer`` is an activation-quantizing NVFP4 layer."""

  return isinstance(layer, NVFP4Linear) and not getattr(layer, "weight_only", False)


def _inner_layer(layer: object) -> object:
  """Return the local linear inside a TP wrapper, or the layer itself."""

  return getattr(layer, "linear", layer)


def _tp_layers_module():
  return sys.modules.get("cache_dit.distributed.tensor_parallel.layers")


def _is_native_tp_layer(layer: object) -> bool:
  """Return whether ``layer`` is a native zero-DTensor TP wrapper."""

  tp_layers = _tp_layers_module()
  return tp_layers is not None and isinstance(layer, tp_layers.TensorParallelLinear)


def _is_w4a4_wrapped(layer: object) -> bool:
  """Return whether ``layer`` or its wrapped local linear is activation-quantized NVFP4."""

  return _is_w4a4_layer(_inner_layer(layer))


def _overlap_active(layer: object) -> bool:
  """Return whether a native TP wrapper already has a bound TP overlap plan."""

  if getattr(layer, "_overlap_plan", None) is not None:
    return True
  checker = getattr(layer, "is_overlap_active", None)
  return bool(callable(checker) and checker())


def _match_fp4_mlp_layers(
  up_or_fc1: object,
  down_or_fc2: object,
  gate: object | None = None,
  *,
  overlap_planned: bool = False,
) -> bool:
  """Return whether MLP layers are plain W4A4 or a valid native Col/Row TP pair.

  Native TP pairs require column-parallel up/gate projections feeding a row-parallel down
  projection. ``replicate -> shard_last`` / ``shard_last -> replicate`` pairs are matched for
  non-overlap and AllReduce TP overlap; sequence-parallel layouts are matched only when no
  TP overlap is planned or bound, because pre-quantized NVFP4 ReduceScatter overlap is not
  supported yet.

  :param up_or_fc1: Value/input projection (plain ``NVFP4Linear`` or column-parallel wrapper).
  :param down_or_fc2: Output projection (plain ``NVFP4Linear`` or row-parallel wrapper).
  :param gate: Optional separate gate projection (plain or column-parallel).
  :param overlap_planned: Whether TP overlap binds plans after pass installation.
  :returns: ``True`` when the pair can be fused.
  """

  if (_is_w4a4_layer(up_or_fc1) and not isinstance(up_or_fc1, TpShardLinearMixin)
      and _is_w4a4_layer(down_or_fc2) and not isinstance(down_or_fc2, TpShardLinearMixin)
      and (gate is None or (_is_w4a4_layer(gate) and not isinstance(gate, TpShardLinearMixin)))):
    return True
  tp_layers = _tp_layers_module()
  if tp_layers is None:
    return False
  col_cls, row_cls = tp_layers.ColumnParallelLinear, tp_layers.RowParallelLinear
  if not (isinstance(up_or_fc1, col_cls) and isinstance(down_or_fc2, row_cls)):
    return False
  if not (_is_w4a4_layer(up_or_fc1.linear) and _is_w4a4_layer(down_or_fc2.linear)):
    return False
  down_group = (down_or_fc2.runtime.tp_group, down_or_fc2.runtime.tp_size)
  if (up_or_fc1.layout.output_layout != "shard_last"
      or down_or_fc2.layout.input_layout != "shard_last"
      or (up_or_fc1.runtime.tp_group, up_or_fc1.runtime.tp_size) != down_group):
    return False
  outer_pair = (up_or_fc1.layout.input_layout, down_or_fc2.layout.output_layout)
  if outer_pair == ("replicate", "replicate"):
    pass
  elif outer_pair == ("shard_seq", "shard_seq"):
    if overlap_planned or _overlap_active(up_or_fc1) or _overlap_active(down_or_fc2):
      return False
  else:
    return False
  if gate is None:
    return True
  return (isinstance(gate, col_cls) and _is_w4a4_layer(gate.linear)
          and gate.layout.output_layout == "shard_last"
          and gate.layout.input_layout == up_or_fc1.layout.input_layout
          and (gate.runtime.tp_group, gate.runtime.tp_size) == down_group)


def _skip_for_training_or_dropout(parent: nn.Module) -> bool:
  """Keep fused inference passes away from training and active Dropout."""

  if parent.training:
    return True
  net = getattr(parent, "net", None)
  if not isinstance(net, nn.ModuleList):
    return False
  return any(isinstance(child, nn.Dropout) and child.p != 0 for child in net)


def _is_tp_shard_module(layer: object) -> bool:
  if layer is None or isinstance(layer, TpShardLinearMixin):
    return layer is not None
  return _is_native_tp_layer(layer)


def _fp4_pair_skip_reason(*layers: object, overlap_planned: bool = False) -> str | None:
  """Classify why an MLP projection pair did not match activation-quantized NVFP4 fusion.

  Pairs where no side is activation-quantized return ``None``; legacy TP shards are reported as
  ``tp_sharded``, mixed weight-only/activation-quantized pairs as ``mixed_quant_format``, and
  native TP pairs with unsupported layouts or sequence-parallel overlap as
  ``tp_layout_mismatch`` / ``tp_overlap_active``.

  :param layers: MLP projection layers of the candidate pair.
  :param overlap_planned: Whether TP overlap binds plans after pass installation.
  :returns: Skip reason code, or ``None`` when no skip count should be recorded.
  """

  present = [layer for layer in layers if layer is not None]
  act_flags = [_is_w4a4_wrapped(layer) for layer in present]
  if not any(act_flags):
    return None
  if any(isinstance(layer, TpShardLinearMixin) for layer in present):
    return "tp_sharded"
  native = [layer for layer in present if _is_native_tp_layer(layer)]
  if native:
    if not all(act_flags):
      return "mixed_quant_format"
    layouts = [(getattr(getattr(layer, "layout", None), "input_layout",
                        None), getattr(getattr(layer, "layout", None), "output_layout", None))
               for layer in native]
    uses_sp = any(layout == "shard_seq" for pair in layouts for layout in pair)
    if uses_sp and (overlap_planned or any(_overlap_active(layer) for layer in native)):
      return "tp_overlap_active"
    return "tp_layout_mismatch"
  if all(act_flags):
    return None
  return "mixed_quant_format"


def _record_skip(skipped: dict[str, int], reason: str | None) -> None:
  if reason:
    skipped[reason] = skipped.get(reason, 0) + 1


def _patch_gelu_mlp(
  module: nn.Module,
  skipped: dict[str, int],
  *,
  overlap_planned: bool = False,
) -> int:
  """Patch standard diffusers FeedForward blocks with plain GELU."""

  from .fused import fused_gelu_mlp

  count = 0
  for _, parent in module.named_modules():
    if (parent.__class__.__name__ != "FeedForward" or hasattr(parent, "_fp4_original_forward")):
      continue
    net = getattr(parent, "net", None)
    if not isinstance(net, nn.ModuleList) or len(net) < 3:
      continue
    activation = net[0]
    if activation.__class__.__name__ != "GELU":
      continue
    fc1 = getattr(activation, "proj", None)
    fc2 = net[2]
    if _skip_for_training_or_dropout(parent):
      if any(_is_w4a4_wrapped(layer) for layer in (fc1, fc2)):
        _record_skip(skipped, "training_or_dropout")
      continue
    if not _match_fp4_mlp_layers(fc1, fc2, overlap_planned=overlap_planned):
      _record_skip(skipped, _fp4_pair_skip_reason(fc1, fc2, overlap_planned=overlap_planned))
      continue
    approximate = getattr(activation, "approximate", "none")
    parent._fp4_original_forward = parent.forward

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


def _patch_gelu_projection(module: nn.Module, skipped: dict[str, int]) -> int:
  """Patch single-stream ``proj_mlp -> GELU -> concat`` blocks."""

  from .fused import fused_gelu_proj

  count = 0
  for _, parent in module.named_modules():
    if parent.__class__.__name__ == "FeedForward":
      continue
    gelu_modules = []
    layers = []
    for child in parent.children():
      if isinstance(child, nn.GELU):
        gelu_modules.append(child)
      if _is_w4a4_layer(child):
        layers.append(child)
    if len(gelu_modules) != 1:
      continue
    gelu = gelu_modules[0]
    if hasattr(gelu, "_fp4_original_forward"):
      continue
    if len(layers) < 2 or _skip_for_training_or_dropout(parent):
      if len(layers) < 2:
        linears = [c for c in parent.children() if isinstance(c, (nn.Linear, NVFP4Linear))]
        _record_skip(skipped, _fp4_pair_skip_reason(*linears))
      elif any(_is_w4a4_layer(layer) for layer in layers):
        _record_skip(skipped, "training_or_dropout")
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
    fc1._fp4_original_forward = fc1.forward
    gelu._fp4_original_forward = gelu.forward

    def _fc1_forward(self, x, activation=None, _approximate=approximate):
      return fused_gelu_proj(x, self, approximate=_approximate)

    def _identity(self, x):
      return x

    fc1.forward = types.MethodType(_fc1_forward, fc1)
    gelu.forward = types.MethodType(_identity, gelu)
    count += 1
  return count


def _detect_swiglu(
  parent: nn.Module,
  *,
  overlap_planned: bool = False,
) -> tuple[nn.Module, nn.Module | None, nn.Module] | None:
  """Return up/gate/down for separate-gate or diffusers half-split SwiGLU."""

  up = getattr(parent, "proj", None)
  gate = getattr(parent, "gate_layer", None)
  down = getattr(parent, "out", None)
  if (gate is not None and isinstance(getattr(parent, "activation_fn", None), nn.SiLU)
      and _match_fp4_mlp_layers(up, down, gate=gate, overlap_planned=overlap_planned)):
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
  if _match_fp4_mlp_layers(up, down, overlap_planned=overlap_planned):
    return up, None, down
  return None


def _swiglu_candidate_layers(parent: nn.Module) -> tuple[object, ...] | None:
  """Return linear projections of a SwiGLU-shaped parent for skip classification."""
  if (getattr(parent, "gate_layer", None) is not None
      and isinstance(getattr(parent, "activation_fn", None), nn.SiLU)):
    return (
      getattr(parent, "proj", None),
      getattr(parent, "out", None),
      getattr(parent, "gate_layer", None),
    )
  if parent.__class__.__name__ != "FeedForward":
    return None
  net = getattr(parent, "net", None)
  if not isinstance(net, nn.ModuleList) or len(net) < 3:
    return None
  if net[0].__class__.__name__ != "SwiGLU":
    return None
  return getattr(net[0], "proj", None), net[2]


def _patch_swiglu(
  module: nn.Module,
  skipped: dict[str, int],
  *,
  overlap_planned: bool = False,
) -> int:
  """Patch supported gated MLPs to quantize the gated product directly."""

  from .fused import fused_swiglu_mlp

  count = 0
  for _, parent in module.named_modules():
    if hasattr(parent, "_fp4_original_forward"):
      continue
    candidate_layers = _swiglu_candidate_layers(parent)
    if _skip_for_training_or_dropout(parent):
      if candidate_layers is not None and any(
          _is_w4a4_wrapped(layer) for layer in candidate_layers if layer is not None):
        _record_skip(skipped, "training_or_dropout")
      continue
    target = _detect_swiglu(parent, overlap_planned=overlap_planned)
    if target is None:
      if candidate_layers is not None:
        _record_skip(skipped,
                     _fp4_pair_skip_reason(*candidate_layers, overlap_planned=overlap_planned))
      continue
    up, gate, down = target
    parent._fp4_original_forward = parent.forward

    def _forward(self, hidden_states, *args, _up=up, _gate=gate, _down=down, **kwargs):
      return fused_swiglu_mlp(hidden_states, _up, _down, gate=_gate)

    parent.forward = types.MethodType(_forward, parent)
    count += 1
  return count


def apply_fused_mlp_passes(module: nn.Module) -> dict[str, int]:
  """Install every supported native FP4 fused-MLP pass and return target counts.

  Skip counts (including ``mixed_quant_format`` when one side of an MLP pair is weight-only or
  unquantized) are stored on ``module._fp4_fused_mlp_skipped`` without changing the returned
  dictionary.

  :param module: Root module whose Linear descendants are already quantized.
  :returns: Target counts keyed by ``gelu_mlp``, ``gelu_proj`` and ``swiglu``.
  """

  overlap_planned = bool(
    getattr(getattr(module, "_parallelism_config", None), "tp_overlap", False)
    or getattr(module, "_cache_dit_tp_overlap_sessions", None)
    or getattr(module, "_cache_dit_tp_overlap_pending", False))
  skipped_stats: dict[str, int] = {}
  gelu_mlp = _patch_gelu_mlp(module, skipped_stats, overlap_planned=overlap_planned)
  gelu_proj = _patch_gelu_projection(module, skipped_stats)
  swiglu = _patch_swiglu(module, skipped_stats, overlap_planned=overlap_planned)
  module._fp4_fused_mlp_skipped = dict(sorted(skipped_stats.items()))
  return {
    "gelu_mlp": gelu_mlp,
    "gelu_proj": gelu_proj,
    "swiglu": swiglu,
  }


__all__ = ["apply_fused_mlp_passes"]
