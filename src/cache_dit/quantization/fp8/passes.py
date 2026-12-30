"""Structural fused-MLP passes for cache-dit's native FP8 layers."""

from __future__ import annotations

import inspect
import sys
import types

import torch
from torch import nn

from ...logger import init_logger
from ..shard import TpShardLinearMixin
from .linear import QW8A8Linear

logger = init_logger(__name__)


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


def _is_tp_shard_module(layer: object) -> bool:
  if layer is None or isinstance(layer, TpShardLinearMixin):
    return layer is not None
  tp_layers = sys.modules.get("cache_dit.distributed.tensor_parallel.layers")
  return tp_layers is not None and isinstance(layer, tp_layers.TensorParallelLinear)


def _fp8_pair_skip_reason(*layers: object) -> str | None:
  """Classify why an MLP projection pair did not match plain W8A8 fusion.

  Pairs where neither side is activation-quantized return ``None`` so unquantized or
  weight-only models do not produce skip noise. One activation-quantized side paired with
  weight-only or BF16 layers is reported as ``mixed_quant_format`` (matching the SVDQ
  convention); TP-sharded layers are reported as ``tp_sharded``.
  """
  present = [layer for layer in layers if layer is not None]
  act_flags = [_is_w8a8_layer(getattr(layer, "linear", layer)) for layer in present]
  if not any(act_flags):
    return None
  if any(_is_tp_shard_module(layer) for layer in present):
    return "tp_sharded"
  if all(act_flags):
    return "tp_layout_mismatch"
  return "mixed_quant_format"


def _record_skip(skipped: dict[str, int], reason: str | None) -> None:
  if reason:
    skipped[reason] = skipped.get(reason, 0) + 1


def _patch_gelu_mlp(module: nn.Module, skipped: dict[str, int]) -> int:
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
    if activation.__class__.__name__ != "GELU":
      continue
    if not _match_fp8_mlp_layers(fc1, fc2):
      _record_skip(skipped, _fp8_pair_skip_reason(fc1, fc2))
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


def _patch_gelu_projection(module: nn.Module, skipped: dict[str, int]) -> int:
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
      if gelu is not None and len(layers) < 2 and not hasattr(gelu, "_fp8_original_forward"):
        linears = [c for c in parent.children() if isinstance(c, (nn.Linear, QW8A8Linear))]
        _record_skip(skipped, _fp8_pair_skip_reason(*linears))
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


def _swiglu_candidate_layers(parent: nn.Module) -> tuple[object, ...] | None:
  """Return the linear projections of a SwiGLU-shaped parent for skip classification."""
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


def _patch_swiglu(module: nn.Module, skipped: dict[str, int]) -> int:
  """Patch supported gated MLPs to quantize the gated product directly."""

  from .fused import fused_swiglu_mlp

  count = 0
  for _, parent in module.named_modules():
    if hasattr(parent, "_fp8_original_forward"):
      continue
    target = _detect_swiglu(parent)
    if target is None:
      candidate_layers = _swiglu_candidate_layers(parent)
      if candidate_layers is not None:
        _record_skip(skipped, _fp8_pair_skip_reason(*candidate_layers))
      continue
    up, gate, down = target
    parent._fp8_original_forward = parent.forward

    def _forward(self, hidden_states, *args, _up=up, _gate=gate, _down=down, **kwargs):
      return fused_swiglu_mlp(hidden_states, _up, _down, gate=_gate)

    parent.forward = types.MethodType(_forward, parent)
    count += 1
  return count


def _is_plain_w8a8_layer(layer: object) -> bool:
  """Return whether ``layer`` is a plain non-TP W8A8 linear (not sharded or weight-only)."""

  return _is_w8a8_layer(layer) and not isinstance(layer, TpShardLinearMixin)


def _check_new_fp8_symbols(names: tuple[str, ...]) -> None:
  """Fail at pass-install time when the loaded extension lacks new FP8 producer entries."""

  from ...kernels.cuda_ext import _get_required_ops_module

  ops = _get_required_ops_module()
  missing = [name for name in names if not hasattr(ops, name)]
  if missing:
    raise RuntimeError(
      f"fp8_fused_mlp=True requires FP8 producer entries {missing} missing from the loaded "
      "cache_dit._C_ops extension. Rebuild it with `CACHE_DIT_BUILD_CUDA=1 "
      "CACHE_DIT_CUDA_ARCH_LIST=120a bash tools/build_fast.sh install -e . "
      "--no-build-isolation --no-deps`.")


_FLUX2_SWIGLU_FORWARD_MARKERS = ("self.gate_fn(x[..., :half]) * x[..., half:]", )

_FLUX2_PARALLEL_PROCESSOR_MARKERS = (
  "to_qkv_mlp_proj",
  "mlp_mult_factor",
  "torch.split",
  "[local_qkv, hidden_states.shape[-1] - local_qkv]",
  "qkv.chunk(3, dim=-1)",
  "norm_q",
  "norm_k",
  "apply_rotary_emb",
  "sequence_dim=1",
  "dispatch_attention_fn",
  "_attention_backend",
  "_parallel_config",
  "flatten(2, 3)",
  ".to(query.dtype)",
  "mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)",
  "torch.cat([hidden_states, mlp_hidden_states], dim=-1)",
  "attn.to_out(hidden_states)",
)


def _source_matches_markers(fn: object, markers: tuple[str, ...]) -> bool:
  """Return whether ``fn`` source is readable and contains every marker."""

  try:
    source = inspect.getsource(fn)
  except (OSError, TypeError):
    return False
  return all(marker in source for marker in markers)


def _detect_flux2_feed_forward(parent: nn.Module) -> bool:
  """Return whether ``parent`` is an unpatched gate-first ``Flux2FeedForward``."""

  if (parent.__class__.__name__ != "Flux2FeedForward"
      or not parent.__class__.__module__.startswith("diffusers")
      or hasattr(parent, "_fp8_original_forward")):
    return False
  from diffusers.models.transformers.transformer_flux2 import Flux2SwiGLU

  activation = getattr(parent, "act_fn", None)
  if type(activation) is not Flux2SwiGLU or not isinstance(activation.gate_fn, nn.SiLU):
    return False
  up = getattr(parent, "linear_in", None)
  down = getattr(parent, "linear_out", None)
  if not (_is_plain_w8a8_layer(up) and _is_plain_w8a8_layer(down)):
    return False
  if up.out_features != 2 * down.in_features or down.in_features <= 0:
    return False
  return _source_matches_markers(Flux2SwiGLU.forward, _FLUX2_SWIGLU_FORWARD_MARKERS)


def _patch_flux2_feed_forward(targets: list[nn.Module]) -> int:
  """Patch matched FLUX.2 gate-first ``Flux2FeedForward`` modules in ``targets``."""

  if not targets:
    return 0

  from .fused import fused_swiglu_mlp

  _check_new_fp8_symbols(("fp8_quantize_swiglu_gate_first", ))
  for parent in targets:
    parent._fp8_original_forward = parent.forward

    def _forward(self, hidden_states, *args, **kwargs):
      if (self.training or args or kwargs or hidden_states.dtype != torch.bfloat16
          or not hidden_states.is_cuda):
        return self._fp8_original_forward(hidden_states, *args, **kwargs)
      return fused_swiglu_mlp(
        hidden_states,
        self.linear_in,
        self.linear_out,
        gate=None,
        gate_first=True,
      )

    parent.forward = types.MethodType(_forward, parent)
  return len(targets)


def _detect_flux2_parallel_geometry(parent: nn.Module, down: nn.Module) -> bool:
  """Return whether packed QKV/MLP and ``to_out`` widths satisfy the concat producer rules."""

  inner_dim = getattr(parent, "inner_dim", None)
  mlp_hidden_dim = getattr(parent, "mlp_hidden_dim", None)
  if not (isinstance(inner_dim, int) and isinstance(mlp_hidden_dim, int) and inner_dim > 0
          and mlp_hidden_dim > 0 and getattr(parent, "mlp_mult_factor", None) == 2):
    return False
  cols = inner_dim + mlp_hidden_dim
  if getattr(parent.to_qkv_mlp_proj, "out_features", None) != 3 * inner_dim + 2 * mlp_hidden_dim:
    return False
  if down.in_features != cols or down.quantized_in_features != cols:
    return False
  if inner_dim % 8 != 0 or mlp_hidden_dim % 8 != 0 or cols % 16 != 0:
    return False
  return down.mode != "per_block" or cols % 128 == 0


def _find_flux2_parallel_targets(module: nn.Module) -> tuple[list[nn.Module], dict[str, int]]:
  """Return patchable single-stream blocks and skip-reason counts without mutating ``module``."""

  candidates = []
  for _, parent in module.named_modules():
    cls = parent.__class__
    if (cls.__name__ == "Flux2ParallelSelfAttention" and cls.__module__.startswith("diffusers")
        and not hasattr(parent, "_fp8_original_forward")):
      candidates.append(parent)
  if not candidates:
    return [], {}

  from diffusers.models.transformers.transformer_flux2 import (
    Flux2ParallelSelfAttnProcessor,
    Flux2SwiGLU,
  )

  stock_call = Flux2ParallelSelfAttnProcessor.__call__
  source_supported = _source_matches_markers(stock_call, _FLUX2_PARALLEL_PROCESSOR_MARKERS)
  swiglu_source_supported = _source_matches_markers(Flux2SwiGLU.forward,
                                                    _FLUX2_SWIGLU_FORWARD_MARKERS)
  registry_mod = sys.modules.get("cache_dit.distributed.transformers.async_ulysses.registry")
  class_async_patched = (registry_mod is not None
                         and registry_mod.AsyncUlyssesRegistry.get_original_method(
                           Flux2ParallelSelfAttnProcessor, "__call__") is not None)

  targets: list[nn.Module] = []
  skipped: dict[str, int] = {}
  for parent in candidates:
    proj = getattr(parent, "to_qkv_mlp_proj", None)
    down = getattr(parent, "to_out", None)
    activation = getattr(parent, "mlp_act_fn", None)
    reason = None
    if not (_is_plain_w8a8_layer(proj) and _is_plain_w8a8_layer(down)):
      # QW8A8Linear subclasses nn.Module, so a plain nn.Linear here is unquantized/excluded.
      if isinstance(proj, nn.Linear) or isinstance(down, nn.Linear):
        reason = "unquantized or excluded linear"
      else:
        reason = "TP-sharded or weight-only linear"
    elif type(activation) is not Flux2SwiGLU or not isinstance(activation.gate_fn, nn.SiLU):
      reason = "unexpected mlp activation"
    elif not swiglu_source_supported:
      reason = "upstream SwiGLU source changed"
    elif not _detect_flux2_parallel_geometry(parent, down):
      reason = "unsupported geometry or alignment"
    elif type(getattr(parent, "processor", None)) is not Flux2ParallelSelfAttnProcessor:
      reason = "non-stock attention processor"
    else:
      cp_cfg = getattr(parent.processor, "_cp_config", None)
      if class_async_patched or getattr(cp_cfg, "ulysses_async", False):
        reason = "async Ulysses patched processor"
      elif not source_supported:
        reason = "upstream processor source changed"
    if reason is not None:
      skipped[reason] = skipped.get(reason, 0) + 1
    else:
      targets.append(parent)
  return targets, skipped


def _patch_flux2_parallel_swiglu(targets: list[nn.Module], skipped: dict[str, int]) -> int:
  """Patch matched single-stream ``Flux2ParallelSelfAttention`` modules with SwiGLU+concat.

  Only non-TP plain linear layers with the exact stock ``Flux2ParallelSelfAttnProcessor``
  (verified by both ``__call__`` identity and source fingerprint at installation) and no
  async Ulysses patch are in ``targets``. At runtime the patched forward reverts to
  ``self._fp8_original_forward`` if kwargs, training mode, dtype, processor instance type
  or class-level ``__call__`` changed after installation.
  """

  if skipped:
    logger.info("[FP8] FLUX.2 single-stream fused SwiGLU skipped on %d block(s): %s.",
                sum(skipped.values()), skipped)
  if not targets:
    return 0

  from diffusers.models.transformers.transformer_flux2 import Flux2ParallelSelfAttnProcessor

  from .fused import flux2_parallel_swiglu_forward

  _check_new_fp8_symbols(("fp8_quantize_swiglu_concat", ))
  stock_cls = Flux2ParallelSelfAttnProcessor
  stock_call = stock_cls.__call__
  for parent in targets:
    parent._fp8_original_forward = parent.forward

    def _forward(self, hidden_states, attention_mask=None, image_rotary_emb=None, **kwargs):
      if (self.training or kwargs or hidden_states.dtype != torch.bfloat16
          or not hidden_states.is_cuda or type(self.processor) is not stock_cls
          or stock_cls.__call__ is not stock_call):
        return self._fp8_original_forward(
          hidden_states,
          attention_mask=attention_mask,
          image_rotary_emb=image_rotary_emb,
          **kwargs,
        )
      return flux2_parallel_swiglu_forward(self, hidden_states, attention_mask, image_rotary_emb)

    parent.forward = types.MethodType(_forward, parent)
  return len(targets)


def apply_fused_mlp_passes(module: nn.Module) -> dict[str, int]:
  """Install every supported native FP8 fused-MLP pass and return target counts.

  FLUX.2 target discovery and new-symbol preflight run before any pass mutates ``module``,
  so a missing extension entry never leaves the module partially patched.

  Skip counts (including ``mixed_quant_format`` when one side of an MLP pair was downgraded to
  weight-only or left unquantized) are stored on ``module._fp8_fused_mlp_skipped`` without
  changing the returned target-count dictionary.

  :param module: Root module whose Linear descendants are already quantized.
  :returns: Target counts keyed by ``gelu_mlp``, ``gelu_proj``, ``swiglu`` (including
    gate-first ``Flux2FeedForward`` on plain non-TP layers) and ``swiglu_parallel``
    (single-stream ``Flux2ParallelSelfAttention`` with stock processor on non-TP layers).
  """

  modules = list(module.modules())
  ff_targets = [m for m in modules if _detect_flux2_feed_forward(m)]
  par_targets, par_skipped = _find_flux2_parallel_targets(module)
  if ff_targets:
    _check_new_fp8_symbols(("fp8_quantize_swiglu_gate_first", ))
  if par_targets:
    _check_new_fp8_symbols(("fp8_quantize_swiglu_concat", ))

  skipped_stats: dict[str, int] = {}
  swiglu_parallel = _patch_flux2_parallel_swiglu(par_targets, par_skipped)
  swiglu_flux2 = _patch_flux2_feed_forward(ff_targets)
  if module.training and (swiglu_parallel or swiglu_flux2):
    logger.warning("[FP8] Module is in training mode; FLUX.2 fused MLP passes defer to the "
                   "original forward while self.training is True. Call .eval() for inference.")
  for m in modules:
    cls = m.__class__
    if (cls.__name__ == "Flux2ParallelSelfAttention" and cls.__module__.startswith("diffusers")
        and not hasattr(m, "_fp8_original_forward") and m not in par_targets):
      _record_skip(
        skipped_stats,
        _fp8_pair_skip_reason(getattr(m, "to_qkv_mlp_proj", None), getattr(m, "to_out", None)))
    elif (cls.__name__ == "Flux2FeedForward" and cls.__module__.startswith("diffusers")
          and m not in ff_targets and not hasattr(m, "_fp8_original_forward")):
      _record_skip(
        skipped_stats,
        _fp8_pair_skip_reason(getattr(m, "linear_in", None), getattr(m, "linear_out", None)))
  gelu_mlp = _patch_gelu_mlp(module, skipped_stats)
  gelu_proj = _patch_gelu_projection(module, skipped_stats)
  swiglu = _patch_swiglu(module, skipped_stats) + swiglu_flux2
  for reason, count in par_skipped.items():
    skipped_stats[reason] = skipped_stats.get(reason, 0) + count
  module._fp8_fused_mlp_skipped = dict(sorted(skipped_stats.items()))
  return {
    "gelu_mlp": gelu_mlp,
    "gelu_proj": gelu_proj,
    "swiglu": swiglu,
    "swiglu_parallel": swiglu_parallel,
  }


__all__ = ["apply_fused_mlp_passes"]
