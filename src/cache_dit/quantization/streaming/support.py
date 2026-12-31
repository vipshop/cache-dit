"""Shared streaming-conversion support predicates.

The streaming converter, the ``--streaming`` CLI gates and the runner all ask the same
questions: is this quantization config convertible in bounded memory, and if not, why not.
Keeping the answers here means a gate can never accept a config the runner then rejects.
"""

from __future__ import annotations

from typing import Any

from ..native_select import NATIVE_QUANT_TYPES

NATIVE_STREAMING_KINDS = frozenset({"native_fp8", "native_fp4"})
_FP8_STREAMING_QUANT_TYPES = frozenset({
  "float8_per_row",
  "float8_per_tensor",
  "float8_per_block",
  "float8_weight_only",
})
_FP4_STREAMING_QUANT_TYPES = frozenset({"nvfp4", "nvfp4_weight_only"})

SVDQ_PTQ_STREAMING_REASON = (
  "SVDQ PTQ (non-_dq) streaming conversion needs an activation-span sidecar: build one with "
  "cache_dit.quantization.svdquant.calibration_spans.build_svdq_calibration_spans and pass "
  "svdq_kwargs['calibration_spans_path']=<sidecar dir>.")
SUPPORTED_STREAMING_DESCRIPTION = (
  "native FP8/NVFP4 streaming conversion, SVDQ dynamic quantization (_dq) for every SVDQ family, "
  "and SVDQ post-training quantization from a calibration-span sidecar")
# `quantize_device` values a streaming SVDQ run accepts: streaming quantizes on the compute device
# it was handed, so `cpu` would be recorded as provenance while the math ran elsewhere.
_STREAMING_SVDQ_QUANTIZE_DEVICES = frozenset({None, "auto", "cuda"})
# A manifest records the device its conversion actually ran on, which includes `cpu` for a CPU
# conversion, so loading accepts every value a streaming conversion can record.
_RECORDED_SVDQ_QUANTIZE_DEVICES = frozenset({None, "auto", "cuda", "cpu"})


def streaming_dtype_error(torch_dtype: Any) -> str:
  """Return the shared error text for a non-BF16 streaming conversion dtype.

  :param torch_dtype: Requested dtype, either a CLI name or a ``torch.dtype``.
  :returns: One message shared by the CLI gate, the config gate and the binding.
  """

  return (f"Streaming conversion requires bfloat16 weights (--torch-dtype bfloat16), got "
          f"{torch_dtype!r}.")


def _native_streaming_kind(config: Any) -> str | None:
  if config.quant_type in _FP4_STREAMING_QUANT_TYPES:
    return "native_fp4"
  if config.quant_type in _FP8_STREAMING_QUANT_TYPES:
    return "native_fp8"
  return None


def svdq_streaming_kwargs_reason(
  svdq_kwargs: Any,
  *,
  recorded: bool = False,
) -> str:
  """Return why one resolved SVDQ kwargs mapping cannot be streamed.

  The conversion gate and the streaming loader ask the same question, so a manifest whose
  recorded kwargs a streaming conversion could never have produced fails closed on load instead
  of building layer modules from settings the runner rejects.

  :param svdq_kwargs: Resolved SVDQ kwargs of a config, or a manifest's recorded provenance.
  :param recorded: Whether the mapping is a manifest record, where the device a conversion
    actually ran on (``"cpu"`` included) is legitimate provenance.
  :returns: The unsupported reason, or an empty string when the kwargs can stream.
  """

  if svdq_kwargs.get("smooth_strategy") == "few_shot":
    return ("SVDQ svdq_kwargs['smooth_strategy']='few_shot' needs forward passes to materialize "
            "and cannot be streamed offline.")
  if svdq_kwargs.get("fused_mlp", False):
    return ("streaming conversion does not support svdq_kwargs['fused_mlp']=True (fused MLP "
            "post-passes).")
  quantize_device = svdq_kwargs.get("quantize_device")
  allowed = (_RECORDED_SVDQ_QUANTIZE_DEVICES if recorded else _STREAMING_SVDQ_QUANTIZE_DEVICES)
  if quantize_device not in allowed:
    if recorded:
      return (f"recorded svdq_kwargs['quantize_device']={quantize_device!r} is not a device a "
              "streaming conversion can record; expected one of "
              f"{sorted(allowed, key=str)}.")
    return (f"SVDQ quantize_device={quantize_device!r} is not supported by streaming "
            "conversion, which always decomposes and packs on the device it runs on; drop the "
            "override or use 'auto'/'cuda'.")
  return ""


def svdq_streaming_dq_supported(config: Any) -> tuple[bool, str]:
  """Return whether one SVDQ dynamic-quantization config supports streaming conversion.

  :param config: Quantization config to test.
  :returns: ``(supported, reason)``; ``reason`` is empty when supported.
  """

  if not config.is_svdq() or not config.is_svdq_dq():
    return False, "only SVDQ dynamic quantization (_dq) configs take this streaming path."
  reason = svdq_streaming_kwargs_reason(config.get_svdq_kwargs())
  if reason:
    return False, reason
  return True, ""


def svdq_streaming_ptq_supported(config: Any) -> tuple[bool, str]:
  """Return whether one SVDQ PTQ config supports streaming conversion.

  Streaming conversion never runs a calibration forward pass, so a streamed PTQ run reads its
  per-layer activation spans from a calibration sidecar built by a separate producer step. Every
  other PTQ property - no callback, no monolithic serialization target, activation smoothing, no
  fused MLP post-pass - has to hold on top of the sidecar.

  :param config: Quantization config to test.
  :returns: ``(supported, reason)``; ``reason`` is empty when supported.
  """

  if not config.is_svdq() or config.is_svdq_dq():
    return False, "only SVDQ PTQ (no _dq suffix) configs take this streaming path."
  svdq_kwargs = config.get_svdq_kwargs()
  if not svdq_kwargs.get("calibration_spans_path"):
    return False, SVDQ_PTQ_STREAMING_REASON
  reason = svdq_streaming_kwargs_reason(svdq_kwargs)
  if reason:
    return False, reason
  smooth_strategy = str(svdq_kwargs.get("smooth_strategy", "activation"))
  if smooth_strategy != "activation":
    return False, ("streaming SVDQ PTQ supports svdq_kwargs['smooth_strategy']='activation' only, "
                   f"got {smooth_strategy!r}.")
  if config.calibrate_fn is not None:
    return False, ("streaming SVDQ PTQ reads its activation spans from the sidecar and cannot run "
                   "a calibration callback; drop quantize_config.calibrate_fn.")
  if config.serialize_to is not None:
    return False, ("streaming SVDQ PTQ writes every layer into the streaming checkpoint and cannot "
                   "also write a monolithic component; leave serialize_to unset.")
  return True, ""


def streaming_quant_supported(
  config: Any,
  *,
  serialization_kind: str | None = None,
) -> tuple[bool, str]:
  """Return whether a quantization config can be streamed by bounded-memory conversion.

  :param config: Quantization config to test.
  :param serialization_kind: Optional ``_serialization_kind(config)`` value computed by a
    caller that already needs it; derived locally when omitted.
  :returns: ``(supported, reason)``; ``reason`` is empty when supported.
  """

  if config.is_svdq():
    if config.is_svdq_dq():
      return svdq_streaming_dq_supported(config)
    return svdq_streaming_ptq_supported(config)
  if config.quant_type not in NATIVE_QUANT_TYPES:
    return (False, f"Streaming conversion supports native FP8/NVFP4 quant types "
            f"{sorted(NATIVE_QUANT_TYPES)} and SVDQ dynamic quantization, got "
            f"{config.quant_type!r}.")
  kind = serialization_kind if serialization_kind is not None else _native_streaming_kind(config)
  if kind not in NATIVE_STREAMING_KINDS:
    return (False, f"Streaming conversion requires a native FP8/NVFP4 checkpoint kind, got "
            f"{kind!r}.")
  return True, ""


__all__ = [
  "NATIVE_STREAMING_KINDS",
  "SUPPORTED_STREAMING_DESCRIPTION",
  "SVDQ_PTQ_STREAMING_REASON",
  "streaming_quant_supported",
  "streaming_dtype_error",
  "svdq_streaming_dq_supported",
  "svdq_streaming_kwargs_reason",
  "svdq_streaming_ptq_supported",
]
