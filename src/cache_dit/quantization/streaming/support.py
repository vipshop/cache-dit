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

SVDQ_PTQ_STREAMING_REASON = ("PTQ streaming arrives with calibration_spans_path support; "
                             "quantize PTQ online instead.")
SUPPORTED_STREAMING_DESCRIPTION = ("native FP8/NVFP4 streaming conversion and SVDQ dynamic "
                                   "quantization (_dq) for every SVDQ family; SVDQ PTQ streaming "
                                   "needs calibration_spans_path support and is not available yet")
# `quantize_device` values a streaming SVDQ run accepts: streaming quantizes on the compute device
# it was handed, so `cpu` would be recorded as provenance while the math ran elsewhere.
_STREAMING_SVDQ_QUANTIZE_DEVICES = frozenset({None, "auto", "cuda"})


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


def svdq_streaming_dq_supported(config: Any) -> tuple[bool, str]:
  """Return whether one SVDQ dynamic-quantization config supports streaming conversion.

  :param config: Quantization config to test.
  :returns: ``(supported, reason)``; ``reason`` is empty when supported.
  """

  if not config.is_svdq() or not config.is_svdq_dq():
    return False, "only SVDQ dynamic quantization (_dq) configs take this streaming path."
  svdq_kwargs = config.get_svdq_kwargs()
  if svdq_kwargs.get("smooth_strategy") == "few_shot":
    return False, ("SVDQ smooth_strategy='few_shot' needs forward passes to materialize and "
                   "cannot be streamed offline.")
  if svdq_kwargs.get("fused_mlp", False):
    return False, "streaming conversion does not support fused MLP post-passes."
  quantize_device = svdq_kwargs.get("quantize_device")
  if quantize_device not in _STREAMING_SVDQ_QUANTIZE_DEVICES:
    return False, (f"SVDQ quantize_device={quantize_device!r} is not supported by streaming "
                   "conversion, which always decomposes and packs on the device it runs on; drop "
                   "the override or use 'auto'/'cuda'.")
  return True, ""


def svdq_streaming_ptq_supported(config: Any) -> tuple[bool, str]:
  """Return whether one SVDQ PTQ config supports streaming conversion.

  Streaming PTQ needs a caller-supplied activation span source, which is not part of this
  release; every PTQ config therefore fails closed with an actionable reason.

  :param config: Quantization config to test.
  :returns: ``(False, reason)`` for every SVDQ PTQ config.
  """

  if not config.is_svdq() or config.is_svdq_dq():
    return False, "only SVDQ PTQ (no _dq suffix) configs take this streaming path."
  return False, SVDQ_PTQ_STREAMING_REASON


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


def streaming_svdq_supported(config: Any) -> bool:
  """Return whether a config streams SVDQ weights rather than native FP8/NVFP4 tensors.

  :param config: Quantization config to test.
  :returns: ``True`` for SVDQ configs that pass :func:`streaming_quant_supported`.
  """

  return config.is_svdq() and streaming_quant_supported(config)[0]


__all__ = [
  "NATIVE_STREAMING_KINDS",
  "SUPPORTED_STREAMING_DESCRIPTION",
  "SVDQ_PTQ_STREAMING_REASON",
  "streaming_quant_supported",
  "streaming_dtype_error",
  "streaming_svdq_supported",
  "svdq_streaming_dq_supported",
  "svdq_streaming_ptq_supported",
]
