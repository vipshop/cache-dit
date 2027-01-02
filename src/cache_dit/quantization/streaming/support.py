"""Shared streaming-conversion support predicates.

The streaming converter, the ``--streaming`` CLI gates and the runner all ask the same
questions: is this quantization config convertible in bounded memory, and if not, why not.
Keeping the answers here means a gate can never accept a config the runner then rejects.
"""

from __future__ import annotations

from typing import Any, Sequence

from ..config import TEXT_ENCODER_QUANT_TYPES
from ..native_select import NATIVE_QUANT_TYPES

NATIVE_STREAMING_KINDS = frozenset({"native_fp8", "native_fp4"})
# Text-encoder quant types that are both text-encoder types and native streaming kinds. The
# intersection is the only set of text-encoder types a bounded-memory conversion can emit.
STREAMING_TEXT_ENCODER_QUANT_TYPES = frozenset(TEXT_ENCODER_QUANT_TYPES) & NATIVE_QUANT_TYPES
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


def streaming_text_encoder_supported(config: Any) -> tuple[bool, str]:
  """Return whether one text-encoder config can be converted under ``--streaming``.

  The text encoder is converted as one atomic component through the non-streaming native
  serialization, so it is limited to the conservative intersection of text-encoder types and
  native quant types under ``backend='cache_dit'``.

  :param config: Text-encoder quantization config to test.
  :returns: ``(supported, reason)``; ``reason`` is empty when supported.
  """

  supported_types = sorted(STREAMING_TEXT_ENCODER_QUANT_TYPES)
  if config.quant_type not in STREAMING_TEXT_ENCODER_QUANT_TYPES:
    return (False, f"streaming text-encoder quantization supports quant_type in "
            f"{supported_types} with backend=cache_dit; got quant_type={config.quant_type!r}.")
  backend = getattr(config.backend, "name", str(config.backend))
  if backend != "CACHE_DIT":
    return (False, f"streaming text-encoder quantization supports quant_type in "
            f"{supported_types} with backend=cache_dit; got quant_type={config.quant_type!r} "
            f"with backend={backend!r}; pass backend=cache_dit in --quantize-config.")
  return streaming_quant_supported(config)


def parse_non_persistent_buffer_names(raw: str | None) -> tuple[str, ...] | None:
  """Parse the comma-separated ``--allow-non-persistent-buffers`` CLI value.

  Empty segments are rejected instead of skipped, so a trailing or doubled comma cannot
  silently drop a requested buffer name.

  :param raw: Raw CLI value, or ``None`` when the flag was not passed.
  :returns: Deduplicated exact buffer names in first-seen order, or ``None``.
  :raises ValueError: When `raw` is provided but contains an empty segment or no names.
  """

  if raw is None:
    return None
  parts = raw.split(",")
  names = [part.strip() for part in parts]
  if not names or any(not name for name in names):
    raise ValueError("--allow-non-persistent-buffers must be a comma-separated list of "
                     f"non-empty exact buffer names, got {raw!r}.")
  return tuple(dict.fromkeys(names))


def normalize_non_persistent_buffer_names(
  value: str | Sequence[str] | None, ) -> tuple[str, ...] | None:
  """Normalize a raw CLI string or pre-parsed buffer allowlist.

  :param value: Comma-separated string, sequence of exact buffer names, or ``None``.
  :returns: Deduplicated exact buffer names in first-seen order, or ``None``.
  :raises ValueError: When an entry is not a non-empty string, or the list is empty.
  """

  if value is None:
    return None
  if isinstance(value, str):
    return parse_non_persistent_buffer_names(value)
  names = []
  for item in value:
    if not isinstance(item, str) or not item.strip():
      raise ValueError("--allow-non-persistent-buffers entries must be non-empty strings, "
                       f"got {value!r}.")
    names.append(item.strip())
  if not names:
    raise ValueError("--allow-non-persistent-buffers must list at least one exact buffer name.")
  return tuple(dict.fromkeys(names))


def meta_non_persistent_state_candidates(shell: Any) -> tuple[list[str], list[str]]:
  """Detect unmaterialized (meta) non-persistent buffers and tensor attributes of a shell.

  Only leaves still on the meta device have no value in the shell and need the
  ``--allow-non-persistent-buffers`` constructor extraction. Non-persistent buffers or tensor
  attributes whose constructor already produced concrete values (for example CPU-computed
  frequency bands) are materialized on the shell and are not candidates: they need no opt-in
  and their exact names are not accepted by the allowlist.

  :param shell: Component shell built on the meta device.
  :returns: ``(non_persistent_buffers, tensor_attributes)`` sorted exact names.
  """

  from ..serialization import _iter_tensor_attributes

  persistent = set(shell.state_dict())
  buffers = sorted(name for name, tensor in shell.named_buffers()
                   if name not in persistent and bool(getattr(tensor, "is_meta", False)))
  attributes = []
  for path, kind, value in _iter_tensor_attributes(shell):
    leaves = [value] if kind == "tensor" else list(value)
    if any(bool(getattr(leaf, "is_meta", False)) for leaf in leaves):
      attributes.append(path)
  return buffers, sorted(attributes)


def resolve_non_persistent_state_allowlist(
  non_persistent: Sequence[str],
  tensor_attributes: Sequence[str],
  allow: str | Sequence[str] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
  """Validate an allowlist against unmaterialized non-persistent state.

  Both categories are meta constructor state a meta shell cannot materialize. Every detected
  name that is not explicitly allowed keeps failing closed; without an allowlist the original
  rejection messages are raised unchanged apart from the appended opt-in hint.

  :param non_persistent: Unmaterialized (meta) non-persistent buffer names detected on the
    component shell.
  :param tensor_attributes: Unmaterialized (meta) tensor attribute paths detected on the
    component shell.
  :param allow: Exact allowed names, a raw CLI string, or ``None``.
  :returns: ``(allowed_buffers, allowed_attributes)`` in first-seen order.
  :raises ValueError: When the allowlist is malformed, names a path that is not an
    unmaterialized non-persistent buffer or tensor attribute of this shell, or leaves detected
    state unresolved.
  """

  buffers = sorted(non_persistent)
  attributes = sorted(tensor_attributes)
  allowed = normalize_non_persistent_buffer_names(allow)
  if allowed is None:
    if buffers:
      raise ValueError(
        "Streaming conversion cannot materialize non-persistent buffer(s) "
        f"{buffers[:8]} (meta shells hold no values); convert with the existing pipeline "
        "converter or remove those buffers. If they are deterministic constructor constants, "
        "pass --allow-non-persistent-buffers with their exact names.")
    if attributes:
      raise ValueError(
        "Streaming conversion cannot materialize tensor attribute(s) "
        f"{attributes[:8]} (meta shells hold no values); convert with the existing pipeline "
        "converter or remove those attributes. If they are deterministic constructor constants, "
        "pass --allow-non-persistent-buffers with their exact names.")
    return (), ()
  buffer_set = set(buffers)
  attribute_set = set(attributes)
  ambiguous = sorted(buffer_set & attribute_set)
  if ambiguous:
    raise ValueError(f"Name(s) {ambiguous} are ambiguous: the component shell exposes them as "
                     "both non-persistent buffers and tensor attributes.")
  unknown = sorted(set(allowed) - buffer_set - attribute_set)
  if unknown:
    raise ValueError(
      f"--allow-non-persistent-buffers names {unknown} do not match any meta non-persistent "
      f"buffer or tensor attribute of this component. Non-persistent buffers "
      f"({len(buffers)}): {buffers[:12]}; tensor attributes "
      f"({len(attributes)}): {attributes[:12]}.")
  allowed_buffers = tuple(name for name in allowed if name in buffer_set)
  allowed_attributes = tuple(name for name in allowed if name in attribute_set)
  allowed_buffer_set = set(allowed_buffers)
  allowed_attribute_set = set(allowed_attributes)
  remaining_buffers = [name for name in buffers if name not in allowed_buffer_set]
  if remaining_buffers:
    raise ValueError(
      "Streaming conversion cannot materialize non-persistent buffer(s) "
      f"{remaining_buffers[:8]} (meta shells hold no values); convert with the existing "
      "pipeline converter or remove those buffers. If they are deterministic constructor "
      "constants, pass --allow-non-persistent-buffers with their exact names.")
  remaining_attributes = [name for name in attributes if name not in allowed_attribute_set]
  if remaining_attributes:
    raise ValueError(
      "Streaming conversion cannot materialize tensor attribute(s) "
      f"{remaining_attributes[:8]} (meta shells hold no values); convert with the existing "
      "pipeline converter or remove those attributes. If they are deterministic constructor "
      "constants, pass --allow-non-persistent-buffers with their exact names.")
  return allowed_buffers, allowed_attributes


def resolve_non_persistent_buffer_allowlist(
  non_persistent: Sequence[str],
  allow: str | Sequence[str] | None = None,
) -> tuple[str, ...]:
  """Validate an allowlist against non-persistent buffers only.

  :param non_persistent: Unmaterialized (meta) non-persistent buffer names detected on the
    component shell.
  :param allow: Exact allowed buffer names, a raw CLI string, or ``None``.
  :returns: The allowed names in first-seen order; empty when the shell has none.
  :raises ValueError: When the allowlist is malformed, names a buffer that is not an
    unmaterialized non-persistent buffer of this shell, or leaves other non-persistent buffers
    unresolved.
  """

  allowed_buffers, _ = resolve_non_persistent_state_allowlist(non_persistent, (), allow)
  return allowed_buffers


__all__ = [
  "NATIVE_STREAMING_KINDS",
  "SUPPORTED_STREAMING_DESCRIPTION",
  "SVDQ_PTQ_STREAMING_REASON",
  "meta_non_persistent_state_candidates",
  "normalize_non_persistent_buffer_names",
  "parse_non_persistent_buffer_names",
  "resolve_non_persistent_buffer_allowlist",
  "resolve_non_persistent_state_allowlist",
  "streaming_quant_supported",
  "streaming_dtype_error",
  "svdq_streaming_dq_supported",
  "svdq_streaming_kwargs_reason",
  "svdq_streaming_ptq_supported",
]
