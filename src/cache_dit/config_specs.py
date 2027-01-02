"""Neutral parameter parsing shared by the generate/serve CLIs and launch API."""

import argparse
import ast
from decimal import Decimal
import re
from typing import Any, Callable, Dict, Optional, Tuple

from .caching.cache_contexts.cache_config import normalize_mask_policy
from .caching.cache_contexts.calibrators import normalize_calibrator_type
from .offload import _parse_byte_size_arg
from .quantization.config import _AUTO_PRECISION_KEYS
from .quantization.config import _GRADIENT_ONLY_KEYS
from .quantization.config import TEXT_ENCODER_QUANT_TYPES, TRANSFORMER_QUANT_TYPES

Caster = Callable[[str], Any]

_TRUE_WORDS = ("1", "true", "yes", "on")
_FALSE_WORDS = ("0", "false", "no", "off")
_NULL_WORDS = ("auto", "none")

_BYTE_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgt]?i?b)?\s*$", re.IGNORECASE)
_BYTE_SIZE_UNITS = {
  None: 1,
  "b": 1,
  "kb": 10 ** 3,
  "mb": 10 ** 6,
  "gb": 10 ** 9,
  "tb": 10 ** 12,
  "kib": 2 ** 10,
  "mib": 2 ** 20,
  "gib": 2 ** 30,
  "tib": 2 ** 40,
}

_PLAN_PATH_SYNTAX_HINT = (
  " If a plan_path contains ',' or '+', pass it through a launch YAML mapping: "
  "quantize.auto_precision.plan_path.")


def parse_param_pairs(
  value: str,
  flag: str,
  example: str,
  allow_empty: bool = True,
  head_key: Optional[str] = None,
) -> Optional[Dict[str, str]]:
  """Parse a ``k=v,k=v`` list into a raw key -> value mapping.

  Only the syntax is validated here; keys are resolved later against the spec of the flag that
  scopes them, because argparse does not guarantee the scoping flag is parsed first.

  :param value: Raw argument value.
  :param flag: Flag name used in error messages.
  :param example: Example value quoted in the error message.
  :param allow_empty: Whether an empty value is accepted; turn it off for a flag that is itself the
    switch, so an empty shell variable cannot silently disable the feature.
  :param head_key: When set, the first entry may omit ``key=``; it is then read as
    ``head_key=<entry>`` (e.g. ``--cache-config 'DBCache,rdt=0.2'``).
  :returns: The raw mapping, or None for an empty value.
  """

  if value is None or value.strip() == "":
    if allow_empty:
      return None
    raise argparse.ArgumentTypeError(f"{flag} needs at least one key=value pair, e.g. {example}.")
  params: Dict[str, str] = {}
  head_pending = head_key is not None
  for item in value.split(","):
    item = item.strip()
    if not item:
      continue
    if head_pending:
      head_pending = False
      if "=" not in item:
        params[head_key] = item
        continue
    key, sep, raw = item.partition("=")
    if sep == "" or key.strip() == "":
      hint = _PLAN_PATH_SYNTAX_HINT if flag == "--quantize-config" else ""
      raise argparse.ArgumentTypeError(
        f"Invalid {flag} entry '{item}'. Expected 'key=value' pairs, e.g. {example}.{hint}")
    params[key.strip().lower()] = raw.strip()
  return params


def pairs_parser(
  flag: str,
  example: str,
  allow_empty: bool = True,
  head_key: Optional[str] = None,
) -> Callable[[str], Optional[Dict[str, str]]]:
  """Build the argparse ``type`` of one params flag.

  :param flag: Flag name used in error messages.
  :param example: Example value quoted in the error message.
  :param allow_empty: Whether an empty value is accepted, see `parse_param_pairs`.
  :param head_key: Optional shorthand key for a bare first entry, see `parse_param_pairs`.
  :returns: A single-argument callable for ``add_argument(type=...)``.
  """

  return lambda value: parse_param_pairs(value, flag, example, allow_empty, head_key)


def _as_bool(text: str) -> bool:
  low = text.strip().lower()
  if low in _TRUE_WORDS:
    return True
  if low in _FALSE_WORDS:
    return False
  raise ValueError(f"expects a boolean, got '{text}'.")


def _one_of(choices, normalize=lambda text: text) -> Caster:

  def _cast(text: str) -> Any:
    value = normalize(text.strip())
    if value not in choices:
      raise ValueError(f"expects one of {list(choices)}, got '{text}'.")
    return value

  return _cast


def _optional(caster: Caster) -> Caster:

  def _cast(text: str) -> Any:
    low = text.strip().lower()
    return None if low in _NULL_WORDS else caster(text)

  return _cast


def _plus_list(text: str) -> list:
  return [item.strip() for item in text.split("+") if item.strip()]


def _plus_names(text: str) -> list:
  names = _plus_list(text)
  if not names or any(not item.strip() for item in text.split("+")):
    raise ValueError(f"expects non-empty names separated by '+', got '{text}'.")
  return names


def parse_byte_size(value: str | int) -> int:
  """Parse a positive byte size with decimal and binary suffixes.

  Decimal suffixes ``KB``/``MB``/``GB``/``TB`` are powers of 1000; binary suffixes
  ``KiB``/``MiB``/``GiB``/``TiB`` are powers of 1024. Raw integers are bytes, and fractional
  values are accepted when they resolve to a whole number of bytes.

  :param value: Byte-size text or positive integer byte count.
  :returns: Positive size in bytes.
  """

  if isinstance(value, int) and not isinstance(value, bool):
    if value <= 0:
      raise argparse.ArgumentTypeError(f"Byte-size value must be > 0, got {value!r}.")
    return value
  if not isinstance(value, str):
    raise argparse.ArgumentTypeError(
      f"Expected a positive byte value like 4096, 512MiB, 4GiB, or 4GB, got {value!r}.")
  match = _BYTE_SIZE_RE.match(value)
  if match is None:
    raise argparse.ArgumentTypeError(
      "Expected a positive byte value like 4096, 512MiB, 4GiB, or 4GB.")
  number_text, unit_text = match.groups()
  try:
    number = Decimal(number_text)
  except Exception as exc:
    raise argparse.ArgumentTypeError(
      f"Invalid byte-size value {value!r}; expected a positive number.") from exc
  if number <= 0:
    raise argparse.ArgumentTypeError(f"Byte-size value must be > 0, got {value!r}.")
  unit = unit_text.lower() if unit_text is not None else None
  multiplier = _BYTE_SIZE_UNITS.get(unit)
  if multiplier is None:
    raise argparse.ArgumentTypeError(
      f"Unsupported byte-size suffix in {value!r}; use B, KB/MB/GB/TB, or KiB/MiB/GiB/TiB.")
  byte_value = number * multiplier
  if byte_value != byte_value.to_integral_value():
    raise argparse.ArgumentTypeError(
      f"Byte-size value {value!r} does not resolve to a whole number of bytes.")
  return int(byte_value)


def _snake(text: str) -> str:
  return text.strip().lower().replace("-", "_")


_quant_type = _one_of(TRANSFORMER_QUANT_TYPES, _snake)
_text_encoder_type = _one_of(TEXT_ENCODER_QUANT_TYPES, _snake)


def _text_encoder(text: str) -> Any:
  low = text.strip().lower()
  if low in _TRUE_WORDS:
    return True
  return _text_encoder_type(text)


# Quant types accepted inside `precision_plan` (matches TorchAO `_ALLOWED_QUANTIZE_TYPES` and
# native FP8/NVFP4 plan whitelists; `bf16` is intentionally excluded).
_PRECISION_PLAN_QUANT_TYPES = frozenset({
  "float8_per_row",
  "float8_per_tensor",
  "float8_per_block",
  "float8_weight_only",
  "nvfp4",
  "nvfp4_weight_only",
  "int8_per_row",
  "int8_per_tensor",
  "int8_weight_only",
  "int4_weight_only",
})


def _precision_plan_type(text: Any) -> str:
  """Validate and normalize one ``precision_plan`` quant type string.

  :param text: Raw quant type name or alias.
  :returns: Canonical quant type string from ``_PRECISION_PLAN_QUANT_TYPES``.
  """
  if not isinstance(text, str):
    raise ValueError(f"precision_plan quant_type must be a string, got {text!r}.")
  snake = _snake(text)
  value = QUANT_TYPE_ALIASES.get(snake, snake)
  if value == "bf16" or value not in _PRECISION_PLAN_QUANT_TYPES:
    raise ValueError(f"expects one of {sorted(_PRECISION_PLAN_QUANT_TYPES)} in precision_plan, "
                     f"got '{text}' (use exclude_layers to keep layers in BF16).")
  return value


def _precision_plan(value: Any) -> Dict[str, str]:
  """Parse ``pattern1:type1+pattern2:type2`` (or a mapping) into ``precision_plan``.

  :param value: ``pattern:quant_type`` string separated by ``+``, or a mapping.
  :returns: Mapping of pattern to canonical quant type.
  """
  from collections.abc import Mapping

  if isinstance(value, Mapping):
    pairs = list(value.items())
  elif isinstance(value, str):
    if not value.strip():
      raise ValueError("expects non-empty 'pattern:quant_type' entries separated by '+'.")
    pairs = []
    for item in value.split("+"):
      pattern, sep, qtype = item.strip().partition(":")
      if not sep:
        raise ValueError(f"expected 'pattern:quant_type', got '{item}'.")
      pairs.append((pattern, qtype))
  else:
    raise ValueError(f"expects 'pattern1:type1+pattern2:type2' or a mapping, got {value!r}.")

  plan: Dict[str, str] = {}
  for key, raw_type in pairs:
    pattern = str(key).strip()
    if not pattern:
      raise ValueError("precision_plan pattern must be non-empty.")
    if pattern in plan:
      raise ValueError(f"precision_plan pattern '{pattern}' is given twice.")
    plan[pattern] = _precision_plan_type(raw_type)
  return plan


def _coerce_observer_fields(pairs: list[Tuple[str, Any]]) -> Dict[str, Any]:
  """Validate observer option pairs and apply defaults.

  :param pairs: Sequence of ``(option_name, raw_value)`` pairs.
  :returns: Normalized observer keyword arguments (``enabled`` defaults to True).
  """
  allowed = ("enabled", "json_path", "max_steps", "keep_refs_on_gpu")
  result: Dict[str, Any] = {}
  for key, value in pairs:
    k = str(key).strip()
    if k not in allowed:
      raise ValueError(f"unknown observer option '{k}'; valid options: {list(allowed)}.")
    if k in result:
      raise ValueError(f"observer option '{k}' is given twice.")
    if k in ("enabled", "keep_refs_on_gpu"):
      result[k] = value if isinstance(value, bool) else _as_bool(str(value))
    elif k == "max_steps":
      try:
        result[k] = int(str(value).strip())
      except ValueError as e:
        raise ValueError(f"observer max_steps expects an integer, got {value!r}.") from e
    else:
      text = str(value).strip()
      if not text or text.lower() in _NULL_WORDS:
        raise ValueError("observer json_path must be a non-empty file path.")
      result[k] = text
  result.setdefault("enabled", True)
  return result


def _observer(value: Any) -> Dict[str, Any]:
  """Parse ``true``/``false`` or ``key=value+...`` (or a mapping) into observer kwargs.

  :param value: Boolean or ``key=value`` string separated by ``+``, or a mapping.
  :returns: Normalized observer keyword arguments.
  """
  from collections.abc import Mapping

  if isinstance(value, Mapping):
    return _coerce_observer_fields(list(value.items()))
  if isinstance(value, bool):
    return {"enabled": value}
  if not isinstance(value, str):
    raise ValueError(f"expects true/false or key=value options separated by '+', got {value!r}.")
  text = value.strip()
  if text.lower() in _TRUE_WORDS:
    return {"enabled": True}
  if text.lower() in _FALSE_WORDS:
    return {"enabled": False}
  pairs: list[Tuple[str, Any]] = []
  for item in text.split("+"):
    key, sep, raw = item.partition("=")
    if not sep:
      raise ValueError(f"expected 'key=value' in observer config, got '{item}'.")
    pairs.append((key, raw))
  return _coerce_observer_fields(pairs)


def _fp4_kwargs(value: Any) -> Dict[str, Any]:
  """Parse ``weight_scale_search=rtn|4o6`` (or a mapping) into native NVFP4 kwargs.

  :param value: ``key=value`` string separated by ``+``, or a mapping.
  :returns: Normalized native NVFP4 keyword arguments.
  """
  from collections.abc import Mapping

  if isinstance(value, Mapping):
    pairs = list(value.items())
  elif isinstance(value, str):
    if not value.strip():
      raise ValueError("expects at least one 'key=value' entry.")
    pairs = []
    for item in value.split("+"):
      key, sep, raw = item.partition("=")
      if not sep:
        raise ValueError(f"expected 'key=value' in fp4_kwargs, got '{item}'.")
      pairs.append((key, raw))
  else:
    raise ValueError(f"expects key=value options separated by '+' or a mapping, got {value!r}.")
  result: Dict[str, Any] = {}
  for key, raw in pairs:
    k = str(key).strip().lower()
    if k != "weight_scale_search":
      raise ValueError("unknown fp4_kwargs option "
                       f"'{k}'; valid options: ['weight_scale_search'].")
    if k in result:
      raise ValueError(f"fp4_kwargs option '{k}' is given twice.")
    text = str(raw).strip().lower()
    if text not in ("rtn", "4o6"):
      raise ValueError(f"fp4_kwargs weight_scale_search expects one of ['rtn', '4o6'], "
                       f"got '{raw}'.")
    result[k] = text
  return result


def _auto_precision(value: Any) -> Dict[str, Any]:
  """Parse auto-precision options expressible without a Python calibration callable.

  :param value: Boolean, ``key=value`` options separated by ``+``, or a mapping.
  :returns: Normalized options for :class:`QuantizeConfig`.
  """
  from collections.abc import Mapping

  if isinstance(value, Mapping):
    pairs = list(value.items())
  elif isinstance(value, bool):
    pairs = [("enabled", value)]
  elif isinstance(value, str):
    text = value.strip()
    if text.lower() in _TRUE_WORDS:
      pairs = [("enabled", True)]
    elif text.lower() in _FALSE_WORDS:
      pairs = [("enabled", False)]
    else:
      pairs = []
      for item in text.split("+"):
        key, sep, raw = item.partition("=")
        if not sep:
          raise ValueError(f"expected 'key=value' in auto_precision, got '{item}'." +
                           _PLAN_PATH_SYNTAX_HINT)
        pairs.append((key, raw))
  else:
    raise ValueError(f"expects key=value options separated by '+' or a mapping, got {value!r}.")

  allowed = tuple(key for key in _AUTO_PRECISION_KEYS if key not in _GRADIENT_ONLY_KEYS)
  result: Dict[str, Any] = {}
  for key, raw in pairs:
    k = str(key).strip().lower()
    if k in _GRADIENT_ONLY_KEYS:
      raise ValueError(
        f"auto_precision option '{k}' is Python-only and requires policy='gradient' with a "
        "calibration_fn; CLI/YAML supports fixed_role and replay only.")
    if k not in allowed:
      raise ValueError(f"unknown auto_precision option '{k}'; valid options: {list(allowed)}.")
    if k in result:
      raise ValueError(f"auto_precision option '{k}' is given twice.")
    if k == "calibration_fn":
      raise ValueError("auto_precision calibration_fn is only available through the Python API.")
    if k == "enabled":
      result[k] = raw if isinstance(raw, bool) else _as_bool(str(raw))
    elif k == "budget_ratio":
      if isinstance(raw, bool):
        raise ValueError("auto_precision budget_ratio expects a float, got a boolean.")
      try:
        result[k] = float(str(raw).strip())
      except ValueError as e:
        raise ValueError(f"auto_precision budget_ratio expects a float, got {raw!r}.") from e
    else:
      if raw is None:
        raise ValueError(f"auto_precision {k} must not be null.")
      if k == "plan_path" and not isinstance(raw, str):
        raise ValueError("auto_precision plan_path expects a string path.")
      text = str(raw).strip()
      if not text or (k == "plan_path" and text.lower() in _NULL_WORDS):
        raise ValueError(f"auto_precision {k} must be a non-empty value.")
      result[k] = (text.lower() if k in ("high_quant_type", "policy", "budget_scope",
                                         "score_aggregation", "allocator") else text)

  if result.get("enabled", True):
    policy = result.get("policy")
    if policy == "gradient":
      raise ValueError("auto_precision policy='gradient' requires a Python calibration_fn; "
                       "CLI/YAML supports fixed_role and replay only.")
    if policy == "observer" or (policy is None and "plan_path" not in result):
      raise ValueError("live observer auto_precision requires a Python calibration_fn; "
                       "CLI/YAML supports fixed_role and replay only.")
  return result


# `--quantize-config` keys. All but `text_encoder` are `QuantizeConfig` fields and share their name;
# `text_encoder` selects a component on the CLI and dispatches to the text encoder quantization
# helpers.
QUANTIZE_PARAM_SPECS: Dict[str, Caster] = {
  "quant_type": _quant_type,
  "backend": _one_of(("auto", "torchao", "cache_dit", "mindiesd")),
  "regional_quantize": _as_bool,
  "per_tensor_fallback": _as_bool,
  "exclude_layers": _plus_list,
  "precision_plan": _precision_plan,
  "observer": _observer,
  "auto_precision": _auto_precision,
  "fp4_kwargs": _fp4_kwargs,
  "text_encoder": _text_encoder,
  "verbose": _as_bool,
  "fp8_fused_mlp": _as_bool,
  "fp4_fused_mlp": _as_bool,
  "mxfp4_quantize_device": _one_of(("auto", "cpu", "cuda")),
}

# `--svdq-config` keys: exactly the `svdq_kwargs` accepted by `QuantizeConfig`, same order.
SVDQ_PARAM_SPECS: Dict[str, Caster] = {
  "streaming": _as_bool,
  "calibrate_precision": str,
  "runtime_kernel": _optional(str),
  "lora_layout": _optional(str),
  "quantize_device": str,
  "activation_buffer_flush_sample_count": _optional(int),
  "activation_buffer_flush_cpu_bytes": _optional(_parse_byte_size_arg),
  "smooth_strategy": str,
  "few_shot_steps": _optional(int),
  "few_shot_relax_factor": float,
  "few_shot_relax_top_ratio": float,
  "few_shot_relax_strategy": str,
  "few_shot_auto_compile": _as_bool,
  "fused_mlp": _as_bool,
  "svd_refine_iters": int,
  "nvfp4_residual_scale_search": _one_of(("default", "4o6")),
  "packed_a4_stages": int,
  "packed_a4_inner_group": int,
  "calibration_spans_path": _optional(str),
}

# `--attn-config` keys per attention backend. Every key maps onto one process-wide setter of its
# backend: `set_sol_attn_config(**fields)` for sol_attn, `set_deco_config(**fields)` for deco,
# `set_ffpa_<key>(value)` for ffpa*. The ffpa `bits` shorthand is a selector, not a key of these
# tables: it rewrites `type=ffpa` into one of the concrete ffpa backends before the remaining keys
# are validated.
_FFPA_HYBRID_KEYS = {
  "hybrid": _as_bool,
  "hybrid_n_early": int,
}
ATTN_PARAM_SPECS: Dict[str, Dict[str, Caster]] = {
  "sol_attn": {
    "tau": float,
    "thresh_type": _one_of(("diag", "exact")),
    "strict": _as_bool,
    "sink_tokens": int,
  },
  "deco": {
    "pv_format": _one_of(("fp8", "nvfp4")),
    "rank": int,
  },
  "ffpa": dict(_FFPA_HYBRID_KEYS),
  "ffpa_fp8": {
    **_FFPA_HYBRID_KEYS,
    "fp8_hadamard": _as_bool,
    "fp8_smooth_v": _as_bool,
  },
  "ffpa_fp4": {
    **_FFPA_HYBRID_KEYS,
    "fp4_hadamard": _as_bool,
    "fp4_pv_mm_type": _one_of(("fp4", "fp8")),
    "fp4_smooth_v": _as_bool,
  },
}
ATTN_PARAM_SPECS["ffpa_fp8_per_block"] = ATTN_PARAM_SPECS["ffpa_fp8"]

# `--attn-config 'ffpa,bits=<n>'` picks the ffpa precision family instead of spelling out
# `ffpa_fp8` / `ffpa_fp4`: 16 is the plain fp16/bf16 backend (the activation dtype decides which),
# 8 the fp8 family and 4 the nvfp4 family. The fp8 per_block preset is a quantization granularity,
# not a bit width, so it keeps its full name. Only the ffpa family has this shorthand; every other
# backend keeps `type=`.
FFPA_BITS_BACKENDS: Dict[str, str] = {
  "16": "ffpa",
  "8": "ffpa_fp8",
  "4": "ffpa_fp4",
}

# Attention backends selectable with `--attn-config type=<backend>`. Those with options are the
# keys of `ATTN_PARAM_SPECS`.
ATTN_BACKENDS = (
  "flash",
  "flash_varlen",
  "flashinfer",  # Explicit opt-in FlashInfer FA2 (B1 dense MHA, forward-only)
  "_flash_3",  # FlashAttention-3
  # Based on this fix: https://github.com/huggingface/diffusers/pull/12563
  "native",  # native pytorch attention: sdpa
  "_native_cudnn",
  # '_sdpa_cudnn' is only in cache-dit to support context parallelism
  # with attn masks, e.g., ZImage. It is not in diffusers yet.
  "_sdpa_cudnn",
  "sage",  # Need install sageattention: https://github.com/thu-ml/SageAttention
  "sage3",  # SageAttention-3 Blackwell FP4 backend
  "sol_attn",  # NVIDIA Sol-Attn sparse attention (BF16, head_dim=128)
  "deco",  # DeCo-Attention NVFP4 QK (FlashInfer >= 0.7.8, sm_120, BF16 head_dim=128)
  # ffpa-attn CUDA backends (fp16/fp8: sm_120 + sm_89; fp4: sm_120 only;
  # forward inference only; attn_mask supported without CP):
  # Need install ffpa-attn: https://github.com/vipshop/ffpa-attn
  "ffpa",  # CUTE_TMA fp16/bf16
  "ffpa_fp8",  # CUTE_TMA_FP8
  "ffpa_fp4",  # CUTE_TMA_FP4 NVFP4 (sm_120 only)
  "ffpa_fp8_per_block",  # CUTE_TMA_FP8 per-block quant (fastest, lowest precision)
  "_native_npu",  # native npu attention
  "_npu_fia",  # npu fused infer attention
  "_mindiesd_laser",  # MindIE-SD laser attention
)


def resolve_param_pairs(
  raw: Optional[Dict[str, str]],
  specs: Dict[str, Caster],
  flag: str,
) -> Dict[str, Any]:
  """Validate raw pairs against a spec table and coerce every value to its typed form.

  :param raw: Raw mapping from :func:`parse_param_pairs`.
  :param specs: Allowed keys and their casters.
  :param flag: Flag name used in error messages.
  :returns: The coerced mapping, empty when nothing was passed.
  """

  if not raw:
    return {}
  unknown = sorted(set(raw) - set(specs))
  if unknown:
    raise ValueError(f"Unknown {flag} keys {unknown}. Valid keys: {list(specs)}.")
  resolved: Dict[str, Any] = {}
  for key, text in raw.items():
    try:
      resolved[key] = specs[key](text)
    except (ValueError, argparse.ArgumentTypeError) as e:
      raise ValueError(f"Invalid {flag} '{key}={text}': {e}") from e
  return resolved


def _cast_ffpa_bits(text: str) -> str:
  """Map the ffpa `bits` shorthand onto the concrete attention backend.

  :param text: Raw `bits` value: ``16`` (fp16/bf16), ``8`` (fp8) or ``4`` (nvfp4).
  :returns: The backend name of that precision family.
  """

  value = text.strip().lower()
  if value not in FFPA_BITS_BACKENDS:
    raise ValueError(f"expects one of {list(FFPA_BITS_BACKENDS)} (16 = fp16/bf16, 8 = fp8, "
                     f"4 = fp4), got '{text}'.")
  return FFPA_BITS_BACKENDS[value]


def parse_attn_params(value: str) -> Dict[str, str]:
  """Parse the CLI `--attn-config "type=<backend>,k=v,k=v"`.

  The `type` key selects the attention backend, so it is required and validated here; a `bits` key
  may refine `type=ffpa` into a precision family, and the other keys are resolved against the
  resulting backend later in :func:`resolve_attn_params`.

  :param value: Raw argument value.
  :returns: The raw string mapping, including `type`.
  """

  example = "'type=ffpa,bits=8,fp8_hadamard=true'"
  raw = parse_param_pairs(value, "--attn-config", example, allow_empty=False, head_key="type")
  if "type" not in raw:
    raise argparse.ArgumentTypeError(f"--attn-config needs a 'type' key, e.g. {example}.")
  if raw["type"].lower() not in ATTN_BACKENDS:
    raise argparse.ArgumentTypeError(f"Invalid --attn-config 'type={raw['type']}'. Expected one of "
                                     f"{list(ATTN_BACKENDS)}.")
  return raw


def resolve_attn_params(raw: Optional[Dict[str, str]]) -> Tuple[Optional[str], Dict[str, Any]]:
  """Split `--attn-config` into the attention backend and the options of that backend.

  The ffpa `bits` shorthand selects the precision family, so it is applied before the early
  return: ``'ffpa,bits=8'`` must resolve to ``ffpa_fp8`` even when no other key is given. The raw
  mapping is never mutated, which keeps `maybe_postprocess_args` idempotent.

  :param raw: Raw mapping from the CLI, including the `type` selector; None when the flag was
    not passed.
  :returns: `(backend or None, coerced options)`.
  """

  if not raw:
    return None, {}
  backend = raw["type"].lower()
  options = {key: text for key, text in raw.items() if key not in ("type", "bits")}
  if "bits" in raw:
    if backend == "ffpa_fp8_per_block":
      raise ValueError("--attn-config 'bits' has no per_block shorthand; use "
                       "'type=ffpa_fp8_per_block' for the fp8 per-block preset, or "
                       "'type=ffpa,bits=8' for the regular fp8 family.")
    if backend != "ffpa":
      raise ValueError(f"--attn-config 'bits' is a ffpa-family shorthand; use 'type={backend}' "
                       f"alone, or 'type=ffpa,bits=<16|8|4>' to pick an ffpa precision family.")
    try:
      backend = _cast_ffpa_bits(raw["bits"])
    except ValueError as error:
      raise ValueError(f"Invalid --attn-config 'bits={raw['bits']}': {error}") from error
  if not options:
    return backend, {}
  specs = ATTN_PARAM_SPECS.get(backend)
  if specs is None:
    raise ValueError(f"The '{backend}' attention backend takes no --attn-config options; backends "
                     f"with options: {list(ATTN_PARAM_SPECS)}.")
  return backend, resolve_param_pairs(options, specs, "--attn-config")


def _degree(text: str) -> int:

  def _cast(value: str) -> int:
    return int(value)

  value = _cast(text.strip())
  if value < 1:
    raise ValueError(f"expects an integer >= 1, got '{text}'.")
  return value


def _cfg_degree(text: str) -> int:
  value = int(text.strip())
  if value not in (1, 2):
    raise ValueError(f"expects 1 or 2, got '{text}'.")
  return value


def _non_negative_count(text: str) -> int:
  value = int(text.strip())
  if value < 0:
    raise ValueError(f"expects an integer >= 0, got '{text}'.")
  return value


# `--parallel-config` keys. `ulysses` / `ring` / `tp` are the parallelism degrees; their product
# must equal the world size. `cfg` is the orthogonal classifier-free-guidance degree (1 or 2);
# it multiplies the world size too but is not one of `PARALLEL_AXES`, so it never changes
# `parallel_type` or the `parallel_degrees` shape. The other keys select parallel components
# and Ulysses / Ring options.
PARALLEL_PARAM_SPECS: Dict[str, Caster] = {
  "ulysses": _degree,
  "ring": _degree,
  "tp": _degree,
  "cfg": _cfg_degree,
  "vae": _as_bool,
  "text": _as_bool,
  "controlnet": _as_bool,
  "local_weight_shards": _as_bool,
  "tp_overlap": _as_bool,
  "tp_sequence_parallel": _as_bool,
  "ulysses_anything": _as_bool,
  "ulysses_async": _as_bool,
  "ulysses_head_chunk": _as_bool,
  "ulysses_head_chunk_groups": _non_negative_count,
  "ring_rotate_method": _one_of(("allgather", "p2p")),
  "ring_convert_to_fp32": _as_bool,
}
PARALLEL_PARAM_ALIASES = {
  "uaa": "ulysses_anything",
  "uaqkv": "ulysses_async",
  "rotate": "ring_rotate_method",
  "cfg_size": "cfg",
}
PARALLEL_AXES = ("ulysses", "ring", "tp")
# Name of the hybrid parallelism types, by the axes they combine.
_PARALLEL_TYPE_NAMES = {
  ("ulysses", ): "ulysses",
  ("ring", ): "ring",
  ("tp", ): "tp",
  ("ulysses", "ring"): "usp",
  ("ulysses", "tp"): "ulysses_tp",
  ("ring", "tp"): "ring_tp",
  ("ulysses", "ring", "tp"): "usp_tp",
}


def resolve_parallel_params(raw: Optional[Dict[str, str]]) -> Tuple[str, Tuple[int, ...], Dict]:
  """Resolve `--parallel-config` into the parallelism type, its degrees and its options.

  :param raw: Raw mapping from the CLI; None when the flag was not passed.
  :returns:`(parallelism type or None, active axes, coerced fields)`. An axis is active when its
    degree is greater than one, or when it is the only degree given (a single GPU still runs e.g.
    `ulysses=1` through the Ulysses path). Degrees default to one.
  """

  if not raw:
    return None, (), {}
  canonical: Dict[str, str] = {}
  for key, text in raw.items():
    key = PARALLEL_PARAM_ALIASES.get(key, key)
    if key in canonical:
      raise ValueError(f"--parallel-config key '{key}' is given twice.")
    canonical[key] = text
  fields = resolve_param_pairs(canonical, PARALLEL_PARAM_SPECS, "--parallel-config")
  active = tuple(axis for axis in PARALLEL_AXES if fields.get(axis, 1) > 1)
  if not active:
    given = tuple(axis for axis in PARALLEL_AXES if axis in fields)
    active = given if len(given) == 1 else ()
  return _PARALLEL_TYPE_NAMES.get(active), active, fields


def _cast_feature_shape(text: str) -> list:
  return [int(value) for value in text.replace("x", " ").replace("*", " ").split()]


# `--cache-config` keys: the DBCache knobs plus the SeaCache / SoftCache extras. The `type` key
# selects the cache: DBCache (default), SeaCache (DBCache + SEA probe) or SoftCache (SeaCache +
# jump-step reuse).
CACHE_PARAM_SPECS: Dict[str, Caster] = {
  "fn": int,
  "fn_compute_blocks": int,
  "bn": int,
  "bn_compute_blocks": int,
  "rdt": float,
  "residual_diff_threshold": float,
  "ws": int,
  "max_warmup_steps": int,
  "wi": int,
  "warmup_interval": int,
  "mc": int,
  "max_cached_steps": int,
  "mcc": int,
  "max_continuous_cached_steps": int,
  "scm": normalize_mask_policy,
  "mask_policy": normalize_mask_policy,
  "steps_mask": _as_bool,
  "seacache": _as_bool,
  "seacache_mode": _one_of(("flow", "vp")),
  "seacache_feature_shape": _cast_feature_shape,
  "seacache_power_exp": float,
  "softcache": _as_bool,
  "softcache_tau": float,
  "softcache_jf_max": float,
  # Cache implementation: v1/stacks collapse each stack; v2/block dispatch individual blocks.
  "mode": _one_of(("v1", "stacks", "v2", "block"), _snake),
  # Probe the transformer and infer the forward pattern instead of using a registered adapter.
  "auto": _as_bool,
  # Probe with real tensors instead of fake ones, for forwards that read tensor values.
  "probe_fake": _as_bool,
  # Which discovered stacks to cache: only the longest one, or every stack above the size guard.
  "stacks_policy": _one_of(("longest", "all")),
  # Automatic selection skips short stacks in a multi-stack transformer (0 disables the guard).
  "min_stack_blocks": _non_negative_count,
  # Plus-separated dotted stack names, e.g. exclude_blocks_names=mode_blocks.image+txt_mode_blocks.
  "include_blocks_names": _plus_names,
  "exclude_blocks_names": _plus_names,
}
# Short aliases of the DBCache knob names; every key is lowercase because `parse_param_pairs`
# lowercases the raw keys.
CACHE_PARAM_ALIASES = {
  "fn": "Fn_compute_blocks",
  "fn_compute_blocks": "Fn_compute_blocks",
  "bn": "Bn_compute_blocks",
  "bn_compute_blocks": "Bn_compute_blocks",
  "rdt": "residual_diff_threshold",
  "ws": "max_warmup_steps",
  "wi": "warmup_interval",
  "mc": "max_cached_steps",
  "mcc": "max_continuous_cached_steps",
  "scm": "mask_policy",
}
CACHE_TYPES = ("dbcache", "seacache", "softcache")


def parse_cache_params(value: str) -> Dict[str, str]:
  """Parse the CLI `--cache-config "type=DBCache,k=v,k=v"`.

  The `type` key selects the cache and is validated here; the other keys are coerced later in
  :func:`resolve_cache_params`.

  :param value: Raw argument value.
  :returns: The raw string mapping, including `type`.
  """

  example = "'rdt=0.12,Fn=1,scm=fast'"
  raw = parse_param_pairs(value, "--cache-config", example, allow_empty=False, head_key="type")
  if "type" in raw and raw["type"].lower() not in CACHE_TYPES:
    raise argparse.ArgumentTypeError(f"Invalid --cache-config 'type={raw['type']}'. Expected one "
                                     f"of {[name for name in CACHE_TYPES]}.")
  return raw


def resolve_cache_params(raw: Optional[Dict[str, str]]) -> Tuple[Optional[str], Dict[str, Any]]:
  """Resolve `--cache-config` into the cache type and its coerced options.

  :param raw: Raw mapping from the CLI, including the optional `type` selector.
  :returns: `(cache type or None, coerced options)`; option keys are the canonical names
    (`Fn_compute_blocks`, `residual_diff_threshold`, ...).
  """

  if not raw:
    return None, {}
  cache_type = raw.get("type", "DBCache").lower()
  options = {key: text for key, text in raw.items() if key != "type"}
  fields: Dict[str, Any] = {}
  for raw_key, text in options.items():
    key = raw_key.strip().lower()
    if key not in CACHE_PARAM_SPECS:
      raise ValueError(f"Unknown --cache-config key '{raw_key}'. Expected one of "
                       f"{sorted(CACHE_PARAM_SPECS)}.")
    canonical = CACHE_PARAM_ALIASES.get(key, key)
    if canonical in fields:
      raise ValueError(f"--cache-config key '{canonical}' is given twice.")
    try:
      fields[canonical] = CACHE_PARAM_SPECS[key](text)
    except (ValueError, argparse.ArgumentTypeError) as error:
      raise ValueError(f"Invalid --cache-config '{raw_key}={text}': {error}") from error
  return cache_type, fields


QUANT_TYPE_ALIASES = {
  "float8": "float8_per_row",
  "fp8": "float8_per_row",
  "float8_wo": "float8_weight_only",
  "nvfp4_wo": "nvfp4_weight_only",
  "int8_wo": "int8_weight_only",
  "int4_wo": "int4_weight_only",
}

# Bare backend tokens accepted inside `--quantize-config`, e.g. `float8,cache_dit`.
_QUANT_BACKEND_TOKENS = {
  "torchao": "torchao",
  "ao": "torchao",
  "cache_dit": "cache_dit",
  "cachedit": "cache_dit",
  "mindiesd": "mindiesd",
  "mindie_sd": "mindiesd",
}
# `SVDQ,rank=N` expands to an SVDQ DQ type; NVFP4 needs the sm120 native kernels.
_SVDQ_TOKENS = ("svdq", "svdq_dq")
_SVDQ_RANKS = (32, 64, 128, 256)


def _native_nvfp4_available() -> bool:
  """Whether the current GPU is an sm120 device with native NVFP4 kernels.

  The FP4 kernels are compiled for ``sm_120a`` only, so a different Blackwell
  generation still resolves to INT4.

  :returns: True on capability (12, 0).
  """
  try:
    import torch
  except ImportError:
    return False
  if not torch.cuda.is_available():
    return False
  return torch.cuda.get_device_capability(torch.cuda.current_device()) == (12, 0)


def normalize_quantize_params(raw: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
  """Normalize component names and weight-only aliases in quantization options.

  :param raw: Raw quantization options from CLI or YAML.
  :returns: A copy using canonical component and quantization type names.
  """
  if raw is None:
    return None
  normalized: Dict[str, str] = {}
  for key, value in raw.items():
    canonical_key = "text_encoder" if key == "text" else key
    if canonical_key in normalized:
      raise ValueError("--quantize-config component 'text_encoder' is given twice.")
    normalized[canonical_key] = value
  for key in ("quant_type", "text_encoder"):
    value = normalized.get(key)
    if isinstance(value, str):
      normalized[key] = QUANT_TYPE_ALIASES.get(value.strip().lower().replace("-", "_"), value)
  return normalized


def parse_quantize_params(value: str) -> Optional[Dict[str, str]]:
  """Parse quantization syntax with aliases, one bare transformer type and `text:<type>`.

  Convenience aliases: `float8`/`fp8` expand to `float8_per_row`; a bare `torchao` or
  `cache_dit` token selects the backend; `SVDQ,rank=N` expands to an SVDQ DQ type
  (`svdq_nvfp4_rN_dq` on sm120 (12.0), `svdq_int4_rN_dq` otherwise); and `text:float8_wo`
  selects FP8 weight-only for the text encoder.

  :param value: Raw `--quantize-config` value.
  :returns: Canonical raw quantization options.
  """
  items = [item.strip() for item in value.split(",")]
  rest: list[str] = []
  backend: Optional[str] = None
  rank: Optional[str] = None
  svdq = False

  def set_backend(candidate: str) -> None:
    nonlocal backend
    normalized = candidate.strip().lower().replace("-", "_")
    canonical = _QUANT_BACKEND_TOKENS.get(normalized, candidate.strip())
    if backend is not None and backend != canonical:
      raise argparse.ArgumentTypeError("--quantize-config backend is given twice with "
                                       f"different values: {backend!r} and {candidate!r}.")
    backend = canonical

  for item in items:
    if not item:
      continue
    if "=" in item:
      key, _, raw_value = item.partition("=")
      key = key.strip().lower().replace("-", "_")
      if key == "rank":
        rank = raw_value.strip()
        continue
      if key == "backend":
        set_backend(raw_value.strip())
        continue
      rest.append(item)
      continue
    token = item.lower().replace("-", "_")
    if token in _QUANT_BACKEND_TOKENS:
      set_backend(_QUANT_BACKEND_TOKENS[token])
      continue
    if token in _SVDQ_TOKENS:
      svdq = True
      continue
    rest.append(item)

  if rank is not None and not svdq:
    raise argparse.ArgumentTypeError("--quantize-config 'rank' is only valid with the SVDQ "
                                     "alias, e.g. 'SVDQ,rank=32'.")
  if svdq:
    if any("=" not in item and ":" not in item for item in rest):
      raise argparse.ArgumentTypeError(
        "The SVDQ alias selects the transformer type; do not combine it with another bare "
        "quantization type.")
    if any(item.partition("=")[0].strip().lower() == "quant_type" for item in rest):
      raise argparse.ArgumentTypeError("The SVDQ alias selects the transformer type; do not "
                                       "combine it with quant_type.")
    rank = rank or "32"
    if not rank.isdigit() or int(rank) not in _SVDQ_RANKS:
      raise argparse.ArgumentTypeError(f"SVDQ rank must be one of {list(_SVDQ_RANKS)}, "
                                       f"got {rank!r}.")
    rank = str(int(rank))
    if backend is not None and backend.lower() not in ("auto", "cache_dit"):
      raise argparse.ArgumentTypeError("SVDQ quantization runs on backend='cache_dit' only; "
                                       f"got backend={backend!r}.")
    precision = "nvfp4" if _native_nvfp4_available() else "int4"
    rest.insert(0, f"quant_type=svdq_{precision}_r{rank}_dq")
  if backend is not None:
    rest.insert(0, f"backend={backend}")

  bare_types = [
    index for index, item in enumerate(rest) if item and "=" not in item and ":" not in item
  ]
  if bare_types and bare_types[0] != 0:
    rest.insert(0, rest.pop(bare_types[0]))
  for index, item in enumerate(rest):
    if not item or "=" in item or ":" not in item:
      continue
    component, quant_type = item.split(":", 1)
    component = component.strip().lower().replace("-", "_")
    if component not in ("text", "text_encoder"):
      raise argparse.ArgumentTypeError(f"Unknown quantization component '{component}' in '{item}'. "
                                       "Only text is supported; VAE quantization is not available.")
    if index == 0:
      raise argparse.ArgumentTypeError("The first bare quantization entry always selects the "
                                       "transformer type; put text:<type> after it.")
    rest[index] = f"text_encoder={quant_type.strip()}"
  raw = parse_param_pairs(
    ",".join(rest),
    "--quantize-config",
    "'float8_per_row,text:float8_wo'",
    allow_empty=False,
    head_key="quant_type",
  )
  return normalize_quantize_params(raw)


COMPILE_COMPONENTS = ("transformer", "text", "text_encoder", "vae", "controlnet")
COMPILE_PARAM_SPECS: Dict[str, Caster] = {
  "repeated_blocks": _as_bool,
  "dynamic": _optional(_as_bool),
  "cuda_graph": _as_bool,
  "full_graph": _as_bool,
  "max_autotune": _as_bool,
}


def parse_compile_params(value: str) -> Dict[str, Any]:
  """Parse component names followed by compile options.

  :param value: Raw `--compile-config` value, for example `transformer,vae,full_graph=false`.
  :returns: Raw options plus a `components` list. Omitted components default to transformer.
  """
  components: list[str] = []
  options: list[str] = []
  for item in value.split(","):
    item = item.strip()
    if not item:
      continue
    if "=" not in item:
      component = item.lower().replace("-", "_")
      if component not in COMPILE_COMPONENTS:
        raise argparse.ArgumentTypeError(f"Unknown --compile-config component '{item}'. Expected "
                                         f"one of {list(COMPILE_COMPONENTS)}.")
      if component not in components:
        components.append(component)
    else:
      options.append(item)
  raw = parse_param_pairs(
    ",".join(options),
    "--compile-config",
    "'transformer,vae,full_graph=false'",
  ) or {}
  raw["components"] = components or ["transformer"]
  return raw


def resolve_compile_params(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
  """Resolve compile components and typed options from CLI or YAML.

  :param raw: Raw compile mapping.
  :returns: Canonical mapping with `components` and typed compile options.
  """
  if not raw:
    return {}
  components = raw.get("components", ["transformer"])
  if isinstance(components, str):
    components = [item.strip() for item in components.split("+") if item.strip()]
  canonical_components: list[str] = []
  for component in components:
    component = str(component).strip().lower().replace("-", "_")
    if component not in COMPILE_COMPONENTS:
      raise ValueError(f"Unknown --compile-config component '{component}'. Expected one of "
                       f"{list(COMPILE_COMPONENTS)}.")
    if component not in canonical_components:
      canonical_components.append(component)
  options = {key: value for key, value in raw.items() if key != "components"}
  resolved = resolve_param_pairs(options, COMPILE_PARAM_SPECS, "--compile-config")
  resolved["components"] = canonical_components or ["transformer"]
  return resolved


OFFLOAD_MODE_ALIASES = {
  "layerwise": "layerwise",
  "svdq": "svdq",
  "cpu_offload": "cpu_offload",
  "sequential_cpu_offload": "sequential_cpu_offload",
  "adaln_host": "adaln_host",
  "adaln_host_residency": "adaln_host",
  "adaln_online": "adaln_online",
  "device_map": "device_map",
  "device_map_balance": "device_map",
}
OFFLOAD_PARAM_SPECS: Dict[str, Caster] = {
  "text": _as_bool,
  "async_transfer": _as_bool,
  "transfer_buckets": int,
  "prefetch_limit": _as_bool,
  "max_copy_streams": _optional(int),
  "max_inflight_prefetch_bytes": _optional(_parse_byte_size_arg),
  "persistent_buckets": int,
  "persistent_bins": int,
  "text_async_transfer": _optional(_as_bool),
  "text_transfer_buckets": _optional(int),
  "text_prefetch_limit": _optional(_as_bool),
  "text_max_copy_streams": _optional(int),
  "text_max_inflight_prefetch_bytes": _optional(_parse_byte_size_arg),
  "text_persistent_buckets": _optional(int),
  "text_persistent_bins": _optional(int),
  "offload_quantized_layers_to_cpu": _as_bool,
  "defer_move_to_execution_device": _as_bool,
}
OFFLOAD_SHARED_KEYS = frozenset({
  "text",
  "async_transfer",
  "transfer_buckets",
  "prefetch_limit",
  "max_copy_streams",
  "max_inflight_prefetch_bytes",
  "persistent_buckets",
  "persistent_bins",
  "text_async_transfer",
  "text_transfer_buckets",
  "text_prefetch_limit",
  "text_max_copy_streams",
  "text_max_inflight_prefetch_bytes",
  "text_persistent_buckets",
  "text_persistent_bins",
})
SVDQ_OFFLOAD_ONLY_KEYS = frozenset({
  "offload_quantized_layers_to_cpu",
  "defer_move_to_execution_device",
})


def parse_offload_params(value: str) -> Dict[str, str]:
  """Parse `--offload-config 'layerwise,async_transfer=true'`.

  :param value: Raw offload value.
  :returns: Raw options with a required `type` mode.
  """
  raw = parse_param_pairs(
    value,
    "--offload-config",
    "'layerwise,text=true,async_transfer=true,transfer_buckets=4'",
    allow_empty=False,
    head_key="type",
  )
  if "type" not in raw:
    raise argparse.ArgumentTypeError("--offload-config needs a mode, e.g. 'layerwise' or "
                                     "'cpu_offload'.")
  return raw


def resolve_offload_params(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
  """Resolve the offload mode and mode-specific typed options.

  :param raw: Raw offload mapping from CLI or YAML.
  :returns: Canonical mapping with `type` and validated options.
  """
  if not raw:
    return {}
  mode_text = raw.get("type")
  if mode_text is None:
    raise ValueError("--offload-config needs a type, e.g. 'layerwise' or 'cpu_offload'.")
  mode_key = str(mode_text).strip().lower().replace("-", "_")
  if mode_key not in OFFLOAD_MODE_ALIASES:
    raise ValueError(f"Unknown --offload-config type '{mode_text}'. Expected one of "
                     f"{sorted(set(OFFLOAD_MODE_ALIASES))}.")
  mode = OFFLOAD_MODE_ALIASES[mode_key]
  options = {key: value for key, value in raw.items() if key != "type"}
  resolved = resolve_param_pairs(options, OFFLOAD_PARAM_SPECS, "--offload-config")
  selected = set(resolved)
  if mode in ("layerwise", "adaln_host", "adaln_online"):
    invalid = selected & SVDQ_OFFLOAD_ONLY_KEYS
  elif mode == "svdq":
    invalid = selected - OFFLOAD_SHARED_KEYS - SVDQ_OFFLOAD_ONLY_KEYS
    if "text" in selected:
      invalid = {"text"}
  else:
    invalid = selected
  if invalid:
    raise ValueError(f"--offload-config type={mode} does not accept keys {sorted(invalid)}.")
  resolved["type"] = mode
  return resolved


EXTRA_PARAM_SPECS: Dict[str, Caster] = {
  "vae_tiling": _as_bool,
  "vae_slicing": _as_bool,
}

SAMPLING_PARAM_SPECS: Dict[str, Caster] = {
  "height": int,
  "width": int,
  "input_height": int,
  "input_width": int,
  "num_inference_steps": int,
  "num_frames": int,
  "seed": int,
  "saved_fps": int,
  "negative_prompt": str,
  "skip_negative_prompt": _as_bool,
  "generator_device": str,
}
SAMPLING_PARAM_ALIASES = {
  "h": "height",
  "w": "width",
  "steps": "num_inference_steps",
  "frames": "num_frames",
  "fps": "saved_fps",
}


def resolve_sampling_params(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
  """Resolve shared sampling fields and pipeline-specific extra kwargs.

  :param raw: Raw sampling mapping from CLI or YAML.
  :returns: Canonical `values` and `extra_input_kwargs` mappings.
  """
  if not raw:
    return {"values": {}, "extra_input_kwargs": {}}
  canonical: Dict[str, Any] = {}
  for key, value in raw.items():
    normalized_key = key.strip().lower().replace("-", "_")
    normalized_key = SAMPLING_PARAM_ALIASES.get(normalized_key, normalized_key)
    if normalized_key in canonical:
      raise ValueError(f"--sampling-config key '{normalized_key}' is given twice.")
    canonical[normalized_key] = value
  values_raw = {key: value for key, value in canonical.items() if key in SAMPLING_PARAM_SPECS}
  values = resolve_param_pairs(values_raw, SAMPLING_PARAM_SPECS, "--sampling-config")
  extras: Dict[str, Any] = {}
  for key, value in canonical.items():
    if key in SAMPLING_PARAM_SPECS:
      continue
    if isinstance(value, str):
      low = value.strip().lower()
      if low in _TRUE_WORDS:
        value = True
      elif low in _FALSE_WORDS:
        value = False
      elif low in ("none", "null"):
        value = None
      else:
        try:
          value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
          pass
    extras[key] = value
  return {"values": values, "extra_input_kwargs": extras}


def _optional_calibrator_float(text: str) -> Optional[float]:
  if text.strip().lower() in ("auto", "none"):
    return None
  return float(text)


CALIBRATOR_PARAM_SPECS: Dict[str, Dict[str, Tuple[str, Any]]] = {
  "taylorseer": {
    "order": ("taylorseer_order", int),
  },
  "dmd": {
    "history": ("dmd_history", int),
    "rank": ("dmd_rank", int),
    "ridge": ("dmd_ridge", float),
    "svd_precision": ("dmd_svd_precision", str),
  },
  "foca": {},
  "svd": {
    "tau": ("svd_tau", float),
    "beta": ("svd_beta", float),
    "max_rank": ("svd_max_rank", int),
    "predictor": ("svd_predictor", str),
    "order": ("svd_order", int),
  },
  "hicache": {
    "order": ("hicache_order", int),
    "sigma": ("hicache_sigma", float),
  },
  "brace": {
    "capacity": ("brace_capacity", int),
    "gamma": ("brace_gamma", float),
  },
  "bezicast": {
    "history": ("bezicast_history", int),
    "control_points": ("bezicast_control_points", int),
    "ridge": ("bezicast_ridge", float),
    "guardrail": ("bezicast_guardrail", bool),
    "u_max": ("bezicast_u_max", float),
    "beta_max": ("bezicast_beta_max", float),
    "rho": ("bezicast_rho", _optional_calibrator_float),
    "gamma": ("bezicast_gamma", float),
  },
  "residual_motion": {
    "beta": ("residual_motion_beta", float),
  },
}
COMMON_CALIBRATOR_PARAM_SPECS: Dict[str, Tuple[str, Any]] = {
  "calibrator_cache_type": ("calibrator_cache_type", str),
  "cache_type": ("calibrator_cache_type", str),
  "encoder": ("enable_encoder_calibrator", bool),
  "enable_encoder_calibrator": ("enable_encoder_calibrator", bool),
}
CALIBRATOR_PARAM_CHOICES = {
  "calibrator_cache_type": ("residual", "hidden_states"),
  "dmd_svd_precision": ("low", "medium", "high"),
  "svd_predictor": ("ema", "taylor"),
  "brace_capacity": (1, 2, 3),
  "bezicast_history": (2, 3, 4, 5, 6),
}


def _coerce_calibrator_param(field: str, caster: Any, text: str) -> Any:
  if caster is bool:
    low = text.strip().lower()
    if low in _TRUE_WORDS:
      return True
    if low in _FALSE_WORDS:
      return False
    raise ValueError(f"'{field}' expects a boolean, got '{text}'.")
  value = caster(text)
  choices = CALIBRATOR_PARAM_CHOICES.get(field)
  if choices is not None and value not in choices:
    raise ValueError(f"'{field}' expects one of {list(choices)}, got '{value}'.")
  return value


def resolve_calibrator_params(calibrator_type: str, raw: Optional[Dict[str,
                                                                       str]]) -> Dict[str, Any]:
  """Resolve calibrator-specific options without importing the CLI examples.

  :param calibrator_type: Canonical calibrator name.
  :param raw: Raw options excluding the `type` selector.
  :returns: Calibrator config field values.
  """
  if not raw:
    return {}
  spec = dict(CALIBRATOR_PARAM_SPECS.get(calibrator_type, {}))
  spec.update(COMMON_CALIBRATOR_PARAM_SPECS)
  valid_keys = sorted(key for key in spec if key != "cache_type")
  resolved: Dict[str, Any] = {}
  for key, text in raw.items():
    if key not in spec:
      raise ValueError(f"Unknown --calibrator-config key '{key}' for calibrator "
                       f"'{calibrator_type}'. Valid keys: {valid_keys}.")
    field, caster = spec[key]
    resolved[field] = _coerce_calibrator_param(field, caster, text)
  return resolved


def normalize_calibrator_params(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
  """Resolve a raw calibrator mapping including its `type` selector.

  :param raw: Raw calibrator mapping from CLI or YAML.
  :returns: Canonical type and calibrator config fields.
  """
  if not raw:
    return {}
  if "type" not in raw:
    raise ValueError("--calibrator-config needs a 'type' key.")
  calibrator_type = normalize_calibrator_type(str(raw["type"]))
  if calibrator_type not in CALIBRATOR_PARAM_SPECS:
    raise ValueError(f"Unknown calibrator '{raw['type']}'. Expected one of "
                     f"{sorted(CALIBRATOR_PARAM_SPECS)}.")
  options = {key: value for key, value in raw.items() if key != "type"}
  return {
    "type": calibrator_type,
    "params": dict(options),
    "fields": resolve_calibrator_params(calibrator_type, options),
  }
