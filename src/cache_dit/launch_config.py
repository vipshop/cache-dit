"""Load and apply the canonical generate/serve launch configuration."""

from __future__ import annotations

import copy
import dataclasses
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from .caching import (
  BeziCastCalibratorConfig,
  BRACECalibratorConfig,
  DBCacheConfig,
  DMDCalibratorConfig,
  FoCaCalibratorConfig,
  HiCacheCalibratorConfig,
  ResidualMotionCalibratorConfig,
  SVDCalibratorConfig,
  TaylorSeerCalibratorConfig,
  steps_mask,
)
from .config_specs import (
  EXTRA_PARAM_SPECS,
  QUANTIZE_PARAM_SPECS,
  SVDQ_PARAM_SPECS,
  SAMPLING_PARAM_ALIASES,
  SAMPLING_PARAM_SPECS,
  normalize_calibrator_params,
  normalize_quantize_params,
  resolve_attn_params,
  resolve_cache_params,
  resolve_compile_params,
  resolve_offload_params,
  resolve_parallel_params,
  resolve_param_pairs,
  resolve_sampling_params,
)
from .distributed import ParallelismBackend, ParallelismConfig
from .distributed.config import validate_tp_compatibility
from .quantization import QuantizeConfig
from .quantization.config import DEFAULT_EXCLUDE_LAYERS, _resolve_svdq_kwargs

_LAUNCH_SECTIONS = (
  "parallel",
  "quant_communicate",
  "cache",
  "calibrator",
  "quantize",
  "svdq",
  "attn",
  "compile",
  "sampling",
  "offload",
  "extra",
)
_LEGACY_SECTION_HINTS = {
  "cache_config": "cache",
  "parallelism_config": "parallel",
  "quantize_config": "quantize",
  "attention_backend": "attn",
}
_CALIBRATOR_CLASSES = {
  "taylorseer": TaylorSeerCalibratorConfig,
  "dmd": DMDCalibratorConfig,
  "foca": FoCaCalibratorConfig,
  "svd": SVDCalibratorConfig,
  "hicache": HiCacheCalibratorConfig,
  "brace": BRACECalibratorConfig,
  "bezicast": BeziCastCalibratorConfig,
  "residual_motion": ResidualMotionCalibratorConfig,
}


def _text(value: Any) -> str:
  if isinstance(value, bool):
    return "true" if value else "false"
  if value is None:
    return "none"
  if isinstance(value, (list, tuple)):
    return "+".join(str(item) for item in value)
  return str(value)


def _raw_mapping(values: Mapping[str, Any]) -> dict[str, str]:
  return {key: _text(value) for key, value in values.items()}


def _quantize_raw_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
  """Serialize quantize options, preserving dict values across ``apply_to_args`` round-trips."""
  raw: dict[str, Any] = {}
  for key, value in values.items():
    if key in ("precision_plan", "observer", "auto_precision", "fp4_kwargs") and isinstance(
        value, Mapping):
      raw[key] = dict(value)
    else:
      raw[key] = _text(value)
  return raw


def _raw_sampling(values: Mapping[str, Any], extras: Mapping[str, Any]) -> dict[str, Any]:
  raw: dict[str, Any] = {}
  for key, value in values.items():
    raw[key] = _text(value)
  raw.update(copy.deepcopy(dict(extras)))
  return raw


def _normalize_exclude_layers(extra: Optional[list[str]]) -> Optional[list[str]]:
  """Normalize a CLI/YAML ``exclude_layers`` value for ``QuantizeConfig``.

  ``None`` (unset) stays ``None`` so ``QuantizeConfig`` applies its built-in default table. An
  explicit empty list stays empty, which removes every user-level exclusion. A non-empty list keeps
  the additive CLI/YAML semantics: the default table followed by the extra patterns in their
  original order, without duplicates.

  :param extra: Raw ``exclude_layers`` value: ``None``, an empty list, or a list of patterns.
  :returns: The normalized patterns, or ``None`` when the value is unset.
  """
  if extra is None:
    return None
  if not extra:
    return []
  merged = list(DEFAULT_EXCLUDE_LAYERS)
  merged.extend(name for name in extra if name not in merged)
  return merged


def _replay_plan_exclude_layers(auto_precision: Any) -> Optional[list[str]]:
  """Read the exact exclude patterns recorded by a replay plan, when available.

  Only an enabled ``policy="replay"`` planner contributes (an omitted policy resolves to
  ``replay`` when ``plan_path`` is present). A plan without a report, or a report without an
  ``exclude_layers`` key, records nothing and leaves the value unset. A plan file that cannot be
  read at config-build time (``OSError``) also leaves the value unset so replay execution reports
  the load error where it always did; malformed JSON or an invalid plan schema still fails here.

  :param auto_precision: Resolved ``auto_precision`` mapping, or ``None``.
  :returns: The exact recorded exclude list, or ``None`` when nothing is inherited.
  """
  if not isinstance(auto_precision, Mapping) or auto_precision.get("enabled") is False:
    return None
  policy = auto_precision.get("policy")
  if policy is None:
    policy = "replay" if auto_precision.get("plan_path") else None
  if not isinstance(policy, str) or policy.strip().lower() != "replay":
    return None
  plan_path = auto_precision.get("plan_path")
  if not isinstance(plan_path, str) or not plan_path.strip():
    return None
  from .quantization.auto_precision_plan import load_auto_precision_plan

  try:
    plan = load_auto_precision_plan(plan_path)
  except OSError:
    return None
  report = plan.get("report")
  if not isinstance(report, Mapping) or "exclude_layers" not in report:
    return None
  recorded = report.get("exclude_layers")
  if recorded is None:
    return []
  if not isinstance(recorded, list) or any(not isinstance(item, str) for item in recorded):
    return None
  return list(recorded)


def _yaml_mapping(value: Any, section: str) -> dict[str, Any]:
  if value is None:
    return {}
  if not isinstance(value, Mapping):
    raise TypeError(f"Launch section '{section}' must be a mapping, got {type(value).__name__}.")
  return dict(value)


def _resolve_plan_path_against_dir(value: Any, base_dir: Optional[Path]) -> Any:
  """Resolve a relative ``plan_path`` against the launch YAML directory.

  A path that already resolves from the current working directory keeps its original text, as do
  absolute paths and in-memory mappings. Only a relative path that is missing from the working
  directory but exists next to the launch file is rewritten to the absolute path beside that file.

  :param value: Parsed ``plan_path`` value from the launch config.
  :param base_dir: Directory holding the launch file, or ``None`` for an in-memory mapping.
  :returns: The path to use, unchanged unless the sibling-directory fallback applies.
  """
  if base_dir is None or not isinstance(value, str) or not value.strip():
    return value
  candidate = Path(value).expanduser()
  if candidate.is_absolute() or candidate.is_file():
    return value
  sibling = base_dir / candidate
  if sibling.is_file():
    return str(sibling.resolve())
  return value


@dataclasses.dataclass
class LaunchConfig:
  """Validated launch settings shared by the public API and both CLIs.

  All fields retain their complete canonical sections. `cache_kwargs()` only builds the core
  objects accepted by `enable_cache`; it does not apply component compile, sampling, generic
  offload, VAE extras, or independent text-encoder quantization.
  """

  parallel: dict[str, Any] = dataclasses.field(default_factory=dict)
  quant_communicate: dict[str, Any] = dataclasses.field(default_factory=dict)
  cache: dict[str, Any] = dataclasses.field(default_factory=dict)
  calibrator: dict[str, Any] = dataclasses.field(default_factory=dict)
  quantize: dict[str, Any] = dataclasses.field(default_factory=dict)
  svdq: dict[str, Any] = dataclasses.field(default_factory=dict)
  attn: dict[str, Any] = dataclasses.field(default_factory=dict)
  compile: dict[str, Any] = dataclasses.field(default_factory=dict)
  sampling: dict[str, Any] = dataclasses.field(default_factory=lambda: {
    "values": {},
    "extra_input_kwargs": {},
  })
  offload: dict[str, Any] = dataclasses.field(default_factory=dict)
  extra: dict[str, Any] = dataclasses.field(default_factory=dict)

  def _parallelism_config(self) -> Optional[ParallelismConfig]:
    if not self.parallel:
      return None
    active = tuple(axis for axis in ("ulysses", "ring", "tp") if self.parallel.get(axis, 1) > 1)
    if not active:
      given = tuple(axis for axis in ("ulysses", "ring", "tp") if axis in self.parallel)
      active = given if len(given) == 1 else ()
    sizes = tuple(
      self.parallel.get(axis, 1) if axis in active else None for axis in ("ulysses", "ring", "tp"))
    extra_modules = []
    if self.parallel.get("text"):
      extra_modules.append("text_encoder")
    if self.parallel.get("vae"):
      extra_modules.append("vae")
    if self.parallel.get("controlnet"):
      extra_modules.append("controlnet")
    return ParallelismConfig(
      ulysses_size=sizes[0],
      ring_size=sizes[1],
      tp_size=sizes[2],
      cfg_size=self.parallel.get("cfg"),
      backend=ParallelismBackend.AUTO,
      attention_backend=self.attn.get("type"),
      extra_parallel_modules=extra_modules,
      quant_communicate_kwargs=copy.deepcopy(self.quant_communicate),
      ulysses_anything=self.parallel.get("ulysses_anything", False),
      ulysses_async=self.parallel.get("ulysses_async", False),
      ulysses_head_chunk=self.parallel.get("ulysses_head_chunk", False),
      ulysses_head_chunk_groups=self.parallel.get("ulysses_head_chunk_groups", 0),
      ring_rotate_method=self.parallel.get("ring_rotate_method", "p2p"),
      ring_convert_to_fp32=self.parallel.get("ring_convert_to_fp32", True),
      local_weight_shards=self.parallel.get("local_weight_shards", False),
      tp_overlap=self.parallel.get("tp_overlap", False),
      tp_sequence_parallel=self.parallel.get("tp_sequence_parallel", False),
    )

  def _cache_config(self) -> Optional[DBCacheConfig]:
    if not self.cache:
      return None
    fields = dict(self.cache)
    cache_type = fields.pop("type", "dbcache")
    mask_policy = fields.pop("mask_policy", None)
    use_steps_mask = fields.pop("steps_mask", False) or mask_policy is not None
    computation_mask = None
    if use_steps_mask:
      total_steps = self.sampling.get("values", {}).get("num_inference_steps")
      if total_steps is None:
        raise ValueError("cache.steps_mask requires sampling.steps (num_inference_steps) in the "
                         "launch config when used through cache_kwargs().")
      computation_mask = steps_mask(total_steps=total_steps, mask_policy=mask_policy or "slow")
    kwargs = {
      key: fields[key]
      for key in (
        "Fn_compute_blocks",
        "Bn_compute_blocks",
        "max_warmup_steps",
        "warmup_interval",
        "max_cached_steps",
        "max_continuous_cached_steps",
        "residual_diff_threshold",
        "mode",
      ) if key in fields
    }
    kwargs["steps_computation_mask"] = computation_mask
    kwargs["enable_seacache"] = fields.get("seacache", cache_type in ("seacache", "softcache"))
    kwargs["seacache_mode"] = fields.get("seacache_mode", "flow")
    kwargs["seacache_feature_shape"] = fields.get("seacache_feature_shape")
    kwargs["seacache_power_exp"] = fields.get("seacache_power_exp", 2.0)
    kwargs["enable_softcache"] = fields.get("softcache", cache_type == "softcache")
    kwargs["softcache_tau"] = fields.get("softcache_tau", 0.5)
    kwargs["softcache_jf_max"] = fields.get("softcache_jf_max", 8.0)
    return DBCacheConfig(**kwargs)

  def _calibrator_config(self):
    if not self.calibrator:
      return None
    return _CALIBRATOR_CLASSES[self.calibrator["type"]](**self.calibrator.get("fields", {}))

  def _svdq_kwargs(self, quant_type: str) -> Optional[dict[str, Any]]:
    if not quant_type.startswith("svdq"):
      return None
    offload = self.offload
    layerwise = offload.get("type") == "svdq"
    offload_quantized = offload.get("offload_quantized_layers_to_cpu", layerwise)
    smooth_strategy = self.svdq.get("smooth_strategy", "identity")
    kwargs = {
      "smooth_strategy":
      smooth_strategy,
      "calibrate_precision":
      "low",
      "runtime_kernel":
      None,
      "lora_layout":
      None,
      "quantize_device":
      "cuda",
      "offload_quantized_layers_to_cpu":
      offload_quantized,
      "layerwise_offload":
      layerwise,
      "async_transfer":
      offload.get("async_transfer", True),
      "transfer_buckets":
      offload.get("transfer_buckets", 4),
      "prefetch_limit":
      offload.get("prefetch_limit", False),
      "max_copy_streams":
      offload.get("max_copy_streams"),
      "max_inflight_prefetch_bytes":
      offload.get("max_inflight_prefetch_bytes"),
      "persistent_buckets":
      offload.get("persistent_buckets", 0),
      "persistent_bins":
      offload.get("persistent_bins", 1),
      "defer_move_to_execution_device":
      offload.get(
        "defer_move_to_execution_device",
        smooth_strategy == "few_shot" and offload_quantized,
      ),
      "few_shot_auto_compile":
      self.svdq.get(
        "few_shot_auto_compile",
        smooth_strategy == "few_shot" and "transformer" in self.compile.get("components", []),
      ),
      "fused_mlp":
      False,
    }
    kwargs.update(self.svdq)
    return _resolve_svdq_kwargs(kwargs)

  def _quantize_config(self) -> Optional[QuantizeConfig]:
    fields = dict(self.quantize)
    auto_precision = fields.get("auto_precision")
    disabled_auto_only = (auto_precision is not None and auto_precision.get("enabled") is False
                          and set(fields) == {"auto_precision"})
    if auto_precision is not None and "quant_type" not in fields and not disabled_auto_only:
      raise ValueError("launch.quantize.auto_precision requires an explicit quant_type in the "
                       "same section; only auto_precision=enabled=false may appear alone.")
    if disabled_auto_only or not set(fields) - {"text_encoder", "auto_precision"}:
      return None
    quant_type = fields.get("quant_type", "float8_per_row")
    exclude_layers = fields.get("exclude_layers")
    if exclude_layers is None:
      # A replay plan with no explicit exclude reproduces the exact recorded patterns.
      exclude_layers = _replay_plan_exclude_layers(auto_precision)
    else:
      exclude_layers = _normalize_exclude_layers(exclude_layers)
    return QuantizeConfig(
      backend=fields.get("backend", "auto"),
      quant_type=quant_type,
      regional_quantize=fields.get("regional_quantize", True),
      per_tensor_fallback=fields.get("per_tensor_fallback", True),
      exclude_layers=exclude_layers,
      precision_plan=fields.get("precision_plan"),
      observer=fields.get("observer"),
      auto_precision=auto_precision,
      fp4_kwargs=fields.get("fp4_kwargs"),
      svdq_kwargs=self._svdq_kwargs(quant_type),
      fp8_fused_mlp=fields.get("fp8_fused_mlp", False),
      fp4_fused_mlp=fields.get("fp4_fused_mlp", False),
      mxfp4_quantize_device=fields.get("mxfp4_quantize_device", "auto"),
      verbose=fields.get("verbose", False),
    )

  def cache_kwargs(self) -> dict[str, Any]:
    """Build the core keyword arguments accepted by `enable_cache`.

    :returns: Cache, calibrator, parallelism, attention and transformer quantization configs.
    """
    parallelism_config = self._parallelism_config()
    return {
      "cache_config": self._cache_config(),
      "calibrator_config": self._calibrator_config(),
      "parallelism_config": parallelism_config,
      "attention_backend": None if parallelism_config is not None else self.attn.get("type"),
      "quantize_config": self._quantize_config(),
    }

  def apply_to_args(self, args) -> None:
    """Fill CLI families that were not explicitly provided on the command line.

    :param args: Parsed generate or serve namespace updated in place.
    """
    families = (
      ("parallel_params", _raw_mapping(self.parallel)),
      ("quant_communicate_params", _raw_mapping(self.quant_communicate)),
      ("cache_params", _raw_mapping(self.cache)),
      ("calibrator_params",
       _raw_mapping({
         "type": self.calibrator.get("type"),
         **self.calibrator.get("params", {}),
       } if self.calibrator else {})),
      ("quantize_params", _quantize_raw_mapping(self.quantize)),
      ("svdq_params", _raw_mapping(self.svdq)),
      ("attn_params", _raw_mapping(self.attn)),
      ("compile_params", {
        **_raw_mapping({
          key: value
          for key, value in self.compile.items() if key != "components"
        }),
        "components":
        list(self.compile.get("components", [])),
      } if self.compile else {}),
      ("sampling_params",
       _raw_sampling(
         self.sampling.get("values", {}),
         self.sampling.get("extra_input_kwargs", {}),
       )),
      ("offload_params", _raw_mapping(self.offload)),
      ("extra_params", _raw_mapping(self.extra)),
    )
    for name, value in families:
      if value and getattr(args, name, None) is None:
        setattr(args, name, value)
    args.launch_config = self


def load_launch_config(path_or_dict: str | Path | Mapping[str, Any]) -> LaunchConfig:
  """Load a canonical launch YAML or mapping.

  :param path_or_dict: YAML path or an already decoded launch mapping.
  :returns: A fully validated `LaunchConfig` with all sections preserved.
  """
  if isinstance(path_or_dict, (str, os.PathLike)):
    with open(path_or_dict, "r", encoding="utf-8") as handle:
      source = yaml.safe_load(handle)
    yaml_dir: Optional[Path] = Path(path_or_dict).expanduser().resolve().parent
  elif isinstance(path_or_dict, Mapping):
    source = copy.deepcopy(dict(path_or_dict))
    yaml_dir = None
  else:
    raise TypeError("load_launch_config expects a YAML path or a mapping.")
  if source is None:
    source = {}
  if not isinstance(source, Mapping):
    raise TypeError("A launch config must be a YAML mapping at the top level.")
  unknown = sorted(set(source) - set(_LAUNCH_SECTIONS))
  if unknown:
    hints = [
      f"{key} -> {_LEGACY_SECTION_HINTS[key]}" for key in unknown if key in _LEGACY_SECTION_HINTS
    ]
    suffix = f" Legacy schema migrations: {hints}." if hints else ""
    raise ValueError(f"Unknown launch sections {unknown}. Valid sections: {list(_LAUNCH_SECTIONS)}."
                     f"{suffix}")

  parallel_raw = _yaml_mapping(source.get("parallel"), "parallel")
  _, _, parallel = resolve_parallel_params(_raw_mapping(parallel_raw))
  cache_type, cache_fields = resolve_cache_params(
    _raw_mapping(_yaml_mapping(source.get("cache"), "cache")))
  cache = {"type": cache_type, **cache_fields} if cache_type is not None else {}
  calibrator = normalize_calibrator_params(
    _raw_mapping(_yaml_mapping(source.get("calibrator"), "calibrator")))
  if calibrator and not cache:
    raise ValueError("launch.calibrator requires a non-empty launch.cache section.")
  quantize = resolve_param_pairs(
    normalize_quantize_params(
      _quantize_raw_mapping(_yaml_mapping(source.get("quantize"), "quantize"))),
    QUANTIZE_PARAM_SPECS,
    "--quantize-config",
  )
  auto_precision = quantize.get("auto_precision")
  if isinstance(auto_precision, Mapping) and "plan_path" in auto_precision:
    auto_precision["plan_path"] = _resolve_plan_path_against_dir(auto_precision["plan_path"],
                                                                 yaml_dir)
  svdq = resolve_param_pairs(
    _raw_mapping(_yaml_mapping(source.get("svdq"), "svdq")),
    SVDQ_PARAM_SPECS,
    "--svdq-config",
  )
  quant_type = quantize.get("quant_type")
  disabled_auto_only = (auto_precision is not None and auto_precision.get("enabled") is False
                        and set(quantize) == {"auto_precision"})
  if auto_precision is not None and quant_type is None and not disabled_auto_only:
    raise ValueError("launch.quantize.auto_precision requires an explicit quant_type in the same "
                     "section; only auto_precision=enabled=false may appear alone.")
  if svdq and not (quant_type or "").startswith("svdq"):
    raise ValueError("launch.svdq requires quantize.quant_type to be an svdq_* type.")
  offload = resolve_offload_params(_raw_mapping(_yaml_mapping(source.get("offload"), "offload")))
  if offload.get("type") == "svdq" and not (quant_type or "").startswith("svdq"):
    raise ValueError("launch.offload type=svdq requires quantize.quant_type to be an svdq_* type.")
  compile_raw = _yaml_mapping(source.get("compile"), "compile")
  compile_fields = resolve_compile_params({
    key: (value if key == "components" else _text(value))
    for key, value in compile_raw.items()
  })
  validate_tp_compatibility(
    tp_overlap=bool(parallel.get("tp_overlap", False)),
    tp_sequence_parallel=bool(parallel.get("tp_sequence_parallel", False)),
    tp_size=parallel.get("tp"),
    ulysses_async=bool(parallel.get("ulysses_async", False)),
    quant_type=quant_type,
    # TODO(tp-sp): also forward svdq offload flags into YAML validate_tp_compatibility.
    offload_type=offload.get("type"),
    svdq_few_shot=str(svdq.get("smooth_strategy", "")).lower() == "few_shot",
  )
  if (parallel.get("ulysses_head_chunk")
      and int(parallel.get("ulysses_head_chunk_groups", 0) or 0) != 1
      and compile_fields.get("cuda_graph")):
    raise ValueError("ulysses_head_chunk=True does not support cuda_graph=True unless "
                     "ulysses_head_chunk_groups=1.")
  attn_type, attn_fields = resolve_attn_params(
    _raw_mapping(_yaml_mapping(source.get("attn"), "attn")))
  attn = {"type": attn_type, **attn_fields} if attn_type is not None else {}
  sampling_raw = _yaml_mapping(source.get("sampling"), "sampling")
  sampling_typed = {}
  for key, value in sampling_raw.items():
    normalized_key = key.strip().lower().replace("-", "_")
    normalized_key = SAMPLING_PARAM_ALIASES.get(normalized_key, normalized_key)
    sampling_typed[key] = _text(value) if normalized_key in SAMPLING_PARAM_SPECS else value
  sampling = resolve_sampling_params(sampling_typed)
  extra = resolve_param_pairs(
    _raw_mapping(_yaml_mapping(source.get("extra"), "extra")),
    EXTRA_PARAM_SPECS,
    "--extra-config",
  )
  quant_communicate = _yaml_mapping(source.get("quant_communicate"), "quant_communicate")
  return LaunchConfig(
    parallel=parallel,
    quant_communicate=quant_communicate,
    cache=cache,
    calibrator=calibrator,
    quantize=quantize,
    svdq=svdq,
    attn=attn,
    compile=compile_fields,
    sampling=sampling,
    offload=offload,
    extra=extra,
  )


__all__ = ["LaunchConfig", "load_launch_config"]
