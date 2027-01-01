import yaml
import copy
from typing import Tuple, Optional, Union, Dict
from .cache_types import CacheType
from .cache_contexts import (
  DBCacheConfig,
  TaylorSeerCalibratorConfig,
  DMDCalibratorConfig,
  FoCaCalibratorConfig,
  SVDCalibratorConfig,
  HiCacheCalibratorConfig,
  BRACECalibratorConfig,
  BeziCastCalibratorConfig,
  ResidualMotionCalibratorConfig,
  CalibratorConfig,
)
from ..distributed import (
  ParallelismConfig,
  ParallelismBackend,
)
from ..quantization import QuantizeConfig
from ..logger import init_logger

logger = init_logger(__name__)


def _deepcopy_config_dict(cfg: dict) -> dict:
  """Deep-copy a config dict while preserving `comm_group` handles by identity."""

  memo = {}
  grp = cfg.get("comm_group")
  if grp is not None:
    memo[id(grp)] = grp
  nested = cfg.get("cache_config")
  if isinstance(nested, dict) and nested.get("comm_group") is not None:
    nested_grp = nested["comm_group"]
    memo[id(nested_grp)] = nested_grp
  return copy.deepcopy(cfg, memo)


def load_cache_options_from_dict(cache_kwargs: dict, reset: bool = False) -> dict:
  """Load cache options from a dictionary.

  We keep this function for backward compatibility.

  :param cache_kwargs: A dictionary containing the cache configuration.
  :param reset: Whether to reset the configuration to default values to None before applying the
    loaded settings. This is useful when you want to ensure that only the settings specified in the
    dictionary are applied, without retaining any previous configurations (e.g., when using
    ParaModifier to modify existing configurations).
  :returns: A dictionary containing the loaded cache options.
  """
  try:
    # deep copy to avoid modifying original kwargs
    kwargs: dict = _deepcopy_config_dict(cache_kwargs)
    cache_context_kwargs = {}

    # All forecasting calibrators are mutually exclusive.
    enable_taylorseer = kwargs.get("enable_taylorseer", False)
    enable_dmd = kwargs.get("enable_dmd", False)
    enable_foca = kwargs.get("enable_foca", False)
    enable_svd = kwargs.get("enable_svd", False)
    enable_hicache = kwargs.get("enable_hicache", False)
    enable_brace = kwargs.get("enable_brace", False)
    enable_bezicast = kwargs.get("enable_bezicast", False)
    enable_residual_motion = kwargs.get("enable_residual_motion", False)
    switches = [
      enable_taylorseer, enable_dmd, enable_foca, enable_svd, enable_hicache, enable_brace,
      enable_bezicast, enable_residual_motion
    ]
    if sum(switches) > 1:
      raise ValueError("`enable_taylorseer`, `enable_dmd`, `enable_foca`, `enable_svd`, "
                       "`enable_hicache`, `enable_brace`, `enable_bezicast`, and "
                       "`enable_residual_motion` are mutually exclusive. Please set only one of "
                       "them to true.")

    # These calibrators follow the main switch for encoder states by default.
    enable_encoder_hicache = kwargs.get("enable_encoder_hicache", enable_hicache)
    enable_encoder_brace = kwargs.get("enable_encoder_brace", enable_brace)
    enable_encoder_bezicast = kwargs.get("enable_encoder_bezicast", enable_bezicast)
    enable_encoder_residual_motion = kwargs.get("enable_encoder_residual_motion",
                                                enable_residual_motion)

    if enable_taylorseer:
      cache_context_kwargs["calibrator_config"] = (TaylorSeerCalibratorConfig(
        enable_calibrator=kwargs.get("enable_taylorseer"),
        enable_encoder_calibrator=kwargs.get("enable_encoder_taylorseer", False),
        calibrator_cache_type=kwargs.get("taylorseer_cache_type", "residual"),
        taylorseer_order=kwargs.get("taylorseer_order", 1),
      ) if not reset else TaylorSeerCalibratorConfig().reset(
        enable_calibrator=kwargs.get("enable_taylorseer"),
        enable_encoder_calibrator=kwargs.get("enable_encoder_taylorseer", False),
        calibrator_cache_type=kwargs.get("taylorseer_cache_type", "residual"),
        taylorseer_order=kwargs.get("taylorseer_order", 1),
      ))
    elif enable_dmd:
      cache_context_kwargs["calibrator_config"] = (DMDCalibratorConfig(
        enable_calibrator=kwargs.get("enable_dmd"),
        enable_encoder_calibrator=kwargs.get("enable_encoder_dmd", kwargs.get("enable_dmd")),
        calibrator_cache_type=kwargs.get("calibrator_cache_type", "residual"),
        dmd_history=kwargs.get("dmd_history", 6),
        dmd_rank=kwargs.get("dmd_rank", 0),
        dmd_ridge=kwargs.get("dmd_ridge", 1e-8),
        dmd_svd_precision=kwargs.get("dmd_svd_precision", "medium"),
      ) if not reset else DMDCalibratorConfig().reset(
        enable_calibrator=kwargs.get("enable_dmd"),
        enable_encoder_calibrator=kwargs.get("enable_encoder_dmd", kwargs.get("enable_dmd")),
        calibrator_cache_type=kwargs.get("calibrator_cache_type", "residual"),
        dmd_history=kwargs.get("dmd_history", 6),
        dmd_rank=kwargs.get("dmd_rank", 0),
        dmd_ridge=kwargs.get("dmd_ridge", 1e-8),
        dmd_svd_precision=kwargs.get("dmd_svd_precision", "medium"),
      ))
    elif enable_foca:
      cache_context_kwargs["calibrator_config"] = (FoCaCalibratorConfig(
        enable_calibrator=kwargs.get("enable_foca"),
        enable_encoder_calibrator=kwargs.get("enable_encoder_foca", False),
        calibrator_cache_type=kwargs.get("calibrator_cache_type", "residual"),
      ) if not reset else FoCaCalibratorConfig().reset(
        enable_calibrator=kwargs.get("enable_foca"),
        enable_encoder_calibrator=kwargs.get("enable_encoder_foca", False),
        calibrator_cache_type=kwargs.get("calibrator_cache_type", "residual"),
      ))
    elif enable_svd:
      cache_context_kwargs["calibrator_config"] = (SVDCalibratorConfig(
        enable_calibrator=kwargs.get("enable_svd"),
        enable_encoder_calibrator=kwargs.get("enable_encoder_svd", kwargs.get("enable_svd")),
        calibrator_cache_type=kwargs.get("calibrator_cache_type", "residual"),
        svd_tau=kwargs.get("svd_tau", 0.9),
        svd_beta=kwargs.get("svd_beta", 0.9),
        svd_max_rank=kwargs.get("svd_max_rank", 0),
        svd_predictor=kwargs.get("svd_predictor", "ema"),
        svd_order=kwargs.get("svd_order", 1),
      ) if not reset else SVDCalibratorConfig().reset(
        enable_calibrator=kwargs.get("enable_svd"),
        enable_encoder_calibrator=kwargs.get("enable_encoder_svd", kwargs.get("enable_svd")),
        calibrator_cache_type=kwargs.get("calibrator_cache_type", "residual"),
        svd_tau=kwargs.get("svd_tau", 0.9),
        svd_beta=kwargs.get("svd_beta", 0.9),
        svd_max_rank=kwargs.get("svd_max_rank", 0),
        svd_predictor=kwargs.get("svd_predictor", "ema"),
        svd_order=kwargs.get("svd_order", 1),
      ))
    elif enable_hicache:
      cache_context_kwargs["calibrator_config"] = (HiCacheCalibratorConfig(
        enable_calibrator=kwargs.get("enable_hicache"),
        enable_encoder_calibrator=enable_encoder_hicache,
        calibrator_cache_type=kwargs.get("calibrator_cache_type", "residual"),
        hicache_order=kwargs.get("hicache_order", 2),
        hicache_sigma=kwargs.get("hicache_sigma", 0.5),
      ) if not reset else HiCacheCalibratorConfig().reset(
        enable_calibrator=kwargs.get("enable_hicache"),
        enable_encoder_calibrator=enable_encoder_hicache,
        calibrator_cache_type=kwargs.get("calibrator_cache_type", "residual"),
        hicache_order=kwargs.get("hicache_order", 2),
        hicache_sigma=kwargs.get("hicache_sigma", 0.5),
      ))
    elif enable_brace:
      cache_context_kwargs["calibrator_config"] = (BRACECalibratorConfig(
        enable_calibrator=enable_brace,
        enable_encoder_calibrator=enable_encoder_brace,
        calibrator_cache_type=kwargs.get("calibrator_cache_type", "residual"),
        brace_capacity=kwargs.get("brace_capacity", 3),
        brace_gamma=kwargs.get("brace_gamma", 0.7),
      ) if not reset else BRACECalibratorConfig().reset(
        enable_calibrator=enable_brace,
        enable_encoder_calibrator=enable_encoder_brace,
        calibrator_cache_type=kwargs.get("calibrator_cache_type", "residual"),
        brace_capacity=kwargs.get("brace_capacity", 3),
        brace_gamma=kwargs.get("brace_gamma", 0.7),
      ))
    elif enable_bezicast:
      bezicast_kwargs = {
        "enable_calibrator": enable_bezicast,
        "enable_encoder_calibrator": enable_encoder_bezicast,
        "calibrator_cache_type": kwargs.get("calibrator_cache_type", "residual"),
        "bezicast_history": kwargs.get("bezicast_history", 6),
        "bezicast_control_points": kwargs.get("bezicast_control_points", 4),
        "bezicast_ridge": kwargs.get("bezicast_ridge", 0.5),
        "bezicast_guardrail": kwargs.get("bezicast_guardrail", False),
        "bezicast_u_max": kwargs.get("bezicast_u_max", 1.5),
        "bezicast_beta_max": kwargs.get("bezicast_beta_max", 1.0),
        "bezicast_rho": kwargs.get("bezicast_rho", None),
        "bezicast_gamma": kwargs.get("bezicast_gamma", 1.0),
      }
      cache_context_kwargs["calibrator_config"] = (BeziCastCalibratorConfig(
        **bezicast_kwargs) if not reset else BeziCastCalibratorConfig().reset(**bezicast_kwargs))
    elif enable_residual_motion:
      residual_motion_kwargs = {
        "enable_calibrator": enable_residual_motion,
        "enable_encoder_calibrator": enable_encoder_residual_motion,
        "calibrator_cache_type": kwargs.get("calibrator_cache_type", "residual"),
        "residual_motion_beta": kwargs.get("residual_motion_beta", 1.0),
      }
      cache_context_kwargs["calibrator_config"] = (ResidualMotionCalibratorConfig(
        **residual_motion_kwargs) if not reset else ResidualMotionCalibratorConfig().reset(
          **residual_motion_kwargs))

    if "cache_type" not in kwargs:
      # Assume DBCache if cache_type is not specified
      cache_context_kwargs["cache_config"] = (DBCacheConfig()
                                              if not reset else DBCacheConfig().reset())
      cache_context_kwargs["cache_config"].update(**kwargs)
    else:
      # A config file carries `cache_type` as text, while the runtime compares it against the
      # `CacheType` enum (`ContextManager`, the summary tag): store the enum, not the string.
      raw_cache_type = kwargs.get("cache_type", None)
      cache_type = (CacheType.type(raw_cache_type) if isinstance(raw_cache_type,
                                                                 (str,
                                                                  CacheType)) else CacheType.NONE)
      if cache_type == CacheType.DBCache:
        kwargs["cache_type"] = cache_type
        cache_context_kwargs["cache_config"] = (DBCacheConfig()
                                                if not reset else DBCacheConfig().reset())
        cache_context_kwargs["cache_config"].update(**kwargs)
      else:
        raise ValueError(f"Unsupported cache_type: {raw_cache_type!r} for cache_config, "
                         "only DBCache is supported here.")

    return cache_context_kwargs

  except Exception as e:
    raise ValueError(f"Error parsing cache configuration. {str(e)}")


def load_cache_options_from_yaml(yaml_file_path: str, reset: bool = False) -> dict:
  """Load legacy cache options from a YAML file.

  This helper preserves the old flat cache-options format and forwards the parsed dictionary to
  `load_cache_options_from_dict`.

  :param yaml_file_path: Path to the YAML configuration file.
  :param reset: Whether to reset existing state before applying new values.
  :returns: Parsed legacy cache options in the structured loader format.
  """

  try:
    with open(yaml_file_path, "r") as f:
      kwargs: dict = yaml.safe_load(f)
    return load_cache_options_from_dict(kwargs, reset)
  except FileNotFoundError:
    raise FileNotFoundError(f"Configuration file not found: {yaml_file_path}")
  except yaml.YAMLError as e:
    raise yaml.YAMLError(f"YAML file parsing error: {str(e)}")


def load_options(path_or_dict: str | dict, reset: bool = False) -> dict:
  """Load cache options from a YAML file or a dictionary.

  :param path_or_dict: The file path to the YAML configuration file or a dictionary containing the
    configuration.
  :param reset: Whether to reset the configuration to default values to None before applying the
    loaded settings. This is useful when you want to ensure that only the settings specified in the
    file or dictionary are applied, without retaining any previous configurations (e.g., when using
    ParaModifier to modify existing configurations).
  :returns: A dictionary containing the loaded cache options.
  """
  # Deprecated function warning
  logger.warning("`load_options` is deprecated and will be removed in future versions. "
                 "Please use `load_configs` instead.")
  if isinstance(path_or_dict, str):
    return load_cache_options_from_yaml(path_or_dict, reset)
  elif isinstance(path_or_dict, dict):
    return load_cache_options_from_dict(path_or_dict, reset)
  else:
    raise ValueError("Input must be a file path (str) or a configuration dictionary (dict).")


def load_cache_config(path_or_dict: str | dict,
                      **kwargs) -> Tuple[DBCacheConfig, Optional[CalibratorConfig]]:
  """Load cache and calibrator configuration from structured or legacy input.

  This is the main cache-config parser used by `enable_cache` and `refresh_context`. It supports
  both the newer nested format with a top-level `cache_config` section and the older flat
  cache-options format for backward compatibility.

  :param path_or_dict: YAML path or dictionary containing cache-dit runtime settings.
  :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
  :param reset: Whether to clear existing config fields before applying loaded values.
  :returns: A tuple `(cache_config, calibrator_config)` parsed from the input source.
  """
  if isinstance(path_or_dict, str):
    try:
      with open(path_or_dict, "r") as f:
        cache_kwargs: dict = yaml.safe_load(f)
    except FileNotFoundError:
      raise FileNotFoundError(f"Configuration file not found: {path_or_dict}")
    except yaml.YAMLError as e:
      raise yaml.YAMLError(f"YAML file parsing error: {str(e)}")
  elif isinstance(path_or_dict, dict):
    cache_kwargs: dict = _deepcopy_config_dict(path_or_dict)
  else:
    raise ValueError("Input must be a file path (str) or a configuration dictionary (dict).")

  if "cache_config" not in cache_kwargs:
    if ("parallelism_config" in cache_kwargs or "attention_backend" in cache_kwargs
        or "quantize_config" in cache_kwargs):
      # Allow missing cache_config for only parallelism_config, attention_backend
      # or quantize_config, for better flexibility and backward compatibility. This
      # is useful for users who only want to specify parallelism_config, attention_backend
      # or quantize_config without cache_config.
      return None, None

    # Try to load full cache options for backward compatibility if cache_config not found
    # and the parallelism_config is also not provided. This is to support old config files
    # and refresh_context api that only contains cache options (already used in vllm-omni).
    cache_context_kwargs = load_cache_options_from_dict(cache_kwargs, kwargs.get("reset", False))
    cache_config: DBCacheConfig = cache_context_kwargs.get("cache_config", None)
    calibrator_config = cache_context_kwargs.get("calibrator_config", None)
    if cache_config is None:
      raise ValueError("Failed to load 'cache_config'. Got None.")
    return cache_config, calibrator_config

  cache_config_kwargs = cache_kwargs["cache_config"]
  # Parse steps_mask if exists
  if "steps_computation_mask" in cache_config_kwargs:
    steps_computation_mask = cache_config_kwargs["steps_computation_mask"]
    if isinstance(steps_computation_mask, str):
      assert (
        "num_inference_steps" in cache_config_kwargs
      ), "To parse steps_mask from str, 'num_inference_steps' must be provided in cache_config."
      from .cache_interface import steps_mask

      num_inference_steps = cache_config_kwargs["num_inference_steps"]
      cache_config_kwargs["steps_computation_mask"] = steps_mask(total_steps=num_inference_steps,
                                                                 mask_policy=steps_computation_mask)
  # Reuse load_cache_options_from_dict to parse cache_config
  cache_context_kwargs = load_cache_options_from_dict(cache_config_kwargs,
                                                      kwargs.get("reset", False))
  cache_config: DBCacheConfig = cache_context_kwargs.get("cache_config", None)
  calibrator_config = cache_context_kwargs.get("calibrator_config", None)
  if cache_config is None:
    raise ValueError("Failed to load 'cache_config'. Got None.")
  return cache_config, calibrator_config


def load_parallelism_config(path_or_dict: str | dict,
                            **kwargs) -> Optional[ParallelismConfig] | bool:
  """Load the `parallelism_config` section from a YAML file or dictionary.

  The loader also resolves `backend` strings into `ParallelismBackend` values and can expand one
  parallel size from `"auto"` based on the distributed world size.

  :param path_or_dict: YAML path or dictionary containing cache-dit runtime settings.
  :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
  :returns: The parsed `ParallelismConfig`, or a boolean existence check when `check_only=True`.
  """
  if isinstance(path_or_dict, str):
    try:
      with open(path_or_dict, "r") as f:
        parallel_kwargs: dict = yaml.safe_load(f)
    except FileNotFoundError:
      raise FileNotFoundError(f"Configuration file not found: {path_or_dict}")
    except yaml.YAMLError as e:
      raise yaml.YAMLError(f"YAML file parsing error: {str(e)}")
  elif isinstance(path_or_dict, dict):
    parallel_kwargs: dict = copy.deepcopy(path_or_dict)
  else:
    raise ValueError("Input must be a file path (str) or a configuration dictionary (dict).")

  if kwargs.get("check_only", False):
    return "parallelism_config" in parallel_kwargs

  # Allow missing parallelism_config
  if "parallelism_config" not in parallel_kwargs:
    return None

  parallelism_config_kwargs = parallel_kwargs["parallelism_config"]
  for alias, canonical in (("ulysses", "ulysses_size"), ("ring", "ring_size"), ("tp", "tp_size")):
    if alias not in parallelism_config_kwargs:
      continue
    if (canonical in parallelism_config_kwargs
        and parallelism_config_kwargs[canonical] != parallelism_config_kwargs[alias]):
      raise ValueError(f"Both {alias} and {canonical} are set with different values: "
                       f"{parallelism_config_kwargs[alias]} vs "
                       f"{parallelism_config_kwargs[canonical]}.")
    parallelism_config_kwargs[canonical] = parallelism_config_kwargs[alias]
  if "backend" in parallelism_config_kwargs:
    backend_str = parallelism_config_kwargs["backend"]
    parallelism_config_kwargs["backend"] = ParallelismBackend.from_str(backend_str)

  def _maybe_auto_parallel_size(size: str | int | None,
                                partial_max_size: Optional[int] = None,
                                name: str = "") -> Optional[int]:
    if size is None:
      return None
    if isinstance(size, int):
      return size
    if isinstance(size, str) and size.lower() == "auto":
      import torch.distributed as dist

      size = 1
      if dist.is_initialized():
        # Assume world size is the parallel size
        world_size = dist.get_world_size()
        if partial_max_size is not None:
          size = world_size // partial_max_size
        else:
          size = world_size
      if size == 1:
        logger.warning("Auto parallel size selected as 1. Make sure to run with torch.distributed "
                       "to utilize multiple devices for parallelism.")
      else:
        logger.info(f"Auto selected parallel size for {name} to {size}.")
      return size
    raise ValueError(f"Invalid parallel size value: {size}. Must be int or 'auto'.")

  def _maybe_auto_parallel_sizes(parallelism_config_kwargs: dict) -> dict:
    # Only allow one of the parallel size to be auto for simplicity
    auto_count = sum(
      1 for key in ["ulysses_size", "ring_size", "tp_size"]
      if key in parallelism_config_kwargs and parallelism_config_kwargs[key] == "auto")
    if auto_count > 1:
      raise ValueError(
        "Only one of 'ulysses_size', 'ring_size', or 'tp_size' can be set to 'auto'.")

    ulysses_size = parallelism_config_kwargs.get("ulysses_size", 1)
    ring_size = parallelism_config_kwargs.get("ring_size", 1)
    tp_size = parallelism_config_kwargs.get("tp_size", 1)
    cfg_size = parallelism_config_kwargs.get("cfg_size", 1) or 1
    partial_max_size = None
    if isinstance(ulysses_size, str) and ulysses_size.lower() == "auto":
      partial_max_size = (ring_size or 1) * (tp_size or 1) * cfg_size
    elif isinstance(ring_size, str) and ring_size.lower() == "auto":
      partial_max_size = (ulysses_size or 1) * (tp_size or 1) * cfg_size
    elif isinstance(tp_size, str) and tp_size.lower() == "auto":
      partial_max_size = (ulysses_size or 1) * (ring_size or 1) * cfg_size

    for key in ["ulysses_size", "ring_size", "tp_size"]:
      if key in parallelism_config_kwargs:
        parallelism_config_kwargs[key] = _maybe_auto_parallel_size(
          parallelism_config_kwargs[key],
          partial_max_size=partial_max_size,
          name=key,
        )
    return parallelism_config_kwargs

  if kwargs.get("auto_parallel_size", True):

    parallelism_config_kwargs = _maybe_auto_parallel_sizes(parallelism_config_kwargs)

  parallelism_config_kwargs.update(kwargs.get("parallelism_config_overrides") or {})
  parallelism_config = ParallelismConfig(**parallelism_config_kwargs)
  return parallelism_config


def load_attn_backend_config(path_or_dict: str | dict, **kwargs) -> Optional[str]:
  """Load only the `attention_backend` field from a config source.

  :param path_or_dict: The file path to the YAML configuration file or a dictionary containing the
    configuration.
  :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
  :returns: A string containing the loaded attention backend configuration.
  """
  if isinstance(path_or_dict, str):
    try:
      with open(path_or_dict, "r") as f:
        attn_kwargs: dict = yaml.safe_load(f)
    except FileNotFoundError:
      raise FileNotFoundError(f"Configuration file not found: {path_or_dict}")
    except yaml.YAMLError as e:
      raise yaml.YAMLError(f"YAML file parsing error: {str(e)}")
  elif isinstance(path_or_dict, dict):
    attn_kwargs: dict = copy.deepcopy(path_or_dict)
  else:
    raise ValueError("Input must be a file path (str) or a configuration dictionary (dict).")
  if "attention_backend" not in attn_kwargs:
    return None
  attention_backend = attn_kwargs["attention_backend"]
  return attention_backend


def load_quantize_config(path_or_dict: str | dict, **kwargs) -> Optional[QuantizeConfig]:
  """Load only the `quantize_config` section from a config source.

  Unknown keys in the `quantize_config` mapping raise a ``ValueError`` instead of being silently
  dropped. String ``precision_plan`` / ``auto_precision`` values are parsed with the same casters
  used by the generate/serve CLIs and launch YAML configs. Keys whose YAML value is ``null`` are
  skipped so the ``QuantizeConfig`` default applies.

  :param path_or_dict: The file path to the YAML configuration file or a dictionary containing the
    configuration.
  :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
  :returns: An instance of QuantizeConfig containing the loaded quantize configuration, or None
    when the config source does not define `quantize_config`.
  """
  if isinstance(path_or_dict, str):
    try:
      with open(path_or_dict, "r") as f:
        quantize_kwargs: dict = yaml.safe_load(f)
    except FileNotFoundError:
      raise FileNotFoundError(f"Configuration file not found: {path_or_dict}")
    except yaml.YAMLError as e:
      raise yaml.YAMLError(f"YAML file parsing error: {str(e)}")
  elif isinstance(path_or_dict, dict):
    quantize_kwargs: dict = copy.deepcopy(path_or_dict)
  else:
    raise ValueError("Input must be a file path (str) or a configuration dictionary (dict).")
  if "quantize_config" not in quantize_kwargs:
    return None
  _qc = quantize_kwargs["quantize_config"]
  if _qc is None:
    return None
  from collections.abc import Mapping

  if not isinstance(_qc, Mapping):
    raise ValueError("quantize_config must be a mapping of QuantizeConfig field names to values, "
                     f"got {type(_qc).__name__}.")
  valid_keys = frozenset(key for key in QuantizeConfig.__dataclass_fields__
                         if not key.startswith("_"))
  unknown_keys = sorted((key for key in _qc if not (isinstance(key, str) and key in valid_keys)),
                        key=lambda key: (not isinstance(key, str), str(key)))
  if unknown_keys:
    raise ValueError(f"Unknown quantize_config key(s) {unknown_keys!r}. "
                     f"Valid keys: {sorted(valid_keys)}")
  qc_kwargs = {key: value for key, value in _qc.items() if value is not None}
  if isinstance(qc_kwargs.get("precision_plan"), str) or isinstance(qc_kwargs.get("auto_precision"),
                                                                    str):
    from ..config_specs import _auto_precision, _precision_plan

    if isinstance(qc_kwargs.get("precision_plan"), str):
      qc_kwargs["precision_plan"] = _precision_plan(qc_kwargs["precision_plan"])
    if isinstance(qc_kwargs.get("auto_precision"), str):
      qc_kwargs["auto_precision"] = _auto_precision(qc_kwargs["auto_precision"])
  return QuantizeConfig(**qc_kwargs)


def load_configs(
  path_or_dict: str | dict,
  return_dict: bool = True,
  **kwargs,
) -> Union[
    Tuple[
      DBCacheConfig,
      Optional[CalibratorConfig],
      ParallelismConfig,
      Optional[str],  # attention_backend
      Optional[QuantizeConfig],
    ],
    Dict[
      str,
      Union[
        DBCacheConfig,
        Optional[CalibratorConfig],
        Optional[ParallelismConfig],
        Optional[str],  # attention_backend
        Optional[QuantizeConfig],
      ],
    ],
]:
  """Load all cache-dit runtime configs from one YAML file or dictionary.

  This convenience loader aggregates cache, calibrator, parallelism, attention-backend, and
  quantization parsing so one config blob can drive a full `enable_cache` setup.

  Example YAML structure::

    cache_config:
      max_warmup_steps: 8
      warmup_interval: 2
      max_cached_steps: -1
      max_continuous_cached_steps: 2
      Fn_compute_blocks: 1
      Bn_compute_blocks: 0
      residual_diff_threshold: 0.12
      enable_taylorseer: true
      taylorseer_order: 1
    parallelism_config:
      ulysses_size: 4
      attention_backend: native
      ulysses_anything: true
      quant_communicate_kwargs:
        bits: 8
        quant_type: per_token
      extra_parallel_modules: ["text_encoder", "vae"]

  :param path_or_dict: The file path to the YAML configuration file or a dictionary containing the
    configuration.
  :param return_dict: Whether to return a named dictionary instead of a positional tuple.
  :param kwargs: Additional keyword arguments forwarded to the underlying implementation.

  :returns: Either a tuple or dictionary containing the parsed cache, calibrator,
    parallelism, attention-backend, and quantization settings.
  """
  cache_config, calibrator_config = load_cache_config(path_or_dict, **kwargs)
  parallelism_config = load_parallelism_config(path_or_dict, **kwargs)
  attention_backend = load_attn_backend_config(path_or_dict, **kwargs)
  quantize_config = load_quantize_config(path_or_dict, **kwargs)
  if isinstance(parallelism_config, bool):
    parallelism_config = None
  if return_dict:
    return {
      "cache_config": cache_config,
      "calibrator_config": calibrator_config,
      "parallelism_config": parallelism_config,
      "attention_backend": attention_backend,
      "quantize_config": quantize_config,
    }
  return (
    cache_config,
    calibrator_config,
    parallelism_config,
    attention_backend,
    quantize_config,
  )
