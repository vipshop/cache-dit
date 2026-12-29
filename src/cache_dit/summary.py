import math
import sys
import torch
import dataclasses

import numpy as np
from diffusers import DiffusionPipeline

from typing import Dict, Any, List, Optional, Tuple, Union
from .caching import CacheType
from .caching import BlockAdapter
from .caching import BasicCacheConfig
from .caching import CalibratorConfig
from .caching import FakeDiffusionPipeline
from .distributed import ParallelismConfig
from .quantization import QuantizeConfig
from .caching import load_configs
from .utils import is_pipeline
from .utils import iter_transformer_modules
from .logger import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass
class CacheStats:
  cache_options: dict = dataclasses.field(default_factory=dict)
  # Dual Block Cache
  cached_steps: list[int] = dataclasses.field(default_factory=list)
  residual_diffs: dict[str, float] = dataclasses.field(default_factory=dict)
  cfg_cached_steps: list[int] = dataclasses.field(default_factory=list)
  cfg_residual_diffs: dict[str, float] = dataclasses.field(default_factory=dict)
  accumulated_cached_steps: int = 0
  cfg_accumulated_cached_steps: int = 0
  accumulated_executed_steps: int = 0
  accumulated_transformer_executed_steps: int = 0
  # Parallelism Stats
  parallelism_config: ParallelismConfig = None
  # Quantization Stats
  quantize_config: QuantizeConfig = None
  # AutoBlockAdapter stack selection report.
  auto_stack_report: dict = dataclasses.field(default_factory=dict)


def _attach_auto_stack_report(source, blocks_stats: List[CacheStats],
                              logging: bool) -> List[CacheStats]:
  adapter = (source if isinstance(source, BlockAdapter) else getattr(
    source, "_cache_dit_auto_adapter", None))
  report = getattr(adapter, "_auto_stack_report", None)
  if not report:
    return blocks_stats
  if blocks_stats:
    blocks_stats[0].auto_stack_report = report
    blocks_stats[-1].auto_stack_report = report
  else:
    blocks_stats = [CacheStats(auto_stack_report=report)]
  if logging:
    cached = [item["name"] for item in report["cached"]]
    skipped = [f"{item['name']} ({item['reason']})" for item in report["skipped"]]
    rejected = report["rejected"]
    rejected_sample = [f"{item['name']}: {item['reason']}" for item in rejected[:3]]
    logger.info(f"Auto stack selection: cached={cached}, skipped={skipped}, "
                f"rejected={len(rejected)} ({rejected_sample})")
  return blocks_stats


def summary(
  adapter_or_others: Union[
    BlockAdapter,
    DiffusionPipeline,
    FakeDiffusionPipeline,
    torch.nn.Module,
  ],
  details: bool = False,
  logging: bool = True,
  **kwargs,
) -> List[CacheStats]:
  if adapter_or_others is None:
    return [CacheStats()]

  if isinstance(adapter_or_others, FakeDiffusionPipeline):
    raise ValueError("Please pass DiffusionPipeline, BlockAdapter or transfomer, "
                     "not FakeDiffusionPipeline.")

  # DiffusionPipeline or transformer moudle, which may contain cached,
  # parallelism and quantization stats.
  if not isinstance(adapter_or_others, BlockAdapter):
    transformers = [module for _, module in iter_transformer_modules(adapter_or_others)]
    if not transformers:
      return [CacheStats()]

    if all(
        all((
          not BlockAdapter.is_cached(transformer),
          not BlockAdapter.is_parallelized(transformer),
          not BlockAdapter.is_quantized(transformer),
        )) for transformer in transformers):
      return [CacheStats()]

    blocks_stats: List[CacheStats] = []
    for transformer in transformers:
      if BlockAdapter.is_cached(transformer):
        for blocks in BlockAdapter.find_blocks(transformer):
          blocks_stats.append(_summary(
            blocks,
            details=details,
            logging=logging,
            **kwargs,
          ))

    # Transformer-level cache options, parallelism and quantization stats stay at the end.
    for transformer in transformers:
      blocks_stats.append(_summary(
        transformer,
        details=details,
        logging=logging,
        **kwargs,
      ))

    blocks_stats = [
      stats for stats in blocks_stats
      if (stats.cache_options or stats.parallelism_config or stats.quantize_config)
    ]

    return _attach_auto_stack_report(adapter_or_others, blocks_stats, logging)

  # BlockAdapter, which will have cache stats for each unique blocks and transformers.
  adapter = adapter_or_others
  if not BlockAdapter.check_block_adapter(adapter):
    return [CacheStats()]

  blocks_stats = []
  flatten_blocks = BlockAdapter.flatten(adapter.blocks)
  for blocks in flatten_blocks:
    # Only cached blocks will have cache stats. Parallelism and quantization
    # stats will be collected at the transformer level, which will be added
    # in the end of the list. So here we only check if the block is cached
    # to decide whether to collect stats or not.
    if BlockAdapter.is_cached(blocks):
      blocks_stats.append(_summary(
        blocks,
        details=details,
        logging=logging,
        **kwargs,
      ))

  # Add the overall transformer-level stats at the end of the list.
  transformers = (adapter.transformer
                  if isinstance(adapter.transformer, list) else [adapter.transformer])
  for transformer in BlockAdapter.flatten(transformers):
    blocks_stats.append(_summary(
      transformer,
      details=details,
      logging=logging,
      **kwargs,
    ))

  blocks_stats = [
    stats for stats in blocks_stats
    if (stats.cache_options or stats.parallelism_config or stats.quantize_config)
  ]

  return _attach_auto_stack_report(adapter_or_others, blocks_stats, logging)


def strify(
  adapter_or_others: Union[
    BlockAdapter,
    DiffusionPipeline,
    FakeDiffusionPipeline,
    torch.nn.Module,
    CacheStats,
    List[CacheStats],
    Dict[str, Any],
  ],
) -> str:
  if isinstance(adapter_or_others, FakeDiffusionPipeline):
    raise ValueError("Please pass DiffusionPipeline, BlockAdapter or transfomer, "
                     "not FakeDiffusionPipeline.")

  parallelism_config: ParallelismConfig = None
  quantize_config: QuantizeConfig = None
  if isinstance(adapter_or_others, BlockAdapter):
    stats = summary(adapter_or_others, logging=False)[-1]
    cache_options = stats.cache_options
    accumulated_cached_steps = stats.accumulated_cached_steps
  elif is_pipeline(adapter_or_others):
    stats = summary(adapter_or_others, logging=False)[-1]
    cache_options = stats.cache_options
    accumulated_cached_steps = stats.accumulated_cached_steps
  elif isinstance(adapter_or_others, torch.nn.Module):
    stats = summary(adapter_or_others, logging=False)[-1]
    cache_options = stats.cache_options
    accumulated_cached_steps = stats.accumulated_cached_steps
  elif isinstance(adapter_or_others, CacheStats):
    stats = adapter_or_others
    cache_options = stats.cache_options
    accumulated_cached_steps = stats.accumulated_cached_steps
  elif isinstance(adapter_or_others, list):
    stats = adapter_or_others[0]
    cache_options = stats.cache_options
    accumulated_cached_steps = stats.accumulated_cached_steps
  elif isinstance(adapter_or_others, dict):
    if (cache_type := adapter_or_others.get("cache_type", None)) is not None:
      if cache_type in [CacheType.NONE, "NONE", "None"]:
        return ""
    # Assume context_kwargs
    cache_options = load_configs(adapter_or_others)
    accumulated_cached_steps = None
    stats = None
    parallelism_config = cache_options.get("parallelism_config", None)
    quantize_config = cache_options.get("quantize_config", None)
  else:
    raise ValueError("Please set pipe_or_stats param as one of: "
                     "DiffusionPipeline | CacheStats | Dict[str, Any] | List[CacheStats]"
                     " | BlockAdapter | Transformer")

  if stats is not None:
    parallelism_config = stats.parallelism_config
    quantize_config = stats.quantize_config

  if not cache_options and parallelism_config is None and quantize_config is None:
    return ""

  def cache_str():
    cache_config: BasicCacheConfig = cache_options.get("cache_config", None)
    if cache_config is not None:
      if cache_config.cache_type == CacheType.NONE:
        return ""
      elif cache_config.cache_type == CacheType.DBCache:
        return cache_config.strify()
    return ""

  def calibrator_str():
    calibrator_config: CalibratorConfig = cache_options.get("calibrator_config", None)
    if calibrator_config is not None:
      return calibrator_config.strify()
    return "T0O0"

  def parallelism_str():
    if parallelism_config is not None:
      return f"_{parallelism_config.strify()}"
    return ""

  def quantize_str():
    if quantize_config is not None:
      return f"_{quantize_config.strify()}"
    return ""

  cache_type_str = f"{cache_str()}"
  if cache_type_str != "":
    cache_type_str += f"_{calibrator_str()}"

  summary_str = f"{cache_type_str}{parallelism_str()}{quantize_str()}"

  if accumulated_cached_steps and cache_type_str != "":
    summary_str += f"_S{accumulated_cached_steps}"

  return summary_str.strip("_")


def _residual_diff_percentiles(residual_diffs: dict) -> Optional[Tuple[float, ...]]:
  """Compute summary quantiles from comparable (finite, non-negative) residual diffs.

  Threshold sentinel values recorded in place of a diff (`-1.0` for always-similar and `-2.0` for
  shape/device mismatch) and non-finite values are excluded. `-0.0` (numerically 0.0) is kept.

  :param residual_diffs: Mapping of step index to a residual diff float or list of floats.
  :returns: `(q0, q1, q2, q3, q4, qmin, qmax)` tuple, or `None` when no comparable diff exists.
  """
  if not residual_diffs:
    return None
  diffs_values = list(residual_diffs.values())
  if isinstance(diffs_values[0], list):
    diffs_values = [v for sublist in diffs_values for v in sublist]
  comparable = [
    v for v in diffs_values
    if isinstance(v, (int, float, np.number)) and math.isfinite(v) and v >= 0.0
  ]
  if not comparable:
    return None
  return (
    np.percentile(comparable, 0),
    np.percentile(comparable, 25),
    np.percentile(comparable, 50),
    np.percentile(comparable, 75),
    np.percentile(comparable, 95),
    np.min(comparable),
    np.max(comparable),
  )


def _summary(
  pipe_or_module: Union[
    DiffusionPipeline,
    torch.nn.Module,
  ],
  details: bool = False,
  logging: bool = True,
  **kwargs,
) -> CacheStats:
  """Collect cache/parallel/quantization stats for one module and optionally log them.

  Residual diff quantiles exclude negative sentinel markers (`-1.0`/`-2.0`) and non-finite values;
  when none remain the `Cache Steps` table is still printed with `-` placeholders in the diff columns
  so its first-column integer stays parseable. `cache_stats.residual_diffs` and `details=True` logs
  keep the raw recorded values. On a multi-stack transformer the transformer-level row still carries
  the last installed context's counters; per-stack rows carry each stack's own counters.

  :param pipe_or_module: Transformer module, pipeline or block container to read stats from.
  :param details: Whether to also log raw step and residual diff lists.
  :param logging: Whether to emit log lines for the collected stats.
  :param kwargs: Unused extra keyword arguments accepted for call-site compatibility.
  :returns: Populated `CacheStats` for the module.
  """
  cache_stats = CacheStats()

  # Get stats from transformer
  if not isinstance(pipe_or_module, torch.nn.Module):
    assert hasattr(pipe_or_module, "transformer")
    module = pipe_or_module.transformer
    cls_name = module.__class__.__name__
  else:
    module = pipe_or_module

  cls_name = module.__class__.__name__
  if isinstance(module, torch.nn.ModuleList):
    cls_name = module[0].__class__.__name__

  if hasattr(module, "_context_kwargs"):
    cache_options = module._context_kwargs
    cache_stats.cache_options = cache_options
    if logging:
      logger.info(f"\n🤗Cache Context Options: {cls_name}\n\n{cache_options}")
  else:
    if logging:
      logger.warning(f"Can't find Cache Context Options for: {cls_name}")

  if hasattr(module, "_parallelism_config"):
    parallelism_config: ParallelismConfig = module._parallelism_config
    cache_stats.parallelism_config = parallelism_config
    if logging:
      logger.info(f"\n🤖Parallelism Config: {cls_name}\n\n{parallelism_config.strify(True)}")
  else:
    if logging:
      logger.warning(f"Can't find Parallelism Config for: {cls_name}")

  if hasattr(module, "_quantize_config"):
    quantize_config: QuantizeConfig = module._quantize_config
    cache_stats.quantize_config = quantize_config
    if logging:
      logger.info(f"\n⚡️Quantization Config: {cls_name}: {quantize_config.strify()}")
  else:
    if logging:
      logger.warning(f"Can't find Quantization Config for: {cls_name}")

  if hasattr(module, "_cached_steps"):
    cached_steps: list[int] = module._cached_steps
    residual_diffs: dict[str, list | float] = dict(module._residual_diffs)
    accumulated_cached_steps = module._accumulated_cached_steps
    accumulated_executed_steps = module._accumulated_executed_steps
    accumulated_transformer_executed_steps = module._accumulated_transformer_executed_steps

    cache_stats.cached_steps = cached_steps
    cache_stats.residual_diffs = residual_diffs
    cache_stats.accumulated_cached_steps = accumulated_cached_steps
    cache_stats.accumulated_executed_steps = accumulated_executed_steps
    cache_stats.accumulated_transformer_executed_steps = accumulated_transformer_executed_steps

    if residual_diffs and logging:
      quantiles = _residual_diff_percentiles(residual_diffs)

      # WARN: The stats here may not be accurate if the force_refresh_step_hint and
      # force_refresh_step_policy are used, since the cache context will be reset
      # at the hint step and the stats will be accumulated from the hint step, which
      # may cause the len of cached_steps list and residual_diffs list not less than
      # the accumulated_cached_steps.

      logger.info(
        f"\n⚡️Cache Steps and Residual Diffs Statistics: {cls_name}, "
        f"Executed Steps: {accumulated_executed_steps}, "
        f"Transformer Executed Steps: {accumulated_transformer_executed_steps}\n", )

      logger.info(
        "| Cache Steps | Diffs P00 | Diffs P25 | Diffs P50 | Diffs P75 | Diffs P95 | Diffs Min | Diffs Max |",
      )
      logger.info(
        "|-------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|",
      )
      if quantiles is not None:
        q0, q1, q2, q3, q4, qmin, qmax = quantiles
        logger.info(
          f"| {accumulated_cached_steps:<11} | {round(q0, 3):<9} | {round(q1, 3):<9} "
          f"| {round(q2, 3):<9} | {round(q3, 3):<9} | {round(q4, 3):<9} "
          f"| {round(qmin, 3):<9} | {round(qmax, 3):<9} |", )
      else:
        logger.info(f"| {accumulated_cached_steps:<11} | {'-':<9} | {'-':<9} "
                    f"| {'-':<9} | {'-':<9} | {'-':<9} | {'-':<9} | {'-':<9} |")
        logger.info("No comparable residual diffs (excluding sentinels); showing '-' placeholders.")
      logger.info("")

      if details:
        logger.info(f"📚Cache Steps and Residual Diffs Details: {cls_name}\n")
        logger.info(f"Cache Steps: {accumulated_cached_steps}, {cached_steps}", )
        sys.stdout.flush()
        logger.info(f"Residual Diffs: {len(residual_diffs)}, {residual_diffs}", )
        sys.stdout.flush()

  if hasattr(module, "_cfg_cached_steps"):
    cfg_cached_steps: list[int] = module._cfg_cached_steps
    cfg_residual_diffs: dict[str, list | float] = dict(module._cfg_residual_diffs)
    cfg_accumulated_cached_steps = module._cfg_accumulated_cached_steps

    cache_stats.cfg_cached_steps = cfg_cached_steps
    cache_stats.cfg_residual_diffs = cfg_residual_diffs
    cache_stats.cfg_accumulated_cached_steps = cfg_accumulated_cached_steps

    if cfg_residual_diffs and logging:
      cfg_quantiles = _residual_diff_percentiles(cfg_residual_diffs)

      logger.info(f"\n⚡️CFG Cache Steps and Residual Diffs Statistics: {cls_name}\n")

      logger.info(
        "| CFG Cache Steps | Diffs P00 | Diffs P25 | Diffs P50 | Diffs P75 | Diffs P95 | Diffs Min | Diffs Max |"
      )
      logger.info(
        "|-----------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|"
      )
      if cfg_quantiles is not None:
        q0, q1, q2, q3, q4, qmin, qmax = cfg_quantiles
        logger.info(f"| {cfg_accumulated_cached_steps:<15} | {round(q0, 3):<9} | {round(q1, 3):<9} "
                    f"| {round(q2, 3):<9} | {round(q3, 3):<9} | {round(q4, 3):<9} "
                    f"| {round(qmin, 3):<9} | {round(qmax, 3):<9} |")
      else:
        logger.info(f"| {cfg_accumulated_cached_steps:<15} | {'-':<9} | {'-':<9} "
                    f"| {'-':<9} | {'-':<9} | {'-':<9} | {'-':<9} | {'-':<9} |")
        logger.info(
          "No comparable CFG residual diffs (excluding sentinels); showing '-' placeholders.")

      if details:
        logger.info(f"📚CFG Cache Steps and Residual Diffs Details: {cls_name}\n")
        logger.info(f"CFG Cache Steps: {cfg_accumulated_cached_steps}, {cfg_cached_steps}", )
        sys.stdout.flush()
        logger.info(f"CFG Residual Diffs: {len(cfg_residual_diffs)}, {cfg_residual_diffs}", )
        sys.stdout.flush()

  return cache_stats


def supported_matrix() -> str | None:
  try:
    from cache_dit.caching.block_adapters.block_registers import (
      BlockAdapterRegister, )

    _pipelines_supported_cache = BlockAdapterRegister.supported_pipelines()[1]
    _pipelines_supported_cache += [
      "LongCatVideo",  # not in diffusers, but supported
    ]
    from cache_dit.distributed.transformers.register import (
      ContextParallelismPlannerRegister, )

    _pipelines_supported_context_parallelism = (
      ContextParallelismPlannerRegister.supported_planners()[1])
    from cache_dit.distributed.transformers.register import (
      TensorParallelismPlannerRegister, )

    _pipelines_supported_tensor_parallelism = (
      TensorParallelismPlannerRegister.supported_planners()[1])
    # Add some special aliases since cp/tp planners use the name shortcut
    # of Transformer only.
    _pipelines_supported_context_parallelism += [
      "Wan",
      "LTX",
      "VisualCloze",
      "MiniMaxH3",
      "MiniMaxH3Image",
      "PImageOSS",
      "PH3Image",
      # Pika H3 Flex is a MiniMax-H3 trunk behind a different pipeline name; CP2 is measured
      # (`--parallel-config 'ulysses=N,ulysses_anything=true'`) and the packed-sequence split is
      # the H3 one.
      "PikaH3Flex",
      "KandinskyS2V",
    ]
    _pipelines_supported_tensor_parallelism += [
      "Wan",
      "VisualCloze",
      "MiniMaxH3",
      "MiniMaxH3Image",
      "PImageOSS",
      "PH3Image",
      "PikaH3Flex",
      # FastH3 has its own transformer planner (`FastH3Transformer3DModel`). Only the tensor axis is
      # listed: its VSA compression gate is per block and no context-parallel path has been verified.
      "FastH3",
      "KandinskyS2V",
    ]

    # Generate the supported matrix, markdown table format
    matrix_lines: List[str] = []
    header = "| Model | Cache  | CP | TP | Model | Cache  | CP | TP |"
    matrix_lines.append(header)
    matrix_lines.append("|:---|:---|:---|:---|:---|:---|:---|:---|")
    half = (len(_pipelines_supported_cache) + 1) // 2
    link = "https://github.com/vipshop/cache-dit/blob/main/examples/pipeline"
    for i in range(half):
      pipeline_left = _pipelines_supported_cache[i]
      cp_support_left = ("✅" if pipeline_left in _pipelines_supported_context_parallelism else "✖️")
      tp_support_left = ("✅" if pipeline_left in _pipelines_supported_tensor_parallelism else "✖️")
      if i + half < len(_pipelines_supported_cache):
        pipeline_right = _pipelines_supported_cache[i + half]
        cp_support_right = ("✅"
                            if pipeline_right in _pipelines_supported_context_parallelism else "✖️")
        tp_support_right = ("✅"
                            if pipeline_right in _pipelines_supported_tensor_parallelism else "✖️")
      else:
        pipeline_right = ""
        cp_support_right = ""
        tp_support_right = ""
      line = (f"| **🎉[{pipeline_left}]({link})** | ✅ | {cp_support_left} | {tp_support_left} "
              f"| **🎉[{pipeline_right}]({link})** | ✅ | {cp_support_right} | {tp_support_right} | ")
      matrix_lines.append(line)

    matrix_str = "\n".join(matrix_lines)

    logger.info("\nSupported Cache and Parallelism Matrix:\n")
    logger.info(matrix_str)
    return matrix_str
  except Exception:
    return None
