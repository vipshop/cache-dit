import copy
import dataclasses
import functools
import inspect
from contextlib import contextmanager, nullcontext

import torch
from typing import Any, Tuple, List, Union, Optional
from diffusers import DiffusionPipeline, ModelMixin
from .cache_types import CacheType
from .block_adapters import BlockAdapter
from .block_adapters import BlockAdapterRegister
from .cache_adapters import CachedAdapter
from .cache_contexts import DBCacheConfig
from .cache_contexts import CalibratorConfig
from .cache_contexts.cache_config import normalize_cache_mode
from .cache_contexts.cache_config import normalize_mask_policy
from .params_modifier import ParamsModifier
from ._auto_budget import auto_stack_budget_of, auto_stack_budget_scope
from ..distributed import ParallelismConfig
from ..distributed.config import validate_tp_compatibility
from ..distributed.dispatch import _enable_parallelism
from ..quantization import QuantizeConfig
from ..quantization import quantize
from ..utils import check_controlnet
from ..utils import parse_extra_modules
from ..utils import parse_text_encoder
from ..utils import is_pipeline
from ..utils import iter_transformer_modules
from ..utils import resolve_pipe
from ..logger import init_logger
from ..attention import set_attn_backend
from ..attention import AttnBackendSelector

logger = init_logger(__name__)


def _apply_cache_mode(cache_config: Optional[DBCacheConfig],
                      mode: Optional[str]) -> Optional[DBCacheConfig]:
  """Apply an explicit CLI/API override while preserving an unspecified mode.

  :param cache_config: Cache config that remains the sole runtime carrier of the mode.
  :param mode: Explicit mode override, or None to preserve a model-provided preset.
  :returns: The input config with any explicitly requested mode normalized.
  """
  if cache_config is None:
    if mode is not None:
      raise ValueError("cache mode requires caching to be enabled; pass a DBCacheConfig as well.")
    return None
  explicit_mode = normalize_cache_mode(mode)
  cache_config.mode = explicit_mode or normalize_cache_mode(cache_config.mode)
  return cache_config


def _replace_preserving_mask_provenance(cache_config: DBCacheConfig, **changes) -> DBCacheConfig:
  """Rebuild a cache config while keeping the non-field steps-mask provenance marker.

  `dataclasses.replace()` only copies dataclass fields, so the `_steps_mask_derived_policy` marker
  would be dropped and a policy-derived mask would then be treated as an explicit one.

  :param cache_config: Cache config to rebuild.
  :param changes: Field overrides forwarded to `dataclasses.replace`.
  :returns: The rebuilt config with the derived-policy marker restored.
  """

  derived_policy = getattr(cache_config, "_steps_mask_derived_policy", None)
  replaced = dataclasses.replace(cache_config, **changes)
  replaced._steps_mask_derived_policy = derived_policy
  return replaced


def _resolve_cache_type(value: Union[CacheType, str]) -> CacheType:
  """Resolve an explicit `cache_type` value strictly, never defaulting typos to `NONE`.

  :param value: A `CacheType` enum member or a case-insensitive string alias.
  :returns: The resolved `CacheType` member (`DBCache` or `NONE`).
  :raises ValueError: When `value` is neither a `CacheType` nor a recognized string alias.
  """
  if isinstance(value, CacheType):
    return value
  if isinstance(value, str):
    normalized = value.strip().upper()
    if normalized in ("NONE", "NO_CACHE", "NOCACHE", "NC"):
      return CacheType.NONE
    if normalized in ("DBCACHE", "DB_CACHE", "DUAL_BLOCK_CACHE", "DB"):
      return CacheType.DBCache
  raise ValueError(f"Unsupported cache_type value: {value!r}; expected a CacheType or one of "
                   "'DBCache'/'NONE' (or their aliases).")


def check_min_bn_blocks(
  transformers: List[torch.nn.Module],
  cache_config: Optional[DBCacheConfig],
  parallelism_config: ParallelismConfig,
) -> None:
  """Validate the planner-declared minimum of tail blocks against the cache config.

  A context-parallel planner that gathers a module output on the last block requires
  `Bn_compute_blocks >= 1`: the cached path only executes the tail blocks inside the Bn group, so
  with the `DBCacheConfig` default of 0 a cache hit never gathers and a computed step would subtract
  a local tensor from a gathered one. The planner advertises the requirement on the transformer
  (`_cp_requires_min_bn_blocks`) because it runs before the cache config is known.

  :param transformers: Transformers that were just parallelized.
  :param cache_config: Cache config in effect, or None.
  :param parallelism_config: Parallelism config that was applied.
  :raises ValueError: When the cache config uses fewer tail blocks than a planner requires.
  """
  if cache_config is None or not parallelism_config.cp_enabled():
    return

  for transformer in transformers:
    min_bn = getattr(transformer, "_cp_requires_min_bn_blocks", None)
    if min_bn is None:
      continue
    bn_compute_blocks = getattr(cache_config, "Bn_compute_blocks", 0) or 0
    if bn_compute_blocks < min_bn:
      raise ValueError(
        f"{transformer.__class__.__name__} context parallelism needs "
        f"`Bn_compute_blocks >= {min_bn}` (got {bn_compute_blocks}): the plan gathers a module "
        "output on the last block, which the cached path only executes inside the Bn group. Set "
        "`DBCacheConfig(Bn_compute_blocks=1)` or disable the cache.")


def _validate_tp_quantize_configs(
  pipe_or_adapter: Any,
  parallelism_config: Optional[ParallelismConfig],
  quantize_config: Optional[QuantizeConfig],
) -> None:
  if parallelism_config is None and quantize_config is None:
    return
  attached_mods = (BlockAdapter.flatten([
    pipe_or_adapter.transformer
  ]) if isinstance(pipe_or_adapter, BlockAdapter) and pipe_or_adapter.transformer is not None else
                   [mod for _, mod in iter_transformer_modules(pipe_or_adapter)])
  par_configs = [
    pc for pc in (
      parallelism_config,
      *(getattr(mod, "_parallelism_config", None) for mod in attached_mods),
    ) if isinstance(pc, ParallelismConfig) and (
      pc.tp_overlap or pc.tp_sequence_parallel or pc.tp_enabled())
  ]
  if not par_configs:
    return
  quant_types = {
    qt
    for qt in (
      getattr(quantize_config, "quant_type", None),
      *(getattr(getattr(mod, "_quantize_config", None), "quant_type", None)
        for mod in attached_mods),
    ) if isinstance(qt, str)
  }
  svdq_kwargs = (quantize_config.get_svdq_kwargs() if isinstance(quantize_config, QuantizeConfig)
                 and quantize_config.is_svdq() else {})
  svdq_offload = bool(
    svdq_kwargs.get("layerwise_offload") or svdq_kwargs.get("offload_quantized_layers_to_cpu"))
  svdq_few_shot = (
    isinstance(quantize_config, QuantizeConfig) and quantize_config.is_svdq_dq_few_shot()
    or any(getattr(mod, "_svdq_pending_quantization", False) for mod in attached_mods))
  for pc in par_configs:
    for qt in quant_types or ((None, ) if svdq_few_shot or svdq_offload else ()):
      validate_tp_compatibility(
        tp_overlap=pc.tp_overlap,
        tp_sequence_parallel=pc.tp_sequence_parallel,
        tp_size=pc.tp_size,
        ulysses_async=bool(pc.ulysses_async),
        quant_type=qt,
        offload_type=pc.ray_offload_type or ("svdq" if svdq_offload else None),
        svdq_few_shot=svdq_few_shot,
      )


def _preflight_online_quantize_targets(
  pipe_or_adapter: Any,
  quantize_config: QuantizeConfig,
) -> None:
  """Reject diffusers-quantized components before cache hooks or parallelism are installed.

  Mirrors the component selection of the quantization block below: every pipeline transformer when
  ``components_to_quantize`` is unset, otherwise the named components resolved through
  ``expand_configs``. Components missing from the pipeline are left to the existing missing-
  component error. cache-dit's own ``_is_quantized`` marker is ignored, so its repeat-quantization
  guard keeps working.

  :param pipe_or_adapter: Pipeline, adapter or transformer passed to ``enable_cache``.
  :param quantize_config: Validated quantization configuration.
  :raises ValueError: When a selected component was already quantized by diffusers.
  """

  from ..quantization.diffusers_guard import assert_not_diffusers_quantized

  if quantize_config.components_to_quantize is None:
    if isinstance(pipe_or_adapter, BlockAdapter) and pipe_or_adapter.transformer is not None:
      flattened = BlockAdapter.flatten(pipe_or_adapter.transformer)
      modules = flattened if isinstance(flattened, list) else [flattened]
      targets = [("transformer", module) for module in modules]
    else:
      targets = [(name or "transformer", module)
                 for name, module in iter_transformer_modules(pipe_or_adapter)]
    for name, module in targets:
      if isinstance(module, torch.nn.Module):
        assert_not_diffusers_quantized(module, component=name)
    return
  pipe = resolve_pipe(pipe_or_adapter)
  if pipe is None:
    return
  for config in QuantizeConfig.expand_configs(quantize_config):
    for requested in config.components_to_quantize or []:
      if isinstance(requested, torch.nn.Module):
        modules = [requested]
        label = getattr(requested, "_actual_module_name", None) or "component"
      elif not hasattr(pipe, requested):
        continue
      elif str(requested).lower() == "text_encoder":
        text_encoder, text_encoder_name = parse_text_encoder(pipe)
        modules = [text_encoder] if text_encoder is not None else []
        label = text_encoder_name or "text_encoder"
      else:
        modules = [getattr(pipe, requested)]
        label = str(requested)
      for module in modules:
        if isinstance(module, torch.nn.Module):
          assert_not_diffusers_quantized(module, component=label)


def _cfg_owned_transformers(pipe_or_adapter) -> list:
  """Transformers whose forward is owned by a CFG-parallel pipeline.

  A bare-transformer `BlockAdapter` wraps a `FakeDiffusionPipeline`, so
  `resolve_pipe` cannot reach the real CFG owner through it; the ownership
  marker on the transformer is the only reliable signal.

  :param pipe_or_adapter: Pipeline, adapter or transformer to inspect.
  :returns: Candidate transformers carrying the CFG ownership marker.
  """
  if isinstance(pipe_or_adapter, BlockAdapter):
    if pipe_or_adapter.transformer is None:
      return []
    candidates = BlockAdapter.flatten([pipe_or_adapter.transformer])
  else:
    candidates = [pipe_or_adapter]
  return [t for t in candidates if hasattr(t, "_cfg_parallel_only")]


def enable_cache(
  pipe_or_adapter: Union[
    DiffusionPipeline,
    BlockAdapter,
    torch.nn.Module,
    ModelMixin,
    None,
  ] = None,
  cache_config: Optional[DBCacheConfig] = None,
  calibrator_config: Optional[CalibratorConfig] = None,
  params_modifiers: Optional[Union[
    ParamsModifier,
    List[ParamsModifier],
    List[List[ParamsModifier]],
  ]] = None,
  parallelism_config: Optional[ParallelismConfig] = None,
  attention_backend: Optional[str] = None,
  quantize_config: Optional[QuantizeConfig] = None,
  **kwargs,
) -> Union[
    DiffusionPipeline,
    torch.nn.Module,
    ModelMixin,
    BlockAdapter,
]:
  """Enable cache acceleration for a pipeline, adapter, or transformer module.

  This is the main cache-dit entry point for wiring DBCache into a model. It can wrap a full
  `DiffusionPipeline`, a normalized `BlockAdapter`, or a transformer module directly, and it can
  optionally layer parallelism, attention-backend selection, and quantization on top of the cache
  hooks.

  When `parallelism_config.use_ray` is ``True`` the Ray wrapper is activated: worker actors
  own copies of the model and the main process proxies all forward calls through
  :class:`RayParallelEngine` or :class:`RayPipelineEngine`.  Cache hooks, native parallelism,
  and quantization are applied inside the workers via :func:`_enable_cache_impl`.

  Use `cache_config` to control the caching strategy itself. Detailed cache-policy fields such as
  warmup behavior, residual thresholds, or step masks are documented on `DBCacheConfig`.
  Calibrator-specific options belong on `calibrator_config`, and distributed
  execution options belong on `parallelism_config`.

  :param pipe_or_adapter: Pipeline, adapter, or transformer module to accelerate.
  :param cache_config: Cache configuration describing the runtime caching strategy. When omitted and
    no other optimization config is provided, a default `DBCacheConfig` is created.
  :param calibrator_config: Optional calibrator configuration used to augment the cache context.
  :param params_modifiers: Optional per-block cache-context overrides applied after the base config
    is loaded.
  :param parallelism_config: Optional parallelism configuration applied after cache hooks are
    installed.
  :param attention_backend: Optional attention backend override for non-parallel execution.
  :param quantize_config: Optional quantization configuration applied after parallelism (and after
    cache hooks unless cache installation is deferred by auto=True on a pipeline).
  :param kwargs: Deprecated cache-context keyword arguments kept for backward compatibility, and
    `residual_motion_scheduler`, the flow-matching scheduler Residual Motion reads sigmas from when
    caching a transformer without its pipeline. Also accepts `auto` (bool, default False): discover
    the block stacks and forward pattern by probing the transformer on the first inference instead
    of using a registered adapter; and `probe_fake` (bool, default True): whether that probe runs
    under FakeTensorMode. Pass `probe_fake=False` for a transformer whose forward derives shapes
    from tensor values (Qwen-Image-2.1 uses `img_mask` to derive `repeat_interleave` lengths),
    which fake tensors cannot represent; the probe then runs a real forward. Meta-device weights,
    attached layerwise/accelerator offload hooks and AdaLN plan caching force a real probe
    automatically. `mode` selects `v1` (the non-auto default), `stacks`, `v2` or `block`; auto
    cache defaults to `v2` when mode is omitted. `stacks_policy` (`all` by default, or `longest`) and `min_stack_blocks`
    (default 4,
    0 disables) control which discovered stacks get cached: under `all`, short stacks below the
    threshold are skipped in a multi-stack transformer unless every stack is short or the stack is
    named through `include_blocks_names` (`exclude_blocks_names` removes a stack instead of keeping
    it); under `longest`, the cache v2 one-block filter still applies before the longest remaining
    stack is chosen. Specifying mode without a cache config
    creates a default `DBCacheConfig` even when parallelism, attention or quantization options
    are also present. `cache_type` (`CacheType` or str) selects `"DBCache"` or `NONE` without needing a
    `DBCacheConfig`: `NONE` skips enabling cache on this call (it does not disable an already-cached
    target, does not normalize a `BlockAdapter` by itself, and does not block other optimization
    configs), while conflicting `mode`/`cache_config`/`calibrator_config`/`params_modifiers`/
    deprecated cache or TaylorSeer kwargs/`residual_motion_scheduler`/`auto=True` or unknown values
    raise `ValueError`. Note `DBCacheConfig(cache_type=NONE)` itself is still rejected.
  :returns: The object that was passed in, with cache-dit hooks and optional optimizations applied.
    A single transformer module comes back as that module. `auto=True` on a pipeline still returns
    that pipeline, but `BlockAdapter(auto=True)` returns the probed, normalized `AutoBlockAdapter`
    instead, because the caller's own adapter stays empty.

  Calling it again with the same mode on a pipeline that is already cached changes nothing: the
  cache keeps running the configuration it was enabled with and logs a warning. Requesting a
  different mode raises;
  release the pipeline with `disable_cache(pipe)` first. A v1 PatchFunctor rewrites the model in
  place and is irreversible, so recreate the model if you need its unpatched surface back.

  Example::

    >>> import cache_dit
    >>> from diffusers import DiffusionPipeline
    >>> pipe = DiffusionPipeline.from_pretrained("Qwen/Qwen-Image")
    >>> pipe = cache_dit.enable_cache(pipe)
    >>> output = pipe(...)
    >>> stats = cache_dit.summary(pipe)
  """
  ray_enabled = isinstance(parallelism_config, ParallelismConfig) and parallelism_config.use_ray
  if ray_enabled:
    _validate_tp_quantize_configs(pipe_or_adapter, parallelism_config, quantize_config)
  auto = kwargs.pop("auto", False)
  probe_fake = kwargs.pop("probe_fake", True)
  cache_mode = kwargs.pop("mode", None)
  cache_type_kwarg = kwargs.get("cache_type")
  if (cache_type_kwarg is not None and _resolve_cache_type(cache_type_kwarg) == CacheType.NONE
      and cache_mode is not None):
    raise ValueError("cache_type=NONE cannot be combined with an explicit `mode`; omit `mode`.")
  if cache_config is None and cache_mode is not None:
    cache_config = DBCacheConfig()
  if cache_config is not None and (
    (isinstance(parallelism_config, ParallelismConfig) and parallelism_config.cfg_enabled()) or
      getattr(resolve_pipe(pipe_or_adapter), "_cache_dit_cfg_parallel_handle", None) is not None):
    cache_config = _replace_preserving_mask_provenance(cache_config)
  cache_config = _apply_cache_mode(cache_config, cache_mode)
  # Stack selection for the probe, forwarded through the Ray ctx as well.
  auto_probe_kwargs = {
    name: kwargs.pop(name)
    for name in ("include_blocks_names", "exclude_blocks_names", "stacks_policy",
                 "min_stack_blocks") if name in kwargs
  }

  if auto and cache_config is None and (parallelism_config is not None or attention_backend
                                        is not None or quantize_config is not None):
    # The guard lives here as well as in `_enable_cache_impl` so the Ray path fails on the driver
    # with a readable message instead of only inside a worker actor.
    raise ValueError("auto=True discovers the block stacks for the cache, so it needs a "
                     "cache_config. Pass one (e.g. `cache_config=DBCacheConfig()`), or drop "
                     "auto=True to apply only parallelism, the attention backend or quantization.")

  if not ray_enabled and isinstance(
      parallelism_config, ParallelismConfig) and parallelism_config.ray_transfer_fn is not None:
    logger.warning("ray_transfer_fn is set but use_ray=False; the function will be ignored. "
                   "Set use_ray=True to enable Ray-managed workers with the init function.")
  if pipe_or_adapter is None:
    if not (ray_enabled and parallelism_config.ray_transfer_fn is not None):
      raise ValueError(
        "pipe_or_adapter can only be None when use_ray=True and ray_transfer_fn is set.")

  if ray_enabled:
    # BlockAdapter is not supported currently in Ray wrapper.
    assert not isinstance(pipe_or_adapter, BlockAdapter), \
      "BlockAdapter is not supported in Ray wrapper currently."

    return _enable_cache_with_ray_impl(
      pipe_or_adapter,
      cache_config=cache_config,
      calibrator_config=calibrator_config,
      params_modifiers=params_modifiers,
      parallelism_config=parallelism_config,
      attention_backend=attention_backend,
      quantize_config=quantize_config,
      auto=auto,
      probe_fake=probe_fake,
      **auto_probe_kwargs,
      **kwargs,
    )

  return _enable_cache_impl(
    pipe_or_adapter,
    cache_config=cache_config,
    calibrator_config=calibrator_config,
    params_modifiers=params_modifiers,
    parallelism_config=parallelism_config,
    attention_backend=attention_backend,
    quantize_config=quantize_config,
    auto=auto,
    probe_fake=probe_fake,
    **auto_probe_kwargs,
    **kwargs,
  )


@contextmanager
def _published_parallel_axes(parallelism_config):
  """Publish the axes this call asks for while a registered adapter decides its v2 contract.

  :param parallelism_config: Config passed to `enable_cache`, or None.
  :returns: A context manager restoring the previous publication on exit.
  """

  from .parallel_request import axes_of, reset_requested_parallel_axes, set_requested_parallel_axes

  token = set_requested_parallel_axes(axes_of(parallelism_config))
  try:
    yield
  finally:
    reset_requested_parallel_axes(token)


def _publishes_parallel_axes(fn):
  """Wrap `fn` so the requested axes are published while it runs.

  Both `enable_cache` and the Ray worker reach `_enable_cache_impl`, and a registered adapter reads
  the requested axes when it is built. Publishing here covers both entry points.

  :param fn: Function taking `parallelism_config` as a parameter.
  :returns: Wrapped function that publishes the axes for the duration of the call.
  """

  signature = inspect.signature(fn)

  @functools.wraps(fn)
  def wrapper(*args, **kwargs):
    parallelism_config = signature.bind_partial(*args, **kwargs).arguments.get("parallelism_config")
    with _published_parallel_axes(parallelism_config):
      return fn(*args, **kwargs)

  return wrapper


def _validate_auto_precision_plan_path(quantize_config: QuantizeConfig) -> None:
  """Check driver-side plan readability; the same path must also be visible to all workers."""
  from pathlib import Path

  plan_path = quantize_config.get_auto_precision().get("plan_path")
  if plan_path is not None:
    try:
      with Path(plan_path).expanduser().open("rb"):
        pass
    except OSError as exc:
      raise ValueError(f"auto_precision plan_path is not readable on the Ray driver: "
                       f"{plan_path!r}: {exc}") from exc


def _validate_ray_quantize_config_serializable(quantize_config: QuantizeConfig) -> None:
  """Preflight cloudpickle serialization of a Ray quantize config before actor launch.

  :param quantize_config: Quantization config scheduled to run inside Ray workers.
  """
  from ray import cloudpickle

  _validate_auto_precision_plan_path(quantize_config)
  try:
    cloudpickle.dumps(quantize_config)
  except Exception as exc:
    raise ValueError("quantize_config passed to Ray must be cloudpickle-serializable "
                     "(calibrate_fn/filter_fn/auto_precision.calibration_fn closures cannot "
                     "capture open file handles, locks, or CUDA streams): "
                     f"{exc}") from exc


def _enable_cache_with_ray_impl(
  pipe_or_adapter: Union[
    DiffusionPipeline,
    torch.nn.Module,
    ModelMixin,
    None,
  ] = None,
  cache_config: Optional[DBCacheConfig] = None,
  calibrator_config: Optional[CalibratorConfig] = None,
  params_modifiers: Optional[Union[
    ParamsModifier,
    List[ParamsModifier],
    List[List[ParamsModifier]],
  ]] = None,
  parallelism_config: Optional[ParallelismConfig] = None,
  attention_backend: Optional[str] = None,
  quantize_config: Optional[QuantizeConfig] = None,
  **kwargs,
) -> Union[
    DiffusionPipeline,
    torch.nn.Module,
    ModelMixin,
]:
  """Internal: Ray-path passthrough — packages configs and delegates to Ray wrappers.

  All preprocessing (deprecated params, default configs, calibrator setup,
  attention backend resolution, parallelism tuning, quantization) is deferred to
  :func:`_enable_cache_impl` running inside each Ray worker.
  """
  # Soft check: only trigger the ray import when entering the Ray path.
  try:
    import ray  # noqa: F401
  except ImportError as exc:
    raise ImportError("Ray wrapper requires ray. Install it with `pip install ray` or "
                      "`pip install cache-dit[ray]`.") from exc

  if attention_backend is not None:
    parallelism_config.attention_backend = attention_backend

  ctx = {}
  if cache_config is not None:
    ctx["cache_config"] = cache_config
  if calibrator_config is not None:
    ctx["calibrator_config"] = calibrator_config
  if params_modifiers is not None:
    ctx["params_modifiers"] = params_modifiers
  # `auto` and `probe_fake` travel through the kwargs, so they reach the worker unchanged.
  ctx.update(kwargs)
  if not ctx.get("auto", False):
    # Defaults for the deferred probe must not turn an otherwise empty context into a truthy one:
    # quantization-only Ray calls historically pass `cache_context_kwargs=None` to the engine.
    for name in ("auto", "probe_fake", "stacks_policy", "min_stack_blocks", "include_blocks_names",
                 "exclude_blocks_names"):
      ctx.pop(name, None)

  ray_kwargs = copy.deepcopy(ctx) if ctx else None
  if quantize_config is not None:
    _validate_ray_quantize_config_serializable(quantize_config)
  ray_qconfig = copy.deepcopy(quantize_config) if quantize_config is not None else None
  if ray_qconfig is not None:
    if getattr(ray_qconfig, "calibrate_fn", None) is not None:
      logger.warning(
        "[Ray] quantize_config.calibrate_fn is executed symmetrically on every Ray worker/rank; "
        "its return value is ignored and activation statistics are collected by hooks during "
        "forward. Do not restrict forward to rank 0 inside calibrate_fn (TP/CP collectives would "
        "deadlock).")
    if ray_qconfig.get_auto_precision().get("calibration_fn") is not None:
      logger.warning(
        "[Ray] quantize_config.auto_precision.calibration_fn is executed symmetrically on every "
        "Ray worker/rank. Keep inputs and forward calls symmetric across ranks; rank-0-only "
        "calibration can deadlock TP/CP collectives and independent rank-local plans are not "
        "supported.")

  from ..ray import enable_ray_parallelism

  return enable_ray_parallelism(
    pipe_or_adapter,
    parallelism_config,
    cache_context_kwargs=ray_kwargs,
    quantize_config=ray_qconfig,
  )


@_publishes_parallel_axes
def _enable_cache_impl(
  # DiffusionPipeline or BlockAdapter
  pipe_or_adapter: Union[
    DiffusionPipeline,
    BlockAdapter,
    # Transformer-only
    torch.nn.Module,
    ModelMixin,
  ],
  # BasicCacheConfig, DBCacheConfig, etc.
  cache_config: Optional[DBCacheConfig] = None,
  # Calibrator config: TaylorSeerCalibratorConfig, etc.
  calibrator_config: Optional[CalibratorConfig] = None,
  # Modify cache context params for specific blocks.
  params_modifiers: Optional[Union[
    ParamsModifier,
    List[ParamsModifier],
    List[List[ParamsModifier]],
  ]] = None,
  # Config for Parallelism
  parallelism_config: Optional[ParallelismConfig] = None,
  # Allow set custom attention backend for non-parallelism case
  attention_backend: Optional[str] = None,
  # Quantize config
  quantize_config: Optional[QuantizeConfig] = None,
  # Other cache context kwargs: Deprecated cache kwargs, plus `auto` and `probe_fake`.
  **kwargs,
) -> Union[
    DiffusionPipeline,
    # Transformer-only
    torch.nn.Module,
    ModelMixin,
    BlockAdapter,
]:
  """Enable cache acceleration for a pipeline, adapter, or transformer module.

  This is the main cache-dit entry point for wiring DBCache into a model. It can wrap a full
  `DiffusionPipeline`, a normalized `BlockAdapter`, or a transformer module directly, and it can
  optionally layer parallelism, attention-backend selection, and quantization on top of the cache
  hooks.

  Use `cache_config` to control the caching strategy itself. Detailed cache-policy fields such as
  warmup behavior, residual thresholds, or step masks are documented on `DBCacheConfig`.
  Calibrator-specific options belong on `calibrator_config`, and distributed
  execution options belong on `parallelism_config`.

  :param pipe_or_adapter: Pipeline, adapter, or transformer module to accelerate.
  :param cache_config: Cache configuration describing the runtime caching strategy. When omitted and
    no other optimization config is provided, a default `DBCacheConfig` is created.
  :param calibrator_config: Optional calibrator configuration used to augment the cache context.
  :param params_modifiers: Optional per-block cache-context overrides applied after the base config
    is loaded.
  :param parallelism_config: Optional parallelism configuration applied after cache hooks are
    installed.
  :param attention_backend: Optional attention backend override for non-parallel execution.
  :param quantize_config: Optional quantization configuration applied after parallelism (and after
    cache hooks unless cache installation is deferred by auto=True on a pipeline).
  :param kwargs: Deprecated cache-context keyword arguments kept for backward compatibility. Also
    accepts `auto` (bool, default False): discover the block stacks and forward pattern by probing
    the transformer on the first inference instead of using a registered adapter; and `probe_fake`
    (bool, default True): whether that probe runs under FakeTensorMode. Pass `probe_fake=False` for
    value-dependent forwards (Qwen-Image-2.1 derives `repeat_interleave` lengths from `img_mask`),
    which fake tensors cannot represent; the probe then runs a real forward. `stacks_policy`
    (`all` by default, or `longest`) and `min_stack_blocks` (default 4, 0 disables) control which
    discovered stacks get cached; `include_blocks_names` / `exclude_blocks_names` override the
    automatic selection. `cache_type` (`CacheType` or str) selects `DBCache` or `NONE` explicitly;
    `NONE` skips cache wiring on this call while leaving non-cache optimization configs applicable
    (it does not disable an already-cached target or normalize a `BlockAdapter` by itself), and
    conflicting `mode`/`cache_config`/`calibrator_config`/`params_modifiers`/deprecated cache or
    TaylorSeer kwargs/`residual_motion_scheduler`/`auto=True` or unknown values raise `ValueError`.

  Calling it again with the same mode on a pipeline that is already cached changes nothing: the
  cache keeps running the configuration it was enabled with and logs a warning. Requesting a
  different mode raises;
  release the pipeline with `disable_cache(pipe)` first. A v1 PatchFunctor rewrites the model in
  place and is irreversible, so recreate the model if you need its unpatched surface back.

  Example::

    >>> import cache_dit
    >>> from diffusers import DiffusionPipeline
    >>> pipe = DiffusionPipeline.from_pretrained("Qwen/Qwen-Image")
    >>> pipe = cache_dit.enable_cache(pipe)
    >>> output = pipe(...)
    >>> stats = cache_dit.summary(pipe)
  """
  cfg_parallel = isinstance(parallelism_config,
                            ParallelismConfig) and parallelism_config.cfg_enabled()
  existing_pipe = resolve_pipe(pipe_or_adapter)
  active_cfg = getattr(existing_pipe, "_cache_dit_cfg_parallel_handle", None)
  if active_cfg is not None and parallelism_config is not None:
    raise ValueError("CFG parallelism is already enabled; disable it before re-enabling.")
  if active_cfg is None and _cfg_owned_transformers(pipe_or_adapter):
    raise ValueError("Enable caching on the CFG-parallel pipeline, not its transformer.")
  if parallelism_config is not None:
    candidates = ([pipe_or_adapter] if isinstance(pipe_or_adapter, torch.nn.Module) else
                  [getattr(existing_pipe, name, None) for name in ("transformer", "transformer_2")])
    for transformer in candidates:
      if (getattr(transformer, "_cache_dit_preserve_model_parallel", False)
          and getattr(transformer, "_parallelism_config", None) is not parallelism_config):
        raise ValueError(
          "This pipeline retains CP/TP parameters and hooks. Reuse its original ParallelismConfig or reload the pipeline."
        )
  if cfg_parallel or active_cfg is not None:
    from ..distributed.cfg_parallel import validate_cfg_cache_config, validate_cfg_parallel_pipeline

    # Deferred probing replaces the pipeline call wrapper during the first inference.
    # CFG also owns that wrapper and captures conditions before that forward runs.
    if (kwargs.get("auto", False) or getattr(pipe_or_adapter, "auto", False)
        or getattr(pipe_or_adapter, "_deferred_transformer", None) is not None):
      raise ValueError("CFG parallelism does not currently support auto=True block probing; "
                       "use a registered or explicit BlockAdapter.")

    # Validate before cache hooks or caller-owned configuration are changed.
    if cfg_parallel:
      validate_cfg_parallel_pipeline(existing_pipe, parallelism_config)
    modifiers = params_modifiers
    if isinstance(pipe_or_adapter, BlockAdapter) and pipe_or_adapter.params_modifiers is not None:
      modifiers = pipe_or_adapter.params_modifiers
    if modifiers is not None:
      for modifier in BlockAdapter.flatten([modifiers]):
        modifier_cache = modifier._context_kwargs.get("cache_config")
        if modifier_cache is not None:
          validate_cfg_cache_config(modifier_cache)
        if modifier_cache is not None and modifier_cache.enable_separate_cfg is True:
          raise ValueError("CFG-parallel cache modifiers must not enable separate-CFG "
                           "forward counting; each rank executes one branch per step.")

  # Precheck for TP and quantization configuration compatibility
  _validate_tp_quantize_configs(pipe_or_adapter, parallelism_config, quantize_config)
  auto = kwargs.pop("auto", False)
  probe_fake = kwargs.pop("probe_fake", True)
  cache_mode = kwargs.pop("mode", None)
  # Stack selection for the probe, e.g. `exclude_blocks_names=["token_refiner.refiner_blocks"]`.
  auto_probe_kwargs = {
    name: kwargs.pop(name)
    for name in ("include_blocks_names", "exclude_blocks_names", "stacks_policy",
                 "min_stack_blocks") if name in kwargs
  }
  # NOTE: Deprecated cache config params. These parameters are now retained
  # for backward compatibility but will be removed in the future.
  deprecated_kwargs = {
    "Fn_compute_blocks": kwargs.get("Fn_compute_blocks", None),
    "Bn_compute_blocks": kwargs.get("Bn_compute_blocks", None),
    "max_warmup_steps": kwargs.get("max_warmup_steps", None),
    "max_cached_steps": kwargs.get("max_cached_steps", None),
    "max_continuous_cached_steps": kwargs.get("max_continuous_cached_steps", None),
    "residual_diff_threshold": kwargs.get("residual_diff_threshold", None),
    "enable_separate_cfg": kwargs.get("enable_separate_cfg", None),
    "cfg_compute_first": kwargs.get("cfg_compute_first", None),
    "cfg_diff_compute_separate": kwargs.get("cfg_diff_compute_separate", None),
  }

  deprecated_kwargs = {k: v for k, v in deprecated_kwargs.items() if v is not None}

  cache_type_kwarg = kwargs.pop("cache_type", None)
  resolved_cache_type = _resolve_cache_type(
    cache_type_kwarg) if cache_type_kwarg is not None else None
  skip_cache = False
  if resolved_cache_type == CacheType.NONE:
    if cache_mode is not None:
      raise ValueError("cache_type=NONE cannot be combined with an explicit `mode`; omit `mode`.")
    if cache_config is not None and _resolve_cache_type(cache_config.cache_type) != CacheType.NONE:
      raise ValueError(
        "cache_type=NONE conflicts with the cache_type in `cache_config`; pass only one.")
    if calibrator_config is not None:
      raise ValueError("cache_type=NONE cannot be combined with `calibrator_config`.")
    if params_modifiers is not None:
      raise ValueError("cache_type=NONE cannot be combined with `params_modifiers`.")
    if deprecated_kwargs:
      raise ValueError("cache_type=NONE cannot be combined with deprecated cache kwargs: "
                       f"{sorted(deprecated_kwargs)}.")
    taylorseer_kwargs = [
      k for k in ("enable_taylorseer", "enable_encoder_taylorseer", "taylorseer_cache_type",
                  "taylorseer_order") if kwargs.get(k) is not None
    ]
    if taylorseer_kwargs:
      raise ValueError("cache_type=NONE cannot be combined with deprecated TaylorSeer kwargs: "
                       f"{sorted(taylorseer_kwargs)}.")
    if kwargs.get("residual_motion_scheduler") is not None:
      raise ValueError("cache_type=NONE cannot be combined with `residual_motion_scheduler`.")
    if not isinstance(
        pipe_or_adapter,
      (DiffusionPipeline, BlockAdapter, torch.nn.Module, ModelMixin),
    ) and not is_pipeline(pipe_or_adapter):
      raise ValueError(f"type: {type(pipe_or_adapter)} is not valid, "
                       "Please pass DiffusionPipeline or BlockAdapter"
                       "for the 1's position param: pipe_or_adapter")
    skip_cache = True
    cache_config = None

  if not skip_cache and cache_config is None:
    # Allow empty cache_config when other optimization configs are provided, but set a default
    # DBCacheConfig only when all other optimization configs are None or cache is explicitly asked for.
    if (resolved_cache_type == CacheType.DBCache
        or (parallelism_config is None and attention_backend is None and quantize_config is None)):
      logger.info("cache_config is None, using default DBCacheConfig")
      cache_config = DBCacheConfig()

  if resolved_cache_type == CacheType.DBCache and cache_config is not None:
    if _resolve_cache_type(cache_config.cache_type) != CacheType.DBCache:
      raise ValueError("cache_type=DBCache conflicts with the cache_type in `cache_config`.")

  cache_config = _apply_cache_mode(cache_config, cache_mode)

  # Collect cache context kwargs
  context_kwargs = {}
  # What the caller passed, kept so the auto path can hand it back: `enable_cache` must return the
  # object it was given, because callers do `pipe = cache_dit.enable_cache(pipe, ...)` and then
  # call it, while a `BlockAdapter` is a plain dataclass with no `__call__`. Declared here rather
  # than in the cache branch below, which is skipped when `cache_config` is None.
  auto_return = None
  # What the caller passed, kept so the attention-backend selector can read a real device off it:
  # the auto path swaps in an adapter, which has neither `.device` nor `.parameters()`.
  auto_input = None

  if deprecated_kwargs:
    logger.warning("Manually settup DBCache context without DBCacheConfig is "
                   "deprecated and will be removed in the future, please use "
                   "`cache_config` parameter instead!")
    if cache_config is not None:
      cache_config.update(**deprecated_kwargs)
    else:
      cache_config = DBCacheConfig(**deprecated_kwargs)

  if cache_config is not None:
    if cfg_parallel or active_cfg is not None:
      validate_cfg_cache_config(cache_config)
      # A CFG rank executes only one branch per denoising step. Keep the
      # caller's config unchanged, including deprecated override handling.
      cache_config = _replace_preserving_mask_provenance(cache_config, enable_separate_cfg=False)
    context_kwargs["cache_config"] = cache_config

  # `auto` only means something together with a cache config: the probe discovers the block stacks
  # the cache wraps. Without one the branch below is never reached, so `auto=True` would silently do
  # nothing at all -- refuse instead of degrading.
  auto_requested = auto or (isinstance(pipe_or_adapter, BlockAdapter) and pipe_or_adapter.auto)
  if auto_requested and cache_config is None:
    raise ValueError("auto=True discovers the block stacks for the cache, so it needs a "
                     "cache_config. Pass one (e.g. `cache_config=DBCacheConfig()`), or drop "
                     "auto=True to apply only parallelism, the attention backend or quantization.")

  # NOTE: Deprecated taylorseer params. These parameters are now retained
  # for backward compatibility but will be removed in the future.
  if cache_config is not None and (kwargs.get("enable_taylorseer", None) is not None
                                   or kwargs.get("enable_encoder_taylorseer", None) is not None):
    logger.warning("Manually settup TaylorSeer calibrator without TaylorSeerCalibratorConfig is "
                   "deprecated and will be removed in the future, please use "
                   "`calibrator_config` parameter instead!")
    from .cache_contexts.calibrators import TaylorSeerCalibratorConfig

    # This config is final, so a switch that was not passed, or passed as `None`, means off. Left
    # as `None` it would read as a `reset()` fragment, which `enable_cache` refuses.
    calibrator_config = TaylorSeerCalibratorConfig(
      enable_calibrator=kwargs.get("enable_taylorseer") or False,
      enable_encoder_calibrator=kwargs.get("enable_encoder_taylorseer") or False,
      calibrator_cache_type=kwargs.get("taylorseer_cache_type", "residual"),
      taylorseer_order=kwargs.get("taylorseer_order", 1),
    )

  if calibrator_config is not None:
    context_kwargs["calibrator_config"] = calibrator_config

  if (residual_motion_scheduler := kwargs.get("residual_motion_scheduler", None)) is not None:
    # Transformer-only callers pass the scheduler whose sigmas Residual Motion extrapolates in.
    context_kwargs["residual_motion_scheduler"] = residual_motion_scheduler

  if params_modifiers is not None:
    context_kwargs["params_modifiers"] = params_modifiers

  if quantize_config is not None:
    if not isinstance(quantize_config, QuantizeConfig):
      raise TypeError("quantize_config should be of type QuantizeConfig.")
    _preflight_online_quantize_targets(pipe_or_adapter, quantize_config)

  if cfg_parallel:
    parallelism_config._maybe_init_cfg_meshes()

  if cache_config is not None:
    # Both spellings of "discover the blocks for me" end up as a deferred AutoBlockAdapter:
    # `enable_cache(..., auto=True)`, and the legacy `BlockAdapter(auto=True)`. The legacy
    # prefix-based selection in `CachedAdapter.cachify` stays in place but is no longer reached
    # from here, so `cache_adapter.py` is untouched for every other caller.
    if auto_requested:
      from .block_adapters.auto_block_adapters import AutoBlockAdapter

      budget_modifiers = (
        pipe_or_adapter.params_modifiers if isinstance(pipe_or_adapter, BlockAdapter)
        and getattr(pipe_or_adapter, "params_modifiers", None) is not None else params_modifiers)
      with auto_stack_budget_scope(auto_stack_budget_of(cache_config, budget_modifiers)):
        if not isinstance(pipe_or_adapter,
                          BlockAdapter) and BlockAdapterRegister.is_supported(pipe_or_adapter):
          # `auto` deliberately bypasses the registry, so a registered adapter's `patch_functor`,
          # `dummy_blocks_names` and hand-picked `blocks` are dropped. Say so instead of letting the
          # output drift silently. Under v2 the registered `v2_contract` / `v2_normalization` are
          # re-read once the probe has described the loop, so those are not part of the warning.
          logger.warning(
            f"auto=True bypasses the registered BlockAdapter for "
            f"{pipe_or_adapter.__class__.__name__}: its patch functor, dummy blocks and "
            "block selection are not applied (a parallel planner may still install the "
            "model's legacy functor). Drop auto=True to use it.")
        if isinstance(pipe_or_adapter, BlockAdapter):
          # A caller that builds the adapter itself inspects it as soon as `enable_cache` returns
          # (xDiT reads `transformer._context_manager` right away), so the hooks have to be in place
          # by then. Deferring is only safe when the caller holds a pipeline and calls it later.
          auto_input = resolve_pipe(pipe_or_adapter) or getattr(pipe_or_adapter, "transformer",
                                                                None)
          from_legacy_kwargs = dict(auto_probe_kwargs)
          from_legacy_mode = cache_config.mode
          if isinstance(pipe_or_adapter, AutoBlockAdapter):
            # Re-probing an already constructed `AutoBlockAdapter` with `auto=True` must not drop
            # its stack selection options or silently override its probed `cache_mode`.
            for name in ("include_blocks_names", "exclude_blocks_names", "stacks_policy",
                         "min_stack_blocks"):
              if name not in from_legacy_kwargs and getattr(pipe_or_adapter, name,
                                                            None) is not None:
                from_legacy_kwargs[name] = getattr(pipe_or_adapter, name)
            adapter_mode = normalize_cache_mode(getattr(pipe_or_adapter, "cache_mode", None))
            requested_mode = normalize_cache_mode(cache_mode) or normalize_cache_mode(
              cache_config.mode)
            if (adapter_mode is not None and requested_mode is not None
                and adapter_mode != requested_mode):
              raise ValueError(f"AutoBlockAdapter was probed for cache mode '{adapter_mode}' "
                               f"but enable_cache requested '{requested_mode}'.")
            from_legacy_mode = requested_mode or adapter_mode or cache_config.mode
          pipe_or_adapter = AutoBlockAdapter.from_legacy(pipe_or_adapter,
                                                         probe_now=True,
                                                         probe_fake=probe_fake,
                                                         cache_mode=from_legacy_mode,
                                                         **from_legacy_kwargs)
          # An adapter is not callable, so handing back the probed one is what the caller needs:
          # `main` returned the populated, normalized adapter and `disable_cache` asserts on it.
          auto_return = None
        else:
          auto_input = auto_return = pipe_or_adapter
          pipe_or_adapter = AutoBlockAdapter.from_pipe(pipe_or_adapter,
                                                       probe_fake=probe_fake,
                                                       cache_mode=cache_config.mode,
                                                       **auto_probe_kwargs)
          if getattr(pipe_or_adapter, "transformer", None) is None:
            # No denoising transformer to probe: `cachify` would only warn and install nothing, which
            # is a silent no-op rather than a failure.
            raise ValueError(f"{pipe_or_adapter.pipe.__class__.__name__} exposes no denoising "
                             "transformer ('transformer' / 'transformer_ref'), so there is nothing "
                             "to probe. Set the block adapter manually.")
          if (getattr(pipe_or_adapter, "_deferred_transformer", None) is not None
              and (parallelism_config is not None or quantize_config is not None)):
            logger.warning("auto=True probes on the first inference, i.e. after parallelism and "
                           "quantization have been applied. If the probe fails, set the block "
                           "adapter manually.")

    from .block_adapters.auto_block_adapters import AutoBlockAdapter
    from .parallel_request import requested_parallel_axes

    if isinstance(pipe_or_adapter, AutoBlockAdapter):
      if (getattr(pipe_or_adapter, "_deferred_transformer", None) is not None
          and getattr(pipe_or_adapter, "_auto_stack_budget", None) is None):
        budget_modifiers = (pipe_or_adapter.params_modifiers if getattr(
          pipe_or_adapter, "params_modifiers", None) is not None else params_modifiers)
        pipe_or_adapter._auto_stack_budget = auto_stack_budget_of(cache_config, budget_modifiers)
      axes = requested_parallel_axes()
      if getattr(pipe_or_adapter, "_requested_parallel_axes", None) != axes:
        pipe_or_adapter._requested_parallel_axes = axes
        if (getattr(pipe_or_adapter, "_deferred_transformer", None) is None
            and getattr(pipe_or_adapter, "blocks", None) is not None
            and (normalize_cache_mode(cache_config.mode)
                 or normalize_cache_mode(pipe_or_adapter.cache_mode) or "v2") == "v2"):
          # An adapter probed before `enable_cache` did not see these axes; re-read the registered
          # contract now that they are known, before cache assembly applies a normalization recipe.
          pipe_or_adapter._inherit_registry_contract(pipe_or_adapter._resolve_transformers())

    if isinstance(
        pipe_or_adapter,
      (DiffusionPipeline, BlockAdapter, torch.nn.Module, ModelMixin),
    ) or is_pipeline(pipe_or_adapter):
      # A deferred AutoBlockAdapter has no blocks yet, so nothing can be installed here. It goes
      # through `AutoCacheAdapter`, which probes on the first inference and then applies the cache.
      # `CachedAdapter` stays untouched for every other caller.
      if getattr(pipe_or_adapter, "_deferred_transformer", None) is not None:
        from .cache_adapters.auto_cache_adapter import AutoCacheAdapter

        AutoCacheAdapter.apply(
          pipe_or_adapter,
          **context_kwargs,
        )
      else:
        # CFG must stay outside DBCache so the replay does not count as a
        # second model execution. Keep the same meshes and control group.
        with active_cfg.install_cache() if active_cfg is not None else nullcontext():
          pipe_or_adapter = CachedAdapter.apply(
            pipe_or_adapter,
            **context_kwargs,
          )
    else:
      raise ValueError(f"type: {type(pipe_or_adapter)} is not valid, "
                       "Please pass DiffusionPipeline or BlockAdapter"
                       "for the 1's position param: pipe_or_adapter")
  else:
    logger.warning("cache_config is None, skip cache acceleration for "
                   f"{pipe_or_adapter.__class__.__name__}.")

  # Auto-select attention backend when none specified
  if attention_backend is None and active_cfg is None and (parallelism_config is None
                                                           or cfg_parallel):
    # `_detect_device` reads `.device` / `.parameters()` off whatever it gets, and an adapter has
    # neither, so an NPU run would fall back to CPU and pick the wrong backend. Hand it the pipeline
    # (or the bare transformer) instead -- this covers a caller-supplied `BlockAdapter` too.
    attn_target = pipe_or_adapter
    if isinstance(pipe_or_adapter, BlockAdapter):
      # A `FakeDiffusionPipeline` has no real device either, so it must not shadow the transformer.
      candidate = auto_input or resolve_pipe(pipe_or_adapter)
      if candidate is not None and type(candidate).__name__ != "FakeDiffusionPipeline":
        attn_target = candidate
      else:
        attn_target = getattr(pipe_or_adapter, "transformer", None) or pipe_or_adapter
    attention_backend = AttnBackendSelector.auto_select(attn_target)

  # Set custom attention backend for non-parallelism case
  if attention_backend is not None:
    if parallelism_config is not None:
      if parallelism_config.attention_backend is not None:
        logger.warning("Both attention_backend in parallelism_config and "
                       "attention_backend param are provided, prefer using "
                       "attention_backend in parallelism_config.")
        attention_backend = None  # Prefer parallelism_config setting
      else:
        logger.info("Setting attention_backend from attention_backend "
                    "param to parallelism_config.")
        parallelism_config.attention_backend = attention_backend
    else:
      set_attn_backend(pipe_or_adapter, attention_backend)

  # NOTE: Cache hooks (and the v2 normalization recipe) were installed by CachedAdapter.apply
  # above, followed by parallelism and then quantization below; cache v2's block dispatchers
  # wrap block forwards lazily on the first root forward. Calibration/few-shot observation
  # forwards run with cache hooks already attached, so cache v2 guards post-install top-level
  # block.forward rewrites. For deferred auto=True on a pipeline, probing and cache installation
  # happen on the first inference instead (after quantization below).
  transformers = []
  if parallelism_config is not None or quantize_config is not None:
    if is_pipeline(pipe_or_adapter):
      try:
        adapter = BlockAdapterRegister.get_adapter(pipe_or_adapter,
                                                   skip_post_init=cache_config is None)
      except ImportError as exc:
        # A matched prefix whose module failed to import must not block non-cache optimizations;
        # fall back to enumerating transformers just like an unregistered pipeline.
        logger.warning(f"Skipping registered adapter lookup for parallelism/quantization: {exc}")
        adapter = None
      if adapter is None:
        transformers = [
          transformer for _, transformer in iter_transformer_modules(pipe_or_adapter)
          if isinstance(transformer, torch.nn.Module)
        ]
        assert transformers, ("The given DiffusionPipeline does not have "
                              "a 'transformer' attribute, cannot enable "
                              "parallelism.")
      else:
        adapter = BlockAdapter.normalize(adapter,
                                         unique=False,
                                         cache_mode=getattr(cache_config, "mode", None))
        transformers = BlockAdapter.flatten(adapter.transformer)
    else:
      if isinstance(pipe_or_adapter, (torch.nn.Module, ModelMixin)):
        transformers = [pipe_or_adapter]
      elif not BlockAdapter.is_normalized(pipe_or_adapter):
        pipe_or_adapter = BlockAdapter.normalize(pipe_or_adapter,
                                                 unique=False,
                                                 cache_mode=getattr(cache_config, "mode", None))
        transformers = BlockAdapter.flatten(pipe_or_adapter.transformer)
      else:
        transformers = BlockAdapter.flatten(pipe_or_adapter.transformer)

    if len(transformers) == 0:
      logger.warning("No transformer is detected in the BlockAdapter, skip enabling "
                     "parallelism or quantization.")
      return auto_return if auto_return is not None else pipe_or_adapter

    if len(transformers) > 1:
      logger.warning("Multiple transformers are detected in the BlockAdapter, all "
                     "transformers will be enabled for parallelism or quantization.")

  pipe = resolve_pipe(pipe_or_adapter)

  # Enable parallelism if parallelism_config is provided.
  if parallelism_config is not None:
    assert isinstance(parallelism_config,
                      ParallelismConfig), "parallelism_config should be of type ParallelismConfig."

    if cfg_parallel:
      from ..distributed.cfg_parallel import enable_cfg_parallel

      # Install model parallelism before the CFG adapter captures forward.
      # Each planner receives a subgroup bound to this conditioning branch.
      if parallelism_config.cp_enabled() or parallelism_config.tp_enabled():
        transformers = _enable_parallelism(transformers,
                                           parallelism_config,
                                           None,
                                           _pipeline_cfg=True)
      if parallelism_config.attention_backend is not None:
        set_attn_backend(pipe, parallelism_config.attention_backend)
      # CFG is a pipeline-level batch split, not a transformer CP/TP plan.
      enable_cfg_parallel(pipe, parallelism_config)
    else:
      # Prefer custom has_controlnet flag from users if provided, otherwise,
      # we will automatically check whether the pipeline has controlnet.
      if not parallelism_config._has_controlnet:
        # This flag is used to decide whether to use the special parallelism
        # plan due to the addition of ControlNet, e.g., Z-Image-ControlNet.
        parallelism_config._has_controlnet = check_controlnet(pipe)

      # Parse extra parallel modules from names to actual modules
      extra_parallel_modules = parallelism_config.extra_parallel_modules
      if extra_parallel_modules is not None and pipe is not None:
        extra_parallel_modules = parse_extra_modules(pipe, extra_parallel_modules)

      from .block_adapters.auto_block_adapters import AutoBlockAdapter

      if (isinstance(pipe_or_adapter, AutoBlockAdapter)
          and getattr(pipe_or_adapter, "_deferred_transformer", None) is not None):
        # Normalize before the deferred probe's planner can select a legacy PatchFunctor.
        pipe_or_adapter._prepare_deferred_v2_normalization(transformers)

      transformers = _enable_parallelism(transformers, parallelism_config, extra_parallel_modules)

    # A parallelism planner may require a minimum number of tail blocks. A context-parallel plan
    # that gathers a module output on the last block (Kandinsky 6.0) needs `Bn_compute_blocks >= 1`,
    # because the cached path only executes the last block inside the Bn group: with the default 0
    # a cache hit never gathers and a computed step mixes a gathered tensor with a local one.
    check_min_bn_blocks(transformers, cache_config, parallelism_config)

  # Enable quantization if quantize_config is provided.
  if quantize_config is not None:
    from ..distributed.tensor_parallel.sharding import is_tp_device_move_deferred

    align_tp_device = (parallelism_config is not None and parallelism_config.tp_enabled()
                       and not is_tp_device_move_deferred())

    def _quantize_module(module: torch.nn.Module, config: QuantizeConfig) -> torch.nn.Module:
      if align_tp_device and not (config.is_svdq_dq_few_shot()
                                  and config.get_svdq_kwargs().get("layerwise_offload", False)):
        target_device = next((p.device for p in module.parameters() if p.device.type != "cpu"),
                             None)
        if target_device is not None:
          module.to(target_device)
      return quantize(module, quantize_config=config)

    # By default, we will try to apply quantization to transformer module(s)
    # for better performance. User can specify the quantization modules more
    # precisely with quantize_config.components_to_quantize. For example,
    # when quantize_config.components_to_quantize is set to ['transformer',
    # 'text_encoder'], we will apply quantization to both transformer and
    # text encoder modules with the specified quantization type.
    if quantize_config.components_to_quantize is None:
      for i, transformer in enumerate(transformers):
        # Enable quantization for the transformer inplace
        transformers[i] = _quantize_module(transformer, quantize_config)
    else:
      # Expand the quantize_config with multiple components to multiple simple
      # configs with single component.
      if pipe is not None:
        expanded_quantize_configs = QuantizeConfig.expand_configs(quantize_config)
        requested_components = []
        missing_components = []
        resolved_components = []
        for config in expanded_quantize_configs:
          components_to_quantize = config.components_to_quantize
          requested_components.extend(components_to_quantize)
          for requested in components_to_quantize:
            # Resolve each component by its own name instead of relying on positional
            # pairing, so a missing component can never shift later entries.
            components = parse_extra_modules(pipe, [requested])
            if len(components) != 1:
              if requested not in missing_components:
                missing_components.append(requested)
              continue
            component = components[0]
            # The text_encoder module maybe overridden by parse_extra_modules,
            # so we will try to get the actual module name from the patched
            # _actual_module_name attribute if exists.
            name = getattr(component, "_actual_module_name", requested)
            resolved_components.append((component, name, config))
        if missing_components:
          pipe_attrs = getattr(pipe, "__dict__", {})
          available_components = sorted(attr for attr, value in pipe_attrs.items()
                                        if isinstance(value, torch.nn.Module))
          raise ValueError(
            f"Some components in quantize_config.components_to_quantize: "
            f"{requested_components} are not found in the pipeline: {missing_components}. "
            f"Available components: {available_components}. Please check the component names "
            f"or directly pass the actual modules in components_to_quantize.")
        for component, name, config in resolved_components:
          # Enable quantization for the specified component inplace
          quantized_component = _quantize_module(component, config)
          setattr(pipe, name, quantized_component)

  if getattr(parallelism_config, "tp_overlap", False):
    from ..distributed.tensor_parallel.sharding import is_tp_device_move_deferred

    if any(
        getattr(transformer, "_svdq_pending_quantization", False) for transformer in transformers):
      from ..quantization.svdquant.deferred import (
        register_deferred_few_shot_tp_overlap_callbacks, )

      register_deferred_few_shot_tp_overlap_callbacks(transformers, pipe=pipe)
    elif is_tp_device_move_deferred():
      for transformer in transformers:
        transformer._cache_dit_tp_overlap_pending = True
    else:
      from ..distributed.tp_overlap import enable_tp_overlap

      enable_tp_overlap(transformers)

  # The auto path swapped in an adapter; hand back what the caller passed instead.
  return auto_return if auto_return is not None else pipe_or_adapter


def refresh_context(
  transformer: torch.nn.Module,
  **force_refresh_kwargs,
):
  """Refresh the cache context attached to a transformer module.

  This helper is mainly useful for transformer-only flows where runtime conditions such as
  `num_inference_steps` change across requests and the cached context should be rebuilt without
  re-running `enable_cache` from scratch.

  Example::

    >>> import cache_dit
    >>> from cache_dit import DBCacheConfig
    >>> from diffusers import DiffusionPipeline
    >>> pipe = DiffusionPipeline.from_pretrained("Qwen/Qwen-Image")
    >>> # Transformer-only: `enable_cache` returns the transformer it was given, here with
    >>> # num_inference_steps=None (default). The pipeline itself is not wrapped.
    >>> transformer = cache_dit.enable_cache(
    ...   pipe.transformer, cache_config=DBCacheConfig(num_inference_steps=None))
    >>> # Assume num_inference_steps is 28, and we want to refresh the context
    >>> cache_dit.refresh_context(transformer, num_inference_steps=28, verbose=True)
    >>> output = pipe(...)  # call the pipeline as normal
    >>> stats = cache_dit.summary(transformer)
    >>> # Update the cache context with new num_inference_steps=50.
    >>> cache_dit.refresh_context(transformer, num_inference_steps=50, verbose=True)
    >>> output = pipe(...)
    >>> stats = cache_dit.summary(transformer)
    >>> # Update the cache context with new cache_config.
    >>> cache_dit.refresh_context(
    ...   transformer,
    ...   cache_config=DBCacheConfig(
    ...     residual_diff_threshold=0.1,
    ...     max_warmup_steps=10,
    ...     max_cached_steps=20,
    ...     max_continuous_cached_steps=4,
    ...     num_inference_steps=50,
    ...   ),
    ...   verbose=True,
    ... )
    >>> output = pipe(...)
    >>> stats = cache_dit.summary(transformer)

  :param transformer: Transformer module previously passed to `enable_cache`.
  :param force_refresh_kwargs: Either a full `cache_config` / `calibrator_config` pair or shorthand
    cache fields such as `num_inference_steps` that should be reloaded into a fresh context.
  """
  if force_refresh_kwargs:
    if "cache_config" not in force_refresh_kwargs:
      # Assume force_refresh_kwargs is passed as dict, e.g.,
      # {"num_inference_steps": 50}
      from .load_configs import load_cache_config

      cache_config, calibrator_config = load_cache_config(
        force_refresh_kwargs,
        reset=True,
      )
      force_refresh_kwargs["cache_config"] = copy.deepcopy(cache_config)
      if calibrator_config is not None:
        force_refresh_kwargs["calibrator_config"] = copy.deepcopy(calibrator_config)
    else:
      allowed_keys = {"cache_config", "calibrator_config", "verbose"}
      not_allowed_keys = set(force_refresh_kwargs.keys()) - allowed_keys
      if not_allowed_keys:
        logger.warning(f"force_refresh_kwargs contains cache_config, please put the extra "
                       f"kwargs: {not_allowed_keys} into cache_config directly. Otherwise, "
                       f"these kwargs will be ignored.")
  CachedAdapter.maybe_refresh_context(
    transformer,
    **force_refresh_kwargs,
  )


def disable_cache(
  pipe_or_adapter: Union[
    DiffusionPipeline,
    BlockAdapter,
    torch.nn.Module,  # Transformer-only
  ], ):
  """Release cache hooks and restore the original uncached forward path.

  :param pipe_or_adapter: Pipeline or adapter to process.
  :raises ValueError: If the transformer belongs to a CFG-parallel pipeline. CFG parallelism owns
    the transformer's forward, so releasing the cache from the transformer alone would leave the
    pipeline wrapper half-installed; call `disable_cache(pipe)` on the owning pipeline instead.
  """

  cls_name = pipe_or_adapter.__class__.__name__
  pipe = resolve_pipe(pipe_or_adapter)
  if getattr(pipe, "_cache_dit_cfg_parallel_handle",
             None) is None and _cfg_owned_transformers(pipe_or_adapter):
    raise ValueError("CFG parallelism owns this transformer's forward; "
                     "call disable_cache(pipe) on the pipeline, not its transformer.")
  if pipe is not None and getattr(pipe, "_cache_dit_cfg_parallel_handle", None) is not None:
    from ..distributed.cfg_parallel import disable_cfg_parallel

    # Restore the CFG forward/class wrappers before the cache wrappers they
    # delegate to. Reversing this order can reinstall a stale cached forward.
    disable_cfg_parallel(pipe)
  CachedAdapter.maybe_release_hooks(pipe_or_adapter)
  # A deferred `AutoBlockAdapter` owns `pipe.__class__.__call__` without recording an
  # `_original_call`, so the release above cannot see it. Run after, not before: once the probe has
  # installed the cache, the regular release restores the deferred wrapper as `__call__` and this
  # then puts the real one back.
  from .cache_adapters.auto_cache_adapter import AutoCacheAdapter

  AutoCacheAdapter.release_deferred(pipe_or_adapter)
  # Both releases done, the `__call__` chain can be judged as a whole.
  CachedAdapter.settle_call_chain(pipe_or_adapter)
  logger.warning(f"Acceleration hooks is disabled for: {cls_name}.")


def supported_pipelines(**kwargs, ) -> Tuple[int, List[str]]:
  """Return the number and names of pipelines with registered adapters.

  :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
  :returns: A tuple of `(count, pipeline_names)` describing the registered adapters.
  """

  return BlockAdapterRegister.supported_pipelines(**kwargs)


def get_adapter(pipe: DiffusionPipeline | str | Any, ) -> BlockAdapter:
  """Resolve a registered `BlockAdapter` for a pipeline instance or name.

  :param pipe: Pipeline instance or registered pipeline name.
  :returns: The resolved adapter, or `None` when no predefined adapter matches.
  :raises ImportError: When the class name matches a prefix whose adapter module failed to import.
  """

  return BlockAdapterRegister.get_adapter(pipe)


def _steps_mask(
  compute_bins: List[int],
  cache_bins: List[int],
  total_steps: Optional[int] = None,
) -> list[int]:
  mask = []
  step = 0
  compute_bins = compute_bins.copy()
  cache_bins = cache_bins.copy()
  # reverse to use as stacks
  compute_bins.reverse()
  cache_bins.reverse()

  if total_steps is None:
    total_steps = sum(compute_bins) + sum(cache_bins)
  elif sum(compute_bins) + sum(cache_bins) < total_steps:
    raise ValueError("The sum of compute and cache intervals must be at least total_steps.")

  while step < total_steps:

    if compute_bins:
      ci = compute_bins.pop()
      mask.extend([1] * ci)
      step += ci
    if cache_bins:
      cai = cache_bins.pop()
      mask.extend([0] * cai)
      step += cai

    if step >= total_steps:
      break

  return mask[:total_steps]


def steps_mask(
  compute_bins: Optional[List[int]] = None,
  cache_bins: Optional[List[int]] = None,
  total_steps: Optional[int] = None,
  mask_policy: Optional[str] = "medium",
) -> list[int]:
  """Define a step computation mask based on compute and cache bins.

  :param compute_bins: Consecutive compute intervals. For example, `[4, 2]` means compute four
    steps, then later compute two more steps.
  :param cache_bins: Consecutive cache intervals paired with `compute_bins`.
  :param total_steps: Total number of steps to emit. When provided, the sum of the bin lengths must
    cover at least this many steps.
  :param mask_policy: Predefined mask policy used when explicit bins are not provided. Supported
    values are `"slow"`, `"medium"`, `"fast"`, `"ultra"`, or their short aliases `"s"`, `"m"`,
    `"f"`, `"u"`.
  :returns: A list where `1` means compute the step and `0` means reuse cache.
  :raises ValueError: When `total_steps` is missing or below 1, when the explicit bins cannot cover
    `total_steps`, or when `mask_policy` is not a supported policy name.

  Predefined policies accept any `total_steps >= 1`. Schedules shorter than 8 steps share one
  constant per step count across policies: `1`-`3` steps compute every step, `4` steps cache step
  2, `5` steps cache step 2 (`[1, 1, 0, 1, 1]`), `6` steps cache steps 3-4, and `7` steps cache
  step 2 (`[1, 1, 0, 1, 1, 1, 1]`). The first and last steps always compute.
  """
  if total_steps is not None and total_steps < 1:
    raise ValueError(f"total_steps must be >= 1 to build a steps mask, got {total_steps}.")
  # Prefer compute/cache bins if both are provided
  if compute_bins is not None and cache_bins is not None:
    return _steps_mask(
      compute_bins=compute_bins,
      cache_bins=cache_bins,
      total_steps=total_steps,
    )

  if total_steps is None:
    raise ValueError("total_steps must be provided when using predefined mask_policy.")
  # 28 steps predefined policies
  predefined_policies = {
    # NOTE: last step will never cache by default
    # mask: 11111111 0 111 00 111 00 11 00 1 000 1
    "slow": [
      [8, 3, 3, 2, 1, 1],  # = 18 compute steps
      [1, 2, 2, 2, 3],  # = 10 cache steps
    ],
    "medium": [
      [6, 2, 2, 2, 2, 1],  # = 15 compute steps
      [1, 3, 3, 3, 3],  # = 13 cache steps
    ],
    "fast": [
      [6, 1, 1, 1, 1, 1],  # = 11 compute steps
      [1, 3, 4, 5, 4],  # = 17 cache steps
    ],
    "ultra": [
      [4, 1, 1, 1, 1],  # = 8 compute steps
      [2, 5, 6, 7],  # = 20 cache steps
    ],
  }

  def _sum_policy(policy: List[List[int]]) -> int:
    return sum(policy[0]) + sum(policy[1])

  def _truncate_policy(policy: List[List[int]], target_steps: int) -> List[List[int]]:
    compute_bins, cache_bins = policy  # reference only
    while _sum_policy(policy) > target_steps:
      if cache_bins:
        cache_bins[-1] -= 1
        if cache_bins[-1] == 0:
          cache_bins.pop()
      if _sum_policy(policy) <= target_steps:
        break
      if compute_bins:
        compute_bins[-1] -= 1
        if compute_bins[-1] == 0:
          compute_bins.pop()
      if _sum_policy(policy) <= target_steps:
        break
    return [compute_bins, cache_bins]

  def _truncate_predefined_policies(
    policies: dict[str, List[List[int]]],
    target_steps: int,
  ) -> dict[str, List[List[int]]]:
    truncated_policies = {}
    for name, policy in policies.items():
      truncated_policies[name] = _truncate_policy(policy, target_steps)
    return truncated_policies

  if total_steps > 28:
    # Expand bins if total_steps exceed predefined sum
    # For example, for total_steps=50, we will expand the bins
    # of each policy until they can cover total_steps.
    # This ensures the relative ratio of compute/cache steps
    # remains consistent with the predefined policies.
    for policy in predefined_policies.values():
      min_bins_len = min(len(policy[0]), len(policy[1]))
      compute_bins = copy.deepcopy(policy[0])
      cache_bins = copy.deepcopy(policy[1])
      while _sum_policy(policy) < total_steps:
        for i in range(min_bins_len):
          # Add 1 to each compute bin, e.g., total_steps=50,
          # slow: 8 -> 8 + int(8 * (50 / 28) * 0.5) = 14
          #       3 -> 3 + int(3 * (50 / 28) * 0.5) = 5
          # fast: 6 -> 6 + int(6 * (50 / 28) * 0.5) = 11
          #       1 -> 1 + int(1 * (50 / 28) * 0.5) = 2
          policy[0][i] += max(int(compute_bins[i] * ((total_steps / 28) * 0.5)), 1)
          if _sum_policy(policy) >= total_steps:
            break
          # Add 1 to each cache bin, e.g., total_steps=50,
          # slow: 1 -> 1 + int(1 * (50 / 28) * 0.5) = 2
          #       2 -> 2 + int(2 * (50 / 28) * 0.5) = 4
          # fast: 1 -> 1 + int(1 * (50 / 28) * 0.5) = 2
          #       3 -> 3 + int(3 * (50 / 28) * 0.5) = 5
          policy[1][i] += max(int(cache_bins[i] * ((total_steps / 28) * 0.5)), 1)
          if _sum_policy(policy) >= total_steps:
            break
        if _sum_policy(policy) >= total_steps:
          break
        # compute bin due to compute_bins always longer than cache_bins
        policy[0][-1] += 1
        if _sum_policy(policy) >= total_steps:
          break

    # truncate to exact total_steps
    predefined_policies = _truncate_predefined_policies(
      predefined_policies,
      total_steps,
    )

  elif total_steps < 28 and total_steps >= 16:
    # Truncate bins to fit total_steps
    predefined_policies = _truncate_predefined_policies(
      predefined_policies,
      total_steps,
    )
  elif total_steps < 16 and total_steps >= 8:
    # Mainly for distilled models with less steps, use smaller compute/cache bins
    if total_steps > 8:
      predefined_policies = {
        "slow": [
          [4, 2, 2, 2, 1],  # = 11
          [1, 1, 1, 1],  # = 4
        ],
        "medium": [
          [4, 2, 1, 1, 1],  # = 9
          [1, 1, 2, 2],  # = 6
        ],
        "fast": [
          [3, 1, 1, 1, 1],  # = 7
          [1, 2, 2, 3],  # = 8
        ],
        "ultra": [
          [2, 1, 1, 1, 1],  # = 6
          [1, 2, 3, 3],  # = 9
        ],
      }
      # Specifical case for Z-Image-Turbo with 9 steps
      if total_steps == 9:
        predefined_policies = {
          "slow": [
            [5, 2, 1],  # = 8
            [1],  # = 1
          ],
          "medium": [
            [5, 1, 1],  # = 7
            [1, 1],  # = 2
          ],
          "fast": [
            [4, 1, 1],  # = 6
            [1, 2],  # = 3
          ],
          "ultra": [
            [3, 1, 1],  # = 5
            [2, 2],  # = 4
          ],
        }
    else:  # total_steps == 8
      # cases: 8 steps distilled models
      predefined_policies = {
        "slow": [
          [5, 1, 1],  # = 7
          [1],  # = 1
        ],
        "medium": [
          [4, 1, 1],  # = 6
          [1, 1],  # = 2
        ],
        "fast": [
          [3, 1, 1],  # = 5
          [1, 2],  # = 3
        ],
        "ultra": [
          [2, 1, 1],  # = 4
          [2, 2],  # = 4
        ],
      }
    for policy in predefined_policies.values():
      predefined_policies = _truncate_predefined_policies(
        predefined_policies,
        total_steps,
      )
  elif total_steps < 8:
    # Short schedules share one constant per step count across policies: there is no room to
    # trade compute for cache differently between slow/medium/fast/ultra. 4 and 6 steps keep the
    # distilled-model constants; 1-3 steps never cache, and 5/7 cache only the single middle step
    # after a 2-step compute prefix, mirroring the 4-step table's [1, 1, 0, 1] shape.
    if total_steps == 4:
      constant_policy = [[2, 1], [1]]
    elif total_steps == 6:
      constant_policy = [[3, 1], [2]]
    elif total_steps <= 3:
      constant_policy = [[total_steps], []]
    else:
      constant_policy = [[2, total_steps - 3], [1]]

    predefined_policies = {
      "slow": constant_policy,
      "medium": constant_policy,
      "fast": constant_policy,
      "ultra": constant_policy,
    }

  if mask_policy is not None:
    mask_policy = normalize_mask_policy(mask_policy)
  if mask_policy not in predefined_policies:
    raise ValueError(f"mask_policy {mask_policy} is not valid. "
                     f"Choose from {list(predefined_policies.keys())}.")
  compute_bins, cache_bins = predefined_policies[mask_policy]
  # Will truncate if exceeded total_steps
  compute_mask = _steps_mask(compute_bins=compute_bins,
                             cache_bins=cache_bins,
                             total_steps=total_steps)
  # Force last step to compute
  compute_mask[-1] = 1
  return compute_mask
