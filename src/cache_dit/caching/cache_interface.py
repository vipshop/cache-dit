import copy
import torch
import torch.distributed as dist
from typing import Any, Tuple, List, Union, Optional
from diffusers import DiffusionPipeline, ModelMixin
from .cache_types import CacheType
from .block_adapters import BlockAdapter
from .block_adapters import BlockAdapterRegister
from .cache_adapters import CachedAdapter
from .cache_contexts import DBCacheConfig
from .cache_contexts import CalibratorConfig
from .cache_contexts.cache_config import normalize_cache_mode
from .params_modifier import ParamsModifier
from ..distributed import ParallelismConfig
from ..distributed.config import validate_tp_compatibility
from ..distributed.dispatch import _enable_parallelism
from ..quantization import QuantizeConfig
from ..quantization import quantize
from ..utils import check_controlnet
from ..utils import parse_extra_modules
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


def check_v2_reject_parallel(
  pipe_or_adapter: Any,
  transformers: List[torch.nn.Module],
  cache_config: Optional[DBCacheConfig],
) -> None:
  """Refuse v2 on a parallelized model whose planner v2 does not implement, at enable time.

  The coordinator already refuses this on the first forward, which leaves a pipeline loaded,
  parallelized and instrumented before the user hears about it. The contract is known here as well,
  so the same refusal is raised while `enable_cache` is still running.

  The contract is read from the installer the cache already created on each transformer, not from
  `pipe_or_adapter`: `enable_cache(pipe, ...)` hands that variable back as the pipeline, so a type
  check on it would never pass. A deferred auto adapter carries no contract yet and is left to the
  first forward, where its probe has run.

  :param pipe_or_adapter: Adapter or pipeline the cache was installed on.
  :param transformers: Transformers that were just parallelized.
  :param cache_config: Cache config in effect, or None.
  :raises ValueError: When a v2 contract rejects parallel use and the model is parallelized.
  """

  if cache_config is None or normalize_cache_mode(getattr(cache_config, "mode", None)) != "v2":
    return

  for transformer in transformers:
    installer = getattr(transformer, "_cache_dit_v2_installer", None)
    contract = getattr(getattr(installer, "block_adapter", None), "v2_contract", None)
    if contract is None:
      # A deferred auto adapter has not probed yet, so no installer exists; the caller passes the
      # adapter itself in that case, and its contract is the one the probe just inherited.
      contract = getattr(pipe_or_adapter, "v2_contract", None)
    if contract is None or not getattr(contract, "reject_parallel", False):
      continue
    axes = _transformer_parallel_axes(transformer)
    if not axes:
      continue
    refused = getattr(contract, "rejected_parallel_axes", None)
    blocked = axes if refused is None else (axes & set(refused))
    if not blocked:
      continue
    raise ValueError(
      f"{transformer.__class__.__name__} declares a v2 contract that rejects parallel use for "
      f"{sorted(blocked)}, and it was just parallelized that way: the model's custom parallel "
      "planner is not available in v2. Use mode=v1, or drop the parallelism config.")


def _transformer_parallel_axes(transformer: torch.nn.Module) -> set:
  """Parallel axes active on a transformer, named the way the coordinator names them.

  :param transformer: Transformer to inspect.
  :returns: Axis names, empty when nothing parallel is configured.
  """

  axes = set()
  cp_config = getattr(transformer, "_cp_config", None)
  if cp_config is not None:
    if int(getattr(cp_config, "ulysses_degree", 1) or 1) > 1:
      axes.add("cp_ulysses")
    if int(getattr(cp_config, "ring_degree", 1) or 1) > 1:
      axes.add("cp_ring")
  parallel_config = getattr(transformer, "_parallelism_config", None)
  if int(getattr(parallel_config, "tp_size", 1) or 1) > 1:
    axes.add("tp")
  if not axes and _transformer_is_parallel(transformer):
    axes.add("unknown")
  return axes


def _transformer_is_parallel(transformer: torch.nn.Module) -> bool:
  """Whether a transformer carries any parallel configuration.

  Mirrors what `BlockCoordinator._parallel_axes` reads, so the enable-time refusal and the
  forward-time one agree: the marker, a CP config, a TP config, or an initialized process group.

  :param transformer: Transformer to inspect.
  :returns: Whether any parallel configuration is present.
  """

  if getattr(transformer, "_is_parallelized", False):
    return True
  cp_config = getattr(transformer, "_cp_config", None)
  if cp_config is not None and (int(getattr(cp_config, "ulysses_degree", 1) or 1) > 1
                                or int(getattr(cp_config, "ring_degree", 1) or 1) > 1):
    return True
  parallel_config = getattr(transformer, "_parallelism_config", None)
  if int(getattr(parallel_config, "tp_size", 1) or 1) > 1:
    return True
  return bool(dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)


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
    ) if isinstance(pc, ParallelismConfig) and (pc.tp_overlap or pc.tp_sequence_parallel)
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
  :param quantize_config: Optional quantization configuration applied after cache and parallelism.
  :param kwargs: Deprecated cache-context keyword arguments kept for backward compatibility, and
    `residual_motion_scheduler`, the flow-matching scheduler Residual Motion reads sigmas from when
    caching a transformer without its pipeline. Also accepts `auto` (bool, default False): discover
    the block stacks and forward pattern by probing the transformer on the first inference instead
    of using a registered adapter; and `probe_fake` (bool, default True): whether that probe runs
    under FakeTensorMode. Pass `probe_fake=False` for a transformer whose forward derives shapes
    from tensor values (Qwen-Image-2.1 uses `img_mask` to derive `repeat_interleave` lengths),
    which fake tensors cannot represent; the probe then runs a real forward. `mode` selects `v1`
    (default), `stacks`, `v2` or `block`; specifying it without a cache config creates a default
    `DBCacheConfig` even when parallelism, attention or quantization options are also present.
  :returns: The object that was passed in, with cache-dit hooks and optional optimizations applied.
    A single transformer module comes back as that module. `auto=True` on a pipeline still returns
    that pipeline, but `BlockAdapter(auto=True)` returns the probed, normalized `AutoBlockAdapter`
    instead, because the caller's own adapter stays empty.

  Calling it again with the same mode on a pipeline that is already cached changes nothing: the
  cache keeps running the configuration it was enabled with. Requesting a different mode raises;
  release the pipeline with `disable_cache(pipe)` first. A v1 PatchFunctor is irreversible, so a
  functor-based model must be recreated before switching it to v2.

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
  if cache_config is None and cache_mode is not None:
    cache_config = DBCacheConfig()
  cache_config = _apply_cache_mode(cache_config, cache_mode)
  # Stack selection for the probe, forwarded through the Ray ctx as well.
  auto_probe_kwargs = {
    name: kwargs.pop(name)
    for name in ("include_blocks_names", "exclude_blocks_names", "stacks_policy") if name in kwargs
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
    for name in ("auto", "probe_fake", "stacks_policy", "include_blocks_names",
                 "exclude_blocks_names"):
      ctx.pop(name, None)

  ray_kwargs = copy.deepcopy(ctx) if ctx else None
  ray_qconfig = copy.deepcopy(quantize_config) if quantize_config is not None else None

  from ..ray import enable_ray_parallelism

  return enable_ray_parallelism(
    pipe_or_adapter,
    parallelism_config,
    cache_context_kwargs=ray_kwargs,
    quantize_config=ray_qconfig,
  )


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
  :param quantize_config: Optional quantization configuration applied after cache and parallelism.
  :param kwargs: Deprecated cache-context keyword arguments kept for backward compatibility. Also
    accepts `auto` (bool, default False): discover the block stacks and forward pattern by probing
    the transformer on the first inference instead of using a registered adapter; and `probe_fake`
    (bool, default True): whether that probe runs under FakeTensorMode. Pass `probe_fake=False` for
    value-dependent forwards (Qwen-Image-2.1 derives `repeat_interleave` lengths from `img_mask`),
    which fake tensors cannot represent; the probe then runs a real forward.

  Calling it again with the same mode on a pipeline that is already cached changes nothing: the
  cache keeps running the configuration it was enabled with. Requesting a different mode raises;
  release the pipeline with `disable_cache(pipe)` first. A v1 PatchFunctor is irreversible, so a
  functor-based model must be recreated before switching it to v2.

  Example::

    >>> import cache_dit
    >>> from diffusers import DiffusionPipeline
    >>> pipe = DiffusionPipeline.from_pretrained("Qwen/Qwen-Image")
    >>> pipe = cache_dit.enable_cache(pipe)
    >>> output = pipe(...)
    >>> stats = cache_dit.summary(pipe)
  """
  # Precheck for TP and quantization configuration compatibility
  _validate_tp_quantize_configs(pipe_or_adapter, parallelism_config, quantize_config)
  auto = kwargs.pop("auto", False)
  probe_fake = kwargs.pop("probe_fake", True)
  cache_mode = kwargs.pop("mode", None)
  # Stack selection for the probe, e.g. `exclude_blocks_names=["token_refiner.refiner_blocks"]`.
  auto_probe_kwargs = {
    name: kwargs.pop(name)
    for name in ("include_blocks_names", "exclude_blocks_names", "stacks_policy") if name in kwargs
  }
  if cache_config is None:
    # Allow empty cache_config when other optimization configs are provided, but
    # log a info to remind users to set up cache_config later for better performance.
    # We will set default cache config only when all configs are None (e.g, all configs:
    # parallelism_config, attention_backend, cache_config, quantize_config are None).
    if parallelism_config is None and attention_backend is None and quantize_config is None:
      # Set default cache config only when parallelism is not enabled
      logger.info("cache_config is None, using default DBCacheConfig")
      cache_config = DBCacheConfig()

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
  if (cache_type := context_kwargs.get("cache_type", None)) is not None:
    if cache_type == CacheType.NONE:
      return pipe_or_adapter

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

  if deprecated_kwargs:
    logger.warning("Manually settup DBCache context without DBCacheConfig is "
                   "deprecated and will be removed in the future, please use "
                   "`cache_config` parameter instead!")
    if cache_config is not None:
      cache_config.update(**deprecated_kwargs)
    else:
      cache_config = DBCacheConfig(**deprecated_kwargs)

  if cache_config is not None:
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
    assert isinstance(quantize_config,
                      QuantizeConfig), "quantize_config should be of type QuantizeConfig."

  if cache_config is not None:
    # Both spellings of "discover the blocks for me" end up as a deferred AutoBlockAdapter:
    # `enable_cache(..., auto=True)`, and the legacy `BlockAdapter(auto=True)`. The legacy
    # prefix-based selection in `CachedAdapter.cachify` stays in place but is no longer reached
    # from here, so `cache_adapter.py` is untouched for every other caller.
    if auto_requested:
      from .block_adapters.auto_block_adapters import AutoBlockAdapter

      if not isinstance(pipe_or_adapter,
                        BlockAdapter) and BlockAdapterRegister.is_supported(pipe_or_adapter):
        # `auto` deliberately bypasses the registry, so a registered adapter's `patch_functor`,
        # `dummy_blocks_names` and hand-picked `blocks` are dropped. Say so instead of letting the
        # output drift silently. Under v2 the registered `v2_contract` / `v2_normalization` are
        # re-read once the probe has described the loop, so those are not part of the warning.
        logger.warning(f"auto=True bypasses the registered BlockAdapter for "
                       f"{pipe_or_adapter.__class__.__name__}: its patch functor, dummy blocks and "
                       "block selection are not applied. Drop auto=True to use it.")
      if isinstance(pipe_or_adapter, BlockAdapter):
        # A caller that builds the adapter itself inspects it as soon as `enable_cache` returns
        # (xDiT reads `transformer._context_manager` right away), so the hooks have to be in place
        # by then. Deferring is only safe when the caller holds a pipeline and calls it later.
        auto_input = resolve_pipe(pipe_or_adapter) or getattr(pipe_or_adapter, "transformer", None)
        pipe_or_adapter = AutoBlockAdapter.from_legacy(pipe_or_adapter,
                                                       probe_now=True,
                                                       probe_fake=probe_fake,
                                                       cache_mode=cache_config.mode,
                                                       **auto_probe_kwargs)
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
  if attention_backend is None and parallelism_config is None:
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

  # NOTE: Users should always enable parallelism/quantization after applying
  # cache to avoid hooks conflict.
  transformers = []
  if parallelism_config is not None or quantize_config is not None:
    if is_pipeline(pipe_or_adapter):
      adapter = BlockAdapterRegister.get_adapter(pipe_or_adapter,
                                                 skip_post_init=cache_config is None)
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

    transformers = _enable_parallelism(transformers, parallelism_config, extra_parallel_modules)

    # A parallelism planner may require a minimum number of tail blocks. A context-parallel plan
    # that gathers a module output on the last block (Kandinsky 6.0) needs `Bn_compute_blocks >= 1`,
    # because the cached path only executes the last block inside the Bn group: with the default 0
    # a cache hit never gathers and a computed step mixes a gathered tensor with a local one.
    check_min_bn_blocks(transformers, cache_config, parallelism_config)
    try:
      check_v2_reject_parallel(pipe_or_adapter, transformers, cache_config)
    except ValueError:
      # The cache is already pending on these transformers and parallelism is applied. Releasing
      # the installers here keeps a caller who retries with mode=v1 from hitting a transformer that
      # still claims to be cached.
      for transformer in transformers:
        installer = getattr(transformer, "_cache_dit_v2_installer", None)
        if installer is not None:
          installer.release()
      raise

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
        for config in expanded_quantize_configs:
          components_to_quantize = config.components_to_quantize
          components = parse_extra_modules(pipe, components_to_quantize)
          assert len(components) == len(components_to_quantize), (
            f"Some components in quantize_config.components_to_quantize: "
            f"{components_to_quantize} are not found in the pipeline, please check the "
            f"component names or directly pass the actual modules in components_to_quantize.")
          for component, name in zip(components, components_to_quantize):
            # The text_encoder module maybe overridden by parse_extra_modules,
            # so we will try to get the actual module name from the patched
            # _actual_module_name attribute if exists.
            name = getattr(component, "_actual_module_name", name)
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
  """

  cls_name = pipe_or_adapter.__class__.__name__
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
  :returns: The resolved adapter.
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

  if total_steps is not None:
    assert (sum(compute_bins) + sum(cache_bins)
            >= total_steps), "The sum of compute and cache intervals must be at least total_steps."
  else:
    total_steps = sum(compute_bins) + sum(cache_bins)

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
    values are `"slow"`, `"medium"`, `"fast"`, and `"ultra"`.
  :returns: A list where `1` means compute the step and `0` means reuse cache.
  """
  # Prefer compute/cache bins if both are provided
  if compute_bins is not None and cache_bins is not None:
    return _steps_mask(
      compute_bins=compute_bins,
      cache_bins=cache_bins,
      total_steps=total_steps,
    )

  assert (total_steps
          is not None), "total_steps must be provided when using predefined mask_policy."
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
    # case: 4 or 6 steps distilled models
    assert total_steps in (4, 6), ("Only total_steps=4 or 6 is supported for predefined masks "
                                   f"while total_steps < 8. Got total_steps={total_steps}.")
    constant_plicy_4_steps = [[2, 1], [1]]
    constant_plicy_6_steps = [[3, 1], [2]]
    if total_steps == 4:
      constant_plicy = constant_plicy_4_steps
    else:
      constant_plicy = constant_plicy_6_steps

    predefined_policies = {
      "slow": constant_plicy,
      "medium": constant_plicy,
      "fast": constant_plicy,
      "ultra": constant_plicy,
    }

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
