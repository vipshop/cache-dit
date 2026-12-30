"""Top-level optimization pipeline: cache + parallelism, quantization, compile and offload."""

from contextlib import nullcontext

import torch.distributed as dist

from ..attention import set_attn_backend
from ..caching import (
  BlockAdapter,
  DBCacheConfig,
  enable_cache,
  steps_mask,
)
from ..distributed import ParallelismBackend, ParallelismConfig
from ..logger import init_logger
from .cache import build_calibrator_config
from .compile import (
  maybe_compile_controlnet,
  maybe_compile_text_encoder,
  maybe_compile_transformer,
  maybe_compile_vae,
)
from .offload import (
  maybe_adaln_host_residency,
  maybe_cpu_offload,
  maybe_generic_module_offload,
  maybe_vae_tiling_or_slicing,
)
from ..utils import iter_transformer_modules, parse_text_encoder
from .parallel import get_rank_device, prepare_extra_parallel_modules, _validate_cfg_parallel_args
from .quantize import (
  _register_deferred_few_shot_pipeline_move_callbacks,
  _should_skip_initial_few_shot_pipeline_move,
  _text_encoder_exclude_layers,
  _text_encoder_fp4_kwargs,
  build_quantize_config,
  maybe_quantize_text_encoder,
  maybe_quantize_transformer,
  prepare_cli_transformer_quantize_config,
)

logger = init_logger(__name__)


def _auto_adapter_of(pipe_or_adapter):
  """Find the deferred `AutoBlockAdapter` that `enable_cache(..., auto=True)` built.

  `enable_cache` builds the adapter internally and hands its caller back what was passed, so the
  adapter is parked on the pipeline by `AutoCacheAdapter.apply`. When the caller passed a
  `BlockAdapter`, the marker sits on that adapter's pipeline rather than on the adapter itself, so
  both are checked.

  :param pipe_or_adapter: The pipeline or adapter the optimization is being applied to.
  :returns: The deferred adapter.
  :raises ValueError: When no deferred adapter was installed.
  """

  adapter = getattr(pipe_or_adapter, "_cache_dit_auto_adapter", None)
  if adapter is None:
    adapter = getattr(getattr(pipe_or_adapter, "pipe", None), "_cache_dit_auto_adapter", None)
  if adapter is None:
    raise ValueError("--cache-config 'auto=true' did not install a deferred adapter; check that "
                     "the cache was enabled.")
  return adapter


def _steps_mask_total(args, cache_config, default_num_inference_steps):
  """Resolve the number of denoising steps represented by a computation mask."""
  if default_num_inference_steps is not None:
    return default_num_inference_steps
  cache_steps = getattr(cache_config, "num_inference_steps", None)
  if cache_steps is not None:
    return cache_steps
  assert (args.num_inference_steps
          is not None), "num_inference_steps (--steps) must be provided for steps mask."
  return args.num_inference_steps


def _build_dbcache_config(args, cache_config, default_num_inference_steps, **kwargs):
  steps_computation_mask = None
  if (args.steps_mask and args.mask_policy is not None
      and getattr(cache_config, "steps_computation_mask", None) is None):
    logger.info(f"Using steps computation mask with policy: {args.mask_policy} for caching.")
    num_inference_steps = _steps_mask_total(args, cache_config, default_num_inference_steps)
    steps_computation_mask = steps_mask(
      total_steps=num_inference_steps,
      mask_policy=args.mask_policy,
    )
    if cache_config is not None:
      cache_config.update(steps_computation_mask=steps_computation_mask)

  if cache_config is not None and args.seacache:
    cache_config.update(
      enable_seacache=True,
      seacache_mode=args.seacache_mode,
      seacache_feature_shape=args.seacache_feature_shape,
      seacache_power_exp=args.seacache_power_exp,
    )
    if args.softcache:
      cache_config.update(
        enable_softcache=True,
        softcache_tau=args.softcache_tau,
        softcache_jf_max=args.softcache_jf_max,
      )

  if cache_config is not None or not args.cache:
    return cache_config
  return DBCacheConfig(
    Fn_compute_blocks=args.Fn_compute_blocks,
    Bn_compute_blocks=args.Bn_compute_blocks,
    max_warmup_steps=args.max_warmup_steps,
    warmup_interval=args.warmup_interval,
    max_cached_steps=args.max_cached_steps,
    max_continuous_cached_steps=args.max_continuous_cached_steps,
    residual_diff_threshold=args.residual_diff_threshold,
    enable_separate_cfg=kwargs.get("enable_separate_cfg", None),
    steps_computation_mask=steps_computation_mask,
    force_refresh_step_hint=kwargs.get("force_refresh_step_hint", None),
    force_refresh_step_policy=kwargs.get("force_refresh_step_policy", "once"),
    enable_seacache=args.seacache,
    seacache_mode=args.seacache_mode,
    seacache_feature_shape=args.seacache_feature_shape,
    seacache_power_exp=args.seacache_power_exp,
    enable_softcache=args.softcache,
    softcache_tau=args.softcache_tau,
    softcache_jf_max=args.softcache_jf_max,
  )


def _validate_ray_flags(args, pipe) -> None:
  if getattr(args, "adaln_host_residency", False) and getattr(args, "adaln_online", False):
    raise ValueError("--adaln-host-residency and --adaln-online are mutually exclusive.")
  unsupported = [
    (args.cuda_graph, "--cuda-graph"),
    (args.compile_full_graph, "--compile-full-graph"),
    (args.compile_dynamic is True
     and (args.compile or args.compile_text_encoder or args.compile_controlnet),
     "--compile-config dynamic=true"),
    (args.max_autotune, "--max-autotune"),
    (args.disable_compile_repeated_blocks, "--disable-compile-repeated-blocks"),
    (args.device_map_balance, "--offload-config type=device_map"),
    (args.profile, "--profile"),
    (args.track_memory, "--track-memory"),
    (getattr(args, "local_weight_shards", False), "--parallel-config local_weight_shards=true"),
  ]
  enabled = [name for active, name in unsupported if active]
  if enabled:
    raise ValueError("The following flags are not supported by the Ray pipeline executor: " +
                     ", ".join(enabled))

  if args.parallel_vae and (args.vae_tiling or args.vae_slicing):
    raise ValueError("VAE tiling/slicing is not compatible with VAE parallelism.")
  component_modifiers = bool(args.parallel_text_encoder or args.parallel_vae
                             or args.parallel_controlnet)
  if component_modifiers:
    active_degrees = [args.parallel_degrees[axis] for axis in args.parallel_axes]
    if not any(degree > 1 for degree in active_degrees):
      raise ValueError("text/vae/controlnet component parallelism requires an active "
                       "ulysses/ring/tp degree greater than 1.")
  if args.parallel_text_encoder and parse_text_encoder(pipe)[0] is None:
    raise ValueError("text=true was requested, but no supported text encoder exists.")
  if args.parallel_vae and not hasattr(pipe, "vae"):
    raise ValueError("vae=true was requested, but the pipeline has no VAE.")
  if args.parallel_controlnet and not hasattr(pipe, "controlnet"):
    raise ValueError("controlnet=true was requested, but the pipeline has no ControlNet.")


def _extra_parallel_module_names(args, pipe, custom_extra_modules) -> list[str]:
  if custom_extra_modules is None:
    names = []
    if args.parallel_text_encoder:
      names.append("text_encoder")
    if args.parallel_vae:
      names.append("vae")
    if args.parallel_controlnet:
      names.append("controlnet")
    return names

  components = pipe.components
  names = []
  for module in custom_extra_modules:
    if isinstance(module, str):
      names.append(module)
      continue
    matches = [name for name, component in components.items() if component is module]
    if not matches:
      raise ValueError("Ray extra_parallel_modules must contain pipeline component names or "
                       "modules owned by the pipeline; an external module cannot be serialized "
                       "into Ray workers safely.")
    names.append(matches[0])
  return names


def _set_ray_steps_lock(args, cache_config) -> None:
  mask = getattr(cache_config, "steps_computation_mask", None)
  if mask is not None:
    args._serve_locked_steps = len(mask)


_ADALN_RAY_ARG_NAMES = (
  "cpu_offload",
  "sequential_cpu_offload",
  "module_layerwise_cpu_offload",
  "device_map_balance",
  "parallel_type",
  "quantize",
  "cuda_graph",
  "compile_full_graph",
  "compile",
  "offload_text_encoder",
  "layerwise_async_transfer",
  "layerwise_text_async_transfer",
  "layerwise_transfer_buckets",
  "layerwise_text_transfer_buckets",
  "layerwise_prefetch_limit",
  "layerwise_text_prefetch_limit",
  "layerwise_max_copy_streams",
  "layerwise_text_max_copy_streams",
  "layerwise_max_inflight_prefetch_bytes",
  "layerwise_text_max_inflight_prefetch_bytes",
  "layerwise_persistent_buckets",
  "layerwise_text_persistent_buckets",
  "layerwise_persistent_bins",
  "layerwise_text_persistent_bins",
)


def _ray_adaln_kwargs(args) -> dict:
  return {name: getattr(args, name, None) for name in _ADALN_RAY_ARG_NAMES}


def _ray_text_encoder_quantize_config(args):
  text_type = (getattr(args, "quantize_fields", None) or {}).get("text_encoder")
  if text_type in (None, "bitsandbytes_4bit", "bnb_4bit"):
    return None
  return build_quantize_config(
    args,
    quant_type=text_type,
    svdq_kwargs=None,
    fp8_fused_mlp=False,
    fp4_fused_mlp=False,
    fp4_kwargs=_text_encoder_fp4_kwargs(args, text_type),
    exclude_layers=_text_encoder_exclude_layers(),
  )


def _maybe_apply_ray_optimization(args, pipe_or_adapter, **kwargs):
  _validate_ray_flags(args, pipe_or_adapter)
  default_num_inference_steps = kwargs.pop("default_num_inference_steps", None)
  supplied_cache_config = kwargs.pop("cache_config", None)
  cache_config = _build_dbcache_config(args, supplied_cache_config, default_num_inference_steps,
                                       **kwargs)
  _set_ray_steps_lock(args, cache_config)
  quantize_config = kwargs.get("quantize_config")
  if quantize_config is None and args.quantize:
    quantize_config = build_quantize_config(args)

  sizes = (None, None, None)
  if args.parallel_type is not None:
    sizes = tuple(args.parallel_degrees[axis] if axis in args.parallel_axes else None
                  for axis in ("ulysses", "ring", "tp"))
  parallelism_config = ParallelismConfig(
    ulysses_size=sizes[0],
    ring_size=sizes[1],
    tp_size=sizes[2],
    tp_overlap=getattr(args, "tp_overlap", False),
    tp_sequence_parallel=getattr(args, "tp_sequence_parallel", False),
    backend=ParallelismBackend.AUTO,
    attention_backend=args.attn or "native",
    extra_parallel_modules=_extra_parallel_module_names(
      args,
      pipe_or_adapter,
      kwargs.get("extra_parallel_modules"),
    ),
    quant_communicate_kwargs=args.quant_communicate_params or {},
    ulysses_anything=args.ulysses_anything,
    ulysses_async=args.ulysses_async,
    ulysses_head_chunk=args.ulysses_head_chunk,
    ulysses_head_chunk_groups=args.ulysses_head_chunk_groups,
    ring_rotate_method=args.ring_rotate_method,
    ring_convert_to_fp32=not args.ring_no_convert_to_fp32,
    use_ray=True,
    ray_use_compile=(args.compile or bool((args.svdq_kwargs or {}).get("few_shot_auto_compile"))),
    ray_compile_text_encoder=args.compile_text_encoder,
    ray_compile_controlnet=args.compile_controlnet,
    ray_compile_vae=args.compile_vae,
    ray_vae_compile_kwargs=getattr(args, "vae_compile_kwargs", {}),
    ray_text_encoder_quantize_config=_ray_text_encoder_quantize_config(args),
    ray_offload_type=args.offload_type,
    ray_offload_kwargs=_ray_adaln_kwargs(args),
    ray_vae_tiling=args.vae_tiling,
    ray_vae_slicing=args.vae_slicing,
    ray_worker_options=({
      "resources": {
        "NPU": 1
      }
    } if getattr(args, "ray_device", "cuda") == "npu" else {}),
    ray_address=getattr(args, "ray_address", None),
    ray_runtime_env=getattr(args, "ray_runtime_env", None),
    ray_transfer_backend=getattr(args, "ray_transfer_backend", "auto"),
    ray_transfer_fn=getattr(args, "ray_transfer_fn", None),
    ray_allow_single_worker=True,
    ray_shutdown_timeout_s=30.0,
    ray_adaln_host_residency=getattr(args, "adaln_host_residency", False),
    ray_adaln_online=getattr(args, "adaln_online", False),
    ray_adaln_kwargs=_ray_adaln_kwargs(args),
  )
  return enable_cache(
    pipe_or_adapter,
    cache_config=cache_config,
    calibrator_config=build_calibrator_config(args),
    params_modifiers=kwargs.get("params_modifiers"),
    parallelism_config=parallelism_config,
    quantize_config=quantize_config,
    auto=getattr(args, "auto", False),
    probe_fake=getattr(args, "probe_fake", True),
    stacks_policy=getattr(args, "stacks_policy", "all"),
    min_stack_blocks=getattr(args, "min_stack_blocks", 4),
    include_blocks_names=getattr(args, "include_blocks_names", None),
    exclude_blocks_names=getattr(args, "exclude_blocks_names", None),
    mode=getattr(args, "cache_mode", None),
  )


def maybe_apply_optimization(
  args,
  pipe_or_adapter,
  **kwargs,
):
  mode = (getattr(args, "cache_mode", None) or getattr(kwargs.get("cache_config"), "mode", None)
          or ("v2" if getattr(args, "auto", False) else "v1"))
  if str(mode).lower() in ("v2", "block") and (getattr(args, "cuda_graph", False)
                                               or getattr(args, "compile_full_graph", False)):
    raise ValueError("cache v2 requires Python block dispatch and does not support CUDA Graph or "
                     "full_graph=True; use regional compile or mode=v1.")
  cfg_size = _validate_cfg_parallel_args(args, kwargs.get("parallelism_config"),
                                         kwargs.get("extra_parallel_modules"))
  parallel_enabled = args.parallel_type is not None or cfg_size == 2 or kwargs.get(
    "parallelism_config") is not None
  if getattr(args, "executor", None) == "ray":
    return _maybe_apply_ray_optimization(args, pipe_or_adapter, **kwargs)

  quantize_config = None
  default_num_inference_steps = kwargs.pop("default_num_inference_steps", None)
  if args.cache or parallel_enabled:
    # Construct acceleration configs from the unified CLI/launch arguments.
    cache_config = kwargs.pop("cache_config", None)
    parallelism_config = kwargs.pop("parallelism_config", None)
    quantize_config = prepare_cli_transformer_quantize_config(args, pipe_or_adapter)

    extra_parallel_modules = prepare_extra_parallel_modules(
      args,
      pipe_or_adapter,
      custom_extra_modules=kwargs.get("extra_parallel_modules", None),
    )

    def _prepare_distributed_size():
      if parallelism_config is None and parallel_enabled:
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        degrees = args.parallel_degrees
        product = cfg_size * degrees["ulysses"] * degrees["ring"] * degrees["tp"]
        assert product == world_size, (
          f"--parallel-config degrees (ulysses={degrees['ulysses']},ring={degrees['ring']},"
          f"tp={degrees['tp']},cfg={cfg_size}) multiply to {product}, which must equal the world size "
          f"{world_size}.")
        # Inactive axes stay None so the pipeline does not build 1-rank groups for them.
        return tuple(degrees[axis] if axis in args.parallel_axes else None
                     for axis in ("ulysses", "ring", "tp"))
      return None, None, None

    ulysses_size, ring_size, tp_size = _prepare_distributed_size()
    resolved_cache_config = _build_dbcache_config(args, cache_config, default_num_inference_steps,
                                                  **kwargs)
    offload_defers_tp = bool(
      parallel_enabled and
      (getattr(args, "adaln_online", False) or getattr(args, "adaln_host_residency", False)
       or getattr(args, "module_layerwise_cpu_offload", False)
       or getattr(args, "cpu_offload", False) or getattr(args, "sequential_cpu_offload", False)))
    if offload_defers_tp:
      from ..distributed.tensor_parallel.sharding import defer_tp_device_move
      device_cm = defer_tp_device_move(True)
    else:
      device_cm = nullcontext()

    with device_cm:
      enable_cache(
        pipe_or_adapter,
        cache_config=resolved_cache_config,
        calibrator_config=build_calibrator_config(args),
        params_modifiers=kwargs.get("params_modifiers", None),
        parallelism_config=(ParallelismConfig(
          ulysses_size=ulysses_size,
          ring_size=ring_size,
          tp_size=tp_size,
          cfg_size=cfg_size,
          local_weight_shards=args.local_weight_shards,
          tp_overlap=args.tp_overlap,
          tp_sequence_parallel=getattr(args, "tp_sequence_parallel", False),
          backend=ParallelismBackend.AUTO,
          attention_backend=("native" if not args.attn else args.attn),
          extra_parallel_modules=extra_parallel_modules,
          ulysses_anything=args.ulysses_anything,
          quant_communicate_kwargs=args.quant_communicate_params or {},
          ulysses_async=args.ulysses_async,
          ulysses_head_chunk=args.ulysses_head_chunk,
          ulysses_head_chunk_groups=args.ulysses_head_chunk_groups,
          ring_rotate_method=args.ring_rotate_method,
          ring_convert_to_fp32=not args.ring_no_convert_to_fp32,
        ) if parallelism_config is None and parallel_enabled else parallelism_config),
        quantize_config=quantize_config,
        # Allow attention backend for non-parallelism case. A caller-supplied
        # `parallelism_config` alone must not suppress `args.attn`, as on main.
        attention_backend=(None if args.parallel_type is not None or cfg_size == 2 else
                           (args.attn or "native")),
        auto=getattr(args, "auto", False),
        probe_fake=getattr(args, "probe_fake", True),
        stacks_policy=getattr(args, "stacks_policy", "all"),
        min_stack_blocks=getattr(args, "min_stack_blocks", 4),
        include_blocks_names=getattr(args, "include_blocks_names", None),
        exclude_blocks_names=getattr(args, "exclude_blocks_names", None),
        mode=getattr(args, "cache_mode", None),
      )
  else:
    logger.info("No caching or parallelism is applied.")
    if args.attn is not None:
      logger.info(f"Applying custom attention backend: {args.attn} ...")
      set_attn_backend(pipe_or_adapter, attention_backend=args.attn)

  # Quantization: transformer quantization already ran inside enable_cache() when quantize_config
  # was prepared above (so TP -> Quantize -> enable_tp_overlap opens one IPC session).
  if quantize_config is None:
    maybe_quantize_transformer(args, pipe_or_adapter)
  maybe_quantize_text_encoder(args, pipe_or_adapter)

  # VAE Tiling or Slicing
  maybe_vae_tiling_or_slicing(args, pipe_or_adapter)

  # Compilation
  if getattr(args, "auto", False):
    # The probe has not run yet, so the transformer has no repeated blocks to compile. Defer it
    # until the probe has discovered them; compiling the empty structure crashes the kernel.
    # `enable_cache` built the adapter internally, so reach it through the pipeline rather than
    # the local `pipe_or_adapter`, which still holds the pipeline.
    logger.info("Deferring transformer compilation until the auto probe has run.")
    adapter = _auto_adapter_of(pipe_or_adapter)
    callbacks = getattr(adapter, "_after_probe_callbacks", None)
    if callbacks is None:
      callbacks = []
      adapter._after_probe_callbacks = callbacks
    callbacks.append(lambda: maybe_compile_transformer(args, adapter))
  else:
    maybe_compile_transformer(args, pipe_or_adapter)
  maybe_compile_text_encoder(args, pipe_or_adapter)
  maybe_compile_controlnet(args, pipe_or_adapter)
  maybe_compile_vae(args, pipe_or_adapter)

  if isinstance(pipe_or_adapter, BlockAdapter):
    pipe = pipe_or_adapter.pipe
  else:
    pipe = pipe_or_adapter
  should_skip_initial_pipeline_move = any(
    _should_skip_initial_few_shot_pipeline_move(transformer)
    for _, transformer in iter_transformer_modules(pipe))
  _register_deferred_few_shot_pipeline_move_callbacks(args, pipe)

  # CPU Offload
  _, device = get_rank_device()
  used_adaln_host_residency = maybe_adaln_host_residency(args, pipe_or_adapter)
  used_diffusers_cpu_offload = maybe_cpu_offload(args, pipe_or_adapter)
  used_generic_module_offload = maybe_generic_module_offload(args, pipe_or_adapter)
  if (not used_adaln_host_residency and not used_diffusers_cpu_offload
      and not used_generic_module_offload):
    # Set device if no cpu offload
    if isinstance(pipe_or_adapter, BlockAdapter):
      pipe = pipe_or_adapter.pipe
    else:
      pipe = pipe_or_adapter
    if pipe is not None and not args.device_map_balance:
      if should_skip_initial_pipeline_move:
        logger.info(
          "Skipping eager pipe.to(%s) because SVDQ few-shot quantization will finish "
          "\nduring warmup or the current run before the low-memory layerwise pipeline move.",
          device,
        )
      else:
        pipe.to(device)

  return pipe_or_adapter
