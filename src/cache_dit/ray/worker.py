from __future__ import annotations

from contextlib import nullcontext
import copy
import importlib
import json
import os
from typing import Any, Callable

import torch
from diffusers import DiffusionPipeline
from diffusers.models.modeling_utils import ModelMixin

from ..distributed import ParallelismBackend, ParallelismConfig
from ..logger import init_logger
from ..offload import get_layerwise_offload_handles
from ..platforms import NPUPlatform
from ..patches import maybe_patch_nucleus_moe_grouped_mm_offsets
from ..quantization import QuantizeConfig
from ..quantization.backend import QuantizeBackend
from ..quantization.svdquant.deferred import (
  cleanup_pending_few_shot,
  few_shot_ready as local_few_shot_ready,
  maybe_finalize_deferred_svdq_pipe_move,
  raise_deferred_svdq_error,
  register_deferred_few_shot_compile_callback,
  register_deferred_few_shot_pipeline_move_callbacks,
  should_defer_few_shot_compile,
  should_skip_initial_few_shot_pipeline_move_from_config,
)
from ..utils import (
  assign_transformer,
  is_modular_pipeline,
  is_pipeline,
  iter_transformer_modules,
  resolve_transformer,
)
from .tree import RayGeneratorSpec
from .tree import cpu_tensor_tree
from .tree import device_tensor_tree
from .dist import destroy_worker_process_group
from .dist import init_worker_process_group
from .dist import resolve_worker_device as _resolve_worker_device

logger = init_logger(__name__)


def _collect_v2_contexts(transformers: list[Any]) -> list[dict[str, Any]]:
  """Collect per-stack v2 coordinator counters and current cached-step indices.

  :param transformers: Transformer modules to inspect for cache v2 installers.
  :returns: Serializable per-coordinator counter dictionaries.
  """
  contexts = []
  for transformer in transformers:
    installer = getattr(transformer, "_cache_dit_v2_installer", None)
    if installer is None:
      continue
    for coordinator in installer.coordinators:
      context = coordinator.context_manager._cached_context_manager.get(coordinator.context_name)
      totals = {f"{name}_total": value for name, value in coordinator.stats().items()}
      contexts.append({
        "transformer":
        transformer.__class__.__name__,
        "blocks_name":
        coordinator.blocks_name,
        "context":
        coordinator.context_name,
        **totals,
        "cached_step_indices":
        list(context.get_cached_steps()) if context is not None else [],
        "cfg_cached_step_indices":
        (list(context.get_cfg_cached_steps()) if context is not None else []),
      })
  return contexts


def _restore_output_capture_registry(pipe_or_module: Any) -> None:
  """Restore Transformers output-capture registrations after object-store deserialization.

  ``PreTrainedModel.post_init()`` registers capture-capable classes, but cloudpickle bypasses it.
  Replaying initialization would reinitialize weights, so only the class-to-capture mapping is restored.

  :param pipe_or_module: Pipeline or transformer loaded in a Ray worker.
  :returns: None.
  """
  try:
    from transformers.modeling_utils import PreTrainedModel
    from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY
  except ImportError:
    return
  components = getattr(pipe_or_module, "components", None)
  roots = components.values() if isinstance(components, dict) else (pipe_or_module, )
  for root in roots:
    if not isinstance(root, torch.nn.Module):
      continue
    for module in root.modules():
      if isinstance(module, PreTrainedModel):
        # Newer Transformers registries accept the model instance and derive the string key in
        # __setitem__; older releases expose a plain dict keyed by the class string.
        key = module if type(_CAN_RECORD_REGISTRY).__setitem__ is not dict.__setitem__ else str(
          module.__class__)
        _CAN_RECORD_REGISTRY[key] = module._can_record_outputs


def _resolve_class(class_ref: str) -> type:
  """Resolve a ``module:qualname`` string returned by :func:`_qualified_class_name`.

  The format mirrors what ``copyreg._reduce_ex`` stores for a class, so it is
  round-trip-safe for standard and nested classes alike.

  :param class_ref: Encoded class reference produced by ``_qualified_class_name``.
  :returns: The resolved Python class object.
  :raises ModuleNotFoundError: The module portion of *class_ref* cannot be imported.
  :raises AttributeError: The qualname portion of *class_ref* is missing from the module.
  :raises TypeError: *class_ref* is not a string (e.g. a raw class object from an
    older cache-dit that did not use ``_qualified_class_name``).
  """

  if not isinstance(class_ref, str):
    raise TypeError(f"_resolve_class expected a 'module:qualname' string, got "
                    f"{type(class_ref).__name__} ({class_ref!r}).  This usually means "
                    f"the calling code passed a raw class object instead of using "
                    f"_qualified_class_name().")

  module_name, _, qualname = class_ref.rpartition(":")
  module = importlib.import_module(module_name)
  # qualname may contain dots for nested classes, e.g. "Outer.Inner"
  obj = module
  for part in qualname.split("."):
    obj = getattr(obj, part)
  return obj


def _maybe_compile_transformer(
  transformer: torch.nn.Module | ModelMixin,
  parallelism_config: ParallelismConfig,
) -> torch.nn.Module | ModelMixin:
  """Compile a Ray-owned transformer when requested by the parallelism config.

  :param transformer: Transformer copy already moved to the actor device and parallelized.
  :param parallelism_config: Ray-enabled parallelism configuration.
  :returns: The same transformer object after any in-place compile step.
  """

  if not parallelism_config.ray_use_compile:
    return transformer

  maybe_patch_nucleus_moe_grouped_mm_offsets(transformer)
  from torch._inductor import config as inductor_config

  compile_kwargs = ({
    "options": {
      "deterministic": True
    }
  } if parallelism_config.tp_overlap and hasattr(inductor_config, "deterministic") else {})

  compile_repeated_blocks = getattr(transformer, "compile_repeated_blocks", None)
  if callable(compile_repeated_blocks):
    logger.info("Compiling Ray-owned transformer with compile_repeated_blocks().")
    transformer.compile_repeated_blocks(**compile_kwargs)
    return transformer

  compile_module = getattr(transformer, "compile", None)
  if callable(compile_module):
    logger.info("Compiling Ray-owned transformer with nn.Module.compile().")
    transformer.compile(**compile_kwargs)
    return transformer

  logger.warning("ray_use_compile=True, but transformer does not support "
                 "compile_repeated_blocks() or nn.Module.compile(); skipping compile.")
  return transformer


class DiTTransformerWorker:
  """Ray actor body that owns one rank of a cache-dit parallel transformer.

  :param rank: Global rank assigned by the Ray engine.
  :param world_size: Number of Ray actors in the model-parallel group.
  :param parallelism_config: Parallelism configuration to apply inside the actor.
  :param master_port: TCPStore port shared by all actors.
  """

  def __init__(
    self,
    rank: int,
    world_size: int,
    parallelism_config: ParallelismConfig,
    cache_context_kwargs: dict[str, Any] | None,
    quantize_config: QuantizeConfig | None,
    master_port: int,
  ):
    self.rank = rank
    self.world_size = world_size
    self.device = _resolve_worker_device()
    if self.device.type == "cuda":
      torch.cuda.set_device(self.device)

    init_worker_process_group(
      rank=rank,
      world_size=world_size,
      master_port=master_port,
      device=self.device,
    )

    self.parallelism_config = copy.deepcopy(parallelism_config)
    self.cache_context_kwargs = copy.deepcopy(cache_context_kwargs)
    self.quantize_config = copy.deepcopy(quantize_config)
    self.parallelism_config.ray_num_workers = world_size
    if self.parallelism_config.hybrid_enabled():
      self.parallelism_config._maybe_init_hybrid_meshes()

    self.transformer: torch.nn.Module | ModelMixin | None = None

  def cache_stats(self, logging: bool = False) -> dict[str, Any]:
    """Return rank-local cache counters for the bare transformer owned by this worker.

    :param logging: Whether the summary helper logs its table; defaults to False (may log config
        warnings).
    :returns: Cache step counters and v2 per-context counters, or `{}` before loading.
    """
    if self.transformer is None:
      return {}
    from ..summary import summary

    stats = summary(self.transformer, logging=logging)
    result = {}
    if stats:
      last = stats[-1]
      result = {
        name: getattr(last, name)
        for name in (
          "accumulated_cached_steps",
          "accumulated_executed_steps",
          "accumulated_transformer_executed_steps",
          "cfg_accumulated_cached_steps",
          "cached_steps",
          "cfg_cached_steps",
        )
      }
    contexts = _collect_v2_contexts([self.transformer])
    if contexts:
      result["v2_contexts"] = contexts
    return result

  def load_transformer(self, transformer: torch.nn.Module | ModelMixin) -> dict[str, Any]:
    """Load and parallelize the transformer copy owned by this actor.

    :param transformer: CPU transformer copy from the Ray object store.
    :returns: Device placement and memory information after loading.
    """

    par_config = (self.parallelism_config
                  if not self.parallelism_config._ray_skip_native_parallelism else None)
    defer_tp_placement = par_config is not None and par_config.tp_enabled()
    self.transformer = transformer if defer_tp_placement else transformer.to(self.device)
    _restore_output_capture_registry(self.transformer)
    self.transformer.eval()
    if self.cache_context_kwargs or par_config is not None or self.quantize_config is not None:
      from ..caching.cache_interface import _enable_cache_impl
      self.transformer = _enable_cache_impl(
        self.transformer,
        parallelism_config=par_config,
        quantize_config=self.quantize_config,
        attention_backend=self.parallelism_config.attention_backend,
        **(self.cache_context_kwargs or {}),
      )
    if defer_tp_placement:
      self.transformer = self.transformer.to(self.device)
    # TODO(tp-sp): defer DiTTransformerWorker compile when _svdq_pending_quantization is active.
    self.transformer = _maybe_compile_transformer(self.transformer, self.parallelism_config)
    return self.device_info()

  def load_transformer_from_file(self, path: str) -> dict[str, Any]:
    """Load and parallelize a transformer serialized on the local filesystem.

    :param path: Path to a CPU transformer checkpoint written by the Ray engine.
    :returns: Device placement and memory information after loading.
    """

    transformer = torch.load(path, map_location="cpu", weights_only=False)
    return self.load_transformer(transformer)

  def load_transformer_from_safetensors(
    self,
    transformer_cls_ref: str,
    transformer_config: dict[str, Any],
    path: str,
  ) -> dict[str, Any]:
    """Load a diffusers transformer from a safetensors state dict.

    :param transformer_cls_ref: ``module:qualname`` string encoding the transformer class.
    :param transformer_config: Serialized transformer config passed to ``from_config``.
    :param path: Path to a safetensors state dict written by the Ray engine.
    :returns: Device placement and memory information after loading.
    """

    try:
      from safetensors.torch import load_file
    except ImportError as exc:
      raise ImportError(
        "Ray safetensors transfer requires `safetensors`. Install with "
        "`pip install cache-dit[ray,parallelism]` or `pip install safetensors`.") from exc

    transformer_cls = _resolve_class(transformer_cls_ref)
    with torch.device("meta"):
      transformer = transformer_cls.from_config(transformer_config)
    defer_tp_placement = (not self.parallelism_config._ray_skip_native_parallelism
                          and self.parallelism_config.tp_enabled())
    load_device = "cpu" if defer_tp_placement else str(self.device)
    state_dict = load_file(path, device=load_device)
    transformer.load_state_dict(state_dict, assign=True)
    return self.load_transformer(transformer)

  def load_transformer_from_pretrained(
    self,
    transformer_cls_ref: str,
    model_path: str,
    torch_dtype: torch.dtype | None,
    use_flashpack: bool,
  ) -> dict[str, Any]:
    """Load a diffusers transformer snapshot inside this actor.

    :param transformer_cls_ref: ``module:qualname`` string encoding the transformer class.
    :param model_path: Local snapshot directory written by the Ray engine.
    :param torch_dtype: Optional dtype for model loading.
    :param use_flashpack: Whether to prefer FlashPack weights during loading.
    :returns: Device placement and memory information after loading.
    """

    transformer_cls = _resolve_class(transformer_cls_ref)
    load_kwargs = {
      "use_safetensors": True,
      "use_flashpack": use_flashpack,
    }
    if torch_dtype is not None:
      load_kwargs["torch_dtype"] = torch_dtype
    transformer = transformer_cls.from_pretrained(model_path, **load_kwargs)
    return self.load_transformer(transformer)

  def ready(self) -> int:
    """Return the rank after actor initialization has completed.

    :returns: The actor rank.
    """

    return self.rank

  def device_info(self) -> dict[str, Any]:
    """Return actor device placement details for diagnostics.

    :returns: Rank, torch device, and visible accelerator ids for this actor.
    """

    info = {
      "rank": self.rank,
      "device": str(self.device),
      "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if self.device.type == "cuda":
      info["memory_allocated_mib"] = torch.cuda.memory_allocated() // 1024 // 1024
      info["memory_reserved_mib"] = torch.cuda.memory_reserved() // 1024 // 1024
    return info

  def forward(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
    """Run a transformer forward on this Ray rank.

    :param args: CPU-staged positional arguments from the main process.
    :param kwargs: CPU-staged keyword arguments from the main process.
    :returns: CPU-staged output on rank 0 and ``None`` on other ranks.
    """

    device_args = device_tensor_tree(args, self.device)
    device_kwargs = device_tensor_tree(kwargs, self.device)
    if self.transformer is None:
      raise RuntimeError("DiTTransformerWorker.forward called before load_transformer.")
    with torch.no_grad():
      output = self.transformer(*device_args, **device_kwargs)
    if self.rank != 0:
      return None
    return cpu_tensor_tree(output)

  def shutdown(self) -> None:
    """Release actor-local distributed state."""

    try:
      if self.transformer is not None:
        from ..distributed.tp_overlap import release_tp_overlap

        release_tp_overlap(self.transformer)
    finally:
      destroy_worker_process_group()


def _bind_ray_npu() -> tuple[torch.device, str]:
  """Bind the single NPU assigned and isolated by Ray."""
  import ray

  get_accelerator_ids = getattr(ray.get_runtime_context(), "get_accelerator_ids", None)
  if get_accelerator_ids is None:
    raise RuntimeError("Ascend Ray execution requires a Ray version with NPU accelerator support.")
  assigned = get_accelerator_ids().get("NPU", [])
  visible = os.environ.get(NPUPlatform.device_control_env_var)
  if len(assigned) != 1 or visible != str(assigned[0]):
    raise RuntimeError(
      f"Expected one Ray-assigned NPU isolated through {NPUPlatform.device_control_env_var}; "
      f"Ray assigned {assigned}, worker visibility is {visible!r}.")

  try:
    import torch_npu  # noqa: F401
  except ImportError as exc:
    raise RuntimeError(
      "Install torch_npu and its matching CANN runtime on the Ray worker.") from exc
  device_count = NPUPlatform.device_count()
  if device_count != 1:
    raise RuntimeError(
      f"Expected one worker-local NPU after Ray assigned {assigned[0]!r}, but torch_npu "
      f"reported {device_count}. Check the CANN runtime and use device IDs visible to the Ray "
      "node when setting ASCEND_RT_VISIBLE_DEVICES.")

  # The assigned ID is relative to the Ray node. The isolated worker sees npu:0.
  NPUPlatform.set_device(0)
  device = torch.device("npu", NPUPlatform.current_device())
  if device.index != 0:
    raise RuntimeError(f"Expected worker-local npu:0 after binding, got {device}.")
  return device, str(assigned[0])


class DiTPipelineWorker:
  """Ray actor body that owns one full pipeline and one distributed rank.

  :param rank: Global rank assigned by the Ray engine.
  :param world_size: Number of Ray actors in the model-parallel group.
  :param parallelism_config: Parallelism configuration to apply inside the actor.
  :param master_port: TCPStore port shared by all actors.
  """

  def __init__(
    self,
    rank: int,
    world_size: int,
    parallelism_config: ParallelismConfig,
    cache_context_kwargs: dict[str, Any] | None,
    quantize_config: QuantizeConfig | None,
    master_port: int,
  ):
    self.rank = rank
    self.world_size = world_size
    self._npu_id = None
    use_mindiesd = (quantize_config is not None
                    and quantize_config.backend == QuantizeBackend.MINDIESD)
    if (parallelism_config.ray_worker_options.get("resources") or {}).get("NPU", 0) > 0:
      self.device, self._npu_id = _bind_ray_npu()
      if use_mindiesd:
        from ..quantization.mindiesd import require_mindiesd_runtime

        require_mindiesd_runtime()
    else:
      if use_mindiesd:
        raise ValueError("MindIE-SD W8A8 requires an NPU Ray worker.")
      self.device = _resolve_worker_device()
      if self.device.type == "cuda":
        torch.cuda.set_device(self.device)

      init_worker_process_group(
        rank=rank,
        world_size=world_size,
        master_port=master_port,
        device=self.device,
      )

    self.parallelism_config = copy.deepcopy(parallelism_config)
    self.cache_context_kwargs = copy.deepcopy(cache_context_kwargs)
    self.quantize_config = copy.deepcopy(quantize_config)
    self.parallelism_config.ray_num_workers = world_size
    if self.parallelism_config.hybrid_enabled():
      self.parallelism_config._maybe_init_hybrid_meshes()

    self.pipe: DiffusionPipeline | None = None

  def load_pipeline(self, pipe: DiffusionPipeline) -> dict[str, Any]:
    """Load a pipeline copy and parallelize its transformer inside this actor.

    :param pipe: CPU pipeline copy from the Ray object store.
    :returns: Device placement and memory information after loading.
    """
    return self._setup_pipeline(pipe)

  def _compile_transformer_after_quantize(self, pipe: DiffusionPipeline, name: str,
                                          transformer: torch.nn.Module) -> None:
    assign_transformer(
      pipe,
      _maybe_compile_transformer(transformer, self.parallelism_config),
      name=name,
    )

  def _setup_pipeline(
    self,
    pipe: DiffusionPipeline,
    *,
    preserve_factory_offload: bool = False,
  ) -> dict[str, Any]:
    use_mindiesd = getattr(self.quantize_config, "backend", None) == QuantizeBackend.MINDIESD
    skip_initial_move = should_skip_initial_few_shot_pipeline_move_from_config(self.quantize_config)
    adaln_enabled = (self.parallelism_config.ray_adaln_host_residency
                     or self.parallelism_config.ray_adaln_online)
    serialized_svdq_offload = (self.quantize_config is None
                               and self.parallelism_config.ray_offload_type == "svdq")
    offload_enabled = (adaln_enabled or serialized_svdq_offload
                       or self.parallelism_config.ray_offload_type in (
                         "layerwise",
                         "cpu_offload",
                         "sequential_cpu_offload",
                         "adaln_host",
                         "adaln_online",
                       ))
    if adaln_enabled and skip_initial_move:
      raise ValueError("Ray AdaLN host/online placement cannot be combined with SVDQ few-shot "
                       "layerwise offload; the quantization controller must own initial placement.")
    par_config = (self.parallelism_config
                  if not self.parallelism_config._ray_skip_native_parallelism
                  and self.parallelism_config.backend != ParallelismBackend.NONE else None)
    transformer_names = {name for name, _ in iter_transformer_modules(pipe)}

    def place_components(current_pipe) -> None:
      for name, component in current_pipe.components.items():
        if not isinstance(component, torch.nn.Module):
          continue
        if offload_enabled:
          continue
        if preserve_factory_offload and get_layerwise_offload_handles(component):
          continue
        if (skip_initial_move or use_mindiesd) and name in transformer_names:
          continue
        component.to(self.device)

    if par_config is None and not use_mindiesd:
      place_components(pipe)
    elif par_config is not None:
      logger.info("Deferring pipeline component placement until after worker-local parallelism.")
    if adaln_enabled:
      logger.info("Deferring all pipeline component placement to the AdaLN residency helper.")
    if skip_initial_move:
      logger.info("Skipping initial transformer move because SVDQ few-shot layerwise collection "
                  "owns its placement; other pipeline components use the worker device.")
    self.pipe = pipe
    _restore_output_capture_registry(self.pipe)
    self.pipe.set_progress_bar_config(disable=True)
    transformer_name, transformer = resolve_transformer(self.pipe)
    if transformer is None:
      raise ValueError("The pipeline has no transformer to set up.")
    transformer.eval()
    # MindIE-SD moves the quantized Transformer itself. Keep its BF16 weights
    # on CPU during setup and preserve the native CLI's single-Transformer scope.
    quantize_config = None if use_mindiesd else self.quantize_config
    if self.cache_context_kwargs or par_config is not None or quantize_config is not None:
      from ..caching.cache_interface import _enable_cache_impl
      if offload_enabled and par_config is not None:
        from ..distributed.tensor_parallel.sharding import defer_tp_device_move
        device_cm = defer_tp_device_move(True)
      else:
        device_cm = nullcontext()
      with device_cm:
        self.pipe = _enable_cache_impl(
          self.pipe,
          parallelism_config=par_config,
          quantize_config=quantize_config,
          attention_backend=self.parallelism_config.attention_backend,
          **(self.cache_context_kwargs or {}),
        )
    elif self.parallelism_config.attention_backend not in (None, "native"):
      from ..attention import set_attn_backend
      set_attn_backend(self.pipe, self.parallelism_config.attention_backend)
    if use_mindiesd:
      from ..quantization.mindiesd import quantize_mindiesd_transformer

      quantize_mindiesd_transformer(self.pipe, self.quantize_config)
    if self.parallelism_config.ray_text_encoder_quantize_config is not None:
      from ..quantization.components import quantize_text_encoder
      quantize_text_encoder(self.pipe, self.parallelism_config.ray_text_encoder_quantize_config)
    if par_config is not None or use_mindiesd:
      place_components(self.pipe)

    if self.parallelism_config.ray_use_compile:
      auto_adapter = getattr(self.pipe, "_cache_dit_auto_adapter", None)
      if auto_adapter is not None and getattr(auto_adapter, "_deferred_transformer",
                                              None) is not None:
        # A deferred auto probe has not discovered the repeated blocks yet, so compiling now would
        # compile an empty structure and the result would then be thrown away by `mock_blocks`.
        # Register the same work as an after-probe callback instead.
        logger.info("Deferring Ray transformer compilation until the auto probe has run.")
        callbacks = getattr(auto_adapter, "_after_probe_callbacks", None)
        if callbacks is None:
          callbacks = []
          auto_adapter._after_probe_callbacks = callbacks

        def _compile_after_probe() -> None:
          for name, current_transformer in iter_transformer_modules(self.pipe):
            if should_defer_few_shot_compile(current_transformer):
              register_deferred_few_shot_compile_callback(
                self.pipe,
                current_transformer,
                name,
                self._compile_transformer_after_quantize,
              )
            else:
              assign_transformer(
                self.pipe,
                _maybe_compile_transformer(current_transformer, self.parallelism_config),
                name=name,
              )

        callbacks.append(_compile_after_probe)
      else:
        for name, current_transformer in iter_transformer_modules(self.pipe):
          if should_defer_few_shot_compile(current_transformer):
            register_deferred_few_shot_compile_callback(
              self.pipe,
              current_transformer,
              name,
              self._compile_transformer_after_quantize,
            )
          else:
            assign_transformer(
              self.pipe,
              _maybe_compile_transformer(current_transformer, self.parallelism_config),
              name=name,
            )
    register_deferred_few_shot_pipeline_move_callbacks(self.pipe, self.device)

    from ..compile.components import compile_controlnet, compile_text_encoder, compile_vae
    if self.parallelism_config.ray_compile_text_encoder:
      compile_text_encoder(self.pipe)
    if self.parallelism_config.ray_compile_controlnet:
      compile_controlnet(self.pipe)
    if self.parallelism_config.ray_compile_vae:
      compile_vae(self.pipe, **self.parallelism_config.ray_vae_compile_kwargs)
    if offload_enabled or self.parallelism_config.ray_vae_tiling or self.parallelism_config.ray_vae_slicing:
      import argparse
      from ..offload.components import (
        maybe_adaln_host_residency,
        maybe_cpu_offload,
        maybe_generic_module_offload,
        maybe_vae_tiling_or_slicing,
      )

      offload_kwargs = {
        **(self.parallelism_config.ray_adaln_kwargs or {}),
        **(self.parallelism_config.ray_offload_kwargs or {}),
      }
      args = argparse.Namespace(
        adaln_host_residency=self.parallelism_config.ray_adaln_host_residency,
        adaln_online=self.parallelism_config.ray_adaln_online,
        vae_tiling=self.parallelism_config.ray_vae_tiling,
        vae_slicing=self.parallelism_config.ray_vae_slicing,
        parallel_vae="vae" in (self.parallelism_config.extra_parallel_modules or []),
        **offload_kwargs,
      )
      maybe_vae_tiling_or_slicing(args, self.pipe)
      with torch.no_grad():
        if adaln_enabled:
          maybe_adaln_host_residency(args, self.pipe)
        else:
          maybe_cpu_offload(args, self.pipe)
          maybe_generic_module_offload(args, self.pipe)
    return self.device_info()

  def load_pipeline_from_pretrained(
    self,
    pipe_cls_ref: str,
    model_path: str,
    torch_dtype: torch.dtype | None,
    use_flashpack: bool,
    custom_class_map: dict[str, str] | None = None,
  ) -> dict[str, Any]:
    """Load a pipeline from its pretrained directory inside this actor.

    :param pipe_cls_ref: ``module:qualname`` string encoding the pipeline class.
    :param model_path: Local path or model id passed to ``from_pretrained``.
    :param torch_dtype: Optional dtype for model loading.
    :param use_flashpack: Whether to prefer FlashPack weights during loading.
    :param custom_class_map: Optional ``{class_name: module:qualname}`` registry
      for custom components whose classes diffusers cannot resolve via its normal
      module-lookup heuristics.  Missing classes are monkey-patched into the
      appropriate ``diffusers.pipelines`` submodule before ``from_pretrained``
      runs, and cleaned up afterwards.
    :returns: Device placement and memory information after loading.
    """

    pipe_cls = _resolve_class(pipe_cls_ref)

    # Detect and monkey-patch custom component classes that diffusers will not
    # be able to resolve through its normal pipeline-module lookup.
    patched_attrs: list[tuple[Any, str]] = []
    if custom_class_map:
      try:
        from diffusers import pipelines as diffusers_pipelines
      except ImportError:
        diffusers_pipelines = None

      if diffusers_pipelines is not None:
        model_index_path = os.path.join(model_path, "model_index.json")
        try:
          with open(model_index_path, "r") as f:
            model_index = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
          model_index = {}

        for component_name, entry in model_index.items():
          if component_name.startswith("_"):
            continue
          if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            continue
          library_name, class_name = entry
          if library_name is None or class_name is None:
            continue
          if not hasattr(diffusers_pipelines, library_name):
            continue
          pipeline_module = getattr(diffusers_pipelines, library_name)
          if hasattr(pipeline_module, class_name):
            # Class already exists in that pipelines submodule — nothing to do
            continue
          # Class missing — look it up in the custom class map
          if class_name not in custom_class_map:
            logger.warning(f"Component '{component_name}' references class '{class_name}' "
                           f"in pipelines submodule '{library_name}', but the class is not "
                           f"exported there and no entry exists in custom_class_map. "
                           f"from_pretrained may fail.")
            continue
          try:
            actual_class = _resolve_class(custom_class_map[class_name])
          except Exception as exc:
            logger.warning(f"Failed to resolve custom class '{class_name}' via "
                           f"'{custom_class_map[class_name]}': {exc}. "
                           f"from_pretrained may fail.")
            continue
          setattr(pipeline_module, class_name, actual_class)
          patched_attrs.append((pipeline_module, class_name))
          logger.info(f"Monkey-patched custom class '{class_name}' into "
                      f"diffusers.pipelines.{library_name} for from_pretrained.")

    try:
      load_kwargs = {}
      if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
      load_kwargs["use_safetensors"] = True
      load_kwargs["use_flashpack"] = use_flashpack
      pipe = pipe_cls.from_pretrained(model_path, **load_kwargs)
    finally:
      # Clean up monkey-patches so other callers see the original module state
      for pipeline_module, class_name in patched_attrs:
        try:
          delattr(pipeline_module, class_name)
        except AttributeError:
          pass

    if is_modular_pipeline(pipe):
      raise ValueError("Ray from_pretrained transport does not support ModularPipeline; pass an "
                       "initialized pipeline through the object store or use ray_transfer_fn.")
    return self.load_pipeline(pipe)

  def load_pipeline_with_init_fn(
    self,
    fn: Callable[[], Any],
    cache_context_kwargs: dict[str, Any] | None,
    quantize_config: QuantizeConfig | None,
  ) -> dict[str, Any]:
    """Load a pipeline by calling a user-provided initialize function on this actor.

    :param fn: A zero-argument callable that returns a standard or modular pipeline.
    :param cache_context_kwargs: Optional cache context keyword arguments to pass to
      ``_enable_cache_impl`` after the pipeline is created.
    :param quantize_config: Optional quantization configuration to apply.
    :returns: Device placement and memory information after loading.
    """

    pipe = fn()
    if not is_pipeline(pipe):
      raise TypeError(
        f"ray_transfer_fn must return a standard or modular pipeline, got {type(pipe).__name__}.")
    return self._setup_pipeline(
      pipe,
      preserve_factory_offload=self.parallelism_config.ray_preserve_factory_offload,
    )

  def ready(self) -> int:
    """Return the rank after actor initialization has completed.

    :returns: The actor rank.
    """

    return self.rank

  def device_info(self) -> dict[str, Any]:
    """Return actor device placement details for diagnostics.

    :returns: Rank, torch device, and visible accelerator ids for this actor.
    """

    info = {
      "rank": self.rank,
      "device": str(self.device),
      "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if self.device.type == "cuda":
      info["memory_allocated_mib"] = torch.cuda.memory_allocated() // 1024 // 1024
      info["memory_reserved_mib"] = torch.cuda.memory_reserved() // 1024 // 1024
    elif self.device.type == "npu":
      info["npu_id"] = self._npu_id
      info["ascend_rt_visible_devices"] = os.environ.get(NPUPlatform.device_control_env_var)
      info["memory_allocated_mib"] = torch.npu.memory_allocated(self.device) // 1024 // 1024
      info["memory_reserved_mib"] = torch.npu.memory_reserved(self.device) // 1024 // 1024
    return info

  def few_shot_ready(self) -> bool:
    """Return this actor's SVDQ few-shot materialization state.

    :returns: True when no actor-local transformer remains pending.
    """

    return local_few_shot_ready(self.pipe)

  def cache_stats(self, logging: bool = False) -> dict[str, Any]:
    """Return the rank-local cache counters as a serializable mapping.

    :param logging: Whether the summary helper should log its table.
    :returns: Cache step counters, or an empty mapping before the pipeline is loaded.
    """

    if self.pipe is None:
      return {}
    from ..summary import summary

    stats = summary(self.pipe, logging=logging)
    if not stats:
      return {}
    last = stats[-1]
    result = {
      name: getattr(last, name)
      for name in (
        "accumulated_cached_steps",
        "accumulated_executed_steps",
        "accumulated_transformer_executed_steps",
        "cfg_accumulated_cached_steps",
        "cached_steps",
        "cfg_cached_steps",
      )
    }
    transformers = [module for _, module in iter_transformer_modules(self.pipe)]
    for transformer in getattr(self.pipe, "__dict__", {}).get("_cache_dit_cached_transformers", []):
      if all(transformer is not wired for wired in transformers):
        transformers.append(transformer)
    contexts = _collect_v2_contexts(transformers)
    if contexts:
      result["v2_contexts"] = contexts
    return result

  def call(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any | None:
    """Run a full pipeline call on this Ray rank.

    :param args: Positional arguments from the main process.
    :param kwargs: Keyword arguments from the main process.
    :returns: Pipeline output on rank 0 and ``None`` on other ranks.
    """

    if self.pipe is None:
      raise RuntimeError("DiTPipelineWorker.call called before load_pipeline.")
    device_args = device_tensor_tree(args, self.device)
    device_kwargs = device_tensor_tree(kwargs, self.device)
    generator = device_kwargs.get("generator")
    if isinstance(generator, RayGeneratorSpec):
      device_kwargs["generator"] = generator.materialize(self.device)
    with torch.no_grad():
      output = self.pipe(*device_args, **device_kwargs)
    maybe_finalize_deferred_svdq_pipe_move(self.pipe)
    raise_deferred_svdq_error(self.pipe)
    if self.rank != 0:
      return None
    return cpu_tensor_tree(output)

  def shutdown(self) -> None:
    """Release actor-local distributed state."""

    try:
      if self.pipe is not None:
        cleanup_pending_few_shot(self.pipe)
        from ..distributed.tp_overlap import release_tp_overlap

        release_tp_overlap(self.pipe)
    finally:
      destroy_worker_process_group()


# Backward-compatible import names; Ray reports the semantic class names in worker logs.
RayTransformerWorker = DiTTransformerWorker
RayPipelineWorker = DiTPipelineWorker
