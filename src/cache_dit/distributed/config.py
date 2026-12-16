import sys
import torch
import dataclasses
import torch.distributed as dist
from typing import Optional, Dict, Any, List, Literal, Union
from .backend import ParallelismBackend
from .quant_utils import normalize_quant_communicate_kwargs
from ..logger import init_logger

logger = init_logger(__name__)
_MAX_HEAD_GROUPS = 4
_TP_BACKENDS = ("dtensor", "native")
_TP_DISALLOWED_OFFLOADS = ("cpu_offload", "sequential_cpu_offload", "layerwise", "svdq")
_TP_NATIVE_DISALLOWED_FP4_PREFIXES = ("float4", "nvfp4", "nfp4", "mxfp4")


# TODO(tp-sp): Zero-import probe for DTensor-free native TensorParallelLinear layers so default
# tp_backend='dtensor' runs never import cache_dit.distributed.tp.
def tp_linear_class() -> type[torch.nn.Module] | None:
  """Return ``TensorParallelLinear`` when already imported, else ``None`` (zero-import probe)."""

  mod = sys.modules.get("cache_dit.distributed.tp.layers")
  return None if mod is None else mod.TensorParallelLinear


def tp_linear_candidate_names(name: str, module: torch.nn.Module) -> tuple[str, ...]:
  """Return wrapper, inner ``.linear``, and pre-fusion source names for a native TP layer."""

  # TorchAO traverses `submod.linear` directly as `<name>.linear`; include it alongside the wrapper
  # and pre-fusion source names so SP guards and layer filters match consistently across backends.
  inner_name = f"{name}.linear" if name else "linear"
  return (name, inner_name, *module._source_layer_names)


# TODO(tp-sp): Single-source module probe used by quantization/offload guards to distinguish
# zero-DTensor native TP / TP-SP modules from default DTensor TP modules.
def module_tp_flags(module: torch.nn.Module) -> tuple[str, bool, bool]:
  """Return ``(tp_backend, tp_overlap, tp_sequence_parallel)`` active on ``module``."""

  from .parallel.hooks import unwrap_module
  from ..utils import check_text_encoder

  target = unwrap_module(module)
  tp_linear_cls = tp_linear_class()
  has_tp_linear = False
  has_sp_linear = False
  if tp_linear_cls is not None:
    for sub in target.modules():
      if isinstance(sub, tp_linear_cls):
        has_tp_linear = True
        if sub.is_sequence_parallel:
          has_sp_linear = True
          break
  is_te = check_text_encoder(target)
  par_cfg = None if is_te else getattr(target, "_parallelism_config", None)
  has_overlap = bool(
    getattr(module, "_cache_dit_tp_overlap_sessions", None)
    or getattr(target, "_cache_dit_tp_overlap_sessions", None)
    or getattr(target, "_cache_dit_tp_overlap_pending", False)
    or getattr(par_cfg, "tp_overlap", False))
  has_sp = has_sp_linear or bool(
    getattr(target, "_cache_dit_tp_sp_hooks", None)
    or getattr(par_cfg, "tp_sequence_parallel", False))
  has_native = has_tp_linear or has_sp or (
    not is_te and (getattr(target, "_cache_dit_tp_runtime", None) is not None
                   or getattr(par_cfg, "tp_backend", "dtensor") == "native"))
  return "native" if has_native else "dtensor", has_overlap, has_sp


def validate_tp_compatibility(
  *,
  tp_backend: str = "dtensor",
  tp_overlap: bool = False,
  tp_sequence_parallel: bool = False,
  tp_size: int | None = None,
  ulysses_async: bool = False,
  quant_type: str | None = None,
  offload_type: str | None = None,
  svdq_few_shot: bool = False,
  enable_seacache: bool = False,
  enable_softcache: bool = False,
) -> None:
  """Fail fast on unsupported TP backend, overlap, and sequence-parallel combinations."""

  if tp_backend not in _TP_BACKENDS:
    raise ValueError(f"tp_backend must be one of {_TP_BACKENDS}, got {tp_backend!r}.")
  if tp_backend == "native" and tp_size is not None and tp_size <= 1:
    raise ValueError(
      f"tp_backend='native' requires tensor parallelism with tp_size > 1, got tp_size={tp_size}.")
  if tp_sequence_parallel and tp_backend != "native":
    raise ValueError("tp_sequence_parallel=True is not supported by the default DTensor TP "
                     "backend; pass tp_backend='native' explicitly to opt into the zero-DTensor "
                     "TP-SP fast path.")
  if tp_overlap and tp_size is not None and tp_size not in (2, 4):
    raise ValueError(
      f"tp_overlap=True requires tensor parallelism with tp_size in (2, 4), got tp_size={tp_size}.")
  # TODO(tp-sp): TP-SP ReduceScatter/AllGather overlap currently supports tp_size=2 only (tp_size=4
  # RS/AG CUDA overlap kernels are not yet implemented).
  if tp_overlap and tp_sequence_parallel and tp_size is not None and tp_size != 2:
    raise ValueError(
      f"tp_sequence_parallel=True with tp_overlap=True requires tp_size=2, got tp_size={tp_size}.")

  quant_lower = (quant_type or "").lower()
  # TODO(tp-sp): bitsandbytes 4-bit quantization is not yet supported with native TP or tp_overlap.
  if (tp_backend == "native" or tp_overlap) and quant_lower in ("bitsandbytes_4bit", "bnb_4bit"):
    raise ValueError(
      "tp_backend='native' / tp_overlap=True cannot be combined with bitsandbytes 4-bit "
      "quantization.")
  # TODO(tp-sp): SVDQuant layers are not yet supported on tp_backend='native'.
  if tp_backend == "native" and quant_lower.startswith("svdq"):
    raise ValueError(
      f"tp_backend='native' does not yet support SVDQuant quantization ({quant_type!r}); use "
      "tp_backend='dtensor' instead.")
  # TODO(tp-sp): Deferred SVDQ few_shot materialization is not yet supported with tp_overlap=True.
  if tp_overlap and svdq_few_shot:
    raise ValueError("tp_overlap=True cannot be combined with SVDQ few_shot quantization.")
  # TODO(tp-sp): FP4/MXFP4 quantization is not yet supported on tp_backend='native'.
  if tp_backend == "native" and quant_lower.startswith(_TP_NATIVE_DISALLOWED_FP4_PREFIXES):
    raise ValueError(
      f"tp_backend='native' does not yet support FP4/MXFP4 quantization ({quant_type!r}); use "
      "tp_backend='dtensor' instead.")
  # TODO(tp-sp): float8_per_tensor activation all-gather is not yet supported under TP-SP.
  if tp_sequence_parallel and quant_lower == "float8_per_tensor":
    raise ValueError("tp_sequence_parallel=True cannot be combined with float8_per_tensor "
                     "quantization; use float8_per_row or float8_per_block.")
  # TODO(tp-sp): Model-specific ulysses_async patches are not compatible with TP-SP; use
  # ulysses_head_chunk instead.
  if tp_sequence_parallel and ulysses_async:
    raise ValueError("tp_sequence_parallel=True cannot be combined with ulysses_async=True; "
                     "use ulysses_head_chunk=True instead.")
  # TODO(tp-sp): SeaCache/SoftCache are not yet supported on tp_backend='native'.
  if tp_backend == "native" and (enable_seacache or enable_softcache):
    raise ValueError(
      "tp_backend='native' does not yet support SeaCache/SoftCache; use tp_backend='dtensor' or "
      "standard DBCache.")
  # TODO(tp-sp): Non-AdaLN offload modes (cpu_offload, sequential_cpu_offload, layerwise, svdq)
  # are not yet supported with tp_backend='native' or tp_overlap=True.
  if (tp_backend == "native" or tp_overlap) and offload_type in _TP_DISALLOWED_OFFLOADS:
    mode = "tp_backend='native'" if tp_backend == "native" else "tp_overlap=True"
    raise ValueError(f"{mode} cannot be combined with offload type {offload_type!r}.")


@dataclasses.dataclass
class ParallelismConfig:
  """Describe how cache-dit should shard work across multiple processes.

  This configuration unifies context parallelism, tensor parallelism, and hybrid parallel execution
  for cache-dit transformers and selected extra modules such as text encoders, VAEs, or ControlNets.
  It also owns the derived device-mesh state that backend dispatchers use after validation.
  """

  # Parallelism backend, defaults to AUTO. We will auto select the backend
  # based on the parallelism configuration.
  backend: ParallelismBackend = ParallelismBackend.AUTO
  # Context parallelism config
  # ulysses_size (`int`, *optional*):
  #   The degree of ulysses parallelism.
  ulysses_size: int = None
  # ring_size (`int`, *optional*):
  #   The degree of ring parallelism.
  ring_size: int = None
  # Tensor parallelism config
  # tp_size (`int`, *optional*):
  #   The degree of tensor parallelism.
  tp_size: int = None
  # Use identical full CPU weights on every rank to initialize supported TP projections.
  local_weight_shards: bool = dataclasses.field(default=False, kw_only=True)
  # Select tensor parallelism implementation: "dtensor" keeps PyTorch DTensor TP (default),
  # while "native" opts into the zero-DTensor pure-local TP / 2D TP-SP fast path on planners
  # registered with supports_tp_sp=True.
  tp_backend: Literal["dtensor", "native"] = dataclasses.field(default="dtensor", kw_only=True)
  # Enable SM120 rowwise GEMM + PCIe AllReduce overlap (native FP8, SVDQ W8A8, BF16), or
  # TP2 ReduceScatter + AllGather overlap when combined with tp_backend="native" and
  # tp_sequence_parallel=True.
  tp_overlap: bool = dataclasses.field(default=False, kw_only=True)
  # Enable 2D TP + Sequence Parallelism on the explicit native TP fast path (requires
  # tp_backend="native" and a planner registered with supports_tp_sp=True).
  tp_sequence_parallel: bool = dataclasses.field(default=False, kw_only=True)

  # Ray wrapper config
  # use_ray (`bool`, *optional*):
  #   Whether cache-dit should manage distributed workers through Ray instead of requiring users to
  #   launch the program with torchrun.
  use_ray: bool = False
  # ray_num_workers (`int`, *optional*):
  #   Number of Ray GPU actors. Defaults to the parallel world size derived from the parallelism
  #   fields.
  ray_num_workers: Optional[int] = None
  # ray_address (`str`, *optional*):
  #   Ray cluster address forwarded to ray.init.
  ray_address: Optional[str] = None
  # ray_runtime_env (`dict`, *optional*):
  #   Runtime environment forwarded to ray.init.
  ray_runtime_env: Optional[Dict[str, Any]] = None
  # ray_init_kwargs (`dict`, *optional*):
  #   Extra keyword arguments forwarded to ray.init.
  ray_init_kwargs: Dict[str, Any] = dataclasses.field(
    default_factory=lambda: {"include_dashboard": False}, )
  # ray_worker_options (`dict`, *optional*):
  #   Extra options forwarded to Ray actor `.options(...)`.
  ray_worker_options: Dict[str, Any] = dataclasses.field(default_factory=dict)
  # ray_master_port (`int`, *optional*):
  #   TCPStore port used by Ray workers to initialize torch.distributed.
  ray_master_port: int = 0
  # ray_auto_shutdown (`bool`, *optional*):
  #   Whether the wrapper should shutdown Ray when disabling cache if it initialized Ray itself.
  ray_auto_shutdown: bool = True
  # ray_transfer_backend (`str`, *optional*):
  #   How to move the model copy to Ray workers. "auto" uses a local safetensors file for
  #   diffusers ModelMixin instances, save_pretrained snapshots for saveable diffusers pipelines,
  #   and Ray object store for smaller generic modules.
  ray_transfer_backend: str = "auto"
  # ray_transfer_custom_obj (`bool`, *optional*):
  #   When True (default), the Ray pipeline engine post-processes model_index.json to fix
  #   misclassified custom component library names, and passes a custom_class_map to workers
  #   for monkey-patch fallback during from_pretrained.  Set to False to disable this
  #   behaviour (e.g. for debugging or when all components are standard diffusers classes).
  ray_transfer_custom_obj: bool = True
  # ray_use_flashpack (`bool`, *optional*):
  #   Whether Ray model snapshots should call save_pretrained/from_pretrained with
  #   use_flashpack=True. Requires flashpack and a diffusers version that supports it.
  ray_use_flashpack: bool = False
  # ray_use_compile (`bool`, *optional*):
  #   Whether Ray workers should compile the executable transformer copy after loading and native
  #   parallelization. If available, compile_repeated_blocks() is preferred over nn.Module.compile().
  ray_use_compile: bool = False
  # ray_compile_text_encoder / ray_compile_controlnet / ray_compile_vae (`bool`, *optional*):
  #   Whether Ray workers should compile the corresponding non-transformer components after
  #   native parallelization and quantization. These flags are independent of ray_use_compile.
  ray_compile_text_encoder: bool = False
  ray_compile_controlnet: bool = False
  ray_compile_vae: bool = False
  # Serializable component options applied inside each Ray pipeline worker.
  ray_vae_compile_kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)
  ray_text_encoder_quantize_config: Optional[Any] = None
  ray_offload_type: Optional[str] = None
  ray_offload_kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)
  ray_vae_tiling: bool = False
  ray_vae_slicing: bool = False
  # ray_allow_single_worker (`bool`, *optional*):
  #   Whether the pipeline-level Ray engine may own exactly one actor. Defaults to False to
  #   preserve the existing multi-worker requirement; serving enables it explicitly.
  ray_allow_single_worker: bool = False
  # ray_shutdown_timeout_s (`float`, *optional*):
  #   Optional timeout for actor shutdown before remaining actors are killed. None keeps the
  #   existing unbounded wait.
  ray_shutdown_timeout_s: Optional[float] = None
  # ray_transfer_fn (`Callable`, *optional*):
  #   A user-provided zero-argument function that each Ray worker calls to obtain a
  #   ``DiffusionPipeline`` instance.  When set, ``ray_transfer_backend`` is ignored
  #   and the entire serialization/deserialization path is bypassed.  The function
  #   is passed to workers via the Ray object store (``ray.put``), so it must be
  #   serializable by cloudpickle — avoid capturing large objects in closures.
  #   Only supported for pipeline-level Ray wrapper (``enable_cache(pipe, ...)``).
  ray_transfer_fn: Optional[Any] = None
  # The factory must place the non-offloaded state of each preserved component.
  ray_preserve_factory_offload: bool = dataclasses.field(default=False, kw_only=True)
  # Install AdaLN host residency or online plans after worker-local optimization. The kwargs contain
  # only serializable CLI values needed by the shared offload helper, never modules or CUDA objects.
  ray_adaln_host_residency: bool = False
  ray_adaln_online: bool = False
  ray_adaln_kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)
  # Internal test hook: skip cache-dit native parallel planner inside Ray workers.
  _ray_skip_native_parallelism: bool = False

  # cp_plan: (`cp plan`, *optional*):
  #   The custom context parallelism plan pass by user.
  cp_plan: Optional[Any] = None
  # attention_backend: (`str`, *optional*):
  #   The attention backend for parallel attention,
  #   e.g, 'native', 'flash', 'flash_varlen', 'sage', '_flash_3', etc.
  attention_backend: Optional[str] = None
  # ulysses_anything: (`bool`, *optional*):
  #   Whether to enable the ulysses anything attention (namely, UAA.)
  #   to support arbitrary sequence length and arbitrary number of heads.
  ulysses_anything: Optional[bool] = False
  # quant_communicate_kwargs: (`Dict[str, Any]`, *optional*):
  #   Low-precision Ulysses communication options: bits=4/6/8 (FP4 only per_group_16),
  #   quant_type=per_token/per_group_16/per_group_32, and quantize_k (default True when enabled).
  #   Empty disables communication quantization.
  quant_communicate_kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)
  # ulysses_async: (`bool`, *optional*):
  #   Whether to enable model-specific async Ulysses attention patches that overlap a model's
  #   QKV projection with communication. Requires a registered per-model planner/wrapper.
  ulysses_async: Optional[bool] = False
  # ulysses_head_chunk: (`bool`, *optional*):
  #   Generalize Async Ulysses with Head Chunk: pipeline QKVO all-to-all per head group while
  #   calling the selected backend's regular forward op. It needs no model-specific async-QKV
  #   planner adaptation, and it is mutually exclusive with `ulysses_async`. FFPA + head chunk is
  #   recommended on PRO 5000: measured FLUX results beat native SDPA, FA2, and FlashInfer.
  #   Requires pure Ulysses CP2/CP4 and fp16/bf16 communication tensors. It can be combined with
  #   `ulysses_anything` (uneven local sequence lengths), `quant_communicate_kwargs` (FP4/FP6/FP8
  #   communication, bf16 inputs only) and tensor parallelism (hybrid Ulysses x TP, where the head
  #   count it splits is the TP-sharded one), but not with ring.
  ulysses_head_chunk: Optional[bool] = False
  # ulysses_head_chunk_groups: (`int`, *optional*):
  #   Number of head groups in flight at once. 0 auto-selects from the batch, shape, device,
  #   Ulysses degree and regular forward op; on PRO 5000 with B1 and CP4 above 4096 global tokens,
  #   non-FFPA ops conservatively use G1. Manual values always take precedence.
  ulysses_head_chunk_groups: int = 0
  # extra_parallel_kwargs: (`Dict[str, Any]`, *optional*):
  #   Extra model-specific options forwarded to downstream CP planners and
  #   attention patches via ``_ContextParallelConfig.extra_kwargs``. Unlike the
  #   deprecated ``parallel_kwargs`` (which maps to ParallelismConfig fields),
  #   these keys are opaque to cache-dit, e.g.,
  #   {"boogu_double_stream_cp": False} to opt out of the Boogu double-stream
  #   CP wrapper (on by default).
  extra_parallel_kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)
  # ring_rotate_method: (`str`, *optional*):
  #   The ring rotate method, default is `p2p`:
  #   'p2p': Use batch_isend_irecv ops to rotate the key and value tensors.
  #       This method is more efficient due to th better overlap of communication
  #       and computation (default)
  #   'allgather': Use allgather to gather the key and value tensors.
  ring_rotate_method: Optional[str] = "p2p"
  # ring_convert_to_fp32: (`bool`, *optional*):
  #   Whether to convert the value output and lse of ring
  #   attention to fp32. Default to True to avoid numerical issues.
  ring_convert_to_fp32: Optional[bool] = True
  # extra_parallel_modules: (`List[str]` or `List[torch.nn.Module]`, *optional*):
  #   The list of extra modules that need to be parallelized, e.g.,
  #   text encoder and VAE. The value can be a list of module names
  #   or a list of module instances, e.g., ["text_encoder", "vae"]
  #   or [pipe.text_encoder, pipe.vae].
  extra_parallel_modules: Optional[List[Union[str, torch.nn.Module]]] = dataclasses.field(
    default_factory=list)

  # Deprecated: Will be removed in future versions, please use the explicit fields in
  # parallelism_config instead. This field is still kept here for backward compatibility,
  # but it will not be used in the codebase anymore.
  parallel_kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)

  # Flags to indicate whether the model has extra modules that need
  # parallelism, users should never use these flags directly.
  _has_text_encoder: bool = False
  _has_auto_encoder: bool = False
  _has_controlnet: bool = False

  # Meshes for hybrid parallelism: CP/SP + TP (internal use only)
  # 3D mesh dim name: [ring, ulysses, tp], the tp dim is always the
  # last dim for better compatibility with PyTorch's 1D tensor parallelism.
  # Namely, we firstly perform sharding at sequence dimensions (ring, ulysses)
  # and then perform sharding at feature dimension (tp). This design can also
  # allow better flexibility to support different parallelism combinations,
  # e.g., only TP, or only CP/SP.
  _mesh: Optional[dist.device_mesh.DeviceMesh] = None
  _cp_mesh: Optional[dist.device_mesh.DeviceMesh] = None
  _tp_mesh: Optional[dist.device_mesh.DeviceMesh] = None
  _flat_mesh: Optional[dist.device_mesh.DeviceMesh] = None
  _flat_cp_mesh: Optional[dist.device_mesh.DeviceMesh] = None
  _flat_tp_mesh: Optional[dist.device_mesh.DeviceMesh] = None
  _rank: Optional[int] = None
  _cp_rank: Optional[int] = None
  _tp_rank: Optional[int] = None
  _world_size: Optional[int] = None
  _cp_world_size: Optional[int] = None
  _tp_world_size: Optional[int] = None
  _device: Optional[torch.device] = None
  _device_type: Optional[str] = None
  _device_module: Optional[Any] = None

  def __post_init__(self):
    # For backward compatibility, will be removed in future versions.
    self._maybe_flatten_deprecated_parallel_kwargs()

    if self.local_weight_shards and self.use_ray:
      raise ValueError("local_weight_shards requires CPU weights at TP setup. Use the CLI Ray "
                       "launcher or initialize parallelism in each rank directly.")
    if self.local_weight_shards and not self.tp_enabled() and not self._has_text_encoder_extra():
      raise ValueError("local_weight_shards requires tp_size > 1 or a text encoder in "
                       "extra_parallel_modules.")

    if not isinstance(self.tp_overlap, bool):
      raise ValueError(f"tp_overlap must be a bool, got {self.tp_overlap!r}.")
    if not isinstance(self.tp_sequence_parallel, bool):
      raise ValueError(f"tp_sequence_parallel must be a bool, got {self.tp_sequence_parallel!r}.")
    validate_tp_compatibility(
      tp_backend=self.tp_backend,
      tp_overlap=self.tp_overlap,
      tp_sequence_parallel=self.tp_sequence_parallel,
      tp_size=self.tp_size or 1,
      ulysses_async=bool(self.ulysses_async),
      offload_type=self.ray_offload_type,
    )

    self.quant_communicate_kwargs = normalize_quant_communicate_kwargs(
      self.quant_communicate_kwargs)
    if self.quant_communicate_kwargs and (self.ulysses_size is None or self.ulysses_size <= 1):
      raise ValueError(
        "quant_communicate_kwargs requires Ulysses parallelism with ulysses_size > 1.")
    self._validate_ulysses_head_chunk()

    if isinstance(self.backend, str):
      self.backend = ParallelismBackend.from_str(self.backend)
    self.backend = ParallelismBackend.canonicalize(self.backend)

    assert ParallelismBackend.is_supported(
      self.backend), (f"Parallel backend {self.backend} is not supported. "
                      f"Please make sure the required packages are installed.")

    if self.backend == ParallelismBackend.AUTO:
      # Auto select the backend based on the parallelism configuration
      if self.hybrid_enabled():
        self.backend = ParallelismBackend.NATIVE_HYBRID
      elif self.cp_enabled() or self.usp_enabled():
        self.backend = ParallelismBackend.CACHE_DIT
      elif self.tp_enabled():
        self.backend = ParallelismBackend.NATIVE_PYTORCH
      else:
        self.backend = ParallelismBackend.NONE
      logger.info(f"Auto selected parallelism backend for transformer: {self.backend}")

    world_size = self._get_world_size()
    if self.hybrid_enabled():
      assert world_size >= 4, (
        "Hybrid Ulysses + Ring + TP parallelism requires at least 4 processes. "
        f"Got {world_size} processes.")
      if self.usp_enabled():
        assert world_size >= 8, (
          "Hybrid Ulysses + Ring + TP parallelism requires at least 8 processes. "
          f"Got {world_size} processes.")
    if self.usp_enabled():
      assert world_size >= 4, ("Ulysses + Ring parallelism requires at least 4 processes. "
                               f"Got {world_size} processes.")

    # Validate the parallelism configuration and auto adjust the backend if needed
    if self.hybrid_enabled():
      assert (self.backend == ParallelismBackend.NATIVE_HYBRID
              ), "Hybrid parallelism requires the backend to be NATIVE_HYBRID."
    elif self.cp_enabled() or self.usp_enabled():
      assert (self.backend == ParallelismBackend.CACHE_DIT
              ), "Context parallelism requires the backend to be CACHE_DIT."
    elif self.tp_enabled():
      assert (self.backend == ParallelismBackend.NATIVE_PYTORCH
              ), "Tensor parallelism requires the backend to be NATIVE_PYTORCH."
    elif not (self.use_ray and self.ray_allow_single_worker):
      raise ValueError("No parallelism is enabled. Please set ulysses_size, ring_size, or tp_size "
                       "to enable parallelism.")

    if self.hybrid_enabled() and not self.use_ray:
      try:
        self._maybe_init_hybrid_meshes()
      except Exception as e:
        # Required: https://github.com/pytorch/pytorch/pull/158899/changes#diff-dbbed99b01763453143e50565b636cb37f8f693aefaf18b57d621781114ed1b7
        # Related issue: https://github.com/pytorch/pytorch/issues/159013
        # The hybrid 3D parallelism scheme in cache-dit is:
        # [ring, ulysses, tp] -> slice to [ring, ulysses] + [tp] -> pass [ring, ulysses] to diffusers CP backend,
        # then diffusers CP backend will slice [ring] and [ulysses] from the submesh [ring, ulysses]
        # (namely, [ring, ulysses][ring] -> ring mesh, [ring, ulysses][ulysses] -> ulysses mesh) for
        # ring and ulysses parallelism. However, in older PyTorch versions, creating a submesh from
        # a submesh is not supported, which will raise the error "Cannot create a submesh from a submesh".
        # Here we catch this specific error and provide a more user-friendly message.
        err_msg = str(e)
        hit_msg = "Cannot create a submesh from a submesh"
        if hit_msg in err_msg:
          err_msg += ("\nThis is likely due to using an older version of PyTorch that does not "
                      "support creating submeshes from submeshes. Please upgrade to PyTorch "
                      "2.10.0 or later.")
        raise RuntimeError(err_msg) from e

  def _validate_ulysses_head_chunk(self) -> None:
    groups = self.ulysses_head_chunk_groups
    if (isinstance(groups, bool) or not isinstance(groups, int)
        or not 0 <= groups <= _MAX_HEAD_GROUPS):
      raise ValueError(
        f"ulysses_head_chunk_groups must be >= 0 and <= {_MAX_HEAD_GROUPS}, where 0 auto-selects "
        f"one, got {groups!r}.")
    if not self.ulysses_head_chunk and groups:
      raise ValueError("ulysses_head_chunk_groups requires ulysses_head_chunk=True.")
    if not self.ulysses_head_chunk:
      return
    ulysses_size = self.ulysses_size if self.ulysses_size is not None else 1
    ring_size = self.ring_size if self.ring_size is not None else 1
    if ulysses_size <= 1:
      raise ValueError("ulysses_head_chunk requires ulysses_size > 1.")
    if ring_size > 1:
      raise ValueError("ulysses_head_chunk supports pure Ulysses attention only; drop ring_size.")
    if ulysses_size not in (2, 4):
      raise ValueError(
        f"ulysses_head_chunk supports CP2 and CP4 only, got ulysses_size={ulysses_size}.")
    if self.ulysses_async:
      raise ValueError("ulysses_head_chunk and ulysses_async are mutually exclusive.")

  def _maybe_flatten_deprecated_parallel_kwargs(self):
    # Flatten the parallel_kwargs into the top-level fields for backward compatibility.
    # This is for backward compatibility, we will remove this in future versions and
    # require users to use the explicit fields in ParallelismConfig.
    if not self.parallel_kwargs:
      return

    legacy_keys = {
      "ulysses_float8", "ulysses_float8_k", "ulysses_float8_quant_type",
      "experimental_ulysses_float8"
    }
    if legacy_keys.intersection(self.parallel_kwargs):
      raise ValueError("Legacy Ulysses FP8 fields were removed; use quant_communicate_kwargs with "
                       "bits/quant_type/quantize_k instead.")

    for key, value in self.parallel_kwargs.items():
      if hasattr(self, key):
        setattr(self, key, value)
        logger.warning(f"{key} in parallel_kwargs is deprecated and will be removed "
                       f"in future versions. Please use {key} in ParallelismConfig instead.")

    deprecated_specified_keys = [
      "experimental_ulysses_anything",
      "experimental_ulysses_async",
    ]
    new_specified_keys = ["ulysses_anything", "ulysses_async"]
    for deprecated_key, new_key in zip(deprecated_specified_keys, new_specified_keys):
      if deprecated_key in self.parallel_kwargs:
        if hasattr(self, new_key):
          setattr(self, new_key, self.parallel_kwargs[deprecated_key])
          logger.warning(f"{deprecated_key} in parallel_kwargs is deprecated and will be removed "
                         f"in future versions. Please use {new_key} in ParallelismConfig instead.")

  def _has_text_encoder_extra(self) -> bool:
    """Return whether an extra parallel module is a text encoder (by name or module type)."""

    for module in self.extra_parallel_modules or []:
      if isinstance(module, str):
        if "text_encoder" in module:
          return True
        continue
      from ..utils import check_text_encoder

      if check_text_encoder(module):
        return True
    return False

  def _maybe_init_hybrid_meshes(self):
    if self._mesh is not None or not self.hybrid_enabled():
      return  # already initialized or not hybrid enabled
    self._rank = dist.get_rank()
    self._world_size = dist.get_world_size()
    self._device_type = torch._C._get_accelerator().type
    self._device_module = torch.get_device_module(self._device_type)
    self._device = torch.device(
      self._device_type,
      self._rank % self._device_module.device_count(),
    )
    # 3d mesh (ring, ulysses, tp) -> 2d cp mesh (ring * ulysses, ) + 1d tp mesh
    ring_size = self.ring_size if self.ring_size is not None else 1
    ulysses_size = self.ulysses_size if self.ulysses_size is not None else 1
    tp_size = self.tp_size if self.tp_size is not None else 1

    self._mesh = dist.device_mesh.init_device_mesh(
      device_type=self._device_type,
      mesh_shape=(ring_size, ulysses_size, tp_size),
      mesh_dim_names=("ring", "ulysses", "tp"),
    )

    # Slice cp_mesh and tp_mesh and infer special ranks and world sizes
    self._cp_mesh = self._mesh["ring", "ulysses"]
    self._tp_mesh = self._mesh["tp"]
    self._flat_mesh = self._mesh._flatten()
    self._flat_cp_mesh = self._cp_mesh._flatten()
    try:
      self._flat_tp_mesh = self._tp_mesh._flatten()
    except Exception as e:
      # Workaround for error: SGLang Diffusion + diffusers BE + cache-dit hybrid parallelism
      # + PyTorch <= 2.9, which may not support creating flat mesh from last dim of submesh.
      # RuntimeError: ("tp already exists for submesh of the DeviceMesh((ring=1, ulysses=2, tp=2)
      # NOTE: flat_tp_mesh is only used for tensor parallelism, which is 1D and does not require
      # slicing. So we can just use the original tp_mesh as the flat_tp_mesh without flattening.
      if "tp already exists for submesh" in str(e):
        self._flat_tp_mesh = self._tp_mesh
      else:
        raise e
    self._rank = self._flat_mesh.get_local_rank()
    self._cp_rank = self._flat_cp_mesh.get_local_rank()
    self._tp_rank = self._flat_tp_mesh.get_local_rank()
    self._world_size = self._flat_mesh.size()
    self._cp_world_size = self._flat_cp_mesh.size()
    self._tp_world_size = self._flat_tp_mesh.size()

  def enabled(self) -> bool:
    """Return whether any parallel execution mode is enabled.

    :returns: `True` when any context, ring, or tensor parallel setting is active.
    """

    return ((self.ulysses_size is not None and self.ulysses_size > 1)
            or (self.ring_size is not None and self.ring_size > 1)
            or (self.tp_size is not None and self.tp_size > 1))

  def cp_enabled(self) -> bool:
    """Return whether context parallelism is enabled.

    :returns: `True` when Ulysses or Ring parallelism is enabled.
    """

    return (self.ulysses_size is not None and self.ulysses_size > 1) or (self.ring_size is not None
                                                                         and self.ring_size > 1)

  def tp_enabled(self) -> bool:
    """Return whether tensor parallelism is enabled.

    :returns: `True` when `tp_size` is greater than one.
    """

    return self.tp_size is not None and self.tp_size > 1

  def usp_enabled(self) -> bool:
    """Return whether Ulysses and Ring parallelism are enabled together.

    :returns: `True` when both `ulysses_size` and `ring_size` are greater than one.
    """

    return (self.ulysses_size is not None and self.ulysses_size > 1 and self.ring_size is not None
            and self.ring_size > 1)

  def hybrid_enabled(self) -> bool:
    """Return whether context parallelism and tensor parallelism are both enabled.

    :returns: `True` when cache-dit should build a hybrid CP/SP + TP layout.
    """

    return self.cp_enabled() and self.tp_enabled()

  def strify(
    self,
    details: bool = False,
    text_encoder: bool = False,
    vae: bool = False,
    controlnet: bool = False,
  ) -> str:
    """Build a compact human-readable summary of the current parallelism selection.

    :param details: Whether to emit the verbose config-style summary instead of the short tag.
    :param text_encoder: Whether to build the summary for text-encoder parallelism.
    :param vae: Whether to build the summary for VAE parallelism.
    :param controlnet: Whether to build the summary for ControlNet parallelism.
    :returns: A short tag or verbose config string describing the active parallel layout.
    """

    if details:
      if text_encoder or vae:
        extra_module_world_size = self._get_world_size()
        # Currently, only support tensor parallelism or data parallelism
        # for extra modules using pytorch native backend or pure pytorch
        # implementation. So we just hardcode the backend here.
        parallel_str = f"ParallelismConfig(backend={ParallelismBackend.NATIVE_PYTORCH}, "

        if text_encoder:
          parallel_str += f"tp_size={extra_module_world_size}, "
          if self.local_weight_shards:
            parallel_str += "local_weight_shards=True, "
        elif controlnet:
          parallel_str += f"ulysses_size={extra_module_world_size}, "
        else:
          parallel_str += f"dp_size={extra_module_world_size}, "
        parallel_str = parallel_str.rstrip(", ") + ")"
        return parallel_str

      parallel_str = f"ParallelismConfig(backend={self.backend}, "
      if self.ulysses_size is not None:
        parallel_str += f"ulysses_size={self.ulysses_size}, "
        if self.ulysses_anything:
          parallel_str += f"ulysses_anything={self.ulysses_anything}, "
        if self.quant_communicate_kwargs:
          parallel_str += f"quant_communicate_kwargs={self.quant_communicate_kwargs}, "
        if self.ulysses_async:
          parallel_str += f"ulysses_async={self.ulysses_async}, "
        if self.ulysses_head_chunk:
          parallel_str += f"ulysses_head_chunk={self.ulysses_head_chunk}, "
          if self.ulysses_head_chunk_groups:
            parallel_str += f"ulysses_head_chunk_groups={self.ulysses_head_chunk_groups}, "
      if self.ring_size is not None:
        parallel_str += f"ring_size={self.ring_size}, "
      if self.tp_size is not None:
        parallel_str += f"tp_size={self.tp_size}, "
      if self.tp_backend == "native":
        parallel_str += "tp_backend='native', "
      if self.tp_overlap:
        parallel_str += "tp_overlap=True, "
      if self.tp_sequence_parallel:
        parallel_str += "tp_sequence_parallel=True, "
      if self.local_weight_shards:
        parallel_str += "local_weight_shards=True, "
      parallel_str = parallel_str.rstrip(", ") + ")"
      return parallel_str
    else:
      parallel_str = ""
      if self.ulysses_size is not None:
        parallel_str += f"Ulysses{self.ulysses_size}_"
      if self.ring_size is not None:
        parallel_str += f"Ring{self.ring_size}_"
      if self.ulysses_anything:
        parallel_str += "UAA_"
      comm = self.quant_communicate_kwargs
      if comm:
        parallel_str += "F" if self.ulysses_anything else "UF"
        parallel_str += str(comm["bits"])
        if comm["quantize_k"]:
          parallel_str += "K"
        parallel_str += "_"
        if comm["bits"] == 6:
          group_suffix = {"per_token": "PT_", "per_group_16": "G16_", "per_group_32": "G32_"}
          parallel_str += group_suffix[comm["quant_type"]]
        elif comm["quant_type"] != "per_token":
          group_suffix = {"per_group_16": "G16_", "per_group_32": "G32_"}
          parallel_str += group_suffix[comm["quant_type"]]
      if self.ulysses_async:
        parallel_str += "UAS_"
      if self.ulysses_head_chunk:
        parallel_str += "UHC_"
        if self.ulysses_head_chunk_groups:
          parallel_str += f"G{self.ulysses_head_chunk_groups}_"
      if self.tp_size is not None:
        parallel_str += f"TP{self.tp_size}_"
      if self.tp_backend == "native":
        parallel_str += "TPNAT_"
      if self.tp_overlap:
        parallel_str += "TPOV_"
      if self.tp_sequence_parallel:
        parallel_str += "TPSP_"
      if self.local_weight_shards:
        parallel_str += "LWS_"
      if text_encoder or self._has_text_encoder:
        parallel_str += "TEP_"  # Text Encoder Parallelism
      if vae or self._has_auto_encoder:
        parallel_str += "VAEP_"  # VAE Parallelism
      if controlnet or self._has_controlnet:
        parallel_str += "CNP"  # ControlNet Parallelism
      parallel_str = parallel_str.rstrip("_")
      return parallel_str

  def _get_world_size(self) -> Optional[int]:
    """Resolve the effective world size for extra parallelized modules.

    :returns: The largest world size implied by the currently enabled parallel mode.
    """
    # Maximize the parallel size for extra modules
    sizes = []
    ring_size = self.ring_size if self.ring_size is not None else 1
    ulysses_size = self.ulysses_size if self.ulysses_size is not None else 1
    tp_size = self.tp_size if self.tp_size is not None else 1

    if self.hybrid_enabled():
      sizes.append(ulysses_size * ring_size * tp_size)
    elif self.usp_enabled():
      sizes.append(ulysses_size * ring_size)
    elif self.cp_enabled():
      sizes.append(max(ulysses_size, ring_size))
    elif self.tp_enabled():
      sizes.append(tp_size)

    if sizes:
      return max(sizes)
    return 1

  @property
  def text_encoder_world_size(self) -> int:
    """Return the world size used for text-encoder parallelism.

    :returns: The effective world size for text-encoder sharding.
    """
    world_size = self._get_world_size()
    self._has_text_encoder = True
    return world_size

  @property
  def auto_encoder_world_size(self) -> int:
    """Return the world size used for VAE parallelism.

    :returns: The effective world size for VAE sharding.
    """
    world_size = self._get_world_size()
    self._has_auto_encoder = True
    return world_size

  @property
  def vae_world_size(self) -> int:  # alias of auto_encoder_world_size
    return self.vae_world_size

  @property
  def controlnet_world_size(self) -> int:
    """Return the world size used for ControlNet parallelism.

    :returns: The effective world size for ControlNet sharding.
    """
    world_size = self._get_world_size()
    self._has_controlnet = True
    return world_size
