"""Two-way CFG adapters preserving the original pipeline's guidance/scheduler.

Batched pipelines shard their concatenated batch. Audited sequential pipelines
capture both text conditions before denoising: their first cond call computes
one branch per CFG rank, while their second uncond call replays its prediction.
No placeholder tensors or replacement pipeline denoising loops are used.
"""

import copy
import functools
import inspect
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from packaging.version import Version

from ..logger import init_logger
from .cfg_adapters import get_cfg_adapter

logger = init_logger(__name__)

_BATCH_FIELDS = {
  "ZImagePipeline": ("x", "t", "cap_feats"),
  "StableDiffusion3Pipeline":
  ("hidden_states", "encoder_hidden_states", "pooled_projections", "timestep"),
  "CogVideoXPipeline": ("hidden_states", "encoder_hidden_states", "timestep"),
}


def validate_cfg_cache_config(cache_config: Any) -> None:
  from ..caching.cache_contexts.cache_config import normalize_cache_mode

  if cache_config.enable_seacache or cache_config.enable_softcache:
    raise ValueError("CFG parallelism supports DBCache without SeaCache or SoftCache.")
  if normalize_cache_mode(cache_config.mode) == "v2":
    raise ValueError("CFG parallelism requires DBCache mode=v1.")


def _installed_cache_configs(pipe: Any):
  # A re-wired transformer may hold a copy of the contexts. The pipeline
  # wrapper still resets each request from the original captured configs.
  wrapper = getattr(pipe, "_cache_dit_call_wrapper", None)
  contexts = getattr(wrapper, "_cache_dit_contexts", None)
  kept = vars(pipe).get("_cache_dit_kept_contexts")
  for record in (contexts, kept if kept is not contexts else None):
    if record is not None:
      for kwargs in record[1]:
        yield kwargs["cache_config"]


def validate_cfg_parallel_pipeline(pipe: Any, parallelism_config: Any = None) -> None:
  """Validate before cache/MP hooks, and again before installing CFG wrappers."""
  if not dist.is_available() or not dist.is_initialized():
    raise RuntimeError("CFG parallelism requires an initialized process group; use torchrun.")
  if dist.get_world_size() < 2 or dist.get_world_size() % 2:
    raise ValueError("Two-way CFG parallelism requires an even process count of at least two.")
  if parallelism_config is not None:
    required_world_size = parallelism_config._get_world_size()
    if dist.get_world_size() != required_world_size:
      raise ValueError(f"CFG parallelism requires WORLD_SIZE={required_world_size} "
                       "(cfg_size × ring_size × ulysses_size × tp_size); "
                       f"got {dist.get_world_size()}.")
    if parallelism_config.cp_enabled() and Version(
        torch.__version__.split("+")[0]) < Version("2.10"):
      raise RuntimeError("CFG combined with context parallelism requires PyTorch >= 2.10 "
                         "for nested DeviceMesh subgroups.")
  adapter = get_cfg_adapter(pipe)
  if getattr(pipe, "_cache_dit_auto_adapter", None) is not None:
    raise ValueError("CFG parallelism does not support auto=True block probing.")
  installed = list(_installed_cache_configs(pipe))
  for cache_config in installed:
    validate_cfg_cache_config(cache_config)
  for model in adapter.models(pipe).values():
    if getattr(model, "_cache_dit_v2_installer", None) is not None:
      raise ValueError("CFG parallelism requires DBCache mode=v1.")
    if getattr(model, "_is_cached", False) and (not installed or getattr(
        model, "_context_manager", None) is not getattr(pipe, "_context_manager", None)):
      raise ValueError(
        "CFG parallelism requires caching on the pipeline, not a separate transformer.")
    if adapter.family == "qwen" and "txt_seq_lens" in inspect.signature(model.forward).parameters:
      raise ValueError(
        "This Qwen transformer uses the legacy txt_seq_lens CFG contract. "
        "Use a Diffusers Qwen pipeline whose transformer derives text positions from "
        "encoder_hidden_states and its mask; legacy Qwen CFG is not supported.")
    if getattr(model, "_is_parallelized", False):
      if parallelism_config is None or getattr(model, "_parallelism_config",
                                               None) is not parallelism_config:
        raise ValueError("CFG parallelism cannot wrap an unknown already parallelized transformer.")
    if hasattr(model, "_orig_mod"):
      raise ValueError("Enable CFG parallelism on an eager transformer, before compilation.")
  if not callable(getattr(pipe, "prepare_latents", None)):
    raise ValueError("CFG parallelism requires the pipeline prepare_latents() contract.")
  if not callable(getattr(getattr(pipe, "scheduler", None), "step", None)):
    raise ValueError("CFG parallelism requires a scheduler with step().")
  if adapter.mode == "sequential" and not callable(getattr(pipe, "encode_prompt", None)):
    raise ValueError("Sequential CFG parallelism requires encode_prompt().")


def _batch_size(value: Any) -> int:
  if isinstance(value, torch.Tensor):
    return value.shape[0]
  if isinstance(value, (list, tuple)):
    return len(value)
  raise ValueError("Expected a tensor or a list for a CFG batch field.")


def _has_tensor(value: Any) -> bool:
  if isinstance(value, torch.Tensor):
    return True
  if isinstance(value, dict):
    return any(_has_tensor(v) for v in value.values())
  if isinstance(value, (tuple, list)):
    return any(_has_tensor(v) for v in value)
  return False


def _layout(value: Any):
  """Small, rank-device-independent metadata; tensor contents remain an input contract."""
  if isinstance(value, torch.Tensor):
    return ("tensor", tuple(value.shape), str(value.dtype), value.device.type)
  if isinstance(value, dict):
    return ("dict", tuple((k, _layout(v)) for k, v in sorted(value.items())))
  if isinstance(value, (list, tuple)):
    return (type(value).__name__, tuple(_layout(v) for v in value))
  if value is None or isinstance(value, (str, bool, int, float)):
    return value
  return ("object", type(value).__module__, type(value).__name__)


def _same_value(a: Any, b: Any) -> bool:
  if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
    return (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape
            and a.dtype == b.dtype and a.device == b.device and torch.equal(a, b))
  if isinstance(a, dict) and isinstance(b, dict):
    return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
  if isinstance(a, (tuple, list)) and isinstance(b, type(a)):
    return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
  if a is b:
    return True
  try:
    return bool(a == b)
  except (RuntimeError, TypeError, ValueError):
    return False


def _tensors(value: Any):
  if isinstance(value, torch.Tensor):
    yield value
  elif isinstance(value, dict):
    for key in sorted(value):
      yield from _tensors(value[key])
  elif isinstance(value, (list, tuple)):
    for item in value:
      yield from _tensors(item)


def _time_metadata(pipe: Any, arguments: dict):
  # Prefer the original scheduler scalar, before expansion/normalization.
  # Expanded Wan I2V timesteps may be token-shaped rather than [batch].
  value = getattr(pipe, "_current_timestep", None)
  if value is None:
    value = arguments.get("timestep", arguments.get("t"))
  if isinstance(value, torch.Tensor):
    if value.numel() <= 32:
      return tuple(value.detach().reshape(-1).tolist())
    return (value.detach().min().item(), value.detach().max().item())
  return _layout(value)


@dataclass
class _Replay:
  model_name: str
  step: int
  expected_arguments: dict
  negative_output: Any


@dataclass
class _Request:
  batch_size: int
  cfg_active: bool | None = None
  split: bool | None = None
  scheduler_steps: int = 0
  conditions: list = field(default_factory=list)
  contexts: dict = field(default_factory=dict)
  replay: _Replay | None = None
  distributed_error: bool = False


class CFGParallelHandle:
  """Own instance wrappers and a private WORLD control group, never mesh groups."""

  def __init__(self, pipe: Any, config: Any):
    self.pipe, self.config = pipe, config
    self.adapter = get_cfg_adapter(pipe)
    config._maybe_init_cfg_meshes()
    self.rank = config._cfg_rank
    if config._cfg_world_size != 2:
      raise ValueError("CFG adapters require a CFG mesh of size two.")
    self.group = config._cfg_mesh.get_group()
    self.global_rank = dist.get_rank()
    self._cfg_global_ranks = [dist.get_global_rank(self.group, i) for i in range(2)]
    self.control_group = dist.new_group(ranks=list(range(dist.get_world_size())),
                                        timeout=timedelta(minutes=5))
    self.models = self.adapter.models(pipe)
    self.original_class = type(pipe)
    self.original_prepare_latents = pipe.prepare_latents
    self.scheduler = pipe.scheduler
    self.original_scheduler_step = self.scheduler.step
    self.original_encode_prompt = getattr(pipe, "encode_prompt", None)
    self.request: _Request | None = None
    self._saved_instance_attrs = []
    self._removed = False

  def _capture_forwards(self) -> None:
    self.original_call = self.original_class.__call__
    self.call_signature = inspect.signature(self.original_call)
    self.original_forwards = {name: model.forward for name, model in self.models.items()}
    self.forward_signatures = {
      name: inspect.signature(fn)
      for name, fn in self.original_forwards.items()
    }
    self.original_forward = self.original_forwards["transformer"]
    self.forward_signature = self.forward_signatures["transformer"]

  def _replace_attr(self, obj: Any, name: str, value: Any) -> None:
    self._saved_instance_attrs.append((obj, name, name in obj.__dict__, obj.__dict__.get(name)))
    setattr(obj, name, value)

  def _sync(self, error=None, metadata=None, *, equal=True):
    gathered = [None] * dist.get_world_size(self.control_group)
    dist.all_gather_object(gathered, (error, metadata), group=self.control_group)
    errors = [item[0] for item in gathered if item[0] is not None]
    if errors:
      if self.request is not None:
        self.request.distributed_error = True
      raise RuntimeError("CFG parallel execution failed: " + "; ".join(errors))
    if equal and any(item[1] != gathered[0][1] for item in gathered[1:]):
      if self.request is not None:
        self.request.distributed_error = True
      raise ValueError("Both CFG ranks must submit identical request parameters and call order.")
    return gathered

  def _error(self, exc):
    return f"rank {self.global_rank}: {type(exc).__name__}: {exc}"

  def install(self) -> None:
    self._capture_forwards()
    # Each rank executes one branch per step, even when the cache was
    # installed first and inherited the pipeline's sequential CFG default.
    for config in _installed_cache_configs(self.pipe):
      if config.enable_separate_cfg is not False:
        self._replace_attr(config, "enable_separate_cfg", False)
    handle = self

    @functools.wraps(self.original_call)
    def pipeline_call(pipe, *args, **kwargs):
      return handle.call(*args, **kwargs)

    @functools.wraps(self.original_prepare_latents)
    def prepare_latents(*args, **kwargs):
      if handle.request is None:
        return handle.original_prepare_latents(*args, **kwargs)
      result, error = None, None
      try:
        result = handle.original_prepare_latents(*args, **kwargs)
        if not list(_tensors(result)):
          raise ValueError("prepare_latents must return a Tensor or a nested Tensor structure.")
      except Exception as exc:
        error = handle._error(exc)
      handle._sync(error, ("prepare_latents", _layout(result)))
      # Includes edit reference latents, I2V conditioning and masks. These may
      # also contain stochastic VAE samples, not just the initial noise.
      for tensor in _tensors(result):
        dist.broadcast(tensor, src=0, group=handle.control_group)
      return result

    @functools.wraps(self.original_scheduler_step)
    def scheduler_step(*args, **kwargs):
      if handle.request is None:
        return handle.original_scheduler_step(*args, **kwargs)
      output, sample, error = None, None, None
      try:
        if handle.request.replay is not None:
          raise ValueError("Sequential CFG scheduler.step arrived before the uncond replay call.")
        output = handle.original_scheduler_step(*args, **kwargs)
        sample = output[0] if isinstance(output, tuple) else output.prev_sample
        if not isinstance(sample, torch.Tensor):
          raise ValueError("CFG scheduler.step must return a Tensor prev_sample.")
      except Exception as exc:
        error = handle._error(exc)
      handle._sync(error, ("scheduler", handle.request.scheduler_steps, _layout(sample)))
      dist.broadcast(sample, src=0, group=handle.control_group)
      handle.request.scheduler_steps += 1
      return output

    self._replace_attr(self.pipe, "prepare_latents", prepare_latents)
    self._replace_attr(self.scheduler, "step", scheduler_step)
    if self.adapter.mode == "sequential":

      @functools.wraps(self.original_encode_prompt)
      def encode_prompt(*args, **kwargs):
        if handle.request is None:
          return handle.original_encode_prompt(*args, **kwargs)
        output, error = None, None
        try:
          output = handle.original_encode_prompt(*args, **kwargs)
          handle.adapter.capture_prompt(handle.request, output)
        except Exception as exc:
          error = handle._error(exc)
        handle._sync(error, ("encode_prompt", _layout(output)))
        return output

      self._replace_attr(self.pipe, "encode_prompt", encode_prompt)

    cfg_only = self.config._flat_mesh.size() == 1
    for model_name, model in self.models.items():
      original = self.original_forwards[model_name]

      def make_forward(name, fn):

        @functools.wraps(fn)
        @torch.compiler.disable
        def transformer_forward(*args, **kwargs):
          return handle.forward(*args, _model_name=name, **kwargs)

        return transformer_forward

      self._replace_attr(model, "forward", make_forward(model_name, original))
      if self.adapter.mode == "sequential" and callable(getattr(model, "cache_context", None)):
        self._install_cache_context(model_name, model)
      self._replace_attr(model, "_cfg_parallel_only", cfg_only)
      self._replace_attr(model, "_is_parallelized", True)
      self._replace_attr(model, "_parallelism_config", self.config)
      manager = getattr(model, "_context_manager", None)
      if manager is not None and not any(obj is manager and name == "_cfg_parallel_only"
                                         for obj, name, _, _ in self._saved_instance_attrs):
        self._replace_attr(manager, "_cfg_parallel_only", cfg_only)
    cls = type(self.original_class.__name__, (self.original_class, ), {
      "__call__": pipeline_call,
      "__module__": self.original_class.__module__,
    })
    self.pipe.__class__ = cls
    self.pipe._cache_dit_cfg_parallel_handle = self

  def _install_cache_context(self, model_name, model):
    original = model.cache_context
    handle = self

    @functools.wraps(original)
    @contextmanager
    def cache_context(name, **kwargs):
      request = handle.request
      if request is None:
        with original(name, **kwargs):
          yield
        return
      previous = request.contexts.get(model_name)
      request.contexts[model_name] = (name, dict(kwargs))
      actual_name = "uncond" if request.cfg_active and handle.rank == 1 and name == "cond" else name
      try:
        # Set the native branch correctly from the start. Diffusers' context
        # manager clears to None on exit; nesting does not restore outer state.
        with original(actual_name, **kwargs):
          yield
      finally:
        if previous is None:
          request.contexts.pop(model_name, None)
        else:
          request.contexts[model_name] = previous

    self._replace_attr(model, "cache_context", cache_context)

  def _request_metadata(self, args, kwargs):
    bound = self.call_signature.bind(self.pipe, *args, **kwargs)
    bound.apply_defaults()
    values = bound.arguments
    self.adapter.validate_request(values)
    if values.get("skip_guidance_layers"):
      raise ValueError("CFG parallelism does not support SD3 skip-layer guidance yet.")
    for key in ("joint_attention_kwargs", "attention_kwargs"):
      if _has_tensor(values.get(key)):
        raise ValueError(f"CFG parallelism does not support tensor-valued {key}.")
    if values.get("ip_adapter_image") is not None or values.get(
        "ip_adapter_image_embeds") is not None:
      raise ValueError("CFG parallelism does not support IP-Adapter conditioning yet.")
    request = _Request(self.adapter.batch_size(values), self.adapter.cfg_active(values))
    metadata_keys = ("prompt", "negative_prompt", "height", "width", "num_frames",
                     "num_images_per_prompt", "num_videos_per_prompt", "num_inference_steps",
                     "guidance_scale", "guidance_scale_2", "true_cfg_scale", "cfg_truncation",
                     "timesteps", "sigmas", "max_sequence_length", "strength", "use_dynamic_cfg",
                     "eta")
    metadata = (type(self.pipe).__name__, request.batch_size, request.cfg_active,
                tuple((key, _layout(values.get(key))) for key in metadata_keys), tuple(self.models),
                _layout(
                  getattr(self.pipe, "config", {}).get("boundary_ratio") if hasattr(
                    getattr(self.pipe, "config", None), "get") else None))
    return request, metadata

  def call(self, *args, **kwargs):
    if self.request is not None:
      raise RuntimeError("Concurrent or recursive requests on one CFG pipeline are unsupported.")
    request, metadata, error = None, None, None
    try:
      if self.pipe.scheduler is not self.scheduler:
        raise ValueError("Disable CFG parallelism before replacing the scheduler.")
      if any(getattr(self.pipe, name, None) is not model for name, model in self.models.items()):
        raise ValueError("Disable CFG parallelism before replacing a transformer.")
      request, metadata = self._request_metadata(args, kwargs)
    except Exception as exc:
      error = self._error(exc)
    # Keep invalid public arguments as ValueError, while reporting both ranks.
    try:
      self._sync(error, ("request", metadata))
    except RuntimeError as exc:
      raise ValueError("Invalid CFG parallel request: " + str(exc)) from exc
    self.request = request
    try:
      output = self.original_call(self.pipe, *args, **kwargs)
      error = "Unconsumed sequential CFG prediction at request end." if request.replay is not None else None
      self._sync(error, ("request_end", request.scheduler_steps))
      return output
    except Exception as exc:
      # A Python failure outside a wrapped stage meets the peer's next control
      # rendezvous. Both stop before another data collective. Fatal CUDA/process
      # failures still rely on the bounded process-group timeout.
      if not request.distributed_error:
        self._sync(self._error(exc), ("request_abort", request.scheduler_steps))
      raise
    finally:
      request.conditions.clear()
      request.contexts.clear()
      request.replay = None
      self.request = None

  def _prediction_tensors(self, output):
    if not isinstance(output, tuple) or len(output) != 1:
      raise ValueError("CFG adapters require transformer return_dict=False and one output.")
    prediction = output[0]
    if isinstance(prediction, torch.Tensor):
      container, tensors = torch.Tensor, [prediction]
    elif type(prediction) in (list, tuple):
      container, tensors = type(prediction), list(prediction)
    else:
      raise ValueError("Unsupported transformer prediction structure for CFG parallelism.")
    if not tensors or any(not isinstance(t, torch.Tensor) for t in tensors):
      raise ValueError("Unsupported transformer prediction structure for CFG parallelism.")
    first = tensors[0]
    if any(t.dtype != first.dtype or t.device != first.device for t in tensors):
      raise ValueError("CFG predictions must have a common device and dtype.")
    return container, tensors

  def _gather_branches(self, tensors):
    packed = torch.cat([tensor.reshape(-1) for tensor in tensors]).contiguous()
    gathered = [torch.empty_like(packed), torch.empty_like(packed)]
    dist.all_gather(gathered, packed, group=self.group)
    outputs = []
    for branch in gathered:
      restored, offset = [], 0
      for tensor in tensors:
        restored.append(branch[offset:offset + tensor.numel()].view(tensor.shape))
        offset += tensor.numel()
      outputs.append(restored)
    return outputs

  def _execute(self, model_name, bound, branch):
    model = self.models[model_name]
    existed, previous = "_cfg_parallel_branch" in model.__dict__, model.__dict__.get(
      "_cfg_parallel_branch")
    model._cfg_parallel_branch = branch
    try:
      return self.original_forwards[model_name](*bound.args, **bound.kwargs)
    finally:
      if existed:
        model._cfg_parallel_branch = previous
      else:
        delattr(model, "_cfg_parallel_branch")

  def _reset_branch_cache(self, model):
    manager = getattr(model, "_context_manager", None)
    if manager is None:
      return
    for name in model._context_names:
      context = manager.get_context(name)
      new_context = manager.reset_context(name, *context._init_args,
                                          **copy.deepcopy(context._init_kwargs))
      # Preserve the full accounting state of the request: the step and
      # cache-budget counters (including the non-CFG `continuous_*` /
      # `accumulated_residual_diff` pair, which is the one that actually
      # gates caching once `enable_separate_cfg` is forced off) must not
      # restart at the CFG truncation boundary.
      for attr in ("executed_steps", "transformer_executed_steps", "accumulated_executed_steps",
                   "accumulated_transformer_executed_steps", "cached_steps", "cfg_cached_steps",
                   "residual_diffs", "cfg_residual_diffs", "accumulated_cached_steps",
                   "cfg_accumulated_cached_steps", "continuous_cached_steps",
                   "cfg_continuous_cached_steps", "accumulated_residual_diff",
                   "cfg_accumulated_residual_diff"):
        setattr(new_context, attr, copy.deepcopy(getattr(context, attr)))
      if getattr(new_context, "calibrator", None) is not None:
        logger.warning("CFG branch cache reset at the truncation boundary rebuilt the calibrator; "
                       "its accumulated state does not survive the split change.")
      mask = new_context.cache_config.steps_computation_mask
      if mask is not None:
        mask = list(mask)
        boundary = context.executed_steps
        if len(mask) <= boundary:
          mask.extend([0] * (boundary + 1 - len(mask)))
        mask[boundary] = 1
      new_context.cache_config = replace(new_context.cache_config,
                                         steps_computation_mask=mask,
                                         max_warmup_steps=max(
                                           new_context.cache_config.max_warmup_steps,
                                           context.executed_steps + 1))

  def forward(self, *args, _model_name="transformer", **kwargs):
    if self.request is None:
      raise RuntimeError("Invoke the CFG-parallel pipeline, not its transformer directly.")
    request = self.request
    bound, negative, error = None, None, None
    replay = request.replay
    split, branch, batch_layout = False, "cond", None
    try:
      bound = self.forward_signatures[_model_name].bind(*args, **kwargs)
      bound.apply_defaults()
      if bound.arguments.get("return_dict", False) is not False:
        raise ValueError("CFG adapters require transformer return_dict=False.")
      if self.adapter.mode == "batch":
        # Complete every known input check before any MP peer enters native
        # forward. A bad rank must meet its healthy MP siblings at this WORLD
        # rendezvous, rather than leaving them inside a TP/CP collective.
        fields = self.adapter.batch_fields
        size = _batch_size(bound.arguments[fields[0]])
        if size not in (request.batch_size, 2 * request.batch_size):
          raise ValueError(
            f"Unexpected CFG transformer batch {size}; expected {request.batch_size} or {2 * request.batch_size}."
          )
        for name in fields:
          if _batch_size(bound.arguments[name]) != size:
            raise ValueError(f"CFG batch field {name} must have batch size {size}.")
        batch_layout = tuple((name, _layout(bound.arguments[name])) for name in fields)
        split = size == 2 * request.batch_size
        if request.split is not None and request.split != split:
          self._reset_branch_cache(self.models[_model_name])
        request.split = split
        if split:
          start, stop = self.rank * request.batch_size, (self.rank + 1) * request.batch_size
          for name in fields:
            bound.arguments[name] = bound.arguments[name][start:stop]
        branch = self.adapter.branch_order[self.rank] if split else "cond"
      else:
        self.adapter.ready(request)
        if self.adapter.family == "qwen" and (getattr(self.config, "ring_size", None) or 1) > 1:
          # The current Ring/USP backend rotates KV without rotating its text
          # mask. Check both captured conditions on every rank, not only the
          # locally selected branch, and reject before any Ring collective.
          if (bound.arguments.get("encoder_hidden_states_mask") is not None
              or any(mask is not None for _, mask in request.conditions)):
            raise ValueError("Qwen text masks with Ring/USP unsupported; use pure Ulysses/TP.")
        context = request.contexts.get(_model_name)
        expected_context = "uncond" if replay is not None else "cond"
        if context is not None and context[0] != expected_context:
          raise ValueError(
            f"Sequential CFG expected {expected_context!r} call, got {context[0]!r}.")
        if replay is not None:
          if replay.model_name != _model_name or replay.step != request.scheduler_steps:
            raise ValueError(
              "Uncond replay must use the same transformer and scheduler step as cond.")
          if not _same_value(bound.arguments, replay.expected_arguments):
            raise ValueError(
              "Uncond replay inputs differ from the captured negative branch or current latent/timestep."
            )
        elif request.cfg_active:
          negative = self.adapter.negative_arguments(request, bound.arguments)
    except Exception as exc:
      error = self._error(exc)
    shared_names = ("hidden_states", "timestep", "x", "t")
    metadata = ("forward", _model_name, request.scheduler_steps, "replay" if replay else "compute",
                tuple((name, _layout(bound.arguments.get(name)))
                      for name in shared_names) if bound else None,
                _time_metadata(self.pipe, bound.arguments) if bound else None, batch_layout)
    self._sync(error, metadata)
    if replay is not None:
      result = replay.negative_output
      request.replay = None
      return result

    try:
      if self.adapter.mode == "sequential":
        split = bool(request.cfg_active)
        branch = "uncond" if split and self.rank == 1 else "cond"
        if split and self.rank == 1:
          bound.arguments = negative
      output = self._execute(_model_name, bound, branch)
      container, tensors = self._prediction_tensors(output)
      if self.adapter.mode == "sequential" and container is not torch.Tensor:
        raise ValueError("Sequential CFG adapters currently require a single prediction Tensor.")
      if split and self.adapter.family == "zimage" and (container is torch.Tensor
                                                        or len(tensors) != request.batch_size):
        raise ValueError("Z-Image expects one prediction in its output sequence per local sample.")
      layout = (split, container.__name__, [(tuple(t.shape), str(t.dtype)) for t in tensors])
      error = None
    except Exception as exc:
      error, layout = self._error(exc), None
    statuses = self._sync(error, layout, equal=False)
    if statuses[self._cfg_global_ranks[0]][1] != statuses[self._cfg_global_ranks[1]][1]:
      # Make even a layout error visible to every MP peer before data gather.
      error = "CFG branch predictions must have identical containers, shapes and dtypes."
    else:
      error = None
    self._sync(error, ("prediction_ready", _model_name, request.scheduler_steps))
    if not split:
      return output
    branches = self._gather_branches(tensors)
    if self.adapter.mode == "batch":
      if self.adapter.family == "zimage":
        # Z-Image emits a sequence of whole samples. The pipeline slices it
        # using the effective image batch size to recover each CFG branch.
        return (container(branches[0] + branches[1]), )
      merged = [torch.cat(pair, dim=0) for pair in zip(*branches)]
      return (merged[0] if container is torch.Tensor else container(merged), )
    expected_bound = self.forward_signatures[_model_name].bind(*args, **kwargs)
    expected_bound.apply_defaults()
    expected = self.adapter.negative_arguments(request, expected_bound.arguments)
    # Snapshot shared values, not just pointers; a later step or mutation must
    # never consume a previous pair's prediction. Conditions themselves are
    # stable because sequential callbacks are rejected at request entry.
    for name in ("hidden_states", "timestep"):
      if isinstance(expected.get(name), torch.Tensor):
        expected[name] = expected[name].detach().clone()
    request.replay = _Replay(_model_name, request.scheduler_steps, expected, (branches[1][0], ))
    return (branches[0][0], )

  @contextmanager
  def install_cache(self):
    """Insert DBCache underneath CFG without rebuilding distributed groups."""
    self._detach()
    try:
      yield
    finally:
      self.install()

  def _detach(self) -> None:
    if self.request is not None:
      raise RuntimeError("Cannot remove CFG parallelism during an active request.")
    self.pipe.__class__ = self.original_class
    for obj, name, existed, value in reversed(self._saved_instance_attrs):
      if existed:
        setattr(obj, name, value)
      elif name in obj.__dict__:
        # Tolerate attributes already released by other cleanup paths
        # (e.g. `remove_parallelism_stats` drops `_is_parallelized` and
        # `_parallelism_config` before this detach runs).
        delattr(obj, name)
    if getattr(self.pipe, "_cache_dit_cfg_parallel_handle", None) is self:
      delattr(self.pipe, "_cache_dit_cfg_parallel_handle")
    self._saved_instance_attrs.clear()

  def remove(self) -> None:
    if self._removed:
      return
    self._detach()
    if dist.is_initialized():
      dist.destroy_process_group(self.control_group)
    self._removed = True


def enable_cfg_parallel(pipe: Any, parallelism_config: Any):
  if getattr(pipe, "_cache_dit_cfg_parallel_handle", None) is not None:
    raise ValueError("CFG parallelism is already enabled; disable it before re-enabling.")
  validate_cfg_parallel_pipeline(pipe, parallelism_config)
  if not parallelism_config.cfg_enabled():
    raise ValueError("CFG parallelism requires ParallelismConfig(cfg_size=2).")
  handle = CFGParallelHandle(pipe, parallelism_config)
  try:
    handle.install()
  except Exception:
    handle.remove()
    raise
  return pipe


def disable_cfg_parallel(pipe: Any) -> None:
  handle = getattr(pipe, "_cache_dit_cfg_parallel_handle", None)
  if handle is not None:
    handle.remove()
