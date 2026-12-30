"""Shared SVDQ few-shot lifecycle helpers for CLI and Ray workers."""

from typing import Any, Callable, Optional

import torch

from ...logger import init_logger
from ...utils import iter_transformer_modules, resolve_pipe
from .ptq import _register_post_quantize_callback

logger = init_logger(__name__)


def should_defer_few_shot_pipeline_move(transformer: Any) -> bool:
  """Whether a transformer must move only after few-shot materialization.

  :param transformer: Transformer with an optional armed few-shot controller.
  :returns: True when deferred pipeline placement is required.
  """
  if transformer is None or not getattr(transformer, "_svdq_pending_quantization", False):
    return False
  controller = getattr(transformer, "_svdq_few_shot_controller", None)
  if controller is None:
    return False
  if controller.context.svdq_kwargs.get("smooth_strategy") != "few_shot":
    return False
  if not bool(controller.context.svdq_kwargs.get("defer_move_to_execution_device", False)):
    return False
  return bool(
    controller.context.svdq_kwargs.get("layerwise_offload", False)
    or controller.context.svdq_kwargs.get("offload_quantized_layers_to_cpu", False))


def should_skip_initial_few_shot_pipeline_move(transformer: Any) -> bool:
  """Whether an armed few-shot transformer must skip the initial pipeline move.

  :param transformer: Transformer with an optional armed few-shot controller.
  :returns: True when layerwise activation collection owns initial placement.
  """
  if transformer is None or not getattr(transformer, "_svdq_pending_quantization", False):
    return False
  controller = getattr(transformer, "_svdq_few_shot_controller", None)
  if controller is None:
    return False
  if controller.context.svdq_kwargs.get("smooth_strategy") != "few_shot":
    return False
  return bool(controller.context.svdq_kwargs.get("layerwise_offload", False))


def should_skip_initial_few_shot_pipeline_move_from_config(quantize_config: Any) -> bool:
  """Predict initial-move skipping before a controller has been armed.

  :param quantize_config: Quantization configuration passed to a worker.
  :returns: True when few-shot layerwise collection must own initial placement.
  """
  if quantize_config is None:
    return False
  svdq_kwargs = getattr(quantize_config, "svdq_kwargs", None) or {}
  return bool(
    svdq_kwargs.get("smooth_strategy") == "few_shot"
    and svdq_kwargs.get("layerwise_offload", False))


def _record_deferred_error(pipe: Any, error: Exception) -> None:
  errors = getattr(pipe, "_svdq_deferred_errors", None)
  if errors is None:
    errors = []
    pipe._svdq_deferred_errors = errors
  errors.append(error)


def raise_deferred_svdq_error(pipe_or_adapter: Any) -> None:
  """Raise the first error recorded by a deferred few-shot callback.

  :param pipe_or_adapter: Pipeline or adapter owning the callback state.
  """
  pipe = resolve_pipe(pipe_or_adapter)
  errors = getattr(pipe, "_svdq_deferred_errors", None)
  if not errors:
    return
  error = errors[0]
  del pipe._svdq_deferred_errors
  raise RuntimeError(f"SVDQ deferred post-quantize callback failed: {error}") from error


def register_deferred_few_shot_pipeline_move_callbacks(pipe: Any, device: Any) -> bool:
  """Register the pipeline move that must follow few-shot materialization.

  :param pipe: Pipeline or block adapter owning one or more transformers.
  :param device: Execution device used after quantization.
  :returns: True when at least one transformer needs a deferred move.
  """
  if pipe is None:
    return False
  pipe = resolve_pipe(pipe) or pipe
  tracked_names = [
    name for name, transformer in iter_transformer_modules(pipe)
    if name is not None and should_defer_few_shot_pipeline_move(transformer)
  ]
  if not tracked_names:
    return False

  target_device = torch.device(device)

  def _register_for_transformer(name: str) -> None:
    transformer = getattr(pipe, name, None)
    if transformer is None:
      return

    def _callback(_quantized_module):
      try:
        remaining = [
          tracked_name for tracked_name in tracked_names
          if getattr(getattr(pipe, tracked_name, None), "_svdq_pending_quantization", False)
        ]
        if remaining:
          logger.info(
            "SVDQ few-shot quantization finished for %s; waiting for remaining modules before the "
            "final pipeline move: %s.", name, ", ".join(remaining))
          return
        current_transformer = getattr(pipe, name, None)
        runtime_layerwise_handle = getattr(
          current_transformer,
          "_svdq_runtime_layerwise_offload_handle",
          None,
        )
        if runtime_layerwise_handle is not None:
          pipe._svdq_move_to_device_after_forward = target_device
          logger.info(
            "SVDQ few-shot quantization finished for %s; keeping temporary runtime layerwise "
            "offload active until the current pipeline call returns, then moving the pipeline to "
            "%s.", name, target_device)
          return
        try:
          logger.info(
            "SVDQ few-shot quantization finished; moving pipeline to %s immediately so the "
            "current pipeline call can continue on the execution device.", target_device)
          pipe.to(target_device)
        except Exception as exc:
          pipe._svdq_move_to_device_after_forward = target_device
          logger.warning(
            "Immediate pipeline move to %s after SVDQ few-shot quantization failed with %s: %s. "
            "Falling back to a deferred move after the current pipeline call returns.",
            target_device,
            type(exc).__name__, exc)
      except Exception as exc:
        _record_deferred_error(pipe, exc)

    _register_post_quantize_callback(
      transformer,
      _callback,
      callback_name=f"pipeline_move:{name}:{target_device}",
    )

  for name in tracked_names:
    _register_for_transformer(name)

  logger.info(
    "Deferring final pipeline move to %s until SVDQ few-shot quantization finishes for %s.",
    target_device, ", ".join(tracked_names))
  return True


def maybe_finalize_deferred_svdq_pipe_move(pipe_or_adapter: Any) -> bool:
  """Finish a deferred pipeline move after the current forward returns.

  :param pipe_or_adapter: Pipeline or adapter with optional deferred move state.
  :returns: True when a pending move was finalized.
  """
  pipe = resolve_pipe(pipe_or_adapter)
  if pipe is None:
    return False
  target_device = getattr(pipe, "_svdq_move_to_device_after_forward", None)
  if target_device is None:
    return False

  delattr(pipe, "_svdq_move_to_device_after_forward")
  for name, transformer in iter_transformer_modules(pipe):
    handle = getattr(transformer, "_svdq_runtime_layerwise_offload_handle", None)
    if handle is None:
      continue
    logger.info(
      "Removing temporary runtime layerwise offload from %s before moving pipeline to %s.", name,
      target_device)
    handle.remove()
    delattr(transformer, "_svdq_runtime_layerwise_offload_handle")
  logger.info("Moving pipeline to %s after SVDQ few-shot runtime quantization completed.",
              target_device)
  pipe.to(target_device)
  return True


def should_defer_few_shot_compile(transformer: Any) -> bool:
  """Whether transformer compilation must wait for few-shot materialization.

  :param transformer: Transformer with an optional armed few-shot controller.
  :returns: True when deferred compilation is required.
  """
  if transformer is None or not getattr(transformer, "_svdq_pending_quantization", False):
    return False
  controller = getattr(transformer, "_svdq_few_shot_controller", None)
  if controller is None:
    return False
  if controller.context.svdq_kwargs.get("smooth_strategy") != "few_shot":
    return False
  return bool(controller.context.svdq_kwargs.get("few_shot_auto_compile", False))


def register_deferred_few_shot_compile_callback(
  pipe: Any,
  transformer: Any,
  name: str,
  compile_fn: Callable[[Any, str, Any], Any],
) -> None:
  """Register owner-specific compilation after few-shot materialization.

  :param pipe: Pipeline owning the transformer.
  :param transformer: Armed transformer receiving the callback.
  :param name: Transformer attribute name on the pipeline.
  :param compile_fn: Callable accepting ``(pipe, name, transformer)``.
  """
  controller = getattr(transformer, "_svdq_few_shot_controller", None)
  if controller is None:
    return

  def _callback(_quantized_module):
    try:
      current_transformer = getattr(pipe, name, None)
      if current_transformer is None:
        raise RuntimeError(
          f"Deferred few-shot compile skipped because {name} is no longer present.")
      compile_fn(pipe, name, current_transformer)
    except Exception as exc:
      _record_deferred_error(pipe, exc)

  _register_post_quantize_callback(transformer, _callback, callback_name=f"compile:{name}")
  logger.info("Deferring compile for %s until SVDQ few-shot quantization finishes.", name)


def register_deferred_few_shot_tp_overlap_callbacks(
  transformers: list[torch.nn.Module] | tuple[torch.nn.Module, ...],
  *,
  pipe: Any = None,
) -> bool:
  """Register ``enable_tp_overlap`` to run once all pending few-shot transformers materialize.

  :param transformers: Transformer modules sharing the deferred overlap session.
  :param pipe: Optional owning pipeline for deferred error recording.
  :returns: True when at least one pending transformer received the callback.
  """
  tracked = tuple(transformers)
  pending = [t for t in tracked if getattr(t, "_svdq_pending_quantization", False)]
  if not pending:
    return False
  owner = resolve_pipe(pipe) if pipe is not None else None

  def _callback(_quantized_module: torch.nn.Module) -> None:
    # TODO(tp-sp): coordinate multi-transformer few_shot compile so compile waits for tp_overlap.
    if any(getattr(t, "_svdq_pending_quantization", False) for t in tracked):
      return
    try:
      from ...distributed.tp_overlap import enable_tp_overlap

      enable_tp_overlap(tracked)
    except Exception as exc:
      if owner is not None:
        _record_deferred_error(owner, exc)
      raise

  for transformer in pending:
    _register_post_quantize_callback(transformer, _callback, callback_name="tp_overlap")
  logger.info("Deferring tp_overlap until SVDQ few-shot quantization finishes.")
  return True


def pending_few_shot_transformers(pipe_or_adapter: Any) -> list[str]:
  """Return transformer attribute names whose few-shot quantization is pending.

  :param pipe_or_adapter: Pipeline or adapter to inspect.
  :returns: Pending transformer attribute names.
  """
  return [
    name for name, transformer in iter_transformer_modules(pipe_or_adapter)
    if name is not None and getattr(transformer, "_svdq_pending_quantization", False)
  ]


def few_shot_ready(pipe_or_adapter: Any) -> bool:
  """Whether all transformers have completed few-shot materialization.

  :param pipe_or_adapter: Pipeline or adapter to inspect.
  :returns: True when no transformer remains pending.
  """
  ray_engine = getattr(pipe_or_adapter, "_cache_dit_ray_pipeline_engine", None)
  if ray_engine is not None:
    return ray_engine.few_shot_ready()
  return not pending_few_shot_transformers(pipe_or_adapter)


def cleanup_pending_few_shot(pipe_or_adapter: Any) -> None:
  """Remove pending few-shot hooks and activation accumulators.

  :param pipe_or_adapter: Pipeline or adapter to clean up.
  """
  for _name, transformer in iter_transformer_modules(pipe_or_adapter):
    cleanup: Optional[Callable[[], None]] = getattr(transformer,
                                                    "_svdq_cleanup_pending_quantization", None)
    if cleanup is not None:
      cleanup()


def assert_no_pending_few_shot(module: Any) -> None:
  """Raise when a module has not materialized its armed SVDQ few-shot quantization.

  :param module: Module or pipeline component that is about to be serialized.
  """
  if module is None:
    return
  pending = bool(getattr(module, "_svdq_pending_quantization", False))
  if not pending and isinstance(module, torch.nn.Module):
    pending = any(
      getattr(submodule, "_svdq_pending_quantization", False) for submodule in module.modules())
  if pending:
    raise RuntimeError(
      "SVDQ few_shot quantization has not materialized yet; run at least the configured "
      "few_shot_steps forward passes before saving. Materialized modules write their checkpoint "
      "through serialize_to; few_shot cannot be serialized offline by cache-dit-convert.")
