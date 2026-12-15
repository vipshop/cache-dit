"""Shared setup for the CLI's pipeline-level Ray executor."""

import copy
import os
from contextlib import contextmanager

import torch

from ..logger import init_logger
from .registers import ModelRegistry, TaskType

logger = init_logger(__name__)


def _worker_pipeline_factory(args):
  # Rebuild the pipeline in the worker to avoid copying it through the object store.
  worker_args = copy.deepcopy(args)
  worker_args.executor = "local"
  worker_args.init_distributed = False
  worker_args.parallel_type = None
  # The copied parallel_degrees retain the TP degree for serialized checkpoint slices.
  # Keep the driver-side transfer callback out of the worker.
  worker_args.ray_transfer_fn = None

  def build_pipeline():
    adapter = ModelRegistry.get_model(worker_args, worker_args.model)
    return adapter.init_config.get_pipe(worker_args)

  return build_pipeline


def prepare_ray_model(args, task):
  """Configure Ray transport and validate the single-NPU model before loading weights."""
  if args.ray_device == "npu":
    if args.parallel_type is not None or int(os.environ.get("WORLD_SIZE") or "1") > 1:
      raise ValueError("--ray-device npu requires one worker.")
    is_klein_edit = task == TaskType.IE2I and args.model == "flux2_klein_4b_edit"
    if task != TaskType.T2I and not is_klein_edit:
      raise ValueError("--ray-device npu requires a text-to-image model or flux2_klein_4b_edit.")
    use_mindiesd = args.quantize_fields.get("backend") == "mindiesd"
    if args.quantized_pipeline_manifest is not None or (args.quantize_fields and not use_mindiesd):
      raise ValueError("--ray-device npu requires BF16 source weights and only supports "
                       "online w8a8_npu quantization.")
    if use_mindiesd and getattr(args, "ray_transfer_backend", "auto") != "auto":
      raise ValueError("MindIE-SD W8A8 requires --ray-transfer-backend auto.")
    if args.warmup < 1:
      raise ValueError("--ray-device npu requires at least one warmup call.")

  args.init_distributed = False
  if getattr(args, "ray_transfer_backend", "auto") == "auto":
    args.ray_transfer_fn = _worker_pipeline_factory(args)
  # Registry factories build the adapter; setup loads the pipeline and starts Ray.
  model = ModelRegistry.get_model(args, args.model)
  if args.ray_device == "npu" and model.init_config.torch_dtype != torch.bfloat16:
    raise ValueError("--ray-device npu requires a BF16 model.")
  return model


@contextmanager
def close_ray_model_on_error(model):
  """Release a started Ray engine while preserving the original exception."""
  try:
    yield
  except BaseException:
    if model.pipe is not None:
      try:
        model.close()
      except Exception:
        logger.exception("Failed to close the Ray inference engine after a CLI error.")
    raise
