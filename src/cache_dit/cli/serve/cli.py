"""Command line entry for the OpenAI-compatible cache-dit server."""

import argparse
import copy
import json
import os

import torch

from ...logger import init_logger
from ..entrypoint import get_base_args, maybe_postprocess_args
from ..generate import add_selector_args, resolve_selector
from ..registers import ModelRegistry, TaskType
from ...quantization.svdquant.deferred import few_shot_ready

logger = init_logger(__name__)


def _json_object(value: str) -> dict:
  parsed = json.loads(value)
  if not isinstance(parsed, dict):
    raise argparse.ArgumentTypeError("Expected a JSON object.")
  return parsed


def _worker_pipeline_factory(args: argparse.Namespace, model_name: str):
  """Build a per-worker pipeline factory without serializing the driver pipeline.

  The driver already holds one full pipeline for request mapping. Sending it through the Ray object
  store duplicates that pipeline in Plasma and in every worker, which is prohibitive for 60+ GiB
  modular checkpoints such as MiniMax-H3. Workers therefore rebuild the pipeline from the model
  directory through the same ``ModelConfig`` used by the driver.

  :param args: Resolved serve arguments.
  :param model_name: Registered model to rebuild on every worker.
  :returns: A zero-argument callable returning a pipeline.
  """
  worker_args = copy.deepcopy(args)
  worker_args.executor = "local"
  worker_args.init_distributed = False
  # Keep the TP degree so per-rank quantized checkpoints resolve the right slice; the plan itself
  # is applied later by the Ray engine inside each actor.
  worker_args.parallel_type = None
  worker_args.parallel_degrees = dict(getattr(args, "parallel_degrees", None) or {})
  worker_args.ray_transfer_fn = None

  def build_pipeline():
    from ..registers import ModelRegistry

    adapter = ModelRegistry.get_model(worker_args, model_name)
    return adapter.init_config.get_pipe(worker_args)

  return build_pipeline


def add_serve_args(parser) -> None:
  """Add flags that only apply to the HTTP server.

  :param parser: Argument parser extended with serve flags.
  """
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8000)
  parser.add_argument("--served-model-name", default=None)
  parser.add_argument("--output-dir", default="./outputs/serve")
  parser.add_argument("--api-key", default=os.environ.get("CACHE_DIT_API_KEY"))
  parser.add_argument("--max-image-mb", type=int, default=20)
  parser.add_argument("--public-url", default=None)
  parser.add_argument("--executor", choices=("ray", ), default="ray")
  parser.add_argument(
    "--ray-device",
    choices=("cuda", "npu"),
    default="cuda",
    help="Accelerator requested by the Ray workers. NPU supports one text-to-image worker.",
  )
  parser.add_argument("--ray-address", default=None)
  parser.add_argument("--ray-runtime-env", type=_json_object, default=None)
  parser.add_argument(
    "--ray-transfer-backend",
    choices=("auto", "save_pretrained", "from_pretrained", "object_store"),
    default="auto",
  )


def get_serve_args() -> argparse.Namespace:
  """Parse generate-compatible model and optimization flags plus serve flags.

  :returns: Fully resolved serve arguments.
  """
  parser = get_base_args(parse=False)
  add_selector_args(parser)
  add_serve_args(parser)
  args = parser.parse_args()
  return maybe_postprocess_args(resolve_selector(parser, args))


def entrypoint() -> None:
  """Initialize the model and Ray workers, then start uvicorn."""
  args = get_serve_args()
  if args.task == "list":
    for name in ModelRegistry.list_models():
      logger.info("- %s [%s] - Default: %s", name,
                  ModelRegistry.get_task(name).name, ModelRegistry.get_default(name))
    return
  if args.model is None:
    raise ValueError("Specify a model name or model path. Use `python -m cache_dit.serve list`.")
  supported_tasks = (TaskType.T2I, TaskType.IE2I, TaskType.T2V, TaskType.T2VA)
  task = ModelRegistry.get_task(args.model)
  if task not in supported_tasks:
    raise ValueError("cache_dit.serve currently supports only T2I/IE2I/T2V/T2VA models.")

  if args.ray_device == "npu":
    if task != TaskType.T2I or args.parallel_type is not None:
      raise ValueError("--ray-device npu requires a text-to-image model and one worker.")
    if args.quantize_fields or args.quantized_pipeline_manifest is not None:
      raise ValueError("--ray-device npu requires BF16 weights without quantization.")
    if args.warmup < 1:
      raise ValueError("--ray-device npu requires at least one warmup call.")

  args.init_distributed = False
  if args.executor == "ray" and args.ray_transfer_backend == "auto":
    args.ray_transfer_fn = _worker_pipeline_factory(args, args.model)
  model = ModelRegistry.get_model(args, args.model)
  if args.ray_device == "npu" and model.init_config.torch_dtype != torch.bfloat16:
    raise ValueError("--ray-device npu requires a BF16 model.")
  try:
    model.setup()
    model.warmup()
    for _ in range(32):
      if few_shot_ready(model.pipe):
        break
      logger.info("SVDQ few-shot quantization is still pending; running another warmup call.")
      model.infer()
    if not few_shot_ready(model.pipe):
      raise RuntimeError("SVDQ few-shot quantization did not finish after 32 pipeline calls; "
                         "refusing to open the HTTP port with pending quantization.")
    from .app import create_app
    import uvicorn

    app = create_app(model, args)
    uvicorn.run(app, host=args.host, port=args.port, workers=1, timeout_graceful_shutdown=30)
  except BaseException:
    if model.pipe is not None:
      try:
        model.close()
      except Exception:
        logger.exception("Failed to close the inference engine after a server error.")
    raise


__all__ = ["add_serve_args", "entrypoint", "get_serve_args"]
