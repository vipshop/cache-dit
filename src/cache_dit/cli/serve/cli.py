"""Command line entry for the OpenAI-compatible cache-dit server."""

import argparse
import json
import os

from ...logger import init_logger
from ...quantization.config import QuantizeBackendUnsupportedError
from ..entrypoint import get_base_args, maybe_postprocess_args, preflight_quantize_config
from ..quantize import SvdqPtqCliQuantizationError
from ..generate import add_selector_args, resolve_selector
from ..ray_pipeline import close_ray_model_on_error, prepare_ray_model
from ..registers import ModelRegistry, TaskType
from ...quantization.svdquant.deferred import few_shot_ready

logger = init_logger(__name__)


def _json_object(value: str) -> dict:
  parsed = json.loads(value)
  if not isinstance(parsed, dict):
    raise argparse.ArgumentTypeError("Expected a JSON object.")
  return parsed


def _positive_int(value: str) -> int:
  parsed = int(value)
  if parsed < 1:
    raise argparse.ArgumentTypeError("Expected a positive integer.")
  return parsed


def _positive_float(value: str) -> float:
  parsed = float(value)
  if parsed <= 0:
    raise argparse.ArgumentTypeError("Expected a positive number of seconds.")
  return parsed


def _non_negative_float(value: str) -> float:
  parsed = float(value)
  if parsed < 0:
    raise argparse.ArgumentTypeError("Expected a non-negative number of seconds.")
  return parsed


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
  parser.add_argument(
    "--max-queue-depth",
    type=_positive_int,
    default=None,
    help=("Maximum active (queued or running) video jobs; extra create requests get HTTP 429. "
          "Default: unlimited."),
  )
  parser.add_argument(
    "--request-timeout",
    type=_positive_float,
    default=None,
    help=("Maximum seconds to wait for the single execution slot (queue wait, not total "
          "generation time); timed-out waiters get HTTP 504. Default: wait indefinitely."),
  )
  parser.add_argument(
    "--shutdown-grace-timeout",
    type=_non_negative_float,
    default=5.0,
    help=("Seconds to wait for running video jobs during shutdown before cancelling them. "
          "Default: 5.0."),
  )
  parser.add_argument(
    "--max-history",
    type=_positive_int,
    default=256,
    help=("Number of completed/failed video jobs and generated image records kept before the "
          "oldest are evicted. Default: 256."),
  )
  parser.add_argument("--executor", choices=("ray", ), default="ray")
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
  try:
    args = maybe_postprocess_args(resolve_selector(parser, args))
    preflight_quantize_config(args)
    return args
  except (SvdqPtqCliQuantizationError, QuantizeBackendUnsupportedError) as exc:
    parser.error(str(exc))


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

  model = prepare_ray_model(args, task)
  with close_ray_model_on_error(model):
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


__all__ = ["add_serve_args", "entrypoint", "get_serve_args"]
