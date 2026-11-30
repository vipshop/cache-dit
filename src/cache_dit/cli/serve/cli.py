"""Command line entry for the OpenAI-compatible cache-dit server."""

import argparse
import json
import os

from ...logger import init_logger
from ..entrypoint import get_base_args, maybe_postprocess_args
from ..generate import add_selector_args, resolve_selector
from ..registers import ExampleRegister, ExampleType
from ...quantization.svdquant.deferred import few_shot_ready

logger = init_logger(__name__)


def _json_object(value: str) -> dict:
  parsed = json.loads(value)
  if not isinstance(parsed, dict):
    raise argparse.ArgumentTypeError("Expected a JSON object.")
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
  parser.add_argument("--executor", choices=("ray", ), default="ray")
  parser.add_argument("--ray-address", default=None)
  parser.add_argument("--ray-runtime-env", type=_json_object, default=None)
  parser.add_argument(
    "--ray-transfer-backend",
    choices=("auto", "save_pretrained", "from_pretrained", "object_store"),
    default="auto",
  )
  parser.add_argument("--ray-use-compile", action="store_true", default=False)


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
    for name in ExampleRegister.list_examples():
      logger.info("- %s [%s] - Default: %s", name,
                  ExampleRegister.get_task(name).name, ExampleRegister.get_default(name))
    return
  if args.example is None:
    raise ValueError("Specify an example name or model path. Use `python -m cache_dit.serve list`.")
  supported_tasks = (ExampleType.T2I, ExampleType.IE2I, ExampleType.T2V, ExampleType.T2VA)
  if ExampleRegister.get_task(args.example) not in supported_tasks:
    raise ValueError("cache_dit.serve currently supports only T2I/IE2I/T2V/T2VA examples.")

  args.init_distributed = False
  example = ExampleRegister.get_example(args, args.example)
  example.setup()
  try:
    example.warmup()
    for _ in range(32):
      if few_shot_ready(example.pipe):
        break
      logger.info("SVDQ few-shot quantization is still pending; running another warmup call.")
      example.infer()
    if not few_shot_ready(example.pipe):
      raise RuntimeError("SVDQ few-shot quantization did not finish after 32 pipeline calls; "
                         "refusing to open the HTTP port with pending quantization.")
    from .app import create_app
    import uvicorn

    app = create_app(example, args)
    uvicorn.run(app, host=args.host, port=args.port, workers=1, timeout_graceful_shutdown=30)
  except BaseException:
    if example.pipe is not None:
      example.close()
    raise


__all__ = ["add_serve_args", "entrypoint", "get_serve_args"]
