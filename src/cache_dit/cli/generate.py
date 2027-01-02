import os
import sys
from ..envs import env_bool
from ..logger import (
  init_logger,
  suppress_torch_compile_loggers,
  globally_suppress_loggers,
)

# Prefer to supppress loggers globally for better readability,
# if the environment variable is set to enable loggers suppress.
# Otherwise, users may see messy logs from some noisy loggers,
# which can be confusing.
loggers_suppress_env = os.environ.get(
  "CACHE_DIT_ENABLE_LOGGERS_SUPPRESS",
  None,
)
if loggers_suppress_env is None or env_bool("CACHE_DIT_ENABLE_LOGGERS_SUPPRESS"):
  globally_suppress_loggers()
  suppress_torch_compile_loggers()

from ..quantization.config import QuantizeBackendUnsupportedError
from .entrypoint import preflight_quantize_config
from .quantize import SvdqPtqCliQuantizationError
from .utils import get_base_args, maybe_postprocess_args
from .registers import ModelRegistry, TaskType  # noqa: F403, F401

logger = init_logger(__name__)

_TASK_NAMES = [task.name for task in TaskType]


def _is_model_path(selector: str) -> bool:
  """Whether a positional is a model path rather than a registered model name.

  A registered name is a model selector (several models branch on `args.model`); everything
  else, e.g. `/data/FLUX.1-dev`, `./flux` or `org/name`, is matched against the default models.

  :param selector: First positional argument.
  :returns: True when the selector should be matched against the registered default models.
  """

  return selector not in ModelRegistry.list_models()


def add_selector_args(parser):
  parser.add_argument(
    "task",
    type=str,
    nargs="?",
    default="generate",
    help=("Run a model by three forms: `list` to list all available models; a registered model "
          "name, e.g. `flux`; or a model directory / repo id, e.g. `/data/FLUX.1-dev` or "
          "`black-forest-labs/FLUX.1-dev`, whose model is matched from the model path "
          "(defaults to 'generate' task)."),
  )
  parser.add_argument(
    "model",
    type=str,
    nargs="?",
    default=None,
    help="Registered model to run, for the `generate <model>` form. If not specified, skip running.",
  )
  parser.add_argument(
    "--task",
    dest="task_type",
    type=str.upper,
    choices=_TASK_NAMES,
    default=None,
    help=("Task the model drives, e.g. T2I, T2V, I2V, IE2I. Only needed when a model path "
          "matches several models; without it the model's default task is used "
          "(T2I for image models, then the video tasks)."),
  )
  parser.add_argument(
    "--model-summary",
    "--msummary",
    "--example-summary",
    "--esummary",
    dest="model_summary",
    action="store_true",
    default=False,
    help="Enable model summary logging (the example-named flags are deprecated aliases).",
  )


def resolve_selector(parser, args):
  selector, second = args.task, args.model
  if selector == "generate":
    # The `generate <model>` form: the selector is the second positional.
    selector, second = second, None
  if selector == "list":
    args.task = "list"
  elif selector is None:
    args.task = "generate"
    args.model = None
    if args.task_type is not None:
      parser.error("--task needs a model name or a model path.")
  elif _is_model_path(selector):
    if second is not None:
      parser.error(f"'{second}' cannot follow the model path '{selector}'; the model is matched "
                   "from the model path, pass --task to pick a task instead.")
    task = TaskType[args.task_type] if args.task_type is not None else None
    model_path = os.path.expandvars(os.path.expanduser(selector))
    from ..quantization.serialization import get_quantized_pipeline_source

    source_model = get_quantized_pipeline_source(model_path) or selector
    try:
      name, candidates = ModelRegistry.select_model(source_model, task)
    except KeyError as error:
      parser.error(f"{error.args[0]} Run 'python -m cache_dit.generate list' to see the models "
                   "and their default models.")
    except LookupError as error:
      parser.error(str(error))
    slot = ModelRegistry.get_path_slot(name)
    if getattr(args, slot) is not None:
      parser.error(f"--{slot.replace('_', '-')} cannot be combined with a model path argument; "
                   f"'{selector}' is the model '{name}' loads through --{slot.replace('_', '-')}, "
                   "pass one of them.")
    args.task = "generate"
    args.model = name
    setattr(args, slot, model_path)
    others = ", ".join(f"{other} ({ModelRegistry.get_task(other).name})" for other in candidates
                       if other != name)
    logger.info(f"Model path '{selector}' matched model '{name}' "
                f"({ModelRegistry.get_task(name).name}).")
    if others:
      logger.info(f"Other models for this checkpoint: {others}; pass --task to pick one of them.")
  else:
    if second is not None:
      parser.error(f"unrecognized arguments: {second}")
    if selector not in ModelRegistry.list_models():
      from .models import _MODEL_IMPORT_ERRORS

      hint = ""
      if _MODEL_IMPORT_ERRORS:
        failures = "; ".join(f"{family}: {error}" for family, error in _MODEL_IMPORT_ERRORS.items())
        hint = f" Some model families were skipped because of import failures: {failures}"
      parser.error(f"Unknown model '{selector}'. Run 'python -m cache_dit.generate list' to see "
                   f"the available models.{hint}")
    args.task = "generate"
    args.model = selector
    if args.task_type is not None:
      actual = ModelRegistry.get_task(selector)
      if actual.name != args.task_type:
        parser.error(f"--task {args.task_type} does not match model '{selector}', "
                     f"which drives {actual.name}.")

  return args


def get_model_args():
  parser = get_base_args(parse=False)
  add_selector_args(parser)
  args = parser.parse_args()
  try:
    args = maybe_postprocess_args(resolve_selector(parser, args))
    preflight_quantize_config(args)
    return args
  except (SvdqPtqCliQuantizationError, QuantizeBackendUnsupportedError) as exc:
    parser.error(str(exc))


def entrypoint():
  args = get_model_args()
  if args.task == "list":
    logger.info("Available models:")
    from .models import _MODEL_IMPORT_ERRORS

    for family, error in _MODEL_IMPORT_ERRORS.items():
      logger.warning("Skipped model family '%s': %s", family, error)
    max_name_len = max((len(name) for name in ModelRegistry.list_models()), default=0)
    for name in ModelRegistry.list_models():
      default = ModelRegistry.get_default(name)
      task = ModelRegistry.get_task(name).name
      # format by max_name_len
      info = f"- ✅ {name:<{max_name_len}} [{task}] - Default: {default}"
      logger.info(info)
    logger.info(
      "Pass a model directory or repo id instead of a registered name to match the "
      "model from the model path, e.g. `python3 -m cache_dit.generate /path/to/FLUX.1-dev`; "
      "add `--task T2I` (T2V, I2V, ...) when the checkpoint serves several tasks.")
    exit(0)
  else:
    if args.model is None:
      logger.error("Please specify a model name or a model path to run. Use "
                   "'python3 -m cache_dit.generate list' to see all available models.")
      exit(1)

    use_npu_ray = args.ray_device == "npu"
    if use_npu_ray:
      if args.launcher == "local":
        raise ValueError("--ray-device npu requires Ray and cannot use --launcher local.")
      if args.repeat < 1:
        raise ValueError("--ray-device npu requires at least one inference call (--repeat >= 1).")
      args.executor = "ray"
    else:
      if args.quantize_fields.get("backend") == "mindiesd":
        from ..quantization.mindiesd import require_mindiesd_runtime

        require_mindiesd_runtime()

      from .ray import maybe_launch_parallel

      if maybe_launch_parallel(args, sys.argv[1:]):
        return

    if args.cache_summary or args.model_summary:
      # Only logging all args when the 'summary' flag is set for better readability.
      logger.info("Running model with the following arguments:")
      for arg, value in vars(args).items():
        logger.info(f"- {arg}: {value}")

    if use_npu_ray:
      from .ray_pipeline import close_ray_model_on_error, prepare_ray_model

      model = prepare_ray_model(args, ModelRegistry.get_task(args.model))
      with close_ray_model_on_error(model):
        model.run()
    else:
      ModelRegistry.get_model(args, args.model).run()


__all__ = ["entrypoint"]
