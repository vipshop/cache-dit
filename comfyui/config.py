"""Translate ComfyUI node inputs into cache-dit serve arguments."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from typing import Any, Optional

import yaml

_SUPPORTED_TASKS = {"T2I", "IE2I", "T2V", "T2VA"}
_CACHE_TYPES = {"dbcache", "seacache", "softcache"}
_DEFAULT_OUTPUT_DIR = os.path.join(tempfile.gettempdir(), "cache_dit_comfyui")
_LOAD_KEY_IGNORED = {
  "cache_summary",
  "height",
  "launch_config",
  "model_summary",
  "negative_prompt",
  "num_frames",
  "output_dir",
  "profile",
  "profile_activities",
  "profile_dir",
  "prompt",
  "repeat",
  "save_path",
  "saved_fps",
  "seed",
  "track_memory",
  "verbose",
  "width",
}


class ConfigError(ValueError):
  """Invalid ComfyUI model or launch configuration."""


def parse_launch_yaml(text: Optional[str]):
  """Parse a canonical launch YAML document.

  :param text: YAML text from the Model node, or an empty value.
  :returns: A validated ``LaunchConfig`` or None when no overrides were given.
  """

  if text is None or not str(text).strip():
    return None
  from cache_dit.launch_config import load_launch_config

  try:
    payload = yaml.safe_load(text)
  except yaml.YAMLError as error:
    raise ConfigError(f"Invalid launch YAML: {error}") from error
  if payload is None:
    return None
  if not isinstance(payload, dict):
    raise ConfigError("launch_yaml must contain a YAML mapping.")
  try:
    launch = load_launch_config(payload)
  except (TypeError, ValueError) as error:
    raise ConfigError(str(error)) from error
  cache_type = str(launch.cache.get("type", "dbcache")).lower()
  if cache_type not in _CACHE_TYPES:
    raise ConfigError(
      f"Unsupported cache type {cache_type!r}; remove the cache section to disable caching.")
  return launch


def build_args(
  model: str,
  *,
  task: str = "AUTO",
  launch_yaml: str = "",
  warmup: int = 1,
  warmup_num_inference_steps: int = 0,
  ray_address: Optional[str] = None,
  ray_runtime_env: Optional[str] = None,
  ray_transfer_backend: str = "auto",
  ray_device: str = "cuda",
  output_dir: Optional[str] = None,
):
  """Build the resolved serve Namespace used by ``ModelAdapter``.

  :param model: Registered cache-dit model name, model directory or repo id.
  :param task: ``AUTO`` or one of the supported task names.
  :param launch_yaml: Canonical launch YAML.
  :param warmup: Number of warmup pipeline calls.
  :param warmup_num_inference_steps: Optional smaller step count for warmup.
  :param ray_address: Optional existing Ray address.
  :param ray_runtime_env: Optional JSON runtime environment for Ray.
  :param ray_transfer_backend: Ray transfer backend.
  :param ray_device: Accelerator for the Ray worker.
  :param output_dir: Optional output directory used by the serve parser.
  :returns: Fully resolved ``argparse.Namespace``.
  """

  if not str(model).strip():
    raise ConfigError("model must not be empty.")
  task = str(task or "AUTO").upper()
  if task != "AUTO" and task not in _SUPPORTED_TASKS:
    raise ConfigError(
      f"Unsupported task {task!r}; expected AUTO or one of {sorted(_SUPPORTED_TASKS)}.")

  from cache_dit.cli.entrypoint import get_base_args, maybe_postprocess_args
  from cache_dit.cli.generate import add_selector_args, resolve_selector
  from cache_dit.cli.registers import ModelRegistry
  from cache_dit.cli.serve.cli import add_serve_args

  parser = get_base_args(parse=False)
  add_selector_args(parser)
  add_serve_args(parser)
  argv = [str(model), "--warmup", str(max(0, int(warmup)))]
  if ray_device != "cuda":
    argv.extend(["--ray-device", str(ray_device)])
  if task != "AUTO":
    argv.extend(["--task", task])
  if warmup_num_inference_steps and int(warmup_num_inference_steps) > 0:
    argv.extend(["--warmup-num-inference-steps", str(int(warmup_num_inference_steps))])
  if ray_address:
    argv.extend(["--ray-address", str(ray_address)])
  if ray_runtime_env:
    try:
      json.loads(ray_runtime_env)
    except json.JSONDecodeError as error:
      raise ConfigError(f"ray_runtime_env must be JSON: {error}") from error
    argv.extend(["--ray-runtime-env", str(ray_runtime_env)])
  if ray_transfer_backend:
    argv.extend(["--ray-transfer-backend", str(ray_transfer_backend)])
  output_dir = output_dir or _DEFAULT_OUTPUT_DIR
  os.makedirs(output_dir, exist_ok=True)
  argv.extend(["--output-dir", output_dir])

  try:
    args = parser.parse_args(argv)
    launch = parse_launch_yaml(launch_yaml)
    if launch is not None:
      args.launch_config = launch
    args = maybe_postprocess_args(resolve_selector(parser, args))
  except SystemExit as error:
    raise ConfigError("cache-dit rejected the model or launch configuration.") from error
  except (TypeError, ValueError) as error:
    raise ConfigError(str(error)) from error

  actual_task = ModelRegistry.get_task(args.model).name
  if actual_task not in _SUPPORTED_TASKS:
    raise ConfigError(
      f"{args.model} drives {actual_task}; ComfyUI currently supports {sorted(_SUPPORTED_TASKS)}.")
  if task != "AUTO" and actual_task != task:
    raise ConfigError(f"Requested task {task}, but {args.model} drives {actual_task}.")
  args.served_model_name = args.served_model_name or args.model
  return args


def load_key(args, *, ignore_steps: bool = False) -> str:
  """Build a stable key for the resident model and optimization recipe.

  Prompt/seed/size are excluded so request-level sampling changes do not reload the model. Step
  count is included because cache presets and warmup can depend on it. Pass
  ``ignore_steps=True`` to identify the model/recipe family without the step-dependent part.

  :param args: Resolved serve Namespace.
  :param ignore_steps: Exclude the denoising step count from the key.
  :returns: Hex digest of the load-relevant fields.
  """

  payload: dict[str, Any] = {}
  for name, value in vars(args).items():
    if name.startswith("_") or name in _LOAD_KEY_IGNORED:
      continue
    if ignore_steps and name == "num_inference_steps":
      continue
    if callable(value):
      continue
    payload[name] = value
  encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
  return hashlib.sha256(encoded).hexdigest()
