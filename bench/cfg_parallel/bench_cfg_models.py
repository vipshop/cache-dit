#!/usr/bin/env python3
"""Full-weight, full-pipeline CFG/TP/SP benchmark; no model loading is timed.

Examples (all controls, including offload, must match between comparisons)::

  python bench_cfg_models.py --family qwen --model /models/Qwen-Image \
    --mode baseline --offload block --output-dir results/qwen_baseline
  torchrun --standalone --nproc-per-node=2 bench_cfg_models.py \
    --family qwen --model /models/Qwen-Image --mode cfg2 --offload block \
    --reference-dir results/qwen_baseline --output-dir results/qwen_cfg2
  torchrun --standalone --nproc-per-node=4 bench_cfg_models.py \
    --family wan-i2v --model /models/Wan-I2V --image input.png --mode cfg2sp2 \
    --height 480 --width 832 --frames 17 --output-dir results/wan_cfg2sp2

Measured calls request decoded pixels, not output_type=latent. Native VAE decode
inputs (after final I2V conditioning) are retained for validation outside timing. Optional precomputed
embeddings change the scope, and are explicitly fingerprinted/reported.
"""

import argparse
import dataclasses
import functools
import hashlib
import importlib.metadata
import importlib
import inspect
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
import traceback
from datetime import timedelta

MODES = {
  "baseline": (1, 1, 1),
  "cfg2": (2, 1, 1),
  "tp2": (1, 2, 1),
  "sp2": (1, 1, 2),
  "cfg2tp2": (2, 2, 1),
  "cfg2sp2": (2, 1, 2),
  "tp4": (1, 4, 1),
  "sp4": (1, 1, 4),
}
FAMILIES = {
  "zimage": {
    "class":
    "ZImagePipeline",
    "height":
    1024,
    "width":
    1024,
    "steps":
    28,
    "prompt":
    "A cinematic photograph of an electric vehicle beside a lake at sunrise, mountains, golden light, detailed reflections.",
  },
  "qwen": {
    "class":
    "QwenImagePipeline",
    "height":
    1024,
    "width":
    1024,
    "steps":
    30,
    "prompt":
    "A cinematic photograph of a red electric vehicle beside a lake at sunrise, mountains, golden light, detailed reflections.",
  },
  "qwen-edit": {
    "class":
    "QwenImageEditPipeline",
    "height":
    1024,
    "width":
    1024,
    "steps":
    30,
    "prompt":
    "Change the main subject to red while preserving its shape and the background, realistic lighting, high detail.",
  },
  "wan-i2v": {
    "class":
    "WanImageToVideoPipeline",
    "height":
    480,
    "width":
    832,
    "steps":
    20,
    "prompt":
    "The camera slowly moves forward. The scene moves naturally, realistic details, cinematic lighting, smooth motion.",
  },
}


def parse_args(argv=None):
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--family", choices=FAMILIES, required=True)
  p.add_argument("--model",
                 required=True,
                 help="Local checkpoint directory, or model ID with --allow-download")
  p.add_argument("--revision")
  p.add_argument("--mode", choices=MODES, default="baseline")
  p.add_argument("--cache", choices=("off", "on", "both"), default="off")
  p.add_argument("--output-dir", type=Path, required=True)
  p.add_argument("--case-id",
                 help="Optional label; default is the input-configuration fingerprint prefix")
  p.add_argument("--reference-dir",
                 type=Path,
                 help="Uncached baseline output directory; matching seed_<n>_latent.pt files")
  p.add_argument("--image", type=Path, help="Required real conditioning image for Edit/I2V")
  p.add_argument("--prompt")
  p.add_argument("--negative-prompt", default="low quality, blurry, distorted, artifacts")
  p.add_argument("--height", type=int)
  p.add_argument("--width", type=int)
  p.add_argument("--steps", type=int)
  p.add_argument("--frames", type=int, default=17)
  p.add_argument("--fps", type=int, default=16)
  p.add_argument("--guidance-scale", type=float, default=4.0)
  p.add_argument("--guidance-scale-2", type=float)
  p.add_argument("--true-cfg-scale", type=float, default=4.0)
  p.add_argument("--cfg-truncation", type=float, default=1.0)
  p.add_argument("--max-sequence-length", type=int, default=512)
  p.add_argument("--seeds", nargs="+", type=int, default=[42])
  p.add_argument("--warmup", type=int, default=1)
  p.add_argument("--repeat", type=int, default=3)
  p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
  p.add_argument("--vae-dtype", choices=("inherit", "bf16", "fp16", "fp32"), default="inherit")
  p.add_argument("--offload", choices=("none", "model", "block"), default="none")
  p.add_argument("--blocks-per-group", type=int, default=1)
  p.add_argument("--vae-tiling", action="store_true")
  p.add_argument("--vae-slicing", action="store_true")
  p.add_argument("--attention-backend", default="native")
  p.add_argument(
    "--embeddings",
    type=Path,
    help=
    "Optional trusted torch.save dict of pipeline prompt_embeds/negative_prompt_embeds and masks; text encoding is then excluded"
  )
  p.add_argument(
    "--preencode",
    action="store_true",
    help=
    "Encode real positive/negative text (including Edit input image) before timing, remove the text encoder, then install parallelism; measured calls still include image/VAE conditioning and final decode"
  )
  p.add_argument("--allow-download", action="store_true")
  p.add_argument("--save-every-run", action="store_true")
  p.add_argument("--atol", type=float, default=0.02)
  p.add_argument("--rtol", type=float, default=0.02)
  p.add_argument("--require-close",
                 action="store_true",
                 help="Fail if a matching reference latent is outside tolerances")
  p.add_argument("--require-rank-consistency",
                 action="store_true",
                 help="Require bitwise identical final latent hashes within this run")
  p.add_argument("--cache-threshold", type=float, default=0.24)
  p.add_argument("--cache-warmup-steps", type=int, default=4)
  p.add_argument("--cache-max-continuous", type=int, default=3)
  p.add_argument("--timeout-seconds", type=int, default=1800)
  p.add_argument(
    "--dry-run",
    action="store_true",
    help="Validate CLI/paths and print resolved plan without importing CUDA/model libraries")
  args = p.parse_args(argv)
  defaults = FAMILIES[args.family]
  for key in ("prompt", "height", "width", "steps"):
    if getattr(args, key) is None:
      setattr(args, key, defaults[key])
  for key in ("height", "width", "steps", "frames", "repeat", "blocks_per_group", "fps"):
    if getattr(args, key) < 1:
      p.error("--" + key.replace("_", "-") + " must be positive")
  if args.warmup < 0:
    p.error("--warmup must be nonnegative")
  if args.family in ("qwen-edit", "wan-i2v") and (args.image is None or not args.image.is_file()):
    p.error("--image must name an existing conditioning image for Edit/I2V")
  if args.embeddings is not None and not args.embeddings.is_file():
    p.error("--embeddings file does not exist")
  if args.preencode and args.embeddings is not None:
    p.error("Choose --preencode or --embeddings, not both")
  if args.preencode and args.family == "zimage":
    p.error(
      "--preencode currently audits Qwen/Edit/Wan contracts; Z-Image uses its full text pipeline")
  if args.embeddings is not None and args.family == "zimage":
    p.error(
      "--embeddings currently audits Qwen/Edit/Wan Tensor contracts; Z-Image uses its full text pipeline"
    )
  if args.family in ("qwen", "qwen-edit") and args.true_cfg_scale <= 1 and MODES[args.mode][0] > 1:
    p.error("CFG2 benchmark requires --true-cfg-scale > 1")
  if args.family == "wan-i2v" and args.guidance_scale <= 1 and MODES[args.mode][0] > 1:
    p.error("CFG2 benchmark requires --guidance-scale > 1")
  if args.family == "zimage" and (args.guidance_scale <= 0
                                  or args.cfg_truncation <= 0) and MODES[args.mode][0] > 1:
    p.error("CFG2 benchmark requires active Z-Image guidance")
  return args


def sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_save(path, data):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_name(path.name + ".tmp")
  temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n")
  temporary.replace(path)


def git_info(module_file):
  location = Path(module_file).resolve().parent
  for root in (location, *location.parents):
    if (root / ".git").exists():

      def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args],
                                       text=True,
                                       stderr=subprocess.DEVNULL).strip()

      try:
        return {
          "root": str(root),
          "commit": git("rev-parse", "HEAD"),
          "dirty": bool(git("status", "--porcelain"))
        }
      except (OSError, subprocess.CalledProcessError):
        break
  return None


def model_identity(model):
  root = Path(model)
  if not root.is_dir():
    return {
      "model_id": model,
      "weight_hash_policy": "remote model ID/revision, no bulk weight hashing"
    }
  metadata = {}
  for name in ("model_index.json", "transformer/config.json", "transformer_2/config.json",
               "vae/config.json"):
    path = root / name
    if path.is_file():
      metadata[name] = sha256(path)
  weights = sorted(
    (str(p.relative_to(root)), p.stat().st_size) for p in root.rglob("*.safetensors"))
  indices = {str(p.relative_to(root)): sha256(p) for p in root.rglob("*.safetensors.index.json")}
  return {
    "path":
    str(root.resolve()),
    "config_hashes":
    metadata,
    "index_hashes":
    indices,
    "weight_files":
    weights,
    "weight_bytes":
    sum(size for _, size in weights),
    "weight_hash_policy":
    "config/index SHA256; weight names and sizes only, not a hash of full weights"
  }


def source_inventory(pipe, cache_dit):
  files = {"harness": Path(__file__).resolve()}
  for key, module in {
      "pipeline": pipe,
      **{
        k: v
        for k, v in pipe.components.items() if k.startswith("transformer")
      }
  }.items():
    if module is not None:
      try:
        path = inspect.getsourcefile(type(module))
        if path:
          files[key] = Path(path)
      except (TypeError, OSError):
        pass
  package = Path(cache_dit.__file__).resolve().parent
  for relative in ("distributed/cfg_parallel.py", "distributed/cfg_adapters.py",
                   "distributed/config.py", "distributed/transformers/qwen_image.py",
                   "distributed/transformers/wan.py", "distributed/transformers/zimage.py",
                   "caching/cache_blocks/pattern_base.py"):
    path = package / relative
    if path.is_file():
      files["cache_dit/" + relative] = path
  return {
    name: {
      "path": str(path),
      "sha256": sha256(path)
    }
    for name, path in files.items() if path.is_file()
  }


def case_data(args):
  # Exclude mode/cache so candidates can compare to the same uncached baseline.
  keys = ("family", "model", "revision", "prompt", "negative_prompt", "height", "width", "steps",
          "frames", "guidance_scale", "guidance_scale_2", "true_cfg_scale", "cfg_truncation",
          "max_sequence_length", "dtype", "vae_dtype", "offload", "blocks_per_group", "vae_tiling",
          "vae_slicing", "attention_backend", "preencode")
  data = {key: getattr(args, key) for key in keys}
  data["image_sha256"] = sha256(args.image) if args.image else None
  data["embeddings_sha256"] = sha256(args.embeddings) if args.embeddings else None
  data[
    "scope"] = "precomputed-text-embeddings" if args.embeddings or args.preencode else "full-pipeline-text-encoding-included"
  data[
    "latent_scope"] = "native_VAE_decode_input_after_unpack_inverse_normalization_and_any_final_I2V_conditioning_blend"
  return data


def fingerprint(data):
  return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Recorder:
  """Instrument actual DiT calls, excluding CFG replay and CFG exchange."""

  def __init__(self, pipe, torch):
    self.pipe, self.torch = pipe, torch
    self.events, self.last_latent, self.decode_input, self.encoded_outputs = [], None, None, []
    self.restore = []
    self.original_step = pipe.scheduler.step

    @functools.wraps(self.original_step)
    def scheduler_step(*args, **kwargs):
      result = self.original_step(*args, **kwargs)
      self.last_latent = (result[0] if isinstance(result, tuple) else result.prev_sample).detach()
      return result

    self._setattr(pipe.scheduler, "step", scheduler_step)
    original_decode = pipe.vae.decode
    decode_signature = inspect.signature(original_decode)

    @functools.wraps(original_decode)
    def decode(*args, **kwargs):

      def first_tensor(value):
        if isinstance(value, torch.Tensor):
          return value
        if isinstance(value, (tuple, list)):
          return next((item for part in value if (item := first_tensor(part)) is not None), None)
        return None

      # Decorated Diffusers decode methods can expose only (*args, **kwargs),
      # so bind() may hide the actual latent inside a tuple. Prefer the native
      # first positional input, then explicit latent keyword contracts. Never
      # mistake an unrelated Tensor keyword (e.g. timestep) for the latent.
      value = args[0] if args and isinstance(args[0], torch.Tensor) else None
      latent_names = ("z", "sample", "latents", "latent")
      if value is None:
        value = next(
          (item for name in latent_names if (item := first_tensor(kwargs.get(name))) is not None),
          None)
      if value is None:
        bound = decode_signature.bind(*args, **kwargs)
        for name, parameter in decode_signature.parameters.items():
          if name in latent_names or parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            value = first_tensor(bound.arguments.get(name))
          elif parameter.kind == inspect.Parameter.VAR_KEYWORD:
            packed = bound.arguments.get(name, {})
            value = next(
              (item for key in latent_names if (item := first_tensor(packed.get(key))) is not None),
              None)
          if value is not None:
            break
      if value is None:
        raise RuntimeError("Cannot find native VAE decode input Tensor")
      self.decode_input = value.detach()
      return original_decode(*args, **kwargs)

    self._setattr(pipe.vae, "decode", decode)
    if callable(getattr(pipe, "encode_prompt", None)):
      original_encode = pipe.encode_prompt

      @functools.wraps(original_encode)
      def encode_prompt(*args, **kwargs):
        result = original_encode(*args, **kwargs)
        self.encoded_outputs.append(result)
        return result

      self._setattr(pipe, "encode_prompt", encode_prompt)
    handle = getattr(pipe, "_cache_dit_cfg_parallel_handle", None)
    for name in ("transformer", "transformer_2"):
      model = getattr(pipe, name, None)
      if model is None:
        continue
      if handle is not None:
        fn = handle.original_forwards[name]
        handle.original_forwards[name] = self._timed(fn, name)
        self.restore.append(lambda h=handle, n=name, f=fn: h.original_forwards.__setitem__(n, f))
      else:
        self._setattr(model, "forward", self._timed(model.forward, name))

  def _setattr(self, obj, name, value):
    existed, original = name in obj.__dict__, obj.__dict__.get(name)
    setattr(obj, name, value)

    def restore():
      if existed:
        setattr(obj, name, original)
      else:
        delattr(obj, name)

    self.restore.append(restore)

  def _timed(self, fn, name):

    @functools.wraps(fn)
    def timed(*args, **kwargs):
      start, end = self.torch.cuda.Event(enable_timing=True), self.torch.cuda.Event(
        enable_timing=True)
      start.record()
      before = time.perf_counter()
      result = fn(*args, **kwargs)
      cpu_interval = time.perf_counter() - before
      end.record()
      self.events.append((name, start, end, cpu_interval))
      return result

    return timed

  def reset(self):
    self.events.clear()
    self.last_latent = None
    self.decode_input = None
    self.encoded_outputs.clear()

  def stats(self):
    by_model = {}
    for name, start, end, wall in self.events:
      group = by_model.setdefault(name, {
        "calls": 0,
        "cuda_event_seconds": 0.0,
        "host_interval_seconds": 0.0
      })
      group["calls"] += 1
      group["cuda_event_seconds"] += start.elapsed_time(end) / 1000
      group["host_interval_seconds"] += wall
    return {
      "models": by_model,
      "calls": len(self.events),
      "cuda_event_seconds": sum(x["cuda_event_seconds"] for x in by_model.values()),
      "host_interval_seconds": sum(x["host_interval_seconds"] for x in by_model.values())
    }

  def remove(self):
    for restore in reversed(self.restore):
      restore()
    self.restore.clear()


def load_pipeline(args, diffusers, torch):
  """Load an explicit VAE dtype directly from checkpoint before the pipeline."""
  pipeline_class = getattr(diffusers, FAMILIES[args.family]["class"])
  dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
  loading = {"local_files_only": not args.allow_download}
  if args.revision:
    loading["revision"] = args.revision
  kwargs = {"torch_dtype": dtypes[args.dtype], **loading}
  if args.vae_dtype != "inherit":
    model_index = pipeline_class.load_config(args.model, **loading)
    entry = model_index.get("vae")
    if (not isinstance(entry, (tuple, list)) or len(entry) != 2 or entry[0] != "diffusers"
        or not isinstance(entry[1], str)):
      raise ValueError("--vae-dtype requires a standard Diffusers VAE entry in model_index.json")
    vae_class = getattr(diffusers, entry[1], None)
    if not callable(getattr(vae_class, "from_pretrained", None)):
      raise ValueError(f"Cannot load checkpoint VAE class {entry[1]!r} from Diffusers")
    # Preserve FP32 checkpoint values: a later cast cannot undo BF16 rounding.
    kwargs["vae"] = vae_class.from_pretrained(args.model,
                                              subfolder="vae",
                                              torch_dtype=dtypes[args.vae_dtype],
                                              **loading)
  pipe = pipeline_class.from_pretrained(args.model, **kwargs)
  if args.vae_dtype != "inherit" and pipe.vae.dtype != dtypes[args.vae_dtype]:
    raise RuntimeError(f"Pipeline changed the requested VAE dtype to {pipe.vae.dtype}")
  return pipe


def configure_offload(pipe, args, torch, device):
  if args.offload == "none":
    pipe.to(device)
    return "all pipeline modules on this rank's GPU"
  if args.offload == "model":
    pipe.enable_model_cpu_offload(gpu_id=device.index)
    return "Diffusers model CPU offload; each full Transformer must fit on one GPU"
  from accelerate import cpu_offload
  transformers = {
    id(getattr(pipe, name))
    for name in ("transformer", "transformer_2") if getattr(pipe, name, None) is not None
  }
  for name, module in pipe.components.items():
    if not isinstance(module, torch.nn.Module):
      continue
    if id(module) in transformers:
      module.enable_group_offload(onload_device=device,
                                  offload_device=torch.device("cpu"),
                                  offload_type="block_level",
                                  num_blocks_per_group=args.blocks_per_group,
                                  use_stream=False)
    else:
      cpu_offload(module, execution_device=device, offload_buffers=True)
  return "Transformer Diffusers block_level group CPU offload (use_stream=False); other modules Accelerate CPU offload"


def load_embeddings(args, torch):
  if args.embeddings is None:
    return {}
  data = torch.load(args.embeddings, map_location="cpu", weights_only=True)
  allowed = {
    "prompt_embeds", "negative_prompt_embeds", "prompt_embeds_mask", "negative_prompt_embeds_mask"
  }
  if not isinstance(data, dict) or "prompt_embeds" not in data or set(data) - allowed:
    raise ValueError(
      "--embeddings must be a dict containing prompt_embeds and only supported embedding/mask keys")
  if "negative_prompt_embeds" not in data:
    raise ValueError("This CFG benchmark requires negative_prompt_embeds in --embeddings")
  return data


def preencode_prompt(pipe, args, image, torch, device):
  """Use native encoder contracts before TP/offload; retain real image conditioning."""
  encoder = getattr(pipe, "text_encoder", None)
  if not isinstance(encoder, torch.nn.Module):
    raise ValueError("--preencode requires a real text_encoder in the loaded pipeline")
  started = time.perf_counter()
  encoder.to(device)
  try:
    with torch.inference_mode():
      if args.family in ("qwen", "qwen-edit"):
        shared = {
          "device": device,
          "max_sequence_length": args.max_sequence_length,
          "num_images_per_prompt": 1
        }
        if args.family == "qwen-edit":
          # Exactly the native Edit __call__ preprocessing before encode_prompt:
          # its VL reference-image resolution is independent of output H/W.
          module = importlib.import_module(type(pipe).__module__)
          width, height, _ = module.calculate_dimensions(1024 * 1024, image.width / image.height)
          shared["image"] = pipe.image_processor.resize(image, height, width)
        positive, positive_mask = pipe.encode_prompt(prompt=args.prompt, **shared)
        negative, negative_mask = pipe.encode_prompt(prompt=args.negative_prompt, **shared)
        outputs = {
          "prompt_embeds": positive,
          "prompt_embeds_mask": positive_mask,
          "negative_prompt_embeds": negative,
          "negative_prompt_embeds_mask": negative_mask
        }
      else:
        positive, negative = pipe.encode_prompt(prompt=args.prompt,
                                                negative_prompt=args.negative_prompt,
                                                do_classifier_free_guidance=True,
                                                num_videos_per_prompt=1,
                                                device=device,
                                                max_sequence_length=args.max_sequence_length)
        outputs = {"prompt_embeds": positive, "negative_prompt_embeds": negative}
      outputs = {
        key: value.detach().cpu().contiguous() if isinstance(value, torch.Tensor) else value
        for key, value in outputs.items()
      }
      torch.cuda.synchronize(device)
  finally:
    encoder.to("cpu")
  pipe.register_modules(text_encoder=None)
  del encoder
  torch.cuda.empty_cache()
  return outputs, {
    "seconds_excluded_from_timing": time.perf_counter() - started,
    "text_encoder_removed_before_parallelism": True,
    "edit_vl_image_encoded": args.family == "qwen-edit",
    "wan_image_encoder_and_vae_conditioning_still_in_pipeline": args.family == "wan-i2v",
    "outputs": {
      key: {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": tensor_digest(value, torch)
      } if isinstance(value, torch.Tensor) else None
      for key, value in outputs.items()
    }
  }


def call_arguments(pipe, args, torch, device, seed, image, embeddings):
  values = dict(prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                height=args.height,
                width=args.width,
                num_inference_steps=args.steps,
                generator=torch.Generator(device=device).manual_seed(seed),
                output_type="np",
                max_sequence_length=args.max_sequence_length)
  if args.family == "zimage":
    values.update(guidance_scale=args.guidance_scale,
                  cfg_normalization=False,
                  cfg_truncation=args.cfg_truncation)
  elif args.family in ("qwen", "qwen-edit"):
    values["true_cfg_scale"] = args.true_cfg_scale
  else:
    values.update(guidance_scale=args.guidance_scale, num_frames=args.frames)
    if args.guidance_scale_2 is not None:
      values["guidance_scale_2"] = args.guidance_scale_2
  if image is not None:
    values["image"] = image.copy()
  if embeddings:
    values["prompt"] = values["negative_prompt"] = None
    values.update({
      key: tensor.to(device) if isinstance(tensor, torch.Tensor) else tensor
      for key, tensor in embeddings.items()
    })
  signature = inspect.signature(pipe.__call__)
  unexpected = set(values) - set(signature.parameters)
  if unexpected and not any(x.kind == inspect.Parameter.VAR_KEYWORD
                            for x in signature.parameters.values()):
    raise ValueError(
      f"Pipeline does not support requested benchmark arguments: {sorted(unexpected)}")
  return values


def tensor_digest(tensor, torch):
  return hashlib.sha256(tensor.detach().contiguous().view(
    torch.uint8).cpu().numpy().tobytes()).hexdigest()


def tree_digest(value, torch):
  if isinstance(value, torch.Tensor):
    data = {
      "shape": list(value.shape),
      "dtype": str(value.dtype),
      "sha256": tensor_digest(value, torch)
    }
  elif isinstance(value, (tuple, list)):
    data = [tree_digest(item, torch) for item in value]
  elif isinstance(value, dict):
    data = {key: tree_digest(item, torch) for key, item in sorted(value.items())}
  else:
    data = value
  return data


def cache_statistics(pipe, cache_dit):
  contexts, seen = [], set()
  for model_name in ("transformer", "transformer_2"):
    model = getattr(pipe, model_name, None)
    manager = getattr(model, "_context_manager", None)
    if manager is None:
      continue
    for name in getattr(model, "_context_names", []):
      key = (id(manager), name)
      if key in seen:
        continue
      seen.add(key)
      context = manager.get_context(name)
      keys = ("executed_steps", "transformer_executed_steps", "cached_steps", "cfg_cached_steps",
              "accumulated_cached_steps", "cfg_accumulated_cached_steps")
      item = {key: getattr(context, key, None) for key in keys}
      item.update(model=model_name,
                  context_name=name,
                  enable_separate_cfg=context.cache_config.enable_separate_cfg)
      contexts.append(item)
  observed = any(item.get("cached_steps") or item.get("cfg_cached_steps") for item in contexts)
  return {
    "enabled":
    True,
    "stats_available":
    bool(contexts),
    "observed_cache_hit_this_inference":
    observed,
    "contexts":
    contexts,
    "note":
    "Deduplicated manager/context records; counts across rank contexts are not logical request steps"
  }


def compare_latent(latent, reference_dir, seed, case_fingerprint, args, torch):
  if reference_dir is None:
    return {"status": "not_requested"}
  candidates = [
    reference_dir / "cache_off" / f"seed_{seed}_latent.pt", reference_dir / f"seed_{seed}_latent.pt"
  ]
  path = next((p for p in candidates if p.is_file()), None)
  if path is None:
    return {"status": "reference_missing", "searched": [str(p) for p in candidates]}
  reference = torch.load(path, map_location="cpu", weights_only=True)
  if reference.get("case_fingerprint") != case_fingerprint:
    raise ValueError(
      "Reference case fingerprint differs (inputs, resolution, steps, dtype, offload or measurement scope)"
    )
  target = reference["latent"]
  if latent.shape != target.shape:
    raise ValueError(f"Reference latent shape {tuple(target.shape)} != {tuple(latent.shape)}")
  x, y = latent.float(), target.float()
  delta = x - y
  norm_y = y.norm()
  cosine_x = latent.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
  cosine_y = target.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
  cosine_norm_x, cosine_norm_y = cosine_x.norm(), cosine_y.norm()
  cosine = None
  if cosine_norm_x > 0 and cosine_norm_y > 0:
    cosine = ((cosine_x @ cosine_y) / (cosine_norm_x * cosine_norm_y)).clamp(-1, 1).item()
  close = torch.allclose(x, y, atol=args.atol, rtol=args.rtol)
  result = {
    "status": "compared",
    "reference": str(path),
    "allclose": close,
    "atol": args.atol,
    "rtol": args.rtol,
    "max_abs": delta.abs().max().item(),
    "rmse": delta.square().mean().sqrt().item(),
    "relative_l2": (delta.norm() / norm_y.clamp_min(1e-12)).item(),
    "cosine": cosine
  }
  if args.require_close and not close:
    raise AssertionError(f"Reference latent outside tolerances: {result}")
  return result


def save_pixels(pixels, prefix, args, np):
  from PIL import Image
  raw_path = prefix.with_name(prefix.name + "_pixels.npz")
  np.savez_compressed(raw_path, **{"frames" if args.family == "wan-i2v" else "pixels": pixels})

  def image(array, path):
    array = array if array.dtype == np.uint8 else (array *
                                                   255).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(array).save(path)

  if args.family != "wan-i2v":
    image(pixels[0], prefix.with_suffix(".png"))
    return {
      "image": str(prefix.with_suffix(".png")),
      "raw_pixels": str(raw_path),
      "raw_key": "pixels"
    }
  frames = pixels[0]
  image(frames[0], prefix.with_name(prefix.name + "_first.png"))
  image(frames[-1], prefix.with_name(prefix.name + "_last.png"))
  try:
    from diffusers.utils import export_to_video
    export_to_video(frames, str(prefix.with_suffix(".mp4")), fps=args.fps)
    return {
      "video": str(prefix.with_suffix(".mp4")),
      "fps": args.fps,
      "raw_pixels": str(raw_path),
      "raw_key": "frames"
    }
  except Exception as exc:
    return {
      "video_frames_fallback": str(raw_path),
      "mp4_error": f"{type(exc).__name__}: {exc}",
      "fps": args.fps,
      "raw_pixels": str(raw_path),
      "raw_key": "frames"
    }


def main(argv=None):
  args = parse_args(argv)
  cfg, tp, sp = MODES[args.mode]
  expected_world = cfg * tp * sp
  if args.dry_run:
    print(
      json.dumps(
        {
          "status": "dry_run",
          "expected_world_size": expected_world,
          "pipeline_class": FAMILIES[args.family]["class"],
          "case": case_data(args),
          "args": vars(args)
        },
        default=str,
        ensure_ascii=False,
        indent=2))
    return 0
  import gc
  import numpy as np
  import torch
  import torch.distributed as dist
  import cache_dit
  import diffusers
  rank = int(os.environ.get("RANK", "0"))
  local_rank = int(os.environ.get("LOCAL_RANK", "0"))
  actual_world = int(os.environ.get("WORLD_SIZE", "1"))
  if actual_world != expected_world:
    raise ValueError(f"Mode {args.mode} needs WORLD_SIZE={expected_world}; got {actual_world}")
  if not torch.cuda.is_available():
    raise RuntimeError("This full-weight benchmark requires CUDA; use --dry-run for CLI validation")
  torch.cuda.set_device(local_rank)
  device = torch.device("cuda", local_rank)
  if actual_world > 1:
    dist.init_process_group("nccl", timeout=timedelta(seconds=args.timeout_seconds))
  args.output_dir.mkdir(parents=True, exist_ok=True)
  report_path = args.output_dir / f"report_rank{rank}.json"
  case = case_data(args)
  case_fingerprint = fingerprint(case)
  existing_path = args.output_dir / "summary.json"
  if existing_path.is_file():
    previous = json.loads(existing_path.read_text())
    if previous.get("case_fingerprint") != case_fingerprint or previous.get(
        "args", {}).get("mode") != args.mode:
      raise ValueError(
        "Output directory belongs to a different prompt/input case or mode; choose another --output-dir"
      )
  report = {
    "status": "running",
    "family": args.family,
    "case_id": args.case_id or case_fingerprint[:12],
    "latent_scope": case["latent_scope"],
    "rank": rank,
    "local_rank": local_rank,
    "world_size": actual_world,
    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "args": vars(args),
    "case": case,
    "case_fingerprint": case_fingerprint,
    "cases": [],
    "versions": {
      package: importlib.metadata.version(package)
      for package in ("torch", "diffusers", "transformers", "accelerate")
    },
    "torch_cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(device),
    "cache_dit": {
      "path": cache_dit.__file__,
      "git": git_info(cache_dit.__file__)
    },
    "model": model_identity(args.model),
    "timing_scopes": {
      "pipeline":
      "CUDA-synchronized wall clock around decoded-output Pipeline call; includes image/VAE conditioning, denoise, output VAE, postprocess and configured CPU transfers; text/VL encoder included only without --embeddings/--preencode; excludes loading, embedding precompute/transfer, collective report aggregation, hashing, comparison and writes",
      "dit":
      "Sum of CUDA event intervals / host intervals around actual saved Transformer forwards; includes MP collectives and block offload within that callable, excludes CFG exchange/replay and may exclude outer offload hooks; event time is not kernel-only FLOP time",
      "precomputed_embeddings": bool(args.embeddings or args.preencode),
    }
  }

  def save():
    json_save(report_path, report)
    if rank == 0:
      json_save(args.output_dir / "summary.json", report)

  pipe = recorder = None
  report["keepalive_events"] = []
  save()
  try:
    from PIL import Image
    image = Image.open(args.image).convert("RGB") if args.image else None
    embeddings = load_embeddings(args, torch)
    cache_modes = ("off", "on") if args.cache == "both" else (args.cache, )
    for cache_mode in cache_modes:
      phase = {"cache": cache_mode, "status": "loading", "runs": []}
      report["cases"].append(phase)
      save()
      pipe = load_pipeline(args, diffusers, torch)
      pipe.set_progress_bar_config(disable=True)
      phase["pipeline_config"] = {
        "class": type(pipe).__name__,
        "expand_timesteps": getattr(pipe.config, "expand_timesteps", None),
        "boundary_ratio": getattr(pipe.config, "boundary_ratio", None)
      }
      model_index = Path(args.model) / "model_index.json"
      if args.family == "wan-i2v" and model_index.is_file():
        configured = json.loads(model_index.read_text()).get("expand_timesteps")
        if configured is not None and bool(configured) != bool(
            phase["pipeline_config"]["expand_timesteps"]):
          raise ValueError(
            "Explicit WanImageToVideoPipeline did not preserve checkpoint expand_timesteps")
      report["sources"] = source_inventory(pipe, cache_dit)
      for module in pipe.components.values():
        if isinstance(module, torch.nn.Module):
          module.eval()
      if args.preencode:
        phase["status"] = "preencoding"
        save()
        embeddings, phase["preencode"] = preencode_prompt(pipe, args, image, torch, device)
        if rank == 0:
          torch.save(embeddings,
                     args.output_dir / ("prompt_embeddings_cache_" + cache_mode + ".pt"))
      elif args.embeddings is not None:
        pipe.register_modules(text_encoder=None)
        phase["preencode"] = {
          "source": str(args.embeddings),
          "text_encoder_removed_before_parallelism": True
        }
      if args.vae_tiling:
        pipe.vae.enable_tiling()
      if args.vae_slicing:
        pipe.vae.enable_slicing()
      phase["status"] = "installing_acceleration"
      save()
      # Install TP on CPU parameters before moving the sharded result to GPU.
      # A full 40 GB Transformer cannot be moved to a 32 GB device first.
      parallel = cache_dit.ParallelismConfig(
        cfg_size=cfg, tp_size=tp if tp > 1 else None,
        ulysses_size=sp if sp > 1 else None) if actual_world > 1 else None
      cache_config = cache_dit.DBCacheConfig(
        Fn_compute_blocks=1,
        Bn_compute_blocks=0,
        max_warmup_steps=args.cache_warmup_steps,
        max_continuous_cached_steps=args.cache_max_continuous,
        residual_diff_threshold=args.cache_threshold,
        num_inference_steps=args.steps) if cache_mode == "on" else None
      if parallel is not None or cache_config is not None:
        cache_dit.enable_cache(pipe,
                               cache_config=cache_config,
                               parallelism_config=parallel,
                               attention_backend=args.attention_backend)
      else:
        cache_dit.set_attn_backend(pipe, args.attention_backend)
      phase["offload_policy"] = configure_offload(pipe, args, torch, device)
      phase["status"] = "benchmarking"
      phase["cache_config"] = dataclasses.asdict(cache_config) if cache_config is not None else None
      recorder = Recorder(pipe, torch)
      phase_dir = args.output_dir / ("cache_" + cache_mode)
      phase_dir.mkdir(parents=True, exist_ok=True)
      seen = set()
      schedule = [("warmup", args.seeds[0], i)
                  for i in range(args.warmup)] + [("measured", seed, repeat)
                                                  for repeat in range(args.repeat)
                                                  for seed in args.seeds]
      for kind, seed, repeat in schedule:
        values = call_arguments(pipe, args, torch, device, seed, image, embeddings)
        recorder.reset()
        if dist.is_initialized():
          dist.barrier()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before_allocated = torch.cuda.memory_allocated(device)
        before = time.perf_counter()
        with torch.inference_mode():
          result = pipe(**values)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - before
        if dist.is_initialized():
          dist.barrier()
        if recorder.last_latent is None or recorder.decode_input is None:
          raise RuntimeError(
            "Full decoded Pipeline call must expose scheduler and native VAE decode input")
        latent = recorder.decode_input.detach().cpu().contiguous()
        if not torch.isfinite(latent).all():
          raise RuntimeError("Generated latent contains non-finite values")
        pixels = np.ascontiguousarray(result.frames if args.family == "wan-i2v" else result.images)
        if not np.isfinite(pixels).all():
          raise RuntimeError("Decoded pixels contain non-finite values")
        local = {
          "rank":
          rank,
          "seconds":
          elapsed,
          "dit":
          recorder.stats(),
          "latent_scope":
          case["latent_scope"],
          "cache_stats":
          cache_statistics(pipe, cache_dit) if cache_mode == "on" else {
            "enabled": False,
            "observed_cache_hit_this_inference": False
          },
          "peak_allocated_gib":
          torch.cuda.max_memory_allocated(device) / 2 ** 30,
          "peak_reserved_gib":
          torch.cuda.max_memory_reserved(device) / 2 ** 30,
          "peak_increment_gib":
          (torch.cuda.max_memory_allocated(device) - before_allocated) / 2 ** 30,
          "host_lifetime_peak_rss_gib":
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2 ** 30,
          "latent_shape":
          list(latent.shape),
          "latent_dtype":
          str(latent.dtype),
          "latent_sha256":
          tensor_digest(latent, torch),
          "pixels_sha256":
          hashlib.sha256(pixels.tobytes()).hexdigest(),
          "pixels_shape":
          list(pixels.shape),
          "pixels_min":
          float(pixels.min()),
          "pixels_max":
          float(pixels.max())
        }
        run_identity = {
          "encoded_prompt_outputs": tree_digest(recorder.encoded_outputs, torch),
          "pipeline_config": phase["pipeline_config"],
          "latent_scope": case["latent_scope"]
        }
        run_fingerprint = fingerprint({"case": case, "runtime_inputs": run_identity})
        phase["case_fingerprint"] = run_fingerprint
        ranks = [None] * actual_world
        if dist.is_initialized():
          dist.all_gather_object(ranks, local)
        else:
          ranks = [local]
        run = {
          "phase": kind,
          "seed": seed,
          "repeat": repeat,
          "seconds_slowest_rank": max(r["seconds"] for r in ranks),
          "case_fingerprint": run_fingerprint,
          "runtime_inputs": run_identity,
          "latent_scope": case["latent_scope"],
          "keepalive_pause": [],
          "dit_seconds_slowest_rank": max(r["dit"]["cuda_event_seconds"] for r in ranks),
          "all_ranks_exact_latent": len({r["latent_sha256"]
                                         for r in ranks}) == 1,
          "ranks": ranks
        }
        if args.require_rank_consistency and not run["all_ranks_exact_latent"]:
          raise AssertionError("Ranks produced different final latent hashes")
        if rank == 0 and kind == "measured":
          run["reference_comparison"] = compare_latent(latent, args.reference_dir, seed,
                                                       run_fingerprint, args, torch)
          if args.require_close and run["reference_comparison"]["status"] != "compared":
            raise AssertionError("--require-close needs a matching reference latent")
          if args.save_every_run or seed not in seen:
            suffix = f"seed_{seed}" + (f"_repeat_{repeat}" if args.save_every_run else "")
            payload = {
              "latent": latent,
              "case_fingerprint": run_fingerprint,
              "seed": seed,
              "latent_scope": case["latent_scope"]
            }
            torch.save(payload, phase_dir / (suffix + "_latent.pt"))
            latent_npy = phase_dir / (suffix + "_latent.npy")
            np.save(latent_npy, latent.float().numpy())
            if seed not in seen and args.save_every_run:
              torch.save(payload, phase_dir / f"seed_{seed}_latent.pt")
            run["artifacts"] = save_pixels(pixels, phase_dir / suffix, args, np)
            run["artifacts"].update(latent_npy=str(latent_npy),
                                    latent_scope=case["latent_scope"],
                                    pixels_npz=run["artifacts"]["raw_pixels"],
                                    pixels_key=run["artifacts"]["raw_key"])
            seen.add(seed)
        phase["runs"].append(run)
        save()
        if rank == 0:
          print(json.dumps({
            "mode": args.mode,
            "cache": cache_mode,
            **run
          }, default=str),
                flush=True)
        del latent, pixels, result
      measured = [run for run in phase["runs"] if run["phase"] == "measured"]
      phase["mean_seconds_slowest_rank"] = statistics.mean(run["seconds_slowest_rank"]
                                                           for run in measured)
      phase["median_seconds_slowest_rank"] = statistics.median(run["seconds_slowest_rank"]
                                                               for run in measured)
      phase["mean_dit_seconds_slowest_rank"] = statistics.mean(run["dit_seconds_slowest_rank"]
                                                               for run in measured)
      phase["status"] = "completed"
      recorder.remove()
      recorder = None
      cache_dit.disable_cache(pipe)
      pipe = None
      gc.collect()
      torch.cuda.empty_cache()
      save()
    report["status"] = "completed"
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
  except BaseException as exc:
    report["status"] = "interrupted" if isinstance(exc,
                                                   (SystemExit, KeyboardInterrupt)) else "failed"
    report["error"] = f"{type(exc).__name__}: {exc}"
    report["traceback"] = traceback.format_exc()
    if report["cases"]:
      phase = report["cases"][-1]
      phase["failed_during"] = phase["status"]
      phase["status"] = "failed"
    save()
    raise
  finally:
    if recorder is not None:
      recorder.remove()
    if pipe is not None:
      try:
        cache_dit.disable_cache(pipe)
      except Exception as exc:
        report["cleanup_error"] = f"{type(exc).__name__}: {exc}"
    save()
    if dist.is_initialized():
      dist.destroy_process_group()
  return 0


if __name__ == "__main__":
  sys.exit(main())
