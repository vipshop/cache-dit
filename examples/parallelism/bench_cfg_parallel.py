"""Reproducible full-pipeline Z-Image CFG benchmark; model loading is excluded.

Run once with one process and once with torchrun --nproc-per-node=2, adding
--parallel-config 'cfg=2'. Add tp=2 or ulysses=2 to test orthogonal
CFG/model-parallel groups; WORLD_SIZE must equal their product. Repeat with
--cache to measure the combined path.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np
import torch
import torch.distributed as dist

import cache_dit
from diffusers import ZImagePipeline


def _cache_stats_payload(stats):
  """Export counters only; runtime stats can hold live process groups and meshes."""
  fields = ("cached_steps", "residual_diffs", "cfg_cached_steps", "cfg_residual_diffs",
            "accumulated_cached_steps", "cfg_accumulated_cached_steps",
            "accumulated_executed_steps", "accumulated_transformer_executed_steps")
  return {name: getattr(stats, name) for name in fields}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--parallel-config",
                      default=None,
                      help="Degrees as a comma-separated key=value list, e.g. 'cfg=2,tp=2'.")
  parser.add_argument("--cache", action="store_true")
  parser.add_argument("--height", type=int, default=1024)
  parser.add_argument("--width", type=int, default=1024)
  parser.add_argument("--steps", type=int, default=28)
  parser.add_argument("--warmup", type=int, default=1)
  parser.add_argument("--repeat", type=int, default=3)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--cfg-truncation", type=float, default=1.0)
  parser.add_argument("--guidance-scale", type=float, default=4.0)
  parser.add_argument(
    "--prompt",
    default=(
      "A cinematic photograph of an autonomous electric vehicle driving on a quiet road beside "
      "a lake at sunrise, mountains in the background, soft golden light, realistic reflections, "
      "sharp details."))
  args = parser.parse_args()
  rank = int(os.environ.get("RANK", "0"))
  local_rank = int(os.environ.get("LOCAL_RANK", "0"))
  torch.cuda.set_device(local_rank)
  from cache_dit.config_specs import parse_param_pairs, resolve_parallel_params

  raw = parse_param_pairs(args.parallel_config, "--parallel-config",
                          "'cfg=2,tp=2'") if args.parallel_config else None
  _, _, fields = resolve_parallel_params(raw)
  unsupported = sorted(set(fields) - {"cfg", "tp", "ulysses", "ring"})
  if unsupported:
    raise ValueError(
      f"--parallel-config keys {unsupported} are not supported by this benchmark script; "
      "only the cfg/tp/ulysses/ring degrees are accepted.")
  cfg_size = int(fields.get("cfg", 1))
  tp_size = int(fields.get("tp", 1))
  ulysses_size = int(fields.get("ulysses", 1))
  ring_size = int(fields.get("ring", 1))
  world_size = cfg_size * tp_size * ulysses_size * ring_size
  if int(os.environ.get("WORLD_SIZE", "1")) != world_size:
    raise ValueError(f"Launch exactly {world_size} processes for the requested parallel degrees.")
  if world_size > 1:
    dist.init_process_group("nccl")
  args.output_dir.mkdir(parents=True, exist_ok=True)
  result_file = args.output_dir / f"rank{rank}.json"
  report = {
    "status":
    "running",
    "rank":
    rank,
    "args": {
      k: str(v) if isinstance(v, Path) else v
      for k, v in vars(args).items()
    },
    "versions": {
      k: importlib.metadata.version(k)
      for k in ("torch", "diffusers", "transformers")
    },
    "cache_dit_module":
    cache_dit.__file__,
    "gpu":
    torch.cuda.get_device_name(local_rank),
    "runs": [],
    "cfg_source_sha256":
    hashlib.sha256((Path(cache_dit.__file__).parent / "distributed" /
                    "cfg_parallel.py").read_bytes()).hexdigest(),
    "timing_scope":
    "CUDA-synchronized pipeline call; excludes load, output writes and validation",
  }

  def save_report():
    result_file.write_text(json.dumps(report, indent=2, default=str) + "\n")

  pipe = None
  save_report()
  try:
    pipe = ZImagePipeline.from_pretrained(args.model,
                                          torch_dtype=torch.bfloat16,
                                          local_files_only=True).to(f"cuda:{local_rank}")
    pipe.set_progress_bar_config(disable=True)
    config = None
    if args.cache:
      config = cache_dit.DBCacheConfig(
        Fn_compute_blocks=1,
        Bn_compute_blocks=0,
        max_warmup_steps=4,
        max_continuous_cached_steps=3,
        residual_diff_threshold=0.24,
        num_inference_steps=args.steps,
      )
    parallel = cache_dit.ParallelismConfig(
      cfg_size=cfg_size,
      tp_size=tp_size if tp_size > 1 else None,
      ulysses_size=ulysses_size if ulysses_size > 1 else None,
      ring_size=ring_size if ring_size > 1 else None,
    ) if world_size > 1 else None
    if config is not None or parallel is not None:
      cache_dit.enable_cache(pipe,
                             cache_config=config,
                             parallelism_config=parallel,
                             attention_backend="native")
    else:
      cache_dit.set_attn_backend(pipe, "native")
    for index in range(args.warmup + args.repeat):
      if dist.is_initialized():
        dist.barrier()
      torch.cuda.synchronize()
      torch.cuda.reset_peak_memory_stats()
      started = time.perf_counter()
      with torch.inference_mode():
        images = pipe(
          prompt=args.prompt,
          negative_prompt="",
          height=args.height,
          width=args.width,
          num_inference_steps=args.steps,
          guidance_scale=args.guidance_scale,
          cfg_normalization=False,
          cfg_truncation=args.cfg_truncation,
          generator=torch.Generator(device=f"cuda:{local_rank}").manual_seed(args.seed),
          output_type="np",
        ).images
      torch.cuda.synchronize()
      elapsed = time.perf_counter() - started
      pixels = np.ascontiguousarray(images)
      output_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
      if dist.is_initialized():
        hashes = [None] * dist.get_world_size()
        dist.all_gather_object(hashes, output_hash)
        if len(set(hashes)) != 1:
          raise AssertionError("CFG ranks produced different decoded outputs")
      run = {
        "phase": "warmup" if index < args.warmup else "measured",
        "seconds": elapsed,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
        "float_image_sha256": output_hash,
      }
      if args.cache:
        run["cache_stats"] = [
          _cache_stats_payload(stats)
          for stats in cache_dit.summary(pipe, details=True, logging=False)
        ]
      report["runs"].append(run)
      if rank == 0:
        np.save(args.output_dir / f"image_{index:02d}.npy", pixels)
        from PIL import Image

        Image.fromarray((pixels[0] * 255).round().clip(0, 255).astype(np.uint8)).save(
          args.output_dir / f"image_{index:02d}.png")
        print(json.dumps(run, default=str), flush=True)
      save_report()
    measured = [r["seconds"] for r in report["runs"] if r["phase"] == "measured"]
    report["mean_seconds"] = statistics.mean(measured)
    report["status"] = "completed"
  except Exception as exc:
    report["status"] = "failed"
    report["error"] = f"{type(exc).__name__}: {exc}"
    raise
  finally:
    save_report()
    if pipe is not None:
      cache_dit.disable_cache(pipe)
    if dist.is_initialized():
      dist.destroy_process_group()


if __name__ == "__main__":
  main()
