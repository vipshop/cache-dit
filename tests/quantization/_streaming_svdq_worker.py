"""Worker for streaming SVDQ conversion and direct-load parity on real GPUs.

Environment inputs:

- ``TEST_ROOT``: pipeline directory that is converted in place.
- ``RESULT_DIR``: directory receiving ``worker_result_rank<r>.json``.
- ``QUANT_TYPE``: SVDQ ``_dq`` quant type of the run.
- ``SMOOTH``: optional ``smooth_strategy`` (``identity``/``weight``/``weight_inv``).
- ``SHARD``: streaming output shard budget in bytes.
- ``TP``: TP degree baked into the checkpoint.
- ``LOAD``/``PARITY``: load the streamed checkpoint, and compare it with an online TP model.
- ``RESUME``: pass ``--resume`` to the converter.
- ``SKIP_CONVERT``: load an existing checkpoint without converting again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import traceback

import torch

# Fixed activation seed so every TP rank replays identical inputs and a rerun is comparable.
INPUT_SEED = 20240


def _write_result(result_dir: Path, rank: int, result: dict) -> None:
  result_dir.mkdir(parents=True, exist_ok=True)
  (result_dir / f"worker_result_rank{rank}.json").write_text(json.dumps(result, indent=2),
                                                             encoding="utf-8")


def _svdq_layer_types(module: torch.nn.Module) -> dict[str, str]:
  types = {}
  for name in getattr(module, "_svdq_quantized_layers", ()):
    target = module.get_submodule(name)
    inner = getattr(target, "linear", target)
    types[name] = type(inner).__name__
  return types


def _planner_allowlist() -> list[str]:
  """Return the production planner allowlist plus the toy planner these runs convert with."""

  import cache_dit.quantization.streaming.binding as binding_mod
  from tests.quantization._streaming_toy import StreamingToyTensorParallelismPlanner

  planner = StreamingToyTensorParallelismPlanner
  return list(
    binding_mod.STREAMING_TP_PLANNER_ALLOWLIST) + [f"{planner.__module__}:{planner.__qualname__}"]


def _online_model(root: Path, config, *, tp_size: int, device: torch.device):
  from cache_dit.distributed.config import ParallelismBackend, ParallelismConfig
  from cache_dit.distributed.config import force_native_tp_runtime
  from cache_dit.distributed.transformers.dispatch import _ensure_tp_planners_activated
  from cache_dit.distributed.transformers.register import TensorParallelismPlannerRegister
  from cache_dit.quantization.presharded import TpPlanCollector
  from cache_dit.quantization.serialization import _load_component_config
  from cache_dit.quantization.streaming.runner import _resolve_component_class
  from safetensors import safe_open
  import cache_dit

  model_index = json.loads((root / "model_index.json").read_text())
  library, class_name = model_index["transformer"]
  cls = _resolve_component_class(library, class_name)
  component_config = _load_component_config(cls, root / "transformer" / "config.json")
  model = cls.from_config(component_config).to(torch.bfloat16)
  weight_files = sorted((root / "transformer").glob("*.safetensors"))
  state = {}
  for path in weight_files:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
      for key in handle.keys():
        state[key] = handle.get_tensor(key)
  missing, unexpected = model.load_state_dict(state, strict=False)
  if missing or unexpected:
    raise RuntimeError(f"online model load mismatch: {missing} {unexpected}")
  model = model.to(device).eval()
  if tp_size > 1:
    _ensure_tp_planners_activated()
    planner = TensorParallelismPlannerRegister.get_planner(model)()
    parallelism_config = ParallelismConfig(tp_size=tp_size, backend=ParallelismBackend.AUTO)
    with force_native_tp_runtime():
      collector = TpPlanCollector(model)
      with collector:
        model = planner.apply(transformer=model, parallelism_config=parallelism_config)
      collector.plan(model, tp_size)
  return cache_dit.quantize(model, config)


def main() -> None:
  import torch.distributed as dist

  rank = int(os.environ.get("RANK", "0"))
  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
  result: dict = {"rank": rank, "world_size": world_size}
  test_root = Path(os.environ["TEST_ROOT"])
  result_dir = Path(os.environ["RESULT_DIR"])
  quant_type = os.environ["QUANT_TYPE"]
  smooth = os.environ.get("SMOOTH", "")
  try:
    from cache_dit.quantization import converter

    if os.environ.get("SKIP_CONVERT") != "1":
      argv = [
        str(test_root),
        "--save-dir",
        str(test_root),
        "--quantize-config",
        f"{quant_type},backend=cache_dit,regional_quantize=false",
        "--streaming",
        "--streaming-output-shard-size",
        os.environ.get("SHARD", "4096"),
        "--device",
        str(device),
      ]
      if smooth:
        argv.extend(["--svdq-config", f"smooth_strategy={smooth}"])
      if world_size > 1:
        argv.extend(["--parallel-config", f"tp={world_size}"])
      if os.environ.get("RESUME") == "1":
        argv.append("--resume")
      converter.entrypoint(argv, planner_allowlist=_planner_allowlist())
    result["ok"] = True
    if os.environ.get("LOAD") != "1" and os.environ.get("PARITY") != "1":
      return
    from cache_dit.quantization.serialization import (
      _restore_config,
      component_checkpoint_dir,
      load_quantized_pipeline_components,
    )

    component_dir = component_checkpoint_dir(test_root, "transformer",
                                             world_size if world_size > 1 else 1,
                                             rank if world_size > 1 else 0)
    manifest = json.loads((component_dir / "component_manifest.json").read_text())
    result["manifest"] = {
      "serialization": manifest["serialization"],
      "svdq_layers": len(manifest["svdq"]["layers"]),
      "colwise_spans_sha256": manifest["svdq"]["colwise_spans_sha256"],
      "digests": sorted(manifest["streaming"]["digests"]),
    }
    loaded = load_quantized_pipeline_components(test_root, tp_size=max(world_size, 1),
                                                tp_rank=rank)["transformer"]
    plan = manifest.get("tp_plan")
    if world_size > 1 and plan is not None:
      from torch.distributed.device_mesh import init_device_mesh

      from cache_dit.quantization.presharded import apply_tp_plan

      apply_tp_plan(loaded, plan, init_device_mesh("cuda", (world_size, )))
    loaded = loaded.to(device).eval()
    result["loaded_layers"] = len(getattr(loaded, "_svdq_quantized_layers", ()))
    result["loaded_types"] = _svdq_layer_types(loaded)
    if os.environ.get("PARITY") != "1":
      return
    config = _restore_config(manifest["quantize_config"])
    online = _online_model(test_root, config, tp_size=world_size, device=device)
    online_state = online.state_dict()
    stream_state = loaded.state_dict()
    keys_match = set(online_state) == set(stream_state)
    mismatches = []
    compared = 0
    if keys_match:
      for key in sorted(online_state):
        left, right = online_state[key], stream_state[key]
        if left.shape != right.shape or left.dtype != right.dtype:
          mismatches.append(f"{key}: {tuple(left.shape)}/{left.dtype} vs "
                            f"{tuple(right.shape)}/{right.dtype}")
          continue
        compared += 1
        if left.numel() and not torch.equal(left, right):
          mismatches.append(f"{key}: values differ")
    online_types = _svdq_layer_types(online)
    stream_types = _svdq_layer_types(loaded)
    dim = int(getattr(loaded, "proj_in").in_features) if hasattr(loaded, "proj_in") else 64
    # Every rank replays the same replicated activations a real TP group sees, and a fixed seed
    # keeps a rerun comparable.
    generator = torch.Generator(device=device)
    generator.manual_seed(INPUT_SEED)
    inputs = torch.randn(2, 5, dim, dtype=torch.bfloat16, device=device, generator=generator) * 0.25
    with torch.no_grad():
      stream_out = loaded(inputs)
      online_out = online(inputs)
    # Record the parity report before any tolerance check can raise, so a forward mismatch is still
    # reported next to the state-dict comparison that explains it.
    result["parity"] = {
      "keys_match": keys_match,
      "keys": len(online_state),
      "compared": compared,
      "mismatches": mismatches[:8],
      "mismatch_count": len(mismatches),
      "types_match": online_types == stream_types,
      "online_types": online_types,
      "stream_types": stream_types,
      "max_abs_diff": float((stream_out.float() - online_out.float()).abs().max()),
      "finite": bool(torch.isfinite(stream_out).all()),
    }
    torch.testing.assert_close(stream_out, online_out, rtol=1e-2, atol=1e-2)
  except Exception as exc:  # noqa: BLE001 - the worker reports failures to the test
    result["ok"] = False
    result["error_type"] = type(exc).__name__
    result["error"] = str(exc)
    result["traceback"] = traceback.format_exc()
    _write_result(result_dir, rank, result)
    raise
  finally:
    _write_result(result_dir, rank, result)
    if dist.is_available() and dist.is_initialized():
      dist.destroy_process_group()


if __name__ == "__main__":
  main()
