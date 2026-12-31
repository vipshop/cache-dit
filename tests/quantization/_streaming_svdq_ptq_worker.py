"""Worker for streaming SVDQ post-training conversion from a calibration-span sidecar.

Environment inputs:

- ``TEST_ROOT``: pipeline directory that is converted in place.
- ``RESULT_DIR``: directory receiving ``worker_result_rank<r>.json``.
- ``SIDECAR_DIR``: calibration-span sidecar shared by every rank.
- ``QUANT_TYPE``: SVDQ post-training (non-``_dq``) quant type of the run.
- ``PRODUCE``: build the sidecar from a float model before converting.
- ``SHARD``: streaming output shard budget in bytes.
- ``TP``: TP degree baked into the checkpoint.
- ``SKIP_CONVERT``: load an existing checkpoint without converting again.
- ``RESUME``: pass ``--resume`` to the converter.
- ``CALIBRATION_INPUT_SEED``: optional calibration batch seed override (defaults to ``INPUT_SEED``).
- ``VERIFY``: when ``1`` (default), load the checkpoint and compare against online PTQ from the
  same ``SIDECAR_DIR``; set ``0`` when only producing a sidecar.
- ``SAVE_STATE``: when ``1``, also write the loaded ``state_dict()`` tensors to
  ``RESULT_DIR/loaded_state_rank<r>.safetensors`` for cross-run comparison.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import traceback

import torch

# Fixed calibration and replay seed so every rank replays identical inputs and a rerun is
# comparable.
INPUT_SEED = 20241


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


def _float_model(root: Path, *, tp_size: int, device: torch.device):
  """Rebuild the float toy transformer, sharded to ``tp_size`` native TP ranks."""

  from cache_dit.distributed.config import ParallelismBackend, ParallelismConfig
  from cache_dit.distributed.config import force_native_tp_runtime
  from cache_dit.distributed.transformers.dispatch import _ensure_tp_planners_activated
  from cache_dit.distributed.transformers.register import TensorParallelismPlannerRegister
  from cache_dit.quantization.presharded import TpPlanCollector
  from cache_dit.quantization.serialization import _load_component_config
  from cache_dit.quantization.streaming.runner import _resolve_component_class
  from safetensors import safe_open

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
    raise RuntimeError(f"float model load mismatch: {missing} {unexpected}")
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
  return model


def _input_seed_from_env(env: Mapping[str, str]) -> int:
  """Return the calibration seed from ``env`` (``CALIBRATION_INPUT_SEED`` or ``INPUT_SEED``)."""

  raw = env.get("CALIBRATION_INPUT_SEED")
  if raw is None or str(raw).strip() == "":
    return INPUT_SEED
  return int(raw)


def _converter_argv(
  test_root: Path,
  sidecar_dir: Path,
  quant_type: str,
  device: torch.device | str,
  world_size: int,
  *,
  resume: bool,
  shard: str,
) -> list[str]:
  """Build the converter argv for one worker rank (pure, unit-testable without CUDA)."""

  argv = [
    str(test_root),
    "--save-dir",
    str(test_root),
    "--quantize-config",
    f"{quant_type},backend=cache_dit,regional_quantize=false",
    "--svdq-config",
    f"calibration_spans_path={sidecar_dir}",
    "--streaming",
    "--streaming-output-shard-size",
    str(shard),
    "--device",
    str(device),
  ]
  if int(world_size) > 1:
    argv.extend(["--parallel-config", f"tp={int(world_size)}"])
  if resume:
    argv.append("--resume")
  return argv


def _online_svdq_kwargs(sidecar_dir: Path) -> dict[str, str]:
  """Return the sidecar kwargs for the online PTQ reference (same sidecar as streaming)."""

  return {"calibration_spans_path": str(sidecar_dir)}


def _calibration_batch(device: torch.device, seed: int | None = None):
  generator = torch.Generator(device=device)
  generator.manual_seed(INPUT_SEED if seed is None else int(seed))
  return torch.randn(2, 5, 64, dtype=torch.bfloat16, device=device, generator=generator) * 0.25


def _produce_sidecar(root: Path, sidecar_dir: Path, *, tp_size: int, device: torch.device) -> dict:
  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.svdquant.calibration_spans import build_svdq_calibration_spans

  quant_type = os.environ["QUANT_TYPE"]
  float_model = _float_model(root, tp_size=tp_size, device=device)
  seed = _input_seed_from_env(os.environ)

  def calibrate(model=None, module=None, **kwargs):
    target = model if model is not None else (module if module is not None else float_model)
    with torch.no_grad():
      target(_calibration_batch(device, seed=seed))

  producer_config = QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=calibrate,
    serialize_to=str(sidecar_dir.parent / f"producer-scratch-{sidecar_dir.name}"),
    regional_quantize=False,
    exclude_layers=[],
  )
  return build_svdq_calibration_spans(float_model,
                                      producer_config,
                                      calibrate,
                                      str(sidecar_dir),
                                      source_fingerprint=f"toy-{quant_type}-tp{tp_size}")


def main() -> None:
  import torch.distributed as dist

  rank = int(os.environ.get("RANK", "0"))
  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  local_rank = int(os.environ.get("LOCAL_RANK", "0"))
  torch.cuda.set_device(local_rank)
  device = torch.device("cuda", local_rank)
  result: dict = {"rank": rank, "world_size": world_size}
  test_root = Path(os.environ["TEST_ROOT"])
  result_dir = Path(os.environ["RESULT_DIR"])
  sidecar_dir = Path(os.environ["SIDECAR_DIR"])
  quant_type = os.environ["QUANT_TYPE"]
  try:
    from cache_dit.quantization import converter

    if os.environ.get("PRODUCE") == "1":
      summary = _produce_sidecar(test_root, sidecar_dir, tp_size=world_size, device=device)
      result["sidecar_digest"] = summary["sidecar_digest"]
      result["sidecar_layers"] = summary["layer_count"]
    else:
      from cache_dit.quantization.svdquant.calibration_spans import calibration_spans_sha256

      result["sidecar_digest"] = calibration_spans_sha256(str(sidecar_dir))
    if os.environ.get("SKIP_CONVERT") != "1":
      argv = _converter_argv(
        test_root,
        sidecar_dir,
        quant_type,
        device,
        world_size,
        resume=os.environ.get("RESUME") == "1",
        shard=os.environ.get("SHARD", "4096"),
      )
      converter.entrypoint(argv, planner_allowlist=_planner_allowlist())
    result["ok"] = True
    if os.environ.get("VERIFY", "1") != "1":
      return
    from cache_dit.quantization.serialization import (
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
      "sidecar_sha256": manifest["svdq"]["sidecar_sha256"],
      "colwise_spans_sha256": manifest["svdq"]["colwise_spans_sha256"],
      "digests": sorted(manifest["streaming"]["digests"]),
      "resolved_svdq_kwargs": sorted(manifest["svdq"]["resolved_svdq_kwargs"]),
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

    import cache_dit
    from cache_dit.quantization import QuantizeConfig

    reference_config = QuantizeConfig(
      backend="cache_dit",
      quant_type=quant_type,
      regional_quantize=False,
      exclude_layers=[],
      svdq_kwargs=_online_svdq_kwargs(sidecar_dir),
    )
    online_model = _float_model(test_root, tp_size=world_size, device=device)
    online = cache_dit.quantize(online_model, reference_config)
    online_state = online.state_dict()
    stream_state = loaded.state_dict()
    if os.environ.get("SAVE_STATE") == "1":
      from safetensors.torch import save_file

      result_dir.mkdir(parents=True, exist_ok=True)
      save_file({
        key: value.detach().to("cpu").contiguous()
        for key, value in stream_state.items()
      }, str(result_dir / f"loaded_state_rank{rank}.safetensors"))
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
    generator = torch.Generator(device=device)
    generator.manual_seed(INPUT_SEED)
    inputs = torch.randn(2, 5, dim, dtype=torch.bfloat16, device=device, generator=generator) * 0.25
    with torch.no_grad():
      stream_out = loaded(inputs)
      online_out = online(inputs)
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
