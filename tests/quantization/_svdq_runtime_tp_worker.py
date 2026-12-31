"""Distributed worker for the SVDQ full-family runtime TP matrix.

The worker reads one JSON spec per invocation, runs every case in order inside a single process
group, and writes one JSON result line per case so the pytest driver can assert per-rank metrics
without re-launching the process group for every family.
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_RESULT_PREFIX = "CACHE_DIT_SVDQ_TP_RESULT "


def _load_spec() -> dict:
  spec_path = os.environ["CACHE_DIT_SVDQ_TP_SPEC"]
  with open(spec_path, "r", encoding="utf-8") as handle:
    return json.load(handle)


def _write_result(rank: int, out_dir: str, payload: dict) -> None:
  path = Path(out_dir) / f"rank{rank}.jsonl"
  with open(path, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(payload, sort_keys=True) + "\n")


class _Chain(nn.Module):
  """Plain float chain of linear layers with ReLU between them."""

  def __init__(self, layers: list[dict], device: torch.device, dtype: torch.dtype) -> None:
    super().__init__()
    self.layer_specs = layers
    for layer in layers:
      setattr(self, layer["name"],
              nn.Linear(layer["in"], layer["out"], bias=layer["bias"], device=device, dtype=dtype))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    for index, layer in enumerate(self.layer_specs):
      x = getattr(self, layer["name"])(x)
      if index < len(self.layer_specs) - 1:
        x = torch.relu(x)
    return x


def _build_float(spec: dict, device: torch.device, dtype: torch.dtype) -> nn.Module:
  """Build the unsharded float module for one case."""

  layers = spec["layers"]
  if spec.get("root") and len(layers) == 1:
    # Seed before root construction so the initial root weights are identical on every TP rank.
    torch.manual_seed(spec.get("seed", 1234))
    layer = layers[0]
    return nn.Linear(layer["in"], layer["out"], bias=layer["bias"], device=device,
                     dtype=dtype).eval()
  torch.manual_seed(spec.get("seed", 1234))
  model = _Chain(layers, device, dtype).eval()
  with torch.no_grad():
    for name, param in model.named_parameters():
      if name.endswith("bias"):
        param.uniform_(-0.2, 0.2)
      else:
        # Rank-distinct column magnitudes make per-rank weight spans differ, which is what the
        # shared colwise MAX-reduction invariant has to repair.
        param.uniform_(-1.0, 1.0)
  return model


def _snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
  return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _reference_module(spec: dict, snapshot: dict[str, torch.Tensor], device: torch.device,
                      dtype: torch.dtype) -> nn.Module:
  model = _build_float({**spec, "seed": spec.get("seed", 1234)}, device, dtype)
  model.load_state_dict(snapshot)
  return model.eval()


def _model_forward(module: nn.Module, spec: dict, x: torch.Tensor) -> torch.Tensor:
  if spec.get("root") and len(spec["layers"]) == 1:
    return module(x)
  return module(x)


def _inner_linear(module: nn.Module, name: str) -> nn.Module:
  from cache_dit.distributed.tensor_parallel.layers import TensorParallelLinear

  target = module if name == "" else module.get_submodule(name)
  return target.linear if isinstance(target, TensorParallelLinear) else target


def _layer_plan_key(spec: dict, layer: dict) -> str:
  """Return the TP plan key of one case layer; a bare root linear uses the empty path."""

  if spec.get("root") and len(spec["layers"]) == 1:
    return ""
  return layer["name"]


def _apply_native_tp(module: nn.Module, spec: dict, group) -> nn.Module:
  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    LinearShardSpec,
    TPPlan,
    TPWeightPlan,
    apply_tensor_parallel_plan,
  )
  linear_specs = {}
  activation_layouts = {}
  modes = {"col": "colwise", "row": "rowwise", "rep": "replicate"}
  for index, layer in enumerate(spec["layers"]):
    mode = modes[layer["shard"]]
    key = _layer_plan_key(spec, layer)
    linear_specs[key] = LinearShardSpec(mode=mode)
    if index == 0:
      input_layout = "replicate"
    else:
      input_layout = ("shard_last" if spec["layers"][index - 1]["shard"] == "col" else "replicate")
    output_layout = "shard_last" if mode == "colwise" else "replicate"
    if layer.get("output_replicate") and mode == "colwise":
      output_layout = "replicate"
    activation_layouts[key] = ActivationLayout(input_layout, output_layout)
  plan = TPPlan(TPWeightPlan(linear_specs=linear_specs), activation_layouts=activation_layouts)
  apply_tensor_parallel_plan(module, plan, group)
  return module


def _apply_legacy_tp(module: nn.Module, spec: dict, mesh) -> nn.Module:
  from torch.distributed.tensor import Replicate
  from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

  from cache_dit.distributed.tensor_parallel import parallelize_module
  from cache_dit.distributed.tensor_parallel.sharding import use_legacy_dtensor_tp

  plan = {}
  style_flags = {}
  for index, layer in enumerate(spec["layers"]):
    previous_shard = spec["layers"][index - 1]["shard"] if index > 0 else None
    key = _layer_plan_key(spec, layer)
    if layer["shard"] == "col":
      if layer.get("output_replicate"):
        plan[key] = ColwiseParallel(output_layouts=Replicate())
        style_flags[key] = (index == 0, True)
      else:
        plan[key] = ColwiseParallel()
        style_flags[key] = (index == 0, False)
    elif layer["shard"] == "row":
      if previous_shard == "col":
        # A chained rowwise layer expects the Shard(-1) activation produced by the colwise
        # layer; a standalone rowwise layer expects a replicated input that it slices itself.
        plan[key] = RowwiseParallel()
      else:
        plan[key] = RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())
      style_flags[key] = (previous_shard != "col", False)
  if plan:
    with use_legacy_dtensor_tp():
      parallelize_module(module, mesh, plan)
    module._tp_layer_style_flags = style_flags
  return module


def _quantize(module: nn.Module, case: dict, save_dir: str | None, baked: bool) -> nn.Module:
  import cache_dit
  from cache_dit import QuantizeConfig

  quant_type = case.get("quant_type") or (f"svdq_{case['family']}_r{case['rank']}" +
                                          ("_dq" if case["mode"] == "dq" else ""))
  svdq_kwargs = {"quantize_device": "cuda", "smooth_strategy": case["smooth"]}
  svdq_kwargs.update(case.get("svdq_kwargs") or {})
  config_kwargs = {"quant_type": quant_type, "regional_quantize": False, "svdq_kwargs": svdq_kwargs}
  if case.get("exclude_layers"):
    config_kwargs["exclude_layers"] = list(case["exclude_layers"])
  if case.get("filter_keep") is not None:
    keep = set(case["filter_keep"])

    def filter_fn(module: nn.Module, name: str, _keep=keep) -> bool:
      return name in _keep

    config_kwargs["filter_fn"] = filter_fn
  if save_dir is not None:
    config_kwargs["serialize_to"] = save_dir
  if case["mode"] == "ptq":
    in_features = case["layers"][0]["in"]
    cal_seed = int(case.get("calibration_seed", 17))

    def calibrate_fn(*, model=None, sample=None, **kwargs) -> None:
      device = next(model.parameters()).device
      generator = torch.Generator(device=device).manual_seed(cal_seed)
      x = torch.randn(2, 8, in_features, generator=generator, device=device, dtype=torch.bfloat16)
      with torch.no_grad():
        model(x)

    config_kwargs["calibrate_fn"] = calibrate_fn
  config = QuantizeConfig(**config_kwargs)
  if baked:
    config._tp_baked_local_shards = True
  return cache_dit.quantize(module, config)


def _state_specs(module: nn.Module) -> dict[str, list]:
  specs = {}
  for key, value in module.state_dict().items():
    specs[key] = [list(value.shape), str(value.dtype)]
  return specs


def _metrics(candidate: torch.Tensor, reference: torch.Tensor) -> dict:
  diff = candidate.float() - reference.float()
  rel_l2 = (diff.norm() / reference.float().norm().clamp_min(1e-12)).item()
  cosine = F.cosine_similarity(candidate.float().reshape(1, -1),
                               reference.float().reshape(1, -1)).item()
  return {"rel_l2": rel_l2, "cosine": cosine, "max_abs": diff.abs().max().item()}


def _run_case(case: dict, rank: int, world: int, mesh, group, out_dir: str) -> dict:
  from cache_dit.quantization.svdquant.ptq import load_svdq

  device = torch.device(f"cuda:{rank}")
  dtype = torch.bfloat16
  impl = case["impl"]
  result: dict = {"name": case["name"], "rank": rank, "impl": impl}
  float_model = _build_float(case, device, dtype)
  snapshot = _snapshot(float_model)
  reference = _reference_module(case, snapshot, device, dtype)

  torch.manual_seed(case.get("input_seed", 99))
  x = torch.randn(2, 8, case["layers"][0]["in"], device=device, dtype=torch.bfloat16)
  with torch.no_grad():
    reference_out = reference(x)

  if impl == "native":
    model = _apply_native_tp(float_model, case, group)
  elif impl == "legacy":
    model = _apply_legacy_tp(float_model, case, mesh)
  else:
    model = float_model

  local_spans: dict[str, torch.Tensor] = {}
  for layer in case["layers"]:
    if layer["shard"] == "col" and not case.get("root"):
      inner = _inner_linear(model, layer["name"])
      weight = inner.weight.detach()
      if hasattr(weight, "to_local"):
        weight = weight.to_local()
      local_spans[layer["name"]] = weight.float().abs().amax(dim=0).cpu()

  save_dir = None
  if case.get("save") or case.get("baked"):
    base = Path(case["save_dir"])
    if case.get("baked"):
      save_dir = str(base / f"rank{rank}")
    else:
      save_dir = str(base)
    Path(save_dir).mkdir(parents=True, exist_ok=True)

  quantized = _quantize(model, case, save_dir, bool(case.get("baked")))

  # Layers excluded by exclude_layers (or filtered out by filter_fn) must stay unquantized.
  for excluded in case.get("exclude_layers") or ():
    inner = _inner_linear(quantized, excluded)
    assert isinstance(inner, nn.Linear), f"excluded layer {excluded!r} was quantized"
  keep = set(case["filter_keep"]) if case.get("filter_keep") is not None else None
  for layer in case["layers"]:
    if keep is None or layer["name"] in keep:
      continue
    inner = _inner_linear(quantized, layer["name"])
    assert isinstance(inner, nn.Linear), f"filtered layer {layer['name']!r} was quantized"

  with torch.no_grad():
    out = _model_forward(quantized, case, x)
  result["finite"] = bool(torch.isfinite(out).all().item())

  last_layer = case["layers"][-1]
  local_col_shard = (impl != "plain" and len(case["layers"]) == 1 and last_layer["shard"] == "col"
                     and not last_layer.get("output_replicate"))
  if local_col_shard:
    # Single colwise layer without output replication: compare the local shard against the
    # matching reference slice.
    from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds

    full_out = last_layer["out"]
    start, length = local_chunk_bounds(full_out, world, rank)
    result["metrics"] = _metrics(out, reference_out[..., start:start + length])
  else:
    result["metrics"] = _metrics(out, reference_out)

  # Colwise smooth factor and cross-rank span evidence.
  smooth_info = {}
  for layer in case["layers"]:
    if layer["shard"] == "col":
      inner = _inner_linear(quantized, _layer_plan_key(case, layer))
      smooth = getattr(inner, "smooth_factor", None)
      if smooth is None:
        continue
      local_smooth = smooth.detach().float().clone()
      entry = {"has_smooth": True}
      if impl != "plain" and world > 1 and torch.distributed.is_initialized():
        gathered_smooth = [torch.empty_like(local_smooth) for _ in range(world)]
        torch.distributed.all_gather(gathered_smooth, local_smooth)
        entry["smooth_equal"] = all(torch.equal(g, gathered_smooth[0]) for g in gathered_smooth)
        smooth_orig = getattr(inner, "smooth_factor_orig", None)
        if smooth_orig is not None:
          local_orig = smooth_orig.detach().float().clone()
          gathered_orig = [torch.empty_like(local_orig) for _ in range(world)]
          torch.distributed.all_gather(gathered_orig, local_orig)
          entry["smooth_orig_equal"] = all(torch.equal(g, gathered_orig[0]) for g in gathered_orig)
        if layer["name"] in local_spans:
          local_span = local_spans[layer["name"]].to(local_smooth.device)
          gathered_span = [torch.empty_like(local_span) for _ in range(world)]
          torch.distributed.all_gather(gathered_span, local_span)
          entry["local_spans_differ"] = any(not torch.equal(g, gathered_span[0])
                                            for g in gathered_span[1:])
          entry["smooth_is_identity"] = bool(
            torch.equal(local_smooth, torch.ones_like(local_smooth)))
      smooth_info[layer["name"]] = entry
  if smooth_info:
    result["smooth"] = smooth_info

  if case.get("baked"):
    # Baked per-rank local checkpoints: rebuild a compact float shell, load local shards, and let
    # the recorded TP plan wrap them into TensorParallelLinear.
    from cache_dit.quantization.presharded import apply_tp_plan

    plan = _baked_tp_plan(case, world)
    shell = _build_float({**case, "seed": case.get("seed", 1234)}, device, dtype)
    for layer in case["layers"]:
      target = shell.get_submodule(layer["name"])
      target.weight.data.copy_(snapshot[f"{layer['name']}.weight"])
      if layer["bias"]:
        target.bias.data.copy_(snapshot[f"{layer['name']}.bias"])
    shell = load_svdq(shell, save_dir, device=device, assign_local=True, tp_plan=plan, tp_rank=rank)
    apply_tp_plan(shell, plan, mesh)
    loaded = shell
    with torch.no_grad():
      loaded_out = _model_forward(loaded, case, x)
    result["load_forward_equal"] = bool(torch.equal(loaded_out, out))
    result["load_state_specs"] = _state_specs(loaded)
    result["quant_state_specs"] = _state_specs(quantized)
    return result

  if case.get("save"):
    fresh = _build_float({**case, "seed": case.get("seed", 1234)}, device, dtype)
    if case.get("root") and len(case["layers"]) == 1:
      fresh.weight.data.copy_(snapshot["weight"])
      if case["layers"][0]["bias"]:
        fresh.bias.data.copy_(snapshot["bias"])
    else:
      for layer in case["layers"]:
        target = fresh.get_submodule(layer["name"])
        target.weight.data.copy_(snapshot[f"{layer['name']}.weight"])
        if layer["bias"]:
          target.bias.data.copy_(snapshot[f"{layer['name']}.bias"])
    if impl == "native":
      fresh = _apply_native_tp(fresh, case, group)
    elif impl == "legacy":
      fresh = _apply_legacy_tp(fresh, case, mesh)
    if case.get("load_quant_type"):
      import shutil

      from cache_dit import QuantizeConfig

      load_type = case["load_quant_type"]
      source_file = Path(save_dir) / f"{case['quant_type']}.safetensors"
      alias_dir = Path(save_dir).parent / f"{Path(save_dir).name}_alias"
      target_file = alias_dir / f"{load_type}.safetensors"
      if rank == 0:
        # One rank stages a private copy and renames it into place so the other ranks never see a
        # half-written file; the barrier below publishes the finished alias to the whole group.
        alias_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = alias_dir / f".{load_type}.safetensors.{os.getpid()}.tmp"
        shutil.copyfile(source_file, tmp_file)
        os.replace(tmp_file, target_file)
      if world > 1 and torch.distributed.is_initialized():
        torch.distributed.barrier()
      load_config = QuantizeConfig(quant_type=load_type,
                                   serialize_to=str(alias_dir),
                                   regional_quantize=False,
                                   svdq_kwargs={
                                     "quantize_device": "cuda",
                                     "smooth_strategy": case["smooth"],
                                   })
      loaded = load_svdq(fresh, load_config, device=device)
    else:
      loaded = load_svdq(fresh, save_dir, device=device)
    with torch.no_grad():
      loaded_out = _model_forward(loaded, case, x)
    result["load_forward_equal"] = bool(torch.equal(loaded_out, out))
    result["load_state_specs"] = _state_specs(loaded)
    result["quant_state_specs"] = _state_specs(quantized)
  return result


def _baked_tp_plan(case: dict, world: int) -> dict:
  """Build the serialized TP plan a baked per-rank converter would record."""

  modes = {"col": "col", "row": "row", "rep": "replicate"}
  layers = {}
  classes = {"": "_Chain"}
  for index, layer in enumerate(case["layers"]):
    mode = modes[layer["shard"]]
    input_layout = ("replicate" if index == 0 else
                    ("shard_last" if case["layers"][index - 1]["shard"] == "col" else "replicate"))
    output_layout = "shard_last" if layer["shard"] == "col" else "replicate"
    if layer.get("output_replicate") and layer["shard"] == "col":
      output_layout = "replicate"
    layers[layer["name"]] = {
      "mode": mode,
      "packed_blocks": [1],
      "quant_block_size": 1,
      "full_in_features": layer["in"],
      "full_out_features": layer["out"],
      "input_layout": input_layout,
      "output_layout": output_layout,
      "seq_dim": 1,
    }
    classes[layer["name"]] = "Linear"
  return {
    "tp_size": world,
    "sequence_layout": "replicated",
    "layers": layers,
    "attrs": [],
    "classes": classes,
  }


def run(spec: dict, rank: int, world: int) -> None:
  out_dir = spec["out_dir"]
  mesh = None
  group = None
  if world > 1:
    import torch.distributed as dist

    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group("nccl", rank=rank, world_size=world, timeout=timedelta(minutes=10))
    torch.cuda.set_device(rank)
    mesh = init_device_mesh("cuda", (world, ))
    group = dist.group.WORLD
  else:
    torch.cuda.set_device(0)
  try:
    for case in spec["cases"]:
      try:
        payload = _run_case(case, rank, world, mesh, group, out_dir)
        payload["ok"] = True
      except Exception as exc:  # noqa: BLE001 - worker reports every failure to the driver
        import traceback

        payload = {
          "name": case["name"],
          "rank": rank,
          "ok": False,
          "error": f"{type(exc).__name__}: {exc}",
          "traceback": traceback.format_exc()[-4000:],
        }
      _write_result(rank, out_dir, payload)
      if world > 1 and torch.distributed.is_initialized():
        # A failed rank must not walk into the next case's collectives while the others keep
        # running, so the group agrees on the failure and leaves the loop at the same case index.
        failed = torch.tensor([0 if payload["ok"] else 1], device=f"cuda:{rank}", dtype=torch.int32)
        torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX, group=group)
        if int(failed.item()) != 0:
          break
  finally:
    if world > 1 and torch.distributed.is_initialized():
      torch.distributed.barrier()
      torch.distributed.destroy_process_group()


def main() -> None:
  spec = _load_spec()
  rank = int(os.environ.get("RANK", "0"))
  world = int(os.environ.get("WORLD_SIZE", "1"))
  run(spec, rank, world)


if __name__ == "__main__":
  main()
