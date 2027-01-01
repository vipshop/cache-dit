"""Two-rank acceptance coverage for distributed ``auto_precision`` (AP-5).

Every multi-rank case runs through ``torchrun --standalone --nproc_per_node=2`` with a hard
timeout, per-rank JSON results and a captured ``torchrun.log``. ``CACHE_DIT_REQUIRE_2RANK=1``
turns every skip path into a failure so a CPU lane without Gloo cannot silently drop coverage.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from cache_dit.quantization.shard import TpShardLinearMixin

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
_REQUIRE_ENV = "CACHE_DIT_REQUIRE_2RANK"


def _skip_or_fail(reason: str) -> None:
  """Skip only when two-rank coverage is not mandatory."""

  if os.environ.get(_REQUIRE_ENV) == "1":
    raise AssertionError(f"{_REQUIRE_ENV}=1 requires this coverage: {reason}")
  pytest.skip(reason)


def _torchrun_path() -> str:
  candidate = Path(sys.executable).with_name("torchrun")
  if not candidate.exists():
    _skip_or_fail(f"torchrun is missing next to {sys.executable}")
  import torch.distributed as dist

  if not (dist.is_available() and dist.is_gloo_available()):
    _skip_or_fail("torch.distributed Gloo is unavailable")
  return str(candidate)


def _run_case(tmp_path: Path, case: str, *, timeout: int = 900, nproc: int = 2) -> dict[int, dict]:
  """Launch one Gloo worker case and return its per-rank JSON results."""

  torchrun = _torchrun_path()
  out_dir = tmp_path / case
  out_dir.mkdir(parents=True, exist_ok=True)
  env = os.environ.copy()
  inherited = env.get("PYTHONPATH", "")
  env["PYTHONPATH"] = os.pathsep.join(item for item in (str(SRC), inherited) if item)
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = ""
  log_path = out_dir / "torchrun.log"
  with log_path.open("w", encoding="utf-8") as log:
    completed = subprocess.run(
      [
        torchrun,
        "--standalone",
        f"--nproc_per_node={int(nproc)}",
        str(Path(__file__).resolve()),
        "--case",
        case,
        "--out-dir",
        str(out_dir),
      ],
      cwd=REPO,
      env=env,
      stdout=log,
      stderr=subprocess.STDOUT,
      timeout=timeout,
    )
  output = log_path.read_text(encoding="utf-8")
  results: dict[int, dict] = {}
  for rank in range(int(nproc)):
    rank_path = out_dir / f"rank{rank}.json"
    if rank_path.exists():
      results[rank] = json.loads(rank_path.read_text(encoding="utf-8"))
  assert completed.returncode == 0, f"case {case} failed:\n{output[-12000:]}"
  assert set(results) == set(range(
    int(nproc))), (f"case {case} did not report every rank:\n{output[-6000:]}")
  return results


class _GlooGroup:
  """Initialize Gloo for one worker case and always destroy the process group."""

  def __init__(self, *, timeout: float | None = None) -> None:
    self.timeout = timeout

  def __enter__(self) -> "_GlooGroup":
    import datetime

    import torch.distributed as dist

    kwargs = {}
    if self.timeout is not None:
      kwargs["timeout"] = datetime.timedelta(seconds=float(self.timeout))
    dist.init_process_group("gloo", **kwargs)
    self.dist = dist
    self.rank = int(dist.get_rank())
    self.world_size = int(dist.get_world_size())
    return self

  def __exit__(self, *_exc) -> bool:
    if self.dist.is_initialized():
      self.dist.destroy_process_group()
    return False


def _env_rank() -> int:
  return int(os.environ.get("RANK", "0"))


def _install_cpu_native(*, scale_for=None, patch=None) -> dict[str, int]:
  """Replace the native FP8/NVFP4 replacement hooks with CPU stand-ins.

  :param scale_for: Optional ``(family, call_index) -> weight error scale``.
  :param patch: Optional ``setattr`` helper (``monkeypatch.setattr``); plain assignment otherwise.
  :returns: Mutable call counters per family.
  """

  from cache_dit.quantization import precision_plan
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp8 import linear as fp8_linear_mod

  def _set(target, name, value) -> None:
    if patch is not None:
      patch(target, name, value, raising=False)
    else:
      setattr(target, name, value)

  _set(precision_plan, "_check_cuda_gate", lambda _types: None)
  _set(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  _set(torch.cuda, "is_available", lambda: True)
  _set(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  calls = {"fp4": 0, "fp8": 0}

  def _scale(family: str, index: int) -> float:
    if scale_for is not None:
      return float(scale_for(family, index))
    return 0.97 if family == "fp4" else 0.94

  @classmethod
  def _fp4(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del cls, quantize_device, weight_scale_search
    index = calls["fp4"]
    calls["fp4"] += 1
    return _FakeQuantLinear(linear, "fp4", _scale("fp4", index))

  @classmethod
  def _fp8(cls, linear, mode, *, quantize_device=None):
    del cls, quantize_device
    index = calls["fp8"]
    calls["fp8"] += 1
    fake = _FakeQuantLinear(linear, "fp8:" + mode, _scale("fp8", index))
    fake.mode = mode
    return fake

  _set(NVFP4Linear, "from_linear", _fp4)
  _set(fp8_linear_mod.QW8A8Linear, "from_linear", _fp8)
  return calls


class _FakeQuantLinear(nn.Module):
  """CPU forward stand-in for a native quantized linear with a controllable error scale."""

  def __init__(self, linear: nn.Linear, tag: str, scale: float) -> None:
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    self.tag = tag
    self.weight = nn.Parameter(linear.weight.detach().clone() * scale, requires_grad=False)
    self.bias = (None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(),
                                                               requires_grad=False))

  def forward(self, hidden_states: torch.Tensor, activation=None) -> torch.Tensor:
    del activation
    return torch.nn.functional.linear(hidden_states, self.weight, self.bias)


class _FakeShardLinear(nn.Module, TpShardLinearMixin):
  """CPU stand-in for a legacy quantized TP shard layer using the real ``ShardSpec``."""

  def __init__(self, local_linear: nn.Linear, spec, tag: str, scale: float) -> None:
    super().__init__()
    self.in_features = local_linear.in_features
    self.out_features = local_linear.out_features
    self.tag = tag
    self.weight = nn.Parameter(local_linear.weight.detach().clone() * scale, requires_grad=False)
    self.bias = (None if local_linear.bias is None else nn.Parameter(
      local_linear.bias.detach().clone(), requires_grad=False))
    self._init_tp_shard(spec)

  def forward(self, x: torch.Tensor, activation=None) -> torch.Tensor:
    import torch.distributed as dist

    from cache_dit.quantization.shard import (
      finalize_non_rowwise_output,
      prepare_non_rowwise_input,
      slice_rowwise_input,
    )

    del activation
    spec = self._cache_dit_tp_spec
    if spec.is_rowwise:
      local_x = slice_rowwise_input(x, spec).contiguous()
      out = torch.nn.functional.linear(local_x, self.weight, None)
      dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
      return out if self.bias is None else out + self.bias
    local_x = prepare_non_rowwise_input(x, spec)
    out = torch.nn.functional.linear(local_x, self.weight, self.bias)
    return finalize_non_rowwise_output(out, spec)


def _install_legacy_dtensor_native(*, scale_for=None) -> dict[str, int]:
  """Replace the legacy DTensor quantization helpers with CPU shard stand-ins."""

  from cache_dit.quantization import native_shard
  from cache_dit.quantization.fp8 import dtensor as fp8_dtensor
  from cache_dit.quantization.shard import localize_linear

  _install_cpu_native()
  calls = {"fp4": 0, "fp8": 0}

  def _scale(family: str, index: int) -> float:
    if scale_for is not None:
      return float(scale_for(family, index))
    return 0.97 if family == "fp4" else 0.94

  def _replace(linear, tag: str, style_flags, full_name: str) -> nn.Module:
    family = "fp4" if tag == "fp4" else "fp8"
    index = calls[family]
    calls[family] += 1
    source, spec = localize_linear(linear, style_flags, full_name)
    if spec is None:
      return _FakeQuantLinear(source, tag, _scale(family, index))
    return _FakeShardLinear(source, spec, tag, _scale(family, index))

  def _fp4(linear, quant_type, style_flags, full_name, *, weight_scale_search="rtn"):
    del quant_type, weight_scale_search
    return _replace(linear, "fp4", style_flags, full_name)

  def _fp8(linear, mode, style_flags, full_name, *, weight_only=False):
    del mode, weight_only
    return _replace(linear, "fp8", style_flags, full_name)

  native_shard.quantize_fp4_linear = _fp4
  fp8_dtensor.quantize_fp8_linear = _fp8
  return calls


def _quantized_tags(model: nn.Module, names: list[str]) -> dict[str, str]:
  """Return the quantization tag of every named layer produced by the CPU stand-ins."""

  return {name: str(getattr(model.get_submodule(name), "tag", "unknown")) for name in names}


def _model_state(model: nn.Module) -> dict:
  """Capture the observable state used to prove rollback restored the module."""

  from torch.distributed.tensor import DTensor

  state = {}
  for name, tensor in model.state_dict().items():
    if isinstance(tensor, torch.Tensor):
      local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
      state[name] = (str(tensor.dtype), tuple(tensor.shape),
                     local.detach().cpu().contiguous().float().numpy().tobytes())
    else:
      state[name] = repr(tensor)
  return {
    "state": state,
    "types": {
      name: type(sub).__name__
      for name, sub in model.named_modules()
    },
    "meta": {
      key: repr(value)
      for key, value in model.__dict__.items()
      if key.startswith(("_fp8_", "_fp4_", "_auto_precision_", "_is_quantized", "_quantize_"))
    },
  }


class _OracleMix(nn.Module):
  """Three sibling linears on the same input, so every role group is a singleton."""

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.mix = nn.Module()
    for name in ("to_a", "to_b", "to_c"):
      setattr(self.mix, name, nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16))

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.mix.to_a(hidden) + self.mix.to_b(hidden) + self.mix.to_c(hidden)


def _oracle_model(seed: int = 1234, dim: int = 8) -> _OracleMix:
  """Build one oracle model whose three siblings share a single weight matrix."""

  torch.manual_seed(seed)
  model = _OracleMix(dim).to(torch.bfloat16).eval()
  source = model.mix.to_a.weight.detach()
  for name in ("to_b", "to_c"):
    with torch.no_grad():
      getattr(model.mix, name).weight.copy_(source)
  return model


def _fixed_config(*,
                  high: str = "float8_per_row",
                  budget: float = 0.4,
                  budget_scope: str | None = None):
  from cache_dit.quantization import QuantizeConfig

  auto = {"policy": "fixed_role", "high_quant_type": high, "budget_ratio": budget}
  if budget_scope is not None:
    auto["budget_scope"] = budget_scope
  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        auto_precision=auto)


def _observer_config(calibration_fn,
                     *,
                     high: str = "float8_per_row",
                     budget: float = 0.4,
                     low: str = "nvfp4"):
  from cache_dit.quantization import QuantizeConfig

  return QuantizeConfig(backend="cache_dit",
                        quant_type=low,
                        regional_quantize=False,
                        auto_precision={
                          "policy": "observer",
                          "high_quant_type": high,
                          "budget_ratio": budget,
                          "calibration_fn": calibration_fn,
                        })


def _plan_bytes(plan: dict) -> str:
  return json.dumps(plan, sort_keys=True, separators=(",", ":"))


def _module_calibrator(inputs: torch.Tensor):

  def _calibrate(module):
    with torch.no_grad():
      module(inputs)

  return _calibrate


def _reference_stats(model: nn.Module, layers: list[str], references: dict,
                     inputs: torch.Tensor) -> dict[str, dict[str, float]]:
  """Measure raw observer statistics on a quantized model with plain test-side hooks."""

  from cache_dit.distributed.tensor_parallel.layers import TensorParallelLinear

  handles = []
  stats: dict[str, dict[str, float]] = {}

  def _hook(name: str, ref_weight: torch.Tensor):

    def _inner(_module, args, output):
      value = args[0] if args else None
      if not isinstance(value, torch.Tensor) or not isinstance(output, torch.Tensor):
        return None
      with torch.no_grad():
        y_ref = torch.nn.functional.linear(value.detach().to(torch.bfloat16), ref_weight, None)
        diff = output.detach().float() - y_ref.float()
        row = stats.setdefault(name, {"sse": 0.0, "sref": 0.0})
        row["sse"] += float((diff * diff).sum())
        row["sref"] += float((y_ref.float() ** 2).sum())
      return None

    return _inner

  for name in layers:
    layer = model.get_submodule(name)
    target = layer.linear if isinstance(layer, TensorParallelLinear) else layer
    handles.append(target.register_forward_hook(_hook(name, references[name])))
  try:
    with torch.no_grad():
      model(inputs)
  finally:
    for handle in handles:
      handle.remove()
  return stats


def _rank_local_group_scores(report: dict, stats: dict[str, dict[str, float]]) -> dict[str, float]:
  """Score every reported group from one rank's raw statistics only."""

  scores = {}
  for group in report["groups"]:
    members = [name for name in group["layer_names"] if name in stats]
    if not members:
      continue
    sse = math.fsum(stats[name]["sse"] for name in members)
    sref = math.fsum(stats[name]["sref"] for name in members)
    scores[group["name"]] = math.sqrt(sse / sref) if sref > 0.0 else 0.0
  return scores


def _measured_group_scores(model: nn.Module, report: dict, references: dict, inputs: torch.Tensor,
                           world_size: int) -> dict[str, float]:
  """Gather per-rank raw statistics and recompute every reported group score."""

  import torch.distributed as dist

  layer_names = sorted({name for group in report["groups"] for name in group["layer_names"]})
  local = _reference_stats(model, layer_names, references, inputs)
  gathered = [None] * world_size
  dist.all_gather_object(gathered, local)
  scores = {}
  for group in report["groups"]:
    members = [name for name in group["layer_names"] if any(name in entry for entry in gathered)]
    if not members:
      continue
    sse = math.fsum(
      math.fsum(entry[name]["sse"] for entry in gathered if name in entry) for name in members)
    sref = math.fsum(
      math.fsum(entry[name]["sref"] for entry in gathered if name in entry) for name in members)
    scores[group["name"]] = math.sqrt(sse / sref) if sref > 0.0 else 0.0
  return scores


def _replay_calibration_scores(model_factory, config, plan: dict, report: dict,
                               inputs: torch.Tensor, world_size: int) -> dict:
  """Recreate the calibration-time low surface and recompute every reported group score.

  Promoting a layer to the high precision type changes the inputs of every later layer, so the post-
  planning model is not the surface the observer measured. This helper re-applies the low pass to a
  pristine model and measures it with test-side hooks.
  """

  import torch.distributed as dist

  from cache_dit.quantization.precision_plan import run_group

  model = model_factory()
  supported = list(plan["supported_low_layers"])
  references = {
    name: model.get_submodule(name).weight.detach().to("cpu", copy=True)
    for name in supported
  }
  low_q, _skip = run_group(model, config, config.quant_type, supported)
  assert sorted(low_q) == sorted(supported)
  local = _reference_stats(model, low_q, references, inputs)
  gathered = [None] * world_size
  dist.all_gather_object(gathered, local)
  scores = {}
  for group in report["groups"]:
    members = [name for name in group["layer_names"] if any(name in entry for entry in gathered)]
    if not members:
      continue
    sse = math.fsum(
      math.fsum(entry[name]["sse"] for entry in gathered if name in entry) for name in members)
    sref = math.fsum(
      math.fsum(entry[name]["sref"] for entry in gathered if name in entry) for name in members)
    scores[group["name"]] = math.sqrt(sse / sref) if sref > 0.0 else 0.0
  return {"local": local, "global_scores": scores}


def _worker_statistics_oracle(rank: int, out_dir: Path) -> dict:
  """Asymmetric raw statistics reduced with a numeric oracle and a third global selection."""

  from cache_dit.quantization import quantize

  del out_dir
  scales = {0: (0.90, 0.915, 0.99), 1: (0.99, 0.915, 0.90)}[rank]
  inputs = torch.randn(4,
                       8,
                       dtype=torch.bfloat16,
                       generator=torch.Generator().manual_seed(77 + rank))
  calls = _install_cpu_native(scale_for=lambda family, index: scales[index])
  calibrate = _module_calibrator(inputs)

  local_model = _oracle_model()
  quantize(local_model, _observer_config(calibrate))
  local_report = local_model._auto_precision_result
  local_selected = sorted(row["name"] for row in local_report["groups"] if row["selected"])
  local_scores = {row["name"]: row["score"] for row in local_report["groups"]}
  assert local_report["distributed"]["world_size"] == 1
  assert local_report["distributed"]["reduction"] == "none"

  with _GlooGroup() as group:
    assert group.world_size == 2
    calls["fp4"] = 0
    shared_model = _oracle_model()
    references = {
      name: shared_model.get_submodule(name).weight.detach().to("cpu", copy=True)
      for name in ("mix.to_a", "mix.to_b", "mix.to_c")
    }
    quantize(shared_model, _observer_config(calibrate))
    report = shared_model._auto_precision_result
    scores = {row["name"]: row["score"] for row in report["groups"]}
    selected = sorted(row["name"] for row in report["groups"] if row["selected"])
    oracle = _measured_group_scores(shared_model, report, references, inputs, group.world_size)
    assert oracle.keys() == scores.keys()
    for name, value in oracle.items():
      assert math.isclose(scores[name], value, rel_tol=1e-9, abs_tol=1e-12), (name, scores, value)
    assert max(oracle, key=oracle.get) == "mix.to_b", oracle
    assert selected == ["mix.to_b"], selected
    assert report["distributed"]["group_size"] == 2
    assert report["distributed"]["world_size"] == 2
    assert report["distributed"]["statistics"] == "global_rank_order_fsum"
    assert report["distributed"]["reduction"] == "rank_order_fsum"
    assert sorted(report["observed_layers"]) == ["mix.to_a", "mix.to_b", "mix.to_c"]
    assert all(row["statistics"] == "additive" for row in report["groups"])
  return {
    "local_selected": local_selected,
    "local_scores": local_scores,
    "global_selected": selected,
    "global_scores": scores,
    "oracle_scores": oracle,
    "plan_bytes": _plan_bytes(shared_model._auto_precision_plan),
    "report": report,
  }


def _worker_stage_failures(rank: int, out_dir: Path) -> dict:
  """Rank-1-only preflight, fingerprint and S5 failures behave symmetrically."""

  from cache_dit.quantization import quantize
  from cache_dit.quantization.fp8 import linear as fp8_linear_mod

  del out_dir
  base = torch.randn(4, 8, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(91))
  inputs = base if rank == 0 else (base * 2.0).contiguous()
  summary: dict = {"forward_calls": 0}

  def _calibrate(module):
    summary["forward_calls"] += 1
    with torch.no_grad():
      module(inputs)

  _install_cpu_native()
  with _GlooGroup() as group:
    assert group.world_size == 2

    # (a) rank-1-only preflight failure.
    model = _oracle_model()
    if rank == 1:
      model._is_cached = True
    before = _model_state(model)
    summary["forward_calls"] = 0
    failure = None
    try:
      quantize(model, _observer_config(_calibrate))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    message = str(failure)
    assert "stage S0" in message and "rank 1" in message, message
    assert "cache v1 is live" in message, message
    assert summary["forward_calls"] == 0
    assert _model_state(model) == before
    summary["preflight_error"] = {"type": type(failure).__name__, "message": message}

    # (b) fingerprint mismatch: rank 1 has different layer geometry.
    left = _oracle_model()
    if rank == 1:
      narrowed = torch.nn.Parameter(left.mix.to_c.weight[:6].contiguous().clone(),
                                    requires_grad=False)
      left.mix.to_c.weight = narrowed
      left.mix.to_c.out_features = 6
    before_left = _model_state(left)
    summary["forward_calls"] = 0
    failure = None
    try:
      quantize(left, _observer_config(_calibrate))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    message = str(failure)
    assert "fingerprint" in message, message
    assert summary["forward_calls"] == 0
    assert _model_state(left) == before_left
    summary["fingerprint_error"] = {"type": type(failure).__name__, "message": message}

    # (d) rank-1 config divergence: a different low quant type must fail at S0, before any forward.
    diverged = _oracle_model()
    if rank == 1:
      diverged_config = _observer_config(_calibrate, low="float8_per_row", high="float8_per_block")
    else:
      diverged_config = _observer_config(_calibrate)
    before_diverged = _model_state(diverged)
    summary["forward_calls"] = 0
    failure = None
    try:
      quantize(diverged, diverged_config)
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    message = str(failure)
    assert "fingerprint" in message, message
    assert summary["forward_calls"] == 0
    assert _model_state(diverged) == before_diverged
    summary["quant_type_error"] = {"type": type(failure).__name__, "message": message}

    # (e) rank-1 budget divergence: identical candidate metadata, different run config only.
    budget_model = _oracle_model()
    budget_config = _observer_config(_calibrate, budget=0.4 if rank == 0 else 0.6)
    before_budget = _model_state(budget_model)
    summary["forward_calls"] = 0
    failure = None
    try:
      quantize(budget_model, budget_config)
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    message = str(failure)
    assert "run-config fingerprint" in message, message
    assert summary["forward_calls"] == 0
    assert _model_state(budget_model) == before_budget
    summary["budget_error"] = {"type": type(failure).__name__, "message": message}

  # (c) rank-1-only S5 failure rolls both sides back.
  calls = _install_cpu_native()
  failing = {"n": 0}

  def _fp8_fail_on_rank_one(cls, linear, mode, *, quantize_device=None):
    del cls, quantize_device
    failing["n"] += 1
    if rank == 1:
      raise RuntimeError("rank1 fp8 boom")
    return _FakeQuantLinear(linear, "fp8:" + mode, 0.94)

  fp8_linear_mod.QW8A8Linear.from_linear = classmethod(_fp8_fail_on_rank_one)
  with _GlooGroup():
    model = _oracle_model()
    before = _model_state(model)
    summary["forward_calls"] = 0
    failure = None
    try:
      quantize(model, _observer_config(_calibrate, budget=0.5))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    message = str(failure)
    assert "stage S5" in message and "rank1 fp8 boom" in message, message
    assert _model_state(model) == before
    summary["s5_error"] = {
      "type": type(failure).__name__,
      "message": message,
      "fp8_calls": failing["n"],
      "fp4_calls": calls["fp4"],
    }
  return summary


def _tp1_reference_output(weights: dict[str, torch.Tensor], inputs: torch.Tensor) -> torch.Tensor:
  """Return the TP1 oracle output for one full set of TP weights."""

  hidden = torch.nn.functional.linear(inputs.float(), weights["to_q"].float())
  hidden = torch.nn.functional.linear(hidden, weights["up_proj"].float())
  hidden = torch.nn.functional.gelu(hidden, approximate="tanh")
  hidden = torch.nn.functional.linear(hidden, weights["down_proj"].float())
  return torch.nn.functional.linear(hidden, weights["to_out"].float())


class _TpMlp(nn.Module):

  def __init__(self, runtime, *, up_full: torch.Tensor, down_full: torch.Tensor) -> None:
    from cache_dit.distributed.tensor_parallel import (
      ActivationLayout,
      ColumnParallelLinear,
      LinearShardSpec,
      RowParallelLinear,
    )

    super().__init__()
    dim = up_full.shape[1]
    rank, tp_size = runtime.tp_rank, runtime.tp_size
    out_chunk = up_full.shape[0] // tp_size
    in_chunk = up_full.shape[0] // tp_size
    inner_up = nn.Linear(dim, out_chunk, bias=False, dtype=torch.bfloat16)
    inner_up.weight = nn.Parameter(up_full[rank * out_chunk:(rank + 1) *
                                           out_chunk].contiguous().clone(),
                                   requires_grad=False)
    self.up_proj = ColumnParallelLinear(
      inner_up, runtime,
      LinearShardSpec(mode="colwise", full_in_features=dim, full_out_features=up_full.shape[0]),
      ActivationLayout("replicate", "replicate"))
    inner_down = nn.Linear(in_chunk, down_full.shape[0], bias=False, dtype=torch.bfloat16)
    inner_down.weight = nn.Parameter(down_full[:, rank * in_chunk:(rank + 1) *
                                               in_chunk].contiguous().clone(),
                                     requires_grad=False)
    self.down_proj = RowParallelLinear(
      inner_down, runtime,
      LinearShardSpec(mode="rowwise",
                      full_in_features=up_full.shape[0],
                      full_out_features=down_full.shape[0]),
      ActivationLayout("replicate", "replicate"))
    self.act = nn.GELU(approximate="tanh")

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.down_proj(self.act(self.up_proj(hidden)))


class _TpModel(nn.Module):
  """Native TP model with one additive group, one mixed MLP group and one row-partial group."""

  def __init__(self, runtime, weights: dict[str, torch.Tensor]) -> None:
    from cache_dit.distributed.tensor_parallel import (
      ActivationLayout,
      ColumnParallelLinear,
      LinearShardSpec,
      RowParallelLinear,
    )

    super().__init__()
    dim = weights["to_q"].shape[1]
    rank, tp_size = runtime.tp_rank, runtime.tp_size
    chunk = dim // tp_size
    inner = nn.Linear(dim, chunk, bias=False, dtype=torch.bfloat16)
    inner.weight = nn.Parameter(weights["to_q"][rank * chunk:(rank + 1) *
                                                chunk].contiguous().clone(),
                                requires_grad=False)
    self.to_q = ColumnParallelLinear(
      inner, runtime, LinearShardSpec(mode="colwise", full_in_features=dim, full_out_features=dim),
      ActivationLayout("replicate", "replicate"))
    self.mlp = _TpMlp(runtime, up_full=weights["up_proj"], down_full=weights["down_proj"])
    self.attn = nn.Module()
    inner_out = nn.Linear(chunk, dim, bias=False, dtype=torch.bfloat16)
    inner_out.weight = nn.Parameter(weights["to_out"][:, rank * chunk:(rank + 1) *
                                                      chunk].contiguous().clone(),
                                    requires_grad=False)
    self.attn.to_out = RowParallelLinear(
      inner_out, runtime,
      LinearShardSpec(mode="rowwise", full_in_features=dim, full_out_features=dim),
      ActivationLayout("replicate", "replicate"))

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    hidden = self.to_q(hidden)
    hidden = self.mlp(hidden)
    return self.attn.to_out(hidden)


def _tp_weights(seed: int = 2024, dim: int = 8) -> dict[str, torch.Tensor]:
  torch.manual_seed(seed)
  return {
    "to_q": torch.randn(dim, dim, dtype=torch.bfloat16),
    "up_proj": torch.randn(dim, dim, dtype=torch.bfloat16),
    "down_proj": torch.randn(dim, dim, dtype=torch.bfloat16),
    "to_out": torch.randn(dim, dim, dtype=torch.bfloat16),
  }


def _tp_runtime():
  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import TPGroupRuntime

  return TPGroupRuntime(dist.group.WORLD)


def _tp_quantized_stats(model: nn.Module, layers: list[str], references: dict,
                        inputs: torch.Tensor) -> dict[str, dict[str, float]]:
  """Measure per-rank raw observer statistics on the quantized model with plain hooks."""

  from cache_dit.distributed.tensor_parallel.layers import TensorParallelLinear

  handles = []
  stats: dict[str, dict[str, float]] = {}

  def _hook(name: str, ref_weight: torch.Tensor):

    def _inner(_module, args, output):
      value = args[0] if args else None
      if not isinstance(value, torch.Tensor) or not isinstance(output, torch.Tensor):
        return None
      with torch.no_grad():
        y_ref = torch.nn.functional.linear(value.detach().to(torch.bfloat16), ref_weight, None)
        diff = output.detach().float() - y_ref.float()
        row = stats.setdefault(name, {"sse": 0.0, "sref": 0.0})
        row["sse"] += float((diff * diff).sum())
        row["sref"] += float((y_ref.float() ** 2).sum())
      return None

    return _inner

  for name in layers:
    layer = model.get_submodule(name)
    target = layer.linear if isinstance(layer, TensorParallelLinear) else layer
    handles.append(target.register_forward_hook(_hook(name, references[name])))
  try:
    with torch.no_grad():
      model(inputs)
  finally:
    for handle in handles:
      handle.remove()
  return stats


def _worker_native_tp(rank: int, out_dir: Path) -> dict:
  """Real two-rank native TP: fixed and observer col+row, oracle forward, byte-identical plans."""

  from cache_dit.quantization import quantize

  weights = _tp_weights()
  base = torch.randn(3, 8, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(55))
  inputs = base.contiguous()
  result: dict = {}
  with _GlooGroup() as group:
    assert group.world_size == 2
    runtime = _tp_runtime()
    assert runtime.tp_size == 2 and runtime.tp_rank == rank

    model = _TpModel(runtime, weights).to(torch.bfloat16).eval()
    with torch.no_grad():
      tp2_out = model(inputs)
    torch.testing.assert_close(tp2_out.float(),
                               _tp1_reference_output(weights, inputs),
                               rtol=2e-2,
                               atol=2e-1)
    result["tp2_matches_tp1"] = True

    _install_cpu_native()
    fixed_model = _TpModel(runtime, weights).to(torch.bfloat16).eval()
    quantize(fixed_model, _fixed_config(high="float8_per_row", budget=0.6))
    fixed_report = fixed_model._auto_precision_result
    assert fixed_report["distributed"]["tp_mode"] == "native"
    assert fixed_report["distributed"]["parallel_mode"] == "tp"
    assert fixed_report["distributed"]["group_size"] == 2
    assert fixed_report["distributed"]["reduction"] == "rank_order_fsum"
    fixed_plan = fixed_model._auto_precision_plan
    assert fixed_plan["topology"] == {"world_size": 2}
    metadata = fixed_plan["layer_metadata"]
    assert {
      name: entry["shard_mode"]
      for name, entry in metadata.items()
    } == {
      "to_q": "colwise",
      "mlp.up_proj": "colwise",
      "mlp.down_proj": "rowwise",
      "attn.to_out": "rowwise",
    }
    assert {entry["tp_size"] for entry in metadata.values()} == {2}
    quantized_layers = sorted(
      list(getattr(fixed_model, "_fp4_quantized_layers", ())) +
      list(getattr(fixed_model, "_fp8_quantized_layers", ())))
    assert quantized_layers == sorted(
      set(fixed_plan["low_layers"]) | set(fixed_plan["high_layers"]))
    result["fixed_plan_bytes"] = _plan_bytes(fixed_plan)
    result["fixed_summary"] = {
      "high": sorted(fixed_plan["high_layers"]),
      "layers": quantized_layers,
    }

    references = {}
    observer_model = _TpModel(runtime, weights).to(torch.bfloat16).eval()
    for name in ("to_q", "mlp.up_proj", "mlp.down_proj", "attn.to_out"):
      references[name] = observer_model.get_submodule(name).linear.weight.detach().to("cpu",
                                                                                      copy=True)

    _install_cpu_native()
    quantize(observer_model, _observer_config(_module_calibrator(inputs), budget=0.6))
    report = observer_model._auto_precision_result
    plan = observer_model._auto_precision_plan
    statistics = {row["name"]: row["statistics"] for row in report["groups"]}
    assert statistics == {
      "<root>:qkv": "additive",
      "mlp:mlp": "mixed_additive_row_partial",
      "attn.to_out": "row_partial_heuristic",
    }, statistics
    notes = " ".join(report["statistics_notes"])
    assert "local-row-partial sensitivity heuristic" in notes
    assert "not post-collective global error" in notes
    assert notes.count("attn.to_out") == 1
    quantized_layers = sorted(
      list(getattr(observer_model, "_fp4_quantized_layers", ())) +
      list(getattr(observer_model, "_fp8_quantized_layers", ())))
    assert quantized_layers == sorted(set(plan["low_layers"]) | set(plan["high_layers"]))
    assert report["distributed"]["statistics"] == "global_rank_order_fsum"

    local_stats = _reference_stats(observer_model, sorted(plan["low_layers"]), references, inputs)
    assert local_stats, "the quantized observer model produced no measurements"
    report_scores = {row["name"]: row["score"] for row in report["groups"]}
    oracle = _replay_calibration_scores(
      lambda: _TpModel(runtime, weights).to(torch.bfloat16).eval(),
      _observer_config(_module_calibrator(inputs), budget=0.6), plan, report, inputs,
      group.world_size)
    result["local_stats"] = oracle["local"]
    assert oracle["global_scores"].keys() == report_scores.keys()
    for name, value in oracle["global_scores"].items():
      assert math.isclose(report_scores[name], value,
                          rel_tol=1e-9), (name, report_scores[name], value)

    with torch.no_grad():
      quantized_out = observer_model(inputs)
    result["observer_plan_bytes"] = _plan_bytes(plan)
    result["observer_semantics"] = statistics
    result["quantized_forward_finite"] = bool(torch.isfinite(quantized_out).all())
    assert result["quantized_forward_finite"]

    # A tampered TP mode or TP degree in the exact plan cannot replay.
    import torch.distributed as dist

    from cache_dit.quantization import QuantizeConfig

    for key, value in (("shard_mode", "rowwise"), ("tp_size", 1)):
      tampered = json.loads(json.dumps(fixed_plan))
      tampered["layer_metadata"]["to_q"][key] = value
      path = out_dir / f"tampered_{key}.json"
      if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(tampered, sort_keys=True), encoding="utf-8")
      dist.barrier()
      replay_model = _TpModel(runtime, weights).to(torch.bfloat16).eval()
      _install_cpu_native()
      failure = None
      try:
        quantize(
          replay_model,
          QuantizeConfig(backend="cache_dit",
                         quant_type="nvfp4",
                         regional_quantize=False,
                         auto_precision={
                           "policy": "replay",
                           "plan_path": str(path)
                         }))
      except BaseException as exc:
        failure = exc
      assert isinstance(failure, RuntimeError), failure
      assert "metadata changed" in str(failure), str(failure)
      result[f"tampered_{key}_error"] = str(failure)
  return result


def _worker_native_tp_rejections(rank: int, out_dir: Path) -> dict:
  """SP, pre-quantized, overlap and invalid full geometry surfaces fail symmetrically."""

  from cache_dit.quantization import quantize
  from cache_dit.quantization.fp8 import linear as fp8_linear_mod

  del out_dir
  result: dict = {}
  weights = _tp_weights(seed=3033)
  with _GlooGroup() as group:
    assert group.world_size == 2
    runtime = _tp_runtime()

    def _col_model(input_layout: str = "replicate"):
      from cache_dit.distributed.tensor_parallel import (
        ActivationLayout,
        ColumnParallelLinear,
        LinearShardSpec,
      )

      chunk = 4
      inner = nn.Linear(8, chunk, bias=False, dtype=torch.bfloat16)
      inner.weight = nn.Parameter(weights["to_q"][rank * chunk:(rank + 1) *
                                                  chunk].contiguous().clone(),
                                  requires_grad=False)
      model = nn.Module()
      model.col = ColumnParallelLinear(
        inner, runtime, LinearShardSpec(mode="colwise", full_in_features=8, full_out_features=8),
        ActivationLayout(input_layout, "shard_last"))
      return model

    model = _col_model("shard_seq")
    before = _model_state(model)
    _install_cpu_native()
    failure = None
    try:
      quantize(model, _observer_config(lambda module: None))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "shard_seq" in str(failure), str(failure)
    assert _model_state(model) == before
    result["shard_seq_error"] = str(failure)

    def _prequantized(cls, linear, mode, *, quantize_device=None):
      del cls, quantize_device
      fake = _FakeQuantLinear(linear, "fp8:" + mode, 0.94)
      fake.mode = mode
      fake.build_fp8_gather_payload = lambda hidden: hidden
      return fake

    fp8_linear_mod.QW8A8Linear.from_linear = classmethod(_prequantized)
    model = _col_model("replicate")
    _install_cpu_native()
    fp8_linear_mod.QW8A8Linear.from_linear = classmethod(_prequantized)
    failure = None
    try:
      quantize(model,
               _observer_config(lambda module: None, low="float8_per_row", high="float8_per_block"))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "pre-quantized" in str(failure), str(failure)
    assert type(model.col.linear) is nn.Linear
    result["prequantized_error"] = str(failure)

    _install_cpu_native()
    model = _col_model("replicate")
    model.col._overlap_plan = 5
    before = _model_state(model)
    failure = None
    try:
      quantize(model, _fixed_config(budget=0.5))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "overlap" in str(failure).lower(), str(failure)
    assert type(model.col.linear) is nn.Linear
    result["overlap_error"] = str(failure)

    from cache_dit.distributed.tensor_parallel import (
      ActivationLayout,
      ColumnParallelLinear,
      LinearShardSpec,
    )

    _install_cpu_native()
    inner = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    model = nn.Module()
    model.col = ColumnParallelLinear(inner, runtime, LinearShardSpec(mode="colwise"),
                                     ActivationLayout("replicate", "shard_last"))
    failure = None
    try:
      quantize(model, _fixed_config(budget=0.5))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "full_in_features" in str(failure), str(failure)
    assert type(model.col.linear) is nn.Linear
    result["geometry_error"] = str(failure)
  return result


class _LegacyModel(nn.Module):
  """Legacy DTensor model whose candidates are all column-wise shards."""

  def __init__(self, mesh, weights: dict[str, torch.Tensor]) -> None:
    from torch.distributed.tensor import Shard, distribute_tensor

    super().__init__()
    self.qkv = nn.Module()
    for name in ("to_q", "to_k"):
      layer = nn.Linear(weights[name].shape[1],
                        weights[name].shape[0],
                        bias=False,
                        dtype=torch.bfloat16)
      layer.weight = nn.Parameter(distribute_tensor(weights[name], mesh, [Shard(0)]))
      setattr(self.qkv, name, layer)
    self.out = nn.Linear(weights["out"].shape[1],
                         weights["out"].shape[0],
                         bias=False,
                         dtype=torch.bfloat16)
    self.out.weight = nn.Parameter(distribute_tensor(weights["out"], mesh, [Shard(0)]))

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.out(self.qkv.to_q(hidden) + self.qkv.to_k(hidden))


class _LegacyRowModel(nn.Module):
  """Legacy DTensor model with one row-wise shard, unmeasurable by the live observer."""

  def __init__(self, mesh, weights: dict[str, torch.Tensor]) -> None:
    from torch.distributed.tensor import Shard, distribute_tensor

    super().__init__()
    self.down = nn.Linear(weights["down"].shape[1],
                          weights["down"].shape[0],
                          bias=False,
                          dtype=torch.bfloat16)
    self.down.weight = nn.Parameter(distribute_tensor(weights["down"], mesh, [Shard(1)]))

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.down(hidden)


class _LegacyReplicateModel(nn.Module):
  """Legacy DTensor model whose single candidate is a replicated weight."""

  def __init__(self, mesh, weights: dict[str, torch.Tensor]) -> None:
    from torch.distributed.tensor import Replicate, distribute_tensor

    super().__init__()
    self.rep = nn.Linear(weights["out"].shape[1],
                         weights["out"].shape[0],
                         bias=False,
                         dtype=torch.bfloat16)
    self.rep.weight = nn.Parameter(distribute_tensor(weights["out"], mesh, [Replicate()]))

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.rep(hidden)


def _legacy_weights(seed: int = 4046) -> dict[str, torch.Tensor]:
  torch.manual_seed(seed)
  return {
    "to_q": torch.randn(8, 8, dtype=torch.bfloat16),
    "to_k": torch.randn(8, 8, dtype=torch.bfloat16),
    "out": torch.randn(8, 8, dtype=torch.bfloat16),
    "down": torch.randn(8, 8, dtype=torch.bfloat16),
  }


def _dtensor_layout_snapshot(module: nn.Module, names: list[str]) -> dict:
  import torch.distributed as dist
  from torch.distributed.tensor import DTensor

  snapshot = {}
  for name in names:
    weight = module.get_submodule(name).weight
    assert isinstance(weight, DTensor), f"{name} lost its DTensor layout"
    snapshot[name] = {
      "placements": [str(placement) for placement in weight.placements],
      "shard_dims":
      [int(placement.dim) if placement.is_shard() else None for placement in weight.placements],
      "replicate": [bool(placement.is_replicate()) for placement in weight.placements],
      "shape":
      list(weight.shape),
      "stride":
      list(weight.stride()),
      "mesh_size":
      weight.device_mesh.size(),
      "mesh_ranks":
      list(dist.get_process_group_ranks(weight.device_mesh.get_group())),
      "local":
      weight.to_local().detach().cpu().contiguous().float().numpy().tobytes().hex(),
    }
  return snapshot


def _worker_legacy_dtensor(rank: int, out_dir: Path) -> dict:
  """Real two-rank legacy DTensor fixed, column observer, replay, rollback and row rejection."""

  import torch.distributed as dist
  from torch.distributed.device_mesh import init_device_mesh

  from cache_dit.quantization import QuantizeConfig, quantize
  from cache_dit.quantization import native_shard
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  weights = _legacy_weights()
  result: dict = {}
  with _GlooGroup() as group:
    assert group.world_size == 2
    mesh = init_device_mesh("cpu", (group.world_size, ))
    names = ["qkv.to_q", "qkv.to_k", "out"]

    model = _LegacyModel(mesh, weights).to(torch.bfloat16).eval()
    before_layout = _dtensor_layout_snapshot(model, names)
    _install_legacy_dtensor_native()
    quantize(model, _fixed_config(high="float8_per_row", budget=0.5))
    report = model._auto_precision_result
    plan = model._auto_precision_plan
    assert report["distributed"]["tp_mode"] == "legacy_dtensor"
    assert report["distributed"]["parallel_mode"] == "tp"
    assert report["distributed"]["group_size"] == 2
    assert plan["topology"] == {"world_size": 2}
    metadata = plan["layer_metadata"]
    assert {entry["shard_mode"] for entry in metadata.values()} == {"colwise"}
    assert {entry["tp_size"] for entry in metadata.values()} == {2}
    for name in names:
      layer = model.get_submodule(name)
      assert isinstance(layer, _FakeShardLinear), f"{name} fell back to {type(layer).__name__}"
      spec = layer._cache_dit_tp_spec
      assert spec.tp_size == 2 and spec.tp_rank == rank
      assert spec.mesh is mesh
      assert tuple(layer.weight.shape) == (4, 8), layer.weight.shape
    with torch.no_grad():
      output = model(torch.randn(3, 8, dtype=torch.bfloat16))
    assert torch.isfinite(output).all()
    result["fixed_tags"] = _quantized_tags(model, names)
    assert set(result["fixed_tags"].values()) == {"fp4", "fp8"}, result["fixed_tags"]
    result["fixed_plan_bytes"] = _plan_bytes(plan)
    result["fixed_layout_before"] = before_layout
    result["fixed_modules"] = {name: type(model.get_submodule(name)).__name__ for name in names}

    observer_model = _LegacyModel(mesh, weights).to(torch.bfloat16).eval()
    _install_legacy_dtensor_native()
    base = torch.randn(3, 8, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(71))
    observer_inputs = base.contiguous()
    quantize(observer_model, _observer_config(_module_calibrator(observer_inputs), budget=0.5))
    observer_report = observer_model._auto_precision_result
    observer_plan = observer_model._auto_precision_plan
    assert observer_report["distributed"]["tp_mode"] == "legacy_dtensor"
    assert {row["statistics"] for row in observer_report["groups"]} == {"additive"}
    assert {row["token_domain"] for row in observer_report["groups"]} == {"replicated"}
    for name in names:
      assert isinstance(observer_model.get_submodule(name), _FakeShardLinear)
    observer_out = torch.randn(3,
                               8,
                               dtype=torch.bfloat16,
                               generator=torch.Generator().manual_seed(72))
    with torch.no_grad():
      output = observer_model(observer_out.contiguous())
    assert torch.isfinite(output).all()
    result["observer_tags"] = _quantized_tags(observer_model, names)
    assert set(result["observer_tags"].values()) == {"fp4", "fp8"}, result["observer_tags"]
    result["observer_forward_finite"] = True
    result["observer_plan_bytes"] = _plan_bytes(observer_plan)
    result["observer_scores"] = {row["name"]: row["score"] for row in observer_report["groups"]}

    plan_path = out_dir / "legacy_plan.json"
    if rank == 0:
      plan_path.parent.mkdir(parents=True, exist_ok=True)
      dump_auto_precision_plan(plan_path, plan)
    dist.barrier()
    replay_model = _LegacyModel(mesh, weights).to(torch.bfloat16).eval()
    _install_legacy_dtensor_native()
    replay_config = QuantizeConfig(backend="cache_dit",
                                   quant_type="nvfp4",
                                   regional_quantize=False,
                                   auto_precision={
                                     "policy": "replay",
                                     "plan_path": str(plan_path),
                                   })
    quantize(replay_model, replay_config)
    assert replay_model._auto_precision_result["policy"] == "replay"
    assert replay_model._auto_precision_plan == plan
    with torch.no_grad():
      replay_out = replay_model(torch.randn(3, 8, dtype=torch.bfloat16))
    assert torch.isfinite(replay_out).all()
    result["replay_plan_bytes"] = _plan_bytes(replay_model._auto_precision_plan)

    rollback_model = _LegacyModel(mesh, weights).to(torch.bfloat16).eval()
    before_state = _model_state(rollback_model)
    _install_legacy_dtensor_native()
    original = native_shard.quantize_fp4_linear

    def _boom(*args, **kwargs):
      del args, kwargs
      raise RuntimeError("legacy fp4 boom")

    native_shard.quantize_fp4_linear = _boom
    failure = None
    try:
      quantize(rollback_model, _fixed_config(high="float8_per_row", budget=0.5))
    except BaseException as exc:
      failure = exc
    native_shard.quantize_fp4_linear = original
    assert isinstance(failure, RuntimeError), failure
    assert "legacy fp4 boom" in str(failure), str(failure)
    after_layout = _dtensor_layout_snapshot(rollback_model, names)
    assert after_layout == before_layout, (after_layout, before_layout)
    assert _model_state(rollback_model) == before_state
    for name in names:
      assert type(rollback_model.get_submodule(name)) is nn.Linear
    result["rollback_layout"] = after_layout

    row_model = _LegacyRowModel(mesh, weights).to(torch.bfloat16).eval()
    before_row = _dtensor_layout_snapshot(row_model, ["down"])
    _install_legacy_dtensor_native()
    failure = None
    try:
      quantize(row_model, _observer_config(lambda module: None, budget=0.5))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "row_shard_unmeasurable" in str(failure), str(failure)
    assert _dtensor_layout_snapshot(row_model, ["down"]) == before_row
    result["row_observer_error"] = str(failure)

    legit = json.loads(json.dumps(plan))
    legit["low_layers"].pop("qkv.to_q")
    legit["high_layers"]["qkv.to_q"] = "bf16"
    legit.pop("report", None)
    legit_path = out_dir / "legacy_bf16_plan.json"
    if rank == 0:
      legit_path.write_text(json.dumps(legit, sort_keys=True), encoding="utf-8")
    dist.barrier()
    bf16_replay = _LegacyModel(mesh, weights).to(torch.bfloat16).eval()
    before_replay = _model_state(bf16_replay)
    _install_legacy_dtensor_native()
    failure = None
    try:
      quantize(
        bf16_replay,
        QuantizeConfig(backend="cache_dit",
                       quant_type="nvfp4",
                       regional_quantize=False,
                       auto_precision={
                         "policy": "replay",
                         "plan_path": str(legit_path),
                       }))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "BF16" in str(failure), str(failure)
    assert _model_state(bf16_replay) == before_replay
    assert _dtensor_layout_snapshot(bf16_replay, names) == before_layout
    result["bf16_replay_error"] = str(failure)

    # A legacy BF16 high layer is never executable, whatever the layer order: fail closed before
    # any mutation and before any calibration forward.
    fixed_bf16 = _LegacyModel(mesh, weights).to(torch.bfloat16).eval()
    before_fixed = _model_state(fixed_bf16)
    _install_legacy_dtensor_native()
    failure = None
    try:
      quantize(fixed_bf16, _fixed_config(high="bf16", budget=0.5))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "BF16" in str(failure), str(failure)
    assert "stage S0" in str(failure), str(failure)
    assert _model_state(fixed_bf16) == before_fixed
    assert _dtensor_layout_snapshot(fixed_bf16, names) == before_layout
    result["bf16_fixed_error"] = str(failure)

    observer_bf16 = _LegacyModel(mesh, weights).to(torch.bfloat16).eval()
    before_observe = _model_state(observer_bf16)
    forward_calls = {"n": 0}

    def _counting_calibrate(module):
      forward_calls["n"] += 1
      with torch.no_grad():
        module(observer_inputs)

    _install_legacy_dtensor_native()
    failure = None
    try:
      quantize(observer_bf16, _observer_config(_counting_calibrate, high="bf16", budget=0.5))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "BF16" in str(failure), str(failure)
    assert "stage S0" in str(failure), str(failure)
    assert forward_calls["n"] == 0, forward_calls
    assert _model_state(observer_bf16) == before_observe
    result["bf16_observer_error"] = str(failure)

    # All-low legacy plans stay supported and must execute a real finite forward.
    all_low = _LegacyModel(mesh, weights).to(torch.bfloat16).eval()
    _install_legacy_dtensor_native()
    quantize(all_low, _fixed_config(high="float8_per_row", budget=0.2))
    all_low_plan = all_low._auto_precision_plan
    assert all_low_plan["high_layers"] == {}, all_low_plan["high_layers"]
    assert sorted(all_low_plan["low_layers"]) == sorted(names)
    with torch.no_grad():
      all_low_out = all_low(torch.randn(3, 8, dtype=torch.bfloat16))
    assert torch.isfinite(all_low_out).all()
    result["all_low_tags"] = _quantized_tags(all_low, names)
    assert set(result["all_low_tags"].values()) == {"fp4"}, result["all_low_tags"]
    result["all_low_plan_bytes"] = _plan_bytes(all_low_plan)

    all_low_observer = _LegacyModel(mesh, weights).to(torch.bfloat16).eval()
    _install_legacy_dtensor_native()
    quantize(all_low_observer, _observer_config(_module_calibrator(observer_inputs), budget=0.2))
    all_low_observer_plan = all_low_observer._auto_precision_plan
    assert all_low_observer_plan["high_layers"] == {}
    with torch.no_grad():
      all_low_observer_out = all_low_observer(observer_inputs)
    assert torch.isfinite(all_low_observer_out).all()
    result["all_low_observer_plan_bytes"] = _plan_bytes(all_low_observer_plan)

    replicate_model = _LegacyReplicateModel(mesh, weights).to(torch.bfloat16).eval()
    replicate_before = _dtensor_layout_snapshot(replicate_model, ["rep"])
    _install_legacy_dtensor_native()
    failure = None
    try:
      quantize(replicate_model, _observer_config(lambda module: None, budget=0.5))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "replicate_shard_unmeasurable" in str(failure), str(failure)
    assert _dtensor_layout_snapshot(replicate_model, ["rep"]) == replicate_before
    result["replicate_observer_error"] = str(failure)

    replicate_bf16 = _LegacyReplicateModel(mesh, weights).to(torch.bfloat16).eval()
    _install_legacy_dtensor_native()
    failure = None
    try:
      quantize(replicate_bf16, _fixed_config(high="bf16", budget=1.0))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "BF16" in str(failure), str(failure)
    assert _dtensor_layout_snapshot(replicate_bf16, ["rep"]) == replicate_before
    result["replicate_bf16_error"] = str(failure)
  return result


class _CpFeedForward(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.net = nn.ModuleList(
      [nn.GELU(approximate="tanh"),
       nn.Identity(),
       nn.Linear(dim * 2, dim, dtype=torch.bfloat16)])
    self.net[0].proj = nn.Linear(dim, dim * 2, dtype=torch.bfloat16)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    hidden = self.net[0](self.net[0].proj(hidden))
    return self.net[2](hidden)


class _CpFeedForwardModel(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.ff = _CpFeedForward(dim)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.ff(hidden)


def _mark_context_parallel(model: nn.Module, mesh) -> None:
  from types import SimpleNamespace

  model._cp_config = SimpleNamespace(_flattened_mesh=mesh, ulysses_anything=False)


def _worker_context_parallel(rank: int, out_dir: Path) -> dict:
  """Token-disjoint CP reduction works, mixed token domains and gathered surfaces fail closed."""

  from torch.distributed.device_mesh import init_device_mesh

  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  from cache_dit.quantization import quantize

  del out_dir
  result: dict = {}
  with _GlooGroup() as group:
    assert group.world_size == 2
    mesh = init_device_mesh("cpu", (group.world_size, ))
    inputs = torch.randn(4,
                         8,
                         dtype=torch.bfloat16,
                         generator=torch.Generator().manual_seed(19 + rank))
    scales = {0: (0.90, 0.915, 0.99), 1: (0.80, 0.915, 0.99)}[rank]
    _install_cpu_native(scale_for=lambda family, index: scales[index])
    calibrate = _module_calibrator(inputs)

    model = _oracle_model(seed=5150)
    _mark_context_parallel(model, mesh)
    references = {
      name: model.get_submodule(name).weight.detach().to("cpu", copy=True)
      for name in ("mix.to_a", "mix.to_b", "mix.to_c")
    }
    quantize(model, _observer_config(calibrate, budget=0.4))
    report = model._auto_precision_result
    scores = {row["name"]: row["score"] for row in report["groups"]}
    oracle = _measured_group_scores(model, report, references, inputs, group.world_size)
    assert oracle.keys() == scores.keys()
    for name, value in oracle.items():
      assert math.isclose(scores[name], value, rel_tol=1e-9, abs_tol=1e-12), (name, scores, value)
    local_stats = _reference_stats(model, ["mix.to_a", "mix.to_b", "mix.to_c"], references, inputs)
    local_scores = _rank_local_group_scores(report, local_stats)
    assert any(not math.isclose(scores[name], local_scores[name], rel_tol=1e-6)
               for name in scores), (scores, local_scores)
    result["cp_local_scores"] = local_scores
    assert report["distributed"]["cp_size"] == 2
    assert report["distributed"]["parallel_mode"] == "context_parallel"
    assert report["distributed"]["statistics"] == "global_rank_order_fsum"
    assert {row["token_domain"] for row in report["groups"]} == {"token_disjoint"}
    assert any("context-parallel degree 2" in note for note in report["statistics_notes"])
    assert sorted(report["observed_layers"]) == ["mix.to_a", "mix.to_b", "mix.to_c"]
    result["cp_plan_bytes"] = _plan_bytes(model._auto_precision_plan)
    result["cp_scores"] = scores
    result["cp_oracle_scores"] = oracle

    mixed = _CpFeedForwardModel()
    _mark_context_parallel(mixed, mesh)
    HookRegistry.check_if_exists_or_initialize(mixed.ff.net[0]).register_hook(
      ModelHook(), "cp_output---ff.net.0")
    _install_cpu_native()
    failure = None
    try:
      quantize(mixed, _observer_config(calibrate, budget=0.4))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "output-gather hook" in str(failure), str(failure)
    assert "ff.net.0" in str(failure), str(failure)
    result["non_linear_gather_error"] = str(failure)

    gathered = _oracle_model(seed=5150)
    _mark_context_parallel(gathered, mesh)
    HookRegistry.check_if_exists_or_initialize(gathered.mix.to_b).register_hook(
      ModelHook(), "cp_output---mix.to_b")
    _install_cpu_native()
    failure = None
    try:
      quantize(gathered, _observer_config(calibrate, budget=0.4))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    assert "output-gather hook" in str(failure), str(failure)
    result["gathered_surface_error"] = str(failure)

    fixed = _oracle_model(seed=5150)
    _mark_context_parallel(fixed, mesh)
    HookRegistry.check_if_exists_or_initialize(fixed.mix.to_b).register_hook(
      ModelHook(), "cp_output---mix.to_b")
    _install_cpu_native()
    quantize(fixed, _fixed_config(high="float8_per_row", budget=0.4))
    assert fixed._auto_precision_result["policy"] == "fixed_role"
    result["fixed_with_gather"] = sorted(fixed._auto_precision_plan["high_layers"])

    # A gather hook without any recorded CP mesh must not fabricate a CP degree.
    no_mesh = _oracle_model(seed=5150)
    HookRegistry.check_if_exists_or_initialize(no_mesh.mix.to_b).register_hook(
      ModelHook(), "cp_output---mix.to_b")
    _install_cpu_native()
    quantize(no_mesh, _fixed_config(high="float8_per_row", budget=0.4))
    result["no_mesh_cp_size"] = no_mesh._auto_precision_result["distributed"]["cp_size"]
    assert result["no_mesh_cp_size"] == 1
    assert no_mesh._auto_precision_result["distributed"]["parallel_mode"] == "unsharded"
  return result


def _worker_save_load_replay(rank: int, out_dir: Path) -> dict:
  """Two-rank plan persistence and replay: only rank 0 reads the plan file."""

  import torch.distributed as dist

  from cache_dit.quantization import QuantizeConfig, quantize
  from cache_dit.quantization import auto_precision as auto_precision_mod
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  result: dict = {}
  with _GlooGroup() as group:
    assert group.world_size == 2
    _install_cpu_native()
    model = _oracle_model(seed=6060)
    quantize(model, _fixed_config(high="float8_per_row", budget=0.4))
    plan = model._auto_precision_plan
    report = model._auto_precision_result
    assert report["distributed"]["group_size"] == 2
    assert plan["topology"] == {"world_size": 2}
    plan_path = out_dir / f"plan_rank{rank}.json"
    dump_auto_precision_plan(plan_path, plan)
    report_path = out_dir / f"report_rank{rank}.json"
    report_path.write_text(json.dumps(report, sort_keys=True, indent=2), encoding="utf-8")
    result["plan_bytes"] = _plan_bytes(plan)
    result["report_bytes"] = report_path.read_text(encoding="utf-8")
    dist.barrier()

    if rank == 1:
      wrong_path = out_dir / "plan_rank1_wrong.json"
      wrong_path.write_text("{not a plan", encoding="utf-8")
      plan_path = wrong_path

    reads: list[int] = []
    original_load = auto_precision_mod.load_auto_precision_plan

    def _spy(path):
      reads.append(int(rank))
      return original_load(path)

    auto_precision_mod.load_auto_precision_plan = _spy
    replay_model = _oracle_model(seed=6060)
    replay_config = QuantizeConfig(backend="cache_dit",
                                   quant_type="nvfp4",
                                   regional_quantize=False,
                                   auto_precision={
                                     "policy": "replay",
                                     "plan_path": str(plan_path),
                                   })
    quantize(replay_model, replay_config)
    auto_precision_mod.load_auto_precision_plan = original_load
    assert replay_model._auto_precision_result["policy"] == "replay"
    assert replay_model._auto_precision_plan == plan, "replay did not adopt the rank-0 plan"
    assert reads == ([0] if rank == 0 else []), reads
    result["replay_plan_bytes"] = _plan_bytes(replay_model._auto_precision_plan)
    result["plan_reads"] = reads
    result["plan_path"] = str(plan_path)
  return result


def _worker_two_tp_subgroups(rank: int, out_dir: Path) -> dict:
  """World of four ranks with two independent TP2 subgroups: source, sizes and rank wording."""

  import logging

  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import TPGroupRuntime
  from cache_dit.quantization import quantize

  del out_dir
  result: dict = {}
  with _GlooGroup() as group:
    assert group.world_size == 4
    first = dist.new_group([0, 1])
    second = dist.new_group([2, 3])
    members = (0, 1) if rank < 2 else (2, 3)
    dim = 8 if rank < 2 else 12
    weights = _tp_weights(seed=2024 if rank < 2 else 9090, dim=dim)
    runtime = TPGroupRuntime(first if rank < 2 else second)
    assert runtime.tp_size == 2 and runtime.tp_rank == rank % 2

    captured: list[tuple[str, str]] = []

    class _Capture(logging.Handler):

      def emit(self, record) -> None:
        captured.append((record.levelname, record.getMessage()))

    ap5_logger = logging.getLogger("cache_dit.quantization.auto_precision_distributed")
    capture = _Capture()
    _install_cpu_native()
    model = _TpModel(runtime, weights).to(torch.bfloat16).eval()
    ap5_logger.addHandler(capture)
    try:
      quantize(model, _fixed_config(high="float8_per_row", budget=0.6))
    finally:
      ap5_logger.removeHandler(capture)
    bootstrap_warnings = [
      text for level, text in captured if level == "WARNING" and "S0-bootstrap" in text
    ]
    assert bootstrap_warnings, captured
    assert "init_process_group(timeout=..." in bootstrap_warnings[0], bootstrap_warnings
    assert "every world rank must call the planner symmetrically" in bootstrap_warnings[0]
    result["bootstrap_warning"] = bootstrap_warnings[0]
    distributed = model._auto_precision_result["distributed"]
    assert distributed["world_size"] == 4
    assert distributed["group_size"] == 2
    assert distributed["group_members"] == list(members)
    assert distributed["selection_rank"] == 0
    assert distributed["reduction"] == "rank_order_fsum"
    assert distributed["tp_mode"] == "native"
    assert model._auto_precision_plan["topology"] == {"world_size": 4}
    result["group_members"] = distributed["group_members"]
    result["group_size"] = distributed["group_size"]
    result["world_size"] = distributed["world_size"]
    result["fixed_plan_bytes"] = _plan_bytes(model._auto_precision_plan)

    inputs = torch.randn(3,
                         dim,
                         dtype=torch.bfloat16,
                         generator=torch.Generator().manual_seed(41 + rank))
    _install_cpu_native()
    observer = _TpModel(runtime, weights).to(torch.bfloat16).eval()
    quantize(observer, _observer_config(_module_calibrator(inputs.contiguous()), budget=0.6))
    observer_distributed = observer._auto_precision_result["distributed"]
    assert observer_distributed["group_members"] == list(members)
    assert observer_distributed["group_size"] == 2
    assert observer_distributed["world_size"] == 4
    assert observer_distributed["statistics"] == "global_rank_order_fsum"
    result["observer_plan_bytes"] = _plan_bytes(observer._auto_precision_plan)

    # In-group rank wording: only the second subgroup has a group rank that differs from the
    # global rank, so its error must name both.
    failing = _TpModel(runtime, weights).to(torch.bfloat16).eval()
    if rank == members[1]:
      failing._is_cached = True
    _install_cpu_native()
    failure = None
    try:
      quantize(failing, _observer_config(_module_calibrator(inputs.contiguous()), budget=0.6))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    result["rank_message"] = str(failure)
  return result


def _worker_malformed_tp_group(rank: int, out_dir: Path) -> dict:
  """A rank-1-only malformed runtime.tp_group fails symmetrically instead of hanging."""

  from types import SimpleNamespace

  from cache_dit.quantization import quantize

  del out_dir
  result: dict = {}
  with _GlooGroup(timeout=30) as group:
    assert group.world_size == 2
    runtime = _tp_runtime()
    weights = _tp_weights(seed=717)
    model = _TpModel(runtime, weights).to(torch.bfloat16).eval()
    if rank == 1:
      model.to_q.runtime = SimpleNamespace(tp_group=None, tp_size=2, tp_rank=1)
    _install_cpu_native()
    failure = None
    try:
      quantize(model, _fixed_config(high="float8_per_row", budget=0.6))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    message = str(failure)
    assert "S0-bootstrap" in message, message
    assert "tp_group" in message, message
    assert "rank 1" in message, message
    result["bootstrap_error"] = message
    result["model_untouched"] = type(model.to_q.linear).__name__ == "Linear"
  return result


def _worker_mixed_topology(rank: int, out_dir: Path) -> dict:
  """Half the world resolves a native TP subgroup while the other half stays on the world group."""

  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import TPGroupRuntime
  from cache_dit.quantization import quantize

  del out_dir
  result: dict = {}
  with _GlooGroup(timeout=30) as group:
    assert group.world_size == 4
    first = dist.new_group([0, 1])
    dist.new_group([2, 3])
    if rank < 2:
      runtime = TPGroupRuntime(first)
      weights = _tp_weights(seed=2024, dim=8)
      _install_cpu_native()
      model = _TpModel(runtime, weights).to(torch.bfloat16).eval()
    else:
      _install_cpu_native()
      model = _oracle_model(seed=5150)
    failure = None
    try:
      quantize(model, _fixed_config(high="float8_per_row", budget=0.6))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    message = str(failure)
    assert "S0-bootstrap" in message, message
    assert "GroupResolutionMismatch" in message, message
    result["mixed_topology_error"] = message
  return result


def _worker_world_spanning_tp_mixture(rank: int, out_dir: Path) -> dict:
  """Rank 0 wraps a TP group equal to the world group while rank 1 has no wrappers at all."""

  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import TPGroupRuntime
  from cache_dit.quantization import quantize

  del out_dir
  result: dict = {}
  with _GlooGroup(timeout=30) as group:
    assert group.world_size == 2
    first = dist.new_group([0, 1])
    _install_cpu_native()
    if rank == 0:
      runtime = TPGroupRuntime(first)
      model = _TpModel(runtime, _tp_weights(seed=2024, dim=8)).to(torch.bfloat16).eval()
    else:
      model = _oracle_model(seed=5150)
    failure = None
    try:
      quantize(model, _fixed_config(high="float8_per_row", budget=0.6))
    except BaseException as exc:
      failure = exc
    assert isinstance(failure, RuntimeError), failure
    message = str(failure)
    assert "S0-bootstrap" in message, message
    assert "GroupResolutionMismatch" in message, message
    result["spanning_tp_mixture_error"] = message
  return result


class _GradientFakeLinear(nn.Module):
  """CPU low-precision stand-in that keeps the packed fields gradient fingerprinting needs."""

  def __init__(self, linear: nn.Linear, tag: str) -> None:
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    self.tag = tag
    self.weight = nn.Parameter((linear.weight.detach().float() * 0.97).to(linear.weight.dtype),
                               requires_grad=False)
    self.bias = (None if linear.bias is None else nn.Parameter(
      (linear.bias.detach().float() * 0.97).to(linear.bias.dtype), requires_grad=False))
    raw = linear.weight.detach().to("cpu").contiguous().reshape(-1)
    raw = raw.view(torch.uint8).clone()
    self.register_buffer("qweight", raw, persistent=False)
    self.register_buffer("wscales",
                         torch.tensor([raw.numel() % 251, 11], dtype=torch.uint8),
                         persistent=False)
    self.register_buffer("wglobal_scales",
                         torch.tensor([0.97], dtype=torch.float32),
                         persistent=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.linear(hidden, self.weight, self.bias)


def _install_gradient_cpu_native(*, patch=None) -> dict[str, int]:
  """Replace the native low/high builds with gradient-capable CPU stand-ins."""

  from cache_dit.quantization import precision_plan
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp8 import linear as fp8_linear_mod

  def _set(target, name: str, value) -> None:
    if patch is not None:
      patch(target, name, value)
    else:
      setattr(target, name, value)

  calls = {"fp4": 0, "fp8": 0}
  _set(precision_plan, "_check_cuda_gate", lambda _types: None)
  _set(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  _set(torch.cuda, "is_available", lambda: True)
  _set(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  _set(torch.cuda, "is_current_stream_capturing", lambda: False)

  def _fp4(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del cls, quantize_device, weight_scale_search
    calls["fp4"] += 1
    return _GradientFakeLinear(linear, "fp4")

  def _fp8(cls, linear, mode, *, quantize_device=None):
    del cls, quantize_device
    calls["fp8"] += 1
    return _GradientFakeLinear(linear, "fp8:" + mode)

  _set(NVFP4Linear, "from_linear", classmethod(_fp4))
  _set(fp8_linear_mod.QW8A8Linear, "from_linear", classmethod(_fp8))
  return calls


def _gradient_config(calibration_fn, *, budget: float = 0.4):
  from cache_dit.quantization import QuantizeConfig

  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        auto_precision={
                          "policy": "gradient",
                          "high_quant_type": "float8_per_row",
                          "budget_ratio": budget,
                          "calibration_fn": calibration_fn,
                        })


def _worker_gradient(rank: int, out_dir: Path) -> dict:
  """Two-rank gradient rejection, topology-checked replay and identical broadcast plans.

  Gradient generation measures one plain root forward, so it is single-rank only: at world size two
  it must fail symmetrically in S0 before any mutation and without calling the calibration callback.
  A plan generated at world size one (here, before the process group exists) records that topology,
  so replaying it over two ranks is a topology mismatch that fails on every rank; a plan generated
  for the active topology replays on every rank with one byte-identical plan and no calibration
  callback.
  """

  import torch.distributed as dist

  from cache_dit.quantization import QuantizeConfig, quantize
  from cache_dit.quantization import auto_precision as auto_precision_mod
  from cache_dit.quantization import auto_precision_gradient
  from cache_dit.quantization.auto_precision_plan import dump_auto_precision_plan

  result: dict = {}
  _install_gradient_cpu_native()
  inputs = torch.randn(4, 8, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(31))

  def calibration_fn(module=None, phase=None):
    phases.append(phase)
    module(inputs)

  phases: list[str] = []
  single_rank = _oracle_model(seed=8080)
  quantize(single_rank, _gradient_config(calibration_fn, budget=0.4))
  single_plan = single_rank._auto_precision_plan
  assert single_plan["topology"] == {"world_size": 1}
  assert phases == ["reference", "quantized", "reference_grad"]
  single_path = out_dir / f"gradient_plan_world_size_1_rank{rank}.json"
  dump_auto_precision_plan(single_path, single_plan)
  result["single_rank_plan_topology"] = single_plan["topology"]

  with _GlooGroup() as group:
    assert group.world_size == 2
    dist.barrier()
    shared_single_rank_plan = out_dir / "gradient_plan_world_size_1_rank0.json"
    assert shared_single_rank_plan.exists()

    model = _oracle_model(seed=8080)
    before = _model_state(model)
    phases.clear()
    error = None
    try:
      quantize(model, _gradient_config(calibration_fn, budget=0.4))
    except BaseException as exc:
      error = {"type": type(exc).__name__, "message": str(exc)}
    result["gradient_error"] = error
    result["gradient_phases"] = list(phases)
    result["gradient_unchanged"] = _model_state(model) == before
    result["gradient_plan_attached"] = hasattr(model, "_auto_precision_plan")
    assert error is not None and not phases, "gradient generation must fail before calibration"

    def _forbid(*_args, **_kwargs):
      raise AssertionError("replay must not run any calibration callback")

    saved = (auto_precision_gradient.run_gradient_calibration, auto_precision_mod._stage_calibrate)
    auto_precision_gradient.run_gradient_calibration = _forbid
    auto_precision_mod._stage_calibrate = _forbid
    try:
      mismatch_model = _oracle_model(seed=8080)
      mismatch_before = _model_state(mismatch_model)
      mismatch_error = None
      try:
        quantize(
          mismatch_model,
          QuantizeConfig(backend="cache_dit",
                         quant_type="nvfp4",
                         regional_quantize=False,
                         auto_precision={
                           "policy": "replay",
                           "plan_path": str(shared_single_rank_plan),
                         }))
      except BaseException as exc:
        mismatch_error = {"type": type(exc).__name__, "message": str(exc)}
      result["mismatch_error"] = mismatch_error
      result["mismatch_unchanged"] = _model_state(mismatch_model) == mismatch_before

      compatible = _oracle_model(seed=8080)
      quantize(compatible, _fixed_config(high="float8_per_row", budget=0.4))
      plan = compatible._auto_precision_plan
      assert plan["topology"] == {"world_size": 2}
      plan_path = out_dir / f"plan_rank{rank}.json"
      dump_auto_precision_plan(plan_path, plan)
      assert _plan_bytes(plan) == _plan_bytes(json.loads(plan_path.read_text(encoding="utf-8")))

      reads: list[int] = []
      original_load = auto_precision_mod.load_auto_precision_plan

      def _spy(path):
        reads.append(int(rank))
        return original_load(path)

      auto_precision_mod.load_auto_precision_plan = _spy
      try:
        replay_model = _oracle_model(seed=8080)
        quantize(
          replay_model,
          QuantizeConfig(backend="cache_dit",
                         quant_type="nvfp4",
                         regional_quantize=False,
                         auto_precision={
                           "policy": "replay",
                           "plan_path": str(plan_path),
                         }))
      finally:
        auto_precision_mod.load_auto_precision_plan = original_load
      result["compatible_plan_bytes"] = _plan_bytes(plan)
      result["replay_plan_bytes"] = _plan_bytes(replay_model._auto_precision_plan)
      result["replay_plan_matches"] = replay_model._auto_precision_plan == plan
      result["plan_reads"] = reads
    finally:
      auto_precision_gradient.run_gradient_calibration, auto_precision_mod._stage_calibrate = saved
    dist.barrier()
  return result


_CASES = {
  "statistics_oracle": _worker_statistics_oracle,
  "gradient": _worker_gradient,
  "stage_failures": _worker_stage_failures,
  "native_tp": _worker_native_tp,
  "native_tp_rejections": _worker_native_tp_rejections,
  "legacy_dtensor": _worker_legacy_dtensor,
  "context_parallel": _worker_context_parallel,
  "save_load_replay": _worker_save_load_replay,
  "two_tp_subgroups": _worker_two_tp_subgroups,
  "mixed_topology": _worker_mixed_topology,
  "world_spanning_tp_mixture": _worker_world_spanning_tp_mixture,
  "malformed_tp_group": _worker_malformed_tp_group,
}


def _worker_main(argv: list[str]) -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--case", required=True)
  parser.add_argument("--out-dir", required=True)
  args = parser.parse_args(argv)
  out_dir = Path(args.out_dir)
  worker = _CASES[args.case]
  rank = _env_rank()
  result = worker(rank, out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / f"rank{rank}.json").write_text(json.dumps(result, sort_keys=True, indent=2),
                                            encoding="utf-8")
  print(f"[rank{rank}] case {args.case} ok", flush=True)
  return 0


def test_auto_precision_gradient_two_rank_rejection_and_topology_checked_replay(
    tmp_path: Path) -> None:
  """Gradient generation fails symmetrically at world size two and replays only on its topology."""

  results = _run_case(tmp_path, "gradient")
  assert results[0]["single_rank_plan_topology"] == {"world_size": 1}
  assert results[1]["single_rank_plan_topology"] == {"world_size": 1}
  for rank in (0, 1):
    assert results[rank]["gradient_phases"] == [], results[rank]["gradient_phases"]
    assert results[rank]["gradient_unchanged"] is True
    assert results[rank]["gradient_plan_attached"] is False
  assert results[0]["gradient_error"]["type"] == results[1]["gradient_error"]["type"]
  assert results[0]["gradient_error"]["message"] == results[1]["gradient_error"]["message"]
  message = results[0]["gradient_error"]["message"]
  assert "stage S0" in message, message
  assert "single-rank" in message and "world_size=2" in message, message

  for rank in (0, 1):
    assert results[rank]["mismatch_unchanged"] is True
  assert results[0]["mismatch_error"]["type"] == results[1]["mismatch_error"]["type"]
  assert results[0]["mismatch_error"]["message"] == results[1]["mismatch_error"]["message"]
  assert results[0]["mismatch_error"]["type"] == "SymmetricStageError"
  assert "topology" in results[0]["mismatch_error"]["message"]

  assert results[0]["compatible_plan_bytes"] == results[1]["compatible_plan_bytes"]
  assert results[0]["replay_plan_bytes"] == results[0]["compatible_plan_bytes"]
  assert results[1]["replay_plan_bytes"] == results[0]["compatible_plan_bytes"]
  assert results[0]["replay_plan_matches"] and results[1]["replay_plan_matches"]
  assert results[0]["plan_reads"] == [0] and results[1]["plan_reads"] == []


def test_auto_precision_world_size_one_initialized_group_skips_collectives(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  """An initialized world-size-1 group never issues a collective and matches a no-PG run."""

  import torch.distributed as dist

  from cache_dit.quantization import quantize

  if not (dist.is_available() and dist.is_gloo_available()):
    _skip_or_fail("torch.distributed Gloo is unavailable")
  _install_cpu_native(patch=lambda *args, **kwargs: monkeypatch.setattr(*args, **kwargs))
  inputs = torch.randn(4, 8, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(23))
  calibrate = _module_calibrator(inputs)

  plain_fixed = _oracle_model(seed=1717)
  quantize(plain_fixed, _fixed_config(high="float8_per_row", budget=0.4))
  plain_fixed_plan = _plan_bytes(plain_fixed._auto_precision_plan)
  plain_observer = _oracle_model(seed=1717)
  quantize(plain_observer, _observer_config(calibrate, budget=0.4))
  plain_observer_plan = _plan_bytes(plain_observer._auto_precision_plan)

  def _forbid(name: str):

    def _boom(*_args, **_kwargs):
      raise AssertionError(f"world-size-1 auto_precision called dist.{name}")

    return _boom

  dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
  try:
    for name in ("all_gather_object", "broadcast_object_list", "gather_object",
                 "scatter_object_list", "all_reduce", "all_gather", "broadcast", "barrier"):
      monkeypatch.setattr(dist, name, _forbid(name))
    model_fixed = _oracle_model(seed=1717)
    quantize(model_fixed, _fixed_config(high="float8_per_row", budget=0.4))
    assert _plan_bytes(model_fixed._auto_precision_plan) == plain_fixed_plan
    report = model_fixed._auto_precision_result
    assert report["distributed"]["world_size"] == 1
    assert report["distributed"]["group_size"] == 1
    assert report["distributed"]["statistics"] == "not_measured"
    assert report["distributed"]["reduction"] == "none"
    model_observer = _oracle_model(seed=1717)
    quantize(model_observer, _observer_config(calibrate, budget=0.4))
    assert _plan_bytes(model_observer._auto_precision_plan) == plain_observer_plan
    observer_report = model_observer._auto_precision_result
    assert observer_report["distributed"]["statistics"] == "local"
    assert observer_report["distributed"]["reduction"] == "none"
  finally:
    if dist.is_initialized():
      dist.destroy_process_group()


def test_auto_precision_two_rank_statistics_oracle_and_third_selection(tmp_path: Path) -> None:
  """Asymmetric raw statistics reduce into the documented global oracle and change selection."""

  results = _run_case(tmp_path, "statistics_oracle")
  assert results[0]["local_selected"] == ["mix.to_a"], results[0]["local_selected"]
  assert results[1]["local_selected"] == ["mix.to_c"], results[1]["local_selected"]
  assert results[0]["global_selected"] == ["mix.to_b"], results[0]["global_selected"]
  assert results[1]["global_selected"] == ["mix.to_b"], results[1]["global_selected"]
  assert results[0]["plan_bytes"] == results[1]["plan_bytes"]
  assert results[0]["report"] == results[1]["report"]
  assert results[0]["local_scores"] != results[1]["local_scores"]


def test_auto_precision_two_rank_stage_failures_are_symmetric(tmp_path: Path) -> None:
  """Rank-1-only failures raise the same error everywhere, before forward, with rollback."""

  results = _run_case(tmp_path, "stage_failures")
  for key in ("preflight_error", "fingerprint_error", "quant_type_error", "budget_error",
              "s5_error"):
    assert results[0][key]["message"] == results[1][key]["message"], key
    assert results[0][key]["type"] == results[1][key]["type"], key
  assert "rank 1" in results[0]["preflight_error"]["message"]
  assert "cache v1 is live" in results[0]["preflight_error"]["message"]
  assert "fingerprint" in results[0]["fingerprint_error"]["message"]
  assert "fingerprint" in results[0]["quant_type_error"]["message"]
  assert "run-config fingerprint" in results[0]["budget_error"]["message"]
  assert "stage S0" in results[0]["quant_type_error"]["message"]
  assert "stage S0" in results[0]["budget_error"]["message"]
  assert "stage S5" in results[0]["s5_error"]["message"]
  assert results[0]["s5_error"]["fp4_calls"] >= 1
  # Rank 1 raises inside its first FP8 conversion; rank 0 converts exactly the one selected layer.
  assert results[1]["s5_error"]["fp8_calls"] == 1
  assert results[0]["s5_error"]["fp8_calls"] == 1


def test_auto_precision_native_tp_two_rank_plans_and_oracle(tmp_path: Path) -> None:
  """Real two-rank native TP fixed and observer paths agree across ranks and with TP1."""

  results = _run_case(tmp_path, "native_tp")
  assert results[0]["fixed_plan_bytes"] == results[1]["fixed_plan_bytes"]
  assert results[0]["observer_plan_bytes"] == results[1]["observer_plan_bytes"]
  assert results[0]["fixed_summary"] == results[1]["fixed_summary"]
  assert results[0]["observer_semantics"] == results[1]["observer_semantics"]
  assert results[0]["tp2_matches_tp1"] and results[1]["tp2_matches_tp1"]
  assert results[0]["quantized_forward_finite"] and results[1]["quantized_forward_finite"]
  stats0 = results[0]["local_stats"]
  stats1 = results[1]["local_stats"]
  assert set(stats0) == set(stats1) and stats0
  differences = [
    name for name in stats0
    if not math.isclose(stats0[name]["sse"], stats1[name]["sse"], rel_tol=1e-6)
  ]
  assert differences, "expected different pre-reduction rank statistics"
  for key in ("tampered_shard_mode_error", "tampered_tp_size_error"):
    assert results[0][key] == results[1][key], key
    assert "metadata changed" in results[0][key]


def test_auto_precision_native_tp_surfaces_fail_closed_symmetrically(tmp_path: Path) -> None:
  """SP, pre-quantized, overlap and invalid geometry surfaces fail before forward on both ranks."""

  results = _run_case(tmp_path, "native_tp_rejections")
  for key in ("shard_seq_error", "prequantized_error", "overlap_error", "geometry_error"):
    assert results[0][key] == results[1][key], key
  assert "shard_seq" in results[0]["shard_seq_error"]
  assert "pre-quantized" in results[0]["prequantized_error"]
  assert "overlap" in results[0]["overlap_error"].lower()
  assert "full_in_features" in results[0]["geometry_error"]


def test_auto_precision_legacy_dtensor_two_rank(tmp_path: Path) -> None:
  """Legacy DTensor fixed/observer/replay run real forwards; BF16 high layers fail closed."""

  results = _run_case(tmp_path, "legacy_dtensor")
  assert results[0]["fixed_plan_bytes"] == results[1]["fixed_plan_bytes"]
  assert results[0]["observer_plan_bytes"] == results[1]["observer_plan_bytes"]
  assert results[0]["replay_plan_bytes"] == results[0]["fixed_plan_bytes"]
  assert results[1]["replay_plan_bytes"] == results[0]["fixed_plan_bytes"]
  assert results[0]["fixed_modules"] == results[1]["fixed_modules"]
  assert set(results[0]["fixed_modules"].values()) == {"_FakeShardLinear"}
  assert results[0]["fixed_tags"] == results[1]["fixed_tags"]
  assert set(results[0]["fixed_tags"].values()) == {"fp4", "fp8"}
  assert results[0]["observer_tags"] == results[1]["observer_tags"]
  assert results[0]["observer_forward_finite"] and results[1]["observer_forward_finite"]
  assert results[0]["all_low_plan_bytes"] == results[1]["all_low_plan_bytes"]
  assert results[0]["all_low_observer_plan_bytes"] == results[1]["all_low_observer_plan_bytes"]
  assert set(results[0]["all_low_tags"].values()) == {"fp4"}
  for rank in (0, 1):
    layout = results[rank]["fixed_layout_before"]
    assert all(entry["mesh_size"] == 2 for entry in layout.values())
    assert all(entry["shard_dims"] == [0] for entry in layout.values())
    assert all(entry["replicate"] == [False] for entry in layout.values())
    assert all(entry["mesh_ranks"] == [0, 1] for entry in layout.values())
    assert all(entry["shape"] == [8, 8] for entry in layout.values())
    assert results[rank]["rollback_layout"] == layout
    assert "row_shard_unmeasurable" in results[rank]["row_observer_error"]
    assert "replicate_shard_unmeasurable" in results[rank]["replicate_observer_error"]
    for key in ("bf16_fixed_error", "bf16_observer_error", "bf16_replay_error",
                "replicate_bf16_error"):
      assert "BF16" in results[rank][key], (key, results[rank][key])
    assert results[rank]["bf16_fixed_error"] == results[0]["bf16_fixed_error"]
    assert results[rank]["bf16_observer_error"] == results[0]["bf16_observer_error"]
    assert results[rank]["replicate_bf16_error"] == results[0]["replicate_bf16_error"]


def test_auto_precision_context_parallel_two_rank(tmp_path: Path) -> None:
  """Token-disjoint CP statistics reduce; any CP gather surface fails closed for live observers."""

  results = _run_case(tmp_path, "context_parallel")
  assert results[0]["cp_plan_bytes"] == results[1]["cp_plan_bytes"]
  assert results[0]["cp_scores"] == results[1]["cp_scores"]
  assert results[0]["non_linear_gather_error"] == results[1]["non_linear_gather_error"]
  assert results[0]["gathered_surface_error"] == results[1]["gathered_surface_error"]
  assert "output-gather hook" in results[0]["gathered_surface_error"]
  assert "output-gather hook" in results[0]["non_linear_gather_error"]
  assert results[0]["no_mesh_cp_size"] == results[1]["no_mesh_cp_size"] == 1
  assert results[0]["fixed_with_gather"] == results[1]["fixed_with_gather"]


def test_auto_precision_two_rank_plan_persistence_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Both ranks persist byte-identical plans; only rank 0 reads the replay plan file."""

  results = _run_case(tmp_path, "save_load_replay")
  assert results[0]["plan_bytes"] == results[1]["plan_bytes"]
  assert results[0]["report_bytes"] == results[1]["report_bytes"]
  assert results[0]["replay_plan_bytes"] == results[0]["plan_bytes"]
  assert results[1]["replay_plan_bytes"] == results[0]["plan_bytes"]
  assert results[0]["plan_reads"] == [0]
  assert results[1]["plan_reads"] == []

  # The two-rank plan must stay fail-closed in a world-size-1 replay.
  from cache_dit.quantization import QuantizeConfig, quantize

  plan_path = tmp_path / "save_load_replay" / "plan_rank0.json"
  assert plan_path.exists()
  _install_cpu_native(patch=lambda *args, **kwargs: monkeypatch.setattr(*args, **kwargs))
  plan = json.loads(plan_path.read_text(encoding="utf-8"))
  cls = _OracleMix
  plan["model"]["class"] = f"{cls.__module__}:{cls.__qualname__}"
  retargeted = tmp_path / "retargeted_plan.json"
  retargeted.write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")
  model = _oracle_model(seed=6060)
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          auto_precision={
                            "policy": "replay",
                            "plan_path": str(retargeted)
                          })
  with pytest.raises(ValueError, match="topology"):
    quantize(model, config)


def test_auto_precision_two_tp_subgroups_in_world_of_four(tmp_path: Path) -> None:
  """Two TP2 subgroups inside a world of four: group source, sizes and in-group rank wording."""

  results = _run_case(tmp_path, "two_tp_subgroups", nproc=4)
  for rank in range(4):
    assert results[rank]["world_size"] == 4
    assert results[rank]["group_size"] == 2
  assert results[0]["group_members"] == results[1]["group_members"] == [0, 1]
  assert results[2]["group_members"] == results[3]["group_members"] == [2, 3]
  # Each subgroup adopts the plan built by its own rank 0, never the other subgroup's.
  assert results[0]["fixed_plan_bytes"] == results[1]["fixed_plan_bytes"]
  assert results[2]["fixed_plan_bytes"] == results[3]["fixed_plan_bytes"]
  assert results[0]["fixed_plan_bytes"] != results[2]["fixed_plan_bytes"]
  assert results[0]["observer_plan_bytes"] == results[1]["observer_plan_bytes"]
  assert results[2]["observer_plan_bytes"] == results[3]["observer_plan_bytes"]
  assert results[0]["observer_plan_bytes"] != results[2]["observer_plan_bytes"]
  # In-group rank wording: identical inside a group; only the second group renames its rank.
  assert results[0]["rank_message"] == results[1]["rank_message"]
  assert results[2]["rank_message"] == results[3]["rank_message"]
  assert "rank 1:" in results[0]["rank_message"]
  assert "global rank" not in results[0]["rank_message"]
  assert "rank 1 (global rank 3)" in results[2]["rank_message"]
  # A planning group smaller than the world group warns every world rank.
  assert results[0]["bootstrap_warning"] == results[1]["bootstrap_warning"]
  assert results[2]["bootstrap_warning"] == results[3]["bootstrap_warning"]
  assert results[0]["bootstrap_warning"] != results[2]["bootstrap_warning"]
  assert "S0-bootstrap" in results[0]["bootstrap_warning"]
  assert "[0, 1]" in results[0]["bootstrap_warning"]
  assert "[2, 3]" in results[2]["bootstrap_warning"]


def test_auto_precision_malformed_tp_group_fails_symmetrically(tmp_path: Path) -> None:
  """A rank-1-only malformed runtime.tp_group fails on both ranks inside the S0 bootstrap."""

  results = _run_case(tmp_path, "malformed_tp_group", timeout=300)
  assert results[0]["bootstrap_error"] == results[1]["bootstrap_error"]
  assert "S0-bootstrap" in results[0]["bootstrap_error"]
  assert "tp_group" in results[0]["bootstrap_error"]
  assert "rank 1" in results[0]["bootstrap_error"]
  assert results[0]["model_untouched"] and results[1]["model_untouched"]


def test_auto_precision_single_rank_shards_stay_additive() -> None:
  """A replicate or shard layout that no rank splits measures the full output, not a partial."""

  from cache_dit.quantization.auto_precision import _measurement_semantics
  from cache_dit.quantization.precision_plan import LayerMeta

  def _meta(shard_mode: str | None, tp_size: int) -> LayerMeta:
    return LayerMeta(full_name="mix.to_a",
                     candidate_names=("mix.to_a", ),
                     num_params=64,
                     leaf_name="to_a",
                     parent_path="mix",
                     shard_mode=shard_mode,
                     tp_size=tp_size)

  assert _measurement_semantics(_meta("replicate", 1)) == "additive"
  assert _measurement_semantics(_meta("rowwise", 1)) == "additive"
  assert _measurement_semantics(_meta(None, 1)) == "additive"
  assert _measurement_semantics(_meta("colwise", 2)) == "additive"
  assert _measurement_semantics(_meta("rowwise", 2)) == "row_partial_heuristic"
  assert _measurement_semantics(_meta("replicate", 2)) == "replicated"


def test_auto_precision_accept_selection_requires_matching_low_type(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """A broadcast plan whose low type differs from the local config is refused before adoption."""

  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.auto_precision import _accept_selection, _TpSurface
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.precision_plan import collect_auto_meta

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr("cache_dit.quantization.precision_plan._check_cuda_gate", lambda *_a: None)

  model = _OracleMix()
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  metas = collect_auto_meta(model, config, "nvfp4", "float8_per_row")
  surface = _TpSurface(tp_mode="unsharded", native_wrappers=(), cp_size=1, cp_hook_owners=())
  payload = {
    "plan": {
      "low_quant_type": "float8_per_block",
      "high_layers": {},
      "low_layers": {},
    },
    "report": {
      "high_layers": {},
      "low_layers": {},
    },
  }
  with pytest.raises(ValueError, match="does not match the locally configured base type"):
    _accept_selection(model, payload, metas, surface, config=config)
  assert not hasattr(model, "_auto_precision_plan")


def test_auto_precision_group_partition_problems() -> None:
  """Only a complete, disjoint partition of the world ranks into subgroups is accepted."""

  from cache_dit.quantization.auto_precision_distributed import _group_partition_problems

  world = (0, 1, 2, 3)
  world_only = [{
    "rank": rank,
    "native_tp": False,
    "group_name": None,
    "members": None
  } for rank in world]
  assert _group_partition_problems(world_only, world) == []
  subgroups = [
    {
      "rank": 0,
      "native_tp": True,
      "group_name": "1",
      "members": [0, 1]
    },
    {
      "rank": 1,
      "native_tp": True,
      "group_name": "1",
      "members": [0, 1]
    },
    {
      "rank": 2,
      "native_tp": True,
      "group_name": "2",
      "members": [2, 3]
    },
    {
      "rank": 3,
      "native_tp": True,
      "group_name": "2",
      "members": [2, 3]
    },
  ]
  assert _group_partition_problems(subgroups, world) == []

  # A native TP group spanning the whole world group stays native: collapsing it into the world
  # group would accept a peer that plans on the world group while this rank plans on the TP group.
  spanning = [
    {
      "rank": 0,
      "native_tp": True,
      "group_name": "1",
      "members": [0, 1]
    },
    {
      "rank": 1,
      "native_tp": True,
      "group_name": "1",
      "members": [0, 1]
    },
  ]
  assert _group_partition_problems(spanning, (0, 1)) == []
  unordered_members = [dict(spanning[0], members=[1, 0]), dict(spanning[1], members=[0, 1])]
  assert _group_partition_problems(unordered_members, (0, 1)) == []
  spanning_renamed = [dict(spanning[0]), dict(spanning[1], group_name="2")]
  problems = _group_partition_problems(spanning_renamed, (0, 1))
  assert any("report different group names" in problem for problem in problems), problems
  spanning_mixture = [
    spanning[0],
    {
      "rank": 1,
      "native_tp": False,
      "group_name": None,
      "members": None
    },
  ]
  problems = _group_partition_problems(spanning_mixture, (0, 1))
  assert problems and "stay on the world group" in problems[0], problems
  assert problems[0].startswith("ranks [0] resolve a native TP subgroup"), problems

  incomplete = [
    {
      "rank": 0,
      "native_tp": True,
      "group_name": None,
      "members": None
    },
    spanning[1],
  ]
  problems = _group_partition_problems(incomplete, (0, 1))
  assert any("without a group name and member list" in problem for problem in problems), problems

  mixed = [
    subgroups[0],
    subgroups[1],
    {
      "rank": 2,
      "native_tp": False,
      "group_name": None,
      "members": None
    },
    {
      "rank": 3,
      "native_tp": False,
      "group_name": None,
      "members": None
    },
  ]
  problems = _group_partition_problems(mixed, world)
  assert problems and "stay on the world group" in problems[0]
  assert "[0, 1]" in problems[0] and "[2, 3]" in problems[0]

  renamed = [dict(entry) for entry in subgroups]
  renamed[1]["group_name"] = "other"
  problems = _group_partition_problems(renamed, world)
  assert any("report different group names" in problem for problem in problems), problems

  overlapping = [
    {
      "rank": 0,
      "native_tp": True,
      "group_name": "a",
      "members": [0, 1]
    },
    {
      "rank": 1,
      "native_tp": True,
      "group_name": "a",
      "members": [0, 1]
    },
    {
      "rank": 2,
      "native_tp": True,
      "group_name": "b",
      "members": [1, 2]
    },
    {
      "rank": 3,
      "native_tp": True,
      "group_name": "b",
      "members": [1, 2]
    },
  ]
  problems = _group_partition_problems(overlapping, world)
  assert any("only the members of a group may report it" in problem for problem in problems)
  assert any("resolve more than one planning group" in problem for problem in problems)
  assert any("leaving" in problem for problem in problems), problems


def test_auto_precision_mixed_world_and_subgroup_resolution_fails_symmetrically(
    tmp_path: Path) -> None:
  """Ranks split between a TP subgroup and the world group fail together, not at PG timeout."""

  results = _run_case(tmp_path, "mixed_topology", nproc=4)
  for rank in range(1, 4):
    assert results[rank]["mixed_topology_error"] == results[0]["mixed_topology_error"], rank
  message = results[0]["mixed_topology_error"]
  assert "stay on the world group" in message
  assert "[0, 1]" in message and "[2, 3]" in message


def test_auto_precision_world_spanning_tp_subgroup_is_not_the_world_group(tmp_path: Path) -> None:
  """A TP subgroup equal to the world group is native, so a mixed world of two fails together."""

  results = _run_case(tmp_path, "world_spanning_tp_mixture", timeout=300)
  assert results[0]["spanning_tp_mixture_error"] == results[1]["spanning_tp_mixture_error"]
  message = results[0]["spanning_tp_mixture_error"]
  assert "GroupResolutionMismatch" in message
  assert "ranks [0] resolve a native TP subgroup" in message
  assert "ranks [1] stay on the world group" in message


if __name__ == "__main__":
  sys.exit(_worker_main(sys.argv[1:]))
