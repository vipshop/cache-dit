"""Real single-GPU SM120 coverage for ``policy="gradient"`` (AP-6).

The gradient state machine only supports single-rank, non-fused native FP8/NVFP4 calibration, so
these cases run the public ``cache_dit.quantize`` entry point on one physical sm120 device with the
real native kernels: three measured phases, a plan/report that validate and replay bit-exactly
without any callback, and the recorded consistency and memory report.

Pin the device with ``CUDA_VISIBLE_DEVICES``; ``CACHE_DIT_AP6_GPU`` selects the visible index for
the skip message and ``CACHE_DIT_AP6_REPORT_DIR`` persists the per-case measurements.
"""

import json
import os
import weakref
from pathlib import Path

import pytest
import torch
from torch import nn

from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization import quantize

_REPORT_ENV = "CACHE_DIT_AP6_REPORT_DIR"


def _require_sm120() -> None:
  """Skip unless this lane has one sm120 device and the compiled cache-dit extension."""

  if not torch.cuda.is_available():
    pytest.skip("the gradient lane needs CUDA")
  if tuple(torch.cuda.get_device_capability()) != (12, 0):
    pytest.skip("this lane quantizes with cache-dit native FP8/NVFP4, which needs an sm120 device")
  from cache_dit.kernels import cuda_ext_is_available

  if not cuda_ext_is_available():
    pytest.skip("cache-dit native quantization needs the compiled CUDA extension")


class _GradientBlock(nn.Module):

  def __init__(self, dim: int) -> None:
    super().__init__()
    self.to_q = nn.Linear(dim, dim, bias=True)
    self.to_k = nn.Linear(dim, dim, bias=False)
    self.to_out = nn.Linear(dim, dim, bias=True)
    self.ff_in = nn.Linear(dim, dim * 2, bias=False)
    self.ff_out = nn.Linear(dim * 2, dim, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    attn = self.to_q(hidden) + self.to_k(hidden)
    return hidden + self.to_out(attn) + self.ff_out(torch.nn.functional.gelu(self.ff_in(hidden)))


class _GradientModel(nn.Module):

  def __init__(self, dim: int = 128) -> None:
    super().__init__()
    self.blocks = nn.ModuleList([_GradientBlock(dim), _GradientBlock(dim)])
    self.proj_out = nn.Linear(dim, dim, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    for block in self.blocks:
      hidden = block(hidden)
    return self.proj_out(hidden)


def _build(seed: int, dim: int = 128):
  """Build one BF16 model plus its device inputs; identical seeds give identical weights."""

  torch.manual_seed(seed)
  model = _GradientModel(dim).cuda().to(torch.bfloat16).eval()
  inputs = torch.randn(4, dim, dtype=torch.bfloat16, device="cuda")
  return model, inputs


@pytest.mark.parametrize(("low", "high", "allocator"), [
  ("nvfp4", "float8_per_row", "score"),
  ("nvfp4", "float8_per_row", "density"),
  ("float8_per_row", "nvfp4", "score"),
  ("float8_per_row", "nvfp4", "density"),
])
def test_auto_precision_gradient_real_sm120_public_entry_point(tmp_path: Path, low: str, high: str,
                                                               allocator: str) -> None:
  """A real single-GPU SM120 gradient run saves and replays bit-exactly."""

  from cache_dit.quantization import auto_precision
  from cache_dit.quantization.auto_precision_plan import (
    dump_auto_precision_plan,
    load_auto_precision_plan,
  )

  _require_sm120()
  model, inputs = _build(seed=1234)
  phases: list[str] = []

  def calibration_fn(module=None, phase=None):
    phases.append(phase)
    module(inputs)

  config = QuantizeConfig(backend="cache_dit",
                          quant_type=low,
                          regional_quantize=False,
                          auto_precision={
                            "policy": "gradient",
                            "high_quant_type": high,
                            "budget_ratio": 0.5,
                            "allocator": allocator,
                            "calibration_fn": calibration_fn,
                          })
  quantize(model, config)
  assert phases == ["reference", "quantized", "reference_grad"]
  report = model._auto_precision_result
  plan = model._auto_precision_plan
  gradient = report["gradient"]
  assert report["policy"] == "gradient"
  assert report["allocator"] == allocator
  assert gradient["gradient_steps"] == 1 and gradient["phase_forwards"] == 3
  assert gradient["signaled_steps"] == 1 and gradient["no_signal_steps"] == 0
  assert gradient["observed_layers"], "no candidate gradient was observed"
  assert len(gradient["layer_scores"]) == len(gradient["layer_observed_steps"])
  auto_precision._validate_plan_payload({"plan": plan, "report": report})
  assert set(report["high_layers"]) | set(report["low_layers"]) == set(plan["supported_low_layers"])
  assert set(report["high_layers"].values()) <= {high}
  assert set(report["low_layers"].values()) <= {low}
  for name in report["high_layers"]:
    assert type(model.get_submodule(name)).__name__ in ("NVFP4Linear", "QW8A8Linear"), name
  for name in report["low_layers"]:
    assert type(model.get_submodule(name)).__name__ in ("NVFP4Linear", "QW8A8Linear"), name
  assert gradient["host_stash"]["peak_bytes"] >= gradient["host_stash"]["weights_bytes"] > 0
  assert gradient["host_stash"]["limit_bytes"] is None
  peaks = gradient["device_peaks"]
  assert peaks["allocated_bytes"] > 0
  assert 0 < peaks["allocated_delta_bytes"] <= peaks["allocated_bytes"]
  assert peaks["allocated_delta_bytes"] <= peaks["reserved_bytes"]
  for phase, record in peaks["by_phase"].items():
    assert record["allocated_delta"] <= record["allocated"], phase
    assert record["allocated_delta"] <= peaks["allocated_delta_bytes"] + record["allocated"], phase
  assert gradient["saved_tensor_bytes"] > 0 and gradient["saved_tensor_pack_calls"] > 0
  assert "rss_bytes" in gradient["process_memory"]
  assert gradient["calibration_wall_seconds"] > 0.0
  assert all(parameter.grad is None for parameter in model.parameters())
  with torch.no_grad():
    expected = model(inputs)
  assert torch.isfinite(expected).all()

  path = tmp_path / f"gradient-{low}-{allocator}.json"
  dump_auto_precision_plan(str(path), plan)
  reloaded = load_auto_precision_plan(str(path))
  assert reloaded == plan

  def _forbidden(*_args, **_kwargs):
    raise AssertionError("gradient replay must not run any calibration callback")

  original = auto_precision._preflight_calibration_callback
  auto_precision._preflight_calibration_callback = _forbidden
  try:
    replay, replay_inputs = _build(seed=1234)
    assert torch.equal(inputs, replay_inputs)
    quantize(
      replay,
      QuantizeConfig(backend="cache_dit",
                     quant_type=low,
                     regional_quantize=False,
                     auto_precision={
                       "policy": "replay",
                       "plan_path": str(path),
                     }))
  finally:
    auto_precision._preflight_calibration_callback = original
  assert replay._auto_precision_plan == plan
  assert replay._auto_precision_result["gradient"] == gradient
  with torch.no_grad():
    actual = replay(replay_inputs)
  assert torch.equal(actual, expected), "replay of the gradient plan is not bit-exact"

  record = {
    "low": low,
    "high": high,
    "allocator": allocator,
    "device": torch.cuda.get_device_name(torch.cuda.current_device()),
    "high_layers": sorted(report["high_layers"]),
    "low_layers": sorted(report["low_layers"]),
    "consistency": gradient["consistency"],
    "consistency_action": gradient["consistency_action"],
    "layer_scores": gradient["layer_scores"],
    "layer_signed_benefits": gradient["layer_signed_benefits"],
    "host_stash": {
      key: value
      for key, value in gradient["host_stash"].items() if key != "components_by_stage"
    },
    "device_peaks": {
      key: value
      for key, value in gradient["device_peaks"].items() if key != "by_phase"
    },
    "process_memory": gradient["process_memory"],
    "saved_tensor_bytes": gradient["saved_tensor_bytes"],
    "calibration_wall_seconds": gradient["calibration_wall_seconds"],
    "replay_bit_exact": True,
  }
  report_dir = os.environ.get(_REPORT_ENV)
  if report_dir:
    destination = Path(report_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"sm120-{low}-{allocator}.json").write_text(
      json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def test_auto_precision_gradient_device_cap_charges_only_the_phase_delta(tmp_path: Path) -> None:
  """The device cap ignores allocator blocks cached before the phase and rejects a real overrun."""

  from cache_dit.quantization.auto_precision_gradient import GradientCalibrationError

  _require_sm120()
  sticky = torch.empty(1024 * 1024 * 1024, dtype=torch.uint8, device="cuda")
  del sticky
  torch.cuda.synchronize()
  reserved_before = torch.cuda.memory_reserved(torch.cuda.current_device())
  assert reserved_before >= 1 << 30, reserved_before

  model, inputs = _build(seed=4321)
  phases: list[str] = []

  def calibration_fn(module=None, phase=None):
    phases.append(phase)
    module(inputs)

  cap = 200 * 1024 * 1024
  quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   regional_quantize=False,
                   auto_precision={
                     "policy": "gradient",
                     "high_quant_type": "float8_per_row",
                     "budget_ratio": 0.5,
                     "calibration_fn": calibration_fn,
                     "gradient_max_device_bytes": cap,
                   }))
  assert phases == ["reference", "quantized", "reference_grad"]
  gradient = model._auto_precision_result["gradient"]
  peaks = gradient["device_peaks"]
  assert peaks["limit_bytes"] == cap
  assert peaks["reserved_bytes"] >= reserved_before - (1 << 30)
  assert 0 < peaks["allocated_delta_bytes"] <= cap, peaks
  assert peaks["allocated_bytes"] >= peaks["allocated_delta_bytes"]
  if os.environ.get(_REPORT_ENV):
    destination = Path(os.environ[_REPORT_ENV])
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "sm120-device-cap-sticky-reserved.json").write_text(json.dumps(
      {
        "reserved_before": reserved_before,
        "cap": cap,
        "host_stash_peak_bytes": gradient["host_stash"]["peak_bytes"],
        "device_peaks": {
          key: value
          for key, value in peaks.items() if key != "by_phase"
        },
        "consistent": gradient["consistency"],
      },
      indent=2,
      sort_keys=True,
      allow_nan=False) + "\n",
                                                                       encoding="utf-8")

  tight, tight_inputs = _build(seed=4322)
  before = {name: value.detach().clone() for name, value in tight.state_dict().items()}
  with torch.no_grad():
    expected = tight(tight_inputs).clone()
  tiny = 1 << 20
  with pytest.raises(GradientCalibrationError, match="gradient_max_device_bytes"):
    quantize(
      tight,
      QuantizeConfig(backend="cache_dit",
                     quant_type="nvfp4",
                     regional_quantize=False,
                     auto_precision={
                       "policy": "gradient",
                       "high_quant_type": "float8_per_row",
                       "budget_ratio": 0.5,
                       "calibration_fn": lambda module=None, phase=None: module(tight_inputs),
                       "gradient_max_device_bytes": tiny,
                     }))
  current = tight.state_dict()
  assert set(current) == set(before)
  assert all(torch.equal(before[name], current[name]) for name in before)
  assert all(parameter.grad is None for parameter in tight.parameters())
  assert type(tight.blocks[0].to_q) is nn.Linear and type(tight.proj_out) is nn.Linear
  assert not hasattr(tight, "_is_quantized")
  with torch.no_grad():
    assert torch.equal(tight(tight_inputs), expected)


def test_auto_precision_gradient_frees_prior_phase_tensors_cuda() -> None:
  """Real sm120 run releases non-graph phase outputs before reference_grad without score drift."""

  _require_sm120()

  def run_case(instrument: bool):
    # Use a token count comparable to 1024^2 latent patches so activation footprint is non-trivial.
    model, _ = _build(seed=9876)
    inputs = torch.randn(8, 512, 128, dtype=torch.bfloat16, device="cuda")
    candidate_names = [name for name, sub in model.named_modules() if type(sub) is nn.Linear]
    phase_refs: dict[str, list] = {"reference": [], "quantized": []}
    alive_at_grad: list[int] = []

    def calibration_fn(module=None, phase=None):
      if not instrument:
        module(inputs)
        return
      refs = phase_refs[phase] if phase in phase_refs else []
      targets = [module.get_submodule(name) for name in candidate_names]
      handles = [
        sub.register_forward_hook(lambda _m, _i, out, _refs=refs: _refs.append(weakref.ref(out))
                                  if isinstance(out, torch.Tensor) else None) for sub in targets
      ]
      if phase == "reference_grad":
        all_prior = phase_refs["reference"] + phase_refs["quantized"]
        alive_at_grad.append(sum(r() is not None for r in all_prior))
      try:
        module(inputs)
      finally:
        for handle in handles:
          handle.remove()

    config = QuantizeConfig(backend="cache_dit",
                            quant_type="nvfp4",
                            regional_quantize=False,
                            auto_precision={
                              "policy": "gradient",
                              "high_quant_type": "float8_per_row",
                              "budget_ratio": 0.5,
                              "allocator": "score",
                              "calibration_fn": calibration_fn,
                              "gradient_steps": 2,
                            })
    quantize(model, config)
    report = model._auto_precision_result
    return (report["high_layers"], report["low_layers"], report["gradient"]["layer_scores"],
            alive_at_grad, {
              phase: len(refs)
              for phase, refs in phase_refs.items()
            })

  clean_high, clean_low, clean_scores, _, _ = run_case(False)
  hook_high, hook_low, hook_scores, alive_at_grad, captured = run_case(True)
  assert hook_high == clean_high and hook_low == clean_low
  assert hook_scores == clean_scores
  assert captured["reference"] > 0 and captured["quantized"] > 0 and alive_at_grad == [0, 0]
