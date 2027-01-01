"""Zero-native-layer auto-precision modules must not advertise `_is_quantized`."""

import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
from torch import nn

from cache_dit import DBCacheConfig, ParallelismConfig, enable_cache
from cache_dit.caching.block_adapters import BlockAdapter
from cache_dit.quantization import QuantizeConfig, quantize
from cache_dit.quantization.auto_precision_plan import (
  dump_auto_precision_plan,
  load_auto_precision_plan,
  validate_auto_precision_plan,
)
from cache_dit.quantization.auto_precision_replay import replay_auto_precision
from cache_dit.quantization.auto_precision_transaction import AutoPrecisionTransaction
from cache_dit.quantization.precision_plan import set_mixed_metadata
from cache_dit.utils import check_quantized, has_quantized_modules


class _ToyBlock(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.attn = nn.Module()
    for name in ("to_q", "to_k", "to_v", "to_out"):
      setattr(self.attn, name, nn.Linear(dim, dim, bias=(name == "to_q")))
    self.fc1 = nn.Linear(dim, dim * 2, bias=False)
    self.fc2 = nn.Linear(dim * 2, dim, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
    attn = self.attn.to_out(attn)
    return hidden + attn + self.fc2(torch.nn.functional.gelu(self.fc1(hidden)))


class _ToyModel(nn.Module):

  def __init__(self, dim: int = 8) -> None:
    super().__init__()
    self.blocks = nn.ModuleList([_ToyBlock(dim), _ToyBlock(dim)])
    self.proj_out = nn.Linear(dim, dim, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    for block in self.blocks:
      hidden = block(hidden)
    return self.proj_out(hidden)


def _fresh_model(state: dict[str, torch.Tensor]) -> _ToyModel:
  model = _ToyModel().to(torch.bfloat16).eval()
  model.load_state_dict(state)
  return model


def _exact_config(plan: dict) -> QuantizeConfig:
  report = plan.get("report") or {}
  excludes = report.get("exclude_layers")
  execution = report.get("execution") or {}
  return QuantizeConfig(backend="cache_dit",
                        quant_type=plan["low_quant_type"],
                        regional_quantize=False,
                        exclude_layers=(list(excludes) if isinstance(excludes, list) else None),
                        fp4_kwargs=dict(plan.get("fp4_kwargs") or {}) or None,
                        fp8_fused_mlp=bool(execution.get("fp8_fused_mlp", False)),
                        fp4_fused_mlp=bool(execution.get("fp4_fused_mlp", False)),
                        auto_precision={
                          "policy": "replay",
                          "plan_path": "in-memory.json",
                        })


def test_set_mixed_metadata_matrix_and_stale_cleanup() -> None:
  """Zero native layers clear root quantization metadata; non-empty layers keep it."""
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)

  module = nn.Module()
  module.fc = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
  set_mixed_metadata(module, config, [], {}, [], {})
  assert module._is_quantized is False
  for attr in ("_quantize_config", "_quantize_type", "_exclude_layers", "_fp8_quantized_layers",
               "_fp8_skipped_layers", "_fp4_quantized_layers", "_fp4_skipped_layers"):
    assert not hasattr(module, attr), attr
  assert BlockAdapter.is_quantized(module) is False
  assert check_quantized(module) is False
  assert has_quantized_modules(module) is False

  stale_config = object()
  module._quantize_config = stale_config
  module._quantize_type = "nvfp4"
  module._exclude_layers = ["stale"]
  module._fp8_quantized_layers = ("stale.fp8", )
  module._fp8_skipped_layers = {"stale.fp8": "reason"}
  module._fp4_quantized_layers = ("stale.fp4", )
  module._fp4_skipped_layers = {"stale.fp4": "reason"}
  module._is_quantized = True
  set_mixed_metadata(module, config, [], {}, [], {})
  assert type(module._is_quantized) is bool and module._is_quantized is False
  for attr in ("_quantize_config", "_quantize_type", "_exclude_layers", "_fp8_quantized_layers",
               "_fp8_skipped_layers", "_fp4_quantized_layers", "_fp4_skipped_layers"):
    assert not hasattr(module, attr), attr
  set_mixed_metadata(module, config, [], {}, [], {})
  assert module._is_quantized is False

  fp8_module = nn.Module()
  fp8_module.fc = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
  set_mixed_metadata(fp8_module, config, ["fc"], {"fc": "skip"}, [], {})
  assert fp8_module._is_quantized is True
  assert fp8_module._quantize_config is config
  assert fp8_module._quantize_type == "nvfp4"
  assert fp8_module._exclude_layers == list(config.exclude_layers or [])
  assert fp8_module._fp8_quantized_layers == ("fc", )
  assert fp8_module._fp8_skipped_layers == {"fc": "skip"}
  assert not hasattr(fp8_module, "_fp4_quantized_layers")
  assert BlockAdapter.is_quantized(fp8_module) is True
  assert check_quantized(fp8_module) is True

  fp4_module = nn.Module()
  fp4_module.fc = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
  set_mixed_metadata(fp4_module, config, [], {}, ["fc"], {})
  assert fp4_module._is_quantized is True
  assert fp4_module._fp4_quantized_layers == ("fc", )
  assert not hasattr(fp4_module, "_fp8_quantized_layers")
  assert fp4_module._quantize_config is config


def test_auto_precision_all_bf16_zero_layers_full_path(monkeypatch: pytest.MonkeyPatch,
                                                       tmp_path: Path) -> None:
  """A 100% BF16 fixed_role plan leaves plain Linear layers unquantized and replayable."""
  from tests.quantization.test_ap_fused_prov import _install_cpu_native

  _install_cpu_native(monkeypatch)
  torch.manual_seed(19)
  base = _ToyModel().to(torch.bfloat16).eval()
  state = {name: value.detach().clone() for name, value in base.state_dict().items()}
  inputs = torch.randn(2, 8, dtype=torch.bfloat16)

  all_bf16 = _fresh_model(state)
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": "bf16",
                            "budget_ratio": 1.0,
                          })
  quantize(all_bf16, config)
  plan = json.loads(json.dumps(all_bf16._auto_precision_plan))
  assert plan["high_layers"]
  assert plan["low_layers"] == {}
  assert set(plan["high_layers"].values()) == {"bf16"}
  assert all(
    type(module) is nn.Linear for module in all_bf16.modules() if isinstance(module, nn.Linear))
  assert not hasattr(all_bf16, "_fp8_quantized_layers")
  assert not hasattr(all_bf16, "_fp4_quantized_layers")
  assert all_bf16._is_quantized is False
  for attr in ("_quantize_config", "_quantize_type", "_exclude_layers"):
    assert not hasattr(all_bf16, attr), attr
  assert BlockAdapter.is_quantized(all_bf16) is False
  assert check_quantized(all_bf16) is False
  assert has_quantized_modules(all_bf16) is False
  assert all_bf16._auto_precision_result["policy"] == "fixed_role"
  assert all_bf16._auto_precision_result["high_layers"] == plan["high_layers"]

  plan_path = tmp_path / "all_bf16_plan.json"
  dump_auto_precision_plan(plan_path, plan)
  loaded = load_auto_precision_plan(plan_path)
  replay_config = _exact_config(loaded)
  validate_auto_precision_plan(all_bf16, replay_config, loaded)

  replayed = _fresh_model(state)
  replay_auto_precision(replayed, replay_config, plan=loaded)
  assert replayed._is_quantized is False
  assert not hasattr(replayed, "_quantize_config")
  for attr in ("_quantize_type", "_exclude_layers", "_fp8_quantized_layers",
               "_fp4_quantized_layers"):
    assert not hasattr(replayed, attr), attr
  assert all(
    type(module) is nn.Linear for module in replayed.modules() if isinstance(module, nn.Linear))
  assert replayed._auto_precision_plan == loaded
  assert replayed._auto_precision_result["low_layers"] == {}
  with torch.no_grad():
    assert torch.equal(all_bf16(inputs), replayed(inputs))

  mixed = _fresh_model(state)
  mixed_config = QuantizeConfig(backend="cache_dit",
                                quant_type="nvfp4",
                                regional_quantize=False,
                                auto_precision={
                                  "policy": "fixed_role",
                                  "high_quant_type": "float8_per_row",
                                  "budget_ratio": 0.5,
                                })
  quantize(mixed, mixed_config)
  assert mixed._is_quantized is True
  assert mixed._quantize_config.quant_type == "nvfp4"
  assert mixed._quantize_type == "nvfp4"
  assert len(mixed._fp8_quantized_layers) > 0
  assert len(mixed._fp4_quantized_layers) > 0
  assert BlockAdapter.is_quantized(mixed) is True
  assert has_quantized_modules(mixed) is True

  all_low = _fresh_model(state)
  quantize(all_low, QuantizeConfig(backend="cache_dit", quant_type="nvfp4",
                                   regional_quantize=False))
  assert all_low._is_quantized is True
  assert all_low._quantize_type == "nvfp4"
  assert len(all_low._fp4_quantized_layers) > 0


def test_transaction_rollback_restores_old_and_missing_root_attributes(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Transaction snapshots restore root metadata across Option A deletions."""
  from tests.quantization.test_ap_fused_prov import _install_cpu_native

  _install_cpu_native(monkeypatch)
  torch.manual_seed(23)
  base = _ToyModel().to(torch.bfloat16).eval()
  state = {name: value.detach().clone() for name, value in base.state_dict().items()}
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)
  names = ["blocks.0.attn.to_q", "blocks.0.attn.to_k"]

  fresh = _fresh_model(state)
  transaction = AutoPrecisionTransaction(fresh, names)
  set_mixed_metadata(fresh, config, [], {}, [], {})
  assert fresh._is_quantized is False and not hasattr(fresh, "_quantize_config")
  transaction.rollback()
  for attr in ("_is_quantized", "_quantize_config", "_quantize_type", "_exclude_layers"):
    assert not hasattr(fresh, attr), attr

  stale_config = QuantizeConfig(backend="cache_dit",
                                quant_type="float8_per_row",
                                regional_quantize=False)
  stale = _fresh_model(state)
  stale._is_quantized = True
  stale._quantize_config = stale_config
  stale._quantize_type = "float8_per_row"
  stale._exclude_layers = ["kept"]
  stale_transaction = AutoPrecisionTransaction(stale, names)
  set_mixed_metadata(stale, config, [], {}, [], {})
  assert stale._is_quantized is False and not hasattr(stale, "_quantize_config")
  stale_transaction.rollback()
  assert stale._is_quantized is True
  assert stale._quantize_config is stale_config
  assert stale._quantize_type == "float8_per_row"
  assert stale._exclude_layers == ["kept"]


def test_evaluate_auto_precision_plans_zero_layer_config_fallback(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """The velocity evaluator tolerates a zero-layer candidate without config metadata."""
  from cache_dit.quantization import evaluate_auto_precision_plans
  from tests.quantization.test_ap_fused_prov import _install_cpu_native

  _install_cpu_native(monkeypatch)
  torch.manual_seed(29)
  base = _ToyModel().to(torch.bfloat16).eval()
  state = {name: value.detach().clone() for name, value in base.state_dict().items()}
  inputs = [{"hidden": torch.randn(2, 8, dtype=torch.bfloat16)}]

  def builder() -> _ToyModel:
    return _fresh_model(state)

  report = evaluate_auto_precision_plans(
    builder,
    candidates=[
      {
        "name": "zero_bf16",
        "kind": "fixed_role",
        "budget_ratio": 1.0,
        "high_quant_type": "bf16",
      },
      {
        "name": "mixed",
        "kind": "fixed_role",
        "budget_ratio": 0.5,
        "high_quant_type": "float8_per_row",
      },
    ],
    inputs=inputs,
    quant_type="nvfp4",
    include_baselines=False,
  )
  json.dumps(report, allow_nan=False)
  rows = {row["name"]: row for row in report["rows"]}
  assert rows["zero_bf16"]["kind"] == "fixed_role"
  assert rows["zero_bf16"]["config"]["quant_type"] == "nvfp4"
  assert rows["zero_bf16"]["config"]["exclude_layers"] == []
  assert rows["mixed"]["selected_layer_count"] > 0
  assert rows["zero_bf16"]["selected_layer_count"] > 0


def _build_tiny_flux():
  from diffusers import FluxTransformer2DModel

  torch.manual_seed(0)
  return FluxTransformer2DModel(
    patch_size=1,
    in_channels=4,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=4,
    joint_attention_dim=8,
    pooled_projection_dim=8,
    axes_dims_rope=[2, 2, 4],
  ).eval()


def _flux_inputs():
  generator = torch.Generator().manual_seed(3)
  return {
    "hidden_states": torch.randn(1, 8, 4, generator=generator),
    "encoder_hidden_states": torch.randn(1, 8, 8, generator=generator),
    "pooled_projections": torch.randn(1, 8, generator=generator),
    "timestep": torch.tensor([1.0]),
    "img_ids": torch.zeros(8, 3),
    "txt_ids": torch.zeros(8, 3),
    "return_dict": False,
  }


def test_cache_enable_zero_layer_matches_plain_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
  """Enabling v2 cache on a 0-layer all-BF16 module matches a plain BF16 module."""
  from tests.quantization.test_ap_fused_prov import _install_cpu_native

  _install_cpu_native(monkeypatch)
  reference = _build_tiny_flux().to(torch.bfloat16).eval()
  state = {name: value.detach().clone() for name, value in reference.state_dict().items()}
  plain = _build_tiny_flux().to(torch.bfloat16).eval()
  plain.load_state_dict(state)
  zero = _build_tiny_flux().to(torch.bfloat16).eval()
  zero.load_state_dict(state)
  quantize(
    zero,
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   regional_quantize=False,
                   auto_precision={
                     "policy": "fixed_role",
                     "high_quant_type": "bf16",
                     "budget_ratio": 1.0,
                   }))
  assert zero._is_quantized is False
  assert not hasattr(zero, "_quantize_config")
  assert BlockAdapter.is_quantized(zero) is False
  assert has_quantized_modules(zero) is False
  cache_config = DBCacheConfig(mode="v2",
                               Fn_compute_blocks=1,
                               Bn_compute_blocks=1,
                               max_warmup_steps=0,
                               max_cached_steps=-1,
                               residual_diff_threshold=0.05)
  enable_cache(plain, cache_config=cache_config)
  enable_cache(zero, cache_config=cache_config)
  try:
    inputs = {
      key: (value.to(torch.bfloat16) if isinstance(value, torch.Tensor) else value)
      for key, value in _flux_inputs().items()
    }
    with torch.no_grad():
      plain_out = plain(**inputs)[0].clone()
      zero_out = zero(**inputs)[0].clone()
    assert torch.equal(plain_out, zero_out)
    assert BlockAdapter.is_quantized(zero) is False
  finally:
    from cache_dit import disable_cache

    disable_cache(plain)
    disable_cache(zero)


def _tp2_worker(rank: int, world_size: int, rendezvous: str, mode: str, out_path: str) -> None:
  import torch.distributed as dist
  from unittest.mock import patch

  torch.set_num_threads(1)
  dist.init_process_group("gloo",
                          init_method=f"file://{rendezvous}",
                          rank=rank,
                          world_size=world_size,
                          timeout=timedelta(seconds=90))
  try:
    from tests.quantization.test_ap_fused_prov import _install_cpu_native

    mpatch = pytest.MonkeyPatch()
    _install_cpu_native(mpatch)
    model = _build_tiny_flux().to(torch.bfloat16).eval()
    inputs = {
      key: (value.to(torch.bfloat16) if isinstance(value, torch.Tensor) else value)
      for key, value in _flux_inputs().items()
    }
    with torch.no_grad():
      baseline = model(**inputs)[0].clone()
    if mode == "zero":
      quantize(
        model,
        QuantizeConfig(backend="cache_dit",
                       quant_type="nvfp4",
                       regional_quantize=False,
                       auto_precision={
                         "policy": "fixed_role",
                         "high_quant_type": "bf16",
                         "budget_ratio": 1.0,
                       }))
      assert model._is_quantized is False
      assert not hasattr(model, "_quantize_config")
    cpu = torch.device("cpu")
    with (patch.object(torch.accelerator, "current_accelerator", return_value=cpu),
          patch.object(torch._C, "_get_accelerator", return_value=cpu)):
      enable_cache(model, parallelism_config=ParallelismConfig(tp_size=2))
      with torch.no_grad():
        output = model(**inputs)[0].clone()
      assert torch.allclose(output.float(), baseline.float(), rtol=1e-2, atol=1e-2)
      from cache_dit.distributed.dispatch import remove_parallelism_stats
      remove_parallelism_stats(model)
      weight = model.transformer_blocks[0].attn.to_q.weight
      assert type(weight) is torch.nn.Parameter, type(weight)
      assert not hasattr(model, "_quantize_config")
    mpatch.undo()
    torch.save(output, f"{out_path}.rank{rank}")
    dist.barrier()
  finally:
    dist.destroy_process_group()
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(0)


def test_tp2_zero_layer_module_matches_plain_bf16_and_teardown(tmp_path: Path) -> None:
  """TP2 wrapping and teardown treat a 0-layer all-BF16 module like plain BF16."""
  import torch.multiprocessing as mp

  outputs = {}
  for mode in ("plain", "zero"):
    rendezvous = str(tmp_path / f"tp2-{mode}-rendezvous")
    out_path = str(tmp_path / f"tp2-{mode}.pt")
    mp.spawn(_tp2_worker, args=(2, rendezvous, mode, out_path), nprocs=2, join=True)
    outputs[mode] = [torch.load(f"{out_path}.rank{rank}", weights_only=True) for rank in range(2)]
  for rank in range(2):
    assert torch.equal(outputs["plain"][rank], outputs["zero"][rank])
