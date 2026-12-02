"""Convert-time TP baking: CLI resolution, per-rank layout and degree validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from cache_dit.quantization.converter import _get_args
from cache_dit.quantization.serialization import (
  _assign_state_entries,
  _check_shard_shape,
  component_checkpoint_dir,
  load_quantized_pipeline_components,
)


def _argv(tmp_path: Path, *extra: str) -> list[str]:
  return ["/org/model", "--quantize-config", "nvfp4", "--save-dir", str(tmp_path / "out"), *extra]


def test_convert_accepts_tp_degree(tmp_path: Path) -> None:
  args = _get_args(_argv(tmp_path, "--parallel-config", "tp=2"))
  assert args.tp_size == 2
  assert args.parallel_type == "tp"


def test_convert_defaults_to_single_process(tmp_path: Path) -> None:
  args = _get_args(_argv(tmp_path))
  assert args.tp_size == 1
  assert args.parallel_type is None


def test_convert_rejects_context_parallel(tmp_path: Path) -> None:
  with pytest.raises(SystemExit):
    _get_args(_argv(tmp_path, "--parallel-config", "ulysses=2"))


@pytest.mark.parametrize(
  "extra", ["uaa=true", "uaqkv=true", "rotate=allgather", "ring_convert_to_fp32=true", "vae=true"])
def test_convert_rejects_runtime_only_parallel_keys(tmp_path: Path, extra: str) -> None:
  with pytest.raises(SystemExit):
    _get_args(_argv(tmp_path, "--parallel-config", f"tp=2,{extra}"))


def test_convert_rejects_native_tp(tmp_path: Path) -> None:
  argv = [
    "/org/model", "--quantize-config", "backend=cache_dit,nvfp4", "--save-dir",
    str(tmp_path / "out"), "--parallel-config", "tp=2"
  ]
  with pytest.raises(SystemExit):
    _get_args(argv)


def test_convert_rejects_non_nvfp4_tp(tmp_path: Path) -> None:
  argv = [
    "/org/model", "--quantize-config", "float8_per_row", "--save-dir",
    str(tmp_path / "out"), "--parallel-config", "tp=2"
  ]
  with pytest.raises(SystemExit):
    _get_args(argv)


def test_component_dir_layout_uses_tp_and_rank(tmp_path: Path) -> None:
  path = component_checkpoint_dir(tmp_path, "transformer", 2, 1)
  assert path.relative_to(tmp_path).as_posix() == "cache_dit_quant/transformer/tp2/rank1"
  assert not path.exists()


class _TinySharded(torch.nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.proj = torch.nn.Linear(8, 4, bias=True)


def _plan(mode: str, tp_size: int = 2) -> dict:
  return {"tp_size": tp_size, "layers": {"proj": {"mode": mode}}, "attrs": []}


def test_shard_shape_check_matches_the_recorded_plan() -> None:
  module = _TinySharded()
  _check_shard_shape(module, _plan("col"), "proj.weight", torch.empty(2, 8))
  _check_shard_shape(module, _plan("col"), "proj.bias", torch.empty(2))
  _check_shard_shape(module, _plan("row"), "proj.weight", torch.empty(4, 4))
  _check_shard_shape(module, _plan("row"), "proj.bias", torch.empty(4))
  _check_shard_shape(module, _plan("replicate"), "proj.weight", torch.empty(4, 8))
  # Layers outside the plan are quantized whole and stay unsharded.
  _check_shard_shape(module, {"tp_size": 2, "layers": {}}, "proj.weight", torch.empty(4, 8))


@pytest.mark.parametrize("mode,shape", [("col", (4, 8)), ("row", (4, 8)), ("col", (2, 4))])
def test_shard_shape_check_rejects_mismatched_shards(mode: str, shape: tuple) -> None:
  with pytest.raises(ValueError, match="but the recorded plan"):
    _check_shard_shape(_TinySharded(), _plan(mode), "proj.weight", torch.empty(*shape))


def test_assign_state_entries_uses_the_recorded_plan() -> None:
  module = _TinySharded()
  state = {"proj.weight": torch.zeros(2, 8), "proj.bias": torch.zeros(2)}
  _assign_state_entries(module, state, _plan("col"))
  assert tuple(module.proj.weight.shape) == (2, 8)
  assert tuple(module.proj.bias.shape) == (2, )
  with pytest.raises(ValueError, match="but the recorded plan"):
    _assign_state_entries(_TinySharded(), {
      "proj.weight": torch.zeros(4, 8),
      "proj.bias": torch.zeros(4)
    }, _plan("col"))


class _FakeMesh:
  """Mesh stub for plan replay checks that never reach a collective."""

  def __init__(self, size: int) -> None:
    self._size = size

  def size(self) -> int:
    return self._size

  def get_local_rank(self) -> int:
    return 0


def _replay_plan(**overrides) -> dict:
  plan = {"tp_size": 2, "layers": {}, "attrs": [], "classes": {}}
  plan.update(overrides)
  return plan


def test_apply_tp_plan_replays_attrs_once() -> None:
  from cache_dit.quantization.presharded import apply_tp_plan

  module = _TinySharded()
  module.heads = 8
  plan = _replay_plan(attrs=[["", "heads", 2]])
  assert apply_tp_plan(module, plan, _FakeMesh(2)) == 0
  assert module.heads == 4
  assert apply_tp_plan(module, plan, _FakeMesh(2)) == 0
  assert module.heads == 4


def test_apply_tp_plan_rejects_replaced_modules() -> None:
  from cache_dit.quantization.presharded import apply_tp_plan

  plan = _replay_plan(classes={"": "_TinySharded", "proj": "DistributedLinear"})
  with pytest.raises(ValueError, match="replaces modules"):
    apply_tp_plan(_TinySharded(), plan, _FakeMesh(2))


def test_apply_tp_plan_rejects_a_non_linear_layer() -> None:
  from cache_dit.quantization.presharded import apply_tp_plan

  module = torch.nn.Module()
  module.add_module("proj", torch.nn.Conv2d(2, 2, 1))
  plan = _replay_plan(layers={"proj": {"mode": "col"}})
  with pytest.raises(ValueError, match="records a sharded layer"):
    apply_tp_plan(module, plan, _FakeMesh(2))


def test_apply_tp_plan_rejects_an_invalid_attr_division() -> None:
  from cache_dit.quantization.presharded import apply_tp_plan

  module = _TinySharded()
  module.heads = 7
  plan = _replay_plan(attrs=[["", "heads", 2]])
  with pytest.raises(ValueError, match="divides .* by 2"):
    apply_tp_plan(module, plan, _FakeMesh(2))


def test_apply_tp_plan_rejects_a_different_mesh() -> None:
  from cache_dit.quantization.presharded import apply_tp_plan

  module = _TinySharded()
  with pytest.raises(ValueError, match="runtime mesh is"):
    apply_tp_plan(module, _replay_plan(), _FakeMesh(4))
  module._cache_dit_tp_plan_applied = True
  with pytest.raises(ValueError, match="Reload the checkpoint"):
    apply_tp_plan(module, _replay_plan(), _FakeMesh(4))


def test_collector_records_layer_plans() -> None:
  from torch.distributed.tensor.parallel import ColwiseParallel

  from cache_dit.quantization.presharded import TpPlanCollector

  transformer = torch.nn.Module()
  block = torch.nn.Module()
  block.add_module("attn", torch.nn.Linear(4, 4))
  transformer.add_module("block", block)
  collector = TpPlanCollector(transformer)
  applied = 0

  def parallelize_module(module, device_mesh=None, parallelize_plan=None, **kwargs):
    nonlocal applied
    applied += 1

  wrapped = collector._wrap_parallelize(parallelize_module)
  wrapped(block, parallelize_plan={"attn": ColwiseParallel()})
  assert applied == 1
  plan = collector.plan(transformer, 2)
  assert plan["layers"]["block.attn"]["mode"] == "col"
  assert plan["classes"]["block.attn"] == "Linear"


def test_check_no_dtensor_shards_accepts_plain_weights() -> None:
  from cache_dit.quantization.presharded import check_no_dtensor_shards

  check_no_dtensor_shards(_TinySharded())


def test_restore_fused_mlp_forwards_undoes_patches() -> None:
  """Densifying a fused-MLP native checkpoint must drop the patches that hold old modules."""

  from cache_dit.quantization.native_shard import _restore_fused_mlp_forwards

  block = torch.nn.Module()
  block_forward = block.forward
  block.forward = lambda x: x * 0
  block._fp8_original_forward = block_forward
  gelu = torch.nn.GELU()
  gelu_forward = gelu.forward
  gelu.forward = lambda x: x
  gelu._fp8_original_forward = gelu_forward
  root = torch.nn.Module()
  root.add_module("block", block)
  root.add_module("gelu", gelu)
  root._fp8_fused_mlp_targets = {"gelu_mlp": 1}

  assert _restore_fused_mlp_forwards(root) == 2
  assert not hasattr(root, "_fp8_fused_mlp_targets")
  assert not hasattr(block, "_fp8_original_forward")
  assert not hasattr(gelu, "_fp8_original_forward")
  torch.testing.assert_close(gelu(torch.tensor([-1.0])),
                             torch.nn.functional.gelu(torch.tensor([-1.0])))


def test_tp_checkpoint_rejects_degree_mismatch(tmp_path: Path) -> None:
  checkpoint = tmp_path / "checkpoint"
  checkpoint.mkdir()
  manifest = {
    "format": "cache_dit_quantized_pipeline",
    "version": 1,
    "pipeline_class": "test:TinyPipeline",
    "source_model": "unit-test/source",
    "tp_size": 2,
    "components": {
      "transformer": {
        "class": "test:TinyTransformer",
        "config": "cache_dit_quant/transformer/config.json",
        "manifest": "cache_dit_quant/transformer/tp2/rank0/component_manifest.json",
        "serialization": "torchao",
        "tp_sharded": True,
      }
    },
  }
  (checkpoint / "quant_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
  with pytest.raises(ValueError, match="converted for tp=2"):
    load_quantized_pipeline_components(checkpoint, tp_size=4)
