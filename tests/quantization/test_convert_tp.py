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


@pytest.mark.parametrize("extra", [
  "uaa=true",
  "uaqkv=true",
  "rotate=allgather",
  "ring_convert_to_fp32=true",
  "vae=true",
  "tp_overlap=true",
])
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


def test_native_shard_dequantize_nvfp4_and_fused_mlp_skip(monkeypatch: pytest.MonkeyPatch) -> None:
  """Cover padded bias crop in dequantize_native_weights, NVFP4ShardLinear, and fused-MLP skip."""
  from types import SimpleNamespace

  import torch.distributed as dist
  import torch.distributed.tensor as dtensor_mod

  from cache_dit.kernels.fp8 import fp8_quantize_torch
  from cache_dit.quantization.fp4 import linear as fp4_linear_mod
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.passes import apply_fused_mlp_passes as apply_fp4_passes
  from cache_dit.quantization.fp8.dtensor import QW8A8ShardLinear
  from cache_dit.quantization.fp8.linear import QW8A8Linear
  from cache_dit.quantization.fp8.passes import apply_fused_mlp_passes as apply_fp8_passes
  from cache_dit.quantization.native_shard import (
    NVFP4ShardLinear,
    dequantize_native_weights,
    requantize_native_shards,
  )
  from cache_dit.quantization.shard import TpShardLinearMixin

  # 1. dequantize_native_weights crops padded bias channels back to out_features.
  fp8_layer = QW8A8Linear(256, 17, "per_row", bias=True)
  w = torch.zeros(fp8_layer.qweight.shape, dtype=torch.bfloat16)
  w[:17, :256] = 1
  fp8_layer.qweight, fp8_layer.wscales = fp8_quantize_torch(w, mode="per_row", is_weight=True)
  fp8_layer.bias.data.fill_(-123)
  fp8_layer.bias.data[:17].copy_(torch.arange(17, dtype=torch.bfloat16) + 8)
  fp8_seq = torch.nn.Sequential(fp8_layer)
  assert dequantize_native_weights(fp8_seq) == 1
  torch.testing.assert_close(fp8_seq[0].bias,
                             torch.arange(17, dtype=torch.bfloat16) + 8,
                             rtol=0,
                             atol=0)

  # 2. requantize_native_shards builds NVFP4ShardLinear for tp>1 and plain NVFP4Linear for tp==1.
  group = object()
  mesh2 = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 1, get_group=lambda: group)
  mesh1 = SimpleNamespace(size=lambda: 1, get_local_rank=lambda: 0, get_group=lambda: group)

  class _FakeDTensor:

    def __init__(self, tensor: torch.Tensor, mesh: object, dim: int) -> None:
      self._t = tensor
      self.device_mesh = mesh
      self.placements = (SimpleNamespace(is_shard=lambda d=None: d is None or d == dim,
                                         is_replicate=lambda: False), )
      self.dtype = tensor.dtype

    def to_local(self) -> torch.Tensor:
      return self._t

  def _fake_from_linear(cls: type[NVFP4Linear], linear: torch.nn.Linear) -> NVFP4Linear:
    mod = cls(linear.in_features, linear.out_features, bias=linear.bias is not None)
    if linear.bias is not None:
      mod.bias.data.fill_(-999)
      mod.bias.data[:linear.out_features].copy_(linear.bias.detach())
    return mod

  row_dense = torch.nn.Linear(12, 5, bias=True, dtype=torch.bfloat16)
  row_dense._parameters["weight"] = _FakeDTensor(  # type: ignore[assignment]
    torch.ones(5, 6, dtype=torch.bfloat16), mesh2, 1)
  row_dense._parameters["bias"] = _FakeDTensor(  # type: ignore[assignment]
    torch.arange(5, dtype=torch.bfloat16) + 1, mesh2, 1)
  col_dense = torch.nn.Linear(8, 10, bias=False, dtype=torch.bfloat16)
  col_dense._parameters["weight"] = _FakeDTensor(  # type: ignore[assignment]
    torch.ones(5, 8, dtype=torch.bfloat16), mesh2, 0)
  tp1_dense = torch.nn.Linear(8, 5, bias=False, dtype=torch.bfloat16)
  tp1_dense._parameters["weight"] = _FakeDTensor(  # type: ignore[assignment]
    torch.ones(5, 8, dtype=torch.bfloat16), mesh1, 1)
  model = torch.nn.Module()
  for name, sub in (("row", row_dense), ("col", col_dense), ("tp1", tp1_dense)):
    sub._cache_dit_native_kind = "fp4"
    model.add_module(name, sub)
  model._tp_layer_style_flags = {"col": (False, True)}

  monkeypatch.setattr(dtensor_mod, "DTensor", _FakeDTensor)
  monkeypatch.setattr(NVFP4Linear, "from_linear", classmethod(_fake_from_linear))
  assert requantize_native_shards(model) == 3
  assert isinstance(model.row, NVFP4ShardLinear) and isinstance(model.col, NVFP4ShardLinear)
  assert isinstance(model.tp1, NVFP4Linear) and not isinstance(model.tp1, TpShardLinearMixin)

  orig_bias = model.row.bias
  monkeypatch.setattr(fp4_linear_mod, "fp4_quantize", lambda flat:
                      (flat, torch.ones(1), torch.ones(flat.shape[0])))

  def _fake_fp4_gemm(qx: torch.Tensor, qweight: torch.Tensor, *_a, bias=None, **_kw):
    assert bias is None and model.row.bias is orig_bias
    out = torch.zeros(qx.shape[0], qweight.shape[0], dtype=torch.bfloat16)
    out[:, :5] = qx[:, :6].sum(dim=-1, keepdim=True)
    return out

  monkeypatch.setattr(fp4_linear_mod, "fp4_gemm", _fake_fp4_gemm)
  monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: t.mul_(2))
  x_full = torch.cat([
    torch.ones(2, 3, 6, dtype=torch.bfloat16),
    torch.full((2, 3, 6), 2.0, dtype=torch.bfloat16),
  ],
                     dim=-1)
  expected = torch.full((2, 3, 5), 24.0, dtype=torch.bfloat16) + orig_bias[:5]
  torch.testing.assert_close(model.row(x_full), expected, rtol=0, atol=0)

  monkeypatch.setattr(
    fp4_linear_mod,
    "fp4_gemm",
    lambda qx, qw, *_a, **_kw: torch.full((qx.shape[0], qw.shape[0]), 3.0, dtype=torch.bfloat16),
  )
  monkeypatch.setattr(
    dist,
    "all_gather",
    lambda parts, t, group=None: [buf.copy_(t + idx) for idx, buf in enumerate(parts)],
  )
  col_out = model.col(torch.ones(2, 8, dtype=torch.bfloat16))
  assert col_out.shape == (2, 10) and col_out[0, 0] == 3.0 and col_out[0, 5] == 4.0

  # 3. Fused MLP passes skip TP shard subclasses (both FP8 and NVFP4).
  class GELU(torch.nn.Module):

    def __init__(self, proj: torch.nn.Module) -> None:
      super().__init__()
      self.proj, self.approximate = proj, "none"

  class FeedForward(torch.nn.Module):

    def __init__(self, fc1: torch.nn.Module, fc2: torch.nn.Module) -> None:
      super().__init__()
      self.net = torch.nn.ModuleList([GELU(fc1), torch.nn.Dropout(0.0), fc2])

  fp8_ff = FeedForward(QW8A8ShardLinear(16, 32, bias=False), QW8A8ShardLinear(32, 16, bias=False))
  fp4_ff = FeedForward(NVFP4ShardLinear(16, 32, bias=False), NVFP4ShardLinear(32, 16, bias=False))
  assert apply_fp8_passes(fp8_ff) == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}
  assert apply_fp4_passes(fp4_ff) == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}
