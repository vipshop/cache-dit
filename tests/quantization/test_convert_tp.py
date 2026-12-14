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
  # Uneven tp_size=3 matches local_chunk_bounds (ceil(4/3)=2, 2, 0).
  _check_shard_shape(module, _plan("col", tp_size=3), "proj.weight", torch.empty(2, 8), tp_rank=0)
  _check_shard_shape(module, _plan("col", tp_size=3), "proj.weight", torch.empty(2, 8), tp_rank=1)
  _check_shard_shape(module, _plan("col", tp_size=3), "proj.weight", torch.empty(0, 8), tp_rank=2)
  # Non-divisible fused_projections sums per-source local_chunk_bounds (3*3=9 on r0, 3*2=6 on r1).
  fused_plan = {
    "tp_size":
    2,
    "layers": {},
    "fused_projections": [{
      "target_path": "proj",
      "source_paths": ["q", "k", "v"],
      "mode": "col",
      "full_in_features": 8,
      "full_out_features": 15,
      "source_out_features": [5, 5, 5],
    }],
  }
  _check_shard_shape(module, fused_plan, "proj.weight", torch.empty(9, 8), tp_rank=0)
  _check_shard_shape(module, fused_plan, "proj.weight", torch.empty(6, 8), tp_rank=1)
  _check_shard_shape(module, fused_plan, "proj.bias", torch.empty(9), tp_rank=0)
  _check_shard_shape(module, fused_plan, "proj.bias", torch.empty(6), tp_rank=1)
  with pytest.raises(ValueError, match="expects \\(9, 8\\)"):
    _check_shard_shape(module, fused_plan, "proj.weight", torch.empty(8, 8), tp_rank=0)

  # SVDQ W4A4 TP checkpoint gather/shard explicitly rejects fused packed_blocks > 1.
  from types import SimpleNamespace
  from cache_dit.distributed.tp.layers import ColumnParallelLinear
  from cache_dit.distributed.tp.plans import ActivationLayout, LinearShardSpec
  from cache_dit.quantization.svdquant.ptq import (
    gather_tp_svdq_w4a4_state_dict,
    shard_tp_svdq_w4a4_state_dict,
  )

  packed_tp = ColumnParallelLinear(
    torch.nn.Linear(8, 8),
    SimpleNamespace(tp_size=2, tp_rank=0, tp_group=None),
    LinearShardSpec(mode="colwise", packed_blocks=(1, 1)),
    ActivationLayout("replicate", "shard_last"),
  )
  with pytest.raises(NotImplementedError, match="packed_blocks"):
    gather_tp_svdq_w4a4_state_dict(packed_tp)
  with pytest.raises(NotImplementedError, match="packed_blocks"):
    shard_tp_svdq_w4a4_state_dict({}, packed_tp)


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


class _StubGroup:
  group_name = "stub_tp_group"


class _FakeMesh:
  """Mesh stub for plan replay checks that never reach a collective."""

  def __init__(self, size: int) -> None:
    self._size = size
    self._group = _StubGroup()

  def size(self) -> int:
    return self._size

  def get_local_rank(self) -> int:
    return 0

  def get_group(self):
    return self._group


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
  with pytest.raises(ValueError, match="divisible by tp_size"):
    apply_tp_plan(module, plan, _FakeMesh(2))


def test_apply_tp_plan_rejects_a_different_mesh() -> None:
  from cache_dit.quantization.presharded import apply_tp_plan

  module = _TinySharded()
  with pytest.raises(ValueError, match="runtime mesh is"):
    apply_tp_plan(module, _replay_plan(), _FakeMesh(4))
  module._cache_dit_tp_plan_applied = True
  with pytest.raises(ValueError, match="Reload the checkpoint"):
    apply_tp_plan(module, _replay_plan(), _FakeMesh(4))


def test_collector_records_layer_plans(monkeypatch: pytest.MonkeyPatch) -> None:
  from contextlib import ExitStack
  import torch.distributed as dist
  from torch.distributed.tensor.parallel import ColwiseParallel

  from cache_dit.distributed.tp.sharding import parallelize_module
  from cache_dit.quantization.presharded import TpPlanCollector

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)

  t1 = torch.nn.Module()
  b1 = torch.nn.Module()
  b1.add_module("attn", torch.nn.Linear(4, 4))
  t1.add_module("block", b1)

  t2 = torch.nn.Module()
  b2 = torch.nn.Module()
  b2.add_module("proj", torch.nn.Linear(4, 4))
  t2.add_module("block", b2)

  # Nested ExitStack mirrors multi-transformer cache-dit-convert (e.g. transformer + transformer_2).
  with ExitStack() as stack:
    c1 = stack.enter_context(TpPlanCollector(t1))
    c2 = stack.enter_context(TpPlanCollector(t2))
    parallelize_module(b1, _FakeMesh(2), {"attn": ColwiseParallel()})
    parallelize_module(b2, _FakeMesh(2), {"proj": ColwiseParallel()})

  plan1 = c1.plan(t1, 2)
  plan2 = c2.plan(t2, 2)
  assert set(plan1["layers"]) == {"block.attn"}
  assert plan1["layers"]["block.attn"]["mode"] == "col"
  assert plan1["classes"]["block.attn"] == "Linear"
  assert set(plan2["layers"]) == {"block.proj"}
  assert plan2["layers"]["block.proj"]["mode"] == "col"


def test_presharded_fused_qkv_embedding_and_layout_guard(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch.distributed as dist

  from cache_dit import ParallelismConfig
  from cache_dit.distributed.tp import (
    AttrShardSpec,
    ColumnParallelLinear,
    FusedProjectionSpec,
    LinearShardSpec,
    TPPlan,
    TPWeightPlan,
    apply_tensor_parallel_plan,
  )
  from cache_dit.distributed.transformers.register import TensorParallelismPlanner
  from cache_dit.quantization.presharded import TpPlanCollector, apply_tp_plan

  def _shell() -> torch.nn.Module:
    m, attn = torch.nn.Module(), torch.nn.Module()
    attn.heads = 4
    attn.to_q, attn.to_k, attn.to_v = (torch.nn.Linear(8, 4, bias=True) for _ in range(3))
    m.attn, m.rel_bias = attn, torch.nn.Embedding(6, 8)
    return m

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  torch.manual_seed(19)
  src, mesh = _shell(), _FakeMesh(2)
  fused_plan = TPPlan(
    TPWeightPlan(
      linear_specs={"rel_bias": LinearShardSpec(mode="embedding_colwise")},
      fused_projections=[
        FusedProjectionSpec("attn.to_qkv", ("attn.to_q", "attn.to_k", "attn.to_v"),
                            LinearShardSpec(mode="colwise"),
                            flag_attr="fused_projections"),
      ],
      attr_shards=[AttrShardSpec("attn", "heads", 2)],
    ))
  with TpPlanCollector(src) as collector:
    apply_tensor_parallel_plan(src, fused_plan, mesh.get_group())
  recorded = collector.plan(src, tp_size=2)
  saved_state = {k: v.detach().clone() for k, v in src.state_dict().items()}

  reloaded = _shell()
  _assign_state_entries(reloaded, saved_state, recorded)
  assert apply_tp_plan(reloaded, recorded, mesh) == 2
  assert reloaded.attn.heads == 2 and reloaded.attn.fused_projections is True
  assert not hasattr(reloaded.attn, "to_q") and isinstance(reloaded.attn.to_qkv,
                                                           ColumnParallelLinear)
  assert torch.equal(reloaded.attn.to_qkv.linear.weight, src.attn.to_qkv.linear.weight)
  assert torch.equal(reloaded.attn.to_qkv.linear.bias, src.attn.to_qkv.linear.bias)
  assert tuple(reloaded.rel_bias.weight.shape) == (6, 4) and reloaded.rel_bias.embedding_dim == 4

  class _SpPlanner(TensorParallelismPlanner):
    _supports_tp_sp = True

    def _apply(self, transformer, parallelism_config, **kwargs):
      raise AssertionError("should not run live planner on presharded checkpoint")

  reloaded_mismatch = _shell()
  reloaded_mismatch._cache_dit_tp_plan = recorded
  with pytest.raises(ValueError, match="sequence_layout"):
    _SpPlanner().apply(reloaded_mismatch, ParallelismConfig(tp_size=2, tp_sequence_parallel=True))

  # MiniMax-H3 presharded (replicated) checkpoint overlays SP activation layouts & hooks on reload.
  from diffusers import MiniMaxH3Transformer3DModel
  from cache_dit.distributed.transformers.minimax_h3 import MiniMaxH3TensorParallelismPlanner

  h3_cfg = dict(
    num_attention_heads=4,
    attention_head_dim=12,
    hidden_size=16,
    num_layers=1,
    num_refiner_layers=1,
    ffn_dim=32,
    in_channels=4,
    audio_in_channels=4,
    patch_size=(1, 2, 2),
    text_dim=32,
    freq_dim=16,
    time_embed_hidden_dim=32,
    time_embed_dim=16,
    rope_freq_dim=2,
  )
  torch.manual_seed(23)
  h3_online = MiniMaxH3Transformer3DModel(**h3_cfg)
  h3_src = MiniMaxH3Transformer3DModel(**h3_cfg)
  h3_src.load_state_dict(h3_online.state_dict())
  h3_reload = MiniMaxH3Transformer3DModel(**h3_cfg)
  planner = MiniMaxH3TensorParallelismPlanner()
  monkeypatch.setattr(planner, "mesh", lambda cfg, **kw: mesh)

  with TpPlanCollector(h3_src) as h3_collector:
    planner.apply(h3_src, ParallelismConfig(tp_size=2, tp_sequence_parallel=False))
  h3_recorded = h3_collector.plan(h3_src, tp_size=2)
  assert h3_recorded["sequence_layout"] == "replicated"
  h3_state = {k: v.detach().clone() for k, v in h3_src.state_dict().items()}

  planner.apply(h3_online, ParallelismConfig(tp_size=2, tp_sequence_parallel=True))
  _assign_state_entries(h3_reload, h3_state, h3_recorded)
  h3_reload._cache_dit_tp_plan = h3_recorded
  planner.apply(h3_reload, ParallelismConfig(tp_size=2, tp_sequence_parallel=True))

  blk_online = h3_online.transformer_blocks[0]
  blk_reload = h3_reload.transformer_blocks[0]
  assert blk_reload.attn.heads == blk_online.attn.heads == 2
  assert not getattr(blk_reload.attn, "fused_projections", False)
  assert getattr(blk_online.attn, "fused_projections", False)
  for proj in (blk_reload.attn.to_q, blk_reload.attn.to_k, blk_reload.attn.to_v):
    assert proj.layout == blk_online.attn.to_qkv.layout
  assert blk_reload.attn.to_out[0].layout == blk_online.attn.to_out[0].layout
  assert blk_reload.ff.net[0].proj.layout == blk_online.ff.net[0].proj.layout
  assert blk_reload.ff.net[2].layout == blk_online.ff.net[2].layout
  assert blk_reload.adaln_proj.linear.layout == blk_online.adaln_proj.linear.layout
  assert hasattr(h3_reload, "_cache_dit_tp_sp_hooks")
  assert torch.equal(
    torch.cat(
      (blk_reload.attn.to_q.linear.weight, blk_reload.attn.to_k.linear.weight,
       blk_reload.attn.to_v.linear.weight),
      dim=0,
    ),
    blk_online.attn.to_qkv.linear.weight,
  )

  # Legacy presharded manifest omitting full_in_features must preserve shell global width on
  # RowwiseParallel(input_replicate=True) and fall back to input width when spec has full_in=0.
  legacy_shell = torch.nn.Module()
  legacy_shell.proj = torch.nn.Linear(16, 8, bias=True)
  legacy_plan = {
    "tp_size": 2,
    "layers": {
      "proj": {
        "mode": "row",
        "input_replicate": True
      }
    },
    "attrs": []
  }
  _assign_state_entries(legacy_shell, {
    "proj.weight": torch.randn(8, 8),
    "proj.bias": torch.randn(8)
  }, legacy_plan)
  assert apply_tp_plan(legacy_shell, legacy_plan, mesh) == 1
  assert legacy_shell.proj.in_features == 16 and legacy_shell.proj.shard_spec.full_in_features == 16
  from cache_dit.distributed.tp import collectives as tp_collectives

  monkeypatch.setattr(tp_collectives, "all_reduce_sum", lambda tensor, _group: tensor)
  x_rep = torch.randn(2, 16)
  out_shell = legacy_shell.proj(x_rep)
  assert tuple(out_shell.shape) == (2, 8)
  legacy_shell.proj.shard_spec = LinearShardSpec(mode="rowwise", full_in_features=0)
  assert torch.equal(legacy_shell.proj(x_rep), out_shell)


def test_restore_fused_mlp_forwards_undoes_patches() -> None:
  """Densifying a fused-MLP native checkpoint must drop the patches that hold old modules."""

  from cache_dit.quantization.shard import _restore_fused_mlp_forwards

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


def test_native_shard_dequantize_and_requantize_tp(monkeypatch: pytest.MonkeyPatch) -> None:
  """Cover padded bias crop, hook preservation, and pure-local requantize_native_shards."""
  import torch.distributed as dist

  from cache_dit.distributed.parallel.hooks import HookRegistry, ModelHook
  from cache_dit.distributed.tp import (
    ActivationLayout,
    ColumnParallelLinear,
    LinearShardSpec,
    RowParallelLinear,
    TPGroupRuntime,
  )
  from cache_dit.kernels.fp8 import fp8_quantize_torch
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp8.linear import QW8A8Linear
  from cache_dit.quantization.shard import dequantize_native_weights, requantize_native_shards

  # 1. dequantize_native_weights crops padded bias channels back to out_features.
  fp8_layer = QW8A8Linear(256, 17, "per_row", bias=True)
  w = torch.zeros(fp8_layer.qweight.shape, dtype=torch.bfloat16)
  w[:17, :256] = 1
  fp8_layer.qweight, fp8_layer.wscales = fp8_quantize_torch(w, mode="per_row", is_weight=True)
  fp8_layer.bias.data.fill_(-123)
  fp8_layer.bias.data[:17].copy_(torch.arange(17, dtype=torch.bfloat16) + 8)
  fp8_seq = torch.nn.Sequential(fp8_layer)
  HookRegistry.check_if_exists_or_initialize(fp8_seq[0]).register_hook(ModelHook(), "cp_keep")
  assert dequantize_native_weights(fp8_seq) == 1
  assert HookRegistry.check_if_exists_or_initialize(fp8_seq[0]).get_hook("cp_keep") is not None
  torch.testing.assert_close(fp8_seq[0].bias,
                             torch.arange(17, dtype=torch.bfloat16) + 8,
                             rtol=0,
                             atol=0)

  # 2. requantize_native_shards quantizes TensorParallelLinear.linear in place and plain linears.
  from types import SimpleNamespace

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 1)
  rt = TPGroupRuntime(SimpleNamespace(group_name="tp"))

  def _fake_from_linear(cls: type[NVFP4Linear], linear: torch.nn.Linear) -> NVFP4Linear:
    return cls(linear.in_features, linear.out_features, bias=linear.bias is not None)

  model = torch.nn.Module()
  model.row = RowParallelLinear(
    torch.nn.Linear(6, 5, bias=False, dtype=torch.bfloat16),
    rt,
    LinearShardSpec(mode="rowwise"),
    ActivationLayout("shard_last", "replicate"),
  )
  model.col = ColumnParallelLinear(
    torch.nn.Linear(8, 5, bias=False, dtype=torch.bfloat16),
    rt,
    LinearShardSpec(mode="colwise"),
    ActivationLayout("replicate", "shard_last"),
  )
  model.plain = torch.nn.Linear(8, 5, bias=False, dtype=torch.bfloat16)
  HookRegistry.check_if_exists_or_initialize(model.plain).register_hook(ModelHook(), "sp_keep")
  for sub in (model.row, model.col, model.plain):
    sub._cache_dit_native_kind = "fp4"
    sub._cache_dit_native_mode = None

  monkeypatch.setattr(NVFP4Linear, "from_linear", classmethod(_fake_from_linear))
  assert requantize_native_shards(model) == 3
  assert isinstance(model.row, RowParallelLinear) and isinstance(model.row.linear, NVFP4Linear)
  assert isinstance(model.col, ColumnParallelLinear) and isinstance(model.col.linear, NVFP4Linear)
  assert isinstance(model.plain, NVFP4Linear)
  assert all(
    not hasattr(sub, "_cache_dit_native_kind") and not hasattr(sub, "_cache_dit_native_mode")
    for sub in (model.row, model.col, model.plain))
  assert HookRegistry.check_if_exists_or_initialize(model.plain).get_hook("sp_keep") is not None
