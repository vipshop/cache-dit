"""Convert-time TP baking: CLI resolution, per-rank layout and degree validation."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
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


def _free_port() -> int:
  with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    return int(sock.getsockname()[1])


def _run_torchrun(command: list[str],
                  env: dict[str, str],
                  repo_root: Path,
                  timeout: int = 900) -> subprocess.CompletedProcess:
  """Run one torchrun command in its own session so a hang cannot orphan workers.

  :param command: Torchrun command line.
  :param env: Full environment for the worker ranks.
  :param repo_root: Working directory for the launch.
  :param timeout: Seconds to wait before the launch counts as hung.
  :returns: The completed process, including captured stdout/stderr.
  :raises AssertionError: If the launch outlives `timeout`.
  """

  proc = subprocess.Popen(command,
                          cwd=repo_root,
                          env=env,
                          stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,
                          text=True,
                          start_new_session=True)
  try:
    stdout, stderr = proc.communicate(timeout=timeout)
  except subprocess.TimeoutExpired:
    try:
      os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
      pass
    stdout, stderr = proc.communicate()
    raise AssertionError(f"torchrun timed out after {timeout}s: {' '.join(command)}\n"
                         f"stdout tail:\n{stdout[-2000:]}\nstderr tail:\n{stderr[-2000:]}")
  return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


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


def test_convert_accepts_native_tp(tmp_path: Path) -> None:
  for quant_type in ("nvfp4", "float8_per_row", "svdq_fp8_r32_dq"):
    args = _get_args([
      "/org/model", "--quantize-config",
      (f"backend=cache_dit,{quant_type}" if not quant_type.startswith("svdq") else quant_type),
      "--save-dir",
      str(tmp_path / "out"), "--parallel-config", "tp=2"
    ])
    assert args.tp_size == 2
    assert args.parallel_type == "tp"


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
  from cache_dit.distributed.tensor_parallel.layers import ColumnParallelLinear
  from cache_dit.distributed.tensor_parallel.plans import ActivationLayout, LinearShardSpec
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

  from cache_dit.distributed.tensor_parallel.sharding import parallelize_module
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
  from cache_dit.distributed.tensor_parallel import (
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

  from cache_dit.distributed.config import force_native_tp_runtime

  with force_native_tp_runtime(), TpPlanCollector(h3_src) as h3_collector:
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
  from cache_dit.distributed.tensor_parallel import collectives as tp_collectives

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

  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  from cache_dit.distributed.tensor_parallel import (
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

  def _fake_from_linear(cls: type[NVFP4Linear],
                        linear: torch.nn.Linear,
                        *,
                        weight_scale_search: str = "rtn") -> NVFP4Linear:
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


def test_nested_tp_plan_collectors_record_attr_shards_once(
  monkeypatch: pytest.MonkeyPatch, ) -> None:
  """Nested collectors must not duplicate `shard_div_attr` replay entries."""
  import torch.distributed as dist

  from cache_dit.distributed.utils import shard_div_attr
  from cache_dit.quantization.presharded import TpPlanCollector, apply_tp_plan

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)

  def _shell() -> torch.nn.Module:
    root = torch.nn.Module()
    root.block = torch.nn.Module()
    root.block.attn = torch.nn.Module()
    root.block.attn.heads = 8
    return root

  src = _shell()
  with TpPlanCollector(src) as outer, TpPlanCollector(src) as inner:
    shard_div_attr(src.block.attn, "heads", 2)
  assert src.block.attn.heads == 4

  outer_plan = outer.plan(src, tp_size=2)
  inner_plan = inner.plan(src, tp_size=2)
  assert outer_plan["attrs"] == [["block.attn", "heads", 2]]
  assert inner_plan["attrs"] == [["block.attn", "heads", 2]]

  # Exiting the inner collector must leave the outer collector as the sole active recorder and
  # keep receiving plan records (removal must be identity-based, not dataclass value equality).
  from cache_dit.distributed.tensor_parallel import sharding as tp_sharding
  from cache_dit.distributed.tensor_parallel.plans import LinearShardSpec, TPPlan, TPWeightPlan
  from cache_dit.quantization.presharded import TpPlanCollector

  root = _shell()
  root.block.attn.proj = torch.nn.Linear(4, 4)
  outer = TpPlanCollector(root)
  outer.__enter__()
  inner = TpPlanCollector(root)
  inner.__enter__()
  inner.__exit__(None, None, None)
  assert len(tp_sharding._ACTIVE_PLAN_RECORDERS) == 1
  tp_sharding._record_applied_plan(
    root.block.attn,
    TPPlan(weight_plan=TPWeightPlan(linear_specs={"proj": LinearShardSpec(mode="colwise")})))
  outer.__exit__(None, None, None)
  assert not tp_sharding._ACTIVE_PLAN_RECORDERS
  assert "block.attn.proj" in outer.plan(root, tp_size=2)["layers"]

  reloaded = _shell()
  mesh = _FakeMesh(2)
  assert apply_tp_plan(reloaded, outer_plan, mesh) == 0
  assert reloaded.block.attn.heads == 4
  assert apply_tp_plan(reloaded, outer_plan, mesh) == 0
  assert reloaded.block.attn.heads == 4


def test_native_shard_dequantize_nvfp4_and_fused_mlp_skip(
  monkeypatch: pytest.MonkeyPatch, ) -> None:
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

  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  fp8_layer = QW8A8Linear(256, 17, "per_row", bias=True)
  w = torch.zeros(fp8_layer.qweight.shape, dtype=torch.bfloat16)
  w[:17, :256] = 1
  fp8_layer.qweight, fp8_layer.wscales = fp8_quantize_torch(w, mode="per_row", is_weight=True)
  fp8_layer.bias.data.fill_(-123)
  fp8_layer.bias.data[:17].copy_(torch.arange(17, dtype=torch.bfloat16) + 8)
  fp8_seq = torch.nn.Sequential(fp8_layer)
  HookRegistry.check_if_exists_or_initialize(fp8_seq[0]).register_hook(ModelHook(), "tp_keep")
  assert dequantize_native_weights(fp8_seq) == 1
  assert HookRegistry.check_if_exists_or_initialize(fp8_seq[0]).get_hook("tp_keep") is not None
  torch.testing.assert_close(fp8_seq[0].bias,
                             torch.arange(17, dtype=torch.bfloat16) + 8,
                             rtol=0,
                             atol=0)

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

  def _fake_from_linear(cls: type[NVFP4Linear],
                        linear: torch.nn.Linear,
                        *,
                        weight_scale_search: str = "rtn") -> NVFP4Linear:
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
  assert apply_fp8_passes(fp8_ff) == {
    "gelu_mlp": 0,
    "gelu_proj": 0,
    "swiglu": 0,
    "swiglu_parallel": 0
  }
  assert apply_fp4_passes(fp4_ff) == {"gelu_mlp": 0, "gelu_proj": 0, "swiglu": 0}


def test_svdq_w4a4_output_replicate_uses_tp_style_flags() -> None:
  """W4A4 legacy shard replication comes from recorded plan styles, not just '.norm' names."""
  from cache_dit.quantization.svdquant import ptq

  root = torch.nn.Module()
  root._tp_layer_style_flags = {
    "adaln_proj.linear": (False, True),
    "attn.to_q": (True, False),
    "to_q": (True, True),
  }
  assert ptq._svdq_w4a4_output_replicate(root, "transformer_blocks.0.adaln_proj.linear")
  assert not ptq._svdq_w4a4_output_replicate(root, "transformer_blocks.0.attn.to_q")
  assert not ptq._svdq_w4a4_output_replicate(root, "encoder.attn.to_q")
  assert ptq._svdq_w4a4_output_replicate(root, "encoder.final.norm.linear")
  assert not ptq._svdq_w4a4_output_replicate(root, "encoder.final.proj")
  bare = torch.nn.Module()
  assert ptq._svdq_w4a4_output_replicate(bare, "encoder.final.norm.linear")
  assert not ptq._svdq_w4a4_output_replicate(bare, "encoder.final.proj")


def test_svdq_w4a4_legacy_tp_marks_non_norm_replicate_output(
  monkeypatch: pytest.MonkeyPatch, ) -> None:
  """A planned colwise Replicate layer without '.norm' keeps its width under W4A4 DTensor TP."""
  import torch.distributed.tensor as dtensor_mod
  from torch.distributed.tensor import Shard

  from cache_dit import QuantizeConfig
  from cache_dit.quantization import quantize as quantize_module
  from cache_dit.quantization.svdquant.dtensor import SVDQW4A4ShardLinear

  class _FakeMesh:

    def size(self) -> int:
      return 2

    def get_local_rank(self) -> int:
      return 0

    def get_group(self) -> None:
      return None

  class _FakeDTensor:

    def __init__(self, local: torch.Tensor) -> None:
      self._local = local
      self.device_mesh = _FakeMesh()
      self.placements = (Shard(0), )
      self.dtype = local.dtype
      self.device = local.device
      self.shape = local.shape

    def to_local(self) -> torch.Tensor:
      return self._local

  monkeypatch.setattr(dtensor_mod, "DTensor", _FakeDTensor)
  torch.manual_seed(0)

  def _quantize_weight(style_flags: dict) -> SVDQW4A4ShardLinear:
    model = torch.nn.Module()
    model.adaln_proj = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    model.adaln_proj._parameters["weight"] = _FakeDTensor(  # type: ignore[assignment]
      torch.randn(32, 64, dtype=torch.bfloat16))
    model._tp_layer_style_flags = style_flags
    quantized = quantize_module(
      model,
      QuantizeConfig(quant_type="svdq_int4_r32_dq",
                     regional_quantize=False,
                     svdq_kwargs={
                       "smooth_strategy": "identity",
                       "quantize_device": "cpu",
                     }),
    )
    return quantized.adaln_proj

  replicate = _quantize_weight({"adaln_proj": (False, True)})
  assert isinstance(replicate, SVDQW4A4ShardLinear)
  assert replicate._tp_output_replicate is True
  plain = _quantize_weight({"adaln_proj": (True, False)})
  assert isinstance(plain, SVDQW4A4ShardLinear)
  assert plain._tp_output_replicate is False


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2
                    or torch.cuda.get_device_capability()[0] < 12,
                    reason="Baked native TP save/load requires two sm120 GPUs")
@pytest.mark.parametrize("quant_type", [
  "float8_per_row", "nvfp4", "svdq_int4_r32_dq", "svdq_nvfp4_r32_dq", "svdq_fp8_r32_dq",
  "svdq_w8a8_r32_dq", "svdq_w4a8_r32_dq", "svdq_w6a6_r32_dq", "svdq_fp6_r32_dq", "svdq_w1a4_r32_dq",
  "svdq_w2a4_r32_dq", "svdq_w3a4_r32_dq"
])
def test_baked_native_tp_component_roundtrip_two_ranks(tmp_path: Path, quant_type: str) -> None:
  """Baked per-rank component checkpoints roundtrip for every offline-TP-enabled SVDQ family."""
  from cache_dit.kernels import cuda_ext_is_available

  if not cuda_ext_is_available():
    pytest.skip("Baked native TP save/load requires the CUDA extension.")
  repo_root = Path(__file__).resolve().parents[2]
  torchrun = Path(sys.executable).with_name("torchrun")
  if not torchrun.is_file():
    pytest.skip("The current interpreter's torchrun binary is unavailable.")
  visible = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES", "0,1")
  if len([device for device in visible.split(",") if device.strip()]) < 2:
    pytest.skip("Baked native TP save/load requires two visible devices.")
  test_root = tmp_path / quant_type
  env = os.environ.copy()
  env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root}"
  env["CUDA_VISIBLE_DEVICES"] = visible
  env["TEST_ROOT"] = str(test_root)
  env["QUANT_TYPE"] = quant_type
  completed = _run_torchrun(
    [
      str(torchrun),
      "--nproc_per_node=2",
      f"--master_port={_free_port()}",
      str(repo_root / "tests" / "quantization" / "_native_tp_baked_worker.py"),
    ],
    env,
    repo_root,
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  rank_dirs = [
    test_root / "cache_dit_quant" / "transformer" / "tp2" / f"rank{rank}" for rank in range(2)
  ]
  assert all((rank_dir / "component_manifest.json").is_file() for rank_dir in rank_dirs)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2
                    or torch.cuda.get_device_capability()[0] < 12,
                    reason="Baked native TP save/load requires two sm120 GPUs")
@pytest.mark.parametrize("exclude", ["proj_c", "proj_r"])
def test_baked_native_tp_mixed_bf16_loader_two_ranks(tmp_path: Path, exclude: str) -> None:
  """Excluded sharded layers remain BF16 wrappers and must reload as local shell linears."""
  from cache_dit.kernels import cuda_ext_is_available

  if not cuda_ext_is_available():
    pytest.skip("Baked native TP save/load requires the CUDA extension.")
  repo_root = Path(__file__).resolve().parents[2]
  torchrun = Path(sys.executable).with_name("torchrun")
  if not torchrun.is_file():
    pytest.skip("The current interpreter's torchrun binary is unavailable.")
  visible = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES", "0,1")
  if len([device for device in visible.split(",") if device.strip()]) < 2:
    pytest.skip("Baked native TP save/load requires two visible devices.")
  test_root = tmp_path / exclude
  env = os.environ.copy()
  env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root}"
  env["CUDA_VISIBLE_DEVICES"] = visible
  env["TEST_ROOT"] = str(test_root)
  env["QUANT_TYPE"] = "float8_per_row"
  env["EXCLUDE"] = exclude
  completed = _run_torchrun(
    [
      str(torchrun),
      "--nproc_per_node=2",
      f"--master_port={_free_port()}",
      str(repo_root / "tests" / "quantization" / "_native_tp_baked_worker.py"),
    ],
    env,
    repo_root,
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  rank_dirs = [
    test_root / "cache_dit_quant" / "transformer" / "tp2" / f"rank{rank}" for rank in range(2)
  ]
  assert all((rank_dir / "component_manifest.json").is_file() for rank_dir in rank_dirs)
