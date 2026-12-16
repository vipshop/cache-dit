"""CPU and Gloo coverage for native zero-DTensor TP plans, SP hooks, collectives, and guards."""

import inspect
import subprocess
import sys
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed.tensor import DTensor

from cache_dit.distributed.tp import (
  ActivationLayout,
  ColumnParallelLinear,
  FusedProjectionSpec,
  LinearShardSpec,
  RowParallelLinear,
  SequenceGatherSpec,
  SequenceSplitSpec,
  TPGroupRuntime,
  TPPlan,
  TPWeightPlan,
  apply_tensor_parallel_plan,
  collectives,
)
from cache_dit.distributed.tp.collectives import Fp8GatherPayload
from cache_dit.distributed.tp.sequence_parallel import (
  SequenceParallelGatherHook,
  SequenceParallelSplitHook,
)
from cache_dit.distributed.tp.sharding import (
  defer_tp_device_move,
  mesh_target_device,
  validate_sequence_parallel_plan,
)
from test_minimax_h3_tp_tiny import _run_gloo


class _StubGroup:
  group_name = "stub_tp_group"


class _MockFp8Linear(nn.Module):
  """CPU mock implementing the pre-quantized FP8 AllGather protocol."""

  def __init__(self, in_features: int, out_features: int, weight: torch.Tensor) -> None:
    super().__init__()
    self.in_features, self.out_features, self.mode = in_features, out_features, "per_row"
    self.register_buffer("weight_fp32", weight.detach().float())

  def quantize_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = x.reshape(-1, self.in_features).float()
    scale = flat.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 448.0
    return (flat / scale).to(torch.float8_e4m3fn), scale.squeeze(-1).float()

  def forward_quant(self, qx, sx, leading_shape, activation=None) -> torch.Tensor:
    return ((qx.float() * sx[:, None]) @ self.weight_fp32.t()).reshape(
      *leading_shape, self.out_features)

  def forward(self, x: torch.Tensor, activation=None) -> torch.Tensor:
    return x.float() @ self.weight_fp32.t()


def _check(ok: bool, msg: str, group: dist.ProcessGroup | None = None) -> None:
  flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
  dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
  assert int(flag.item()) == 1, f"[rank {dist.get_rank()}] {msg}"


def _build_tiny_sp_model_and_plan(*, dual_exit: bool = False) -> tuple[nn.Module, TPPlan]:

  class _Block(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.qkv, self.proj = nn.Linear(8, 8, bias=True), nn.Linear(8, 8, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
      return self.proj(self.qkv(hidden_states)) + hidden_states

  class _Model(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.blocks = nn.ModuleList([_Block()])
      self.bf16_keep = nn.Linear(8, 8, bias=True)
      self.norm_out = nn.LayerNorm(8)
      self.pdd_proj_out = nn.Linear(8, 8, bias=True)
      self.proj_b = nn.Linear(8, 8, bias=False)
      self.fail_after_split = False

    def forward(self, x: torch.Tensor):
      h = self.blocks[0](x)
      if self.fail_after_split:
        raise RuntimeError("boom")
      out_a = self.pdd_proj_out(self.norm_out(h) + self.bf16_keep(h) * 0.0)
      return (out_a, self.proj_b(h)) if dual_exit else out_a

  boundary = {
    "blocks.0": {
      "hidden_states": SequenceSplitSpec(split_dim=1, expected_dims=3, is_primary=True)
    },
    "pdd_proj_out": SequenceGatherSpec(gather_dim=1, expected_dims=3),
  }
  if dual_exit:
    boundary["proj_b"] = SequenceGatherSpec(gather_dim=1, expected_dims=3)
  plan = TPPlan(
    weight_plan=TPWeightPlan(
      linear_specs={
        "blocks.0.qkv": LinearShardSpec(mode="colwise"),
        "blocks.0.proj": LinearShardSpec(mode="rowwise"),
      }),
    sequence_layout="token_sharded",
    activation_layouts={
      "blocks.0.qkv": ActivationLayout("shard_seq", "shard_last", seq_dim=1),
      "blocks.0.proj": ActivationLayout("shard_last", "shard_seq", seq_dim=1),
    },
    sp_boundary_plan=boundary,
  )
  return _Model().eval(), plan


def test_tp_plan_static_audits_and_layout_guards(monkeypatch: pytest.MonkeyPatch) -> None:
  """Invalid root targets, SP residual AllReduce/stack mismatches, and bad layouts fail fast."""
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  group = _StubGroup()
  rt4 = TPGroupRuntime(group)

  with pytest.raises(ValueError, match="bare root nn.Linear"):
    apply_tensor_parallel_plan(nn.Linear(8, 8),
                               TPPlan(TPWeightPlan(linear_specs={"": LinearShardSpec("colwise")})),
                               group,
                               runtime=rt4)

  def _make_blk(row_out: str = "replicate", col_in: str = "shard_seq") -> nn.Module:
    blk = nn.Module()
    blk.col = ColumnParallelLinear(nn.Linear(8, 4), rt4, LinearShardSpec("colwise"),
                                   ActivationLayout(col_in, "shard_last"))
    blk.row = RowParallelLinear(nn.Linear(4, 8), rt4, LinearShardSpec("rowwise"),
                                ActivationLayout("shard_last", row_out))
    return blk

  mod = nn.Module()
  mod.blocks = nn.ModuleList([_make_blk()])
  with pytest.raises(ValueError, match="residual AllReduce"):
    validate_sequence_parallel_plan(mod, TPPlan(TPWeightPlan(), sequence_layout="token_sharded"))
  mod.blocks = nn.ModuleList([_make_blk("shard_seq"), _make_blk("shard_seq", "replicate")])
  with pytest.raises(ValueError, match="inconsistent per-block TP layout signatures"):
    validate_sequence_parallel_plan(mod, TPPlan(TPWeightPlan(), sequence_layout="token_sharded"))

  with pytest.raises(ValueError, match="Unsupported shard mode"):
    LinearShardSpec("bad_mode")  # type: ignore[arg-type]
  with pytest.raises(ValueError, match="mode='colwise'"):
    FusedProjectionSpec("to_qkv", ("to_q", "to_k"), LinearShardSpec("rowwise"))
  with pytest.raises(ValueError, match="must not appear in source_paths"):
    FusedProjectionSpec("to_q", ("to_q", "to_k"), LinearShardSpec("colwise"))
  with pytest.raises(ValueError, match="divisible by tp_size"):
    ColumnParallelLinear(nn.Linear(8, 2), rt4,
                         LinearShardSpec("colwise", full_in_features=8, full_out_features=5),
                         ActivationLayout("replicate", "replicate"))
  with pytest.raises(ValueError, match="shard_last"):
    ColumnParallelLinear(nn.Linear(8, 4), rt4, LinearShardSpec("colwise"),
                         ActivationLayout("shard_last", "shard_last"))
  with pytest.raises(ValueError, match="shard_seq"):
    ColumnParallelLinear(nn.Linear(8, 4), rt4, LinearShardSpec("colwise"),
                         ActivationLayout("replicate", "shard_seq"))
  with pytest.raises(ValueError, match="shard_seq"):
    RowParallelLinear(nn.Linear(4, 8), rt4, LinearShardSpec("rowwise"),
                      ActivationLayout("shard_seq", "replicate"))
  with pytest.raises(ValueError, match="shard_last"):
    RowParallelLinear(nn.Linear(4, 8), rt4, LinearShardSpec("rowwise"),
                      ActivationLayout("shard_last", "shard_last"))

  # Failed replace_local_linear under active overlap must not clear candidate.bias; NVFP4 duck-type
  # objects must not match _is_fp8_overlap_linear.
  from cache_dit.distributed.tp.layers import _is_fp8_overlap_linear

  row_ov = RowParallelLinear(nn.Linear(4, 8, bias=False), rt4, LinearShardSpec("rowwise"),
                             ActivationLayout("shard_last", "replicate"))
  row_ov.bind_overlap_comm(1)
  cand_lin = nn.Linear(4, 8, bias=True)
  with pytest.raises(RuntimeError, match="TP overlap is active"):
    row_ov.replace_local_linear(cand_lin)
  assert cand_lin.bias is not None
  fake_nvfp4 = SimpleNamespace(qweight=torch.empty(1),
                               wscales=torch.empty(1),
                               quantize_input=lambda x: x,
                               mode="nvfp4")
  assert not _is_fp8_overlap_linear(fake_nvfp4)


def test_tp_sharding_storage_device_and_fused_tags(monkeypatch: pytest.MonkeyPatch) -> None:
  """Sharding owns tight 1/tp storages, defers device moves, and validates fused source tags."""
  from cache_dit.distributed.parallel.hooks import HookRegistry, ModelHook
  from cache_dit.quantization.shard import dequantize_torchao_weights

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  group = _StubGroup()
  rt2 = TPGroupRuntime(group)

  tight_mod = nn.Module()
  tight_mod.col = nn.Linear(8, 8, bias=True)
  tight_mod.row = nn.Linear(8, 1, bias=True)
  apply_tensor_parallel_plan(
    tight_mod,
    TPPlan(
      TPWeightPlan(linear_specs={
        "col": LinearShardSpec(mode="colwise"),
        "row": LinearShardSpec(mode="rowwise"),
      })),
    group,
    runtime=rt2,
  )
  for param in (tight_mod.col.linear.weight, tight_mod.col.linear.bias,
                tight_mod.row.linear.weight):
    assert param.untyped_storage().nbytes() == param.nbytes
  assert tight_mod.col.weight is tight_mod.col.linear.weight
  assert tight_mod.col.bias is tight_mod.col.linear.bias
  assert "col.weight" not in tight_mod.state_dict() and "col.bias" not in tight_mod.state_dict()
  assert "col.linear.weight" in tight_mod.state_dict() and "row.bias" in tight_mod.state_dict()
  assert tight_mod.row.bias is not None and tight_mod.row.linear.bias is None

  # dequantize_torchao_weights skips the TensorParallelLinear wrapper and densifies inner linear.
  class _FakeAoWeight(torch.Tensor):

    @staticmethod
    def __new__(cls, data: torch.Tensor):
      return torch.Tensor._make_subclass(cls, data, require_grad=False)

    def dequantize(self) -> torch.Tensor:
      return torch.ones(self.shape, dtype=torch.bfloat16)

  _FakeAoWeight.__module__ = "torchao.fake"
  tight_mod.col.linear.weight = nn.Parameter(_FakeAoWeight(torch.zeros(4, 8)), requires_grad=False)
  assert dequantize_torchao_weights(tight_mod) == 1
  assert type(tight_mod.col.linear.weight.data) is torch.Tensor
  assert tight_mod.col.linear.weight.dtype == torch.bfloat16

  # CPU-then-device sharding and deferred device moves keep tight storages.
  col_plan = TPPlan(TPWeightPlan(linear_specs={"fc": LinearShardSpec(mode="colwise")}))
  for mesh_dev in ("meta", "cpu"):
    holder = nn.Module()
    holder.fc = nn.Linear(8, 8)
    apply_tensor_parallel_plan(holder,
                               col_plan,
                               group,
                               runtime=rt2,
                               device=mesh_target_device(SimpleNamespace(device_type=mesh_dev)))
    assert holder.fc.linear.weight.device.type == mesh_dev

  deferred = nn.Module()
  deferred.fc = nn.Linear(8, 8, bias=True)
  with defer_tp_device_move(True):
    apply_tensor_parallel_plan(deferred,
                               col_plan,
                               group,
                               runtime=rt2,
                               device=mesh_target_device(SimpleNamespace(device_type="meta")))
  assert deferred.fc.linear.weight.device.type == "cpu"
  assert deferred.fc.linear.weight.untyped_storage().nbytes() == deferred.fc.linear.weight.nbytes

  # Fused QKV rejects mismatched quantization tags and hooked sources, and preserves `input` arg.
  qkv_plan = TPPlan(
    TPWeightPlan(fused_projections=[
      FusedProjectionSpec("to_qkv", ("to_q", "to_k", "to_v"), LinearShardSpec(mode="colwise")),
    ]))

  def _tagged_qkv(tags):
    m = nn.Module()
    m.to_q, m.to_k, m.to_v = nn.Linear(8, 4), nn.Linear(8, 4), nn.Linear(8, 4)
    for src, (kind, mode) in zip((m.to_q, m.to_k, m.to_v), tags, strict=True):
      if kind is not None:
        src._cache_dit_native_kind, src._cache_dit_native_mode = kind, mode
    return m

  for bad_tags in ((("fp8", "per_row"), (None, None), ("fp8", "per_row")),
                   (("fp8", "per_row"), ("fp8", "per_block"), ("fp8", "per_row"))):
    with pytest.raises(ValueError, match="mismatched native quantization tags"):
      apply_tensor_parallel_plan(_tagged_qkv(bad_tags), qkv_plan, group, runtime=rt2)
  good_mod = _tagged_qkv((("fp8", "per_row"), ) * 3)
  apply_tensor_parallel_plan(good_mod, qkv_plan, group, runtime=rt2, device="meta")
  assert (good_mod.to_qkv._cache_dit_native_kind,
          good_mod.to_qkv._cache_dit_native_mode) == ("fp8", "per_row")
  assert good_mod.to_qkv.linear.weight.device.type == "meta"

  hooked_qkv = _tagged_qkv(((None, None), ) * 3)
  HookRegistry.check_if_exists_or_initialize(hooked_qkv.to_q).register_hook(ModelHook(), "src_hook")
  with pytest.raises(ValueError, match="registered hooks"):
    apply_tensor_parallel_plan(hooked_qkv, qkv_plan, group, runtime=rt2)
  assert list(inspect.signature(ColumnParallelLinear.forward).parameters)[1:2] == ["input"]
  assert list(inspect.signature(RowParallelLinear.forward).parameters)[1:2] == ["input"]


def test_sp_hooks_consensus_and_disable_cache_survival(monkeypatch: pytest.MonkeyPatch) -> None:
  """SP hooks cache cross-rank shape consensus, and disable_cache closes overlap but keeps SP."""
  import cache_dit
  from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern

  group = _StubGroup()
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  rt1 = TPGroupRuntime(group)
  sp_tx, sp_tx_plan = _build_tiny_sp_model_and_plan()
  apply_tensor_parallel_plan(sp_tx, sp_tx_plan, group, runtime=rt1)
  sp_tx._is_parallelized = True
  closed_overlap = []
  sp_tx._cache_dit_tp_overlap_sessions = [SimpleNamespace(close=lambda: closed_overlap.append(1))]
  adapter = BlockAdapter(
    transformer=sp_tx,
    blocks=sp_tx.blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=False,
  )
  cache_dit.enable_cache(
    adapter,
    cache_config=DBCacheConfig(Fn_compute_blocks=1,
                               Bn_compute_blocks=0,
                               max_warmup_steps=0,
                               residual_diff_threshold=1.0),
  )
  sample_x = torch.randn(1, 6, 8)
  _ = sp_tx(sample_x)
  cache_dit.disable_cache(sp_tx)
  assert closed_overlap == [1]
  assert hasattr(sp_tx, "_cache_dit_tp_sp_hooks") and hasattr(sp_tx, "_cache_dit_tp_runtime")
  assert tuple(sp_tx(sample_x).shape) == (1, 6, 8)

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  rt2 = TPGroupRuntime(group)
  with pytest.raises(RuntimeError, match="without an active sequence-parallel geometry"):
    SequenceParallelGatherHook(SequenceGatherSpec(),
                               rt2).post_forward(sp_tx, torch.zeros(1, 4, 8))

  split_hook = SequenceParallelSplitHook(
    {"hidden_states": SequenceSplitSpec(split_dim=1, expected_dims=3, is_primary=True)}, rt2)
  spec = split_hook.metadata["hidden_states"]
  with FakeTensorMode():
    split_hook._prepare_split_input(torch.zeros(1, 8, 4), spec, activate=True)
  assert not split_hook._verified_shapes

  calls = 0

  def _mismatch(out, obj, group=None):
    out[0], out[1] = obj, (obj[0], obj[1] + 2)

  def _match(out, obj, group=None):
    nonlocal calls
    calls += 1
    out[:] = [obj] * len(out)

  for seq_s, expected_prev in ((8, set()), (10, {(1, 8)})):
    with patch.object(dist, "all_gather_object", side_effect=_mismatch):
      with pytest.raises(ValueError, match="mismatched"):
        split_hook._prepare_split_input(torch.zeros(1, seq_s, 4), spec, activate=True)
    assert split_hook._verified_shapes == expected_prev
    with patch.object(dist, "all_gather_object", side_effect=_match):
      split_hook._prepare_split_input(torch.zeros(1, seq_s, 4), spec, activate=True)
      split_hook._prepare_split_input(torch.zeros(1, seq_s, 4), spec, activate=True)
    assert split_hook._verified_shapes == expected_prev | {(1, seq_s)}
  assert calls == 2
  with patch.object(dist, "all_gather_object", side_effect=_match):
    for s in range(12, 160, 2):
      split_hook._prepare_split_input(torch.zeros(1, s, 4), spec, activate=True)
  assert len(split_hook._verified_shapes) <= 64


def test_quantize_ao_sp_precision_plan_and_fused_source_exclusion(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """TorchAO allows non-SP per-tensor precision_plan overrides and honors fused source excludes."""
  import importlib
  from cache_dit import ParallelismConfig, QuantizeConfig
  qao = importlib.import_module("cache_dit.quantization.torchao.quantize_ao")

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  monkeypatch.setattr(qao.current_platform, "get_device_capability", lambda: (12, 0))
  rt2 = TPGroupRuntime(_StubGroup())

  mod = nn.Module()
  mod.to_q = nn.Linear(8, 4, dtype=torch.float32)
  mod.to_k = nn.Linear(8, 4, dtype=torch.float32)
  mod.to_v = nn.Linear(8, 4, dtype=torch.float32)
  mod.to_out = nn.Linear(12, 8, dtype=torch.bfloat16)
  mod.norm_out = nn.Linear(8, 8, dtype=torch.bfloat16)
  plan = TPPlan(
    TPWeightPlan(
      linear_specs={"to_out": LinearShardSpec("rowwise")},
      fused_projections=[
        FusedProjectionSpec("to_qkv", ("to_q", "to_k", "to_v"), LinearShardSpec("colwise")),
      ],
    ),
    sequence_layout="token_sharded",
    activation_layouts={
      "to_qkv": ActivationLayout("shard_seq", "shard_last"),
      "to_out": ActivationLayout("shard_last", "shard_seq"),
    },
  )
  apply_tensor_parallel_plan(mod, plan, _StubGroup(), runtime=rt2)
  mod._parallelism_config = ParallelismConfig(tp_size=2,
                                              tp_backend="native",
                                              tp_sequence_parallel=True)

  # Non-SP layer per-tensor override passes; SP layer (wrapper, inner .linear, or pre-fusion) fails.
  qao._check_tp_sp_per_tensor_guard(
    mod,
    QuantizeConfig(quant_type="float8_per_row", precision_plan={"norm_out": "float8_per_tensor"}))
  for bad_pattern in ("to_q", "to_qkv", "to_qkv.linear", "linear"):
    with pytest.raises(ValueError, match="float8_per_tensor"):
      qao._check_tp_sp_per_tensor_guard(
        mod,
        QuantizeConfig(quant_type="float8_per_row",
                       precision_plan={bad_pattern: "float8_per_tensor"}))

  # Native FP8 shares candidate-name matching for inner .linear patterns (guard + exclude_layers).
  fp8_q = importlib.import_module("cache_dit.quantization.fp8.quantize")
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
  for bad_pattern in ("to_qkv.linear", "linear"):
    with pytest.raises(ValueError, match="float8_per_tensor"):
      fp8_q.quantize_fp8(
        mod,
        QuantizeConfig(
          backend="cache_dit",
          quant_type="float8_per_row",
          regional_quantize=False,
          precision_plan={bad_pattern: "float8_per_tensor"},
        ),
      )
  with pytest.raises(ValueError, match="did not quantize any linear layer"):
    fp8_q.quantize_fp8(
      mod,
      QuantizeConfig(
        backend="cache_dit",
        quant_type="float8_per_row",
        regional_quantize=False,
        exclude_layers=["to_qkv.linear", "to_out.linear", "norm_out"],
      ),
    )

  # Excluding pre-fusion fp32 source `"to_q"` skips the bf16 assert in normalize() and fallback.
  q_cfg = QuantizeConfig(quant_type="float8_per_row",
                         regional_quantize=False,
                         exclude_layers=["to_q"])
  ctx = qao.QuantizeAOContext.from_config(q_cfg, mod)
  assert id(mod.to_qkv.linear) in ctx._tp_source_names
  assert "to_qkv.linear" in ctx.candidate_names(mod.to_qkv.linear, "to_qkv.linear")
  assert qao._basic_filter_fn(mod.to_qkv.linear, "to_qkv.linear", ctx) is False
  assert qao._fallback_filter_fn(mod.to_qkv.linear, "to_qkv.linear", ctx) is False
  assert not ctx.skipped_map["float8_per_tensor"]


def test_dtensor_text_encoder_not_misclassified_by_native_tp_guards() -> None:
  """DTensor text encoders sharing a native TP config stay on DTensor in offload/quant guards."""
  from cache_dit import ParallelismConfig, QuantizeConfig
  from cache_dit.distributed.config import module_tp_flags
  from cache_dit.distributed.dispatch import remove_parallelism_stats
  from cache_dit.quantization.dispatch import _validate_module_tp_quantize
  from cache_dit.quantization.torchao.quantize_ao import _check_tp_sp_per_tensor_guard

  te = nn.Sequential(nn.Linear(4, 4))
  te._cache_dit_text_encoder = True
  te._parallelism_config = ParallelismConfig(
    tp_size=2,
    tp_backend="native",
    tp_sequence_parallel=True,
    tp_overlap=True,
  )
  assert module_tp_flags(te) == ("dtensor", False, False)
  _check_tp_sp_per_tensor_guard(te, QuantizeConfig(quant_type="float8_per_tensor"))
  _validate_module_tp_quantize(te, QuantizeConfig(quant_type="float8_per_tensor"))

  # Wrapped module with pending overlap is detected by offload guard and cleared on removal.
  inner = nn.Linear(4, 4)
  inner._is_parallelized = True
  inner._cache_dit_tp_overlap_pending = True
  wrapped = nn.Module()
  wrapped._orig_mod = inner
  assert module_tp_flags(wrapped) == ("dtensor", True, False)
  remove_parallelism_stats(wrapped)
  assert not hasattr(inner, "_cache_dit_tp_overlap_pending")
  assert not hasattr(inner, "_is_parallelized")


def test_compiled_fx_graph_has_zero_dtensor_and_zero_graph_breaks() -> None:
  """Compile mixed Shard(0)+Shard(1)+quant+BF16+norm_out+SP hooks with fullgraph=True."""
  from cache_dit.caching.cache_blocks.pattern_base import CachedBlocks_Pattern_Base
  from cache_dit.distributed.parallel.context_parallel import (
    _ContextParallelInput,
    _ContextParallelSplitHook,
  )
  from cache_dit.distributed.parallel.hooks import HookRegistry

  store = torch.testing._internal.distributed.fake_pg.FakeStore()
  dist.init_process_group("fake", rank=0, world_size=2, store=store)
  try:
    torch.manual_seed(7)
    model, tp_plan = _build_tiny_sp_model_and_plan()
    apply_tensor_parallel_plan(model, tp_plan, dist.group.WORLD)
    model.blocks[0].qkv.replace_local_linear(
      _MockFp8Linear(8, 4, model.blocks[0].qkv.linear.weight))

    captured: list[torch.fx.GraphModule] = []

    def _capture(gm: torch.fx.GraphModule, example_inputs):
      captured.append(gm)
      assert not any(isinstance(t, DTensor) for t in example_inputs)
      return gm.forward

    compiled = torch.compile(model, backend=_capture, fullgraph=True)
    with warnings.catch_warnings(record=True) as caught, torch.no_grad():
      warnings.simplefilter("always")
      out = compiled(torch.randn(1, 9, 8))
    assert not any("lru_cache" in str(w.message) for w in caught)
    assert tuple(out.shape) == (1, 9, 8) and len(captured) == 1
    assert model._cache_dit_tp_runtime.active_geometry is None
    nodes = captured[0].graph.nodes
    assert not any(n.op == "placeholder" and "DTensor" in str(n.meta.get("val", "")) for n in nodes)
    assert not any("from_local" in str(n.target) or "to_local" in str(n.target) for n in nodes)
    assert not any(isinstance(p, DTensor) for p in model.parameters())

    # Separate models on the same ProcessGroup own independent runtimes and geometry caches.
    other = nn.Module()
    other.row = nn.Linear(8, 8, bias=False)
    apply_tensor_parallel_plan(
      other,
      TPPlan(TPWeightPlan(linear_specs={"row": LinearShardSpec("rowwise")}),
             activation_layouts={"row": ActivationLayout("shard_last", "shard_seq", seq_dim=1)}),
      dist.group.WORLD,
    )
    assert other._cache_dit_tp_runtime is not model._cache_dit_tp_runtime
    model._cache_dit_tp_runtime.set_active_geometry(1, 9)
    with torch.no_grad():
      assert tuple(other.row(torch.randn(1, 7, 4)).shape) == (1, 4, 8)
    model._cache_dit_tp_runtime.clear_active_geometry()

    # Compile-first forward still catches cross-rank (B, S_cp) mismatch before collectives.
    mismatch_model, mismatch_plan = _build_tiny_sp_model_and_plan()
    apply_tensor_parallel_plan(mismatch_model, mismatch_plan, dist.group.WORLD)
    compiled_mismatch = torch.compile(mismatch_model, backend="eager", dynamic=False)

    def _bad_consensus(out, obj, group=None):
      out[0], out[1] = obj, (obj[0], obj[1] + 2)

    with patch.object(dist, "all_gather_object", side_effect=_bad_consensus), torch.no_grad():
      with pytest.raises(ValueError, match="mismatched"):
        compiled_mismatch(torch.randn(1, 8, 8))

    # DBCache _get_Fn_residual replays outer CP then inner TP-SP in registration order.
    blk0 = nn.Module()
    cp_cfg_stub = SimpleNamespace(_flattened_mesh=SimpleNamespace(
      get_group=lambda: dist.group.WORLD, get_local_rank=lambda: 0, size=lambda: 2),
                                  ulysses_anything=False)
    reg = HookRegistry.check_if_exists_or_initialize(blk0)
    reg.register_hook(
      _ContextParallelSplitHook(
        {"hidden_states": _ContextParallelInput(split_dim=1, expected_dims=3)}, cp_cfg_stub),
      "cp_input---blocks.0")
    reg.register_hook(
      _ContextParallelSplitHook({"freqs_cis": _ContextParallelInput(split_dim=1, expected_dims=3)},
                                cp_cfg_stub), "cp_input---blocks.*")
    reg.register_hook(
      SequenceParallelSplitHook(
        {"hidden_states": SequenceSplitSpec(split_dim=1, expected_dims=3, is_primary=True)},
        model._cache_dit_tp_runtime),
      "tp_sp_input---blocks.0",
      inner=True)
    reg.register_hook(
      SequenceParallelSplitHook(
        {"aux_3d": SequenceSplitSpec(split_dim=1, expected_dims=3, is_primary=False)},
        model._cache_dit_tp_runtime),
      "tp_sp_input---blocks.*",
      inner=True)
    from cache_dit.caching.cache_blocks.cp_residual import get_fn_residual

    dummy_base = CachedBlocks_Pattern_Base.__new__(CachedBlocks_Pattern_Base)
    dummy_base.transformer_blocks = [blk0]
    orig_h = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
    assert torch.equal(dummy_base._get_Fn_residual(orig_h, torch.zeros(1, 4, 1)), -orig_h[:, :4, :])
    assert torch.equal(get_fn_residual([blk0], orig_h, torch.zeros(1, 4, 1)), -orig_h[:, :4, :])

    # Multi-exit SP model preserves active_geometry across both gathers and clears on error.
    dual, dual_plan = _build_tiny_sp_model_and_plan(dual_exit=True)
    apply_tensor_parallel_plan(dual, dual_plan, dist.group.WORLD)
    with torch.no_grad():
      out_a, out_b = dual(torch.randn(1, 6, 8))
    assert tuple(out_a.shape) == (1, 6, 8) and tuple(out_b.shape) == (1, 6, 8)
    assert dual._cache_dit_tp_runtime.active_geometry is None
    dual.fail_after_split = True
    with pytest.raises(RuntimeError, match="boom"):
      dual(torch.randn(1, 6, 8))
    assert dual._cache_dit_tp_runtime.active_geometry is None
  finally:
    dist.destroy_process_group()


def _check_sp_collectives_gloo(rank: int, _device: torch.device) -> None:
  group = dist.group.WORLD
  world_size = dist.get_world_size(group)
  runtime = TPGroupRuntime(group)

  # (A) Poisoned padding rows on odd S=33 across AG, FP8 AG, and RS.
  seq_len = 33
  geom = runtime.set_active_geometry(batch_size=1, global_seq_len=seq_len)
  torch.manual_seed(11)
  full_x = torch.randn(1, seq_len, 8, dtype=torch.float32)
  local_x = full_x.narrow(1, geom.local_offset, geom.local_seq_len).contiguous()

  def _poison_pad(tensor: torch.Tensor, dim: int, pad_right: int) -> torch.Tensor:
    if pad_right == 0:
      return tensor.contiguous()
    pad = [0] * (2 * tensor.ndim)
    pad[2 * (tensor.ndim - 1 - dim) + 1] = pad_right
    return torch.nn.functional.pad(
      tensor, pad, value=0xAB if tensor.dtype == torch.uint8 else -7.0).contiguous()

  with patch.object(collectives, "_pad_dim", side_effect=_poison_pad):
    _check(
      torch.equal(collectives.all_gather_sequence(local_x, runtime.group_name, geom, seq_dim=1),
                  full_x), "poisoned pad leaked in AG", group)
    mock_fp8 = _MockFp8Linear(8, 4, torch.randn(4, 8))
    fp8_full = collectives.all_gather_fp8_sequence(
      Fp8GatherPayload(*mock_fp8.quantize_input(local_x), mock_fp8.mode), runtime.group_name, geom)
    fp8_ref = Fp8GatherPayload(*mock_fp8.quantize_input(full_x), mock_fp8.mode)
    _check(
      torch.equal(fp8_full.qx.view(torch.uint8), fp8_ref.qx.view(torch.uint8))
      and torch.equal(fp8_full.sx, fp8_ref.sx), "poisoned pad leaked in FP8 AG", group)
    rs = collectives.reduce_scatter_sequence(full_x * float(rank + 1),
                                             runtime.group_name,
                                             geom,
                                             seq_dim=1)
    _check(torch.allclose(rs, local_x * float(sum(range(1, world_size + 1))), atol=1e-5, rtol=1e-5),
           "poisoned pad leaked in RS", group)

  # (B) Anti-silent-fallback spy for FP8 pre-quantized AllGather.
  torch.manual_seed(13)
  holder = nn.Module()
  holder.fc = nn.Linear(8, 8, bias=False)
  apply_tensor_parallel_plan(
    holder,
    TPPlan(TPWeightPlan(linear_specs={"fc": LinearShardSpec(mode="colwise")}),
           activation_layouts={"fc": ActivationLayout("shard_seq", "shard_last", seq_dim=1)}),
    group,
    runtime=runtime,
  )
  holder.fc.replace_local_linear(_MockFp8Linear(8, 8 // world_size, holder.fc.linear.weight))
  small_g = runtime.set_active_geometry(batch_size=1, global_seq_len=17)
  small_loc = torch.randn(1, 17, 8).narrow(1, small_g.local_offset,
                                           small_g.local_seq_len).contiguous()
  with (
      patch.object(collectives,
                   "all_gather_fp8_sequence",
                   wraps=collectives.all_gather_fp8_sequence) as fp8_spy,
      patch.object(collectives, "_wait_collective", wraps=collectives._wait_collective) as wait_spy,
  ):
    _ = holder.fc(small_loc)
    _check(fp8_spy.call_count == 1 and wait_spy.call_count >= 2, "FP8 AG spy missed", group)

  # (C) Emulated AllReduce bitwise isolation on even/odd S.
  def _build_pair(is_sp: bool) -> nn.Module:
    torch.manual_seed(23)
    pair = nn.Module()
    pair.fc1, pair.fc2 = nn.Linear(8, 16, bias=True), nn.Linear(16, 8, bias=True)
    lay = "shard_seq" if is_sp else "replicate"
    apply_tensor_parallel_plan(
      pair,
      TPPlan(
        TPWeightPlan(linear_specs={
          "fc1": LinearShardSpec(mode="colwise"),
          "fc2": LinearShardSpec(mode="rowwise"),
        }),
        sequence_layout="token_sharded" if is_sp else "replicated",
        activation_layouts={
          "fc1": ActivationLayout(lay, "shard_last", seq_dim=1),
          "fc2": ActivationLayout("shard_last", lay, seq_dim=1),
        },
      ),
      group,
      runtime=runtime,
    )
    return pair

  sp_pair, ar_pair = _build_pair(True), _build_pair(False)
  for test_s in (32, 33):
    g = runtime.set_active_geometry(batch_size=1, global_seq_len=test_s)
    torch.manual_seed(17 + test_s)
    x_full = torch.randn(1, test_s, 8)
    x_shard = x_full.narrow(1, g.local_offset, g.local_seq_len).contiguous()
    sp_full = collectives.all_gather_sequence(sp_pair.fc2(sp_pair.fc1(x_shard)),
                                              runtime.group_name,
                                              g,
                                              seq_dim=1)
    with patch.object(
        collectives,
        "all_reduce_sum",
        side_effect=lambda t, gn, g=g: collectives.all_gather_sequence(
          collectives.reduce_scatter_sequence(t, gn, g, seq_dim=1), gn, g, seq_dim=1),
    ):
      ar_out = ar_pair.fc2(ar_pair.fc1(x_full))
    _check(torch.equal(sp_full, ar_out), f"2D SP diverged at S={test_s}", group)

  # (D) RowParallelLinear under torch.autocast(bfloat16) preserves bfloat16 with FP32 bias.
  if world_size == 2:
    torch.manual_seed(31)
    ref_lin = nn.Linear(8, 8, bias=True, dtype=torch.float32)
    tp_holder = nn.Module()
    tp_holder.row = nn.Linear(8, 8, bias=True, dtype=torch.float32)
    tp_holder.row.load_state_dict(ref_lin.state_dict())
    apply_tensor_parallel_plan(
      tp_holder,
      TPPlan(
        TPWeightPlan(linear_specs={"row": LinearShardSpec(mode="rowwise")}),
        activation_layouts={"row": ActivationLayout("replicate", "replicate")},
      ),
      group,
      runtime=runtime,
    )
    x_ac = torch.randn(2, 4, 8, dtype=torch.float32)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
      ref_ac, tp_ac = ref_lin(x_ac), tp_holder.row(x_ac)
    _check(tp_ac.dtype == torch.bfloat16 and ref_ac.dtype == torch.bfloat16,
           f"autocast promoted RowParallelLinear output to {tp_ac.dtype}", group)
    _check(torch.allclose(tp_ac.float(), ref_ac.float(), atol=5e-2, rtol=5e-2),
           "autocast RowParallelLinear numerical mismatch", group)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
@pytest.mark.parametrize("tp_size", [2, 4])
def test_zero_dtensor_sp_collectives_and_emulated_ar_gloo(tmp_path, tp_size: int) -> None:
  mp.spawn(
    _run_gloo,
    args=(tp_size, f"file://{tmp_path}/sp-gloo-tp{tp_size}", _check_sp_collectives_gloo),
    nprocs=tp_size,
  )


def test_presharded_checkpoint_rejected_on_native_tp_backend() -> None:
  """Presharded checkpoints (_cache_dit_tp_plan) must reject tp_backend='native' explicitly."""
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.transformers.minimax_h3 import MiniMaxH3TensorParallelismPlanner

  mod = nn.Module()
  mod._cache_dit_tp_plan = {"tp_size": 2, "layers": {}, "attrs": []}
  for sp in (False, True):
    with pytest.raises(ValueError, match="tp_backend='dtensor'"):
      MiniMaxH3TensorParallelismPlanner().apply(
        mod,
        ParallelismConfig(tp_size=2, tp_backend="native", tp_sequence_parallel=sp),
      )


def test_default_dtensor_tp_does_not_import_native_tp_package() -> None:
  """Default tp_backend='dtensor' TP planning must never import cache_dit.distributed.tp."""
  code = (
    "import sys, torch, torch.distributed as dist\n"
    "from torch.distributed.tensor import DTensor\n"
    "import cache_dit\n"
    "from cache_dit.distributed.config import ParallelismConfig\n"
    "from tests.parallelism.test_minimax_h3_tp_tiny import _build\n"
    "if not torch.cuda.is_available():\n"
    "  torch.accelerator.current_accelerator = lambda *a, **kw: torch.device('cpu')\n"
    "store = torch.testing._internal.distributed.fake_pg.FakeStore()\n"
    "dist.init_process_group('fake', rank=0, world_size=2, store=store)\n"
    "try:\n"
    "  dit = _build(torch.device('cpu'))\n"
    "  cache_dit.enable_cache(dit, parallelism_config=ParallelismConfig(tp_size=2))\n"
    "  assert isinstance(dit.transformer_blocks[0].attn.to_q.weight, DTensor)\n"
    "  leaked = [m for m in sys.modules if m == 'cache_dit.distributed.tp' "
    "or m.startswith('cache_dit.distributed.tp.')]\n"
    "  assert not leaked, leaked\n"
    "finally:\n"
    "  dist.destroy_process_group()\n"
  )
  proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert proc.returncode == 0, proc.stdout + proc.stderr
