"""CPU and Gloo coverage for TP weight sharding, plans, SP hooks, and collectives."""

from types import SimpleNamespace
from unittest.mock import patch
import warnings

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.tensor import DTensor, Shard

from cache_dit.distributed.tensor_parallel import (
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
  parallelize_module,
)
from cache_dit.distributed.tensor_parallel.collectives import Fp8GatherPayload
from cache_dit.distributed.tensor_parallel.sequence_parallel import (
  SequenceParallelGatherHook,
  SequenceParallelSplitHook,
)
from cache_dit.distributed.tensor_parallel.sharding import validate_sequence_parallel_plan
from cache_dit.quantization.svdquant.quantizer import _compute_weight_span
from test_minimax_h3_tp_tiny import _run_gloo


class _StubGroup:
  group_name = "stub_tp_group"


class _MockFp8Linear(nn.Module):
  """CPU mock implementing the pre-quantized FP8 AllGather protocol."""

  def __init__(self, in_features: int, out_features: int, weight: torch.Tensor) -> None:
    super().__init__()
    self.in_features, self.out_features, self.mode = in_features, out_features, "per_row"
    self.register_buffer("weight_fp32", weight.detach().float())

  def build_fp8_gather_payload(self, x: torch.Tensor) -> Fp8GatherPayload:
    flat = x.reshape(-1, self.in_features).float()
    scale = flat.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 448.0
    return Fp8GatherPayload((flat / scale).to(torch.float8_e4m3fn),
                            scale.squeeze(-1).float(), self.mode)

  def forward_quant(self, qx, sx, leading_shape, activation=None) -> torch.Tensor:
    return ((qx.float() * sx[:, None]) @ self.weight_fp32.t()).reshape(
      *leading_shape, self.out_features)

  def forward(self, x: torch.Tensor, activation=None) -> torch.Tensor:
    return x.float() @ self.weight_fp32.t()


def _mesh(size: int, rank: int):
  return SimpleNamespace(size=lambda: size, get_local_rank=lambda: rank)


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


@pytest.mark.parametrize("size", [1, 2, 3, 5, 6, 7, 9])
@pytest.mark.parametrize("chunks", [1, 2, 3, 4, 8])
def test_local_shard_matches_dtensor_chunking(size: int, chunks: int):
  """Uneven and trailing-empty shards must match DTensor's own chunk sizes."""
  from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds

  tensor = torch.arange(size * 2).reshape(size, 2)
  expected, _ = Shard(0)._split_tensor_helper(
    tensor,
    chunks,
    with_padding=False,
    contiguous=False,
    dim=0,
  )
  for rank in range(chunks):
    start, length = local_chunk_bounds(size, chunks, rank)
    actual = tensor.narrow(0, start, length)
    assert actual.shape == expected[rank].shape
    torch.testing.assert_close(actual, expected[rank], rtol=0, atol=0)


def test_zero_dtensor_tp_plan_sharding_and_sp_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify static audits, plan roundtrip, CPU-then-device sharding, and SP hook consensus."""
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  group = _StubGroup()
  rt4 = TPGroupRuntime(group)

  # 1. quant_block_size alignment, bare root guard, and SP plan static audits.
  with pytest.raises(ValueError, match="not aligned to quant_block_size=128"):
    apply_tensor_parallel_plan(
      nn.Sequential(nn.Linear(128, 5376)),
      TPPlan(TPWeightPlan(linear_specs={"0": LinearShardSpec("colwise", quant_block_size=128)})),
      group,
      runtime=rt4)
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
  for ex, pat in ((set(), "residual AllReduce"),
                  ({"row"}, "no RowParallelLinear with output_layout='shard_seq'")):
    with pytest.raises(ValueError, match=pat):
      validate_sequence_parallel_plan(
        mod, TPPlan(TPWeightPlan(), sequence_layout="token_sharded", exceptions=ex))
  mod.blocks = nn.ModuleList([_make_blk("shard_seq"), _make_blk("shard_seq", "replicate")])
  with pytest.raises(ValueError, match="inconsistent per-block TP layout signatures"):
    validate_sequence_parallel_plan(mod, TPPlan(TPWeightPlan(), sequence_layout="token_sharded"))

  # 2. TPPlan dict roundtrip + strict sequence_layout validation.
  from cache_dit.quantization.presharded import tp_plan_from_dict, tp_plan_to_dict

  _, sp_plan = _build_tiny_sp_model_and_plan()
  sp_plan.exceptions.add("extra_row")
  restored = tp_plan_from_dict(tp_plan_to_dict(sp_plan, tp_size=2))
  assert restored.sequence_layout == "token_sharded" and restored.exceptions == {"extra_row"}
  assert isinstance(restored.sp_boundary_plan["pdd_proj_out"], SequenceGatherSpec)
  with pytest.raises(ValueError, match="Unknown TP sequence_layout"):
    tp_plan_from_dict({"sequence_layout": "bogus", "layers": {}, "attrs": []})

  # 2b. Embedding mode validation, indivisible replicate colwise guard, legacy style guards,
  # HookRegistry.transfer_hooks detachment/ordering, and TP-SP disable_cache survival.
  from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel
  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  from cache_dit.distributed.tensor_parallel.sharding import convert_legacy_parallel_styles

  emb_mod = nn.Module()
  emb_mod.rep_emb = nn.Embedding(6, 8)
  emb_mod.bad_emb = nn.Embedding(6, 8)
  apply_tensor_parallel_plan(
    emb_mod,
    TPPlan(TPWeightPlan(linear_specs={"rep_emb": LinearShardSpec("replicate")})),
    group,
    runtime=rt4,
  )
  assert tuple(emb_mod.rep_emb.weight.shape) == (6, 8)
  with pytest.raises(ValueError, match="Unsupported nn.Embedding shard mode"):
    apply_tensor_parallel_plan(
      emb_mod,
      TPPlan(TPWeightPlan(linear_specs={"bad_emb": LinearShardSpec("rowwise")})),
      group,
      runtime=rt4,
    )
  with pytest.raises(ValueError, match="divisible by tp_size"):
    ColumnParallelLinear(nn.Linear(8, 2), rt4,
                         LinearShardSpec("colwise", full_in_features=8, full_out_features=5),
                         ActivationLayout("replicate", "replicate"))
  with pytest.raises(ValueError, match="use_local_output=False"):
    convert_legacy_parallel_styles({"fc": ColwiseParallel(use_local_output=False)})
  with pytest.raises(ValueError, match="Unsupported RowwiseParallel output_layouts"):
    convert_legacy_parallel_styles({"fc": RowwiseParallel(output_layouts=Shard(1))})
  with pytest.raises(ValueError, match="Unsupported ColwiseParallel input_layouts"):
    convert_legacy_parallel_styles({"fc": ColwiseParallel(input_layouts=Shard(0))})

  src_m, dst_m = nn.Linear(4, 4), nn.Linear(4, 4)
  reg = HookRegistry.check_if_exists_or_initialize(src_m)
  reg.register_hook(ModelHook(), "outer")
  reg.register_hook(ModelHook(), "inner", inner=True)
  HookRegistry.transfer_hooks(src_m, dst_m)
  assert "_cache_dit_hook" not in src_m.__dict__
  assert dst_m._cache_dit_hook._hook_order == ["inner", "outer"]

  # TP-SP model survives enable_cache -> forward -> disable_cache -> forward without stripping
  # structural SP hooks or closing persistent tp_overlap sessions.
  import cache_dit
  from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern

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
  assert closed_overlap == []
  assert hasattr(sp_tx, "_cache_dit_tp_sp_hooks") and hasattr(sp_tx, "_cache_dit_tp_runtime")
  out_after_disable = sp_tx(sample_x)
  assert tuple(out_after_disable.shape) == (1, 6, 8)

  # 3. Slice on CPU then move only the 1/tp shard to target device (fused, rowwise, embedding),
  # and ensure single-segment slices own tight storages instead of viewing the unsharded buffer.
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  rt2 = TPGroupRuntime(group)
  tight_mod = nn.Module()
  tight_mod.col = nn.Linear(8, 8, bias=True)
  tight_mod.row = nn.Linear(8, 1, bias=True)
  tight_mod.emb = nn.Embedding(1, 8)
  apply_tensor_parallel_plan(
    tight_mod,
    TPPlan(
      TPWeightPlan(
        linear_specs={
          "col": LinearShardSpec(mode="colwise"),
          "row": LinearShardSpec(mode="rowwise"),
          "emb": LinearShardSpec(mode="embedding_colwise"),
        })),
    group,
    runtime=rt2,
  )
  for param in (
      tight_mod.col.linear.weight,
      tight_mod.col.linear.bias,
      tight_mod.row.linear.weight,
      tight_mod.emb.weight,
  ):
    assert param.untyped_storage().nbytes() == param.nbytes
  # TensorParallelLinear exposes read-only .weight without duplicating parameters/state_dict,
  # and dequantize_torchao_weights skips the wrapper to dequantize inner self.linear.
  assert tight_mod.col.weight is tight_mod.col.linear.weight
  assert "col.weight" not in tight_mod.state_dict() and "col.linear.weight" in tight_mod.state_dict(
  )
  from cache_dit.quantization.shard import dequantize_torchao_weights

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

  dev_mod = nn.Module()
  dev_mod.to_q, dev_mod.to_k, dev_mod.to_v = nn.Linear(8, 4), nn.Linear(8, 4), nn.Linear(8, 4)
  dev_mod.proj, dev_mod.emb = nn.Linear(8, 8), nn.Embedding(6, 8)
  dev_plan = TPPlan(
    TPWeightPlan(
      linear_specs={
        "proj": LinearShardSpec(mode="rowwise"),
        "emb": LinearShardSpec(mode="embedding_colwise"),
      },
      fused_projections=[
        FusedProjectionSpec("to_qkv", ("to_q", "to_k", "to_v"), LinearShardSpec(mode="colwise")),
      ],
    ))
  apply_tensor_parallel_plan(dev_mod, dev_plan, group, runtime=rt2, device="meta")
  assert dev_mod.to_qkv.linear.weight.device.type == "meta"
  assert tuple(dev_mod.to_qkv.linear.weight.shape) == (6, 8)
  assert dev_mod.proj.linear.weight.device.type == dev_mod.proj.bias.device.type == "meta"
  assert tuple(dev_mod.proj.linear.weight.shape) == (8, 4)
  assert dev_mod.emb.weight.device.type == "meta" and tuple(dev_mod.emb.weight.shape) == (6, 4)

  # Fused projection rejects heterogeneous native quantization tags and preserves uniform tags.
  qkv_plan = TPPlan(
    TPWeightPlan(fused_projections=[
      FusedProjectionSpec("to_qkv", ("to_q", "to_k", "to_v"), LinearShardSpec(mode="colwise")),
    ]))

  def _tagged_qkv(tags):
    m = nn.Module()
    m.to_q, m.to_k, m.to_v = nn.Linear(8, 4), nn.Linear(8, 4), nn.Linear(8, 4)
    for src, (kind, mode) in zip((m.to_q, m.to_k, m.to_v), tags):
      if kind is not None:
        src._cache_dit_native_kind, src._cache_dit_native_mode = kind, mode
    return m

  for bad_tags in ((("fp8", "per_row"), (None, None), ("fp8", "per_row")),
                   (("fp8", "per_row"), ("fp8", "per_block"), ("fp8", "per_row"))):
    with pytest.raises(ValueError, match="mismatched native quantization tags"):
      apply_tensor_parallel_plan(_tagged_qkv(bad_tags), qkv_plan, group, runtime=rt2)
  good_mod = _tagged_qkv((("fp8", "per_row"), ) * 3)
  apply_tensor_parallel_plan(good_mod, qkv_plan, group, runtime=rt2)
  assert (good_mod.to_qkv._cache_dit_native_kind,
          good_mod.to_qkv._cache_dit_native_mode) == ("fp8", "per_row")

  for mesh_dev in ("meta", "cpu"):
    holder = nn.Module()
    holder.fc = nn.Linear(8, 8)
    parallelize_module(holder, SimpleNamespace(device_type=mesh_dev, get_group=lambda: group),
                       {"fc": ColwiseParallel()})
    assert holder.fc.linear.weight.device.type == mesh_dev

  # Deferred TP device move keeps CPU weights on CPU even for a CUDA/meta device mesh
  # while still cloning tight 1/tp storage.
  from cache_dit.distributed.tensor_parallel.sharding import defer_tp_device_move, mesh_target_device
  deferred_holder = nn.Module()
  deferred_holder.fc = nn.Linear(8, 8, bias=True)
  with defer_tp_device_move(True):
    parallelize_module(deferred_holder, SimpleNamespace(device_type="meta",
                                                        get_group=lambda: group),
                       {"fc": ColwiseParallel()})
  assert deferred_holder.fc.linear.weight.device.type == "cpu"
  assert (deferred_holder.fc.linear.weight.untyped_storage().nbytes() ==
          deferred_holder.fc.linear.weight.nbytes)
  assert (deferred_holder.fc.linear.bias.untyped_storage().nbytes() ==
          deferred_holder.fc.linear.bias.nbytes)

  # NPU platform discovery: mesh() uses current_platform, mesh_target_device includes device index,
  # replicate embedding reuses same-device Parameter, and runtime skips consensus on NPU capture.
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.text_encoders import register as te_reg
  from cache_dit.distributed.tensor_parallel import runtime as runtime_mod, sharding as sharding_mod
  from cache_dit.distributed.transformers import register as tr_reg
  from cache_dit.platforms.platform import NPUPlatform

  npu_platform = NPUPlatform()
  with pytest.MonkeyPatch.context() as mp_npu:
    seen_mesh: list[tuple[str, list[int]]] = []
    for mod in (tr_reg, te_reg):
      mp_npu.setattr(mod, "current_platform", npu_platform)
      mp_npu.setattr(mod, "init_device_mesh", lambda device_type, mesh_shape: seen_mesh.append(
        (device_type, mesh_shape)))
    tr_reg.TensorParallelismPlanner().mesh(ParallelismConfig(tp_size=2))
    te_reg.TextEncoderTensorParallelismPlanner().mesh(ParallelismConfig(tp_size=2))
    assert seen_mesh == [("npu", [2]), ("npu", [2])]
    mp_npu.setattr(sharding_mod, "current_platform",
                   SimpleNamespace(device_type="privateuseone", current_device=lambda: 2))
    assert (mesh_target_device(SimpleNamespace(device_type="privateuseone")) == torch.device(
      "privateuseone", 2))
    mp_npu.setattr(runtime_mod, "current_platform", npu_platform)
    mp_npu.setattr(
      torch,
      "npu",
      SimpleNamespace(is_available=lambda: True, is_current_stream_capturing=lambda: True),
      raising=False,
    )
    mp_npu.setattr(dist, "all_gather_object", lambda *_a, **_kw:
                   (_ for _ in ()).throw(AssertionError("should skip capture")))
    assert rt2.check_sequence_shape_consensus(1, 8) == (False, None)
  if torch.cuda.is_available():
    cuda_dev = torch.device("cuda", torch.cuda.current_device())
    cuda_mod = nn.Module()
    cuda_mod.emb, cuda_mod.fc = nn.Embedding(4, 8).to(cuda_dev), nn.Linear(8, 8).to(cuda_dev)
    orig_emb_weight = cuda_mod.emb.weight
    apply_tensor_parallel_plan(
      cuda_mod,
      TPPlan(
        TPWeightPlan(linear_specs={
          "emb": LinearShardSpec(mode="replicate"),
          "fc": LinearShardSpec(mode="colwise"),
        })),
      group,
      runtime=rt2,
      device=mesh_target_device(SimpleNamespace(device_type="cuda")),
    )
    assert cuda_mod.emb.weight is orig_emb_weight
    assert (
      cuda_mod.fc.linear.weight.untyped_storage().nbytes() == cuda_mod.fc.linear.weight.nbytes)

  # Hook transfer preserves 'input' kwarg name on TP layers; fused QKV rejects hooked sources.
  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  hooked_holder = nn.Module()
  hooked_holder.fc = nn.Linear(8, 8)
  HookRegistry.check_if_exists_or_initialize(hooked_holder.fc).register_hook(ModelHook(), "cp_in")
  parallelize_module(hooked_holder, SimpleNamespace(device_type="cpu", get_group=lambda: group),
                     {"fc": ColwiseParallel()})
  assert "cp_in" in HookRegistry.check_if_exists_or_initialize(hooked_holder.fc).hooks
  import inspect
  assert list(inspect.signature(ColumnParallelLinear.forward).parameters)[1:2] == ["input"]
  assert list(inspect.signature(RowParallelLinear.forward).parameters)[1:2] == ["input"]

  hooked_qkv = _tagged_qkv(((None, None), ) * 3)
  HookRegistry.check_if_exists_or_initialize(hooked_qkv.to_q).register_hook(ModelHook(), "src_hook")
  with pytest.raises(ValueError, match="registered hooks"):
    apply_tensor_parallel_plan(hooked_qkv, qkv_plan, group, runtime=rt2)

  # Overlap AG skips forward_overlap_colwise when LoRA adapters are attached.
  lora_inner = _MockFp8Linear(8, 4, torch.ones(4, 8))
  lora_inner.active_adapters = ["default"]
  lora_inner.forward_overlap_colwise = lambda *_a, **_kw: (_ for _ in ()).throw(
    AssertionError("overlap AG must not run when LoRA adapters are active"))
  lora_col = ColumnParallelLinear(
    lora_inner,
    rt2,
    LinearShardSpec(mode="colwise"),
    ActivationLayout("shard_seq", "shard_last"),
  )
  lora_col.bind_overlap_comm(1)
  rt2.set_active_geometry(1, 6)
  with patch("cache_dit.distributed.tensor_parallel.collectives.all_gather_sequence",
             side_effect=lambda t, *_a, **_kw: torch.cat([t, t], dim=1)):
    lora_out = lora_col(torch.ones(1, 3, 8))
  rt2.clear_active_geometry()
  assert tuple(lora_out.shape) == (1, 6, 4)

  # Invalid input layouts raise explicit ValueError at construction.
  with pytest.raises(ValueError, match="shard_last"):
    ColumnParallelLinear(nn.Linear(8, 4), rt2, LinearShardSpec("colwise"),
                         ActivationLayout("shard_last", "shard_last"))
  with pytest.raises(ValueError, match="shard_seq"):
    RowParallelLinear(nn.Linear(4, 8), rt2, LinearShardSpec("rowwise"),
                      ActivationLayout("shard_seq", "replicate"))

  # 4. SP Split/Gather hook consensus and missing-geometry fast-fail.
  with pytest.raises(RuntimeError, match="without an active sequence-parallel geometry"):
    SequenceParallelGatherHook(SequenceGatherSpec(),
                               rt2).post_forward(dev_mod, torch.zeros(1, 4, 8))

  split_hook = SequenceParallelSplitHook(
    {"hidden_states": SequenceSplitSpec(split_dim=1, expected_dims=3, is_primary=True)}, rt2)
  spec = split_hook.metadata["hidden_states"]
  from torch._subclasses.fake_tensor import FakeTensorMode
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


def test_compiled_fx_graph_has_zero_dtensor_and_zero_graph_breaks() -> None:
  """Compile mixed Shard(0)+Shard(1)+quant+BF16+norm_out+SP hooks with fullgraph=True."""
  store = torch.testing._internal.distributed.fake_pg.FakeStore()
  dist.init_process_group("fake", rank=0, world_size=2, store=store)
  try:
    torch.manual_seed(7)
    model, tp_plan = _build_tiny_sp_model_and_plan()
    apply_tensor_parallel_plan(model, tp_plan, dist.group.WORLD)
    model.blocks[0].qkv.replace_local_linear(_MockFp8Linear(8, 4,
                                                            model.blocks[0].qkv.linear.weight))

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

    # Same ProcessGroup: separate models keep independent runtimes and geometry caches.
    other = nn.Module()
    other.row = nn.Linear(8, 8, bias=False)
    apply_tensor_parallel_plan(
      other,
      TPPlan(TPWeightPlan(linear_specs={"row": LinearShardSpec("rowwise")}),
             activation_layouts={"row": ActivationLayout("shard_last", "shard_seq", seq_dim=1)}),
      dist.group.WORLD,
    )
    assert other._cache_dit_tp_runtime is not model._cache_dit_tp_runtime
    assert (other._cache_dit_tp_runtime._geometry_cache
            is not model._cache_dit_tp_runtime._geometry_cache)
    model._cache_dit_tp_runtime.set_active_geometry(1, 9)
    with torch.no_grad():
      assert tuple(other.row(torch.randn(1, 7, 4)).shape) == (1, 4, 8)
    model._cache_dit_tp_runtime.clear_active_geometry()

    # Compile-first forward still catches cross-rank (B, S_cp) mismatch before executing collectives.
    mismatch_model, mismatch_plan = _build_tiny_sp_model_and_plan()
    apply_tensor_parallel_plan(mismatch_model, mismatch_plan, dist.group.WORLD)
    compiled_mismatch = torch.compile(mismatch_model, backend="eager", dynamic=False)

    def _bad_consensus(out, obj, group=None):
      out[0], out[1] = obj, (obj[0], obj[1] + 2)

    with patch.object(dist, "all_gather_object", side_effect=_bad_consensus), torch.no_grad():
      with pytest.raises(ValueError, match="mismatched"):
        compiled_mismatch(torch.randn(1, 8, 8))

    # DBCache _get_Fn_residual replays at most one primary CP hook + one primary TP-SP hook,
    # never double-splitting when a 3D auxiliary per-block hook is also present on block 0.
    from cache_dit.caching.cache_blocks.pattern_base import CachedBlocks_Pattern_Base
    from cache_dit.distributed.context_parallel.sharding import (
      _ContextParallelInput,
      _ContextParallelSplitHook,
    )
    from cache_dit.distributed.context_parallel.hooks import HookRegistry
    from cache_dit.distributed.tensor_parallel.sequence_parallel import SequenceParallelSplitHook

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
    reg.register_hook(SequenceParallelSplitHook(
      {"hidden_states": SequenceSplitSpec(split_dim=1, expected_dims=3, is_primary=True)},
      model._cache_dit_tp_runtime),
                      "tp_sp_input---blocks.0",
                      inner=True)
    reg.register_hook(SequenceParallelSplitHook(
      {"aux_3d": SequenceSplitSpec(split_dim=1, expected_dims=3, is_primary=False)},
      model._cache_dit_tp_runtime),
                      "tp_sp_input---blocks.*",
                      inner=True)
    dummy_base = CachedBlocks_Pattern_Base.__new__(CachedBlocks_Pattern_Base)
    dummy_base.transformer_blocks = [blk0]
    orig_h = torch.arange(16, dtype=torch.float32).view(1, 16, 1)
    # CP rank 0 takes [0..7], then TP-SP rank 0 takes [0..3].
    res = dummy_base._get_Fn_residual(orig_h, torch.zeros(1, 4, 1))
    assert torch.equal(res, -orig_h[:, :4, :])

    # Multi-exit SP model keeps active_geometry across both gathers and resets on exit/error.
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
    fp8_full = collectives.all_gather_fp8_sequence(mock_fp8.build_fp8_gather_payload(local_x),
                                                   runtime.group_name, geom)
    fp8_ref = mock_fp8.build_fp8_gather_payload(full_x)
    _check(
      torch.equal(fp8_full.qx.view(torch.uint8), fp8_ref.qx.view(torch.uint8))
      and torch.equal(fp8_full.sx, fp8_ref.sx), "poisoned pad leaked in FP8 AG", group)
    rs = collectives.reduce_scatter_sequence(full_x * float(rank + 1),
                                             runtime.group_name,
                                             geom,
                                             seq_dim=1)
    _check(torch.allclose(rs, local_x * float(sum(range(1, world_size + 1))), atol=1e-5, rtol=1e-5),
           "poisoned pad leaked in RS", group)

  # (B) Anti-silent-fallback spy for FP8 pre-quantized AllGather + escape hatches.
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
      patch.object(collectives, "all_gather_sequence", wraps=collectives.all_gather_sequence) as
      bf16_spy,
      patch.object(collectives, "_wait_collective", wraps=collectives._wait_collective) as wait_spy,
  ):
    _ = holder.fc(small_loc, prequantize=True)
    _check(fp8_spy.call_count == 1 and wait_spy.call_count >= 2, "FP8 AG spy missed", group)
    for preq, add_lora in ((False, False), (True, True)):
      fp8_spy.reset_mock()
      bf16_spy.reset_mock()
      if add_lora:
        holder.fc.linear.lora_A = nn.Identity()
      _ = holder.fc(small_loc, prequantize=preq)
      _check(fp8_spy.call_count == 0 and bf16_spy.call_count == 1, "escape hatch failed", group)

  # (C) _EmulatedAllReduce bitwise isolation on even/odd S + SVDQ weight_span MAX.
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

  full_w = torch.arange(1, world_size * 16 + 1, dtype=torch.float32).reshape(world_size * 2, 8)
  synced = _compute_weight_span(full_w.chunk(world_size, dim=0)[rank],
                                torch.float32,
                                group,
                                precision="int4")
  _check(torch.equal(synced, full_w.abs().amax(dim=0)), "SVDQ weight_span MAX mismatch", group)

  if world_size == 2:
    # (D) RowParallelLinear under torch.autocast(bfloat16) keeps bfloat16 output with FP32 bias.
    torch.manual_seed(31)
    ref_lin = nn.Linear(8, 8, bias=True, dtype=torch.float32)
    tp_holder = nn.Module()
    tp_holder.row = nn.Linear(8, 8, bias=True, dtype=torch.float32)
    tp_holder.row.load_state_dict(ref_lin.state_dict())
    from torch.distributed.tensor.parallel import RowwiseParallel
    from torch.distributed.tensor import Replicate

    mesh = dist.device_mesh.init_device_mesh("cpu", (world_size, ))
    parallelize_module(tp_holder, mesh, {"row": RowwiseParallel(input_layouts=Replicate())})
    x_ac = torch.randn(2, 4, 8, dtype=torch.float32)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
      ref_ac = ref_lin(x_ac)
      tp_ac = tp_holder.row(x_ac)
    _check(tp_ac.dtype == torch.bfloat16 and ref_ac.dtype == torch.bfloat16,
           f"autocast promoted RowParallelLinear output to {tp_ac.dtype}", group)
    _check(torch.allclose(tp_ac.float(), ref_ac.float(), atol=5e-2, rtol=5e-2),
           "autocast RowParallelLinear numerical mismatch", group)

    # (E) T5EncoderModel and UMT5EncoderModel TP forward parity (reads self.wo.weight).
    from transformers import T5Config, T5EncoderModel, UMT5Config, UMT5EncoderModel
    from cache_dit.distributed.text_encoders.t5_encoder import T5EncoderTensorParallelismPlanner
    from cache_dit.distributed.text_encoders.umt5_encoder import UMT5EncoderTensorParallelismPlanner

    input_ids = torch.tensor([[1, 5, 9, 2]])
    for name, cfg_cls, model_cls, planner_cls, extra in (
      ("T5-gated", T5Config, T5EncoderModel, T5EncoderTensorParallelismPlanner,
       dict(is_gated_act=True, feed_forward_proj="gated-gelu")),
      ("T5-act", T5Config, T5EncoderModel, T5EncoderTensorParallelismPlanner,
       dict(is_gated_act=False, feed_forward_proj="relu")),
      ("UMT5", UMT5Config, UMT5EncoderModel, UMT5EncoderTensorParallelismPlanner,
       dict(is_gated_act=True, feed_forward_proj="gated-gelu")),
    ):
      torch.manual_seed(41)
      cfg = cfg_cls(vocab_size=32,
                    d_model=16,
                    d_kv=4,
                    d_ff=32,
                    num_layers=1,
                    num_heads=4,
                    dropout_rate=0.0,
                    **extra)
      ref_te, tp_te = model_cls(cfg).eval(), model_cls(cfg).eval()
      tp_te.load_state_dict(ref_te.state_dict())
      planner_cls().parallelize_text_encoder(tp_te, mesh)
      with torch.no_grad():
        ref_out = ref_te(input_ids=input_ids).last_hidden_state
        tp_out = tp_te(input_ids=input_ids).last_hidden_state
      _check(torch.allclose(tp_out, ref_out, atol=1e-4, rtol=1e-4),
             f"{name} TP forward mismatch: max={(tp_out - ref_out).abs().max().item()}", group)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
@pytest.mark.parametrize("tp_size", [2, 4])
def test_zero_dtensor_sp_collectives_and_emulated_ar_gloo(tmp_path, tp_size: int) -> None:
  mp.spawn(
    _run_gloo,
    args=(tp_size, f"file://{tmp_path}/sp-gloo-tp{tp_size}", _check_sp_collectives_gloo),
    nprocs=tp_size,
  )


def test_text_encoder_record_plans_records_replicate_style_flags() -> None:
  from torch.distributed.tensor import Replicate
  from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

  from cache_dit.distributed.text_encoders.register import TextEncoderTensorParallelismPlanner

  planner = TextEncoderTensorParallelismPlanner()
  encoder = nn.Module()
  encoder.proj = nn.Linear(4, 4)
  planner.record_plans(
    encoder,
    [{
      "proj": ColwiseParallel(output_layouts=Replicate()),
      "out": RowwiseParallel(),
    }],
  )
  assert encoder._tp_layer_style_flags == {"proj": (True, True), "out": (False, True)}
  assert encoder._colwise_layers == ["proj"]
  assert encoder._rowwise_layers == ["out"]
  with pytest.raises(ValueError, match="conflicting replicate layouts"):
    planner.record_plans(
      encoder,
      [{
        "proj": ColwiseParallel(output_layouts=Replicate()),
      }, {
        "proj": ColwiseParallel(),
      }],
    )
