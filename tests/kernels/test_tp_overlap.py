"""Unit, TP2, TP4, and TP2-subgroup tests for SM120 GEMM + PCIe AR/RS/AG overlap."""

from __future__ import annotations

import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch._dynamo.source import ConstantSource
from torch._inductor import config as inductor_config
from torch._inductor import cudagraph_trees
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.distributed import _symmetric_memory as symm
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ParallelStyle, RowwiseParallel
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import cache_dit
from cache_dit.distributed import dispatch as dist_dispatch
from cache_dit.distributed import tp_overlap as tp_overlap_mod
from cache_dit.distributed.config import ParallelismConfig
from cache_dit.distributed.tensor_parallel import (
  ActivationLayout,
  ColumnParallelLinear,
  LinearShardSpec,
  RowParallelLinear,
  TPGroupRuntime,
  parallelize_module,
)
from cache_dit.distributed.tp_overlap import (
  enable_tp_overlap,
  release_tp_overlap,
  tp_overlap_context,
)
from cache_dit.distributed.transformers.register import TensorParallelismPlanner
from cache_dit.kernels import (
  cuda_ext_is_available,
  gc_tp_plans,
  gc_tp_bf16_allgather_gemm,
  gc_tp_bf16_gemm_allreduce,
  gc_tp_bf16_gemm_reducescatter,
  gc_tp_fp8_allgather_gemm,
  gc_tp_fp8_gemm_allreduce,
  gc_tp_fp8_scaled_gemm_allreduce,
  gc_tp_fp8_scaled_gemm_reducescatter,
  gc_tp_svdq_w8a8_allgather_gemm,
  gc_tp_svdq_w8a8_gemm_allreduce,
  gc_tp_svdq_w8a8_gemm_reducescatter,
  svdq_gemm_w8a8,
  svdq_quantize_w8a8,
)
from cache_dit.kernels import gc_tp as gc_tp_mod
from cache_dit.kernels.cuda_ext import _get_required_ops_module
from cache_dit.kernels.fp8 import fp8_gemm, fp8_quantize_torch
from cache_dit.quantization import dispatch as quant_dispatch
from cache_dit.quantization.config import QuantizeConfig
from cache_dit.quantization.fp8.linear import QW8A8Linear
from cache_dit.quantization.serialization import save_quantized_component
from cache_dit.quantization.svdquant.wNa8 import SVDQW8A8Linear

_MODES = ("per_row", "per_tensor", "per_block")
_HEADER_BYTES = 512
_FOUR_MIB = 4 << 20
_BF16_PATTERNS = 65536


def _make_fake_slab(marker_rank: int | None = None) -> torch.Tensor:
  buf = torch.zeros(64, dtype=torch.uint8)
  if marker_rank is not None:
    buf[:8].view(torch.int64)[0] = gc_tp_mod._ipc_marker(marker_rank)
  return buf


def _patch_fake_overlap_env(
  monkeypatch: pytest.MonkeyPatch,
  *,
  size: int = 2,
  uuids: tuple[str, ...] | None = None,
  accessible: tuple[frozenset[str], ...] | None = None,
  capability: tuple[int, int] = (12, 0),
  ops: object | None = None,
  on_gather: object | None = None,
  on_barrier: object | None = None,
  on_sync: object | None = None,
  on_empty: object | None = None,
  on_rendezvous: object | None = None,
) -> object:
  uuids = uuids or tuple(f"uuid-{i}" for i in range(size))
  accessible = accessible or tuple(frozenset(uuids) for _ in range(size))

  def _gather(output_list: list[object], obj: object, group: object = None) -> None:
    if on_gather is not None:
      on_gather(obj)
    output_list[0] = obj
    for idx in range(1, size):
      output_list[idx] = (gc_tp_mod._PeerState(None, obj.signature, uuids[idx], accessible[idx],
                                               obj.env_error, obj.device_props) if isinstance(
                                                 obj, gc_tp_mod._PeerState) else obj)

  ops = ops or SimpleNamespace(gc_tp_fp8_plan=object(), gc_tp_pcie_workspace=object())
  monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
  monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
  monkeypatch.setattr(gc_tp_mod, "cuda_ext_is_available", lambda: True)
  monkeypatch.setattr(gc_tp_mod, "_get_required_ops_module", lambda: ops)
  monkeypatch.setattr(gc_tp_mod, "_HAS_ORDERED_EFFECTS", True)
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
  monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
  monkeypatch.setattr(torch.cuda, "device_count", lambda: len(uuids))
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: capability)
  monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda _a, b: uuids[b] in accessible[0])
  monkeypatch.setattr(
    torch.cuda,
    "get_device_properties",
    lambda d: SimpleNamespace(uuid=uuids[d if isinstance(d, int) else d.index],
                              multi_processor_count=188,
                              clock_rate=2_617_000),
  )
  monkeypatch.setattr(torch.cuda, "current_stream",
                      lambda _d: SimpleNamespace(synchronize=lambda: None))
  monkeypatch.setattr(torch.cuda, "synchronize", on_sync or (lambda _d: None))
  monkeypatch.setattr(dist, "all_gather_object", _gather)
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: size)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  monkeypatch.setattr(dist, "is_initialized", lambda: True)
  monkeypatch.setattr(dist, "barrier", on_barrier or (lambda **_kw: None))
  monkeypatch.setattr(gc_tp_mod.symm, "empty", on_empty or (lambda *_a, **_kw: _make_fake_slab()))
  peer_slabs = {p: _make_fake_slab(p) for p in range(size)}
  default_handle = SimpleNamespace(get_buffer=lambda p, _s, _d: peer_slabs[p])
  monkeypatch.setattr(gc_tp_mod.symm, "rendezvous", on_rendezvous
                      or (lambda _l, _g: default_handle))
  return SimpleNamespace(size=lambda: size, rank=lambda: 0)


class _RowwiseSeqPlanner(TensorParallelismPlanner):

  def _apply(
    self,
    transformer: nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> tuple[nn.Module, list[dict[str, ParallelStyle]]]:
    plan = {
      name: RowwiseParallel()
      for name, module in transformer.named_children() if isinstance(module, nn.Linear)
    }
    return parallelize_module(transformer, self.mesh(parallelism_config), plan), [plan]


def _save_rowwise_checkpoint(path: Path, mode: str, k: int, n: int, bias: bool) -> None:
  torch.manual_seed(17)
  layer = QW8A8Linear(k, n, mode, bias)
  weight = torch.zeros(layer.qweight.shape, dtype=torch.bfloat16)
  weight[:n, :k] = torch.randn(n, k, dtype=torch.bfloat16) * 0.25
  layer.qweight, layer.wscales = fp8_quantize_torch(weight, mode=mode, is_weight=True)
  if bias:
    layer.bias.zero_()
    layer.bias[:n].copy_(torch.randn(n, dtype=torch.bfloat16) * 0.1)
  config = QuantizeConfig(backend="CACHE_DIT", quant_type=f"float8_{mode}", regional_quantize=False)
  save_quantized_component(nn.Sequential(layer), path, "transformer", config)


def _rank_order_bf16_sum(partial: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
  gathered = [torch.empty_like(partial) for _ in range(group.size())]
  dist.all_gather(gathered, partial, group=group)
  acc = gathered[0]
  for peer in gathered[1:]:
    acc = acc + peer
  return acc


def _has_peer_sm120_gpus(count: int) -> bool:
  if not cuda_ext_is_available() or torch.cuda.device_count() < count:
    return False
  if not hasattr(_get_required_ops_module(), "gc_tp_fp8_plan"):
    return False
  if any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(count)):
    return False
  return all(
    torch.cuda.can_device_access_peer(i, j) for i in range(count) for j in range(count) if i != j)


# -------------------------------------------------------------------------------------------------
# CPU Unit Tests (FakeTensor, Row-Count Heuristics, Phase 0 Lifecycle/LRU, Pure-Local Discovery)
# -------------------------------------------------------------------------------------------------


def test_overlap_fake_registration_and_metadata_guards() -> None:
  with FakeTensorMode():
    a = torch.empty((33, 128), dtype=torch.float8_e4m3fn, device="cuda")
    w = torch.empty((64, 128), dtype=torch.float8_e4m3fn, device="cuda")
    sx = torch.empty((33, ), dtype=torch.float32, device="cuda")
    sw = torch.empty((64, ), dtype=torch.float32, device="cuda")
    unit_out = gc_tp_fp8_gemm_allreduce(a, w, 1)
    scaled_out = gc_tp_fp8_scaled_gemm_allreduce(a, w, sx, sw, 2)
    assert isinstance(unit_out, FakeTensor) and unit_out.shape == (33, 64)
    assert unit_out.dtype == torch.float8_e4m3fn and scaled_out.dtype == torch.bfloat16

    # ReduceScatter ops: explicit local_m (odd M=33 -> rank 0 gets 17, rank 1 gets 16).
    rs_fp8_r0 = gc_tp_fp8_scaled_gemm_reducescatter(a, w, sx, sw, 2, 1, 17)
    rs_fp8_r1 = gc_tp_fp8_scaled_gemm_reducescatter(a, w, sx, sw, 2, 1, 16)
    assert isinstance(rs_fp8_r0, FakeTensor) and rs_fp8_r0.shape == (17, 64)
    assert rs_fp8_r1.shape == (16, 64) and rs_fp8_r0.dtype == torch.bfloat16

    x = torch.empty((32, 17), dtype=torch.bfloat16, device="cuda")
    w_bf16 = torch.empty((16, 17), dtype=torch.bfloat16, device="cuda")
    bf16_out = gc_tp_bf16_gemm_allreduce(x, w_bf16, 3)
    assert isinstance(bf16_out, FakeTensor) and bf16_out.shape == (32, 16)
    rs_bf16 = gc_tp_bf16_gemm_reducescatter(x, w_bf16, 3, 2, 8)
    assert isinstance(rs_bf16, FakeTensor) and rs_bf16.shape == (16, 16)

    # AllGather ops: local chunk -> full global_m * batch_size output.
    x_ag = torch.empty((32, 16), dtype=torch.bfloat16, device="cuda")
    w_ag = torch.empty((16, 16), dtype=torch.bfloat16, device="cuda")
    ag_fp8 = gc_tp_fp8_allgather_gemm(a[:17], w, sx[:17], sw, 5, 33, 1)
    ag_bf16 = gc_tp_bf16_allgather_gemm(x_ag, w_ag, 6, 32, 2)
    assert isinstance(ag_fp8, FakeTensor) and ag_fp8.shape == (33, 64)
    assert isinstance(ag_bf16, FakeTensor) and ag_bf16.shape == (64, 16)

    act = torch.empty((128, 128), dtype=torch.float8_e4m3fn, device="cuda")
    wgt = torch.empty((128, 128), dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.empty((128, ), dtype=torch.float32, device="cuda")
    lora = torch.empty((128, 32), dtype=torch.bfloat16, device="cuda")
    svdq_out = gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, scales, scales, lora, lora, 4, 97)
    svdq_no_lora = gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, scales, scales, None, None, 4, 97)
    assert isinstance(svdq_out, FakeTensor) and svdq_out.shape == svdq_no_lora.shape == (128, 128)
    svdq_rs = gc_tp_svdq_w8a8_gemm_reducescatter(act, scales, lora, act, scales, lora, wgt, scales,
                                                 lora, 4, 33, 1, 17)
    svdq_rs_m1 = gc_tp_svdq_w8a8_gemm_reducescatter(act[:0], scales[:0], None, act, scales, None,
                                                    wgt, scales, None, 4, 1, 1, 0)
    x_svdq_ag = torch.empty((34, 128), dtype=torch.bfloat16, device="cuda")
    smooth_svdq = torch.empty((128, ), dtype=torch.bfloat16, device="cuda")
    lora_down_svdq = torch.empty((32, 128), dtype=torch.bfloat16, device="cuda")
    svdq_ag = gc_tp_svdq_w8a8_allgather_gemm(x_svdq_ag, wgt, scales, smooth_svdq, lora_down_svdq,
                                             lora, smooth_svdq, 4, 33, 2)
    svdq_ag_m1 = gc_tp_svdq_w8a8_allgather_gemm(x_svdq_ag[:0], wgt, scales, smooth_svdq, None, None,
                                                None, 4, 1, 1)
    assert isinstance(svdq_rs, FakeTensor) and svdq_rs.shape == (17, 128)
    assert isinstance(svdq_rs_m1, FakeTensor) and svdq_rs_m1.shape == (0, 128)
    assert isinstance(svdq_ag, FakeTensor) and svdq_ag.shape == (66, 128)
    assert isinstance(svdq_ag_m1, FakeTensor) and svdq_ag_m1.shape == (1, 128)

    for bad_call in (
        lambda: gc_tp_fp8_gemm_allreduce(a.to(torch.bfloat16), w, 1),
        lambda: gc_tp_fp8_gemm_allreduce(
          a, torch.empty((8, 128), dtype=torch.float8_e4m3fn, device="cuda"), 1),
        lambda: gc_tp_fp8_scaled_gemm_allreduce(a, w, sx.to(torch.bfloat16), sw, 2),
        lambda: gc_tp_fp8_scaled_gemm_reducescatter(a, w, sx, sw, 2, 0, 17),
        lambda: gc_tp_bf16_gemm_allreduce(
          x, torch.empty((12, 17), dtype=torch.bfloat16, device="cuda"), 3),
        lambda: gc_tp_bf16_gemm_reducescatter(x, w_bf16, 3, 3, 10),
        lambda: gc_tp_fp8_allgather_gemm(a[:17], w, sx[:17], sw, 5, 0, 1),
        lambda: gc_tp_bf16_allgather_gemm(x[:16], w_bf16, 6, 32, 2),
        lambda: gc_tp_bf16_allgather_gemm(x_ag, w_ag, 6, 32, 0),
        lambda: gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, scales, scales, lora, None, 4, 97),
        lambda: gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, scales, scales, None, None, 4, 0),
        lambda: gc_tp_svdq_w8a8_gemm_allreduce(
          torch.empty((64, 128), dtype=torch.float8_e4m3fn, device="cuda"), wgt, scales[:64],
          scales, None, None, 4, 64),
    ):
      with pytest.raises(RuntimeError):
        bad_call()


def test_select_row_counts_modes_and_hardware_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
  assert gc_tp_mod._select_row_counts(None, 4096, 8192, None) == (32, 4064)
  assert gc_tp_mod._select_row_counts("per_row", 64, 128, None) == (64, )
  assert gc_tp_mod._select_row_counts("per_row", 97, 24, (48, 49)) == (48, 49)
  for mode, m, n_pad, align, min_segs in (
    ("per_row", 4096, 3072, 32, 4),
    ("bf16", 2056, 5376, 8, 6),
    ("svdq_w8a8", 2048, 5376, 128, 8),
  ):
    rows = gc_tp_mod._select_row_counts(mode, m, n_pad, None)
    assert sum(rows) == m and len(rows) >= min_segs and all(r > 0 and r % align == 0 for r in rows)

  dev = torch.device("cuda", 0)
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_properties",
                      lambda _d: SimpleNamespace(multi_processor_count=188, clock_rate=2_617_000))
  fp8_6000 = gc_tp_mod._select_row_counts("per_row", 2136, 5376, None, k_pad=2688, device=dev)
  bf16_6000 = gc_tp_mod._select_row_counts("bf16", 2136, 5376, None, k_pad=7168, device=dev)
  svdq_6000 = gc_tp_mod._select_row_counts("svdq_w8a8", 2176, 5376, None, k_pad=3584, device=dev)
  assert sum(fp8_6000) == 2136 and fp8_6000[0] == 64
  assert sum(bf16_6000) == 2136 and bf16_6000[0] >= 256
  assert svdq_6000 == (256, 512, 1024, 384)
  # R_RS = 2 * R_AR: RS compute-to-comm ratio is double AR on identical geometry.
  r_ar = gc_tp_mod._compute_to_comm_ratio("per_row", 2688, 2, dev, collective="all_reduce")
  r_rs = gc_tp_mod._compute_to_comm_ratio("per_row", 2688, 2, dev, collective="reduce_scatter")
  assert r_ar is not None and r_rs is not None and abs(r_rs - 2.0 * r_ar) < 1e-9

  monkeypatch.setattr(torch.cuda, "get_device_properties",
                      lambda _d: SimpleNamespace(multi_processor_count=110, clock_rate=2_300_000))
  bf16_5000 = gc_tp_mod._select_row_counts("bf16", 2136, 5376, None, k_pad=7168, device=dev)
  assert sum(bf16_5000) == 2136 and bf16_5000[-3:] == (384, 256, 128) and bf16_5000[0] > 384


def test_negotiate_schedule_k_uses_group_max(monkeypatch: pytest.MonkeyPatch) -> None:
  per_rank = {0: [2560, 2432], 1: [2432, 2560]}

  def _gather(output_list: list[object], obj: object, group: object = None) -> None:
    for idx in range(len(output_list)):
      output_list[idx] = per_rank[idx]

  monkeypatch.setattr(dist, "all_gather_object", _gather)
  assert gc_tp_mod._negotiate_schedule_k(None, 2, per_rank[0]) == [2560, 2560]
  assert gc_tp_mod._negotiate_schedule_k(None, 2, []) == []

  per_rank.update({0: [2560], 1: [2560, 2432]})
  with pytest.raises(ValueError, match="number of row-chunked gc_tp layers"):
    gc_tp_mod._negotiate_schedule_k(None, 2, per_rank[0])


def test_negotiate_group_requires_identical_device_props(monkeypatch: pytest.MonkeyPatch) -> None:
  sig = [((128, ), "per_row", None)]
  g2 = _patch_fake_overlap_env(monkeypatch, size=2, uuids=("u0", "u1"))

  def _gather(output_list: list[object], obj: object, group: object = None) -> None:
    peer = gc_tp_mod._PeerState(None, obj.signature, "u1", obj.accessible_uuids, obj.env_error,
                                (110, 2_300_000))
    output_list[0] = obj
    output_list[1] = peer

  monkeypatch.setattr(dist, "all_gather_object", _gather)
  with pytest.raises(RuntimeError, match="same SM count and clock rate"):
    gc_tp_mod._negotiate_group(g2, 2, None, sig)


def test_dynamic_plan_verify_rows_across_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
  g2 = _patch_fake_overlap_env(monkeypatch, size=2)
  plan = gc_tp_mod._DynamicScaledPlan(SimpleNamespace(),
                                      None,
                                      128,
                                      256,
                                      "bf16",
                                      tp_size=2,
                                      collective="all_reduce",
                                      group=g2)
  rs_plan = gc_tp_mod._DynamicScaledPlan(SimpleNamespace(),
                                         None,
                                         128,
                                         256,
                                         "bf16",
                                         tp_size=2,
                                         collective="reduce_scatter",
                                         group=g2)
  # Disabled by default, so the guard never enters a collective.
  plan._verify_rows(64, 1, (32, 32), ())
  monkeypatch.setenv("CACHE_DIT_GC_TP_VERIFY_ROWS", "1")

  def _gather_mirrored(output_list: list[object], obj: object, group: object = None) -> None:
    m, batch, rows, peer_rows = obj
    output_list[0] = obj
    output_list[1] = (m, batch, peer_rows, rows)

  monkeypatch.setattr(dist, "all_gather_object", _gather_mirrored)
  # ReduceScatter mirrors the chunks, so rank r's local rows must equal rank p's peer rows.
  rs_plan._verify_rows(64, 1, (32, 32), (48, 16))

  def _gather_diverged(output_list: list[object], obj: object, group: object = None) -> None:
    output_list[0] = obj
    output_list[1] = (obj[0], obj[1], (64, ), ())

  monkeypatch.setattr(dist, "all_gather_object", _gather_diverged)
  with pytest.raises(RuntimeError, match="row schedule diverged"):
    rs_plan._verify_rows(64, 1, (32, 32), (48, 16))
  with pytest.raises(RuntimeError, match="row schedule diverged"):
    plan._verify_rows(64, 1, (32, 32), ())


def test_module_tp_flags_zero_import_probe(monkeypatch: pytest.MonkeyPatch) -> None:
  import sys

  from cache_dit.distributed import config as dist_config
  from cache_dit.distributed.tensor_parallel.layers import TensorParallelLinear

  _grp = lambda name: type("_G", (), {"group_name": name})()
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  rt = TPGroupRuntime(_grp("tp"))

  plain = nn.Sequential(nn.Linear(8, 8, dtype=torch.bfloat16))
  assert dist_config.tp_linear_class() is TensorParallelLinear
  assert dist_config.module_tp_flags(plain) == (False, False, False)

  sp_model = nn.Sequential(
    RowParallelLinear(nn.Linear(8, 8, dtype=torch.bfloat16), rt, LinearShardSpec(mode="rowwise"),
                      ActivationLayout("shard_last", "shard_seq")))
  assert dist_config.module_tp_flags(sp_model) == (True, False, True)

  overlap_model = nn.Sequential(
    RowParallelLinear(nn.Linear(8, 8, dtype=torch.bfloat16), rt, LinearShardSpec(mode="rowwise"),
                      ActivationLayout("shard_last", "replicate")))
  overlap_model._cache_dit_tp_overlap_sessions = [object()]
  assert dist_config.module_tp_flags(overlap_model) == (True, True, False)

  # The probe stays zero-import: a default DTensor run never sees the native layer class.
  monkeypatch.delitem(sys.modules, "cache_dit.distributed.tensor_parallel.layers")
  assert dist_config.tp_linear_class() is None
  assert dist_config.module_tp_flags(sp_model) == (False, False, False)


def test_negotiate_ipc_lifecycle_and_dynamic_lru(monkeypatch: pytest.MonkeyPatch) -> None:
  gathers = 0
  sig = [((128, ), "per_row", None)]

  def _count(_obj: object) -> None:
    nonlocal gathers
    gathers += 1

  g2 = _patch_fake_overlap_env(monkeypatch, size=2, on_gather=_count)
  assert gc_tp_mod._negotiate_group(g2, 2, None, sig) is not None and gathers == 1

  for env_key, env_val in (("NCCL_P2P_DISABLE", "1"), ("NCCL_P2P_LEVEL", "LOC"), ("NCCL_P2P_LEVEL",
                                                                                  "loc")):
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
    monkeypatch.setenv(env_key, env_val)
    with pytest.raises(RuntimeError, match="NCCL_P2P_DISABLE=1"):
      gc_tp_mod._negotiate_group(g2, 2, None, sig)

  g_no_p2p = _patch_fake_overlap_env(
    monkeypatch,
    size=2,
    uuids=("u0", "u1"),
    accessible=(frozenset(("u0", )), frozenset(("u1", ))),
  )
  with pytest.raises(RuntimeError, match="distinct local GPU with access to every peer"):
    gc_tp_mod._negotiate_group(g_no_p2p, 2, None, sig)

  class _Ws:

    rs_scratch_calls: int = 0

    def __init__(self,
                 slabs: list[torch.Tensor],
                 rank: int,
                 include_flashinfer: bool = True) -> None:
      self.slabs = slabs
      self.include_flashinfer = include_flashinfer

    def ensure_rs_send_scratch(self) -> None:
      _Ws.rs_scratch_calls += 1

  class _Handle:

    def __init__(self, bad_marker: bool = False) -> None:
      self._peers = {p: _make_fake_slab(99 if bad_marker else p) for p in range(2)}

    def get_buffer(self, peer: int, _s: object, _d: object) -> torch.Tensor:
      return self._peers[peer]

  class _Plan:
    fail_on: int = 0
    calls: int = 0
    last_ws_args: tuple[object, ...] = ()

    @staticmethod
    def max_workspace_capacity_bytes(tp_size: int) -> int:
      return (12 << 20) if tp_size == 2 else (8 << 20)

    @staticmethod
    def workspace_bytes(whole: int, size: int, include_flashinfer: bool = True) -> int:
      _Plan.last_ws_args = (whole, size, include_flashinfer)
      return 64

    def __init__(self,
                 ws: object,
                 m: int,
                 n: int,
                 k: int,
                 rows: tuple[int, ...],
                 mode_id: int,
                 collective: int = 0,
                 batch_size: int = 1,
                 peer_rows: tuple[int, ...] = ()) -> None:
      self.ws, self.m, self.rows = ws, m, rows
      self.collective, self.batch_size, self.peer_rows = collective, batch_size, peer_rows
      _Plan.calls += 1
      if _Plan.fail_on and _Plan.calls == _Plan.fail_on:
        raise RuntimeError("simulated plan failure")

    def run_scaled(self, *_a: object) -> None:
      pass

  events: list[str] = []
  ws_ref: list[weakref.ref[object]] = []
  h_ref: list[weakref.ref[object]] = []
  local_slabs: list[torch.Tensor] = []
  bad_peer_marker = [False]

  def _on_empty(*_a: object, **_kw: object) -> torch.Tensor:
    slab = _make_fake_slab()
    local_slabs.append(slab)
    return slab

  def _on_barrier(**_kw: object) -> None:
    if local_slabs:
      slot = local_slabs[-1][:16].view(torch.int64)
      if slot[0].item() == gc_tp_mod._ipc_marker(0) and slot[1].item() == 0:
        slot[1] = 99 if bad_peer_marker[0] else gc_tp_mod._ipc_marker(1)
    events.append(f"barrier:ws={ws_ref[-1]() is not None}:h={h_ref[-1]() is not None}"
                  if ws_ref and h_ref else "barrier:init")

  fake_ops = SimpleNamespace(
    gc_tp_pcie_workspace=lambda s, r, inc=True:
    (ws := _Ws(s, r, inc), ws_ref.append(weakref.ref(ws)))[0],
    gc_tp_fp8_plan=_Plan,
  )
  group = _patch_fake_overlap_env(
    monkeypatch,
    capability=(8, 9),
    ops=fake_ops,
    on_sync=lambda _d: events.append("sync"),
    on_barrier=_on_barrier,
    on_empty=_on_empty,
    on_rendezvous=lambda _l, _g: (h := _Handle(), h_ref.append(weakref.ref(h)))[0],
  )
  with pytest.raises(RuntimeError, match="SM120 required"):
    gc_tp_mod.open_gc_tp_session(group, [(128, 128, "per_row")])

  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))

  # Phase 0: IPC addressing mismatch fails loudly.
  bad_peer_marker[0] = True
  with pytest.raises(RuntimeError, match="IPC addressing mismatch"):
    gc_tp_mod.open_gc_tp_session(group, [(128, 128, "per_row")])
  bad_peer_marker[0] = False

  for bad_req, pattern in (
    (((32, 12, 17), "bf16", None), "Invalid physical N or K"),
    (((64, 128, 128), "svdq_w8a8", None), "M multiple of 128"),
    (((256, 128, 128), "svdq_w8a8", (64, 192)), "row segments must be multiples of 128"),
  ):
    with pytest.raises(ValueError, match=pattern):
      with gc_tp_plans(group, [bad_req]):
        pass

  # Build failure unmaps peer workspace/handle before barrier and leaks zero plan IDs.
  _Plan.calls, _Plan.fail_on = 0, 2
  events.clear()
  plans_before = len(gc_tp_mod._plans)
  with pytest.raises(RuntimeError, match="simulated plan failure"):
    with gc_tp_plans(group, [((32, 16, 16), "per_row", None), ((64, 16, 16), "per_row", None)]):
      pass
  assert len(gc_tp_mod._plans) == plans_before and events[-1] == "barrier:ws=False:h=False"

  # Dynamic session uses include_flashinfer=False (single-arena 48 MiB slab on TP2), dedup,
  # (m, batch_size) LRU with capture pinning, and idempotent ordered teardown.
  _Plan.calls, _Plan.fail_on = 0, 0
  events.clear()
  session = gc_tp_mod.open_gc_tp_session(
    group,
    [(128, 128, "per_row", "all_reduce"), (128, 128, "per_row", "all_reduce")],
  )
  assert _Plan.last_ws_args == (12 << 20, 2, False)
  assert len(gc_tp_mod._plans) == plans_before + 1 and session.bindings[0] == session.bindings[1]

  dyn = gc_tp_mod._DynamicScaledPlan(_Plan, object(), 128, 144, "per_row", max_entries=2)
  for m in (16, 64, 16, 96):
    dyn.run_scaled(SimpleNamespace(size=lambda _d, m=m: m), None, None, None, None)
  assert list(dyn._cache.keys()) == [(16, 1), (96, 1)]

  # Capture hit pins (16, 1) against LRU eviction; capture miss raises RuntimeError.
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
  dyn.run_scaled(SimpleNamespace(size=lambda _d: 16), None, None, None, None)
  assert (16, 1) in dyn._pinned_keys
  with pytest.raises(RuntimeError, match="CUDA Graph capture"):
    dyn.run_scaled(SimpleNamespace(size=lambda _d: 256), None, None, None, None)
  with pytest.raises(RuntimeError, match="Cannot close tp_overlap IPC workspace"):
    session.close()
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
  dyn.run_scaled(SimpleNamespace(size=lambda _d: 128), None, None, None, None)
  assert (16, 1) in dyn._cache and (96, 1) not in dyn._cache and (128, 1) in dyn._cache
  dyn.clear()
  assert dyn._cache == {} and dyn._pinned_keys == set() and dyn._workspace is None

  # Teardown syncs, double-barriers, and is idempotent.
  events.clear()
  detached: list[int] = []
  session.add_detach(lambda: detached.append(1))
  tf = SimpleNamespace(_cache_dit_tp_overlap_sessions=[session])
  release_tp_overlap(SimpleNamespace(transformer=tf))
  release_tp_overlap(SimpleNamespace(transformer=tf))
  assert detached == [1] and not hasattr(tf, "_cache_dit_tp_overlap_sessions")
  assert len(gc_tp_mod._plans) == plans_before
  assert events == ["sync", "barrier:ws=True:h=True", "barrier:ws=False:h=False"]

  # Unregistered process group closes without barriers.
  events.clear()
  session2 = gc_tp_mod.open_gc_tp_session(group, [(128, 128, "per_row")])
  events.clear()
  monkeypatch.setattr(dist,
                      "get_rank",
                      lambda group=None: (_ for _ in ()).throw(ValueError("destroyed")))
  session2.close()
  assert events == []

  # ReduceScatter sessions eagerly warm rs_send_scratch on the default allocator without
  # constructing a throwaway Plan, and closing a session with CUDA-Graph-pinned plans retires
  # Dynamo/CUDAGraphTrees before IPC teardown.
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  _Plan.calls = 0
  _Ws.rs_scratch_calls = 0
  session_rs = gc_tp_mod.open_gc_tp_session(group, [(128, 128, "per_row", "reduce_scatter")])
  assert _Plan.calls == 0 and _Ws.rs_scratch_calls == 1
  plan_id = session_rs.bindings[0]
  assert gc_tp_mod._resolve_rs_local_m(5, 1, plan_id, -1) == 3
  assert gc_tp_mod._resolve_rs_local_m(5, 1, plan_id, 3) == 3
  with pytest.raises(RuntimeError):
    gc_tp_mod._resolve_rs_local_m(5, 1, plan_id, 2)
  with pytest.raises(RuntimeError, match="Unknown tp_overlap plan id"):
    gc_tp_mod._resolve_rs_local_m(5, 1, 999999, -1)
  shape_env = ShapeEnv(duck_shape=False)
  sym = lambda v, k: shape_env.create_symintnode(
    shape_env.create_symbol(v, source=ConstantSource(k)), hint=v)
  sym_m, sym_plan, sym_lm = sym(65, "m"), sym(plan_id, "plan"), sym(33, "lm")
  plan_sym = sym_plan.node.expr
  assert gc_tp_mod._resolve_rs_local_m(sym_m, 1, sym_plan, sym_lm) == sym_lm
  assert plan_sym not in shape_env.replacements
  assert int(gc_tp_mod._resolve_rs_local_m(sym_m, 1, sym_plan, -1)) == 33
  assert shape_env.replacements[plan_sym] == plan_id
  with pytest.raises(RuntimeError, match="Unknown tp_overlap plan id"):
    gc_tp_mod._resolve_rs_local_m(sym_m, 1, sym(999999, "bad"), -1)
  gc_tp_mod._plans[plan_id]._pinned_keys.add((64, 1))
  events.clear()
  monkeypatch.setattr(torch._dynamo, "reset", lambda: events.append("dynamo_reset"))
  session_rs.close()
  assert events == [
    "dynamo_reset",
    "sync",
    "barrier:ws=True:h=True",
    "barrier:ws=False:h=False",
  ]

  # Single-rank ensure_rs_send_scratch OOM aggregates across ranks and closes IPC cleanly.
  events.clear()
  orig_ensure = _Ws.ensure_rs_send_scratch
  monkeypatch.setattr(_Ws, "ensure_rs_send_scratch", lambda _self:
                      (_ for _ in ()).throw(RuntimeError("simulated scratch OOM")))
  with pytest.raises(RuntimeError, match="simulated scratch OOM"):
    gc_tp_mod.open_gc_tp_session(group, [(128, 128, "per_row", "reduce_scatter")])
  monkeypatch.setattr(_Ws, "ensure_rs_send_scratch", orig_ensure)
  assert events[-1] == "barrier:ws=False:h=False"

  # Row-chunked layers consume the negotiated schedule K in layer order; AllGather never does, so
  # an AG layer placed first must not shift the RS/AR schedule K that follows it.
  base_gather = dist.all_gather_object

  def _gather_with_peer_k(output_list: list[object], obj: object, group: object = None) -> None:
    if isinstance(obj, list) and obj and all(isinstance(v, int) for v in obj):
      for idx in range(len(output_list)):
        output_list[idx] = [v + 64 * idx for v in obj]
      return
    base_gather(output_list, obj, group)

  monkeypatch.setattr(dist, "all_gather_object", _gather_with_peer_k)
  mixed = gc_tp_mod.open_gc_tp_session(group, [(128, 4096, "bf16", "all_gather"),
                                               (256, 2560, "bf16", "reduce_scatter"),
                                               (256, 3072, "per_row", "all_reduce")])
  try:
    assert len(set(mixed.bindings)) == 3
    ag_plan, rs_plan, ar_plan = (gc_tp_mod._plans[pid] for pid in mixed.bindings)
    assert (ag_plan._k_pad, ag_plan._schedule_k_pad) == (4096, 4096)
    assert (rs_plan._k_pad, rs_plan._schedule_k_pad) == (2560, 2624)
    assert (ar_plan._k_pad, ar_plan._schedule_k_pad) == (3072, 3136)
  finally:
    mixed.close()


def test_tp_overlap_layer_discovery_guards_and_no_rebind(monkeypatch: pytest.MonkeyPatch) -> None:
  _grp = lambda name: type("_G", (), {"group_name": name})()
  group_a, group_b = _grp("tp_a"), _grp("tp_b")
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  rt_a, rt_b = TPGroupRuntime(group_a), TPGroupRuntime(group_b)

  def _row(inner, rt=rt_a, out_l="replicate", bias=None):
    return RowParallelLinear(inner,
                             rt,
                             LinearShardSpec(mode="rowwise"),
                             ActivationLayout("shard_last", out_l),
                             bias=bias)

  def _col(inner, rt=rt_a, in_l="shard_seq"):
    return ColumnParallelLinear(inner, rt, LinearShardSpec(mode="colwise"),
                                ActivationLayout(in_l, "shard_last"))

  fp8_ar = _row(QW8A8Linear(16, 16, mode="per_row", bias=False))
  fp8_rs = _row(QW8A8Linear(16, 16, mode="per_row", bias=False), out_l="shard_seq")
  fp8_ag = _col(QW8A8Linear(16, 16, mode="per_row", bias=False))
  svdq_ar = _row(SVDQW8A8Linear(128, 128, rank=32, bias=False))
  svdq_rs = _row(SVDQW8A8Linear(128, 128, rank=32, bias=False), out_l="shard_seq")
  svdq_ag = _col(SVDQW8A8Linear(128, 128, rank=32, bias=False))
  bf16_inner = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
  bf16_inner.weight.data = bf16_inner.weight.detach().t().contiguous().t()
  assert not bf16_inner.weight.is_contiguous()
  bf16_ar = _row(bf16_inner, bias=nn.Parameter(torch.zeros(16, dtype=torch.bfloat16)))
  ineligible = (
    _col(nn.Linear(16, 16, bias=False, dtype=torch.bfloat16), in_l="replicate"),
    nn.Linear(16, 16, bias=False, dtype=torch.bfloat16),
  )

  monkeypatch.setattr(tp_overlap_mod, "current_platform", SimpleNamespace(device_type="npu"))
  with pytest.raises(RuntimeError, match="CUDA SM120 GPUs.*npu"):
    enable_tp_overlap([nn.Sequential(bf16_ar)])
  with pytest.raises(RuntimeError, match="CUDA SM120 GPUs.*npu"):
    with tp_overlap_context(nn.Sequential(bf16_ar), row_sizes=[16]):
      pass
  monkeypatch.setattr(tp_overlap_mod, "current_platform", SimpleNamespace(device_type="cuda"))

  with patch.object(torch.Tensor, "is_cuda", property(lambda _self: True)):
    # Uneven colwise shards must be skipped on every rank, not only on the unaligned one.
    for full_out, local_ns, expected in ((4865, (2433, 2432), [False, False]),
                                         (4096, (2048, 2048), [True, True]), (0, (2433, 2432),
                                                                              [False, False])):
      found = [
        tp_overlap_mod._entry_for_layer(
          ColumnParallelLinear(nn.Linear(64, local_n, bias=False, dtype=torch.bfloat16), rt_a,
                               LinearShardSpec(mode="colwise", full_out_features=full_out),
                               ActivationLayout("shard_seq", "shard_last"))) is not None
        for local_n in local_ns
      ]
      assert found == expected
    aligned_entry = tp_overlap_mod._entry_for_layer(
      ColumnParallelLinear(nn.Linear(64, 2048, bias=False, dtype=torch.bfloat16), rt_a,
                           LinearShardSpec(mode="colwise", full_out_features=4096),
                           ActivationLayout("shard_seq", "shard_last")))
    assert aligned_entry is not None and aligned_entry[1].spec == (2048, 64, "bf16", "all_gather")

    with pytest.raises(ValueError, match="requires TP native FP8"):
      enable_tp_overlap([nn.Sequential(*ineligible)])

    model = nn.Sequential(fp8_ar, fp8_rs, fp8_ag, svdq_ar, svdq_rs, svdq_ag, bf16_ar, *ineligible)
    opened_specs: list[tuple[object, list[tuple[int, int, str, str]]]] = []
    closed = 0

    def _fake_open(group: object, specs: list[tuple[int, int, str, str]]):
      opened_specs.append((group, list(specs)))

      def _on_close(_ids: object) -> None:
        nonlocal closed
        closed += 1

      return gc_tp_mod.GcTpSession(SimpleNamespace(close=_on_close), [],
                                   list(range(1,
                                              len(specs) + 1)))

    monkeypatch.setattr(tp_overlap_mod, "open_gc_tp_session", _fake_open)
    sessions = enable_tp_overlap([model])
    assert opened_specs == [(group_a, [
      (16, 16, "per_row", "all_reduce"),
      (16, 16, "per_row", "reduce_scatter"),
      (16, 16, "per_row", "all_gather"),
      (128, 128, "svdq_w8a8", "all_reduce"),
      (128, 128, "svdq_w8a8", "reduce_scatter"),
      (128, 128, "svdq_w8a8", "all_gather"),
      (16, 16, "bf16", "all_reduce"),
    ])]
    assert enable_tp_overlap([model]) == sessions and len(opened_specs) == 1
    assert bf16_ar.linear.weight.is_contiguous()
    with pytest.raises(RuntimeError, match="TP overlap is active"):
      bf16_ar.replace_local_linear(nn.Linear(16, 16, bias=False, dtype=torch.bfloat16))

    # quantize() detaches the active session before replacing layers and rebinds every owner.
    import cache_dit.quantization.fp8 as fp8_quant_mod

    quantized: list[object] = []
    monkeypatch.setattr(fp8_quant_mod, "quantize_fp8", lambda mod, _cfg, **_kw:
                        (quantized.append(mod), mod)[1])
    closed_before, opened_before = closed, len(opened_specs)
    quant_dispatch.quantize(model, QuantizeConfig(backend="cache_dit", quant_type="float8_per_row"))
    assert quantized == [model]
    assert closed == closed_before + 1 and len(opened_specs) == opened_before + 1
    assert fp8_ar.is_overlap_active() and bf16_ar.is_overlap_active()

    incremental = nn.Sequential(_row(QW8A8Linear(16, 16, mode="per_row", bias=False)))
    assert len(enable_tp_overlap([model, incremental])) == 2 and len(opened_specs) == 3
    release_tp_overlap(incremental)
    assert closed == 2 and hasattr(model, "_cache_dit_tp_overlap_sessions")
    release_tp_overlap(model)
    assert closed == 3 and not fp8_ar.is_overlap_active() and not fp8_ag.is_overlap_active()

    # Releasing one owner cleanly detaches a compiled (OptimizedModule) sibling sharing the session.
    compiled_sibling = torch.compile(incremental, backend="eager")
    shared_sessions = enable_tp_overlap([model, compiled_sibling])
    delattr(compiled_sibling, "_cache_dit_tp_overlap_sessions")
    incremental._cache_dit_tp_overlap_sessions = list(shared_sessions)
    release_tp_overlap(model)
    assert closed == 4 and not hasattr(incremental, "_cache_dit_tp_overlap_sessions")

    @contextmanager
    def _fake_plans(_g: object, reqs: list[object]):
      yield list(range(10, 10 + len(reqs)))

    monkeypatch.setattr(tp_overlap_mod, "gc_tp_plans", _fake_plans)
    with tp_overlap_context(model, row_sizes=[64, 128]):
      assert fp8_ar._overlap_plan == {64: 10, 128: 11}
      assert fp8_rs._overlap_plan == {64: 12, 128: 13}
      assert fp8_ag._overlap_plan == {64: 14, 128: 15}
      assert svdq_ar._overlap_plan == {64: 16, 128: 16}
      assert svdq_rs._overlap_plan == {64: 17, 128: 18}
      assert svdq_ag._overlap_plan == {64: 19, 128: 20}
      assert bf16_ar._overlap_plan == {64: 21, 128: 22}
    assert not fp8_ar.is_overlap_active() and not bf16_ar.is_overlap_active()

    # Failure on a second group rolls back and closes the first group's session.
    fp8_b = _row(QW8A8Linear(16, 16, mode="per_row", bias=False), rt=rt_b)
    closed = 0
    monkeypatch.setattr(
      tp_overlap_mod,
      "open_gc_tp_session",
      lambda g, s: (_ for _ in ()).throw(RuntimeError("group_b failed"))
      if g is group_b else _fake_open(g, s),
    )
    with pytest.raises(RuntimeError, match="group_b failed"):
      enable_tp_overlap([nn.Sequential(fp8_ar, fp8_b)])
    assert closed == 1 and not fp8_ar.is_overlap_active()

    # Direct binding rejects pending few_shot, deferred callback waits for all transformers, and TP4 skips SP.
    pending_mod = nn.Sequential(fp8_ar)
    pending_mod._svdq_pending_quantization = True
    with pytest.raises(ValueError, match="few_shot"):
      enable_tp_overlap([pending_mod])
    with pytest.raises(ValueError, match="few_shot"):
      with tp_overlap_context(pending_mod, row_sizes=[16]):
        pass

    from cache_dit.quantization.svdquant.deferred import (
      register_deferred_few_shot_tp_overlap_callbacks, )
    from cache_dit.quantization.svdquant.ptq import (
      _register_post_quantize_callback,
      _run_post_quantize_callbacks,
    )

    m1, m2 = nn.Sequential(fp8_ar), nn.Sequential(svdq_rs)
    m1._svdq_pending_quantization = m2._svdq_pending_quantization = True
    events_cb: list[str] = []
    monkeypatch.setattr(
      tp_overlap_mod,
      "enable_tp_overlap",
      lambda mods: events_cb.append(f"overlap:{len(mods)}") or [],
    )
    assert register_deferred_few_shot_tp_overlap_callbacks([m1, m2]) is True
    _register_post_quantize_callback(m2,
                                     lambda _m: events_cb.append("compile"),
                                     callback_name="compile:transformer_2")
    m1._svdq_pending_quantization = False
    _run_post_quantize_callbacks(m1, few_shot_auto_compile=False)
    assert events_cb == []
    m2._svdq_pending_quantization = False
    _run_post_quantize_callbacks(m2, few_shot_auto_compile=False)
    assert events_cb == ["overlap:2", "compile"]

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    assert tp_overlap_mod._entry_for_layer(
      _row(nn.Linear(16, 16, bias=False, dtype=torch.bfloat16),
           rt=TPGroupRuntime(_grp("tp4")),
           out_l="shard_seq")) is None


def test_quantize_defers_overlap_rebind_until_few_shot_materializes(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.svdquant import wNaN as svdq_wNaN_mod
  from cache_dit.quantization.svdquant.ptq import _run_post_quantize_callbacks

  events: list[str] = []
  model = nn.Sequential(nn.Linear(8, 8))
  model._cache_dit_tp_overlap_sessions = [SimpleNamespace(close=lambda: events.append("close"))]

  def _arm(mod: nn.Module, _cfg: object) -> nn.Module:
    mod._svdq_pending_quantization = True
    return mod

  monkeypatch.setattr(svdq_wNaN_mod, "quantize_svdq_wNaN", _arm)
  monkeypatch.setattr(tp_overlap_mod, "enable_tp_overlap",
                      lambda mods: events.append(f"enable:{len(mods)}") or [])

  quantized = quant_dispatch.quantize(
    model,
    QuantizeConfig(quant_type="svdq_fp8_r32_dq",
                   regional_quantize=False,
                   svdq_kwargs={"smooth_strategy": "few_shot"}))
  assert quantized is model
  assert events == ["close"], "few-shot must not rebind overlap before materialization"

  model._svdq_pending_quantization = False
  _run_post_quantize_callbacks(model, few_shot_auto_compile=False)
  assert events == ["close", "enable:1"]


# -------------------------------------------------------------------------------------------------
# 2-GPU SM120 Tests (AR + B2 RS/AG Protocols + Mixed Session + FP8 Fused MLP + CUDA Graph)
# -------------------------------------------------------------------------------------------------


def _split_seq_chunk(tensor: torch.Tensor, rank: int, tp_size: int) -> torch.Tensor:
  m = tensor.size(1)
  base, rem = divmod(m, tp_size)
  start = rank * base + min(rank, rem)
  length = base + (1 if rank < rem else 0)
  return tensor[:, start:start + length].contiguous()


@torch.no_grad()
def _check_tp2_b2_rs_ag_and_fused_mlp(rank: int, device: torch.device,
                                      group: dist.ProcessGroup) -> None:
  from diffusers.models.attention import FeedForward

  ops = _get_required_ops_module()
  assert ops.gc_tp_fp8_plan.max_workspace_capacity_bytes(2) == 12 << 20
  assert ops.gc_tp_fp8_plan.max_workspace_capacity_bytes(4) == 8 << 20
  assert ops.gc_tp_fp8_plan.workspace_bytes(12 << 20, 2, False) == _HEADER_BYTES + 3 * (16 << 20)

  n_pad, k_pad = 1024, 1024
  q_row = lambda t, is_w=False: fp8_quantize_torch(t, mode="per_row", is_weight=is_w)
  session = gc_tp_mod.open_gc_tp_session(group, [
    (n_pad, k_pad, "per_row", "reduce_scatter"),
    (n_pad, k_pad, "per_block", "reduce_scatter"),
    (n_pad, k_pad, "bf16", "reduce_scatter"),
    (n_pad, k_pad, "per_row", "all_gather"),
    (n_pad, k_pad, "per_block", "all_gather"),
    (n_pad, k_pad, "bf16", "all_gather"),
    (n_pad, k_pad, "per_row", "all_reduce"),
    (256, 4096, "per_row", "all_gather"),
    (256, 4096, "bf16", "all_gather"),
  ])
  try:
    (p_rs_row, p_rs_blk, p_rs_bf16, p_ag_row, p_ag_blk, p_ag_bf16, p_ar_row, p_ag_wide,
     p_ag_stream) = session.bindings

    # Protocol A (ReduceScatter): odd (+ unaligned + Graph replay), >12 MiB multi-chunk, B=2.
    for batch_size, m in ((1, 4273), (1, 16560), (2, 4273)):
      local_m = (m + 1) // 2 if rank == 0 else m // 2
      torch.manual_seed(700 + rank + m + batch_size)
      x_bf16 = torch.randn(batch_size, m, k_pad, dtype=torch.bfloat16, device=device) * 0.25
      w_bf16 = torch.randn(n_pad, k_pad, dtype=torch.bfloat16, device=device) * 0.25
      ref_full = (x_bf16.reshape(-1, k_pad) @ w_bf16.t()).view(batch_size, m, n_pad)
      dist.all_reduce(ref_full, group=group)
      out_bf16 = gc_tp_bf16_gemm_reducescatter(x_bf16.reshape(-1, k_pad), w_bf16, p_rs_bf16,
                                               batch_size, local_m)
      torch.testing.assert_close(out_bf16,
                                 _split_seq_chunk(ref_full, rank, 2).reshape(-1, n_pad),
                                 rtol=2e-2,
                                 atol=6.5e-2)

      if m == 4273 and batch_size == 1:
        unaligned = torch.empty(m * k_pad + 1, dtype=torch.bfloat16,
                                device=device)[1:].view(m, k_pad)
        unaligned.copy_(x_bf16.reshape(m, k_pad))
        assert unaligned.data_ptr() % 16 != 0
        assert torch.equal(
          gc_tp_bf16_gemm_reducescatter(unaligned, w_bf16, p_rs_bf16, 1, local_m).view(torch.int16),
          out_bf16.view(torch.int16))
        eager_by_f = {
          f:
          gc_tp_bf16_gemm_reducescatter((x_bf16 * f).reshape(m, k_pad), w_bf16, p_rs_bf16, 1,
                                        local_m).clone()
          for f in (1.0, 1.25)
        }
        static_x, g_rs = x_bf16.reshape(m, k_pad).clone(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_rs):
          cap_rs = gc_tp_bf16_gemm_reducescatter(static_x, w_bf16, p_rs_bf16, 1, local_m)
        for f, want in eager_by_f.items():
          static_x.copy_(x_bf16.reshape(m, k_pad) * f)
          g_rs.replay()
          assert torch.equal(cap_rs.view(torch.int16), want.view(torch.int16))
        del g_rs
        x_flat = x_bf16.reshape(m, k_pad)
        for lm in (local_m, -1):
          for fn, call_args in (
            (lambda a, lm=lm: gc_tp_bf16_gemm_reducescatter(a, w_bf16, p_rs_bf16, 1, lm),
             (x_flat, )),
            (lambda a, pid, lm: gc_tp_bf16_gemm_reducescatter(a, w_bf16, pid, 1, lm),
             (x_flat, p_rs_bf16, lm)),
          ):
            torch.testing.assert_close(torch.compile(fn, fullgraph=True, dynamic=True)(*call_args),
                                       out_bf16,
                                       rtol=2e-2,
                                       atol=6.5e-2)

      for mode, plan_id in (("per_row", p_rs_row), ("per_block", p_rs_blk)):
        qx, sx = fp8_quantize_torch(x_bf16.reshape(-1, k_pad), mode=mode, is_weight=False)
        qw, sw = fp8_quantize_torch(w_bf16, mode=mode, is_weight=True)
        ref_fp8 = fp8_gemm(qx, qw, sx, sw, mode=mode).view(batch_size, m, n_pad)
        dist.all_reduce(ref_fp8, group=group)
        out = gc_tp_fp8_scaled_gemm_reducescatter(qx, qw, sx, sw, plan_id, batch_size, local_m)
        assert torch.equal(out.view(torch.int16),
                           _split_seq_chunk(ref_fp8, rank, 2).reshape(-1, n_pad).view(torch.int16))
        if m == 4273 and batch_size == 1 and mode == "per_row":
          for lm in (local_m, -1):
            for fn, call_args in (
              (lambda a, s, lm=lm: gc_tp_fp8_scaled_gemm_reducescatter(
                a, qw, s, sw, plan_id, 1, lm), (qx, sx)),
              (lambda a, s, pid, lm: gc_tp_fp8_scaled_gemm_reducescatter(a, qw, s, sw, pid, 1, lm),
               (qx, sx, plan_id, lm)),
            ):
              assert torch.equal(
                torch.compile(fn, fullgraph=True, dynamic=True)(*call_args).view(torch.int16),
                out.view(torch.int16))
          torch._dynamo.reset()

    # Protocol B (0-SM CE-DMA AllGather): odd and B=2 across BF16 / per_row / per_block.
    for batch_size, m in ((1, 4273), (2, 4273)):
      torch.manual_seed(900 + m + batch_size)
      x_full = torch.randn(batch_size, m, k_pad, dtype=torch.bfloat16, device=device) * 0.25
      torch.manual_seed(950 + rank)
      w_bf16 = torch.randn(n_pad, k_pad, dtype=torch.bfloat16, device=device) * 0.25
      x_local = _split_seq_chunk(x_full, rank, 2).reshape(-1, k_pad)
      torch.testing.assert_close(gc_tp_bf16_allgather_gemm(x_local, w_bf16, p_ag_bf16, m,
                                                           batch_size),
                                 x_full.reshape(-1, k_pad) @ w_bf16.t(),
                                 rtol=2e-2,
                                 atol=6.5e-2)
      for mode, plan_id in (("per_row", p_ag_row), ("per_block", p_ag_blk)):
        qx_f, sx_f = fp8_quantize_torch(x_full.reshape(-1, k_pad), mode=mode, is_weight=False)
        qw, sw = fp8_quantize_torch(w_bf16, mode=mode, is_weight=True)
        qx_l, sx_l = fp8_quantize_torch(x_local, mode=mode, is_weight=False)
        out = gc_tp_fp8_allgather_gemm(qx_l, qw, sx_l, sw, plan_id, m, batch_size)
        assert torch.equal(out.view(torch.int16),
                           fp8_gemm(qx_f, qw, sx_f, sw, mode=mode).view(torch.int16))

    # Mixed AG -> RS -> super-slot AG -> AR with rank skew + Graph + >48 MiB streaming AG.
    m_mix, m_super = 257, 10241
    local_mix = (m_mix + 1) // 2 if rank == 0 else m_mix // 2
    torch.manual_seed(1111)
    x_mix = torch.randn(1, m_mix, k_pad, dtype=torch.bfloat16, device=device) * 0.25
    torch.manual_seed(1200 + rank)
    qw_ag, sw_ag = q_row(
      torch.randn(n_pad, k_pad, dtype=torch.bfloat16, device=device) * 0.25, True)
    qw_rs, sw_rs = q_row(
      torch.randn(n_pad, k_pad, dtype=torch.bfloat16, device=device) * 0.25, True)
    qw_ar, sw_ar = q_row(
      torch.randn(n_pad, k_pad, dtype=torch.bfloat16, device=device) * 0.25, True)
    torch.manual_seed(1250)
    x_super = torch.randn(1, m_super, 4096, dtype=torch.bfloat16, device=device) * 0.25
    torch.manual_seed(1260 + rank)
    w_wide = torch.randn(256, 4096, dtype=torch.bfloat16, device=device) * 0.25
    qw_wide, sw_wide = q_row(w_wide, True)
    qxs_f, sxs_f = q_row(x_super.reshape(-1, 4096))
    ref_super = fp8_gemm(qxs_f, qw_wide, sxs_f, sw_wide, mode="per_row")
    qxs_loc, sxs_loc = q_row(_split_seq_chunk(x_super, rank, 2).reshape(-1, 4096))

    qx_f, sx_f = q_row(x_mix.reshape(-1, k_pad))
    ref_qh, ref_sh = q_row(fp8_gemm(qx_f, qw_ag, sx_f, sw_ag, mode="per_row"))
    ref_rs_full = fp8_gemm(ref_qh, qw_rs, ref_sh, sw_rs, mode="per_row").view(1, m_mix, n_pad)
    dist.all_reduce(ref_rs_full, group=group)
    ref_rs = _split_seq_chunk(ref_rs_full, rank, 2).reshape(-1, n_pad)
    ref_ar = fp8_gemm(ref_qh, qw_ar, ref_sh, sw_ar, mode="per_row")
    dist.all_reduce(ref_ar, group=group)
    qx_mix_loc, sx_mix_loc = q_row(_split_seq_chunk(x_mix, rank, 2).reshape(-1, k_pad))

    for _ in range(3):
      if rank == 0:
        torch.cuda._sleep(2_500_000)
      h = gc_tp_fp8_allgather_gemm(qx_mix_loc, qw_ag, sx_mix_loc, sw_ag, p_ag_row, m_mix, 1)
      qx_h, sx_h = q_row(h)
      y_rs = gc_tp_fp8_scaled_gemm_reducescatter(qx_h, qw_rs, sx_h, sw_rs, p_rs_row, 1, local_mix)
      assert torch.equal(y_rs.view(torch.int16), ref_rs.view(torch.int16))
      assert torch.equal(
        gc_tp_fp8_allgather_gemm(qxs_loc, qw_wide, sxs_loc, sw_wide, p_ag_wide, m_super,
                                 1).view(torch.int16), ref_super.view(torch.int16))
      assert torch.equal(
        gc_tp_fp8_scaled_gemm_allreduce(qx_h, qw_ar, sx_h, sw_ar, p_ar_row).view(torch.int16),
        ref_ar.view(torch.int16))

    st_qxs, st_sxs, g_super = qxs_loc.clone(), sxs_loc.clone(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_super):
      cap_super = gc_tp_fp8_allgather_gemm(st_qxs, qw_wide, st_sxs, sw_wide, p_ag_wide, m_super, 1)
    for _ in range(2):
      st_qxs.copy_(qxs_loc)
      st_sxs.copy_(sxs_loc)
      g_super.replay()
      assert torch.equal(cap_super.view(torch.int16), ref_super.view(torch.int16))
    del g_super

    torch.manual_seed(1270)
    x_stream = torch.randn(1, 16384, 4096, dtype=torch.bfloat16, device=device) * 0.25
    torch.testing.assert_close(gc_tp_bf16_allgather_gemm(
      _split_seq_chunk(x_stream, rank, 2).reshape(-1, 4096), w_wide, p_ag_stream, 16384, 1),
                               x_stream.reshape(-1, 4096) @ w_wide.t(),
                               rtol=2e-2,
                               atol=6.5e-2)

    # Multi-shape alternating CUDA Graph replay (257 <-> 4273) survives LRU eviction via pinning.
    ag_dyn, rs_dyn = gc_tp_mod._plans[p_ag_row], gc_tp_mod._plans[p_rs_row]
    captured = {}
    for m_key in (257, 4273):
      local_m = (m_key + 1) // 2 if rank == 0 else m_key // 2
      torch.manual_seed(1700 + m_key)
      qx_loc, sx_loc = q_row(
        _split_seq_chunk(
          torch.randn(1, m_key, k_pad, dtype=torch.bfloat16, device=device) * 0.25, rank,
          2).reshape(-1, k_pad))
      qh_r, sh_r = q_row(gc_tp_fp8_allgather_gemm(qx_loc, qw_ag, sx_loc, sw_ag, p_ag_row, m_key, 1))
      y_ref = gc_tp_fp8_scaled_gemm_reducescatter(qh_r, qw_rs, sh_r, sw_rs, p_rs_row, 1, local_m)
      st_qx, st_sx, graph = qx_loc.clone(), sx_loc.clone(), torch.cuda.CUDAGraph()
      with torch.cuda.graph(graph):
        qh_c, sh_c = q_row(gc_tp_fp8_allgather_gemm(st_qx, qw_ag, st_sx, sw_ag, p_ag_row, m_key, 1))
        y_cap = gc_tp_fp8_scaled_gemm_reducescatter(qh_c, qw_rs, sh_c, sw_rs, p_rs_row, 1, local_m)
      captured[m_key] = (graph, st_qx, st_sx, qx_loc, sx_loc, y_cap, y_ref)

    assert {(257, 1), (4273, 1)}.issubset(ag_dyn._pinned_keys & rs_dyn._pinned_keys)
    ag_dyn._max_entries = rs_dyn._max_entries = 4
    for step in range(6):
      m_tmp = 64 + 2 * step
      qx_t = torch.zeros((m_tmp // 2, k_pad), dtype=torch.float8_e4m3fn, device=device)
      sx_t = torch.ones((m_tmp // 2, ), dtype=torch.float32, device=device)
      qh_t, sh_t = q_row(gc_tp_fp8_allgather_gemm(qx_t, qw_ag, sx_t, sw_ag, p_ag_row, m_tmp, 1))
      gc_tp_fp8_scaled_gemm_reducescatter(qh_t, qw_rs, sh_t, sw_rs, p_rs_row, 1, m_tmp // 2)

    assert {(257, 1), (4273, 1)}.issubset(ag_dyn._cache.keys() & rs_dyn._cache.keys())
    for m_key in (257, 4273, 257, 4273):
      graph, st_qx, st_sx, qx_loc, sx_loc, y_cap, y_ref = captured[m_key]
      st_qx.copy_(qx_loc)
      st_sx.copy_(sx_loc)
      graph.replay()
      assert torch.equal(y_cap.view(torch.int16), y_ref.view(torch.int16))
    captured.clear()
  finally:
    session.close()

  # fp8_fused_mlp=True SwiGLU on 2D SP (AG + RS) + tp_overlap=True + M=1 edge + Spy.
  rt = TPGroupRuntime(group)
  torch.manual_seed(1400 + rank)
  ff = FeedForward(256, inner_dim=256, activation_fn="swiglu",
                   bias=True).to(device=device, dtype=torch.bfloat16).eval()
  ff.net[0].proj = ColumnParallelLinear(
    nn.Linear(256, 512, bias=False, dtype=torch.bfloat16, device=device), rt,
    LinearShardSpec(mode="colwise", packed_blocks=(1, 1)),
    ActivationLayout("shard_seq", "shard_last"))
  ff.net[2] = RowParallelLinear(nn.Linear(256, 256, bias=True, dtype=torch.bfloat16, device=device),
                                rt, LinearShardSpec(mode="rowwise"),
                                ActivationLayout("shard_last", "shard_seq"))
  ff._is_parallelized = True
  cache_dit.quantize(
    ff,
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_per_row",
                   regional_quantize=False,
                   fp8_fused_mlp=True))
  assert ff._fp8_fused_mlp_targets["swiglu"] == 1

  torch.manual_seed(1500)
  x_local = _split_seq_chunk(
    torch.randn(1, 257, 256, dtype=torch.bfloat16, device=device) * 0.25, rank, 2)
  x_m1 = _split_seq_chunk(
    torch.randn(1, 1, 256, dtype=torch.bfloat16, device=device) * 0.25, rank, 2)
  rt.set_active_geometry(1, 257)
  ref_sync = ff(x_local)
  rt.set_active_geometry(1, 1)
  ref_m1 = ff(x_m1)
  rt.set_active_geometry(1, 257)
  from cache_dit.distributed.tensor_parallel import collectives as tp_collectives

  sessions = enable_tp_overlap([ff])
  try:
    with (
        patch.object(tp_collectives, "all_reduce_sum", wraps=tp_collectives.all_reduce_sum) as s_ar,
        patch.object(tp_collectives,
                     "all_gather_sequence",
                     wraps=tp_collectives.all_gather_sequence) as s_ag,
        patch.object(tp_collectives,
                     "all_gather_fp8_sequence",
                     wraps=tp_collectives.all_gather_fp8_sequence) as s_fp8,
        patch.object(tp_collectives,
                     "reduce_scatter_sequence",
                     wraps=tp_collectives.reduce_scatter_sequence) as s_rs,
    ):
      out_ovl = ff(x_local)
      for spy in (s_ar, s_ag, s_fp8, s_rs):
        spy.assert_not_called()
    assert torch.equal(out_ovl.view(torch.int16), ref_sync.view(torch.int16))
    rt.set_active_geometry(1, 1)
    assert torch.equal(ff(x_m1).view(torch.int16), ref_m1.view(torch.int16))

    # Python API 4-block 2D-SP single CUDA Graph capture (set_compile_configs + explicit options).
    rt.set_active_geometry(1, 257)

    def _run_4blocks(x: torch.Tensor) -> torch.Tensor:
      for _ in range(4):
        x = x + ff(x)
      return x

    ref_fn = torch.compile(_run_4blocks,
                           fullgraph=True,
                           options={
                             "triton.cudagraphs": False,
                             "deterministic": True
                           })
    refs = {s: ref_fn(x_local * s).clone() for s in (1.0, 1.25, 0.75)}
    has_gp = hasattr(inductor_config, "graph_partition")
    orig_plan_for = gc_tp_mod._DynamicScaledPlan._plan_for
    restore = {
      "triton.cudagraphs": False,
      "coordinate_descent_tuning": False,
      "coordinate_descent_check_all_directions": False,
      **({
        "graph_partition": True
      } if has_gp else {}),
    }
    for use_set_configs in (True, False):
      torch._dynamo.reset()
      for pid in sessions[0]._plan_ids:
        gc_tp_mod._plans[pid]._cache.clear()
        gc_tp_mod._plans[pid]._pinned_keys.clear()
      with inductor_config.patch(restore):
        opts = None
        if use_set_configs:
          cache_dit.set_compile_configs(cuda_graphs=True, tp_overlap=True)
          inductor_config.coordinate_descent_tuning = False
          inductor_config.coordinate_descent_check_all_directions = False
        else:
          opts = {
            "triton.cudagraphs": True,
            "deterministic": True,
            **({
              "graph_partition": False
            } if has_gp else {}),
          }
        compiled = torch.compile(_run_4blocks, fullgraph=True, options=opts)
        with patch.object(gc_tp_mod._DynamicScaledPlan,
                          "_plan_for",
                          autospec=True,
                          side_effect=orig_plan_for) as plan_spy:
          assert torch.equal(
            compiled(x_local * 1.0).clone().view(torch.int16), refs[1.0].view(torch.int16))
          assert plan_spy.call_count > 0
          assert torch.equal(
            compiled(x_local * 1.25).clone().view(torch.int16), refs[1.25].view(torch.int16))
          assert any(gc_tp_mod._plans[pid]._pinned_keys for pid in sessions[0]._plan_ids)
          plan_spy.reset_mock()
          assert torch.equal(
            compiled(x_local * 0.75).clone().view(torch.int16), refs[0.75].view(torch.int16))
          assert plan_spy.call_count == 0
        roots = [
          r for rs in cudagraph_trees.get_container(rank).tree_manager.roots.values() for r in rs
        ]
        assert len(roots) == 1 and not any(roots[0].children.values())
    torch._dynamo.reset()
  finally:
    release_tp_overlap(ff)
    assert len(sessions) == 1


@torch.no_grad()
def _check_tp2_rs_divergent_k(rank: int, device: torch.device, group: dist.ProcessGroup) -> None:
  """Row-chunked overlap must keep one schedule when ranks hold different padded K."""

  n_pad = 1024
  # Full K = 4865 padded per rank: rank0 holds 2433 -> 2560, rank1 holds 2432 -> 2432.
  k_by_rank = (2560, 2432)
  k_local = k_by_rank[rank]
  cap = gc_tp_mod._max_workspace_capacity_bytes(2, _get_required_ops_module().gc_tp_fp8_plan)
  session = gc_tp_mod.open_gc_tp_session(group, [
    (n_pad, k_local, "bf16", "reduce_scatter"),
    (n_pad, k_local, "per_row", "reduce_scatter"),
    (n_pad, k_local, "bf16", "all_reduce"),
  ])
  try:
    p_bf16, p_row, p_ar = session.bindings
    negotiated = gc_tp_mod._negotiate_schedule_k(group, 2, [k_local, k_local, k_local])
    assert negotiated == [max(k_by_rank)] * 3

    # Non-vacuous guard: the rank-local K pair must change the row schedule, otherwise the parity
    # assertions below cannot catch a regression that drops schedule_k_pad. Pin the SM count and
    # clock so the guard does not depend on which SM120 SKU runs the suite.
    with patch.object(torch.cuda, "get_device_properties",
                      lambda _d: SimpleNamespace(multi_processor_count=110, clock_rate=2_377_000)):
      for mode, collective in (("per_row", "reduce_scatter"), ("bf16", "all_reduce")):
        local_plans = [
          gc_tp_mod._select_row_counts(mode,
                                       4273,
                                       n_pad,
                                       None,
                                       k_pad=k,
                                       tp_size=2,
                                       device=device,
                                       collective=collective,
                                       capacity_bytes=cap) for k in k_by_rank
        ]
        assert local_plans[0] != local_plans[1], (
          f"{mode}/{collective} row schedule is insensitive to K; pick a K pair that "
          "crosses a compute/comm ratio bucket")

    # (2, 2049) stays below the 4 MiB ratio gate and only covers the chunked fallback, so the
    # schedule-K regression is locked by the two 4273-row cases.
    for batch_size, m in ((1, 4273), (2, 4273), (2, 2049)):
      local_m = (m + 1) // 2 if rank == 0 else m // 2
      # rank r's local chunks must equal rank p's peer chunks, otherwise the peer DMA mismatches.
      rows = gc_tp_mod._rs_row_plans("per_row",
                                     m,
                                     n_pad,
                                     negotiated[0],
                                     2,
                                     rank,
                                     device,
                                     cap,
                                     batch_size=batch_size)
      gathered: list[object] = [None, None]
      dist.all_gather_object(gathered, rows, group=group)
      assert gathered[0][0] == gathered[1][1] and gathered[0][1] == gathered[1][0]

      # AllReduce chunk spans must match across ranks too.
      ar_rows = gc_tp_mod._select_row_counts("bf16",
                                             m,
                                             n_pad,
                                             None,
                                             k_pad=negotiated[2],
                                             tp_size=2,
                                             device=device,
                                             collective="all_reduce",
                                             capacity_bytes=cap)
      ar_gathered: list[object] = [None, None]
      dist.all_gather_object(ar_gathered, ar_rows, group=group)
      assert ar_gathered[0] == ar_gathered[1]

      torch.manual_seed(1500 + rank + m + batch_size)
      x = torch.randn(batch_size, m, k_local, dtype=torch.bfloat16, device=device) * 0.25
      w = torch.randn(n_pad, k_local, dtype=torch.bfloat16, device=device) * 0.25
      ref = (x.reshape(-1, k_local) @ w.t()).view(batch_size, m, n_pad)
      dist.all_reduce(ref, group=group)
      out = gc_tp_bf16_gemm_reducescatter(x.reshape(-1, k_local), w, p_bf16, batch_size, local_m)
      torch.testing.assert_close(out,
                                 _split_seq_chunk(ref, rank, 2).reshape(-1, n_pad),
                                 rtol=2e-2,
                                 atol=6.5e-2)

      out_ar = gc_tp_bf16_gemm_allreduce(x.reshape(-1, k_local), w, p_ar)
      torch.testing.assert_close(out_ar, ref.reshape(-1, n_pad), rtol=2e-2, atol=6.5e-2)

      qx, sx = fp8_quantize_torch(x.reshape(-1, k_local), mode="per_row", is_weight=False)
      qw, sw = fp8_quantize_torch(w, mode="per_row", is_weight=True)
      ref_fp8 = fp8_gemm(qx, qw, sx, sw, mode="per_row").view(batch_size, m, n_pad)
      dist.all_reduce(ref_fp8, group=group)
      out_fp8 = gc_tp_fp8_scaled_gemm_reducescatter(qx, qw, sx, sw, p_row, batch_size, local_m)
      assert torch.equal(out_fp8.view(torch.int16),
                         _split_seq_chunk(ref_fp8, rank, 2).reshape(-1, n_pad).view(torch.int16))
  finally:
    session.close()


@torch.no_grad()
def _check_tp2_unaligned_colwise_discovery(rank: int, device: torch.device,
                                           group: dist.ProcessGroup) -> None:
  """Uneven BF16 colwise shards must be discovered (or skipped) identically on every rank."""

  rt = TPGroupRuntime(group)
  found = []
  for full_out, local_n in ((4865, (2433, 2432)[rank]), (4096, (2048, 2048)[rank])):
    layer = ColumnParallelLinear(
      nn.Linear(64, local_n, bias=False, dtype=torch.bfloat16, device=device), rt,
      LinearShardSpec(mode="colwise", full_out_features=full_out),
      ActivationLayout("shard_seq", "shard_last"))
    found.append(tp_overlap_mod._entry_for_layer(layer) is not None)
  gathered: list[object] = [None, None]
  dist.all_gather_object(gathered, found, group=group)
  assert gathered[0] == gathered[1] == [False, True]


@torch.no_grad()
def _check_tp2_quantize_rebind(rank: int, device: torch.device, group: dist.ProcessGroup) -> None:
  """Quantize() must detach the live overlap session, quantize, and rebind AG/RS layers."""

  from diffusers.models.attention import FeedForward

  rt = TPGroupRuntime(group)
  torch.manual_seed(1400 + rank)
  ff = FeedForward(256, inner_dim=256, activation_fn="swiglu",
                   bias=True).to(device=device, dtype=torch.bfloat16).eval()
  ff.net[0].proj = ColumnParallelLinear(
    nn.Linear(256, 512, bias=False, dtype=torch.bfloat16, device=device), rt,
    LinearShardSpec(mode="colwise", packed_blocks=(1, 1), full_out_features=1024),
    ActivationLayout("shard_seq", "shard_last"))
  ff.net[2] = RowParallelLinear(nn.Linear(256, 256, bias=True, dtype=torch.bfloat16, device=device),
                                rt, LinearShardSpec(mode="rowwise"),
                                ActivationLayout("shard_last", "shard_seq"))
  ff._is_parallelized = True
  torch.manual_seed(1500)
  x_local = _split_seq_chunk(
    torch.randn(1, 257, 256, dtype=torch.bfloat16, device=device) * 0.25, rank, 2)
  rt.set_active_geometry(1, 257)

  sessions = enable_tp_overlap([ff])
  assert len(sessions) == 1
  assert ff.net[0].proj.is_overlap_active() and ff.net[2].is_overlap_active()
  out_bf16 = ff(x_local).clone()
  torch.cuda.synchronize(device)

  cache_dit.quantize(
    ff,
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_per_row",
                   regional_quantize=False,
                   fp8_fused_mlp=True),
  )
  torch.cuda.synchronize(device)
  assert ff.net[0].proj.is_overlap_active(), "AllGather overlap was not rebound"
  assert ff.net[2].is_overlap_active(), "ReduceScatter overlap was not rebound"
  assert type(ff.net[0].proj.linear).__name__ == "QW8A8Linear"
  assert type(ff.net[2].linear).__name__ == "QW8A8Linear"

  out_fp8 = ff(x_local).clone()
  torch.cuda.synchronize(device)
  torch.testing.assert_close(out_fp8, out_bf16, rtol=2e-2, atol=6.5e-2)

  release_tp_overlap(ff)
  assert not ff.net[0].proj.is_overlap_active() and not ff.net[2].is_overlap_active()


@torch.no_grad()
def _check_tp2_quantize_rebind_few_shot(rank: int, device: torch.device,
                                        group: dist.ProcessGroup) -> None:
  """Quantize() must defer the rebind while SVDQ few-shot is pending, then bind after
  materialize."""

  from diffusers.models.attention import FeedForward

  rt = TPGroupRuntime(group)
  torch.manual_seed(1700 + rank)
  ff = FeedForward(256, inner_dim=256, activation_fn="swiglu",
                   bias=True).to(device=device, dtype=torch.bfloat16).eval()
  ff.net[0].proj = ColumnParallelLinear(
    nn.Linear(256, 512, bias=False, dtype=torch.bfloat16, device=device), rt,
    LinearShardSpec(mode="colwise", packed_blocks=(1, 1), full_out_features=1024),
    ActivationLayout("shard_seq", "shard_last"))
  ff.net[2] = RowParallelLinear(nn.Linear(256, 256, bias=True, dtype=torch.bfloat16, device=device),
                                rt, LinearShardSpec(mode="rowwise"),
                                ActivationLayout("shard_last", "shard_seq"))
  ff._is_parallelized = True
  torch.manual_seed(1800)
  x_local = _split_seq_chunk(
    torch.randn(1, 257, 256, dtype=torch.bfloat16, device=device) * 0.25, rank, 2)
  rt.set_active_geometry(1, 257)

  sessions = enable_tp_overlap([ff])
  assert len(sessions) == 1
  cache_dit.quantize(
    ff,
    QuantizeConfig(quant_type="svdq_fp8_r32_dq",
                   regional_quantize=False,
                   svdq_kwargs={
                     "smooth_strategy": "few_shot",
                     "few_shot_steps": 1,
                     "quantize_device": "cuda",
                   }))
  assert getattr(ff, "_svdq_pending_quantization", False) is True
  assert "tp_overlap" in getattr(ff, "_svdq_post_quantize_callback_names", set())
  assert not ff.net[0].proj.is_overlap_active() and not ff.net[2].is_overlap_active()

  out = ff(x_local)
  torch.cuda.synchronize(device)
  assert torch.isfinite(out).all()
  assert not getattr(ff, "_svdq_pending_quantization", False)
  assert ff.net[0].proj.is_overlap_active(), "AllGather overlap was not bound after few-shot"
  assert ff.net[2].is_overlap_active(), "ReduceScatter overlap was not bound after few-shot"

  release_tp_overlap(ff)
  assert not ff.net[0].proj.is_overlap_active() and not ff.net[2].is_overlap_active()


@torch.no_grad()
def _check_tp2_weight_only_overlap(rank: int, device: torch.device, group: dist.ProcessGroup,
                                   mesh: torch.distributed.device_mesh.DeviceMesh) -> None:
  """Weight-only FP8/NVFP4 RowParallelLinear overlap matches the non-overlap path."""

  from torch.distributed.tensor import Replicate

  from cache_dit.distributed.tensor_parallel import collectives as tp_collectives
  from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear
  from cache_dit.quantization.fp8.linear import QW8A16Linear

  torch.manual_seed(511 + rank)
  x = torch.randn(2, 5, 256, dtype=torch.bfloat16, device=device) * 0.25
  for quant_type, expected_cls in (("float8_weight_only", QW8A16Linear), ("nvfp4_weight_only",
                                                                          NVFP4WeightOnlyLinear)):
    model = nn.Sequential(nn.Linear(256, 128, bias=True, dtype=torch.bfloat16, device=device))
    parallelize_module(model, mesh, {"0": RowwiseParallel(input_layouts=Replicate())})
    model._is_parallelized = True
    cache_dit.quantize(
      model, QuantizeConfig(backend="cache_dit", quant_type=quant_type, regional_quantize=False))
    layer = model[0]
    assert isinstance(layer, RowParallelLinear)
    assert isinstance(layer.linear, expected_cls)
    x2 = torch.randn(1, 7, 256, dtype=torch.bfloat16, device=device) * 0.25
    with patch.object(tp_collectives, "all_reduce_sum",
                      wraps=tp_collectives.all_reduce_sum) as reduce_spy:
      ref = layer(x)
    reduce_spy.assert_called_once()
    ref2 = layer(x2)
    sessions = enable_tp_overlap([model])
    try:
      assert sessions
      with patch.object(tp_collectives, "all_reduce_sum",
                        wraps=tp_collectives.all_reduce_sum) as reduce_spy:
        out = layer(x)
      reduce_spy.assert_not_called()
      torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
      out2 = layer(x2)
      torch.testing.assert_close(out2, ref2, rtol=1e-2, atol=1e-2)
      empty = layer(x[:0])
      assert empty.shape == (0, 5, 128)
      assert empty.dtype == torch.bfloat16
    finally:
      dist_dispatch.remove_parallelism_stats(model)


@torch.no_grad()
def _check_tp2_no_layer_negotiation(rank: int, device: torch.device,
                                    group: dist.ProcessGroup) -> None:
  """A rank that discovers no eligible layer must fail the whole group instead of hanging."""

  rt = TPGroupRuntime(group)
  layer = RowParallelLinear(nn.Linear(64, 64, bias=False, dtype=torch.bfloat16, device=device), rt,
                            LinearShardSpec(mode="rowwise"),
                            ActivationLayout("shard_last", "replicate"))
  model = nn.Sequential(layer)
  model._is_parallelized = True
  original = tp_overlap_mod._entry_for_layer
  # Only rank 0 fails discovery; without group negotiation rank 1 would block in the handshake.
  # The stub keeps `_entry_for_layer`'s `(layer, name)` signature so failure messages stay named.
  with patch.object(tp_overlap_mod,
                    "_entry_for_layer",
                    lambda layer, name="": None if rank == 0 else original(layer, name)):
    with pytest.raises(ValueError):
      enable_tp_overlap([model])
  assert not layer.is_overlap_active()


@torch.no_grad()
def _check_tp2_svdq_sp_and_few_shot(rank: int, device: torch.device,
                                    group: dist.ProcessGroup) -> None:
  from cache_dit.distributed.tensor_parallel import collectives as tp_collectives

  n_pad, k_pad = 128, 256
  session = gc_tp_mod.open_gc_tp_session(group, [
    (n_pad, k_pad, "svdq_w8a8", "reduce_scatter"),
    (n_pad, k_pad, "svdq_w8a8", "all_gather"),
    (128, 4096, "svdq_w8a8", "all_gather"),
  ])
  try:
    p_rs, p_ag, p_ag_super = session.bindings
    torch.manual_seed(2100 + rank)
    wgt = (torch.randn(n_pad, k_pad, dtype=torch.bfloat16, device=device) * 0.25).to(
      torch.float8_e4m3fn)
    wscales = torch.rand(n_pad, dtype=torch.float32, device=device) * 0.5 + 0.25

    def _pad128(v: int) -> int:
      return ((v + 127) // 128) * 128

    # 1. Bit-exact SVDQ W8A8 RS & AG across ranks 0/32/64/128, odd/M=1/aligned/B=2, compile + Graph.
    for lora_rank in (0, 32, 64, 128):
      torch.manual_seed(2200 + rank + lora_rank)
      lu = (torch.randn(n_pad, lora_rank, dtype=torch.bfloat16, device=device) *
            0.1 if lora_rank else None)
      cases = ((1, 1), (1, 17), (1, 129), (1, 256), (1, 1024), (2, 17),
               (2, 129)) if lora_rank in (0, 32) else ((1, 129), (2, 17))
      for batch_size, m in cases:
        m0 = (m + 1) // 2
        m1 = m - m0
        m_loc, m_peer = (m0, m1) if rank == 0 else (m1, m0)
        lp, pp = _pad128(batch_size * m_loc), _pad128(batch_size * m_peer)

        torch.manual_seed(2300 + rank + m + batch_size + lora_rank)
        act_l = (torch.randn(lp, k_pad, dtype=torch.bfloat16, device=device) * 0.25).to(
          torch.float8_e4m3fn)
        sc_l = torch.rand(lp, dtype=torch.float32, device=device) * 0.5 + 0.25
        la_l = (torch.randn(lp, lora_rank, dtype=torch.bfloat16, device=device) *
                0.1 if lora_rank else None)
        act_p = (torch.randn(pp, k_pad, dtype=torch.bfloat16, device=device) * 0.25).to(
          torch.float8_e4m3fn)
        sc_p = torch.rand(pp, dtype=torch.float32, device=device) * 0.5 + 0.25
        la_p = (torch.randn(pp, lora_rank, dtype=torch.bfloat16, device=device) *
                0.1 if lora_rank else None)

        ref_l = (svdq_gemm_w8a8(act_l, wgt, sc_l, wscales, lora_act_in=la_l,
                                lora_up=lu)[:batch_size * m_loc] if lp else torch.empty(
                                  (0, n_pad), dtype=torch.bfloat16, device=device))
        ref_p = (svdq_gemm_w8a8(act_p, wgt, sc_p, wscales, lora_act_in=la_p,
                                lora_up=lu)[:batch_size * m_peer] if pp else torch.empty(
                                  (0, n_pad), dtype=torch.bfloat16, device=device))
        ref_full = torch.cat(
          (ref_l.view(batch_size, m_loc, n_pad),
           ref_p.view(batch_size, m_peer, n_pad)) if rank == 0 else
          (ref_p.view(batch_size, m_peer, n_pad), ref_l.view(batch_size, m_loc, n_pad)),
          dim=1,
        )
        dist.all_reduce(ref_full, group=group)
        ref_rs = _split_seq_chunk(ref_full, rank, 2).reshape(-1, n_pad)
        out_rs = gc_tp_svdq_w8a8_gemm_reducescatter(act_l, sc_l, la_l, act_p, sc_p, la_p, wgt,
                                                    wscales, lu, p_rs, m, batch_size, m_loc)
        assert torch.equal(out_rs.view(torch.int16), ref_rs.view(torch.int16))

        # Bit-exact AG: independent per-rank smooth/proj_down/bias over raw BF16 local input.
        torch.manual_seed(2400 + m + batch_size + lora_rank)
        x_full_ag = torch.randn(batch_size, m, k_pad, dtype=torch.bfloat16, device=device) * 0.25
        x_loc_ag = _split_seq_chunk(x_full_ag, rank, 2).reshape(-1, k_pad)
        torch.manual_seed(2450 + rank + lora_rank)
        smooth_r = torch.rand(k_pad, dtype=torch.bfloat16, device=device) * 0.5 + 0.5
        ld_r = (torch.randn(lora_rank, k_pad, dtype=torch.bfloat16, device=device) *
                0.1 if lora_rank else None)
        bias_r = torch.randn(n_pad, dtype=torch.bfloat16, device=device) * 0.1
        out_ag = gc_tp_svdq_w8a8_allgather_gemm(x_loc_ag, wgt, wscales, smooth_r, ld_r, lu, bias_r,
                                                p_ag, m, batch_size)
        q0, s0, d0 = svdq_quantize_w8a8(x_full_ag[:, :m0].reshape(-1, k_pad).contiguous(),
                                        smooth_r,
                                        ld_r,
                                        pad_rows=True)
        g0 = svdq_gemm_w8a8(q0, wgt, s0, wscales, lora_act_in=d0, lora_up=lu,
                            bias=bias_r)[:batch_size * m0].view(batch_size, m0, n_pad)
        if m1 > 0:
          q1, s1, d1 = svdq_quantize_w8a8(x_full_ag[:, m0:].reshape(-1, k_pad).contiguous(),
                                          smooth_r,
                                          ld_r,
                                          pad_rows=True)
          g1 = svdq_gemm_w8a8(q1, wgt, s1, wscales, lora_act_in=d1, lora_up=lu,
                              bias=bias_r)[:batch_size * m1].view(batch_size, m1, n_pad)
        else:
          g1 = torch.empty((batch_size, 0, n_pad), dtype=torch.bfloat16, device=device)
        ref_ag = torch.cat((g0, g1), dim=1).reshape(batch_size * m, n_pad)
        assert torch.equal(out_ag.view(torch.int16), ref_ag.view(torch.int16))

        if lora_rank == 32 and batch_size == 1 and m == 129:
          for lm in (m_loc, -1):
            comp_rs = torch.compile(
              lambda xl, sl_, ll, xp, sp_, lp_, pid, lm_=lm: gc_tp_svdq_w8a8_gemm_reducescatter(
                xl, sl_, ll, xp, sp_, lp_, wgt, wscales, lu, pid, m, 1, lm_),
              fullgraph=True,
              dynamic=True,
            )
            assert torch.equal(
              comp_rs(act_l, sc_l, la_l, act_p, sc_p, la_p, p_rs).view(torch.int16),
              ref_rs.view(torch.int16))
          comp_ag = torch.compile(
            lambda xl, pid: gc_tp_svdq_w8a8_allgather_gemm(xl, wgt, wscales, smooth_r, ld_r, lu,
                                                           bias_r, pid, m, 1),
            fullgraph=True,
            dynamic=True,
          )
          assert torch.equal(comp_ag(x_loc_ag, p_ag).view(torch.int16), ref_ag.view(torch.int16))
          torch._dynamo.reset()

          st_xl = x_loc_ag.clone()
          g_svdq = torch.cuda.CUDAGraph()
          with torch.cuda.graph(g_svdq):
            cap_ag = gc_tp_svdq_w8a8_allgather_gemm(st_xl, wgt, wscales, smooth_r, ld_r, lu, bias_r,
                                                    p_ag, m, 1)
          g_svdq.replay()
          assert torch.equal(cap_ag.view(torch.int16), ref_ag.view(torch.int16))
          del g_svdq

    # Super-slot (32 MiB in (16, 48] MiB) and >48 MiB streaming multi-slot AG (64 MiB).
    torch.manual_seed(2500 + rank)
    w_sup = (torch.randn(128, 4096, dtype=torch.bfloat16, device=device) * 0.25).to(
      torch.float8_e4m3fn)
    ws_sup = torch.rand(128, dtype=torch.float32, device=device) * 0.5 + 0.25
    sm_sup = torch.rand(4096, dtype=torch.bfloat16, device=device) * 0.5 + 0.5
    ld_sup = torch.randn(32, 4096, dtype=torch.bfloat16, device=device) * 0.1
    lu_sup = torch.randn(128, 32, dtype=torch.bfloat16, device=device) * 0.1
    for m_big in (8192, 16384):
      torch.manual_seed(2550 + m_big)
      x_big = torch.randn(m_big, 4096, dtype=torch.bfloat16, device=device) * 0.25
      half = m_big // 2
      out_big = gc_tp_svdq_w8a8_allgather_gemm(x_big[rank * half:(rank + 1) * half].contiguous(),
                                               w_sup, ws_sup, sm_sup, ld_sup, lu_sup, None,
                                               p_ag_super, m_big, 1)
      q_big, s_big, d_big = svdq_quantize_w8a8(x_big, sm_sup, ld_sup, pad_rows=True)
      ref_big = svdq_gemm_w8a8(q_big, w_sup, s_big, ws_sup, lora_act_in=d_big, lora_up=lu_sup)
      torch.testing.assert_close(out_big, ref_big, rtol=1e-2, atol=1e-2)
  finally:
    session.close()

  # 2. End-to-end 2D SP SVDQ W8A8 block (AG -> GELU -> RS, non-128 logical width, 1-Graph capture).
  from diffusers import ModelMixin

  class _TinySvdqMlp(ModelMixin):

    def __init__(self, out_dim: int) -> None:
      super().__init__()
      self.up = nn.Linear(256, 512, bias=True, dtype=torch.bfloat16, device=device)
      self.down = nn.Linear(512, out_dim, bias=True, dtype=torch.bfloat16, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      return self.down(F.gelu(self.up(x), approximate="tanh"))

  def _shard_sp_mlp(mod: _TinySvdqMlp, tp_rt: TPGroupRuntime) -> None:
    ul = nn.Linear(256, 256, bias=True, dtype=torch.bfloat16, device=device)
    ul.weight.data.copy_(mod.up.weight.data.chunk(2, dim=0)[rank])
    ul.bias.data.copy_(mod.up.bias.data.chunk(2, dim=0)[rank])
    dl = nn.Linear(256, mod.down.out_features, bias=True, dtype=torch.bfloat16, device=device)
    dl.weight.data.copy_(mod.down.weight.data.chunk(2, dim=1)[rank])
    dl.bias.data.copy_(mod.down.bias.data)
    mod.up = ColumnParallelLinear(ul, tp_rt, LinearShardSpec(mode="colwise"),
                                  ActivationLayout("shard_seq", "shard_last"))
    mod.down = RowParallelLinear(dl, tp_rt, LinearShardSpec(mode="rowwise"),
                                 ActivationLayout("shard_last", "shard_seq"))

  rt = TPGroupRuntime(group)
  torch.manual_seed(2600)
  blk = _TinySvdqMlp(192).eval()
  _shard_sp_mlp(blk, rt)
  blk._is_parallelized = True
  cache_dit.quantize(blk, QuantizeConfig(quant_type="svdq_fp8_r32_dq", regional_quantize=False))
  assert isinstance(blk.up.linear, SVDQW8A8Linear) and isinstance(blk.down.linear, SVDQW8A8Linear)

  refs_sp = {}
  xs_sp = {}
  for batch_size, m in ((1, 1), (1, 17), (1, 129), (1, 256), (2, 17)):
    torch.manual_seed(2700 + m + batch_size)
    x_loc = _split_seq_chunk(
      torch.randn(batch_size, m, 256, dtype=torch.bfloat16, device=device) * 0.25, rank, 2)
    rt.set_active_geometry(batch_size, m)
    xs_sp[(batch_size, m)] = x_loc
    refs_sp[(batch_size, m)] = blk(x_loc)

  with tp_overlap_context(blk, row_sizes=[129, 256]):
    for m in (129, 256):
      rt.set_active_geometry(1, m)
      with (
          patch.object(tp_collectives,
                       "all_gather_sequence",
                       wraps=tp_collectives.all_gather_sequence) as s_ag,
          patch.object(tp_collectives,
                       "reduce_scatter_sequence",
                       wraps=tp_collectives.reduce_scatter_sequence) as s_rs,
      ):
        out_ctx = blk(xs_sp[(1, m)])
        s_ag.assert_not_called()
        s_rs.assert_not_called()
      torch.testing.assert_close(out_ctx, refs_sp[(1, m)], rtol=2e-2, atol=2e-2)

  enable_tp_overlap([blk])
  try:
    for (batch_size, m), x_loc in xs_sp.items():
      rt.set_active_geometry(batch_size, m)
      with (
          patch.object(tp_collectives,
                       "all_gather_sequence",
                       wraps=tp_collectives.all_gather_sequence) as s_ag,
          patch.object(tp_collectives,
                       "reduce_scatter_sequence",
                       wraps=tp_collectives.reduce_scatter_sequence) as s_rs,
      ):
        out_ovl = blk(x_loc)
        s_ag.assert_not_called()
        s_rs.assert_not_called()
      torch.testing.assert_close(out_ovl, refs_sp[(batch_size, m)], rtol=2e-2, atol=2e-2)

    # Single CUDA Graph capture for 4-block 2D SP SVDQ W8A8 stack.
    rt.set_active_geometry(1, 256)
    torch.manual_seed(2750)
    x_cg = _split_seq_chunk(
      torch.randn(1, 256, 256, dtype=torch.bfloat16, device=device) * 0.25, rank, 2)
    blk.down = RowParallelLinear(
      SVDQW8A8Linear.from_linear(nn.Linear(256, 256, bias=True, dtype=torch.bfloat16,
                                           device=device),
                                 rank=32),
      rt,
      LinearShardSpec(mode="rowwise"),
      ActivationLayout("shard_last", "shard_seq"),
    )
    release_tp_overlap(blk)
    enable_tp_overlap([blk])

    def _run_4(x: torch.Tensor) -> torch.Tensor:
      for _ in range(4):
        x = x + blk(x)
      return x

    has_gp = hasattr(inductor_config, "graph_partition")
    restore = {
      "triton.cudagraphs": False,
      "coordinate_descent_tuning": False,
      "coordinate_descent_check_all_directions": False,
      **({
        "graph_partition": False
      } if has_gp else {}),
    }
    ref_4 = _run_4(x_cg)
    torch._dynamo.reset()
    with inductor_config.patch(restore):
      cache_dit.set_compile_configs(cuda_graphs=True, tp_overlap=True)
      inductor_config.coordinate_descent_tuning = False
      inductor_config.coordinate_descent_check_all_directions = False
      comp_4 = torch.compile(_run_4, fullgraph=True)
      out_w = comp_4(x_cg).clone()
      out_c = comp_4(x_cg).clone()
      out_r = comp_4(x_cg).clone()
      torch.testing.assert_close(out_w, ref_4, rtol=2e-2, atol=2e-2)
      assert torch.equal(out_c.view(torch.int16), out_r.view(torch.int16))
      roots = [
        r for rs in cudagraph_trees.get_container(rank).tree_manager.roots.values() for r in rs
      ]
      assert len(roots) == 1 and not any(roots[0].children.values())
    torch._dynamo.reset()
  finally:
    release_tp_overlap(blk)

  # 3. Stage 1: SVDQ W8A8 few_shot + tp_overlap + few_shot_auto_compile (1D TP + 2D SP).
  class _TinySvdqPlanner(TensorParallelismPlanner):
    _supports_tp_sp = True

    def _apply(self, transformer, parallelism_config, **kwargs):
      from torch.distributed.tensor.parallel import ColwiseParallel

      mesh = self.mesh(parallelism_config)
      if parallelism_config.tp_sequence_parallel:
        tp_rt = TPGroupRuntime(mesh.get_group())
        transformer._cache_dit_tp_runtime = tp_rt
        _shard_sp_mlp(transformer, tp_rt)
        return transformer, []
      plan = {"up": ColwiseParallel(), "down": RowwiseParallel()}
      parallelize_module(transformer, mesh, plan)
      return transformer, [plan]

  from cache_dit.distributed.transformers import register as tr_reg

  for use_sp in (False, True):
    torch.manual_seed(2800 + int(use_sp))
    fs_model = _TinySvdqMlp(256).eval()
    par_cfg = ParallelismConfig(tp_size=2, tp_sequence_parallel=use_sp, tp_overlap=True)
    q_cfg = QuantizeConfig(
      quant_type="svdq_fp8_r32_dq",
      regional_quantize=False,
      svdq_kwargs={
        "smooth_strategy": "few_shot",
        "few_shot_steps": 1,
        "few_shot_auto_compile": True,
        "quantize_device": "cuda",
      },
    )
    torch._dynamo.reset()
    has_gp = hasattr(inductor_config, "graph_partition")
    restore_fs = {
      "triton.cudagraphs": False,
      "coordinate_descent_tuning": False,
      "coordinate_descent_check_all_directions": False,
      **({
        "graph_partition": True
      } if has_gp else {}),
    }
    with (
        patch.object(tr_reg.TensorParallelismPlannerRegister,
                     "get_planner",
                     return_value=_TinySvdqPlanner),
        inductor_config.patch(restore_fs),
    ):
      cache_dit.set_compile_configs(cuda_graphs=True, tp_overlap=True)
      inductor_config.coordinate_descent_tuning = False
      inductor_config.coordinate_descent_check_all_directions = False
      cache_dit.enable_cache(fs_model, parallelism_config=par_cfg, quantize_config=q_cfg)
      assert getattr(fs_model, "_svdq_pending_quantization", False) is True
      assert not fs_model.down.is_overlap_active()

      torch.manual_seed(2900 + int(use_sp))
      x_full = torch.randn(1, 256, 256, dtype=torch.bfloat16, device=device) * 0.25
      x_in = _split_seq_chunk(x_full, rank, 2) if use_sp else x_full
      if use_sp:
        fs_model._cache_dit_tp_runtime.set_active_geometry(1, 256)

      # Step 1: calibration -> materializes all layers, binds tp_overlap, then auto-compiles.
      out_step1 = fs_model(x_in)
      assert torch.isfinite(out_step1).all()
      assert not getattr(fs_model, "_svdq_pending_quantization", False)
      assert isinstance(fs_model.up.linear, SVDQW8A8Linear)
      assert isinstance(fs_model.down.linear, SVDQW8A8Linear)
      assert fs_model.down.is_overlap_active()
      if use_sp:
        assert fs_model.up.is_overlap_active()
      assert getattr(fs_model, "_compiled_call_impl", None) is not None

      # Step 2..4: warmup -> capture -> CUDA Graph replay matches sync TP.
      out_step2 = fs_model(x_in).clone()
      out_step3 = fs_model(x_in).clone()
      out_step4 = fs_model(x_in).clone()
      roots = [
        r for rs in cudagraph_trees.get_container(rank).tree_manager.roots.values() for r in rs
      ]
      assert len(roots) == 1 and not any(roots[0].children.values())

      release_tp_overlap(fs_model)
      torch._dynamo.reset()
      fs_model._compiled_call_impl = None
      if use_sp:
        fs_model._cache_dit_tp_runtime.set_active_geometry(1, 256)
      ref_sync = fs_model(x_in)
      rel_l2 = (out_step4.float() -
                ref_sync.float()).norm() / ref_sync.float().norm().clamp_min(1e-6)
      assert rel_l2.item() < 1e-3
      assert torch.equal(out_step2.view(torch.int16), out_step3.view(torch.int16))
      assert torch.equal(out_step3.view(torch.int16), out_step4.view(torch.int16))
    torch._dynamo.reset()


@torch.no_grad()
def _check_tp2_overlap_suite(rank: int, path: Path) -> None:
  ops = _get_required_ops_module()
  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  dist.init_process_group("nccl",
                          init_method=(path / "rdzv_tp2").as_uri(),
                          rank=rank,
                          world_size=2,
                          device_id=device)
  try:
    group = dist.group.WORLD
    # 1. Exhaustive BF16 bit-exact reduce_ (including +/-0 sign preservation across all 65536 patterns).
    capacity = 2 * _BF16_PATTERNS
    slab = symm.empty(_HEADER_BYTES + 8 * capacity, dtype=torch.uint8, device=device)
    slab.zero_()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    handle = symm.rendezvous(slab, group)
    slabs = [slab if r == rank else handle.get_buffer(r, slab.shape, slab.dtype) for r in range(2)]
    workspace = ops.gc_tp_pcie_workspace(slabs, rank)

    zero_signs = ((0, -32768, 0, -32768), (-32768, 0, 0, -32768))
    edge = torch.tensor((*zero_signs[rank], 1, -32767, 0x7f80, -128),
                        dtype=torch.int16,
                        device=device).view(torch.bfloat16)
    for packs in (1, 4, 2, 1):
      partial = edge.repeat(packs)
      expected = partial.clone()
      dist.all_reduce(expected)
      workspace.reduce_(partial)
      assert torch.equal(partial.view(torch.int16), expected.view(torch.int16))

    words = torch.arange(_BF16_PATTERNS, dtype=torch.int32, device=device)
    for partner in (0, 0x8000, 1, 0x3f80, 0x7f7f, 0x7f80, 0xff80, 0xffff, words, words ^ 0x8000):
      other = torch.full_like(words, partner) if isinstance(partner, int) else partner
      partial = (words, other)[rank].to(torch.int16).view(torch.bfloat16)
      expected = partial.clone()
      dist.all_reduce(expected)
      workspace.reduce_(partial)
      nan = expected.isnan()
      assert torch.equal(partial.isnan(), nan)
      assert torch.equal(partial.view(torch.int16)[~nan], expected.view(torch.int16)[~nan])

    alias_out = slab[_HEADER_BYTES:_HEADER_BYTES + 256 * 128 * 2].view(torch.bfloat16).view(
      256, 128)
    for mode_id, fn in (
      (3,
       lambda p: p.run_bf16(torch.zeros(256, 128, dtype=torch.bfloat16, device=device),
                            torch.zeros(128, 128, dtype=torch.bfloat16, device=device), alias_out)),
      (0, lambda p: p.run_scaled(
        torch.zeros(256, 128, dtype=torch.float8_e4m3fn, device=device),
        torch.zeros(128, 128, dtype=torch.float8_e4m3fn, device=device),
        torch.ones(256, dtype=torch.float32, device=device),
        torch.ones(128, dtype=torch.float32, device=device),
        alias_out,
      )),
      (4, lambda p: p.run_svdq_w8a8(
        torch.zeros(256, 128, dtype=torch.float8_e4m3fn, device=device),
        torch.zeros(128, 128, dtype=torch.float8_e4m3fn, device=device),
        torch.ones(256, dtype=torch.float32, device=device),
        torch.ones(128, dtype=torch.float32, device=device),
        None,
        None,
        alias_out,
        256,
      )),
    ):
      with pytest.raises(RuntimeError, match="single memory location"):
        fn(ops.gc_tp_fp8_plan(workspace, 256, 128, 128, [128, 128], mode_id))

    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    del alias_out, workspace, slabs, handle
    dist.barrier(group=group)
    del slab

    # 2. Low-level gc_tp_plans across unit E4M3, scaled FP8, BF16, and SVDQ W8A8.
    m_bf16, n_bf16, k_local = 97, 24, 137 - 2 * rank
    torch.manual_seed(110 + rank)
    x_bf16 = torch.randn(m_bf16, k_local, dtype=torch.bfloat16, device=device) * 0.25
    w_bf16 = torch.randn(n_bf16, k_local, dtype=torch.bfloat16, device=device) * 0.25
    ref_bf16 = x_bf16 @ w_bf16.t()
    dist.all_reduce(ref_bf16, group=group)
    ref_bf16_2x = (x_bf16 * 2.0) @ w_bf16.t()
    dist.all_reduce(ref_bf16_2x, group=group)

    m_pad, logical_m, n_svdq, k_svdq = 256, 197, 128, 256
    torch.manual_seed(210 + rank)
    act = (torch.randn(m_pad, k_svdq, dtype=torch.bfloat16, device=device) * 0.25).to(
      torch.float8_e4m3fn)
    wgt = (torch.randn(n_svdq, k_svdq, dtype=torch.bfloat16, device=device) * 0.25).to(
      torch.float8_e4m3fn)
    ascales = torch.rand(m_pad, dtype=torch.float32, device=device) * 0.5 + 0.25
    wscales = torch.rand(n_svdq, dtype=torch.float32, device=device) * 0.5 + 0.25

    requests = [
      ((33, 128, 128), None, (1, 32)),
      ((33, 128, 128), "per_tensor", (1, 32)),
      ((33, 128, 128), "per_tensor", (1, 32)),
      ((m_bf16, n_bf16, k_local), "bf16", (16, 32, 49)),
      ((m_pad, n_svdq, k_svdq), "svdq_w8a8", (128, 128)),
    ]
    with gc_tp_plans(group, requests) as (e4m3_p, sc_p, sc_dup, bf16_p, svdq_p):
      assert sc_p == sc_dup and e4m3_p != sc_p
      x_fp8 = torch.full((33, 128), rank + 1.0, device=device).to(torch.float8_e4m3fn)
      w_fp8 = torch.eye(128, device=device).to(torch.float8_e4m3fn)
      sx = torch.tensor([rank + 1.0], device=device)
      sw = torch.ones_like(sx)
      u_out = gc_tp_fp8_gemm_allreduce(x_fp8, w_fp8, e4m3_p)
      s_out = gc_tp_fp8_scaled_gemm_allreduce(x_fp8, w_fp8, sx, sw, sc_dup)
      assert torch.equal(u_out.view(torch.uint8), torch.full_like(u_out, 3.0).view(torch.uint8))
      assert torch.equal(s_out, torch.full_like(s_out, 5.0))

      assert torch.equal(
        gc_tp_bf16_gemm_allreduce(x_bf16, w_bf16, bf16_p).view(torch.int16),
        ref_bf16.view(torch.int16))
      unaligned_storage = torch.empty(m_bf16 * k_local + 1, dtype=torch.bfloat16, device=device)
      unaligned_x = unaligned_storage[1:].view(m_bf16, k_local)
      unaligned_x.copy_(x_bf16)
      assert unaligned_x.data_ptr() % 16 != 0
      assert torch.equal(
        gc_tp_bf16_gemm_allreduce(unaligned_x, w_bf16, bf16_p).view(torch.int16),
        ref_bf16.view(torch.int16))
      compiled_bf16 = torch.compile(lambda inp: gc_tp_bf16_gemm_allreduce(inp, w_bf16, bf16_p),
                                    fullgraph=True)
      assert torch.equal(compiled_bf16(x_bf16).view(torch.int16), ref_bf16.view(torch.int16))
      assert torch.equal(compiled_bf16(unaligned_x).view(torch.int16), ref_bf16.view(torch.int16))
      static_x = x_bf16.clone()
      g_bf16 = torch.cuda.CUDAGraph()
      with torch.cuda.graph(g_bf16):
        cap_bf16 = gc_tp_bf16_gemm_allreduce(static_x, w_bf16, bf16_p)
      for scale, exp in ((2.0, ref_bf16_2x), (1.0, ref_bf16)):
        static_x.copy_(x_bf16 * scale)
        g_bf16.replay()
        assert torch.equal(cap_bf16.view(torch.int16), exp.view(torch.int16))
      del g_bf16

      dist.barrier(group=group)
      reused_u_out = gc_tp_fp8_gemm_allreduce(x_fp8, w_fp8, e4m3_p)
      assert torch.equal(reused_u_out.view(torch.uint8),
                         torch.full_like(u_out, 3.0).view(torch.uint8))

      for lora_rank in (0, 32, 64, 128):
        la = (torch.randn(m_pad, lora_rank, dtype=torch.bfloat16, device=device) *
              0.1 if lora_rank else None)
        lu = (torch.randn(n_svdq, lora_rank, dtype=torch.bfloat16, device=device) *
              0.1 if lora_rank else None)
        ref_s = svdq_gemm_w8a8(act, wgt, ascales, wscales, lora_act_in=la, lora_up=lu)
        dist.all_reduce(ref_s[:logical_m], group=group)
        out_s = gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, la, lu, svdq_p,
                                               logical_m)
        assert torch.equal(out_s[:logical_m].view(torch.int16), ref_s[:logical_m].view(torch.int16))
        if lora_rank == 128:
          out_short = gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, la, lu, svdq_p, 97)
          assert torch.equal(out_short[:97].view(torch.int16), ref_s[:97].view(torch.int16))
          comp_s = torch.compile(
            lambda x: gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, x, lu, svdq_p,
                                                     logical_m),
            fullgraph=True,
          )
          assert torch.equal(
            comp_s(la)[:logical_m].view(torch.int16), ref_s[:logical_m].view(torch.int16))
          static_la = la.clone()
          g_svdq = torch.cuda.CUDAGraph()
          with torch.cuda.graph(g_svdq):
            cap_s = gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, static_la, lu,
                                                   svdq_p, logical_m)
          g_svdq.replay()
          assert torch.equal(cap_s[:logical_m].view(torch.int16),
                             ref_s[:logical_m].view(torch.int16))
          del g_svdq

      unaligned_la = torch.empty(m_pad * 32 + 1, dtype=torch.bfloat16,
                                 device=device)[1:].view(m_pad, 32)
      with pytest.raises(RuntimeError, match="Invalid SVDQ W8A8 LoRA tensors"):
        gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, unaligned_la,
                                       torch.zeros(n_svdq, 32, dtype=torch.bfloat16, device=device),
                                       svdq_p, logical_m)

    with pytest.raises(ValueError, match="Unknown or expired FP8 gc_tp plan id"):
      gc_tp_fp8_gemm_allreduce(x_fp8, w_fp8, e4m3_p)
    with pytest.raises(ValueError, match="Unknown or expired BF16 gc_tp plan id"):
      gc_tp_bf16_gemm_allreduce(x_bf16, w_bf16, bf16_p)
    with pytest.raises(ValueError, match="Unknown or expired SVDQ W8A8 gc_tp plan id"):
      gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, None, None, svdq_p, logical_m)

    # 3. Dynamic mixed-layer session on zero-DTensor RowParallelLinear (FP8 + BF16 + SVDQ W8A8).
    mesh = init_device_mesh("cuda", (2, ))
    torch.manual_seed(303)
    mixed = nn.Sequential(
      nn.Linear(257, 17, bias=True, dtype=torch.bfloat16, device=device),
      nn.Linear(256, 24, bias=False, dtype=torch.bfloat16, device=device),
      nn.Linear(256, 24, bias=True, dtype=torch.bfloat16, device=device),
      nn.Linear(256, 128, bias=True, dtype=torch.bfloat16, device=device),
    )
    from torch.distributed.tensor import Replicate

    parallelize_module(
      mixed,
      mesh,
      {
        "0": RowwiseParallel(input_layouts=Replicate()),
        "1": RowwiseParallel(),
        "2": RowwiseParallel(),
        "3": RowwiseParallel(),
      },
    )
    mixed._is_parallelized = True

    cache_dit.quantize(
      mixed,
      QuantizeConfig(
        backend="cache_dit",
        quant_type="float8_per_row",
        regional_quantize=False,
        exclude_layers=["1", "2", "3"],
      ),
    )
    mixed._is_quantized = False
    cache_dit.quantize(
      mixed,
      QuantizeConfig(
        quant_type="svdq_fp8_r32_dq",
        regional_quantize=False,
        exclude_layers=["0", "1", "2"],
      ),
    )
    assert isinstance(mixed[0], RowParallelLinear) and isinstance(mixed[0].linear, QW8A8Linear)
    assert isinstance(mixed[3], RowParallelLinear) and isinstance(mixed[3].linear, SVDQW8A8Linear)

    hook_hits = 0

    def _count_hook(_m: object, _i: object, out: torch.Tensor) -> torch.Tensor:
      nonlocal hook_hits
      hook_hits += 1
      return out

    mixed[1].register_forward_hook(_count_hook)

    from cache_dit.distributed.tensor_parallel import collectives as tp_collectives

    torch.manual_seed(404)
    x_257 = torch.randn(1, 97, 257, dtype=torch.bfloat16, device=device) * 0.25
    x_256_local = torch.randn(1, 97, 256, dtype=torch.bfloat16, device=device).chunk(
      2, dim=-1)[rank].contiguous() * 0.25
    with patch.object(tp_collectives, "all_reduce_sum",
                      wraps=tp_collectives.all_reduce_sum) as reduce_spy:
      ref_fp8 = mixed[0](x_257)
    reduce_spy.assert_called_once()
    assert reduce_spy.call_args.args[0].shape == (1, 97, 17)
    assert reduce_spy.call_args.args[0].dtype == torch.bfloat16
    ref_fp8_1row = mixed[0](x_257[:, :1])
    ref_fp8_gelu = mixed[0](x_257, activation="gelu")
    assert torch.equal(ref_fp8_gelu, F.gelu(ref_fp8, approximate="none"))
    ref_bf16_nb = mixed[1](x_256_local)
    ref_bf16_post = x_256_local.reshape(-1, 128) @ mixed[2].linear.weight.contiguous().t()
    dist.all_reduce(ref_bf16_post, group=group)
    ref_bf16_post = ref_bf16_post.view(1, 97, 24) + mixed[2].bias
    ref_svdq = mixed[3](x_256_local)

    with tp_overlap_context(mixed, row_sizes=[97]):
      with patch.object(tp_collectives, "all_reduce_sum",
                        wraps=tp_collectives.all_reduce_sum) as reduce_spy:
        static_svdq = mixed[3](x_256_local)
        reduce_spy.assert_not_called()
      assert torch.equal(static_svdq.view(torch.int16), ref_svdq.view(torch.int16))

    hook_hits = 0
    sessions = enable_tp_overlap([mixed])
    assert len(sessions) == 1
    assert torch.equal(mixed[0](x_257).view(torch.int16), ref_fp8.view(torch.int16))
    assert torch.equal(mixed[0](x_257, activation="gelu").view(torch.int16),
                       ref_fp8_gelu.view(torch.int16))
    assert torch.equal(mixed[0](x_257[:, :1]).view(torch.int16), ref_fp8_1row.view(torch.int16))
    assert torch.equal(mixed[1](x_256_local).view(torch.int16), ref_bf16_nb.view(torch.int16))
    assert hook_hits == 1
    assert torch.equal(mixed[2](x_256_local).view(torch.int16), ref_bf16_post.view(torch.int16))
    assert torch.equal(mixed[3](x_256_local).view(torch.int16), ref_svdq.view(torch.int16))

    comp_fp8 = torch.compile(mixed[0], fullgraph=True)
    assert torch.equal(comp_fp8(x_257).view(torch.int16), ref_fp8.view(torch.int16))

    dist_dispatch.remove_parallelism_stats(mixed)
    assert not mixed[0].is_overlap_active() and not hasattr(mixed, "_cache_dit_tp_overlap_sessions")
    assert torch.equal(mixed[1](x_256_local).view(torch.int16), ref_bf16_nb.view(torch.int16))

    # 4. B2 ReduceScatter, 0-SM CE-DMA AllGather, mixed AG->RS->AR session, and FP8 fused MLP.
    _check_tp2_b2_rs_ag_and_fused_mlp(rank, device, group)

    # 5. SVDQ W8A8 TP-SP RS/AG overlap + few_shot deferred binding & auto-compile CUDA Graph.
    _check_tp2_svdq_sp_and_few_shot(rank, device, group)

    # 6. ReduceScatter overlap with rank-divergent padded K (one group-wide row schedule).
    _check_tp2_rs_divergent_k(rank, device, group)

    # 7. quantize() detaches and rebinds a live overlap session (TP-SP AG + RS).
    _check_tp2_quantize_rebind(rank, device, group)

    # 8. Uneven BF16 colwise shards are discovered identically on every rank.
    _check_tp2_unaligned_colwise_discovery(rank, device, group)

    # 9. quantize() defers the rebind while SVDQ few-shot is pending and binds after materialize.
    _check_tp2_quantize_rebind_few_shot(rank, device, group)

    # 10. A rank without eligible layers fails the whole group instead of hanging the handshake.
    _check_tp2_no_layer_negotiation(rank, device, group)

    # 11. Weight-only FP8/NVFP4 RowParallelLinear overlap matches the non-overlap path.
    _check_tp2_weight_only_overlap(rank, device, group, mesh)
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not cuda_ext_is_available() or torch.cuda.device_count() < 2,
                    reason="Requires the CUDA extension and two GPUs")
def test_tp2_overlap_kernels_and_sessions(tmp_path: Path) -> None:
  if not _has_peer_sm120_gpus(2):
    pytest.skip("Requires two peer-accessible SM120 GPUs")
  torch.multiprocessing.spawn(_check_tp2_overlap_suite, args=(tmp_path, ), nprocs=2)


# -------------------------------------------------------------------------------------------------
# 4-GPU SM120 Tests (TP4 Bit-Exact Reduce/BF16/SVDQ/Checkpoint + Hybrid CP2xTP2)
# -------------------------------------------------------------------------------------------------


@torch.no_grad()
def _check_tp4_overlap_suite(rank: int, path: Path) -> None:
  ops = _get_required_ops_module()
  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  dist.init_process_group("nccl",
                          init_method=(path / "rdzv_tp4").as_uri(),
                          rank=rank,
                          world_size=4,
                          device_id=device)
  try:
    group = dist.group.WORLD
    slab = symm.empty(_HEADER_BYTES + 16 * _FOUR_MIB, dtype=torch.uint8, device=device)
    slab.zero_()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    handle = symm.rendezvous(slab, group)
    slabs = [slab if i == rank else handle.get_buffer(i, slab.shape, slab.dtype) for i in range(4)]
    workspace = ops.gc_tp_pcie_workspace(slabs, rank)
    zero_patterns = (
      (0, -32768, 0, -32768, 0, -32768, 1, -32767),
      (-32768, 0, 0, -32768, -32768, 0, 0x3f80, -16512),
      (-32768, -32768, 0, 0, 0, 0, 0x7f7f, 0x0080),
      (-32768, -32768, -32768, 0, 0, 0, 0, -32768),
    )
    edge = torch.tensor(zero_patterns[rank], dtype=torch.int16, device=device).view(torch.bfloat16)
    for packs in (1, 17, 256, 1):
      partial = edge.repeat(packs)
      expected = _rank_order_bf16_sum(partial, group)
      workspace.reduce_(partial)
      finite = torch.isfinite(expected)
      assert torch.equal(partial.isnan(), expected.isnan())
      assert torch.equal(partial.view(torch.int16)[finite], expected.view(torch.int16)[finite])
    torch.manual_seed(100 + rank)
    for numel in (_FOUR_MIB // 2, 1024, _FOUR_MIB // 2):
      partial = torch.randn(numel, dtype=torch.bfloat16, device=device) * 0.5
      expected = _rank_order_bf16_sum(partial, group)
      workspace.reduce_(partial)
      assert torch.equal(partial.view(torch.int16), expected.view(torch.int16))
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    del workspace, slabs, handle
    dist.barrier(group=group)
    del slab

    m_bf16, n_bf16, k_local = 97, 24, 135 + rank
    torch.manual_seed(510 + rank)
    x_bf16 = torch.randn(m_bf16, k_local, dtype=torch.bfloat16, device=device) * 0.25
    w_bf16 = torch.randn(n_bf16, k_local, dtype=torch.bfloat16, device=device) * 0.25
    ref_bf16 = _rank_order_bf16_sum(x_bf16 @ w_bf16.t(), group)

    m_pad, logical_m, n_svdq, k_svdq, lora_rank = 256, 197, 128, 256, 128
    torch.manual_seed(610 + rank)
    act = (torch.randn(m_pad, k_svdq, dtype=torch.bfloat16, device=device) * 0.25).to(
      torch.float8_e4m3fn)
    wgt = (torch.randn(n_svdq, k_svdq, dtype=torch.bfloat16, device=device) * 0.25).to(
      torch.float8_e4m3fn)
    ascales = torch.rand(m_pad, dtype=torch.float32, device=device) * 0.5 + 0.25
    wscales = torch.rand(n_svdq, dtype=torch.float32, device=device) * 0.5 + 0.25
    la = torch.randn(m_pad, lora_rank, dtype=torch.bfloat16, device=device) * 0.1
    lu = torch.randn(n_svdq, lora_rank, dtype=torch.bfloat16, device=device) * 0.1
    ref_svdq = _rank_order_bf16_sum(
      svdq_gemm_w8a8(act, wgt, ascales, wscales, lora_act_in=la, lora_up=lu)[:logical_m], group)
    with gc_tp_plans(group, [((m_bf16, n_bf16, k_local), "bf16", (16, 32, 49)),
                             ((m_pad, n_svdq, k_svdq), "svdq_w8a8", (128, 128))]) as (
                               bf16_p,
                               svdq_p,
                             ):
      assert torch.equal(
        gc_tp_bf16_gemm_allreduce(x_bf16, w_bf16, bf16_p).view(torch.int16),
        ref_bf16.view(torch.int16))
      out_s = gc_tp_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, la, lu, svdq_p, logical_m)
      assert torch.equal(out_s[:logical_m].view(torch.int16), ref_svdq.view(torch.int16))

    config = ParallelismConfig(tp_size=4, tp_overlap=True)
    for mode in _MODES:
      model = cache_dit.load(nn.Sequential(nn.Linear(515, 17, dtype=torch.bfloat16, device=device)),
                             str(path / mode))
      model = _RowwiseSeqPlanner().apply(model, config)
      tp_layer = model[0]
      inner = tp_layer.linear
      torch.manual_seed(60)
      full = torch.randn(1, 97, 515, dtype=torch.bfloat16, device=device) * 0.5
      local = full.chunk(4, dim=-1)[rank]

      def _rank_ref(inp: torch.Tensor) -> torch.Tensor:
        qx, sx = inner.quantize_input(inp.chunk(4, dim=-1)[rank])
        reduced = _rank_order_bf16_sum(
          fp8_gemm(qx, inner.qweight, sx, inner.wscales, mode=inner.mode), group)
        return reduced[:, :inner.out_features].view(*inp.shape[:-1],
                                                    inner.out_features) + tp_layer.bias

      ref, ref_2x = _rank_ref(full), _rank_ref(full * 2)
      multi_chunk_m = (_FOUR_MIB // (2 * inner.quantized_out_features)) + 33
      with tp_overlap_context(model, group, [1, 97, multi_chunk_m]):
        assert torch.equal(model(local).view(torch.int16), ref.view(torch.int16))
        compiled = torch.compile(model, fullgraph=True)
        assert torch.equal(compiled(local).view(torch.int16), ref.view(torch.int16))
        static = local.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
          captured = model(static)
        for factor, exp in ((2.0, ref_2x), (1.0, ref)):
          static.copy_(local * factor)
          graph.replay()
          assert torch.equal(captured.view(torch.int16), exp.view(torch.int16))
        del graph
        big = model(
          torch.randn(1, multi_chunk_m, inner.in_features, dtype=torch.bfloat16, device=device) *
          0.25)
        assert big.shape == (1, multi_chunk_m, 17) and torch.isfinite(big).all()
  finally:
    dist.destroy_process_group()


@torch.no_grad()
def _check_tp2_subgroup_in_hybrid_mesh(rank: int, path: Path) -> None:
  """Exercise TP2 subgroups of a CP2xTP2 mesh without driving CP collectives."""
  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  dist.init_process_group("nccl",
                          init_method=(path / "rdzv_hybrid").as_uri(),
                          rank=rank,
                          world_size=4,
                          device_id=device)
  try:
    config = ParallelismConfig(ulysses_size=2, tp_size=2, tp_overlap=True)
    model = cache_dit.load(nn.Sequential(nn.Linear(257, 17, dtype=torch.bfloat16, device=device)),
                           str(path / "per_row"))
    model = _RowwiseSeqPlanner().apply(model, config)
    tp_layer = model[0]
    assert tp_layer.runtime.tp_size == 2

    from cache_dit.distributed.tensor_parallel import collectives as tp_collectives

    fit_m = 64
    local_k = tp_layer.linear.in_features
    large_m = (_FOUR_MIB // (2 * tp_layer.linear.quantized_out_features)) + 1
    with tp_overlap_context(model, row_sizes=[fit_m, large_m]):
      x_fit = torch.randn(1, fit_m, local_k, dtype=torch.bfloat16, device=device) * 0.5
      assert model(x_fit).shape == (1, fit_m, 17)
      x_unprepared = torch.randn(1, 5, local_k, dtype=torch.bfloat16, device=device) * 0.5
      with patch.object(tp_collectives, "all_reduce_sum",
                        wraps=tp_collectives.all_reduce_sum) as nccl:
        assert model(x_unprepared).shape == (1, 5, 17)
        nccl.assert_called_once()
      x_big = torch.randn(1, large_m, local_k, dtype=torch.bfloat16, device=device) * 0.25
      out_big = model(x_big)
      assert out_big.shape == (1, large_m, 17) and torch.isfinite(out_big).all()
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not cuda_ext_is_available() or torch.cuda.device_count() < 4,
                    reason="Requires the CUDA extension and four GPUs")
def test_tp4_and_tp2_subgroup_overlap(tmp_path: Path) -> None:
  if not _has_peer_sm120_gpus(4):
    pytest.skip("Requires four peer-accessible SM120 GPUs")
  for mode in _MODES:
    _save_rowwise_checkpoint(tmp_path / mode, mode, 515, 17, True)
  torch.multiprocessing.spawn(_check_tp4_overlap_suite, args=(tmp_path, ), nprocs=4)

  hybrid_dir = tmp_path / "hybrid"
  _save_rowwise_checkpoint(hybrid_dir / "per_row", "per_row", 257, 17, True)
  torch.multiprocessing.spawn(_check_tp2_subgroup_in_hybrid_mesh, args=(hybrid_dir, ), nprocs=4)


def test_tp_overlap_spec_is_device_independent() -> None:
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear
  from cache_dit.quantization.fp8.linear import QW8A16Linear
  from cache_dit.quantization.svdquant.wNa8 import SVDQW8A8Linear

  fp8 = QW8A8Linear(128, 128, mode="per_row", bias=False)
  spec = fp8.tp_overlap_spec("all_reduce")
  assert spec is not None and spec.n_pad == 128 and spec.k_pad == 128

  svdq = SVDQW8A8Linear(128, 128, rank=32, bias=False)
  sspec = svdq.tp_overlap_spec("all_reduce")
  assert sspec is not None and sspec.mode == "svdq_w8a8"

  nv = NVFP4Linear(128, 128, bias=False)
  nspec = nv.tp_overlap_spec("all_reduce")
  assert nspec is not None and nspec.mode == "nvfp4"
  assert nv.tp_overlap_spec("all_gather") is not None
  assert nv.tp_overlap_spec("reduce_scatter") is not None

  fp8_wo = QW8A16Linear(128, 128, bias=False)
  wo_spec = fp8_wo.tp_overlap_spec("all_reduce")
  assert wo_spec is not None
  assert (wo_spec.n_pad, wo_spec.k_pad, wo_spec.mode) == (128, 128, "fp8_weight_only")
  assert fp8_wo.tp_overlap_spec("all_gather") is None

  nv_wo = NVFP4WeightOnlyLinear(128, 128, bias=False)
  nv_wo_spec = nv_wo.tp_overlap_spec("all_reduce")
  assert nv_wo_spec is not None
  assert (nv_wo_spec.n_pad, nv_wo_spec.k_pad, nv_wo_spec.mode) == (128, 256, "nvfp4_weight_only")
  assert nv_wo.tp_overlap_spec("all_gather") is None


def test_tp_overlap_bf16_cpu_discovery_and_extra_error_delegation(
    monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(tp_overlap_mod, "current_platform", SimpleNamespace(device_type="cuda"))
  monkeypatch.setattr(dist, "is_initialized", lambda: False)
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  rt = TPGroupRuntime(type("_G", (), {"group_name": "tp"})())
  bf16_ar = RowParallelLinear(nn.Linear(64, 64, bias=False, dtype=torch.bfloat16), rt,
                              LinearShardSpec(mode="rowwise"),
                              ActivationLayout("shard_last", "replicate"))
  # BF16 entry discovery no longer rejects CPU weights locally; residency is negotiated as a group.
  entry = tp_overlap_mod._entry_for_layer(bf16_ar)
  assert entry is not None and entry[1].spec == (64, 64, "bf16", "all_reduce")

  class _StopSession(Exception):
    pass

  monkeypatch.setattr(
    tp_overlap_mod,
    "open_gc_tp_session",
    lambda g, s, **kw: (_ for _ in ()).throw(_StopSession(kw.get("extra_error"))),
  )
  # Non-distributed mode still raises locally on CPU residency.
  with pytest.raises(ValueError, match="on CUDA"):
    enable_tp_overlap([nn.Sequential(bf16_ar)])

  # Under distributed mode local device errors are forwarded to session negotiation via extra_error.
  monkeypatch.setattr(dist, "is_initialized", lambda: True)
  with pytest.raises(_StopSession, match="on CUDA"):
    enable_tp_overlap([nn.Sequential(bf16_ar)])

  # open_gc_tp_session forwards extra_error as request_error into _negotiate_group.
  seen = {}

  def _fake_negotiate(group, size, request_error, signature):
    seen["request_error"] = request_error
    raise _StopSession(request_error)

  monkeypatch.setattr(gc_tp_mod, "_negotiate_group", _fake_negotiate)
  fake_group = SimpleNamespace(size=lambda: 2)
  with pytest.raises(_StopSession):
    gc_tp_mod.open_gc_tp_session(fake_group, [(128, 128, "per_row", "all_reduce")],
                                 extra_error="caller preflight failed")
  assert seen["request_error"] == "caller preflight failed"


@torch.no_grad()
def _tp2_cpu_residency_negotiation_worker(rank: int, rdzv_path: str) -> None:
  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  dist.init_process_group("nccl",
                          init_method=Path(rdzv_path).as_uri(),
                          rank=rank,
                          world_size=2,
                          device_id=device)
  group = dist.group.WORLD
  try:
    rt = TPGroupRuntime(group)
    inner = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16, device=device)
    layer = RowParallelLinear(inner, rt, LinearShardSpec(mode="rowwise"),
                              ActivationLayout("shard_last", "replicate"))
    if rank == 1:
      layer.linear.weight = nn.Parameter(layer.linear.weight.detach().cpu(), requires_grad=False)
    model = nn.Sequential(layer)
    model._is_parallelized = True
    with pytest.raises(ValueError, match="on CUDA"):
      enable_tp_overlap([model])
    assert not layer.is_overlap_active()
    # Both ranks caught the negotiated error and can still run collectives together.
    dist.barrier(group=group)
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not cuda_ext_is_available() or torch.cuda.device_count() < 2,
                    reason="Requires the CUDA extension and two GPUs")
def test_tp2_rank_local_cpu_weight_fails_negotiation_without_hang(tmp_path: Path) -> None:
  if not _has_peer_sm120_gpus(2):
    pytest.skip("Requires two peer-accessible SM120 GPUs")
  torch.multiprocessing.spawn(_tp2_cpu_residency_negotiation_worker,
                              args=(str(tmp_path / "rdzv_residency"), ),
                              nprocs=2,
                              join=True)


def test_gc_tp_plans_extra_error_reaches_negotiation(monkeypatch) -> None:
  seen = []

  class _Stop(Exception):
    pass

  def _fake_negotiate(group, size, request_error, signature):
    seen.append(request_error)
    raise _Stop(request_error)

  monkeypatch.setattr(gc_tp_mod, "_negotiate_group", _fake_negotiate)
  fake_group = SimpleNamespace(size=lambda: 2)
  with pytest.raises(_Stop):
    with gc_tp_mod.gc_tp_plans(fake_group, [], extra_error="context preflight failed"):
      pass
  assert seen == ["context preflight failed"]

  with pytest.raises(_Stop):
    with gc_tp_mod.gc_tp_plans(fake_group, []):
      pass
  assert seen == ["context preflight failed", None]


@torch.no_grad()
def _tp2_context_cpu_residency_worker(rank: int, rdzv_path: str) -> None:
  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  dist.init_process_group("nccl",
                          init_method=Path(rdzv_path).as_uri(),
                          rank=rank,
                          world_size=2,
                          device_id=device)
  group = dist.group.WORLD
  try:
    rt = TPGroupRuntime(group)
    inner = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16, device=device)
    layer = RowParallelLinear(inner, rt, LinearShardSpec(mode="rowwise"),
                              ActivationLayout("shard_last", "replicate"))
    if rank == 1:
      layer.linear.weight = nn.Parameter(layer.linear.weight.detach().cpu(), requires_grad=False)
    model = nn.Sequential(layer)
    model._is_parallelized = True
    with pytest.raises(ValueError, match="weights on CUDA"):
      with tp_overlap_context(model, row_sizes=[64]):
        pass
    assert not layer.is_overlap_active()
    dist.barrier(group=group)
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not cuda_ext_is_available() or torch.cuda.device_count() < 2,
                    reason="Requires the CUDA extension and two GPUs")
def test_tp2_tp_overlap_context_cpu_weight_fails_without_hang(tmp_path: Path) -> None:
  if not _has_peer_sm120_gpus(2):
    pytest.skip("Requires two peer-accessible SM120 GPUs")
  torch.multiprocessing.spawn(_tp2_context_cpu_residency_worker,
                              args=(str(tmp_path / "rdzv_context_residency"), ),
                              nprocs=2,
                              join=True)
