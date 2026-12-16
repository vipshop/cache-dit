"""Unit, TP2, TP4, and TP2-subgroup tests for SM120 GEMM + PCIe AllReduce overlap."""

from __future__ import annotations

import functools
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch._dynamo.source import ConstantSource
from torch._inductor import config as inductor_config
from torch._inductor import cudagraph_trees
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.distributed import _symmetric_memory as symm
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import ParallelStyle, RowwiseParallel, parallelize_module
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import cache_dit
from cache_dit.distributed import dispatch as dist_dispatch
from cache_dit.distributed import tp_overlap as tp_overlap_mod
from cache_dit.distributed.config import ParallelismConfig
from cache_dit.distributed.tp import (
  ActivationLayout,
  ColumnParallelLinear,
  LinearShardSpec,
  RowParallelLinear,
  TPGroupRuntime,
  TPPlan,
  TPWeightPlan,
  apply_tensor_parallel_plan,
)
from cache_dit.distributed.tp_overlap import (
  enable_tp_overlap,
  release_tp_overlap,
  tp_overlap_context,
)
from cache_dit.distributed.transformers.register import TensorParallelismPlanner
from cache_dit.kernels import (
  cuda_ext_is_available,
  fp8_overlap_plans,
  overlap_bf16_allgather_gemm,
  overlap_bf16_gemm_allreduce,
  overlap_bf16_gemm_reducescatter,
  overlap_fp8_allgather_gemm,
  overlap_fp8_gemm_allreduce,
  overlap_fp8_scaled_gemm_allreduce,
  overlap_fp8_scaled_gemm_reducescatter,
  overlap_svdq_w8a8_gemm_allreduce,
  svdq_gemm_w8a8,
)
from cache_dit.kernels import overlap as overlap_mod
from cache_dit.kernels.cuda_ext import _get_required_ops_module
from cache_dit.kernels.fp8 import fp8_gemm, fp8_quantize_torch
from cache_dit.quantization import dispatch as quant_dispatch
from cache_dit.quantization.config import QuantizeConfig
from cache_dit.quantization.fp8.dtensor import QW8A8ShardLinear
from cache_dit.quantization.fp8.linear import QW8A8Linear
from cache_dit.quantization.serialization import save_quantized_component
from cache_dit.quantization.shard import ShardSpec
from cache_dit.quantization.svdquant.dtensor import SVDQW8A8ShardLinear

_MODES = ("per_row", "per_tensor", "per_block")
_HEADER_BYTES = 512
_FOUR_MIB = 4 << 20
_BF16_PATTERNS = 65536


def _make_fake_slab(marker_rank: int | None = None) -> torch.Tensor:
  slab = torch.zeros(64, dtype=torch.uint8)
  if marker_rank is not None:
    slab[:16].view(torch.int64)[marker_rank] = overlap_mod._ipc_marker(marker_rank)
  return slab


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
      output_list[idx] = (overlap_mod._PeerState(None, obj.signature, uuids[idx], accessible[idx],
                                                 obj.env_error, obj.k_pads)
                          if isinstance(obj, overlap_mod._PeerState) else None)

  ops = ops or SimpleNamespace(overlap_fp8_plan=object(), overlap_pcie_workspace=object())
  monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
  monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
  monkeypatch.setattr(overlap_mod, "cuda_ext_is_available", lambda: True)
  monkeypatch.setattr(overlap_mod, "_get_required_ops_module", lambda: ops)
  monkeypatch.setattr(overlap_mod, "_HAS_ORDERED_EFFECTS", True)
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
  monkeypatch.setattr(torch.cuda, "device_count", lambda: len(uuids))
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: capability)
  monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda _a, b: uuids[b] in accessible[0])
  monkeypatch.setattr(
    torch.cuda,
    "get_device_properties",
    lambda d: SimpleNamespace(uuid=uuids[d if isinstance(d, int) else d.index]),
  )
  monkeypatch.setattr(torch.cuda, "current_stream",
                      lambda _d: SimpleNamespace(synchronize=lambda: None))
  monkeypatch.setattr(torch.cuda, "synchronize", on_sync or (lambda _d: None))
  monkeypatch.setattr(dist, "all_gather_object", _gather)
  monkeypatch.setattr(dist, "get_world_size", lambda: size)
  monkeypatch.setattr(dist, "is_initialized", lambda: True)
  monkeypatch.setattr(dist, "barrier", on_barrier or (lambda **_kw: None))
  monkeypatch.setattr(overlap_mod.symm, "empty", on_empty or (lambda *_a, **_kw: _make_fake_slab()))
  default_handle = SimpleNamespace(get_buffer=lambda p, _s, _d: _make_fake_slab(p))
  monkeypatch.setattr(overlap_mod.symm, "rendezvous", on_rendezvous
                      or (lambda _l, _g: default_handle))
  return SimpleNamespace(size=lambda: size, rank=lambda: 0)


def _make_dtensor_api_hook(fn: functools.partial) -> object:

  def _hook(*_args: object) -> object:
    return fn

  _hook.__module__ = "torch.distributed.tensor._api"
  return _hook


class _RowwiseSeqPlanner(TensorParallelismPlanner):
  _supports_tp_sp = True

  def _apply(
    self,
    transformer: nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> tuple[nn.Module, list[dict[str, ParallelStyle]]]:
    mesh = self.mesh(parallelism_config)
    if parallelism_config.tp_backend == "native":
      specs = {
        name: LinearShardSpec(mode="rowwise")
        for name, module in transformer.named_children() if isinstance(module, nn.Linear)
      }
      apply_tensor_parallel_plan(
        transformer,
        TPPlan(TPWeightPlan(linear_specs=specs), sequence_layout="replicated"),
        mesh.get_group(),
        device=next(transformer.parameters()).device,
      )
      return transformer, []
    plan = {
      name: RowwiseParallel()
      for name, module in transformer.named_children() if isinstance(module, nn.Linear)
    }
    return parallelize_module(transformer, mesh, plan), [plan]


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
  if any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(count)):
    return False
  return all(
    torch.cuda.can_device_access_peer(i, j) for i in range(count) for j in range(count) if i != j)


# -------------------------------------------------------------------------------------------------
# CPU Unit Tests (FakeTensor, Row-Count Heuristics, Admission/Teardown, Layer Discovery)
# -------------------------------------------------------------------------------------------------


def test_overlap_fake_registration_and_metadata_guards() -> None:
  with FakeTensorMode():
    a = torch.empty((33, 128), dtype=torch.float8_e4m3fn, device="cuda")
    w = torch.empty((64, 128), dtype=torch.float8_e4m3fn, device="cuda")
    sx = torch.empty((33, ), dtype=torch.float32, device="cuda")
    sw = torch.empty((64, ), dtype=torch.float32, device="cuda")
    unit_out = overlap_fp8_gemm_allreduce(a, w, 1)
    scaled_out = overlap_fp8_scaled_gemm_allreduce(a, w, sx, sw, 2)
    assert isinstance(unit_out, FakeTensor) and unit_out.shape == (33, 64)
    assert unit_out.dtype == torch.float8_e4m3fn and scaled_out.dtype == torch.bfloat16

    rs_fp8_r0 = overlap_fp8_scaled_gemm_reducescatter(a, w, sx, sw, 2, 1, 17)
    rs_fp8_r1 = overlap_fp8_scaled_gemm_reducescatter(a, w, sx, sw, 2, 1, 16)
    assert isinstance(rs_fp8_r0, FakeTensor) and rs_fp8_r0.shape == (17, 64)
    assert rs_fp8_r1.shape == (16, 64) and rs_fp8_r0.dtype == torch.bfloat16

    x = torch.empty((32, 17), dtype=torch.bfloat16, device="cuda")
    w_bf16 = torch.empty((16, 17), dtype=torch.bfloat16, device="cuda")
    bf16_out = overlap_bf16_gemm_allreduce(x, w_bf16, 3)
    assert isinstance(bf16_out, FakeTensor) and bf16_out.shape == (32, 16)
    rs_bf16 = overlap_bf16_gemm_reducescatter(x, w_bf16, 3, 2, 8)
    assert isinstance(rs_bf16, FakeTensor) and rs_bf16.shape == (16, 16)

    x_ag = torch.empty((32, 16), dtype=torch.bfloat16, device="cuda")
    w_ag = torch.empty((16, 16), dtype=torch.bfloat16, device="cuda")
    ag_fp8 = overlap_fp8_allgather_gemm(a[:17], w, sx[:17], sw, 5, 33, 1)
    ag_bf16 = overlap_bf16_allgather_gemm(x_ag, w_ag, 6, 32, 2)
    assert isinstance(ag_fp8, FakeTensor) and ag_fp8.shape == (33, 64)
    assert isinstance(ag_bf16, FakeTensor) and ag_bf16.shape == (64, 16)

    act = torch.empty((128, 128), dtype=torch.float8_e4m3fn, device="cuda")
    wgt = torch.empty((128, 128), dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.empty((128, ), dtype=torch.float32, device="cuda")
    lora = torch.empty((128, 32), dtype=torch.bfloat16, device="cuda")
    svdq_out = overlap_svdq_w8a8_gemm_allreduce(act, wgt, scales, scales, lora, lora, 4, 97)
    svdq_no_lora = overlap_svdq_w8a8_gemm_allreduce(act, wgt, scales, scales, None, None, 4, 97)
    assert isinstance(svdq_out, FakeTensor) and svdq_out.shape == svdq_no_lora.shape == (128, 128)

    for bad_call in (
        lambda: overlap_fp8_gemm_allreduce(a.to(torch.bfloat16), w, 1),
        lambda: overlap_fp8_gemm_allreduce(
          a, torch.empty((8, 128), dtype=torch.float8_e4m3fn, device="cuda"), 1),
        lambda: overlap_fp8_scaled_gemm_allreduce(a, w, sx.to(torch.bfloat16), sw, 2),
        lambda: overlap_fp8_scaled_gemm_reducescatter(a, w, sx, sw, 2, 0, 17),
        lambda: overlap_bf16_gemm_allreduce(
          x, torch.empty((12, 17), dtype=torch.bfloat16, device="cuda"), 3),
        lambda: overlap_bf16_gemm_reducescatter(x, w_bf16, 3, 3, 10),
        lambda: overlap_fp8_allgather_gemm(a[:17], w, sx[:17], sw, 5, 0, 1),
        lambda: overlap_bf16_allgather_gemm(x[:16], w_bf16, 6, 32, 2),
        lambda: overlap_bf16_allgather_gemm(x_ag, w_ag, 6, 32, 0),
        lambda: overlap_svdq_w8a8_gemm_allreduce(act, wgt, scales, scales, lora, None, 4, 97),
        lambda: overlap_svdq_w8a8_gemm_allreduce(act, wgt, scales, scales, None, None, 4, 0),
        lambda: overlap_svdq_w8a8_gemm_allreduce(
          torch.empty((64, 128), dtype=torch.float8_e4m3fn, device="cuda"), wgt, scales[:64],
          scales, None, None, 4, 64),
    ):
      with pytest.raises(RuntimeError):
        bad_call()


def test_select_row_counts_modes_and_hardware_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
  assert overlap_mod._select_row_counts(None, 4096, 8192, None) == (32, 4064)
  assert overlap_mod._select_row_counts("per_row", 64, 128, None) == (64, )
  assert overlap_mod._select_row_counts("per_row", 97, 24, (48, 49)) == (48, 49)
  for mode, m, n_pad, align, min_segs in (
    ("per_row", 4096, 3072, 32, 4),
    ("bf16", 2056, 5376, 8, 6),
    ("svdq_w8a8", 2048, 5376, 128, 8),
  ):
    rows = overlap_mod._select_row_counts(mode, m, n_pad, None)
    assert sum(rows) == m and len(rows) >= min_segs and all(r > 0 and r % align == 0 for r in rows)

  dev = torch.device("cuda", 0)
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  # PRO 6000 (188 SM): FP8 is strongly comm-bound; heavy BF16 is balanced.
  monkeypatch.setattr(torch.cuda, "get_device_properties",
                      lambda _d: SimpleNamespace(multi_processor_count=188, clock_rate=2_617_000))
  fp8_6000 = overlap_mod._select_row_counts("per_row", 2136, 5376, None, k_pad=2688, device=dev)
  bf16_6000 = overlap_mod._select_row_counts("bf16", 2136, 5376, None, k_pad=7168, device=dev)
  svdq_6000 = overlap_mod._select_row_counts("svdq_w8a8", 2176, 5376, None, k_pad=3584, device=dev)
  assert sum(fp8_6000) == 2136 and fp8_6000[0] == 64
  assert sum(bf16_6000) == 2136 and bf16_6000[0] >= 256
  assert svdq_6000 == (256, 512, 1024, 384)
  r_ar = overlap_mod._compute_to_comm_ratio("per_row", 2688, 2, dev, collective="all_reduce")
  r_rs = overlap_mod._compute_to_comm_ratio("per_row", 2688, 2, dev, collective="reduce_scatter")
  assert r_ar is not None and r_rs is not None and abs(r_rs - 2.0 * r_ar) < 1e-9
  # PRO 5000 (110 SM): heavy BF16 is compute-bound -> reverse-tapered tail.
  monkeypatch.setattr(torch.cuda, "get_device_properties",
                      lambda _d: SimpleNamespace(multi_processor_count=110, clock_rate=2_300_000))
  bf16_5000 = overlap_mod._select_row_counts("bf16", 2136, 5376, None, k_pad=7168, device=dev)
  assert sum(bf16_5000) == 2136 and bf16_5000[-3:] == (384, 256, 128) and bf16_5000[0] > 384


def test_negotiate_ipc_lifecycle_and_dynamic_lru(monkeypatch: pytest.MonkeyPatch) -> None:
  gathers = 0
  sig = [((128, ), "per_row", None)]
  g2 = _patch_fake_overlap_env(monkeypatch, size=2, on_gather=lambda _o: None)

  def _count(_obj: object) -> None:
    nonlocal gathers
    gathers += 1

  g2 = _patch_fake_overlap_env(monkeypatch, size=2, on_gather=_count)
  assert overlap_mod._negotiate_group(g2, 2, None, sig) is not None and gathers == 1

  for env_key, env_val in (("NCCL_P2P_DISABLE", "1"), ("NCCL_P2P_LEVEL", "LOC"), ("NCCL_P2P_LEVEL",
                                                                                  "loc")):
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
    monkeypatch.setenv(env_key, env_val)
    with pytest.raises(RuntimeError, match="NCCL_P2P_DISABLE=1"):
      overlap_mod._negotiate_group(g2, 2, None, sig)

  g_no_p2p = _patch_fake_overlap_env(
    monkeypatch,
    size=2,
    uuids=("u0", "u1"),
    accessible=(frozenset(("u0", )), frozenset(("u1", ))),
  )
  with pytest.raises(RuntimeError, match="distinct local GPU with access to every peer"):
    overlap_mod._negotiate_group(g_no_p2p, 2, None, sig)

  # Mode alignment guards, IPC addressing, MemOp fallback, capture pinning, and ordered teardown.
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

    def __init__(self) -> None:
      self._peers = {p: _make_fake_slab(p) for p in range(2)}

    def get_buffer(self, peer: int, _s: object, _d: object) -> torch.Tensor:
      return self._peers[peer]

  class _Plan:
    fail_on: int = 0
    calls: int = 0
    memop_available: bool = True
    last_ws_args: tuple[object, ...] = ()

    @staticmethod
    def max_workspace_capacity_bytes(tp_size: int) -> int:
      return (12 << 20) if tp_size == 2 else (8 << 20)

    @staticmethod
    def has_tp2_memop() -> bool:
      return _Plan.memop_available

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
      if slot[0].item() == overlap_mod._ipc_marker(0) and slot[1].item() == 0:
        slot[1] = 99 if bad_peer_marker[0] else overlap_mod._ipc_marker(1)
    events.append(f"barrier:ws={ws_ref[-1]() is not None}:h={h_ref[-1]() is not None}"
                  if ws_ref and h_ref else "barrier:init")

  fake_ops = SimpleNamespace(
    overlap_pcie_workspace=lambda s, r, inc=True:
    (ws := _Ws(s, r, inc), ws_ref.append(weakref.ref(ws)))[0],
    overlap_fp8_plan=_Plan,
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
    overlap_mod.open_fp8_overlap_session(group, [(128, 128, "per_row")])

  monkeypatch.setattr(dist, "get_rank", lambda _g=None: 0)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))

  bad_peer_marker[0] = True
  with pytest.raises(RuntimeError, match="IPC addressing mismatch"):
    overlap_mod.open_fp8_overlap_session(group, [(128, 128, "per_row")])
  bad_peer_marker[0] = False

  for bad_req, pattern in (
    (((32, 12, 17), "bf16", None), "Invalid physical N or K"),
    (((64, 128, 128), "svdq_w8a8", None), "M multiple of 128"),
    (((256, 128, 128), "svdq_w8a8", (64, 192)), "row segments must be multiples of 128"),
  ):
    with pytest.raises(ValueError, match=pattern):
      with fp8_overlap_plans(group, [bad_req]):  # type: ignore[arg-type]
        pass

  # Build failure unmaps peer workspace/handle before barrier and leaks zero plan IDs.
  _Plan.calls, _Plan.fail_on = 0, 2
  events.clear()
  plans_before = len(overlap_mod._plans)
  with pytest.raises(RuntimeError, match="simulated plan failure"):
    with fp8_overlap_plans(group, [((32, 16, 16), "per_row", None),
                                   ((64, 16, 16), "per_row", None)]):  # type: ignore[arg-type]
      pass
  assert len(overlap_mod._plans) == plans_before and events[-1] == "barrier:ws=False:h=False"

  # Dynamic TP2 uses single-arena CE slab when MemOp is available.
  _Plan.calls, _Plan.fail_on = 0, 0
  events.clear()
  session = overlap_mod.open_fp8_overlap_session(group, [(128, 128, "per_row"),
                                                         (128, 128, "per_row")])
  assert _Plan.last_ws_args == (12 << 20, 2, False)
  assert len(overlap_mod._plans) == plans_before + 1 and session.bindings[0] == session.bindings[1]

  dyn = overlap_mod._DynamicScaledPlan(_Plan, object(), 128, 144, "per_row", max_entries=2)
  for m in (16, 64, 16, 96):
    dyn.run_scaled(SimpleNamespace(size=lambda _d, m=m: m), None, None, None, None)
  assert list(dyn._cache.keys()) == [(16, 1), (96, 1)]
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

  events.clear()
  detached: list[int] = []
  session.add_detach(lambda: detached.append(1))
  tf = SimpleNamespace(_cache_dit_tp_overlap_sessions=[session])
  release_tp_overlap(SimpleNamespace(transformer=tf))
  release_tp_overlap(SimpleNamespace(transformer=tf))
  assert detached == [1] and not hasattr(tf, "_cache_dit_tp_overlap_sessions")
  assert len(overlap_mod._plans) == plans_before
  assert events == ["sync", "barrier:ws=True:h=True", "barrier:ws=False:h=False"]

  # Without MemOp, pure AR falls back to FlashInfer while RS/AG stays single-arena CE-only.
  _Plan.memop_available = False
  ar_fallback = overlap_mod.open_fp8_overlap_session(group, [(128, 128, "per_row", "all_reduce")])
  assert _Plan.last_ws_args == (12 << 20, 2, True)
  ar_fallback.close()
  rs_no_memop = overlap_mod.open_fp8_overlap_session(group,
                                                     [(128, 128, "per_row", "reduce_scatter")])
  assert _Plan.last_ws_args == (12 << 20, 2, False)
  rs_no_memop.close()
  _Plan.memop_available = True

  # RS session pre-warms scratch, resolves SymInt local_m, retires CUDAGraphTrees on pinned close,
  # and rolls back cleanly on single-rank scratch OOM.
  _Plan.calls, _Ws.rs_scratch_calls = 0, 0
  session_rs = overlap_mod.open_fp8_overlap_session(group,
                                                    [(128, 128, "per_row", "reduce_scatter")])
  assert _Plan.calls == 0 and _Ws.rs_scratch_calls == 1
  plan_id = session_rs.bindings[0]
  assert overlap_mod._resolve_rs_local_m(5, 1, plan_id, -1) == 3
  with pytest.raises(RuntimeError):
    overlap_mod._resolve_rs_local_m(5, 1, plan_id, 2)
  shape_env = ShapeEnv(duck_shape=False)
  sym = lambda v, k: shape_env.create_symintnode(
    shape_env.create_symbol(v, source=ConstantSource(k)), hint=v)
  sym_m, sym_plan, sym_lm = sym(65, "m"), sym(plan_id, "plan"), sym(33, "lm")
  plan_expr = sym_plan.node.expr
  assert overlap_mod._resolve_rs_local_m(sym_m, 1, sym_plan, sym_lm) == sym_lm
  assert plan_expr not in shape_env.replacements
  assert int(overlap_mod._resolve_rs_local_m(sym_m, 1, sym_plan, -1)) == 33
  assert shape_env.replacements[plan_expr] == plan_id
  overlap_mod._plans[plan_id]._pinned_keys.add((64, 1))
  events.clear()
  monkeypatch.setattr(torch._dynamo, "reset", lambda: events.append("dynamo_reset"))
  session_rs.close()
  assert events == ["dynamo_reset", "sync", "barrier:ws=True:h=True", "barrier:ws=False:h=False"]

  events.clear()
  orig_ensure = _Ws.ensure_rs_send_scratch
  monkeypatch.setattr(_Ws, "ensure_rs_send_scratch", lambda _self:
                      (_ for _ in ()).throw(RuntimeError("simulated scratch OOM")))
  with pytest.raises(RuntimeError, match="simulated scratch OOM"):
    overlap_mod.open_fp8_overlap_session(group, [(128, 128, "per_row", "reduce_scatter")])
  monkeypatch.setattr(_Ws, "ensure_rs_send_scratch", orig_ensure)
  assert events[-1] == "barrier:ws=False:h=False"


def test_rs_overlap_schedule_agrees_across_unequal_local_k_pads(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Unequal local K pads (e.g. K=4865 -> 2560 vs 2432) must share one rank-invariant RS schedule.

  Without cross-rank K agreement, PRO 5000 splits M=4096 into (384,896,768) on rank 0 and
  (256,896,896) on rank 1, causing mismatched RS DMA chunk sizes or slot deadlock.
  """
  dev = torch.device("cuda", 0)
  uuids = ("uuid-0", "uuid-1")
  accessible = (frozenset(uuids), frozenset(uuids))
  props = SimpleNamespace(uuid=uuids[0], multi_processor_count=110, clock_rate=2_400_000)

  class _RecPlan:
    built: list[tuple[int, int, int, tuple[int, ...], tuple[int, ...]]] = []

    @staticmethod
    def max_workspace_capacity_bytes(_tp: int) -> int:
      return 12 << 20

    @staticmethod
    def has_tp2_memop() -> bool:
      return True

    @staticmethod
    def workspace_bytes(_whole: int, _size: int, _inc: bool = True) -> int:
      return 64

    def __init__(self,
                 _ws: object,
                 m: int,
                 n: int,
                 k: int,
                 rows: tuple[int, ...],
                 _mode_id: int,
                 _collective: int = 0,
                 _batch_size: int = 1,
                 peer_rows: tuple[int, ...] = ()) -> None:
      self.m, self.n, self.k, self.rows, self.peer_rows = m, n, k, rows, peer_rows
      _RecPlan.built.append((m, n, k, rows, peer_rows))

  class _RecWs:

    def __init__(self, _slabs: object, _rank: int, _inc: bool = True) -> None:
      pass

    def ensure_rs_send_scratch(self) -> None:
      pass

  peer_k_pads: list[tuple[int, ...]] = [(2560, ), (2432, )]
  active_rank = [0]

  def _gather_two(output_list: list[object], obj: object, group: object = None) -> None:
    if isinstance(obj, overlap_mod._PeerState):
      for idx in range(2):
        output_list[idx] = overlap_mod._PeerState(None, obj.signature, uuids[idx], accessible[idx],
                                                  obj.env_error, peer_k_pads[idx])
    else:
      output_list[0] = output_list[1] = None

  fake_ops = SimpleNamespace(overlap_pcie_workspace=_RecWs, overlap_fp8_plan=_RecPlan)
  _patch_fake_overlap_env(monkeypatch, size=2, uuids=uuids, accessible=accessible, ops=fake_ops)
  monkeypatch.setattr(dist, "all_gather_object", _gather_two)
  monkeypatch.setattr(dist, "get_rank", lambda _g=None: active_rank[0])
  monkeypatch.setattr(
    torch.cuda,
    "get_device_properties",
    lambda d: SimpleNamespace(
      uuid=uuids[d if isinstance(d, int) else d.index],
      multi_processor_count=props.multi_processor_count,
      clock_rate=props.clock_rate,
    ),
  )

  # Confirm uncoordinated local k_pad would diverge at this boundary.
  naive_r0 = overlap_mod._rs_row_plans("per_block", 4096, 2048, 2560, 2, 0, dev, 12 << 20)
  naive_r1 = overlap_mod._rs_row_plans("per_block", 4096, 2048, 2432, 2, 1, dev, 12 << 20)
  assert naive_r0[1] != naive_r1[0]

  # Dynamic session: both ranks agree on sched_k=2560 while keeping local physical k (2560 vs 2432).
  dyn_built: dict[int, tuple[int, int, int, tuple[int, ...], tuple[int, ...]]] = {}
  for rank, local_k in ((0, 2560), (1, 2432)):
    active_rank[0] = rank
    _RecPlan.built.clear()
    grp = SimpleNamespace(size=lambda: 2, rank=lambda r=rank: r)
    session = overlap_mod.open_fp8_overlap_session(grp, [(2048, local_k, "per_block",
                                                          "reduce_scatter")])
    try:
      overlap_mod._plans[session.bindings[0]]._plan_for(4096, 1)
      dyn_built[rank] = _RecPlan.built[-1]
    finally:
      session.close()
  assert dyn_built[0][2] == 2560 and dyn_built[1][2] == 2432
  assert dyn_built[0][3] == dyn_built[1][4] == (384, 896, 768)
  assert dyn_built[0][4] == dyn_built[1][3] == (384, 896, 768)

  # Two layers on rank 1 sharing local k=2432 but differing in peer k (2432 vs 2560) stay distinct.
  peer_k_pads[:] = [(2432, 2560), (2432, 2432)]
  active_rank[0] = 1
  grp1 = SimpleNamespace(size=lambda: 2, rank=lambda: 1)
  session_two = overlap_mod.open_fp8_overlap_session(grp1, [
    (2048, 2432, "per_block", "reduce_scatter"),
    (2048, 2432, "per_block", "reduce_scatter"),
  ])
  try:
    assert session_two.bindings[0] != session_two.bindings[1]
    assert overlap_mod._plans[session_two.bindings[0]]._schedule_k_pad == 2432
    assert overlap_mod._plans[session_two.bindings[1]]._schedule_k_pad == 2560
  finally:
    session_two.close()

  # Static fp8_overlap_plans also agrees across ranks with unequal local k_pad.
  peer_k_pads[:] = [(2560, ), (2432, )]
  static_built: dict[int, tuple[int, int, int, tuple[int, ...], tuple[int, ...]]] = {}
  for rank, local_k in ((0, 2560), (1, 2432)):
    active_rank[0] = rank
    _RecPlan.built.clear()
    grp = SimpleNamespace(size=lambda: 2, rank=lambda r=rank: r)
    with fp8_overlap_plans(grp, [((4096, 2048, local_k), "per_block", None, "reduce_scatter", 1)]):
      static_built[rank] = _RecPlan.built[-1]
  assert static_built[0][2] == 2560 and static_built[1][2] == 2432
  assert static_built[0][3] == static_built[1][4] == (384, 896, 768)
  assert static_built[0][4] == static_built[1][3] == (384, 896, 768)


def test_tp_overlap_layer_discovery_guards_and_rebind(monkeypatch: pytest.MonkeyPatch) -> None:
  group_a, group_b = object(), object()
  mesh_a = SimpleNamespace(get_group=lambda: group_a, size=lambda: 2, get_local_rank=lambda: 0)
  mesh_b = SimpleNamespace(get_group=lambda: group_b, size=lambda: 2, get_local_rank=lambda: 0)
  spec_a = ShardSpec(mesh_a, 2, 0, "row", full_in_features=32, full_out_features=16)
  spec_svdq = ShardSpec(mesh_a, 2, 0, "row", full_in_features=256, full_out_features=128)
  spec_b = ShardSpec(mesh_b, 2, 0, "row", full_in_features=32, full_out_features=16)

  class _SubTensor(torch.Tensor):
    pass

  class _FakeDTensor:

    def __init__(self,
                 tensor: torch.Tensor,
                 mesh: object,
                 placements: tuple[object, ...],
                 *,
                 is_cuda: bool = True) -> None:
      self._t = tensor
      self.device_mesh, self.placements = mesh, placements
      self.dtype, self.is_cuda = tensor.dtype, is_cuda

    def to_local(self) -> torch.Tensor:
      return self._t

    def detach(self) -> torch.Tensor:
      return self._t

  fp8_layer = QW8A8ShardLinear(16, 16, mode="per_row", bias=False)
  fp8_layer._init_tp_shard(spec_a)
  svdq_layer = SVDQW8A8ShardLinear(128, 128, rank=32, bias=False)
  svdq_layer._init_tp_shard(spec_svdq)

  bf16_layer = nn.Linear(32, 16, bias=True, dtype=torch.bfloat16)
  tp_pre = bf16_layer.register_forward_pre_hook(
    _make_dtensor_api_hook(
      functools.partial(RowwiseParallel._prepare_input_fn, (Shard(-1), ), (Shard(-1), ))))
  tp_post = bf16_layer.register_forward_hook(
    _make_dtensor_api_hook(
      functools.partial(RowwiseParallel._prepare_output_fn, (Replicate(), ), True)))
  ext_post = bf16_layer.register_forward_hook(lambda _m, _inp, out: out)
  orig_forward = bf16_layer.forward
  bf16_layer._parameters["weight"] = _FakeDTensor(  # type: ignore[assignment]
    torch.randn(16, 16, dtype=torch.bfloat16), mesh_a, (Shard(1), ))
  bf16_layer._parameters["bias"] = _FakeDTensor(  # type: ignore[assignment]
    torch.randn(16, dtype=torch.bfloat16), mesh_a, (Replicate(), ))

  def _bad_bf16(placements: tuple[object, ...],
                *,
                is_cuda: bool = True,
                out_args: tuple[object, object] | None = None,
                subclass: bool = False,
                inner_q: bool = False) -> nn.Linear:
    lin = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    raw = torch.randn(16, 16, dtype=torch.bfloat16)
    lin._parameters["weight"] = _FakeDTensor(  # type: ignore[assignment]
      raw.as_subclass(_SubTensor) if subclass else raw,
      mesh_a,
      placements,
      is_cuda=is_cuda)
    if inner_q:
      lin._is_inner_quantized = True
    if out_args is not None:
      lin.register_forward_hook(
        _make_dtensor_api_hook(
          functools.partial(RowwiseParallel._prepare_output_fn, out_args[0], out_args[1])))
    return lin

  ineligible = (
    _bad_bf16((Shard(1), ), is_cuda=False),
    _bad_bf16((Shard(1), Replicate())),
    _bad_bf16((Shard(1), ), out_args=((Shard(1), ), True)),
    _bad_bf16((Shard(1), ), out_args=((Replicate(), ), False)),
    _bad_bf16((Shard(0), )),
    _bad_bf16((Shard(1), ), out_args=((Replicate(), ), True), inner_q=True),
    _bad_bf16((Shard(1), ), out_args=((Replicate(), ), True), subclass=True),
  )
  monkeypatch.setattr(tp_overlap_mod, "DTensor", _FakeDTensor)

  with pytest.raises(ValueError, match="requires TP native FP8"):
    enable_tp_overlap([nn.Sequential(*ineligible)])

  model = nn.Sequential(fp8_layer, svdq_layer, bf16_layer, *ineligible)
  opened_specs: list[tuple[object, list[tuple[int, int, str]]]] = []
  closed = 0

  def _fake_open(group: object, specs: list[tuple[int, int, str]]) -> overlap_mod.Fp8OverlapSession:
    opened_specs.append((group, list(specs)))

    def _on_close(_ids: object) -> None:
      nonlocal closed
      closed += 1

    return overlap_mod.Fp8OverlapSession(
      SimpleNamespace(close=_on_close),  # type: ignore[arg-type]
      [],
      list(range(1,
                 len(specs) + 1)),
    )

  monkeypatch.setattr(tp_overlap_mod, "open_fp8_overlap_session", _fake_open)
  sessions = enable_tp_overlap([model])
  assert opened_specs == [(group_a, [
    (16, 16, "per_row", "all_reduce"),
    (128, 128, "svdq_w8a8", "all_reduce"),
    (16, 16, "bf16", "all_reduce"),
  ])]
  assert tp_pre.id not in bf16_layer._forward_pre_hooks and tp_post.id not in bf16_layer._forward_hooks
  assert ext_post.id in bf16_layer._forward_hooks
  assert "_cache_dit_bf16_weight" in dict(bf16_layer.named_buffers())
  assert "_cache_dit_bf16_weight" not in bf16_layer.state_dict()

  assert enable_tp_overlap([model]) == sessions
  assert len(opened_specs) == 1

  incremental_layer = QW8A8ShardLinear(16, 16, mode="per_row", bias=False)
  incremental_layer._init_tp_shard(spec_a)
  incremental = nn.Sequential(incremental_layer)
  combined = enable_tp_overlap([model, incremental])
  assert len(combined) == 2 and len(opened_specs) == 2
  assert opened_specs[-1] == (group_a, [(16, 16, "per_row", "all_reduce")])
  release_tp_overlap(incremental)
  assert closed == 1 and hasattr(model, "_cache_dit_tp_overlap_sessions")

  release_tp_overlap(model)
  assert closed == 2 and bf16_layer.forward == orig_forward and "forward" not in bf16_layer.__dict__
  assert tp_pre.id in bf16_layer._forward_pre_hooks and tp_post.id in bf16_layer._forward_hooks

  # Static tp_overlap_context binds all three layer types and restores cleanly.
  @contextmanager
  def _fake_plans(_g: object, reqs: list[object]):
    yield list(range(10, 10 + len(reqs)))

  monkeypatch.setattr(tp_overlap_mod, "fp8_overlap_plans", _fake_plans)
  with tp_overlap_context(model, row_sizes=[1, 97]):
    assert fp8_layer._overlap_plan == {1: 10, 97: 11}
    assert svdq_layer._overlap_plan == {128: 12}
    assert bf16_layer._cache_dit_bf16_plan == {1: 13, 97: 14}
  assert not fp8_layer.is_tp_overlap_active() and not hasattr(bf16_layer, "_cache_dit_bf16_plan")

  # enable_parallelism activates overlap; subsequent quantize() releases before mutating & rebinds.
  import cache_dit.quantization.fp8 as fp8_pkg

  monkeypatch.setattr(dist_dispatch, "_enable_parallelism",
                      lambda ts, c, _e: [setattr(t, "_parallelism_config", c) or t for t in ts])
  opened_specs.clear()
  closed = 0
  dist_dispatch.enable_parallelism(model, ParallelismConfig(tp_size=2, tp_overlap=True))
  assert len(opened_specs) == 1
  monkeypatch.setattr(
    fp8_pkg,
    "quantize_fp8",
    lambda mod, _cfg: (assert_released(mod, closed), mod)[1],
  )
  quant_dispatch.quantize(model, QuantizeConfig(backend="cache_dit", quant_type="float8_per_row"))
  assert len(opened_specs) == 2
  release_tp_overlap(model)

  # Quantizing one root rebuilds the shared session for every original owner.
  sibling_layer = QW8A8ShardLinear(16, 16, mode="per_row", bias=False)
  sibling_layer._init_tp_shard(spec_a)
  sibling = nn.Sequential(sibling_layer)
  opened_specs.clear()
  closed = 0
  enable_tp_overlap([model, sibling])
  quant_dispatch.quantize(model, QuantizeConfig(backend="cache_dit", quant_type="float8_per_row"))
  assert len(opened_specs) == 2 and len(opened_specs[-1][1]) == 4
  assert sibling_layer.is_tp_overlap_active()
  release_tp_overlap(model)
  assert not sibling_layer.is_tp_overlap_active()
  assert not hasattr(sibling, "_cache_dit_tp_overlap_sessions")

  # Failure on a second group rolls back and closes the first group's session.
  fp8_b = QW8A8ShardLinear(16, 16, mode="per_row", bias=False)
  fp8_b._init_tp_shard(spec_b)
  closed = 0
  monkeypatch.setattr(
    tp_overlap_mod,
    "open_fp8_overlap_session",
    lambda g, s: (_ for _ in ()).throw(RuntimeError("group_b failed"))
    if g is group_b else _fake_open(g, s),
  )
  with pytest.raises(RuntimeError, match="group_b failed"):
    enable_tp_overlap([nn.Sequential(fp8_layer, fp8_b)])
  assert closed == 1 and not fp8_layer.is_tp_overlap_active()


def assert_released(mod: nn.Module, closed_count: int) -> None:
  assert closed_count == 1 and not hasattr(mod, "_cache_dit_tp_overlap_sessions")


def test_native_tp_sp_overlap_layer_discovery_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
  """Native TensorParallelLinear discovery, no-rebind guard, per-tensor filter, B>1/0-row guards."""
  _grp = lambda name: type("_G", (), {"group_name": name})()
  group_a = _grp("tp_a")
  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  rt_a = TPGroupRuntime(group_a)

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
  fp8_pt_ar = _row(QW8A8Linear(16, 16, mode="per_tensor", bias=False))
  fp8_rs = _row(QW8A8Linear(16, 16, mode="per_row", bias=False), out_l="shard_seq")
  fp8_ag = _col(QW8A8Linear(16, 16, mode="per_row", bias=False))
  fp8_pt_rs = _row(QW8A8Linear(16, 16, mode="per_tensor", bias=False), out_l="shard_seq")
  fp8_pt_ag = _col(QW8A8Linear(16, 16, mode="per_tensor", bias=False))
  bf16_inner = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
  bf16_inner.weight.data = bf16_inner.weight.detach().t().contiguous().t()
  bf16_ar = _row(bf16_inner, bias=nn.Parameter(torch.zeros(16, dtype=torch.bfloat16)))
  ineligible = (
    fp8_pt_rs,
    fp8_pt_ag,
    _col(nn.Linear(16, 16, bias=False, dtype=torch.bfloat16), in_l="replicate"),
    nn.Linear(16, 16, bias=False, dtype=torch.bfloat16),
  )

  with patch.object(torch.Tensor, "is_cuda", property(lambda _self: True)):
    with pytest.raises(ValueError, match="requires TP native FP8"):
      enable_tp_overlap([nn.Sequential(*ineligible)])

    model = nn.Sequential(fp8_ar, fp8_pt_ar, fp8_rs, fp8_ag, bf16_ar, *ineligible)
    opened_specs: list[tuple[object, list[tuple[int, int, str, str]]]] = []
    closed = 0

    def _fake_open(group: object, specs: list[tuple[int, int, str, str]]):
      opened_specs.append((group, list(specs)))

      def _on_close(_ids: object) -> None:
        nonlocal closed
        closed += 1

      return overlap_mod.Fp8OverlapSession(SimpleNamespace(close=_on_close), [],
                                           list(range(1,
                                                      len(specs) + 1)))

    monkeypatch.setattr(tp_overlap_mod, "open_fp8_overlap_session", _fake_open)
    sessions = enable_tp_overlap([model])
    assert opened_specs == [(group_a, [
      (16, 16, "per_row", "all_reduce"),
      (16, 16, "per_tensor", "all_reduce"),
      (16, 16, "per_row", "reduce_scatter"),
      (16, 16, "per_row", "all_gather"),
      (16, 16, "bf16", "all_reduce"),
    ])]
    assert enable_tp_overlap([model]) == sessions and len(opened_specs) == 1
    assert bf16_ar.linear.weight.is_contiguous()
    with pytest.raises(RuntimeError, match="TP overlap is active"):
      bf16_ar.replace_local_linear(nn.Linear(16, 16, bias=False, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="Cannot quantize.*TP overlap is active"):
      quant_dispatch.quantize(model, QuantizeConfig(backend="cache_dit",
                                                    quant_type="float8_per_row"))
    # Dynamic overlap plans short-circuit 0-row inputs without touching CUDA overlap kernels.
    rt_a.set_active_geometry(1, 0)
    assert fp8_ag(torch.empty((1, 0, 16), dtype=torch.bfloat16)).shape == (1, 0, 16)
    assert bf16_ar(torch.empty((1, 0, 16), dtype=torch.bfloat16)).shape == (1, 0, 16)
    assert fp8_rs.forward_quant(
      torch.empty((0, 16), dtype=torch.float8_e4m3fn),
      torch.empty((0, ), dtype=torch.float32),
      (1, 0),
    ).shape == (1, 0, 16)
    rt_a.clear_active_geometry()
    release_tp_overlap(model)
    assert closed == 1 and not fp8_ar.is_overlap_active()

    # Releasing one owner cleanly detaches a compiled sibling sharing the session.
    sibling = nn.Sequential(_row(QW8A8Linear(16, 16, mode="per_row", bias=False)))
    compiled_sibling = torch.compile(sibling, backend="eager")
    shared_sessions = enable_tp_overlap([model, compiled_sibling])
    delattr(compiled_sibling, "_cache_dit_tp_overlap_sessions")
    sibling._cache_dit_tp_overlap_sessions = list(shared_sessions)
    release_tp_overlap(model)
    assert closed == 2 and not hasattr(sibling, "_cache_dit_tp_overlap_sessions")

    @contextmanager
    def _fake_plans(_g: object, reqs: list[object]):
      yield list(range(10, 10 + len(reqs)))

    monkeypatch.setattr(tp_overlap_mod, "fp8_overlap_plans", _fake_plans)
    with tp_overlap_context(model, row_sizes=[64, 128]):
      assert fp8_rs._active_overlap_plan(64, batch_size=1) == 14
      assert fp8_rs._active_overlap_plan(64, batch_size=2) is None
      assert fp8_ag._active_overlap_plan(64, batch_size=1) == 16
      assert fp8_ag._active_overlap_plan(64, batch_size=2) is None

    # Uneven BF16 colwise width (e.g. full_out=4865 -> 2433 on rank0, 2432 on rank1) must be
    # skipped on rank1 too so ranks never disagree on overlap layer count.
    uneven_r1 = ColumnParallelLinear(
      nn.Linear(16, 2432, bias=False, dtype=torch.bfloat16),
      rt_a,
      LinearShardSpec(mode="colwise", full_out_features=4865),
      ActivationLayout("shard_seq", "shard_last"),
    )
    assert tp_overlap_mod._entry_for_layer(uneven_r1, tp_overlap_mod._tp_layer_classes()) is None

    # TP4 skips 2D-SP reduce_scatter.
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4)
    assert tp_overlap_mod._entry_for_layer(
      _row(nn.Linear(16, 16, bias=False, dtype=torch.bfloat16),
           rt=TPGroupRuntime(_grp("tp4")),
           out_l="shard_seq"),
      tp_overlap_mod._tp_layer_classes(),
    ) is None


# -------------------------------------------------------------------------------------------------
# 2-GPU SM120 Tests (Bit-Exact Reduce, Unit/Scaled FP8, BF16, SVDQ W8A8, Compile, CUDA Graph)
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
  assert ops.overlap_fp8_plan.max_workspace_capacity_bytes(2) == 12 << 20
  assert ops.overlap_fp8_plan.max_workspace_capacity_bytes(4) == 8 << 20
  assert ops.overlap_fp8_plan.workspace_bytes(12 << 20, 2, False) == _HEADER_BYTES + 3 * (16 << 20)

  # Static RS/AG C++ guards reject same-product B*M batch_size and global_m mismatches.
  with fp8_overlap_plans(group, [
    ((64, 128, 128), "bf16", None, "reduce_scatter", 1),
    ((64, 128, 128), "bf16", None, "all_gather", 1),
  ]) as (st_rs, st_ag):
    x64 = torch.zeros((64, 128), dtype=torch.bfloat16, device=device)
    w128 = torch.zeros((128, 128), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="batch_size mismatch"):
      overlap_bf16_gemm_reducescatter(x64, w128, st_rs, 2, 16)
    with pytest.raises(RuntimeError, match="batch_size mismatch"):
      overlap_bf16_allgather_gemm(x64[:32], w128, st_ag, 32, 2)
    with pytest.raises(RuntimeError, match="global_m mismatch"):
      overlap_bf16_allgather_gemm(x64[:16], w128, st_ag, 32, 1)

  n_pad, k_pad = 1024, 1024
  q_row = lambda t, is_w=False: fp8_quantize_torch(t, mode="per_row", is_weight=is_w)
  session = overlap_mod.open_fp8_overlap_session(group, [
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

    # Protocol A (ReduceScatter): odd (+ unaligned + Graph replay + compile), >12 MiB, B=2.
    for batch_size, m in ((1, 4273), (1, 16560), (2, 4273)):
      local_m = (m + 1) // 2 if rank == 0 else m // 2
      torch.manual_seed(700 + rank + m + batch_size)
      x_bf16 = torch.randn(batch_size, m, k_pad, dtype=torch.bfloat16, device=device) * 0.25
      w_bf16 = torch.randn(n_pad, k_pad, dtype=torch.bfloat16, device=device) * 0.25
      ref_full = (x_bf16.reshape(-1, k_pad) @ w_bf16.t()).view(batch_size, m, n_pad)
      dist.all_reduce(ref_full, group=group)
      out_bf16 = overlap_bf16_gemm_reducescatter(x_bf16.reshape(-1, k_pad), w_bf16, p_rs_bf16,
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
          overlap_bf16_gemm_reducescatter(unaligned, w_bf16, p_rs_bf16, 1,
                                          local_m).view(torch.int16), out_bf16.view(torch.int16))
        eager_by_f = {
          f:
          overlap_bf16_gemm_reducescatter((x_bf16 * f).reshape(m, k_pad), w_bf16, p_rs_bf16, 1,
                                          local_m).clone()
          for f in (1.0, 1.25)
        }
        static_x, g_rs = x_bf16.reshape(m, k_pad).clone(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_rs):
          cap_rs = overlap_bf16_gemm_reducescatter(static_x, w_bf16, p_rs_bf16, 1, local_m)
        for f, want in eager_by_f.items():
          static_x.copy_(x_bf16.reshape(m, k_pad) * f)
          g_rs.replay()
          assert torch.equal(cap_rs.view(torch.int16), want.view(torch.int16))
        del g_rs
        x_flat = x_bf16.reshape(m, k_pad)
        for lm in (local_m, -1):
          for fn, call_args in (
            (lambda a, lm=lm: overlap_bf16_gemm_reducescatter(a, w_bf16, p_rs_bf16, 1, lm),
             (x_flat, )),
            (lambda a, pid, lm: overlap_bf16_gemm_reducescatter(a, w_bf16, pid, 1, lm),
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
        out = overlap_fp8_scaled_gemm_reducescatter(qx, qw, sx, sw, plan_id, batch_size, local_m)
        assert torch.equal(out.view(torch.int16),
                           _split_seq_chunk(ref_fp8, rank, 2).reshape(-1, n_pad).view(torch.int16))
        if m == 4273 and batch_size == 1 and mode == "per_row":
          for lm in (local_m, -1):
            for fn, call_args in (
              (lambda a, s, lm=lm: overlap_fp8_scaled_gemm_reducescatter(
                a, qw, s, sw, plan_id, 1, lm), (qx, sx)),
              (lambda a, s, pid, lm: overlap_fp8_scaled_gemm_reducescatter(
                a, qw, s, sw, pid, 1, lm), (qx, sx, plan_id, lm)),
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
      torch.testing.assert_close(overlap_bf16_allgather_gemm(x_local, w_bf16, p_ag_bf16, m,
                                                             batch_size),
                                 x_full.reshape(-1, k_pad) @ w_bf16.t(),
                                 rtol=2e-2,
                                 atol=6.5e-2)
      for mode, plan_id in (("per_row", p_ag_row), ("per_block", p_ag_blk)):
        qx_f, sx_f = fp8_quantize_torch(x_full.reshape(-1, k_pad), mode=mode, is_weight=False)
        qw, sw = fp8_quantize_torch(w_bf16, mode=mode, is_weight=True)
        qx_l, sx_l = fp8_quantize_torch(x_local, mode=mode, is_weight=False)
        out = overlap_fp8_allgather_gemm(qx_l, qw, sx_l, sw, plan_id, m, batch_size)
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
      h = overlap_fp8_allgather_gemm(qx_mix_loc, qw_ag, sx_mix_loc, sw_ag, p_ag_row, m_mix, 1)
      qx_h, sx_h = q_row(h)
      y_rs = overlap_fp8_scaled_gemm_reducescatter(qx_h, qw_rs, sx_h, sw_rs, p_rs_row, 1, local_mix)
      assert torch.equal(y_rs.view(torch.int16), ref_rs.view(torch.int16))
      assert torch.equal(
        overlap_fp8_allgather_gemm(qxs_loc, qw_wide, sxs_loc, sw_wide, p_ag_wide, m_super,
                                   1).view(torch.int16), ref_super.view(torch.int16))
      assert torch.equal(
        overlap_fp8_scaled_gemm_allreduce(qx_h, qw_ar, sx_h, sw_ar, p_ar_row).view(torch.int16),
        ref_ar.view(torch.int16))

    st_qxs, st_sxs, g_super = qxs_loc.clone(), sxs_loc.clone(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_super):
      cap_super = overlap_fp8_allgather_gemm(st_qxs, qw_wide, st_sxs, sw_wide, p_ag_wide, m_super,
                                             1)
    for _ in range(2):
      st_qxs.copy_(qxs_loc)
      st_sxs.copy_(sxs_loc)
      g_super.replay()
      assert torch.equal(cap_super.view(torch.int16), ref_super.view(torch.int16))
    del g_super

    torch.manual_seed(1270)
    x_stream = torch.randn(1, 16384, 4096, dtype=torch.bfloat16, device=device) * 0.25
    torch.testing.assert_close(overlap_bf16_allgather_gemm(
      _split_seq_chunk(x_stream, rank, 2).reshape(-1, 4096), w_wide, p_ag_stream, 16384, 1),
                               x_stream.reshape(-1, 4096) @ w_wide.t(),
                               rtol=2e-2,
                               atol=6.5e-2)

    # Multi-shape alternating CUDA Graph replay (257 <-> 4273) survives LRU eviction via pinning.
    ag_dyn, rs_dyn = overlap_mod._plans[p_ag_row], overlap_mod._plans[p_rs_row]
    captured = {}
    for m_key in (257, 4273):
      local_m = (m_key + 1) // 2 if rank == 0 else m_key // 2
      torch.manual_seed(1700 + m_key)
      qx_loc, sx_loc = q_row(
        _split_seq_chunk(
          torch.randn(1, m_key, k_pad, dtype=torch.bfloat16, device=device) * 0.25, rank,
          2).reshape(-1, k_pad))
      qh_r, sh_r = q_row(
        overlap_fp8_allgather_gemm(qx_loc, qw_ag, sx_loc, sw_ag, p_ag_row, m_key, 1))
      y_ref = overlap_fp8_scaled_gemm_reducescatter(qh_r, qw_rs, sh_r, sw_rs, p_rs_row, 1, local_m)
      st_qx, st_sx, graph = qx_loc.clone(), sx_loc.clone(), torch.cuda.CUDAGraph()
      with torch.cuda.graph(graph):
        qh_c, sh_c = q_row(
          overlap_fp8_allgather_gemm(st_qx, qw_ag, st_sx, sw_ag, p_ag_row, m_key, 1))
        y_cap = overlap_fp8_scaled_gemm_reducescatter(qh_c, qw_rs, sh_c, sw_rs, p_rs_row, 1,
                                                      local_m)
      captured[m_key] = (graph, st_qx, st_sx, qx_loc, sx_loc, y_cap, y_ref)

    assert {(257, 1), (4273, 1)}.issubset(ag_dyn._pinned_keys & rs_dyn._pinned_keys)
    ag_dyn._max_entries = rs_dyn._max_entries = 4
    for step in range(6):
      m_tmp = 64 + 2 * step
      qx_t = torch.zeros((m_tmp // 2, k_pad), dtype=torch.float8_e4m3fn, device=device)
      sx_t = torch.ones((m_tmp // 2, ), dtype=torch.float32, device=device)
      qh_t, sh_t = q_row(overlap_fp8_allgather_gemm(qx_t, qw_ag, sx_t, sw_ag, p_ag_row, m_tmp, 1))
      overlap_fp8_scaled_gemm_reducescatter(qh_t, qw_rs, sh_t, sw_rs, p_rs_row, 1, m_tmp // 2)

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

  # fp8_fused_mlp=True SwiGLU on 2D SP (AG + RS) + tp_overlap=True + M=1 edge + single Graph.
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
  from cache_dit.distributed.tp import collectives as tp_collectives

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
    orig_plan_for = overlap_mod._DynamicScaledPlan._plan_for
    restore = {
      "triton.cudagraphs": False,
      "coordinate_descent_tuning": False,
      "coordinate_descent_check_all_directions": False,
      **({
        "graph_partition": True
      } if has_gp else {}),
    }
    torch._dynamo.reset()
    for pid in sessions[0]._plan_ids:
      overlap_mod._plans[pid]._cache.clear()
      overlap_mod._plans[pid]._pinned_keys.clear()
    with inductor_config.patch(restore):
      opts = {
        "triton.cudagraphs": True,
        "deterministic": True,
        **({
          "graph_partition": False
        } if has_gp else {}),
      }
      compiled = torch.compile(_run_4blocks, fullgraph=True, options=opts)
      with patch.object(overlap_mod._DynamicScaledPlan,
                        "_plan_for",
                        autospec=True,
                        side_effect=orig_plan_for) as plan_spy:
        assert torch.equal(
          compiled(x_local * 1.0).clone().view(torch.int16), refs[1.0].view(torch.int16))
        assert plan_spy.call_count > 0
        assert torch.equal(
          compiled(x_local * 1.25).clone().view(torch.int16), refs[1.25].view(torch.int16))
        assert any(overlap_mod._plans[pid]._pinned_keys for pid in sessions[0]._plan_ids)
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

  # Non-aligned hidden widths (K=4865 on PRO 5000, K=9217 crossing 0.55 on PRO 6000) produce
  # unequal per-rank padded K (2560 vs 2432; 4736 vs 4608) and must remain bit-exact in RS overlap.
  for full_k, qtype, test_ms in (
    (4865, "float8_per_block", (4096, 4097)),
    (4865, "float8_per_row", (4096, )),
    (4865, None, (4096, )),
    (9217, "float8_per_block", (4096, )),
  ):
    torch.manual_seed(1900 + full_k)
    mlp = nn.Module()
    mlp.up = nn.Linear(2048, full_k, bias=False, dtype=torch.bfloat16, device=device)
    mlp.down = nn.Linear(full_k, 2048, bias=True, dtype=torch.bfloat16, device=device)
    apply_tensor_parallel_plan(
      mlp,
      TPPlan(
        TPWeightPlan(linear_specs={
          "up": LinearShardSpec("colwise"),
          "down": LinearShardSpec("rowwise"),
        }),
        sequence_layout="token_sharded",
        activation_layouts={
          "up": ActivationLayout("shard_seq", "shard_last"),
          "down": ActivationLayout("shard_last", "shard_seq"),
        },
      ),
      group,
      device=device,
      runtime=rt,
    )
    if qtype is not None:
      cache_dit.quantize(
        mlp, QuantizeConfig(backend="cache_dit", quant_type=qtype, regional_quantize=False))
      k_local_pad = mlp.down.linear.quantized_in_features
    else:
      k_local_pad = mlp.down.linear.in_features
    peer_ks = [0, 0]
    dist.all_gather_object(peer_ks, k_local_pad, group=group)
    assert peer_ks[0] > peer_ks[1]

    sync_inputs_and_refs = []
    for m_val in test_ms:
      torch.manual_seed(2000 + full_k + m_val)
      x_in = _split_seq_chunk(
        torch.randn(1, m_val, 2048, dtype=torch.bfloat16, device=device) * 0.125, rank, 2)
      rt.set_active_geometry(1, m_val)
      sync_inputs_and_refs.append((m_val, x_in, mlp.down(mlp.up(x_in))))

    sessions_unaligned = enable_tp_overlap([mlp])
    try:
      for m_val, x_in, out_sync in sync_inputs_and_refs:
        rt.set_active_geometry(1, m_val)
        with (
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
          out_ovl = mlp.down(mlp.up(x_in))
          s_rs.assert_not_called()
          # BF16 up (2433 vs 2432) skips AG overlap while down still uses RS overlap.
          if qtype is not None:
            s_ag.assert_not_called()
            s_fp8.assert_not_called()
        if qtype is not None:
          assert torch.equal(out_ovl.view(torch.int16), out_sync.view(torch.int16))
        else:
          torch.testing.assert_close(out_ovl, out_sync, rtol=2e-2, atol=6.5e-2)
    finally:
      release_tp_overlap(mlp)
      assert len(sessions_unaligned) == 1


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
    workspace = ops.overlap_pcie_workspace(slabs, rank)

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

    # C++ boundary guard: output aliasing an IPC slab must fail loudly on all Plan::run* paths.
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
        fn(ops.overlap_fp8_plan(workspace, 256, 128, 128, [128, 128], mode_id))

    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    del alias_out, workspace, slabs, handle
    dist.barrier(group=group)
    del slab

    # 2. Low-level fp8_overlap_plans across unit E4M3, scaled FP8, BF16 (compile + graph),
    #    and SVDQ W8A8 (rank in {0, 32, 64, 128}, compile + graph + early padding break + unaligned guard).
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
    with fp8_overlap_plans(group, requests) as (e4m3_p, sc_p, sc_dup, bf16_p, svdq_p):
      assert sc_p == sc_dup and e4m3_p != sc_p
      x_fp8 = torch.full((33, 128), rank + 1.0, device=device).to(torch.float8_e4m3fn)
      w_fp8 = torch.eye(128, device=device).to(torch.float8_e4m3fn)
      sx = torch.tensor([rank + 1.0], device=device)
      sw = torch.ones_like(sx)
      u_out = overlap_fp8_gemm_allreduce(x_fp8, w_fp8, e4m3_p)
      s_out = overlap_fp8_scaled_gemm_allreduce(x_fp8, w_fp8, sx, sw, sc_dup)
      assert torch.equal(u_out.view(torch.uint8), torch.full_like(u_out, 3.0).view(torch.uint8))
      assert torch.equal(s_out, torch.full_like(s_out, 5.0))

      # BF16 eager, fullgraph compile, and CUDA Graph replay.
      assert torch.equal(
        overlap_bf16_gemm_allreduce(x_bf16, w_bf16, bf16_p).view(torch.int16),
        ref_bf16.view(torch.int16))
      unaligned_storage = torch.empty(m_bf16 * k_local + 1, dtype=torch.bfloat16, device=device)
      unaligned_x = unaligned_storage[1:].view(m_bf16, k_local)
      unaligned_x.copy_(x_bf16)
      assert unaligned_x.data_ptr() % 16 != 0
      assert torch.equal(
        overlap_bf16_gemm_allreduce(unaligned_x, w_bf16, bf16_p).view(torch.int16),
        ref_bf16.view(torch.int16))
      compiled_bf16 = torch.compile(lambda inp: overlap_bf16_gemm_allreduce(inp, w_bf16, bf16_p),
                                    fullgraph=True)
      assert torch.equal(compiled_bf16(x_bf16).view(torch.int16), ref_bf16.view(torch.int16))
      assert torch.equal(compiled_bf16(unaligned_x).view(torch.int16), ref_bf16.view(torch.int16))
      static_x = x_bf16.clone()
      g_bf16 = torch.cuda.CUDAGraph()
      with torch.cuda.graph(g_bf16):
        cap_bf16 = overlap_bf16_gemm_allreduce(static_x, w_bf16, bf16_p)
      for scale, exp in ((2.0, ref_bf16_2x), (1.0, ref_bf16)):
        static_x.copy_(x_bf16 * scale)
        g_bf16.replay()
        assert torch.equal(cap_bf16.view(torch.int16), exp.view(torch.int16))
      del g_bf16

      # Switching from CE to FlashInfer must not consume nonzero payloads left by CE.
      dist.barrier(group=group)
      reused_u_out = overlap_fp8_gemm_allreduce(x_fp8, w_fp8, e4m3_p)
      assert torch.equal(reused_u_out.view(torch.uint8),
                         torch.full_like(u_out, 3.0).view(torch.uint8))

      # SVDQ W8A8 across ranks {0, 32, 64, 128} + compile + CUDA Graph + early break + unaligned guard.
      for lora_rank in (0, 32, 64, 128):
        la = (torch.randn(m_pad, lora_rank, dtype=torch.bfloat16, device=device) *
              0.1 if lora_rank else None)
        lu = (torch.randn(n_svdq, lora_rank, dtype=torch.bfloat16, device=device) *
              0.1 if lora_rank else None)
        ref_s = svdq_gemm_w8a8(act, wgt, ascales, wscales, lora_act_in=la, lora_up=lu)
        dist.all_reduce(ref_s[:logical_m], group=group)
        out_s = overlap_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, la, lu, svdq_p,
                                                 logical_m)
        assert torch.equal(out_s[:logical_m].view(torch.int16), ref_s[:logical_m].view(torch.int16))
        if lora_rank == 128:
          out_short = overlap_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, la, lu, svdq_p,
                                                       97)
          assert torch.equal(out_short[:97].view(torch.int16), ref_s[:97].view(torch.int16))
          comp_s = torch.compile(
            lambda x: overlap_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, x, lu, svdq_p,
                                                       logical_m),
            fullgraph=True,
          )
          assert torch.equal(
            comp_s(la)[:logical_m].view(torch.int16), ref_s[:logical_m].view(torch.int16))
          static_la = la.clone()
          g_svdq = torch.cuda.CUDAGraph()
          with torch.cuda.graph(g_svdq):
            cap_s = overlap_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, static_la, lu,
                                                     svdq_p, logical_m)
          g_svdq.replay()
          assert torch.equal(cap_s[:logical_m].view(torch.int16),
                             ref_s[:logical_m].view(torch.int16))
          del g_svdq

      unaligned_la = torch.empty(m_pad * 32 + 1, dtype=torch.bfloat16,
                                 device=device)[1:].view(m_pad, 32)
      with pytest.raises(RuntimeError, match="Invalid SVDQ W8A8 LoRA tensors"):
        overlap_svdq_w8a8_gemm_allreduce(
          act, wgt, ascales, wscales, unaligned_la,
          torch.zeros(n_svdq, 32, dtype=torch.bfloat16, device=device), svdq_p, logical_m)

    # Expired plan IDs fail loudly across all 4 custom ops.
    with pytest.raises(ValueError, match="Unknown or expired FP8 overlap plan id"):
      overlap_fp8_gemm_allreduce(x_fp8, w_fp8, e4m3_p)
    with pytest.raises(ValueError, match="Unknown or expired BF16 overlap plan id"):
      overlap_bf16_gemm_allreduce(x_bf16, w_bf16, bf16_p)
    with pytest.raises(ValueError, match="Unknown or expired SVDQ W8A8 overlap plan id"):
      overlap_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, None, None, svdq_p, logical_m)

    # 3. Dynamic mixed-layer session: online native FP8 (with fp8_fused_mlp rejection),
    #    BF16 RowwiseParallel (bias=False/True + user hook), and SVDQ W8A8 on one TP2 group.
    mesh = init_device_mesh("cuda", (2, ))
    torch.manual_seed(303)
    mixed = nn.Sequential(
      nn.Linear(257, 17, bias=True, dtype=torch.bfloat16, device=device),
      nn.Linear(256, 24, bias=False, dtype=torch.bfloat16, device=device),
      nn.Linear(256, 24, bias=True, dtype=torch.bfloat16, device=device),
      nn.Linear(256, 128, bias=True, dtype=torch.bfloat16, device=device),
    )
    parallelize_module(mixed, mesh, {str(i): RowwiseParallel() for i in range(4)})
    mixed._is_parallelized = True
    orig_fp8 = mixed[0]
    with pytest.raises(ValueError, match="fp8_fused_mlp=True is not supported with TP"):
      cache_dit.quantize(
        mixed,
        QuantizeConfig(
          backend="cache_dit",
          quant_type="float8_per_row",
          regional_quantize=False,
          exclude_layers=["1", "2", "3"],
          fp8_fused_mlp=True,
        ),
      )
    assert mixed[0] is orig_fp8 and not getattr(mixed, "_is_quantized", False)

    # Quantize layer 0 with online native FP8 and layer 3 with SVDQ W8A8; layers 1-2 stay BF16.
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
    assert isinstance(mixed[0], QW8A8ShardLinear) and isinstance(mixed[3], SVDQW8A8ShardLinear)

    hook_hits = 0

    def _count_hook(_m: object, _i: object, out: torch.Tensor) -> torch.Tensor:
      nonlocal hook_hits
      hook_hits += 1
      return out

    mixed[1].register_forward_hook(_count_hook)

    torch.manual_seed(404)
    x_257 = torch.randn(1, 97, 257, dtype=torch.bfloat16, device=device) * 0.25
    x_256_local = torch.randn(1, 97, 256, dtype=torch.bfloat16, device=device).chunk(
      2, dim=-1)[rank].contiguous() * 0.25
    with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce_spy:
      ref_fp8 = mixed[0](x_257)
    reduce_spy.assert_called_once()
    assert reduce_spy.call_args.args[0].shape == (97, mixed[0].quantized_out_features)
    assert reduce_spy.call_args.args[0].dtype == torch.bfloat16
    ref_fp8_1row = mixed[0](x_257[:, :1])
    ref_fp8_gelu = mixed[0](x_257, activation="gelu")
    assert torch.equal(ref_fp8_gelu, torch.nn.functional.gelu(ref_fp8, approximate="none"))
    ref_bf16_nb = mixed[1](x_256_local)
    ref_bf16_post = x_256_local.reshape(-1, 128) @ mixed[2].weight.to_local().contiguous().t()
    dist.all_reduce(ref_bf16_post, group=group)
    ref_bf16_post = ref_bf16_post.view(1, 97, 24) + mixed[2].bias.to_local()
    ref_svdq = mixed[3](x_256_local)

    with tp_overlap_context(mixed, row_sizes=[97]):
      with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce_spy:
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
    assert not mixed[0].is_tp_overlap_active() and not hasattr(mixed,
                                                               "_cache_dit_tp_overlap_sessions")
    assert torch.equal(mixed[1](x_256_local).view(torch.int16), ref_bf16_nb.view(torch.int16))

    # 4. Native TP2 ReduceScatter, 0-SM CE-DMA AllGather, mixed session, and FP8 fused MLP.
    _check_tp2_b2_rs_ag_and_fused_mlp(rank, device, group)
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
    # 1. TP4 rank-order bit-exact reduce_ across edge zero patterns and full 4 MiB chunks.
    slab = symm.empty(_HEADER_BYTES + 16 * _FOUR_MIB, dtype=torch.uint8, device=device)
    slab.zero_()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    handle = symm.rendezvous(slab, group)
    slabs = [slab if i == rank else handle.get_buffer(i, slab.shape, slab.dtype) for i in range(4)]
    workspace = ops.overlap_pcie_workspace(slabs, rank)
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

    # 2. TP4 BF16 + SVDQ W8A8 bit-exact rank-order overlap.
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
    with fp8_overlap_plans(group, [((m_bf16, n_bf16, k_local), "bf16", (16, 32, 49)),
                                   ((m_pad, n_svdq, k_svdq), "svdq_w8a8", (128, 128))]) as (
                                     bf16_p,
                                     svdq_p,
                                   ):
      assert torch.equal(
        overlap_bf16_gemm_allreduce(x_bf16, w_bf16, bf16_p).view(torch.int16),
        ref_bf16.view(torch.int16))
      out_s = overlap_svdq_w8a8_gemm_allreduce(act, wgt, ascales, wscales, la, lu, svdq_p,
                                               logical_m)
      assert torch.equal(out_s[:logical_m].view(torch.int16), ref_svdq.view(torch.int16))

    # 3. TP4 native FP8 checkpoints across all 3 modes (unequal local Kpad, eager/compile/graph/multi-chunk).
    config = ParallelismConfig(tp_size=4)
    for mode in _MODES:
      model = cache_dit.load(nn.Sequential(nn.Linear(515, 17, dtype=torch.bfloat16, device=device)),
                             str(path / mode))
      model = _RowwiseSeqPlanner().apply(model, config)
      layer = model[0]
      torch.manual_seed(60)
      full = torch.randn(1, 97, 515, dtype=torch.bfloat16, device=device) * 0.5
      local = full.chunk(4, dim=-1)[rank]

      def _rank_ref(inp: torch.Tensor) -> torch.Tensor:
        qx, sx = layer.quantize_input(inp.chunk(4, dim=-1)[rank])
        reduced = _rank_order_bf16_sum(
          fp8_gemm(qx, layer.qweight, sx, layer.wscales, mode=layer.mode), group)
        return reduced[:, :layer.out_features].view(
          *inp.shape[:-1], layer.out_features) + layer.bias[:layer.out_features]

      ref, ref_2x = _rank_ref(full), _rank_ref(full * 2)
      multi_chunk_m = (_FOUR_MIB // (2 * layer.quantized_out_features)) + 33
      with tp_overlap_context(model, group, [1, 97, multi_chunk_m]):
        for inp in (full, local):
          assert torch.equal(model(inp).view(torch.int16), ref.view(torch.int16))
        compiled = torch.compile(model, fullgraph=True)
        assert torch.equal(compiled(full).view(torch.int16), ref.view(torch.int16))
        static = full.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
          captured = model(static)
        for factor, exp in ((2.0, ref_2x), (1.0, ref)):
          static.copy_(full * factor)
          graph.replay()
          assert torch.equal(captured.view(torch.int16), exp.view(torch.int16))
        del graph
        big = model(torch.randn(1, multi_chunk_m, 515, dtype=torch.bfloat16, device=device) * 0.25)
        assert big.shape == (1, multi_chunk_m, 17) and torch.isfinite(big).all()

    # 4. TP4 native RowParallelLinear FP8 AR overlap parity.
    nat_model = cache_dit.load(
      nn.Sequential(nn.Linear(515, 17, dtype=torch.bfloat16, device=device)),
      str(path / "per_row"))
    nat_model = _RowwiseSeqPlanner().apply(nat_model, ParallelismConfig(tp_size=4,
                                                                        tp_backend="native"))
    nat_tp = nat_model[0]
    torch.manual_seed(60)
    nat_local = (torch.randn(1, 97, 515, dtype=torch.bfloat16, device=device) * 0.5).chunk(
      4, dim=-1)[rank].contiguous()
    qx, sx = nat_tp.linear.quantize_input(nat_local)
    nat_ref = _rank_order_bf16_sum(
      fp8_gemm(qx, nat_tp.linear.qweight, sx, nat_tp.linear.wscales, mode="per_row"), group)
    nat_ref = nat_ref[:, :17].view(1, 97, 17) + nat_tp.bias
    with tp_overlap_context(nat_model, group, [97]):
      assert torch.equal(nat_model(nat_local).view(torch.int16), nat_ref.view(torch.int16))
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
    config = ParallelismConfig(ulysses_size=2, tp_size=2)
    model = cache_dit.load(nn.Sequential(nn.Linear(257, 17, dtype=torch.bfloat16, device=device)),
                           str(path / "per_row"))
    model = _RowwiseSeqPlanner().apply(model, config)
    layer = model[0]
    assert layer._cache_dit_tp_spec.group.size() == 2

    fit_m = 64
    large_m = (_FOUR_MIB // (2 * layer.quantized_out_features)) + 1
    with tp_overlap_context(model, row_sizes=[fit_m, large_m]):
      x_fit = torch.randn(1, fit_m, 257, dtype=torch.bfloat16, device=device) * 0.5
      assert model(x_fit).shape == (1, fit_m, 17)
      # Unprepared row count falls back to whole-GEMM + NCCL all_reduce.
      x_unprepared = torch.randn(1, 5, 257, dtype=torch.bfloat16, device=device) * 0.5
      with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as nccl:
        assert model(x_unprepared).shape == (1, 5, 17)
        nccl.assert_called_once()
      # Multi-chunk (> 4 MiB) message works across TP2 subgroup.
      x_big = torch.randn(1, large_m, 257, dtype=torch.bfloat16, device=device) * 0.25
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
