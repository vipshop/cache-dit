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
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.distributed import _symmetric_memory as symm
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import ParallelStyle, RowwiseParallel, parallelize_module

import cache_dit
from cache_dit.distributed import dispatch as dist_dispatch
from cache_dit.distributed import tp_overlap as tp_overlap_mod
from cache_dit.distributed.config import ParallelismConfig
from cache_dit.distributed.tp_overlap import (
  enable_tp_overlap,
  release_tp_overlap,
  tp_overlap_context,
)
from cache_dit.distributed.transformers.register import TensorParallelismPlanner
from cache_dit.kernels import (
  cuda_ext_is_available,
  fp8_overlap_plans,
  overlap_bf16_gemm_allreduce,
  overlap_fp8_gemm_allreduce,
  overlap_fp8_scaled_gemm_allreduce,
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


class _FakeSlab:

  def __init__(self, tag: str = "slab") -> None:
    self.tag, self.shape, self.dtype, self.device = tag, (64, ), torch.uint8, torch.device("cpu")

  def zero_(self) -> None:
    pass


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
                                                 obj.env_error) if isinstance(
                                                   obj, overlap_mod._PeerState) else None)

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
  monkeypatch.setattr(overlap_mod.symm, "empty", on_empty or (lambda *_a, **_kw: _FakeSlab("loc")))
  default_handle = SimpleNamespace(get_buffer=lambda p, _s, _d: _FakeSlab(f"peer-{p}"))
  monkeypatch.setattr(overlap_mod.symm, "rendezvous", on_rendezvous
                      or (lambda _l, _g: default_handle))
  return SimpleNamespace(size=lambda: size, rank=lambda: 0)


def _make_dtensor_api_hook(fn: functools.partial) -> object:

  def _hook(*_args: object) -> object:
    return fn

  _hook.__module__ = "torch.distributed.tensor._api"
  return _hook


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

    x = torch.empty((32, 17), dtype=torch.bfloat16, device="cuda")
    w_bf16 = torch.empty((16, 17), dtype=torch.bfloat16, device="cuda")
    bf16_out = overlap_bf16_gemm_allreduce(x, w_bf16, 3)
    assert isinstance(bf16_out, FakeTensor) and bf16_out.shape == (32, 16)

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
        lambda: overlap_bf16_gemm_allreduce(
          x, torch.empty((12, 17), dtype=torch.bfloat16, device="cuda"), 3),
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

  # Mode alignment guards and ordered cleanup on C++ plan build failure / session close.
  class _Ws:

    def __init__(self, slabs: list[_FakeSlab], rank: int) -> None:
      self.slabs = slabs

  class _Handle:

    def get_buffer(self, peer: int, _s: object, _d: object) -> _FakeSlab:
      return _FakeSlab(f"peer-{peer}")

  class _Plan:
    fail_on: int = 0
    calls: int = 0

    @staticmethod
    def workspace_bytes(_whole: int, _size: int) -> int:
      return 4096

    def __init__(self, ws: object, m: int, n: int, k: int, rows: tuple[int, ...],
                 mode_id: int) -> None:
      self.ws, self.m, self.rows = ws, m, rows
      _Plan.calls += 1
      if _Plan.fail_on and _Plan.calls == _Plan.fail_on:
        raise RuntimeError("simulated plan failure")

    def run_scaled(self, *_a: object) -> None:
      pass

  events: list[str] = []
  ws_ref: list[weakref.ref[object]] = []
  h_ref: list[weakref.ref[object]] = []
  fake_ops = SimpleNamespace(
    overlap_pcie_workspace=lambda s, r: (ws := _Ws(s, r), ws_ref.append(weakref.ref(ws)))[0],
    overlap_fp8_plan=_Plan,
  )
  group = _patch_fake_overlap_env(
    monkeypatch,
    capability=(8, 9),
    ops=fake_ops,
    on_sync=lambda _d: events.append("sync"),
    on_barrier=lambda **_kw: events.append(
      f"barrier:ws={ws_ref[-1]() is not None}:h={h_ref[-1]() is not None}"),
    on_rendezvous=lambda _l, _g: (h := _Handle(), h_ref.append(weakref.ref(h)))[0],
  )
  with pytest.raises(RuntimeError, match="SM120 required"):
    overlap_mod.open_fp8_overlap_session(group, [(128, 128, "per_row")])

  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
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
  plans_before = len(overlap_mod._plans)
  with pytest.raises(RuntimeError, match="simulated plan failure"):
    with fp8_overlap_plans(group, [((32, 16, 16), "per_row", None),
                                   ((64, 16, 16), "per_row", None)]):  # type: ignore[arg-type]
      pass
  assert len(overlap_mod._plans) == plans_before and events == ["barrier:ws=False:h=False"]

  # Dynamic session dedup, LRU eviction, and idempotent ordered teardown.
  _Plan.calls, _Plan.fail_on = 0, 0
  events.clear()
  session = overlap_mod.open_fp8_overlap_session(group, [(128, 128, "per_row"),
                                                         (128, 128, "per_row")])
  assert len(overlap_mod._plans) == plans_before + 1 and session.bindings[0] == session.bindings[1]
  dyn = overlap_mod._DynamicScaledPlan(_Plan, object(), 128, 144, "per_row", max_entries=2)
  for m in (16, 64, 16, 96):
    dyn.run_scaled(SimpleNamespace(size=lambda _d, m=m: m), None, None, None, None)
  assert list(dyn._cache.keys()) == [16, 96]
  dyn.clear()
  assert dyn._cache == {} and dyn._workspace is None

  detached: list[int] = []
  session.add_detach(lambda: detached.append(1))
  tf = SimpleNamespace(_cache_dit_tp_overlap_sessions=[session])
  release_tp_overlap(SimpleNamespace(transformer=tf))
  release_tp_overlap(SimpleNamespace(transformer=tf))
  assert detached == [1] and not hasattr(tf, "_cache_dit_tp_overlap_sessions")
  assert len(overlap_mod._plans) == plans_before
  assert events == ["sync", "barrier:ws=True:h=True", "barrier:ws=False:h=False"]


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

  with pytest.raises(ValueError, match="requires TP rowwise native FP8"):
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
  assert opened_specs == [(group_a, [(16, 16, "per_row"), (128, 128, "svdq_w8a8"),
                                     (16, 16, "bf16")])]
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
  assert opened_specs[-1] == (group_a, [(16, 16, "per_row")])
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


# -------------------------------------------------------------------------------------------------
# 2-GPU SM120 Tests (Bit-Exact Reduce, Unit/Scaled FP8, BF16, SVDQ W8A8, Compile, CUDA Graph)
# -------------------------------------------------------------------------------------------------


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
