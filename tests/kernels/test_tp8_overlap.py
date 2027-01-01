"""CPU contracts and 8-GPU SM120 integration tests for TP8 gc_tp AllReduce overlap."""

from __future__ import annotations

import faulthandler
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.distributed import _symmetric_memory as symm
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import RowwiseParallel

from cache_dit.distributed.config import ParallelismConfig
from cache_dit.distributed.tensor_parallel import parallelize_module
from cache_dit.distributed.tp_overlap import enable_tp_overlap, release_tp_overlap
from cache_dit.kernels import (
  cuda_ext_is_available,
  fp4_gemm,
  fp4_quantize,
  fp8_gemm,
  fp8_quantize,
  gc_tp_bf16_gemm_allreduce,
  gc_tp_fp8_scaled_gemm_allreduce,
  gc_tp_nvfp4_gemm_allreduce,
  gc_tp_plans,
)
from cache_dit.kernels import gc_tp as gc_tp_mod
from cache_dit.kernels.cuda_ext import _get_required_ops_module
from cache_dit.quantization import dispatch as quant_dispatch
from cache_dit.quantization.config import QuantizeConfig


def _tp8_sm120_ready() -> bool:
  if not cuda_ext_is_available() or torch.cuda.device_count() < 8:
    return False
  ops = _get_required_ops_module()
  if not hasattr(ops, "gc_tp_fp8_plan") or not hasattr(ops.gc_tp_fp8_plan, "memop_available"):
    return False
  if not ops.gc_tp_fp8_plan.memop_available():
    return False
  if any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(8)):
    return False
  return all(torch.cuda.can_device_access_peer(i, j) for i in range(8) for j in range(8) if i != j)


# CPU unit tests.


def test_tp8_config_and_spec_gates() -> None:
  cfg = ParallelismConfig(tp_size=8, tp_overlap=True)
  assert cfg.tp_overlap and cfg.strify() == "TP8_TPOV"
  with pytest.raises(ValueError, match="requires tp_size=2"):
    ParallelismConfig(tp_size=8, tp_overlap=True, tp_sequence_parallel=True)
  with pytest.raises(ValueError, match="tp_size in"):
    ParallelismConfig(tp_size=16, tp_overlap=True)

  for mode, n_pad, k_pad in (
    ("bf16", 3072, 384),
    ("per_row", 3072, 384),
    ("per_tensor", 3072, 384),
    ("per_block", 3072, 512),
    ("nvfp4", 3072, 512),
  ):
    assert gc_tp_mod._validate_gc_tp_spec(n_pad, k_pad, mode, "all_reduce", 8,
                                          allow_unit=False) is None
  for bad_mode in ("svdq_w8a8", None):
    assert gc_tp_mod._validate_gc_tp_spec(3072, 512, bad_mode, "all_reduce", 8,
                                          allow_unit=False) is not None
  for collective in ("reduce_scatter", "all_gather"):
    assert gc_tp_mod._validate_gc_tp_spec(3072, 512, "nvfp4", collective, 8,
                                          allow_unit=False) is not None
    assert gc_tp_mod._validate_gc_tp_spec(3072, 512, "nvfp4", collective, 2,
                                          allow_unit=False) is not None
  assert gc_tp_mod._validate_gc_tp_spec(3072, 512, "nvfp4", "all_reduce", 2,
                                        allow_unit=False) is None
  assert gc_tp_mod._validate_gc_tp_spec(3072, 512, "nvfp4", "all_reduce", 4,
                                        allow_unit=False) is None
  for collective in ("reduce_scatter", "all_gather"):
    assert gc_tp_mod._validate_gc_tp_spec(3072, 512, "nvfp4", collective, 4,
                                          allow_unit=False) is not None
  assert gc_tp_mod._validate_gc_tp_spec(3072, 384, "nvfp4", "all_reduce", 8,
                                        allow_unit=False) is not None
  assert gc_tp_mod._validate_gc_tp_spec(3100, 512, "nvfp4", "all_reduce", 8,
                                        allow_unit=False) is not None
  assert gc_tp_mod._max_workspace_capacity_bytes(8) == 8 << 20
  if cuda_ext_is_available():
    native_plan = _get_required_ops_module().gc_tp_fp8_plan
    assert native_plan.max_workspace_capacity_bytes(8) == 8 << 20
    assert hasattr(native_plan, "memop_available")
    assert hasattr(native_plan, "tp8_slot_bytes")
    assert gc_tp_mod._tp8_slot_bytes(8 << 20, native_plan) == native_plan.tp8_slot_bytes(8 << 20)


def test_tp8_row_schedule_fits_slots() -> None:
  fake_plan = SimpleNamespace(tp8_slot_bytes=lambda cap: ((16 * cap) // 27) & ~15)
  cap = 8 << 20
  slot_bytes = gc_tp_mod._tp8_slot_bytes(cap, fake_plan)
  assert slot_bytes == gc_tp_mod._tp8_slot_bytes(cap)
  for mode, n_pad in (("bf16", 3072), ("per_row", 3072), ("per_block", 12288), ("nvfp4", 3072),
                      ("nvfp4", 5376)):
    for m in (16, 64, 127, 128, 129, 200, 215, 511, 512, 513, 4000, 4096, 8191, 9217, 10240, 16384):
      rows = gc_tp_mod._select_row_counts(mode,
                                          m,
                                          n_pad,
                                          None,
                                          k_pad=384,
                                          tp_size=8,
                                          capacity_bytes=cap,
                                          native_plan=fake_plan)
      assert sum(rows) == m and all(r > 0 for r in rows)
      assert all(r % 128 == 0 for r in rows[:-1])
      assert all(r * n_pad * 2 <= slot_bytes for r in rows)
      rows_alt = gc_tp_mod._select_row_counts(mode,
                                              m,
                                              n_pad,
                                              None,
                                              k_pad=1536,
                                              tp_size=8,
                                              capacity_bytes=cap,
                                              native_plan=fake_plan)
      assert rows == rows_alt


def test_tp8_nvfp4_fake_and_bad_inputs() -> None:
  with FakeTensorMode():
    qx = torch.empty((33, 256), dtype=torch.float4_e2m1fn_x2, device="cuda")
    qw = torch.empty((128, 256), dtype=torch.float4_e2m1fn_x2, device="cuda")
    sx = torch.empty(((33 + 127) // 128) * (512 // 64) * 512,
                     dtype=torch.float8_e4m3fn,
                     device="cuda")
    sw = torch.empty((128 // 128) * (512 // 64) * 512, dtype=torch.float8_e4m3fn, device="cuda")
    gx = torch.empty((33, ), dtype=torch.float32, device="cuda")
    gw = torch.empty((128, ), dtype=torch.float32, device="cuda")
    out = gc_tp_nvfp4_gemm_allreduce(qx, qw, sx, sw, gx, gw, 1)
    assert isinstance(out, FakeTensor) and out.shape == (33, 128) and out.dtype == torch.bfloat16

    for bad_call in (
        lambda: gc_tp_nvfp4_gemm_allreduce(qx.to(torch.bfloat16), qw, sx, sw, gx, gw, 1),
        lambda: gc_tp_nvfp4_gemm_allreduce(
          qx, torch.empty(
            (64, 256), dtype=torch.float4_e2m1fn_x2, device="cuda"), sx, sw, gx, gw, 1),
        lambda: gc_tp_nvfp4_gemm_allreduce(qx, qw, sx[:16], sw, gx, gw, 1),
        lambda: gc_tp_nvfp4_gemm_allreduce(qx, qw, sx, sw, gx[:31], gw, 1),
        lambda: gc_tp_nvfp4_gemm_allreduce(qx, qw, sx, sw, gx.view(1, -1), gw, 1),
        lambda: gc_tp_nvfp4_gemm_allreduce(qx, qw, sx, sw, gx, gw.view(1, -1), 1),
    ):
      with pytest.raises(RuntimeError):
        bad_call()


def _patch_fake_tp8_session(monkeypatch: pytest.MonkeyPatch, memop_ok: bool) -> object:
  size = 8
  uuids = tuple(f"u-{i}" for i in range(size))
  state: dict[str, object] = {"memop_ok": memop_ok, "ws_args": [], "plans": []}

  class _Plan:

    def __init__(self, *_args: object) -> None:
      # AllReduce _native_plan_args is (workspace, m, n, k, rows, mode_id).
      state["plans"].append(_args[1:])

    @staticmethod
    def max_workspace_capacity_bytes(tp_size: int) -> int:
      return {2: 12 << 20, 4: 8 << 20, 8: 8 << 20}.get(tp_size, 4 << 20)

    @staticmethod
    def workspace_bytes(whole: int, world_size: int, include_flashinfer: bool = True) -> int:
      state["ws_args"].append((whole, world_size, include_flashinfer))
      arena_count = 2 if include_flashinfer else 1
      return 512 + 2 * arena_count * world_size * min(whole, 8 << 20)

    @staticmethod
    def tp8_slot_bytes(capacity: int) -> int:
      return ((16 * capacity) // 27) & ~15

    @staticmethod
    def memop_available() -> bool:
      return state["memop_ok"]

  def _gather(output_list: list[object], obj: object, group: object = None) -> None:
    for idx in range(size):
      if isinstance(obj, gc_tp_mod._PeerState):
        output_list[idx] = gc_tp_mod._PeerState(obj.request_error, obj.signature, uuids[idx],
                                                obj.accessible_uuids, obj.env_error,
                                                obj.device_props)
      else:
        output_list[idx] = obj

  ops = SimpleNamespace(gc_tp_fp8_plan=_Plan, gc_tp_pcie_workspace=lambda *a: object())
  monkeypatch.setattr(gc_tp_mod, "cuda_ext_is_available", lambda: True)
  monkeypatch.setattr(gc_tp_mod, "_get_required_ops_module", lambda: ops)
  monkeypatch.setattr(gc_tp_mod, "_HAS_ORDERED_EFFECTS", True)
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
  monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
  monkeypatch.setattr(torch.cuda, "device_count", lambda: size)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
  monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda _a, _b: True)
  monkeypatch.setattr(
    torch.cuda,
    "get_device_properties",
    lambda d: SimpleNamespace(
      uuid=uuids[d if isinstance(d, int) else d.index],
      multi_processor_count=110,
      clock_rate=2_300_000,
    ),
  )
  monkeypatch.setattr(torch.cuda, "current_stream",
                      lambda _d: SimpleNamespace(synchronize=lambda: None))
  monkeypatch.setattr(torch.cuda, "synchronize", lambda _d: None)
  monkeypatch.setattr(dist, "all_gather_object", _gather)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  monkeypatch.setattr(dist, "is_initialized", lambda: True)
  local_box: list[torch.Tensor] = []

  def _barrier(**_kw: object) -> None:
    if not local_box:
      return
    head = local_box[0][:8 * size]
    if head[8:16].view(torch.int64)[0].item() == 0:
      for r in range(size):
        head[r * 8:(r + 1) * 8].view(torch.int64)[0] = gc_tp_mod._ipc_marker(r)
    else:
      head.zero_()

  monkeypatch.setattr(dist, "barrier", _barrier)

  def _empty(nbytes: int, **_kw: object) -> torch.Tensor:
    t = torch.zeros(max(int(nbytes), 512), dtype=torch.uint8)
    local_box.clear()
    local_box.append(t)
    return t

  monkeypatch.setattr(gc_tp_mod.symm, "empty", _empty)
  monkeypatch.setattr(
    gc_tp_mod.symm,
    "rendezvous",
    lambda _local, _g: SimpleNamespace(get_buffer=lambda i, _s, _d: _local),
  )
  return SimpleNamespace(size=lambda: size, rank=lambda: 0, state=state)


def test_tp8_session_negotiation_gates(monkeypatch: pytest.MonkeyPatch) -> None:
  group = _patch_fake_tp8_session(monkeypatch, memop_ok=True)
  session = gc_tp_mod.open_gc_tp_session(group, [
    (3072, 512, "nvfp4"),
    (3072, 384, "bf16"),
    (3072, 512, "per_row"),
  ])
  assert len(session.bindings) == 3
  assert gc_tp_mod._plans[session.bindings[0]]._mode_id == 5
  session.close()

  with pytest.raises(ValueError, match="TP8 AllReduce overlap"):
    gc_tp_mod.open_gc_tp_session(group, [(3072, 128, "svdq_w8a8")])

  group_nomemop = _patch_fake_tp8_session(monkeypatch, memop_ok=False)
  with pytest.raises(RuntimeError, match="cuStreamBatchMemOp_v2"):
    gc_tp_mod.open_gc_tp_session(group_nomemop, [(3072, 512, "nvfp4")])


def test_tp8_static_plans_gates(monkeypatch: pytest.MonkeyPatch) -> None:
  group = _patch_fake_tp8_session(monkeypatch, memop_ok=True)

  for bad_req, pattern in (
    (((128, 3072, 384), "bf16", (64, 64)), "Non-last row segments"),
    (((256, 3072, 512), "svdq_w8a8", None), "TP8 AllReduce overlap"),
    (((256, 3072, 512), "nvfp4", (200, 56)), "Non-last row segments"),
  ):
    with pytest.raises(ValueError, match=pattern):
      with gc_tp_plans(group, [bad_req]):
        pass

  slot_bytes = gc_tp_mod._tp8_slot_bytes(8 << 20)
  small_reqs = [
    ((16, 3072, 384), "bf16", None),
    ((64, 3072, 384), "bf16", None),
    ((128, 3072, 384), "bf16", None),
    ((200, 3072, 384), "bf16", None),
    ((215, 3072, 384), "bf16", None),
    ((64, 3072, 512), "nvfp4", None),
    ((1024, 3072, 384), "bf16", None),
  ]
  group.state["ws_args"].clear()
  group.state["plans"].clear()
  with gc_tp_plans(group, small_reqs) as ids:
    assert len(ids) == len(small_reqs)
  assert group.state["ws_args"] == [(8 << 20, 8, False)]
  plans = group.state["plans"]
  assert len(plans) == len(small_reqs)
  for (m, n, k, rows, _), req in zip(plans, small_reqs, strict=True):
    assert (m, n, k) == req[0] and sum(rows) == m
    assert all(r % 128 == 0 for r in rows[:-1])
    assert all(r * n * 2 <= slot_bytes for r in rows)


def test_tp8_entry_discovery_gates() -> None:
  from cache_dit.distributed.tensor_parallel.layers import RowParallelLinear
  from cache_dit.distributed.tp_overlap import _entry_for_layer

  def _layer(tp_size: int, mode: str) -> RowParallelLinear:
    layer = object.__new__(RowParallelLinear)
    nn.Module.__init__(layer)
    spec = SimpleNamespace(n_pad=3072, k_pad=512, mode=mode, collective="all_reduce")
    layer.linear = SimpleNamespace(tp_overlap_spec=lambda _c, s=spec: s)
    layer.runtime = SimpleNamespace(tp_size=tp_size, tp_group=None)
    layer.shard_spec = SimpleNamespace(full_out_features=3072, packed_blocks=(3072, ))
    layer.layout = SimpleNamespace(input_layout="replicate", output_layout="replicate")
    layer._overlap_plan = None
    return layer

  assert _entry_for_layer(_layer(8, "svdq_w8a8")) is None
  for mode in ("bf16", "per_row", "per_tensor", "per_block", "nvfp4"):
    matched = _entry_for_layer(_layer(8, mode))
    assert matched is not None and matched[1].spec[2] == mode
  assert _entry_for_layer(_layer(2, "svdq_w8a8")) is not None


# 8-GPU SM120 integration suite.


def _fixed_tree_sum_bf16(tensor: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
  gathered = [torch.empty_like(tensor) for _ in range(8)]
  dist.all_gather(gathered, tensor.contiguous(), group=group)
  s0 = ((gathered[0] + gathered[1]) + gathered[2]) + gathered[3]
  s1 = ((gathered[4] + gathered[5]) + gathered[6]) + gathered[7]
  return s0 + s1


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
  return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6))


def _assert_ce_header_clean(local_slab: torch.Tensor,
                            group: dist.ProcessGroup | None = None) -> None:
  dist.barrier(group=group)
  torch.cuda.synchronize(local_slab.device)
  nonzero = int(torch.count_nonzero(local_slab[272:512]).item())
  assert nonzero == 0, f"CE header has {nonzero} non-zero bytes after overlap call"


def _sf_numel(rows: int, k: int) -> int:
  return ((rows + 127) // 128) * (k // 64) * 512


@torch.no_grad()
def _check_tp8_workspace_reduce(ws: object, local_slab: torch.Tensor, rank: int,
                                group: dist.ProcessGroup, device: torch.device) -> None:
  cols = 3072
  for rows in (8, 64, 640):
    for it in range(6):
      torch.manual_seed(9100 + it * 17 + rank)
      partial = (torch.randn(rows, cols, device=device, dtype=torch.bfloat16) *
                 (1.0 + (it % 3))).contiguous()
      if it % 2 == 1 and rank % 2 == 1:
        time.sleep(0.002)
      expected = _fixed_tree_sum_bf16(partial, group)
      ws.reduce_(partial)
      assert torch.equal(partial.view(torch.int16), expected.view(torch.int16))
      _assert_ce_header_clean(local_slab, group)

  words = torch.arange(65536, dtype=torch.int32, device=device)
  for partner in (0, 0x8000, 0x3f80, 0xbf80, 0x4000, 0x4040):
    other = torch.full_like(words, partner)
    partial = (words ^ other).to(torch.int16).view(torch.bfloat16).clone()
    gathered = [torch.empty_like(partial) for _ in range(8)]
    dist.all_gather(gathered, partial, group=group)
    s0 = ((gathered[0] + gathered[1]) + gathered[2]) + gathered[3]
    s1 = ((gathered[4] + gathered[5]) + gathered[6]) + gathered[7]
    expected_bf16 = s0 + s1
    ws.reduce_(partial)
    nan_mask = expected_bf16.isnan()
    assert torch.equal(partial.isnan(), nan_mask)
    assert torch.equal(
      partial.view(torch.int16)[~nan_mask],
      expected_bf16.view(torch.int16)[~nan_mask])
  _assert_ce_header_clean(local_slab, group)


@torch.no_grad()
def _check_tp8_custom_ops(session: object, local_slab: torch.Tensor, rank: int,
                          group: dist.ProcessGroup, device: torch.device, ops: object) -> None:
  b_bf16, b_fp8r, b_fp8b, b_nv4, b_nv4b, b_fp8t = session.bindings
  n_pad, k_bf16, k_fp8, k_nv4 = 3072, 384, 512, 512
  cap = ops.gc_tp_fp8_plan.max_workspace_capacity_bytes(8)
  native_plan = ops.gc_tp_fp8_plan

  # m=9217 and m=10240 exceed 12 chunks at n_pad=3072 and wrap the 3-slot ring (seq >= 3);
  # m=9217 also appends a 1-row remainder segment after 12 full segments.
  for m in (4096, 8191, 9217, 10240, 513, 127, 64):
    torch.manual_seed(12000 + m * 13 + rank * 101)
    x_bf16 = torch.randn(m, k_bf16, device=device, dtype=torch.bfloat16) * 0.5
    w_bf16 = torch.randn(n_pad, k_bf16, device=device, dtype=torch.bfloat16) * 0.05
    out_a = gc_tp_bf16_gemm_allreduce(x_bf16, w_bf16, b_bf16)
    out_b = gc_tp_bf16_gemm_allreduce(x_bf16, w_bf16, b_bf16)
    assert torch.equal(out_a.view(torch.int16), out_b.view(torch.int16))
    local_mm = torch.mm(x_bf16, w_bf16.t())
    ref_tree = _fixed_tree_sum_bf16(local_mm, group)
    assert _rel_l2(out_a, ref_tree) < 5e-3, f"BF16 rel_l2={_rel_l2(out_a, ref_tree)}"
    nccl_ref = local_mm.clone()
    dist.all_reduce(nccl_ref, group=group)
    assert _rel_l2(out_a, nccl_ref) < 5e-3
    _assert_ce_header_clean(local_slab, group)

    x_fp8 = torch.randn(m, k_fp8, device=device, dtype=torch.bfloat16) * 0.5
    w_fp8 = torch.randn(n_pad, k_fp8, device=device, dtype=torch.bfloat16) * 0.05
    qw_r, sw_r = fp8_quantize(w_fp8, mode="per_row", is_weight=True)
    qx_r, sx_r = fp8_quantize(x_fp8, mode="per_row")
    sw_r1 = sw_r.reshape(-1)
    sx_r1 = sx_r.reshape(-1)
    f1 = gc_tp_fp8_scaled_gemm_allreduce(qx_r, qw_r, sx_r1, sw_r1, b_fp8r)
    f2 = gc_tp_fp8_scaled_gemm_allreduce(qx_r, qw_r, sx_r1, sw_r1, b_fp8r)
    assert torch.equal(f1.view(torch.int16), f2.view(torch.int16))
    ref_f1 = _fixed_tree_sum_bf16(fp8_gemm(qx_r, qw_r, sx_r1, sw_r1, mode="per_row"), group)
    assert _rel_l2(f1, ref_f1) < 5e-3, f"FP8 per_row rel_l2={_rel_l2(f1, ref_f1)}"

    qw_t, sw_t = fp8_quantize(w_fp8, mode="per_tensor", is_weight=True)
    qx_t, sx_t = fp8_quantize(x_fp8, mode="per_tensor")
    ft1 = gc_tp_fp8_scaled_gemm_allreduce(qx_t, qw_t, sx_t, sw_t, b_fp8t)
    ft2 = gc_tp_fp8_scaled_gemm_allreduce(qx_t, qw_t, sx_t, sw_t, b_fp8t)
    assert torch.equal(ft1.view(torch.int16), ft2.view(torch.int16))
    ref_ft = _fixed_tree_sum_bf16(fp8_gemm(qx_t, qw_t, sx_t, sw_t, mode="per_tensor"), group)
    assert _rel_l2(ft1, ref_ft) < 5e-3, f"FP8 per_tensor rel_l2={_rel_l2(ft1, ref_ft)}"

    qw_b, sw_b = fp8_quantize(w_fp8, mode="per_block", is_weight=True)
    qx_b, sx_b = fp8_quantize(x_fp8, mode="per_block")
    fb1 = gc_tp_fp8_scaled_gemm_allreduce(qx_b, qw_b, sx_b, sw_b, b_fp8b)
    fb2 = gc_tp_fp8_scaled_gemm_allreduce(qx_b, qw_b, sx_b, sw_b, b_fp8b)
    assert torch.equal(fb1.view(torch.int16), fb2.view(torch.int16))
    ref_fb = _fixed_tree_sum_bf16(fp8_gemm(qx_b, qw_b, sx_b, sw_b, mode="per_block"), group)
    assert _rel_l2(fb1, ref_fb) < 5e-3, f"FP8 per_block rel_l2={_rel_l2(fb1, ref_fb)}"
    _assert_ce_header_clean(local_slab, group)

    for n_w, k_w, plan_id in ((n_pad, k_nv4, b_nv4), (2560, 1536, b_nv4b)):
      torch.manual_seed(13000 + m + k_w + rank * 57)
      xn = torch.randn(m, k_w, device=device, dtype=torch.bfloat16) * 0.5
      wn = torch.randn(n_w, k_w, device=device, dtype=torch.bfloat16) * 0.05
      qx, sx, gx = fp4_quantize(xn)
      qw, sw, gw = fp4_quantize(wn)
      nv1 = gc_tp_nvfp4_gemm_allreduce(qx, qw, sx, sw, gx, gw, plan_id)
      nv2 = gc_tp_nvfp4_gemm_allreduce(qx, qw, sx, sw, gx, gw, plan_id)
      assert torch.equal(nv1.view(torch.int16), nv2.view(torch.int16))

      rows_plan = gc_tp_mod._select_row_counts("nvfp4",
                                               m,
                                               n_w,
                                               None,
                                               tp_size=8,
                                               capacity_bytes=cap,
                                               native_plan=native_plan)
      assert sum(rows_plan) == m
      sx_u8 = sx.view(torch.uint8).reshape(-1)
      parts = []
      off = 0
      for r in rows_plan:
        byte_start = (off // 128) * (8 * k_w)
        sx_chunk = sx_u8[byte_start:byte_start + _sf_numel(r, k_w)].view(torch.float8_e4m3fn)
        parts.append(fp4_gemm(qx[off:off + r], qw, sx_chunk, sw, gx[off:off + r], gw))
        off += r
      y_local_chunked = torch.cat(parts, dim=0)
      ref_chunk_tree = _fixed_tree_sum_bf16(y_local_chunked, group)
      # Chunked reference shares the Python schedule (protocol fidelity); full-M below checks math.
      assert torch.equal(nv1.view(torch.int16), ref_chunk_tree.view(
        torch.int16)), (f"NVFP4 chunked fixed-tree mismatch at m={m}, n_w={n_w}: "
                        f"max_abs={(nv1.float() - ref_chunk_tree.float()).abs().max().item()}")

      y_full = fp4_gemm(qx, qw, sx, sw, gx, gw)
      ref_full_tree = _fixed_tree_sum_bf16(y_full, group)
      assert _rel_l2(nv1,
                     ref_full_tree) < 1e-3, f"NVFP4 full-M rel_l2={_rel_l2(nv1, ref_full_tree)}"
      nccl_nv = y_full.clone()
      dist.all_reduce(nccl_nv, group=group)
      assert _rel_l2(nv1, nccl_nv) < 1e-2
      _assert_ce_header_clean(local_slab, group)


class _RowToy(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(3072, 3072, bias=True)
    self.b = nn.Linear(3072, 3072, bias=True)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.b(torch.relu(self.a(x)))


@torch.no_grad()
def _check_tp8_rowparallel_variant(quant_type: str | None, rank: int, group: dist.ProcessGroup,
                                   device: torch.device) -> None:
  torch._dynamo.reset()
  mesh = init_device_mesh("cuda", (8, ))
  styles = {
    name: RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())
    for name in ("a", "b")
  }
  torch.manual_seed(777)
  model = _RowToy().to(device=device, dtype=torch.bfloat16)
  parallelize_module(model, mesh, styles)
  if quant_type is not None:
    quant_dispatch.quantize(
      model,
      quantize_config=QuantizeConfig(backend="cache_dit",
                                     quant_type=quant_type,
                                     regional_quantize=False),
    )
  x = torch.randn(2,
                  2048,
                  3072,
                  device=device,
                  dtype=torch.bfloat16,
                  generator=torch.Generator(device=device).manual_seed(888))
  ref_sync = model(x)
  sessions = enable_tp_overlap([model])
  assert len(sessions) == 1
  local_slab = sessions[0]._ipc.local
  assert model.a.is_overlap_active() and model.b.is_overlap_active()

  out_ov = model(x)
  rel_sync = _rel_l2(out_ov, ref_sync)
  assert torch.isfinite(out_ov).all()
  # BF16 sums differ in association order (fixed tree vs NCCL) and amplify through cancellation;
  # NVFP4 tolerates chunk/tree rounding; FP8 additionally switches quantizer under compile.
  sync_tol = {None: 2e-2, "float8_per_row": 5e-2, "nvfp4": 8e-2}[quant_type]
  assert rel_sync < sync_tol, f"{quant_type}: overlap vs sync rel_l2={rel_sync}"

  x_odd = torch.randn(1,
                      1027,
                      3072,
                      device=device,
                      dtype=torch.bfloat16,
                      generator=torch.Generator(device=device).manual_seed(889))
  out_odd = model(x_odd)
  assert out_odd.shape == (1, 1027, 3072) and torch.isfinite(out_odd).all()

  compiled = torch.compile(model, fullgraph=True, dynamic=False)
  out_comp1 = compiled(x)
  out_comp2 = compiled(x)
  assert torch.isfinite(out_comp1).all() and torch.isfinite(out_comp2).all()
  assert torch.equal(out_comp1.view(torch.int16), out_comp2.view(torch.int16))
  assert _rel_l2(out_comp1, ref_sync) < sync_tol
  assert _rel_l2(out_comp1, out_ov) < max(sync_tol, 3e-2)
  del compiled
  torch._dynamo.reset()

  x_cap = x.clone()
  stream = torch.cuda.Stream(device=device)
  stream.wait_stream(torch.cuda.current_stream(device))
  with torch.cuda.stream(stream):
    for _ in range(3):
      _ = model(x_cap)
  torch.cuda.current_stream(device).wait_stream(stream)
  torch.cuda.synchronize(device)

  graph = torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):
    out_graph = model(x_cap)

  pool_gen = torch.Generator(device=device).manual_seed(999)
  pool = [torch.randn(x.shape, device=device, dtype=x.dtype, generator=pool_gen) for _ in range(4)]
  for i in range(20):
    x_cap.copy_(pool[i % 4])
    torch.cuda._sleep(150000 * ((rank + i) % 4))
    graph.replay()
    torch.cuda.synchronize(device)
    ref_i = model(pool[i % 4])
    diff = (out_graph.float() - ref_i.float()).abs().max().item()
    assert diff == 0.0, f"{quant_type}: cudagraph replay {i} max_abs diff={diff}"

  del graph, out_graph
  torch.cuda.synchronize(device)
  _assert_ce_header_clean(local_slab, group)
  torch._dynamo.reset()
  release_tp_overlap(model)
  assert not model.a.is_overlap_active()
  dist.barrier(group=group)


class _StaggeredLazyToy(nn.Module):
  """BF16 rowwise stack with cache-hit body and deep first-use shape misses."""

  def __init__(self) -> None:
    super().__init__()
    self.pre_a = nn.ModuleList([nn.Linear(3072, 3072) for _ in range(8)])
    self.pre_f = nn.ModuleList([nn.Linear(12288, 3072) for _ in range(8)])
    self.late_a_short = nn.Linear(3072, 3072)
    self.mid_f_short = nn.Linear(12288, 3072)
    self.deep_s_cat = nn.Linear(15360, 3072)
    self.tail_a = nn.ModuleList([nn.Linear(3072, 3072) for _ in range(4)])

  def forward(self, xa: torch.Tensor, xf: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
    acc_a = xa.clone()
    acc_f = xf[:, :, :3072].clone()
    for layer in self.pre_a:
      acc_a = acc_a + 0.05 * layer(xa)
    for layer in self.pre_f:
      acc_f = acc_f + 0.05 * layer(xf)
    late = self.late_a_short(xa[:, :512].contiguous())
    mid = self.mid_f_short(xf[:, :512].contiguous())
    cat_out = self.deep_s_cat(xs)
    out = 0.05 * (late + mid + cat_out[:, :512] + acc_a[:, :512] + acc_f[:, :512])
    for layer in self.tail_a:
      out = out + 0.05 * layer(late)
    return out


@torch.no_grad()
def _check_tp8_lazy_plan_under_skew(rank: int, group: dist.ProcessGroup,
                                    device: torch.device) -> None:
  """Exercise lazy BF16 Plan construction while earlier overlap comm is in flight."""
  torch._dynamo.reset()
  mesh = init_device_mesh("cuda", (8, ))
  names = ([f"pre_a.{i}" for i in range(8)] + [f"pre_f.{i}" for i in range(8)] +
           ["late_a_short", "mid_f_short", "deep_s_cat"] + [f"tail_a.{i}" for i in range(4)])
  styles = {
    name: RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())
    for name in names
  }
  torch.manual_seed(4242)
  model = _StaggeredLazyToy().to(device=device, dtype=torch.bfloat16)
  parallelize_module(model, mesh, styles)
  gen = torch.Generator(device=device).manual_seed(555)
  inputs = (
    torch.randn(1, 4096, 3072, device=device, dtype=torch.bfloat16, generator=gen),
    torch.randn(1, 4096, 12288, device=device, dtype=torch.bfloat16, generator=gen),
    torch.randn(1, 4608, 15360, device=device, dtype=torch.bfloat16, generator=gen),
  )
  # Warm pure-TP8 NCCL and cuBLAS handles before first overlap session, matching the failure order.
  for _ in range(2):
    _ = model(*inputs)
  torch.cuda.synchronize(device)
  dist.barrier(group=group)

  for cycle in range(3):
    ref = model(*inputs)
    sessions = enable_tp_overlap([model])
    local_slab = sessions[0]._ipc.local
    # Back-to-back asynchronous forwards with rank-dependent skew let CPUs run ahead into uncached
    # (plan_id, m) shapes at different depths while earlier custom-stream comm is still pending.
    outs = []
    for i in range(3):
      time.sleep(0.015 * ((rank * 3 + cycle + i) % 5))
      _ = model(*inputs)
      outs.append(model(*inputs))
      torch.cuda.synchronize(device)
      time.sleep(0.005 * ((rank + cycle) % 4))
      _ = model(*inputs)
    torch.cuda.synchronize(device)
    for out in outs:
      assert torch.isfinite(out).all()
      rel = _rel_l2(out, ref)
      assert rel < 4e-2, f"lazy skew cycle {cycle}: rel_l2={rel}"
    _assert_ce_header_clean(local_slab, group)
    release_tp_overlap(model)
    dist.barrier(group=group)


@torch.no_grad()
def _tp8_worker(rank: int, tmpdir: str) -> None:
  # C-level watchdog still fires when a rank hangs inside C++ with the Python GIL held.
  faulthandler.dump_traceback_later(300, exit=True)
  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  path = Path(tmpdir)
  dist.init_process_group("nccl",
                          init_method=(path / "rdzv_tp8").as_uri(),
                          rank=rank,
                          world_size=8,
                          device_id=device)
  group = dist.group.WORLD
  try:
    ops = _get_required_ops_module()
    capacity = 8 << 20
    slab_bytes = ops.gc_tp_fp8_plan.workspace_bytes(capacity, 8, False)
    local = symm.empty(slab_bytes, dtype=torch.uint8, device=device)
    local.zero_()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    handle = symm.rendezvous(local, group)
    slabs = [
      local if r == rank else handle.get_buffer(r, local.shape, local.dtype) for r in range(8)
    ]
    ws = ops.gc_tp_pcie_workspace(slabs, rank, False)
    _check_tp8_workspace_reduce(ws, local, rank, group, device)

    del ws, slabs, handle
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    del local

    specs = [
      (3072, 384, "bf16", "all_reduce"),
      (3072, 512, "per_row", "all_reduce"),
      (3072, 512, "per_block", "all_reduce"),
      (3072, 512, "nvfp4", "all_reduce"),
      (2560, 1536, "nvfp4", "all_reduce"),
      (3072, 512, "per_tensor", "all_reduce"),
    ]
    session = gc_tp_mod.open_gc_tp_session(group, specs)
    assert len(session.bindings) == 6
    session_slab = session._ipc.local
    _check_tp8_custom_ops(session, session_slab, rank, group, device, ops)

    m, n, k = 1024, 3072, 512
    torch.manual_seed(15000 + rank)
    xn = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    wn = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.05
    qx, sx, gx = fp4_quantize(xn)
    qw, sw, gw = fp4_quantize(wn)
    xb = torch.randn(m, 384, device=device, dtype=torch.bfloat16)
    wb = torch.randn(n, 384, device=device, dtype=torch.bfloat16)
    # k=64 < TP8 min_k=128 selects at::mm_out (!use_lt) on caller_stream; wide N=12288 at
    # m=8192 yields 64 segments of 128 rows and repeatedly wraps the 3-slot ring.
    x64 = torch.randn(m, 64, device=device, dtype=torch.bfloat16)
    w64 = torch.randn(n, 64, device=device, dtype=torch.bfloat16) * 0.05
    ref64 = _fixed_tree_sum_bf16(torch.mm(x64, w64.t()), group)
    xw = torch.randn(8192, 512, device=device, dtype=torch.bfloat16)
    ww = torch.randn(12288, 512, device=device, dtype=torch.bfloat16) * 0.05
    qx_w, sx_w = fp8_quantize(xw, mode="per_block")
    qw_w, sw_w = fp8_quantize(ww, mode="per_block", is_weight=True)
    ref_w = _fixed_tree_sum_bf16(fp8_gemm(qx_w, qw_w, sx_w, sw_w, mode="per_block"), group)
    reqs = [
      ((m, n, k), "nvfp4", None),
      ((m, n, 384), "bf16", None),
      ((m, n, 64), "bf16", None),
      ((8192, 12288, 512), "per_block", None),
    ]
    with gc_tp_plans(group, reqs) as ids:
      assert len(ids) == 4
      for _ in range(5):
        o_nv = gc_tp_nvfp4_gemm_allreduce(qx, qw, sx, sw, gx, gw, ids[0])
        o_bf = gc_tp_bf16_gemm_allreduce(xb, wb, ids[1])
        o_64 = gc_tp_bf16_gemm_allreduce(x64, w64, ids[2])
        o_w = gc_tp_fp8_scaled_gemm_allreduce(qx_w, qw_w, sx_w, sw_w, ids[3])
        assert torch.isfinite(o_nv).all() and torch.isfinite(o_bf).all()
        assert _rel_l2(o_64, ref64) < 5e-3, f"BF16 k=64 !use_lt rel_l2={_rel_l2(o_64, ref64)}"
        assert _rel_l2(o_w, ref_w) < 5e-3, f"FP8 wide-N ring wrap rel_l2={_rel_l2(o_w, ref_w)}"
      o_64_next = gc_tp_bf16_gemm_allreduce(x64, w64, ids[2])
      o_w_next = gc_tp_fp8_scaled_gemm_allreduce(qx_w, qw_w, sx_w, sw_w, ids[3])
      assert torch.equal(o_64.view(torch.int16), o_64_next.view(torch.int16))
      assert torch.equal(o_w.view(torch.int16), o_w_next.view(torch.int16))
    _assert_ce_header_clean(session_slab, group)
    session.close()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)

    for quant_type in (None, "float8_per_row", "nvfp4"):
      _check_tp8_rowparallel_variant(quant_type, rank, group, device)
    _check_tp8_lazy_plan_under_skew(rank, group, device)

    if rank == 0:
      print("TP8 gc_tp 8-GPU suite passed", flush=True)
  except BaseException:
    # Exit immediately so mp.spawn terminates sibling ranks instead of deadlocking in teardown
    # collectives or cross-rank CE waits on ranks that already left the collective stream.
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
  dist.destroy_process_group()
  faulthandler.cancel_dump_traceback_later()


@pytest.mark.skipif(not _tp8_sm120_ready(),
                    reason="Requires CUDA extension and 8 peer-accessible SM120 GPUs with MemOp")
def test_tp8_overlap_kernels_compile_and_graph(tmp_path: Path) -> None:
  torch.multiprocessing.spawn(_tp8_worker, args=(str(tmp_path), ), nprocs=8)
