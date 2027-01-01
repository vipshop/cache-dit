"""CPU gates and 2-GPU SM120 integration tests for TP2 NVFP4 SP ReduceScatter/AllGather overlap."""

from __future__ import annotations

import faulthandler
import os
import sys
import traceback
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

import cache_dit
from cache_dit.distributed.config import ParallelismConfig
from cache_dit.distributed.tensor_parallel import (
  ActivationLayout,
  ColumnParallelLinear,
  LinearShardSpec,
  RowParallelLinear,
  TPGroupRuntime,
)
from cache_dit.distributed.tensor_parallel import collectives as tp_collectives
from cache_dit.distributed.tp_overlap import (
  enable_tp_overlap,
  release_tp_overlap,
  tp_overlap_context,
)
from cache_dit.kernels import (
  cuda_ext_is_available,
  fp4_gemm,
  fp4_quantize,
)
from cache_dit.kernels import gc_tp as gc_tp_mod
from cache_dit.kernels.cuda_ext import _get_required_ops_module
from cache_dit.quantization.config import QuantizeConfig
from cache_dit.quantization.fp4.linear import NVFP4Linear


def _tp2_sm120_ready() -> bool:
  if not cuda_ext_is_available() or torch.cuda.device_count() < 2:
    return False
  ops = _get_required_ops_module()
  if not hasattr(ops, "gc_tp_fp8_plan"):
    return False
  if any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(2)):
    return False
  return all(torch.cuda.can_device_access_peer(i, j) for i in range(2) for j in range(2) if i != j)


# CPU unit tests.


def test_qk07_sp_nvfp4_spec_gates() -> None:
  for collective in ("reduce_scatter", "all_gather"):
    assert gc_tp_mod._validate_gc_tp_spec(1024, 1024, "nvfp4", collective, 2,
                                          allow_unit=False) is None
    assert gc_tp_mod._validate_gc_tp_spec(1024, 1024, "nvfp4", collective, 4,
                                          allow_unit=False) is not None
    assert gc_tp_mod._validate_gc_tp_spec(1024, 1024, "nvfp4", collective, 8,
                                          allow_unit=False) is not None
    assert gc_tp_mod._validate_gc_tp_spec(1024, 384, "nvfp4", collective, 2,
                                          allow_unit=False) is not None
    assert gc_tp_mod._validate_gc_tp_spec(1000, 1024, "nvfp4", collective, 2,
                                          allow_unit=False) is not None

  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear

  nv = NVFP4Linear(128, 128, bias=False)
  for collective in ("all_reduce", "reduce_scatter", "all_gather"):
    spec = nv.tp_overlap_spec(collective)
    assert spec is not None and spec.mode == "nvfp4" and spec.collective == collective
    assert (spec.n_pad, spec.k_pad) == (128, 256)
  assert nv.tp_overlap_spec("unknown") is None
  nv_wo = NVFP4WeightOnlyLinear(128, 128, bias=False)
  assert nv_wo.tp_overlap_spec("all_reduce") is not None
  assert nv_wo.tp_overlap_spec("reduce_scatter") is None
  assert nv_wo.tp_overlap_spec("all_gather") is None
  assert ParallelismConfig(tp_size=2, tp_overlap=True, tp_sequence_parallel=True).tp_overlap


def test_qk07_sp_nvfp4_rs_row_plans_are_symmetric() -> None:
  cap = 12 << 20
  for m in (2, 127, 129, 257, 4273):
    for batch_size in (1, 2):
      rank0_local, rank0_peer = gc_tp_mod._rs_row_plans("nvfp4",
                                                        m,
                                                        2048,
                                                        1024,
                                                        2,
                                                        0,
                                                        None,
                                                        cap,
                                                        batch_size=batch_size)
      rank1_local, rank1_peer = gc_tp_mod._rs_row_plans("nvfp4",
                                                        m,
                                                        2048,
                                                        1024,
                                                        2,
                                                        1,
                                                        None,
                                                        cap,
                                                        batch_size=batch_size)
      assert rank0_local == rank1_peer and rank0_peer == rank1_local
      m0 = (m + 1) // 2
      m1 = m - m0
      assert sum(rank0_local) == batch_size * m0 and sum(rank0_peer) == batch_size * m1
      for rows in (rank0_local, rank0_peer):
        assert all(r > 0 for r in rows)
        assert all(r % 128 == 0 for r in rows[:-1])


def test_qk07_sp_nvfp4_ag_pack_bytes_and_fake_ops() -> None:
  ops = _get_required_ops_module()
  mode_id = gc_tp_mod._MODE_SPECS["nvfp4"].mode_id
  assert ops.gc_tp_fp8_plan.ag_row_pack_bytes(1024, mode_id) == 2048
  assert ops.gc_tp_fp8_plan.ag_row_pack_bytes(1024, gc_tp_mod._MODE_SPECS["bf16"].mode_id) == 2048

  with FakeTensorMode():
    n_pad, k_pad = 128, 1024
    k_scale_bytes = (k_pad // 64) * 512
    weight = torch.empty((n_pad, k_pad // 2), dtype=torch.float4_e2m1fn_x2, device="cuda")
    wscales = torch.empty((n_pad // 128) * k_scale_bytes, dtype=torch.float8_e4m3fn, device="cuda")
    wglobal = torch.empty((n_pad, ), dtype=torch.float32, device="cuda")
    qx_local = torch.empty((65, k_pad // 2), dtype=torch.float4_e2m1fn_x2, device="cuda")
    qx_peer = torch.empty((64, k_pad // 2), dtype=torch.float4_e2m1fn_x2, device="cuda")
    sx_local = torch.empty(((65 + 127) // 128) * k_scale_bytes,
                           dtype=torch.float8_e4m3fn,
                           device="cuda")
    sx_peer = torch.empty(((64 + 127) // 128) * k_scale_bytes,
                          dtype=torch.float8_e4m3fn,
                          device="cuda")
    gx_local = torch.empty((65, ), dtype=torch.float32, device="cuda")
    gx_peer = torch.empty((64, ), dtype=torch.float32, device="cuda")
    out_rs = gc_tp_mod.gc_tp_nvfp4_gemm_reducescatter(qx_local, sx_local, gx_local, qx_peer,
                                                      sx_peer, gx_peer, weight, wscales, wglobal, 1,
                                                      129, 1, 65)
    assert isinstance(out_rs, FakeTensor) and out_rs.shape == (65, n_pad)
    assert out_rs.dtype == torch.bfloat16

    x_local = torch.empty((65, k_pad), dtype=torch.bfloat16, device="cuda")
    out_ag = gc_tp_mod.gc_tp_nvfp4_allgather_gemm(x_local, weight, wscales, wglobal, None, 1, 129,
                                                  1)
    assert isinstance(out_ag, FakeTensor) and out_ag.shape == (129, n_pad)
    assert out_ag.dtype == torch.bfloat16

    for bad_call in (
        lambda: gc_tp_mod.
        gc_tp_nvfp4_gemm_reducescatter(qx_local, sx_local, gx_local, qx_peer, sx_peer, gx_peer,
                                       weight, wscales, wglobal, 1, 129, 1, 64),
        lambda: gc_tp_mod.gc_tp_nvfp4_gemm_reducescatter(
          qx_local, sx_local[:16], gx_local, qx_peer, sx_peer, gx_peer, weight, wscales, wglobal, 1,
          129, 1, 65),
        lambda: gc_tp_mod.gc_tp_nvfp4_allgather_gemm(x_local, weight[:64], wscales, wglobal, None,
                                                     1, 129, 1),
        lambda: gc_tp_mod.gc_tp_nvfp4_allgather_gemm(x_local, weight, wscales, wglobal, None, 1, 1,
                                                     1),
    ):
      with pytest.raises(RuntimeError):
        bad_call()


def test_qk07_sp_nvfp4_rs_arena_rows_floor() -> None:
  from contextlib import ExitStack
  from types import SimpleNamespace
  from unittest import mock

  class _FakePlan:

    def __init__(self, seen: list[int]) -> None:
      self._seen = seen

    def max_workspace_capacity_bytes(self, tp_size: int) -> int:
      return 12 << 20

    def workspace_bytes(self, whole_bytes: int, tp_size: int, include_flashinfer: bool) -> int:
      self._seen.append(whole_bytes)
      return max(16, whole_bytes)

    def __call__(self, *args: object) -> object:
      return object()

  class _FakeIpc:

    class _Workspace:

      def ensure_rs_send_scratch(self) -> None:
        return None

    def __init__(self) -> None:
      self.workspace = self._Workspace()

    def close(self, plan_ids: object = None) -> None:
      return None

  class _FakeGroup:

    def size(self) -> int:
      return 2

    def rank(self) -> int:
      return 0

  def arena_rows(m: int, batch_size: int, collective: str) -> int:
    seen: list[int] = []
    fake_ops = SimpleNamespace(gc_tp_fp8_plan=_FakePlan(seen))
    request = ((m, 1024, 1024), "nvfp4", None, collective, batch_size)
    with ExitStack() as stack:
      stack.enter_context(
        mock.patch.object(gc_tp_mod, "_negotiate_group", return_value=(fake_ops, None)))
      stack.enter_context(
        mock.patch.object(gc_tp_mod,
                          "_negotiate_schedule_k",
                          side_effect=lambda group, size, pads: list(pads)))
      stack.enter_context(mock.patch.object(gc_tp_mod, "_first_group_error", return_value=None))
      stack.enter_context(
        mock.patch.object(gc_tp_mod, "_open_ipc_workspace", return_value=_FakeIpc()))
      with gc_tp_mod.gc_tp_plans(_FakeGroup(), [request]) as plan_ids:
        created = list(plan_ids)
    for plan_id in created:
      gc_tp_mod._plans.pop(plan_id, None)
      gc_tp_mod._plan_ranks.pop(plan_id, None)
    assert len(seen) == 1 and seen[0] % 2048 == 0
    return seen[0] // 2048

  # Tiny M floor to one 128-row aligned slice; larger M are not rounded up.
  assert arena_rows(3, 1, "reduce_scatter") == 128
  assert arena_rows(3, 2, "reduce_scatter") == 128
  assert arena_rows(129, 1, "reduce_scatter") == 128
  assert arena_rows(500, 1, "reduce_scatter") == 250
  assert arena_rows(257, 1, "reduce_scatter") == 129
  # AllReduce arena rows stay M: the floor is scoped to ReduceScatter arenas.
  assert arena_rows(3, 1, "all_reduce") == 3


# 2-GPU SM120 integration suite.


def _split_seq_chunk(tensor: torch.Tensor, rank: int, tp_size: int) -> torch.Tensor:
  m = tensor.size(1)
  base, rem = divmod(m, tp_size)
  start = rank * base + min(rank, rem)
  length = base + (1 if rank < rem else 0)
  return tensor[:, start:start + length].contiguous()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
  return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6))


def _assert_parity(name: str, out: torch.Tensor, ref: torch.Tensor, rank: int) -> None:
  assert out.shape == ref.shape, f"{name}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
  max_abs = float((out.float() - ref.float()).abs().max().item())
  rel = _rel_l2(out, ref)
  torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
  if rank == 0:
    print(f"[qk07] {name}: max_abs={max_abs:.4e} rel_l2={rel:.4e}", flush=True)


def _expect_group_value_error(fn, substr: str) -> None:
  with pytest.raises((ValueError, RuntimeError)) as exc_info:
    fn()
  assert substr in str(exc_info.value), f"unexpected error message: {exc_info.value}"


@torch.no_grad()
def _check_nvfp4_rs_op(rank: int, group: dist.ProcessGroup, device: torch.device, plan: int,
                       n_pad: int, k_pad: int, cases) -> None:
  for batch_size, m in cases:
    torch.manual_seed(3000 + m + batch_size + n_pad + rank * 17)
    x_feat = torch.randn(batch_size, m, k_pad, device=device, dtype=torch.bfloat16) * 0.25
    w_bf16 = torch.randn(n_pad, k_pad, device=device, dtype=torch.bfloat16) * 0.25
    qw, sw, gw = fp4_quantize(w_bf16)
    m0 = (m + 1) // 2
    m1 = m - m0
    local_offset = 0 if rank == 0 else m0
    local_len = m0 if rank == 0 else m1
    peer_offset = m0 if rank == 0 else 0
    peer_len = m - local_len
    local_slice = x_feat.narrow(1, local_offset, local_len)
    peer_slice = x_feat.narrow(1, peer_offset, peer_len)
    qx_l, sx_l, gx_l = fp4_quantize(local_slice.reshape(-1, k_pad))
    qx_p, sx_p, gx_p = fp4_quantize(peer_slice.reshape(-1, k_pad))
    out = gc_tp_mod.gc_tp_nvfp4_gemm_reducescatter(qx_l, sx_l, gx_l, qx_p, sx_p, gx_p, qw, sw, gw,
                                                   plan, m, batch_size, local_len)

    qx_full, sx_full, gx_full = fp4_quantize(x_feat.reshape(-1, k_pad))
    ref_full = fp4_gemm(qx_full, qw, sx_full, sw, gx_full, gw).view(batch_size, m, n_pad)
    dist.all_reduce(ref_full, group=group)
    ref = _split_seq_chunk(ref_full, rank, 2).reshape(batch_size * local_len, n_pad)
    _assert_parity(f"rs n={n_pad} k={k_pad} B={batch_size} M={m}", out, ref, rank)


@torch.no_grad()
def _check_nvfp4_ag_op(rank: int, group: dist.ProcessGroup, device: torch.device, plan: int,
                       n_pad: int, k_pad: int, cases) -> None:
  torch.manual_seed(4000 + n_pad + k_pad + rank * 29)
  w_bf16 = torch.randn(n_pad, k_pad, device=device, dtype=torch.bfloat16) * 0.25
  qw, sw, gw = fp4_quantize(w_bf16)
  bias = torch.randn(n_pad, device=device, dtype=torch.bfloat16) * 0.1
  for batch_size, m in cases:
    torch.manual_seed(4100 + m + batch_size + n_pad)
    x_full = torch.randn(batch_size, m, k_pad, device=device, dtype=torch.bfloat16) * 0.25
    x_local = _split_seq_chunk(x_full, rank, 2).reshape(-1, k_pad)
    out = gc_tp_mod.gc_tp_nvfp4_allgather_gemm(x_local, qw, sw, gw, bias, plan, m, batch_size)
    qx_full, sx_full, gx_full = fp4_quantize(x_full.reshape(-1, k_pad))
    ref = fp4_gemm(qx_full, qw, sx_full, sw, gx_full, gw, bias=bias)
    _assert_parity(f"ag n={n_pad} k={k_pad} B={batch_size} M={m}", out, ref, rank)


class _TinyNvfp4SpMlp(nn.Module):

  def __init__(self, device: torch.device) -> None:
    super().__init__()
    self.up = nn.Linear(512, 1024, bias=True, dtype=torch.bfloat16, device=device)
    self.down = nn.Linear(1024, 384, bias=True, dtype=torch.bfloat16, device=device)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.down(F.gelu(self.up(x), approximate="tanh"))


def _shard_sp_mlp(mod: _TinyNvfp4SpMlp, tp_rt: TPGroupRuntime, rank: int,
                  device: torch.device) -> None:
  ul = nn.Linear(512, 512, bias=True, dtype=torch.bfloat16, device=device)
  ul.weight.data.copy_(mod.up.weight.data.chunk(2, dim=0)[rank])
  ul.bias.data.copy_(mod.up.bias.data.chunk(2, dim=0)[rank])
  dl = nn.Linear(512, 384, bias=True, dtype=torch.bfloat16, device=device)
  dl.weight.data.copy_(mod.down.weight.data.chunk(2, dim=1)[rank])
  dl.bias.data.copy_(mod.down.bias.data)
  mod.up = ColumnParallelLinear(ul, tp_rt, LinearShardSpec(mode="colwise"),
                                ActivationLayout("shard_seq", "shard_last"))
  mod.down = RowParallelLinear(dl, tp_rt, LinearShardSpec(mode="rowwise"),
                               ActivationLayout("shard_last", "shard_seq"))


@torch.no_grad()
def _check_nvfp4_sp_layers(rank: int, group: dist.ProcessGroup, device: torch.device) -> None:
  rt = TPGroupRuntime(group)
  torch.manual_seed(5000)
  blk = _TinyNvfp4SpMlp(device).eval()
  _shard_sp_mlp(blk, rt, rank, device)
  blk._is_parallelized = True
  cache_dit.quantize(
    blk, QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False))
  assert isinstance(blk.up.linear, NVFP4Linear)
  assert isinstance(blk.down.linear, NVFP4Linear)

  cases = ((1, 2), (1, 17), (1, 129), (1, 256), (2, 33), (2, 129))
  refs = {}
  xs = {}
  for batch_size, m in cases:
    torch.manual_seed(5100 + m + batch_size)
    x_full = torch.randn(batch_size, m, 512, device=device, dtype=torch.bfloat16) * 0.25
    x_loc = _split_seq_chunk(x_full, rank, 2)
    rt.set_active_geometry(batch_size, m)
    xs[(batch_size, m)] = x_loc
    refs[(batch_size, m)] = blk(x_loc)

  enable_tp_overlap([blk])
  try:
    assert blk.up.is_overlap_active() and blk.down.is_overlap_active()
    for (batch_size, m), x_loc in xs.items():
      rt.set_active_geometry(batch_size, m)
      with (
          patch_collectives_ag() as ag_mock,
          patch_collectives_rs() as rs_mock,
      ):
        out = blk(x_loc)
        ag_mock.assert_not_called()
        rs_mock.assert_not_called()
      _assert_parity(f"sp-layer B={batch_size} M={m}", out, refs[(batch_size, m)], rank)

    rt.set_active_geometry(1, 129)
    x_ref = xs[(1, 129)]
    x_cap = x_ref.clone()
    _ = blk(x_cap)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
      cap_out = blk(x_cap)
    for factor in (0.5, 1.0):
      x_cap.copy_(x_ref * factor)
      graph.replay()
      torch.cuda.synchronize(device)
      eager = blk(x_cap)
      assert torch.equal(cap_out.view(torch.int16), eager.view(torch.int16))
    del graph
    if rank == 0:
      print("[qk07] sp-layer cudagraph replay bitwise exact", flush=True)
  finally:
    release_tp_overlap(blk)
    dist.barrier(group=group)

  with tp_overlap_context(blk, group, row_sizes=[129, 256]):
    for m in (129, 256):
      rt.set_active_geometry(1, m)
      with (
          patch_collectives_ag() as ag_mock,
          patch_collectives_rs() as rs_mock,
      ):
        out = blk(xs[(1, m)])
        ag_mock.assert_not_called()
        rs_mock.assert_not_called()
      _assert_parity(f"sp-static B=1 M={m}", out, refs[(1, m)], rank)
    dist.barrier(group=group)


class _CollectivesPatcher:

  def __init__(self, name: str) -> None:
    self._name = name
    self._ctx = None
    self._mock = None

  def __enter__(self):
    from unittest.mock import patch

    original = getattr(tp_collectives, self._name)
    self._ctx = patch.object(tp_collectives, self._name, wraps=original)
    self._mock = self._ctx.__enter__()
    return self

  def __exit__(self, *exc) -> None:
    self._ctx.__exit__(*exc)

  def assert_not_called(self) -> None:
    self._mock.assert_not_called()


def patch_collectives_ag():
  return _CollectivesPatcher("all_gather_sequence")


def patch_collectives_rs():
  return _CollectivesPatcher("reduce_scatter_sequence")


def _check_tp2_negative_requests(rank: int, group: dist.ProcessGroup) -> None:
  for collective in ("reduce_scatter", "all_gather"):
    _expect_group_value_error(
      lambda c=collective: gc_tp_mod.open_gc_tp_session(group, [(1024, 384, "nvfp4", c)]),
      "Invalid physical N or K")
    dist.barrier(group=group)
    _expect_group_value_error(
      lambda c=collective: gc_tp_mod.open_gc_tp_session(group, [(1000, 1024, "nvfp4", c)]),
      "Invalid physical N or K")
    dist.barrier(group=group)
  for collective in ("reduce_scatter", "all_gather"):
    _expect_group_value_error(
      lambda c=collective: gc_tp_mod.gc_tp_plans(group, [(
        (1, 1024, 1024), "nvfp4", None, c)]).__enter__(),
      "requires M >= 2")
    dist.barrier(group=group)
  _expect_group_value_error(
    lambda: gc_tp_mod.open_gc_tp_session(group, [(1024, 1024, "nvfp4", "reduce_scatter")],
                                         extra_error="rank-local failure"
                                         if rank == 1 else None), "rank-local failure")
  dist.barrier(group=group)


@torch.no_grad()
def _tp2_worker(rank: int, tmpdir: str) -> None:
  faulthandler.dump_traceback_later(300, exit=True)
  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  path = Path(tmpdir)
  dist.init_process_group("nccl",
                          init_method=(path / "rdzv_qk07_tp2").as_uri(),
                          rank=rank,
                          world_size=2,
                          device_id=device)
  group = dist.group.WORLD
  try:
    specs = [
      (1024, 1024, "nvfp4", "reduce_scatter"),
      (3072, 1536, "nvfp4", "reduce_scatter"),
      (1024, 1024, "nvfp4", "all_gather"),
      (1536, 3072, "nvfp4", "all_gather"),
    ]
    session = gc_tp_mod.open_gc_tp_session(group, specs)
    assert len(session.bindings) == 4
    p_rs_base, p_rs_flux, p_ag_base, p_ag_flux = session.bindings

    _check_nvfp4_rs_op(rank, group, device, p_rs_base, 1024, 1024,
                       ((1, 2), (1, 127), (1, 129), (2, 129), (1, 4273)))
    _check_nvfp4_rs_op(rank, group, device, p_rs_flux, 3072, 1536, ((1, 129), (2, 257), (1, 4273)))
    _check_nvfp4_ag_op(rank, group, device, p_ag_base, 1024, 1024,
                       ((1, 2), (1, 127), (1, 129), (2, 129), (1, 9217), (1, 50000)))
    _check_nvfp4_ag_op(rank, group, device, p_ag_flux, 1536, 3072, ((1, 129), (2, 257), (1, 4097)))
    session.close()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)

    _check_nvfp4_sp_layers(rank, group, device)
    _check_tp2_negative_requests(rank, group)
    if rank == 0:
      print("TP2 gc_tp NVFP4 SP 2-GPU suite passed", flush=True)
  except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
  dist.destroy_process_group()
  faulthandler.cancel_dump_traceback_later()


@pytest.mark.skipif(not _tp2_sm120_ready(),
                    reason="Requires CUDA extension and 2 peer-accessible SM120 GPUs")
def test_qk07_tp2_sp_nvfp4_overlap_suite(tmp_path: Path) -> None:
  torch.multiprocessing.spawn(_tp2_worker, args=(str(tmp_path), ), nprocs=2)
