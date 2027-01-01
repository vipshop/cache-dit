"""CPU gates and 4-GPU SM120 integration tests for TP4 NVFP4 AllReduce overlap."""

from __future__ import annotations

import faulthandler
import os
import sys
import time
import traceback
from pathlib import Path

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
from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds
from cache_dit.distributed.tp_overlap import enable_tp_overlap, release_tp_overlap
from cache_dit.kernels import (
  cuda_ext_is_available,
  fp4_gemm,
  fp4_quantize,
  gc_tp_bf16_gemm_allreduce,
  gc_tp_nvfp4_gemm_allreduce,
  gc_tp_plans,
)
from cache_dit.kernels import gc_tp as gc_tp_mod
from cache_dit.kernels.cuda_ext import _get_required_ops_module
from cache_dit.quantization import dispatch as quant_dispatch
from cache_dit.quantization.config import QuantizeConfig


def _tp4_sm120_ready() -> bool:
  if not cuda_ext_is_available() or torch.cuda.device_count() < 4:
    return False
  ops = _get_required_ops_module()
  if not hasattr(ops, "gc_tp_fp8_plan"):
    return False
  if any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(4)):
    return False
  return all(torch.cuda.can_device_access_peer(i, j) for i in range(4) for j in range(4) if i != j)


# CPU unit tests.


def test_qk03_tp4_nvfp4_spec_gates() -> None:
  cfg = ParallelismConfig(tp_size=4, tp_overlap=True)
  assert cfg.tp_size == 4 and cfg.tp_overlap and cfg.strify() == "TP4_TPOV"
  for tp_size in (2, 4, 8):
    assert gc_tp_mod._validate_gc_tp_spec(3072,
                                          512,
                                          "nvfp4",
                                          "all_reduce",
                                          tp_size,
                                          allow_unit=False) is None
  assert gc_tp_mod._validate_gc_tp_spec(3072, 512, "nvfp4", "all_reduce", 3,
                                        allow_unit=False) is not None
  for collective in ("reduce_scatter", "all_gather"):
    assert gc_tp_mod._validate_gc_tp_spec(3072, 512, "nvfp4", collective, 4,
                                          allow_unit=False) is not None
  assert gc_tp_mod._validate_gc_tp_spec(3072, 384, "nvfp4", "all_reduce", 4,
                                        allow_unit=False) is not None
  assert gc_tp_mod._validate_gc_tp_spec(3100, 512, "nvfp4", "all_reduce", 4,
                                        allow_unit=False) is not None


def test_qk03_tp4_nvfp4_row_schedule_alignment() -> None:
  cap = 8 << 20
  for n_pad in (3072, 5376, 12288):
    for m in (1, 127, 128, 129, 513, 4096, 9217, 16384):
      rows = gc_tp_mod._select_row_counts("nvfp4", m, n_pad, None, tp_size=4, capacity_bytes=cap)
      assert sum(rows) == m and all(r > 0 for r in rows)
      assert all(r % 128 == 0 for r in rows[:-1])
      assert all(r * n_pad * 2 <= cap for r in rows)


def test_qk03_tp4_nvfp4_fake_and_bad_inputs() -> None:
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


# 4-GPU SM120 integration suite.


def _rank_order_bf16_sum(tensor: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
  gathered = [torch.empty_like(tensor) for _ in range(4)]
  dist.all_gather(gathered, tensor.contiguous(), group=group)
  return ((gathered[0] + gathered[1]) + gathered[2]) + gathered[3]


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
  return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6))


def _fixed_tree_linear(layer: nn.Module, x: torch.Tensor, group: dist.ProcessGroup, rank: int,
                       full_in: int) -> torch.Tensor:
  """Reference ``RowParallelLinear`` output using rank-order tree AllReduce (no NCCL)."""
  start, length = local_chunk_bounds(full_in, 4, rank)
  partial = layer.linear(x.narrow(-1, start, length))
  flat = partial.reshape(-1, partial.shape[-1]).contiguous()
  summed = _rank_order_bf16_sum(flat, group).reshape(partial.shape)
  bias = layer.bias
  return summed if bias is None else summed + bias


def _assert_tp4_header_consistent(local_slab: torch.Tensor,
                                  rank: int,
                                  group: dist.ProcessGroup | None = None) -> None:
  dist.barrier(group=group)
  torch.cuda.synchronize(local_slab.device)
  header = local_slab[272:292].view(torch.int32).cpu()
  seq = int(header[0])
  bars = [int(header[1 + peer]) for peer in range(4)]
  peers = [bars[peer] for peer in range(4) if peer != rank]
  assert seq > 0 and peers == [seq] * 3 and bars[rank] == 0, (
    f"TP4 CE barrier header inconsistent on rank {rank}: bar_seq={seq}, bars={bars}")


def _sf_numel(rows: int, k: int) -> int:
  return ((rows + 127) // 128) * (k // 64) * 512


@torch.no_grad()
def _check_tp4_custom_ops(session: object, local_slab: torch.Tensor, rank: int,
                          group: dist.ProcessGroup, device: torch.device) -> None:
  b_nv4, b_nv4b, b_bf16 = session.bindings
  native_plan = _get_required_ops_module().gc_tp_fp8_plan
  cap = native_plan.max_workspace_capacity_bytes(4)
  assert cap == 8 << 20
  for n_w, k_w, plan_id in ((3072, 512, b_nv4), (2560, 1536, b_nv4b)):
    for m in (127, 513, 4096, 9217):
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
                                               tp_size=4,
                                               capacity_bytes=cap,
                                               native_plan=native_plan)
      assert sum(rows_plan) == m and all(r % 128 == 0 for r in rows_plan[:-1])
      sx_u8 = sx.view(torch.uint8).reshape(-1)
      parts = []
      off = 0
      for r in rows_plan:
        byte_start = (off // 128) * (8 * k_w)
        sx_chunk = sx_u8[byte_start:byte_start + _sf_numel(r, k_w)].view(torch.float8_e4m3fn)
        parts.append(fp4_gemm(qx[off:off + r], qw, sx_chunk, sw, gx[off:off + r], gw))
        off += r
      y_local_chunked = torch.cat(parts, dim=0)
      ref_chunk_tree = _rank_order_bf16_sum(y_local_chunked, group)
      assert torch.equal(nv1.view(torch.int16), ref_chunk_tree.view(
        torch.int16)), (f"NVFP4 TP4 chunked fixed-tree mismatch at m={m}, n_w={n_w}: "
                        f"max_abs={(nv1.float() - ref_chunk_tree.float()).abs().max().item()}")

      y_full = fp4_gemm(qx, qw, sx, sw, gx, gw)
      ref_full_tree = _rank_order_bf16_sum(y_full, group)
      rel_full = _rel_l2(nv1, ref_full_tree)
      assert rel_full < 1e-3, f"NVFP4 TP4 full-M rel_l2={rel_full}"
      nccl_nv = y_full.clone()
      dist.all_reduce(nccl_nv, group=group)
      rel_nccl = _rel_l2(nv1, nccl_nv)
      max_abs = float((nv1.float() - nccl_nv.float()).abs().max().item())
      assert rel_nccl < 1e-2, f"NVFP4 TP4 nccl rel_l2={rel_nccl}"
      if rank == 0:
        print(
          f"[qk03] nvfp4 m={m} n={n_w} k={k_w} spans={len(rows_plan)} "
          f"bitwise_chunked=True rel_full={rel_full:.3e} rel_nccl={rel_nccl:.3e} "
          f"max_abs={max_abs:.3e}",
          flush=True)
      _assert_tp4_header_consistent(local_slab, rank, group)

  torch.manual_seed(16000 + rank)
  xb = torch.randn(4096, 384, device=device, dtype=torch.bfloat16) * 0.5
  wb = torch.randn(3072, 384, device=device, dtype=torch.bfloat16) * 0.05
  ob = gc_tp_bf16_gemm_allreduce(xb, wb, b_bf16)
  ref_b = _rank_order_bf16_sum(torch.mm(xb, wb.t()), group)
  assert torch.isfinite(ob).all() and _rel_l2(ob, ref_b) < 5e-3
  _assert_tp4_header_consistent(local_slab, rank, group)


@torch.no_grad()
def _check_tp4_static_plans(rank: int, group: dist.ProcessGroup, device: torch.device) -> None:
  m, n, k = 1024, 3072, 512
  torch.manual_seed(15000 + rank)
  xn = torch.randn(m, k, device=device, dtype=torch.bfloat16)
  wn = torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.05
  qx, sx, gx = fp4_quantize(xn)
  qw, sw, gw = fp4_quantize(wn)
  sx_513 = sx.reshape(-1)[:_sf_numel(513, k)]
  with gc_tp_plans(group, [((m, n, k), "nvfp4", None), ((513, n, k), "nvfp4", None)]) as ids:
    assert len(ids) == 2
    outs = []
    for _ in range(3):
      out1 = gc_tp_nvfp4_gemm_allreduce(qx, qw, sx, sw, gx, gw, ids[0])
      out2 = gc_tp_nvfp4_gemm_allreduce(qx[:513].contiguous(), qw, sx_513, sw,
                                        gx[:513].contiguous(), gw, ids[1])
      outs.append((out1, out2))
    for out1, out2 in outs:
      assert torch.isfinite(out1).all() and torch.isfinite(out2).all()
    for candidate in outs[1:]:
      assert torch.equal(outs[0][0].view(torch.int16), candidate[0].view(torch.int16))
      assert torch.equal(outs[0][1].view(torch.int16), candidate[1].view(torch.int16))


class _RowToy(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(3072, 3072, bias=True)
    self.b = nn.Linear(3072, 3072, bias=True)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.b(torch.relu(self.a(x)))


@torch.no_grad()
def _check_tp4_rowparallel_variant(rank: int, group: dist.ProcessGroup,
                                   device: torch.device) -> None:
  torch._dynamo.reset()
  mesh = init_device_mesh("cuda", (4, ))
  styles = {
    name: RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())
    for name in ("a", "b")
  }
  torch.manual_seed(777)
  model = _RowToy().to(device=device, dtype=torch.bfloat16)
  parallelize_module(model, mesh, styles)
  quant_dispatch.quantize(
    model,
    quantize_config=QuantizeConfig(backend="cache_dit", quant_type="nvfp4",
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
  assert torch.isfinite(out_ov).all()
  ref_tree = _fixed_tree_linear(
    model.b,
    torch.relu(_fixed_tree_linear(model.a, x, group, rank, 3072)),
    group,
    rank,
    3072,
  )
  assert torch.equal(out_ov.view(torch.int16), ref_tree.view(
    torch.int16)), (f"nvfp4 overlap vs fixed-tree rel_l2={_rel_l2(out_ov, ref_tree)}")
  rel_sync = _rel_l2(out_ov, ref_sync)
  assert rel_sync < 8e-2, f"nvfp4 overlap vs sync rel_l2={rel_sync}"

  x_odd = torch.randn(1,
                      1027,
                      3072,
                      device=device,
                      dtype=torch.bfloat16,
                      generator=torch.Generator(device=device).manual_seed(889))
  out_odd = model(x_odd)
  assert out_odd.shape == (1, 1027, 3072) and torch.isfinite(out_odd).all()
  ref_odd_tree = _fixed_tree_linear(
    model.b,
    torch.relu(_fixed_tree_linear(model.a, x_odd, group, rank, 3072)),
    group,
    rank,
    3072,
  )
  assert torch.equal(out_odd.view(torch.int16), ref_odd_tree.view(torch.int16))

  compiled = torch.compile(model, fullgraph=True, dynamic=False)
  out_comp1 = compiled(x)
  out_comp2 = compiled(x)
  assert torch.isfinite(out_comp1).all() and torch.isfinite(out_comp2).all()
  assert torch.equal(out_comp1.view(torch.int16), out_comp2.view(torch.int16))
  assert _rel_l2(out_comp1, ref_tree) < 1e-2
  assert _rel_l2(out_comp1, out_ov) < 8e-2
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
    assert diff == 0.0, f"nvfp4 cudagraph replay {i} max_abs diff={diff}"

  del graph, out_graph
  torch.cuda.synchronize(device)
  _assert_tp4_header_consistent(local_slab, rank, group)
  torch._dynamo.reset()
  release_tp_overlap(model)
  assert not model.a.is_overlap_active()
  dist.barrier(group=group)


class _MultiPlanToy(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Linear(6144, 3072, bias=True)
    self.b = nn.Linear(3072, 3072, bias=True)
    self.c = nn.Linear(3072, 3072, bias=True)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.c(torch.relu(self.b(torch.relu(self.a(x)))))


@torch.no_grad()
def _check_tp4_lazy_plan_under_skew(rank: int, group: dist.ProcessGroup,
                                    device: torch.device) -> None:
  torch._dynamo.reset()
  mesh = init_device_mesh("cuda", (4, ))
  styles = {
    name: RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())
    for name in ("a", "b", "c")
  }
  torch.manual_seed(4242)
  model = _MultiPlanToy().to(device=device, dtype=torch.bfloat16)
  parallelize_module(model, mesh, styles)
  quant_dispatch.quantize(
    model,
    quantize_config=QuantizeConfig(backend="cache_dit", quant_type="nvfp4",
                                   regional_quantize=False),
  )
  gen = torch.Generator(device=device).manual_seed(555)
  inputs = (
    torch.randn(2, 2048, 6144, device=device, dtype=torch.bfloat16, generator=gen),
    torch.randn(1, 2301, 6144, device=device, dtype=torch.bfloat16, generator=gen),
  )
  for _ in range(2):
    _ = model(inputs[0])
  torch.cuda.synchronize(device)
  dist.barrier(group=group)

  def _fixed_tree(inp: torch.Tensor) -> torch.Tensor:
    h = torch.relu(_fixed_tree_linear(model.a, inp, group, rank, 6144))
    h = torch.relu(_fixed_tree_linear(model.b, h, group, rank, 3072))
    return _fixed_tree_linear(model.c, h, group, rank, 3072)

  refs = [_fixed_tree(inp) for inp in inputs]
  for cycle in range(3):
    sessions = enable_tp_overlap([model])
    local_slab = sessions[0]._ipc.local
    outs = []
    for i in range(3):
      idx = (cycle + i) % 2
      inp = inputs[idx]
      time.sleep(0.015 * ((rank * 3 + cycle + i) % 5))
      first = model(inp)
      second = model(inp)
      outs.append((idx, first, second))
      torch.cuda.synchronize(device)
      time.sleep(0.005 * ((rank + cycle) % 4))
      _ = model(inp)
    torch.cuda.synchronize(device)
    for idx, first, second in outs:
      assert torch.isfinite(first).all() and torch.isfinite(second).all()
      assert torch.equal(first.view(torch.int16), second.view(
        torch.int16)), (f"lazy skew cycle {cycle}: repeated overlap forward diverged")
      assert torch.equal(first.view(torch.int16), refs[idx].view(torch.int16)), (
        f"lazy skew cycle {cycle}: overlap vs fixed-tree rel_l2={_rel_l2(first, refs[idx])}")
    _assert_tp4_header_consistent(local_slab, rank, group)
    release_tp_overlap(model)
    dist.barrier(group=group)


def _expect_group_value_error(fn, substr: str) -> None:
  try:
    fn()
  except ValueError as exc:
    assert substr in str(exc), f"unexpected error message: {exc}"
  else:
    raise AssertionError(f"expected ValueError containing {substr!r}")


def _check_tp4_negative_requests(rank: int, group: dist.ProcessGroup) -> None:
  for collective in ("reduce_scatter", "all_gather"):
    _expect_group_value_error(
      lambda c=collective: gc_tp_mod.open_gc_tp_session(group, [(3072, 512, "nvfp4", c)]),
      "requires TP2")
    dist.barrier(group=group)
  _expect_group_value_error(lambda: gc_tp_mod.open_gc_tp_session(group, [(3072, 384, "nvfp4")]),
                            "Invalid physical N or K")
  dist.barrier(group=group)
  _expect_group_value_error(lambda: gc_tp_mod.open_gc_tp_session(group, [(3100, 512, "nvfp4")]),
                            "Invalid physical N or K")
  dist.barrier(group=group)
  _expect_group_value_error(
    lambda: gc_tp_plans(group, [((256, 3072, 512), "nvfp4", (200, 56))]).__enter__(),
    "Non-last row segments")
  dist.barrier(group=group)
  # Rank-local errors are deferred into the group handshake so all ranks fail together.
  _expect_group_value_error(
    lambda: gc_tp_mod.open_gc_tp_session(group, [(3072, 512, "nvfp4")],
                                         extra_error="rank-local failure"
                                         if rank == 1 else None), "rank-local failure")
  dist.barrier(group=group)


@torch.no_grad()
def _tp4_worker(rank: int, tmpdir: str) -> None:
  faulthandler.dump_traceback_later(300, exit=True)
  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  path = Path(tmpdir)
  dist.init_process_group("nccl",
                          init_method=(path / "rdzv_qk03_tp4").as_uri(),
                          rank=rank,
                          world_size=4,
                          device_id=device)
  group = dist.group.WORLD
  try:
    ops = _get_required_ops_module()
    slab_bytes = ops.gc_tp_fp8_plan.workspace_bytes(8 << 20, 4, False)
    local = symm.empty(slab_bytes, dtype=torch.uint8, device=device)
    local.zero_()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    handle = symm.rendezvous(local, group)
    slabs = [
      local if r == rank else handle.get_buffer(r, local.shape, local.dtype) for r in range(4)
    ]
    ws = ops.gc_tp_pcie_workspace(slabs, rank, False)
    cols = 3072
    for rows in (8, 128, 640):
      torch.manual_seed(9100 + rows + rank)
      partial = (torch.randn(rows, cols, device=device, dtype=torch.bfloat16) * 1.5).contiguous()
      expected = _rank_order_bf16_sum(partial, group)
      ws.reduce_(partial)
      assert torch.equal(partial.view(torch.int16), expected.view(torch.int16))
      _assert_tp4_header_consistent(local, rank, group)
    del ws, slabs, handle
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    del local

    specs = [
      (3072, 512, "nvfp4", "all_reduce"),
      (2560, 1536, "nvfp4", "all_reduce"),
      (3072, 384, "bf16", "all_reduce"),
    ]
    session = gc_tp_mod.open_gc_tp_session(group, specs)
    assert len(session.bindings) == 3
    session_slab = session._ipc.local
    _check_tp4_custom_ops(session, session_slab, rank, group, device)
    _check_tp4_static_plans(rank, group, device)
    _assert_tp4_header_consistent(session_slab, rank, group)
    session.close()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)

    _check_tp4_rowparallel_variant(rank, group, device)
    _check_tp4_lazy_plan_under_skew(rank, group, device)
    _check_tp4_negative_requests(rank, group)

    if rank == 0:
      print("TP4 gc_tp NVFP4 4-GPU suite passed", flush=True)
  except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
  dist.destroy_process_group()
  faulthandler.cancel_dump_traceback_later()


@pytest.mark.skipif(not _tp4_sm120_ready(),
                    reason="Requires CUDA extension and 4 peer-accessible SM120 GPUs")
def test_qk03_tp4_nvfp4_overlap_suite(tmp_path: Path) -> None:
  torch.multiprocessing.spawn(_tp4_worker, args=(str(tmp_path), ), nprocs=4)
