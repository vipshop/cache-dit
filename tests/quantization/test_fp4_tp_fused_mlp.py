"""Two-GPU multi-rank tests for native TP NVFP4 fused-MLP passes."""

import faulthandler
import os
import sys
import traceback
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization import quantize

requires_native_fp4_tp2 = pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.device_count() < 2
  or torch.cuda.get_device_capability()[0] != 12 or not cuda_ext_is_available(),
  reason="native FP4 TP2 fused-MLP tests require two sm120 GPUs and the compiled extension",
)


class GELU(nn.Module):

  def __init__(self, proj: nn.Module) -> None:
    super().__init__()
    self.proj = proj
    self.approximate = "tanh"

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(self.proj(x), approximate=self.approximate)


class FeedForward(nn.Module):

  def __init__(self, fc1: nn.Module, fc2: nn.Module) -> None:
    super().__init__()
    self.net = nn.ModuleList([GELU(fc1), nn.Dropout(0.0), fc2])

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.net[2](self.net[0](hidden_states))


class GatedMLP(nn.Module):

  def __init__(self, proj: nn.Module, gate: nn.Module, out: nn.Module) -> None:
    super().__init__()
    self.proj = proj
    self.gate_layer = gate
    self.out = out
    self.activation_fn = nn.SiLU()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.out(self.activation_fn(self.gate_layer(x)) * self.proj(x))


class ParallelRoot(nn.Module):

  def __init__(self, ff: nn.Module) -> None:
    super().__init__()
    self.ff = ff

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.ff(x)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
  return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6))


def _assert_cross_rank_close(tensor: torch.Tensor, world_size: int, label: str) -> None:
  import torch.distributed as dist

  gathered = [torch.empty_like(tensor) for _ in range(world_size)]
  dist.all_gather(gathered, tensor.contiguous())
  for peer in gathered[1:]:
    max_diff = (gathered[0].float() - peer.float()).abs().max().item()
    assert max_diff <= 1e-3, (label, max_diff, _rel_l2(gathered[0], peer))


def _make_tp_module(
  kind: str,
  rt,
  rank: int,
  device: torch.device,
  base_weights: dict[str, torch.Tensor],
  *,
  sp: bool = False,
) -> nn.Module:
  from cache_dit.distributed.tensor_parallel import ActivationLayout
  from cache_dit.distributed.tensor_parallel import ColumnParallelLinear
  from cache_dit.distributed.tensor_parallel import LinearShardSpec
  from cache_dit.distributed.tensor_parallel import RowParallelLinear

  in_layout = "shard_seq" if sp else "replicate"
  out_layout = "shard_seq" if sp else "replicate"

  def _col(weight: torch.Tensor) -> ColumnParallelLinear:
    shell = ColumnParallelLinear(
      nn.Linear(256, 256, bias=False, dtype=torch.bfloat16, device=device),
      rt,
      LinearShardSpec(mode="colwise", full_in_features=256, full_out_features=512),
      ActivationLayout(in_layout, "shard_last"),
    )
    with torch.no_grad():
      shell.linear.weight.copy_(weight[rank * 256:(rank + 1) * 256].to(device=device))
    return shell

  def _row(weight: torch.Tensor, bias: torch.Tensor) -> RowParallelLinear:
    shell = RowParallelLinear(
      nn.Linear(256, 256, bias=False, dtype=torch.bfloat16, device=device),
      rt,
      LinearShardSpec(mode="rowwise", full_in_features=512, full_out_features=256),
      ActivationLayout("shard_last", out_layout),
      bias=nn.Parameter(bias.to(device=device).clone(), requires_grad=False),
    )
    with torch.no_grad():
      shell.linear.weight.copy_(weight[:,
                                       rank * 256:(rank + 1) * 256].contiguous().to(device=device))
    return shell

  up = _col(base_weights["up"])
  down = _row(base_weights["down"], base_weights["down_bias"])
  if kind == "gelu":
    return ParallelRoot(FeedForward(up, down).eval()).eval()
  gate = _col(base_weights["gate"])
  return ParallelRoot(GatedMLP(up, gate, down).eval()).eval()


@torch.no_grad()
def _fp4_tp_fused_worker(rank: int, world_size: int, rdzv_dir: str) -> None:
  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import TPGroupRuntime
  from cache_dit.distributed.tensor_parallel import collectives as tp_collectives
  from cache_dit.distributed.tp_overlap import enable_tp_overlap
  from cache_dit.distributed.tp_overlap import release_tp_overlap

  faulthandler.dump_traceback_later(300, exit=True)
  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  dist.init_process_group(
    "nccl",
    init_method=(Path(rdzv_dir) / "rdzv").as_uri(),
    rank=rank,
    world_size=world_size,
    device_id=device,
    timeout=timedelta(minutes=5),
  )
  try:
    rt = TPGroupRuntime(dist.group.WORLD)
    torch.manual_seed(4321)
    base_weights = {
      "up": torch.randn(512, 256, dtype=torch.bfloat16),
      "gate": torch.randn(512, 256, dtype=torch.bfloat16),
      "down": torch.randn(256, 512, dtype=torch.bfloat16),
      "down_bias": torch.randn(256, dtype=torch.bfloat16),
    }
    gen = torch.Generator(device="cpu").manual_seed(12345)
    x = torch.randn(2, 16, 256, generator=gen).to(device=device, dtype=torch.bfloat16)

    for kind in ("gelu", "swiglu"):
      plain = _make_tp_module(kind, rt, rank, device, base_weights)
      fused = _make_tp_module(kind, rt, rank, device, base_weights)
      quantize(
        plain,
        QuantizeConfig(quant_type="nvfp4",
                       backend="cache_dit",
                       regional_quantize=False,
                       fp4_fused_mlp=False),
      )
      quantize(
        fused,
        QuantizeConfig(quant_type="nvfp4",
                       backend="cache_dit",
                       regional_quantize=False,
                       fp4_fused_mlp=True),
      )
      expected_key = "gelu_mlp" if kind == "gelu" else "swiglu"
      assert fused._fp4_fused_mlp_targets[expected_key] == 1, fused._fp4_fused_mlp_targets
      assert not hasattr(plain, "_fp4_fused_mlp_targets")

      plain_out = plain(x)
      with patch.object(tp_collectives, "all_reduce_sum",
                        wraps=tp_collectives.all_reduce_sum) as spy_ar:
        fused_out = fused(x)
      assert spy_ar.call_count >= 1, f"{kind}: non-overlap fused path skipped all-reduce"
      assert fused_out.shape == x.shape and torch.isfinite(fused_out).all()
      rel = _rel_l2(fused_out, plain_out)
      assert rel < 2e-3, f"{kind}: fused vs unfused rel_l2={rel}"
      _assert_cross_rank_close(fused_out, world_size, f"{kind}-fused")
      _assert_cross_rank_close(plain_out, world_size, f"{kind}-plain")

      overlap = _make_tp_module(kind, rt, rank, device, base_weights)
      quantize(
        overlap,
        QuantizeConfig(quant_type="nvfp4",
                       backend="cache_dit",
                       regional_quantize=False,
                       fp4_fused_mlp=True),
      )
      overlap._is_parallelized = True
      try:
        with patch.object(tp_collectives, "all_reduce_sum",
                          wraps=tp_collectives.all_reduce_sum) as spy_overlap_ar:
          enable_tp_overlap([overlap])
          overlap_out = overlap(x)
          assert spy_overlap_ar.call_count == 0, (
            f"{kind}: overlap fused path fell back to all_reduce_sum")
        rel_overlap = _rel_l2(overlap_out, fused_out)
        assert rel_overlap < 2e-3, f"{kind}: overlap vs non-overlap rel_l2={rel_overlap}"
        _assert_cross_rank_close(overlap_out, world_size, f"{kind}-overlap")
      finally:
        release_tp_overlap(overlap)

    # 2D sequence-parallel (no tp_overlap): leading_shape must come from up(x), not x.
    rt.set_active_geometry(2, 32)
    sp_plain = _make_tp_module("swiglu", rt, rank, device, base_weights, sp=True)
    sp_fused = _make_tp_module("swiglu", rt, rank, device, base_weights, sp=True)
    quantize(
      sp_plain,
      QuantizeConfig(quant_type="nvfp4",
                     backend="cache_dit",
                     regional_quantize=False,
                     fp4_fused_mlp=False),
    )
    quantize(
      sp_fused,
      QuantizeConfig(quant_type="nvfp4",
                     backend="cache_dit",
                     regional_quantize=False,
                     fp4_fused_mlp=True),
    )
    assert sp_fused._fp4_fused_mlp_targets["swiglu"] == 1, sp_fused._fp4_fused_mlp_targets
    gen_sp = torch.Generator(device="cpu").manual_seed(54321)
    x_sp = torch.randn(2, 32, 256, generator=gen_sp).to(device=device, dtype=torch.bfloat16)
    x_local = x_sp[:, rank * 16:(rank + 1) * 16].contiguous()
    sp_plain_out = sp_plain(x_local)
    sp_fused_out = sp_fused(x_local)
    assert sp_fused_out.shape == (2, 16, 256), sp_fused_out.shape
    rel_sp = _rel_l2(sp_fused_out, sp_plain_out)
    assert rel_sp < 2e-3, f"sp fused vs unfused rel_l2={rel_sp}"
    assert torch.isfinite(sp_fused_out).all()
    rt.clear_active_geometry()

    dist.barrier()
  except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
  finally:
    if dist.is_initialized():
      dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()


@requires_native_fp4_tp2
def test_native_fp4_fused_mlp_native_tp_two_gpu(tmp_path) -> None:
  import torch.multiprocessing as mp

  rdzv_dir = tmp_path / "rdzv"
  rdzv_dir.mkdir()
  mp.spawn(
    _fp4_tp_fused_worker,
    args=(2, str(rdzv_dir)),
    nprocs=2,
    join=True,
  )
