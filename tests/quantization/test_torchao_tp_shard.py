"""Two-rank checks for TorchAO local-shard TP layers.

The quantized checkpoint path dequantizes before the TP plan, then re-quantizes each local shard.
These tests cover the layer contract directly: distribute the bf16 weight, replace it with a
quantized local shard, and verify the explicit collectives produce the same values as quantizing the
full weight.
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from torchao.prototype.mx_formats.inference_workflow import NVFP4WeightOnlyConfig
from torchao.quantization import quantize_

from cache_dit.quantization.shard import (install_sharded_linear, is_torchao_quantized_weight,
                                          resolve_local_weight)

pytestmark = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")


def _rel_error(out: torch.Tensor, ref: torch.Tensor) -> float:
  return ((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()


def _quantized_local(local_weight: torch.Tensor, local_bias):
  out_features, in_features = local_weight.shape
  module = nn.Linear(in_features, out_features, bias=local_bias is not None).cuda()
  with torch.no_grad():
    module.weight.copy_(local_weight)
    if local_bias is not None:
      module.bias.copy_(local_bias)
  quantize_(module, NVFP4WeightOnlyConfig())
  return module


def _run(rank: int, world_size: int) -> None:
  os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
  os.environ.setdefault("MASTER_PORT", "29591")
  dist.init_process_group("nccl", rank=rank, world_size=world_size)
  torch.cuda.set_device(rank)
  mesh = DeviceMesh("cuda", list(range(world_size)))

  for style, bias in ((ColwiseParallel(), False), (ColwiseParallel(), True),
                      (RowwiseParallel(), False), (RowwiseParallel(), True)):
    torch.manual_seed(0)
    module = nn.Linear(256, 256, bias=bias).cuda()
    with torch.no_grad():
      module.weight.normal_()
      if bias:
        module.bias.normal_()
    full_weight = module.weight.detach().clone()
    full_bias = module.bias.detach().clone() if bias else None

    reference = _quantized_local(full_weight, full_bias)
    parallelize_module(module, mesh, {"": style})
    local_weight, local_bias, spec = resolve_local_weight(module)
    local = _quantized_local(local_weight, local_bias)
    module.weight = nn.Parameter(local.weight.detach(), requires_grad=False)
    module.bias = nn.Parameter(local.bias.detach(), requires_grad=False) if bias else None
    module.in_features = local_weight.shape[1]
    module.out_features = local_weight.shape[0]
    install_sharded_linear(module, spec)

    x = torch.randn(8, 256, device="cuda")
    ref_out = reference(x)
    if spec.is_colwise:
      shard = 256 // world_size
      out = module(x)
      ref = ref_out[:, rank * shard:(rank + 1) * shard]
    else:
      shard = 256 // world_size
      out = module(x[:, rank * shard:(rank + 1) * shard].contiguous())
      ref = ref_out
    # Both sides are independent NVFP4 quantizations: TorchAO recomputes the per-shard scales, so
    # the shard's rounding noise (~0.1) is the floor here. A dropped all-reduce halves the rowwise
    # result (>= 0.4) and a dropped all-gather changes the shape, so both failures stay visible.
    rel = _rel_error(out, ref)
    assert rel < 0.2, f"{type(style).__name__} bias={bias}: rel={rel:.4f}"

  if rank == 0:
    print("torchao shard TP contract: ok")
  dist.destroy_process_group()


def test_torchao_local_shard_linear() -> None:
  world_size = 2
  torch.multiprocessing.spawn(_run, args=(world_size, ), nprocs=world_size, join=True)


def _run_bf16(rank: int, world_size: int) -> None:
  os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
  os.environ.setdefault("MASTER_PORT", "29593")
  dist.init_process_group("nccl", rank=rank, world_size=world_size)
  torch.cuda.set_device(rank)
  mesh = DeviceMesh("cuda", list(range(world_size)))
  from torch.distributed.tensor import Replicate

  cases = [
    (ColwiseParallel(), False, False),
    (ColwiseParallel(), True, False),
    (ColwiseParallel(output_layouts=Replicate()), False, False),
    (RowwiseParallel(), False, False),
    (RowwiseParallel(), True, False),
    (RowwiseParallel(input_layouts=Replicate()), True, True),
  ]
  for style, bias, _ in cases:
    torch.manual_seed(0)
    module = nn.Linear(256, 256, bias=bias).cuda()
    with torch.no_grad():
      module.weight.normal_()
      if bias:
        module.bias.normal_()
    full_weight = module.weight.detach().clone()
    full_bias = module.bias.detach().clone() if bias else None
    parallelize_module(module, mesh, {"": style})
    local_weight, local_bias, spec = resolve_local_weight(module)
    spec.input_replicate = bool(
      getattr(style, "input_layouts", None) and style.input_layouts[0].is_replicate())
    spec.output_replicate = bool(
      getattr(style, "output_layouts", None) and style.output_layouts[0].is_replicate())
    module.weight = nn.Parameter(local_weight, requires_grad=False)
    module.bias = nn.Parameter(local_bias, requires_grad=False) if bias else None
    module.in_features = local_weight.shape[1]
    module.out_features = local_weight.shape[0]
    install_sharded_linear(module, spec)

    x = torch.randn(8, 256, device="cuda")
    ref = torch.nn.functional.linear(x, full_weight, full_bias)
    if spec.is_colwise and not spec.output_replicate:
      chunk = 256 // world_size
      out = module(x)
      ref = ref[:, rank * chunk:(rank + 1) * chunk]
    elif spec.is_rowwise and not spec.input_replicate:
      chunk = 256 // world_size
      out = module(x[:, rank * chunk:(rank + 1) * chunk].contiguous())
    else:
      out = module(x)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)

  if rank == 0:
    print("bf16 local-shard TP layout: ok")
  dist.destroy_process_group()


def _run_excluded_bf16(rank: int, world_size: int) -> None:
  """A layer excluded from quantization keeps its bf16 shard, without any DTensor left."""

  from torch.distributed.tensor import DTensor, Replicate

  from cache_dit.quantization.torchao.quantize_ao import (_finalize_local_shards,
                                                          _localize_dtensor_linears)

  os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
  os.environ.setdefault("MASTER_PORT", "29595")
  dist.init_process_group("nccl", rank=rank, world_size=world_size)
  torch.cuda.set_device(rank)
  mesh = DeviceMesh("cuda", list(range(world_size)))

  torch.manual_seed(0)
  module = nn.Linear(256, 256, bias=True).cuda()
  with torch.no_grad():
    module.weight.normal_()
    module.bias.normal_()
  full_weight = module.weight.detach().clone()
  full_bias = module.bias.detach().clone()
  module._tp_layer_style_flags = {"": (False, True)}
  parallelize_module(module, mesh, {"": ColwiseParallel(output_layouts=Replicate())})

  localized = _localize_dtensor_linears(module)
  assert localized, "the sharded layer must be localized"
  _finalize_local_shards(localized)

  assert not isinstance(module.weight, DTensor)
  assert module.in_features == 256 and module.out_features == 256
  x = torch.randn(8, 256, device="cuda")
  torch.testing.assert_close(module(x), F.linear(x, full_weight, full_bias), rtol=1e-4, atol=1e-4)

  if rank == 0:
    print("excluded bf16 TP shard: ok")
  dist.destroy_process_group()


def test_excluded_layer_stays_a_plain_local_shard() -> None:
  torch.multiprocessing.spawn(_run_excluded_bf16, args=(2, ), nprocs=2, join=True)


def test_torchao_local_shard_bf16_exact() -> None:
  torch.multiprocessing.spawn(_run_bf16, args=(2, ), nprocs=2, join=True)


def _run_perrow_quantize_ao(rank: int, world_size: int) -> None:
  """quantize_ao + float8_per_row under TP localizes shards; no per-tensor fallback."""
  os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
  os.environ.setdefault("MASTER_PORT", "29621")
  dist.init_process_group("nccl", rank=rank, world_size=world_size)
  torch.cuda.set_device(rank)
  mesh = DeviceMesh("cuda", list(range(world_size)))

  from torch.distributed.tensor import DTensor

  from cache_dit.quantization.config import QuantizeConfig
  from cache_dit.quantization.torchao.quantize_ao import quantize_ao

  torch.manual_seed(0)
  N, K = 256, 256
  module = nn.Module()
  module.row = nn.Linear(K, N, bias=False).cuda().to(torch.bfloat16)
  module.col = nn.Linear(K, N, bias=False).cuda().to(torch.bfloat16)
  with torch.no_grad():
    module.row.weight.normal_()
    module.col.weight.normal_()
  full_row = module.row.weight.detach().clone()
  full_col = module.col.weight.detach().clone()

  parallelize_module(module, mesh, {"row": RowwiseParallel(), "col": ColwiseParallel()})
  # Mirrors what TensorParallelismPlanner.record_plans records for the default styles:
  # RowwiseParallel -> (False, True), ColwiseParallel -> (True, False).
  module._tp_layer_style_flags = {"row": (False, True), "col": (True, False)}
  module._rowwise_layers = ["row"]
  module._colwise_layers = ["col"]

  module = quantize_ao(
    module, QuantizeConfig(quant_type="float8_per_row", backend="torchao", regional_quantize=False))

  # Local-shard path took effect: the sharded weights were replaced by quantized contiguous
  # per-rank shards and the flag was cleared. Without the local-shard fix the weights stay
  # DTensors (the rowwise layout crashes torch._scaled_mm or silently skips quantization),
  # so the assertions below fail.
  assert not isinstance(module.row.weight, DTensor), "rowwise weight must be localized"
  assert not isinstance(module.col.weight, DTensor), "colwise weight must be localized"
  assert is_torchao_quantized_weight(module.row.weight), "rowwise weight must be quantized"
  assert is_torchao_quantized_weight(module.col.weight), "colwise weight must be quantized"
  assert getattr(module, "_cache_dit_requantize_shards", False) is False

  # Same input on every rank (CPU RNG) so the rowwise partial sums tile the full GEMM.
  gen = torch.Generator().manual_seed(42)
  x = torch.randn(8, K, generator=gen, dtype=torch.bfloat16).cuda()
  with torch.no_grad():
    out_row = module.row(x)
    out_col = module.col(x)
  chunk = N // world_size
  assert out_row.shape == (8, N), f"rowwise output {tuple(out_row.shape)}"
  assert out_col.shape == (8, chunk), f"colwise output {tuple(out_col.shape)}"

  # Rowwise all-reduce approximates the bf16 full linear; colwise keeps its output shard.
  # Per-row fp8 noise on N(0,1) weights is ~2-5%, so 0.1 is a loose-but-structural bound:
  # a dropped all-reduce or wrong sharding direction pushes rel far above it.
  ref_row = F.linear(x, full_row)
  ref_col = F.linear(x, full_col)[:, rank * chunk:(rank + 1) * chunk]
  rel_row = _rel_error(out_row, ref_row)
  rel_col = _rel_error(out_col, ref_col)
  assert rel_row < 0.1, f"rowwise TP per_row rel_err={rel_row:.4f}"
  assert rel_col < 0.1, f"colwise TP per_row rel_err={rel_col:.4f}"

  if rank == 0:
    print("torchao per_row TP local-shard quantize_ao: ok")
  dist.destroy_process_group()


def test_torchao_per_row_tp_local_shard() -> None:
  torch.multiprocessing.spawn(_run_perrow_quantize_ao, args=(2, ), nprocs=2, join=True)


def _run_nvfp4_quantize_ao(rank: int, world_size: int) -> None:
  """quantize_ao + nvfp4 under TP auto-localizes even without recorded style flags.

  NVFP4 has no per-tensor fallback, so the gate must keep its legacy unconditional
  auto-localize for modules lacking ``_tp_layer_style_flags`` (text encoders, native torch TP).
  """
  os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
  os.environ.setdefault("MASTER_PORT", "29623")
  dist.init_process_group("nccl", rank=rank, world_size=world_size)
  torch.cuda.set_device(rank)
  mesh = DeviceMesh("cuda", list(range(world_size)))

  from torch.distributed.tensor import DTensor

  from cache_dit.quantization.config import QuantizeConfig
  from cache_dit.quantization.torchao.quantize_ao import quantize_ao

  torch.manual_seed(0)
  N, K = 256, 256
  module = nn.Module()
  module.row = nn.Linear(K, N, bias=False).cuda().to(torch.bfloat16)
  with torch.no_grad():
    module.row.weight.normal_()
  full_row = module.row.weight.detach().clone()

  parallelize_module(module, mesh, {"row": RowwiseParallel()})
  # Deliberately no _tp_layer_style_flags: this is the flagless case the gate must still
  # localize for NVFP4.

  module = quantize_ao(
    module,
    QuantizeConfig(quant_type="nvfp4_weight_only", backend="torchao", regional_quantize=False))

  assert not isinstance(module.row.weight, DTensor), "nvfp4 weight must be localized"
  assert is_torchao_quantized_weight(module.row.weight), "nvfp4 weight must be quantized"

  gen = torch.Generator().manual_seed(42)
  x = torch.randn(8, K, generator=gen, dtype=torch.bfloat16).cuda()
  with torch.no_grad():
    out_row = module.row(x)
  assert out_row.shape == (8, N), f"rowwise output {tuple(out_row.shape)}"

  # NVFP4 4-bit noise on N(0,1) weights is larger than fp8 per-row; 0.3 stays far above the
  # noise floor while a dropped all-reduce (rel >= 0.4) or wrong sharding stays visible.
  ref_row = F.linear(x, full_row)
  rel_row = _rel_error(out_row, ref_row)
  assert rel_row < 0.3, f"nvfp4 TP rel_err={rel_row:.4f}"

  if rank == 0:
    print("torchao nvfp4 flagless TP auto-localize: ok")
  dist.destroy_process_group()


def test_torchao_nvfp4_tp_auto_localize_flagless() -> None:
  if torch.cuda.is_available() and torch.cuda.get_device_capability(0) < (10, 0):
    pytest.skip("NVFP4 requires Blackwell or newer GPUs (>=sm100)")
  torch.multiprocessing.spawn(_run_nvfp4_quantize_ao, args=(2, ), nprocs=2, join=True)
