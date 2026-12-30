"""CPU and two-rank GPU checks for zero-DTensor TP layers with TorchAO quantization."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel
from torchao.prototype.mx_formats.inference_workflow import NVFP4WeightOnlyConfig
from torchao.quantization import quantize_

from cache_dit.distributed.tensor_parallel import (
  ActivationLayout,
  ColumnParallelLinear,
  LinearShardSpec,
  RowParallelLinear,
  TPGroupRuntime,
  TensorParallelLinear,
  parallelize_module,
)
from cache_dit.quantization.config import QuantizeConfig
from cache_dit.quantization.shard import is_torchao_quantized_weight
from cache_dit.quantization.torchao.quantize_ao import quantize_ao

_NEEDS_2_GPUS = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")


def _rel_error(out: torch.Tensor, ref: torch.Tensor) -> float:
  return ((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()


def test_torchao_tp_linear_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
  """TorchAO accepts bias=True TP per-row layers, honors source exclusions, and guards SP."""
  from cache_dit.platforms import current_platform
  from cache_dit.quantization.torchao.quantize_ao import (
    QuantizeAOContext,
    _basic_filter_fn,
    _check_tp_sp_per_tensor_guard,
  )

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  runtime = TPGroupRuntime(SimpleNamespace(group_name="tp"))

  ao_mod = nn.Module()
  ao_mod.to_qkv = ColumnParallelLinear(
    nn.Linear(16, 24, bias=True, dtype=torch.bfloat16),
    runtime,
    LinearShardSpec(mode="colwise"),
    ActivationLayout("shard_seq", "shard_last"),
    source_layer_names=("to_q", "to_k", "to_v"),
  )
  ao_mod.proj = RowParallelLinear(
    nn.Linear(8, 16, bias=True, dtype=torch.bfloat16),
    runtime,
    LinearShardSpec(mode="rowwise"),
    ActivationLayout("shard_last", "shard_seq"),
  )
  monkeypatch.setattr(current_platform, "get_device_capability", lambda: (12, 0))
  qcfg = QuantizeConfig(quant_type="float8_per_row", regional_quantize=False)
  ctx = QuantizeAOContext.from_config(qcfg, ao_mod)
  assert ctx.get_exclude_name("proj.linear", ao_mod.proj.linear) is None
  assert _basic_filter_fn(ao_mod.to_qkv.linear, "to_qkv.linear", ctx) is True
  assert _basic_filter_fn(ao_mod.proj.linear, "proj.linear", ctx) is True

  ao_mod.to_qkv.linear._is_inner_quantized = False
  excl_ctx = QuantizeAOContext.from_config(
    QuantizeConfig(quant_type="float8_per_row", regional_quantize=False, exclude_layers=["to_q"]),
    ao_mod,
  )
  assert _basic_filter_fn(ao_mod.to_qkv.linear, "to_qkv.linear", excl_ctx) is False

  with pytest.raises(ValueError, match="float8_per_tensor"):
    _check_tp_sp_per_tensor_guard(
      ao_mod,
      QuantizeConfig(quant_type="float8_per_row",
                     regional_quantize=False,
                     precision_plan={"to_q": "float8_per_tensor"}),
    )

  # precision_plan may also name the wrapped local nn.Linear, which has to reach the same guard.
  with pytest.raises(ValueError, match="float8_per_tensor"):
    _check_tp_sp_per_tensor_guard(
      ao_mod,
      QuantizeConfig(quant_type="float8_per_row",
                     regional_quantize=False,
                     precision_plan={"to_qkv.linear": "float8_per_tensor"}),
    )

  # TP text encoder sharing ParallelismConfig(tp_sequence_parallel=True) has no SP layers and
  # must remain eligible for TorchAO float8_per_tensor.
  te_mod = nn.Module()
  te_mod.proj = ColumnParallelLinear(
    nn.Linear(16, 16, dtype=torch.bfloat16),
    runtime,
    LinearShardSpec(mode="colwise"),
    ActivationLayout("replicate", "shard_last"),
  )
  te_mod._parallelized_component = "text_encoder"
  te_mod._parallelism_config = SimpleNamespace(tp_sequence_parallel=True)
  _check_tp_sp_per_tensor_guard(
    te_mod, QuantizeConfig(quant_type="float8_per_tensor", regional_quantize=False))


def _run_tp_torchao_suite(rank: int, world_size: int) -> None:
  os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
  os.environ.setdefault("MASTER_PORT", "29591")
  dist.init_process_group("nccl", rank=rank, world_size=world_size)
  torch.cuda.set_device(rank)
  mesh = DeviceMesh("cuda", list(range(world_size)))
  chunk = 256 // world_size

  try:
    # 1. Exact BF16 TP layouts and manual NVFP4 local-shard quantization across col/row/bias.
    cases = (
      (ColwiseParallel(), False, True),
      (ColwiseParallel(), True, True),
      (ColwiseParallel(output_layouts=Replicate()), False, False),
      (RowwiseParallel(), False, True),
      (RowwiseParallel(), True, True),
      (RowwiseParallel(input_layouts=Replicate()), True, False),
    )
    for style, bias, check_nvfp4 in cases:
      torch.manual_seed(0)
      holder = nn.Module()
      holder.fc = nn.Linear(256, 256, bias=bias).cuda()
      with torch.no_grad():
        holder.fc.weight.normal_()
        if bias:
          holder.fc.bias.normal_()
      full_w = holder.fc.weight.detach().clone()
      full_b = holder.fc.bias.detach().clone() if bias else None
      parallelize_module(holder, mesh, {"fc": style})
      assert isinstance(holder.fc, TensorParallelLinear)

      x = torch.randn(8, 256, device="cuda")
      is_col = isinstance(style, ColwiseParallel)
      out_layouts = getattr(style, "output_layouts", None)
      in_layouts = getattr(style, "input_layouts", None)
      out_rep = bool(out_layouts and out_layouts[0].is_replicate())
      in_rep = bool(in_layouts and in_layouts[0].is_replicate())
      inp = x[:, rank * chunk:(rank + 1) * chunk].contiguous() if not is_col and not in_rep else x

      ref = F.linear(x, full_w, full_b)
      if is_col and not out_rep:
        ref = ref[:, rank * chunk:(rank + 1) * chunk]
      torch.testing.assert_close(holder.fc(inp), ref, rtol=1e-4, atol=1e-4)

      if not check_nvfp4:
        continue
      ref_mod = nn.Linear(256, 256, bias=bias).cuda()
      with torch.no_grad():
        ref_mod.weight.copy_(full_w)
        if bias:
          ref_mod.bias.copy_(full_b)
      quantize_(ref_mod, NVFP4WeightOnlyConfig())
      quantize_(holder.fc.linear, NVFP4WeightOnlyConfig())
      ref_q = ref_mod(x)[:, rank * chunk:(rank + 1) * chunk] if is_col else ref_mod(x)
      assert _rel_error(holder.fc(inp), ref_q) < 0.2

    # 2. quantize_ao end-to-end on TensorParallelLinear for float8_per_row and nvfp4_weight_only.
    for quant_type, tol in (("float8_per_row", 0.1), ("nvfp4_weight_only", 0.3)):
      if quant_type.startswith("nvfp4") and torch.cuda.get_device_capability(0) < (10, 0):
        continue
      torch.manual_seed(0)
      module = nn.Module()
      module.row = nn.Linear(256, 256, bias=False).cuda().to(torch.bfloat16)
      module.col = nn.Linear(256, 256, bias=False).cuda().to(torch.bfloat16)
      with torch.no_grad():
        module.row.weight.normal_()
        module.col.weight.normal_()
      full_row = module.row.weight.detach().clone()
      full_col = module.col.weight.detach().clone()

      parallelize_module(
        module,
        mesh,
        {
          "row": RowwiseParallel(input_layouts=Replicate()),
          "col": ColwiseParallel()
        },
      )
      module = quantize_ao(
        module, QuantizeConfig(quant_type=quant_type, backend="torchao", regional_quantize=False))
      assert is_torchao_quantized_weight(module.row.linear.weight)
      assert is_torchao_quantized_weight(module.col.linear.weight)

      x = torch.randn(8, 256, generator=torch.Generator().manual_seed(42),
                      dtype=torch.bfloat16).cuda()
      with torch.no_grad():
        out_row, out_col = module.row(x), module.col(x)
      assert out_row.shape == (8, 256) and out_col.shape == (8, chunk)
      assert _rel_error(out_row, F.linear(x, full_row)) < tol
      assert _rel_error(out_col, F.linear(x, full_col)[:, rank * chunk:(rank + 1) * chunk]) < tol
  finally:
    dist.destroy_process_group()


@_NEEDS_2_GPUS
def test_torchao_tp_shard_suite() -> None:
  torch.multiprocessing.spawn(_run_tp_torchao_suite, args=(2, ), nprocs=2, join=True)


def _run_excluded_bf16(rank: int, world_size: int) -> None:
  """A layer excluded from quantization keeps its bf16 shard, without any DTensor left."""
  from torch.distributed.tensor import DTensor

  from cache_dit.distributed.tensor_parallel.sharding import use_legacy_dtensor_tp
  from cache_dit.quantization.torchao.quantize_ao import (_finalize_local_shards,
                                                          _localize_dtensor_linears)

  os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
  os.environ.setdefault("MASTER_PORT", "29595")
  dist.init_process_group("nccl", rank=rank, world_size=world_size)
  torch.cuda.set_device(rank)
  mesh = DeviceMesh("cuda", list(range(world_size)))

  torch.manual_seed(0)
  holder = nn.Module()
  holder.fc = nn.Linear(256, 256, bias=True).cuda()
  with torch.no_grad():
    holder.fc.weight.normal_()
    holder.fc.bias.normal_()
  full_weight = holder.fc.weight.detach().clone()
  full_bias = holder.fc.bias.detach().clone()
  holder._tp_layer_style_flags = {"fc": (False, True)}
  with use_legacy_dtensor_tp():
    parallelize_module(holder, mesh, {"fc": ColwiseParallel(output_layouts=Replicate())})

  localized = _localize_dtensor_linears(holder)
  assert localized, "the sharded layer must be localized"
  _finalize_local_shards(localized)

  assert not isinstance(holder.fc.weight, DTensor)
  assert holder.fc.in_features == 256 and holder.fc.out_features == 256
  x = torch.randn(8, 256, device="cuda")
  torch.testing.assert_close(holder.fc(x),
                             F.linear(x, full_weight, full_bias),
                             rtol=1e-4,
                             atol=1e-4)

  if rank == 0:
    print("excluded bf16 TP shard: ok")
  dist.destroy_process_group()


@_NEEDS_2_GPUS
def test_excluded_layer_stays_a_plain_local_shard() -> None:
  torch.multiprocessing.spawn(_run_excluded_bf16, args=(2, ), nprocs=2, join=True)


def _run_perrow_quantize_ao(rank: int, world_size: int) -> None:
  """quantize_ao + float8_per_row under TP localizes shards; no per-tensor fallback."""
  os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
  os.environ.setdefault("MASTER_PORT", "29621")
  dist.init_process_group("nccl", rank=rank, world_size=world_size)
  torch.cuda.set_device(rank)
  mesh = DeviceMesh("cuda", list(range(world_size)))

  from torch.distributed.tensor import DTensor

  from cache_dit.distributed.tensor_parallel.sharding import use_legacy_dtensor_tp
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

  with use_legacy_dtensor_tp():
    parallelize_module(module, mesh, {"row": RowwiseParallel(), "col": ColwiseParallel()})
  module._tp_layer_style_flags = {"row": (False, True), "col": (True, False)}
  module._rowwise_layers = ["row"]
  module._colwise_layers = ["col"]

  module = quantize_ao(
    module, QuantizeConfig(quant_type="float8_per_row", backend="torchao", regional_quantize=False))

  assert not isinstance(module.row.weight, DTensor), "rowwise weight must be localized"
  assert not isinstance(module.col.weight, DTensor), "colwise weight must be localized"
  assert is_torchao_quantized_weight(module.row.weight), "rowwise weight must be quantized"
  assert is_torchao_quantized_weight(module.col.weight), "colwise weight must be quantized"
  assert getattr(module, "_cache_dit_requantize_shards", False) is False

  gen = torch.Generator().manual_seed(42)
  x = torch.randn(8, K, generator=gen, dtype=torch.bfloat16).cuda()
  with torch.no_grad():
    out_row = module.row(x)
    out_col = module.col(x)
  chunk = N // world_size
  assert out_row.shape == (8, N), f"rowwise output {tuple(out_row.shape)}"
  assert out_col.shape == (8, chunk), f"colwise output {tuple(out_col.shape)}"

  ref_row = F.linear(x, full_row)
  ref_col = F.linear(x, full_col)[:, rank * chunk:(rank + 1) * chunk]
  rel_row = _rel_error(out_row, ref_row)
  rel_col = _rel_error(out_col, ref_col)
  assert rel_row < 0.1, f"rowwise TP per_row rel_err={rel_row:.4f}"
  assert rel_col < 0.1, f"colwise TP per_row rel_err={rel_col:.4f}"

  if rank == 0:
    print("torchao per_row TP local-shard quantize_ao: ok")
  dist.destroy_process_group()


@_NEEDS_2_GPUS
def test_torchao_per_row_tp_local_shard() -> None:
  torch.multiprocessing.spawn(_run_perrow_quantize_ao, args=(2, ), nprocs=2, join=True)


def _run_nvfp4_quantize_ao(rank: int, world_size: int) -> None:
  """quantize_ao + nvfp4 under TP auto-localizes even without recorded style flags."""
  os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
  os.environ.setdefault("MASTER_PORT", "29623")
  dist.init_process_group("nccl", rank=rank, world_size=world_size)
  torch.cuda.set_device(rank)
  mesh = DeviceMesh("cuda", list(range(world_size)))

  from torch.distributed.tensor import DTensor

  from cache_dit.distributed.tensor_parallel.sharding import use_legacy_dtensor_tp
  from cache_dit.quantization.config import QuantizeConfig
  from cache_dit.quantization.torchao.quantize_ao import quantize_ao

  torch.manual_seed(0)
  N, K = 256, 256
  module = nn.Module()
  module.row = nn.Linear(K, N, bias=False).cuda().to(torch.bfloat16)
  with torch.no_grad():
    module.row.weight.normal_()
  full_row = module.row.weight.detach().clone()

  with use_legacy_dtensor_tp():
    parallelize_module(module, mesh, {"row": RowwiseParallel()})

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
  ref_row = F.linear(x, full_row)
  rel_row = _rel_error(out_row, ref_row)
  assert rel_row < 0.3, f"nvfp4 TP rel_err={rel_row:.4f}"

  if rank == 0:
    print("torchao nvfp4 flagless TP auto-localize: ok")
  dist.destroy_process_group()


def test_torchao_nvfp4_tp_auto_localize_flagless() -> None:
  if torch.cuda.device_count() < 2:
    pytest.skip("needs two GPUs")
  if torch.cuda.is_available() and torch.cuda.get_device_capability(0) < (10, 0):
    pytest.skip("NVFP4 requires Blackwell or newer GPUs (>=sm100)")
  torch.multiprocessing.spawn(_run_nvfp4_quantize_ao, args=(2, ), nprocs=2, join=True)


def test_all_rank_local_weight_shapes_vocabularies() -> None:
  from cache_dit.quantization.torchao.quantize_ao import _all_rank_local_weight_shapes

  assert _all_rank_local_weight_shapes(64, 50, 3, "row") == ((64, 17), (64, 17), (64, 16))
  assert _all_rank_local_weight_shapes(64, 50, 3, "rowwise") == ((64, 17), (64, 17), (64, 16))
  assert _all_rank_local_weight_shapes(50, 64, 3, "col") == ((17, 64), (17, 64), (16, 64))
  assert _all_rank_local_weight_shapes(50, 64, 3, "colwise") == ((17, 64), (17, 64), (16, 64))
  assert _all_rank_local_weight_shapes(50, 64, 3, "embedding_colwise")[2] == (16, 64)
  assert _all_rank_local_weight_shapes(64, 50, 2, "replicate") == ((64, 50), (64, 50))


def test_basic_filter_shape_skip_is_rank_uniform(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch.distributed as dist

  from cache_dit.platforms import current_platform
  from cache_dit.quantization.torchao.quantize_ao import (
    QuantizeAOContext,
    _all_rank_local_weight_shapes,
    _basic_filter_fn,
  )

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 3)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  monkeypatch.setattr(current_platform, "get_device_capability", lambda: (12, 0))

  m = nn.Linear(32, 17, bias=False)
  holder = nn.Module()
  holder.lin = m

  nvfp4_ctx = QuantizeAOContext.from_config(
    QuantizeConfig(quant_type="nvfp4_weight_only", regional_quantize=False, exclude_layers=[]),
    holder)
  nvfp4_ctx.tp_local_weight_shapes[id(m)] = _all_rank_local_weight_shapes(32, 50, 3, "rowwise")
  results = []
  for local_k in (17, 16):
    m.weight = nn.Parameter(torch.zeros(32, local_k), requires_grad=False)
    results.append(_basic_filter_fn(m, "lin", nvfp4_ctx))
  assert results == [False, False]
  m._is_inner_quantized = False

  fp8_ctx = QuantizeAOContext.from_config(
    QuantizeConfig(quant_type="float8_per_block", regional_quantize=False, exclude_layers=[]),
    holder)
  fp8_ctx.tp_local_weight_shapes[id(m)] = _all_rank_local_weight_shapes(128, 255, 2, "rowwise")
  fp8_results = []
  for local_k in (128, 127):
    m.weight = nn.Parameter(torch.zeros(128, local_k), requires_grad=False)
    m._is_inner_quantized = False
    fp8_results.append(_basic_filter_fn(m, "lin", fp8_ctx))
  assert fp8_results == [False, False]

  # Control: all ranks aligned -> all ranks quantize.
  aligned_ctx = QuantizeAOContext.from_config(
    QuantizeConfig(quant_type="nvfp4_weight_only", regional_quantize=False, exclude_layers=[]),
    holder)
  aligned_ctx.tp_local_weight_shapes[id(m)] = _all_rank_local_weight_shapes(128, 64, 2, "rowwise")
  m.weight = nn.Parameter(torch.zeros(128, 32), requires_grad=False)
  m._is_inner_quantized = False
  assert _basic_filter_fn(m, "lin", aligned_ctx) is True
