"""Guards for lossless packed native FP8/NVFP4 TP re-sharding.

CPU tests build packed tensors offline (``_pack_four_over_six`` and ``fp8_quantize_torch`` are
bit-identical to the CUDA quantizers) and verify that direct packed slicing reproduces the global
quantized layer slice exactly while the legacy dequantize + local re-quantize path drifts on
heteroscedastic weights. GPU tests (L2) run in separate 2-rank suites at the end of this file.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import cache_dit.quantization.fp4.linear as fp4_linear_mod
import cache_dit.quantization.fp8.linear as fp8_linear_mod
import cache_dit.quantization.native_shard as native_shard_mod
import cache_dit.quantization.shard as shard_mod
from cache_dit.distributed.tensor_parallel import ActivationLayout
from cache_dit.distributed.tensor_parallel import ColumnParallelLinear
from cache_dit.distributed.tensor_parallel import LinearShardSpec
from cache_dit.distributed.tensor_parallel import RowParallelLinear
from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds


def _hetero_weight(rows: int, cols: int, *, seed: int, split_dim: int) -> torch.Tensor:
  generator = torch.Generator().manual_seed(seed)
  weight = torch.randn((rows, cols), generator=generator, dtype=torch.bfloat16)
  if split_dim == 0:
    weight[:rows // 2] *= 10.0
    weight[rows // 2:] *= 0.1
  else:
    weight[:, :cols // 2] *= 10.0
    weight[:, cols // 2:] *= 0.1
  return weight


def _round_up(size: int, multiple: int) -> int:
  return ((size + multiple - 1) // multiple) * multiple


def _make_nvfp4(weight: torch.Tensor,
                *,
                weight_only: bool = False,
                bias: torch.Tensor | None = None) -> nn.Module:
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear
  from cache_dit.quantization.fp4.packing import _pack_four_over_six

  out_features, in_features = weight.shape
  cls = NVFP4WeightOnlyLinear if weight_only else NVFP4Linear
  module = cls(in_features, out_features, bias=bias is not None, device=weight.device)
  padded = F.pad(
    weight.to(torch.bfloat16),
    (0, module.quantized_in_features - in_features, 0,
     module.quantized_out_features - out_features),
  )
  qweight, wscales, wglobal = _pack_four_over_six(padded)
  with torch.no_grad():
    module.qweight.copy_(qweight)
    module.wscales.copy_(wscales)
    module.wglobal_scales.copy_(wglobal)
    if bias is not None:
      module.bias.data.zero_()
      module.bias.data[:out_features].copy_(bias.to(torch.bfloat16))
  module._is_inner_quantized = True
  module.mark_native_buffers_ready()
  return module


def _make_fp8(weight: torch.Tensor,
              *,
              mode: str = "per_row",
              weight_only: bool = False,
              bias: torch.Tensor | None = None) -> nn.Module:
  from cache_dit.kernels.fp8 import fp8_quantize_torch
  from cache_dit.quantization.fp8.linear import QW8A8Linear
  from cache_dit.quantization.fp8.linear import QW8A16Linear

  out_features, in_features = weight.shape
  cls = QW8A16Linear if weight_only else QW8A8Linear
  module = cls(in_features,
               out_features,
               mode="per_row" if weight_only else mode,
               bias=bias is not None,
               device=weight.device)
  padded = F.pad(
    weight.to(torch.bfloat16),
    (0, module.quantized_in_features - in_features, 0,
     module.quantized_out_features - out_features),
  )
  qweight, wscales = fp8_quantize_torch(padded, mode=module.mode, is_weight=True)
  with torch.no_grad():
    module.qweight.copy_(qweight)
    module.wscales.copy_(wscales)
    if bias is not None:
      module.bias.data.zero_()
      module.bias.data[:out_features].copy_(bias.to(torch.bfloat16))
  module._is_inner_quantized = True
  module.mark_native_buffers_ready()
  return module


@pytest.fixture
def cpu_native_packers(monkeypatch: pytest.MonkeyPatch):
  from cache_dit.kernels.fp8 import fp8_quantize_torch
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.packing import _pack_four_over_six
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  def _pack(weight: torch.Tensor, weight_scale_search: str = "rtn"):
    del weight_scale_search
    return _pack_four_over_six(weight)

  monkeypatch.setattr(fp4_linear_mod, "pack_nvfp4_weight", _pack)
  monkeypatch.setattr(fp8_linear_mod, "fp8_quantize", fp8_quantize_torch)

  fp4_orig = NVFP4Linear.from_linear.__func__

  def _fp4_cpu_from_linear(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    if quantize_device is None:
      quantize_device = linear.weight.device
    return fp4_orig(cls,
                    linear,
                    quantize_device=quantize_device,
                    weight_scale_search=weight_scale_search)

  fp8_orig = QW8A8Linear.from_linear.__func__

  def _fp8_cpu_from_linear(cls, linear, mode, *, quantize_device=None):
    if quantize_device is None:
      quantize_device = linear.weight.device
    return fp8_orig(cls, linear, mode, quantize_device=quantize_device)

  monkeypatch.setattr(NVFP4Linear, "from_linear", classmethod(_fp4_cpu_from_linear))
  monkeypatch.setattr(QW8A8Linear, "from_linear", classmethod(_fp8_cpu_from_linear))
  return _pack_four_over_six


def _tail_module(layer: nn.Module) -> nn.Module:
  root = nn.Module()
  root.proj = layer
  return root


def _native_tp_root(root: nn.Module, path: str, slice_mode: str, rank: int) -> nn.Module:
  dense = getattr(root, path)
  kind = dense._cache_dit_native_kind
  mode = dense._cache_dit_native_mode
  weight = dense.weight.detach()
  bias = dense.bias.detach() if dense.bias is not None else None
  runtime = SimpleNamespace(tp_size=2, tp_rank=rank, tp_group=None)
  if slice_mode == "colwise":
    start, length = local_chunk_bounds(weight.shape[0], 2, rank)
    local_w = weight[start:start + length].contiguous()
    local_b = None if bias is None else bias[start:start + length].contiguous()
    inner = nn.Linear(local_w.shape[1], local_w.shape[0], bias=False, dtype=torch.bfloat16)
    inner.weight = nn.Parameter(local_w, requires_grad=False)
    if local_b is not None:
      inner.bias = nn.Parameter(local_b, requires_grad=False)
    wrapper = ColumnParallelLinear(
      inner,
      runtime,
      LinearShardSpec(mode="colwise",
                      full_in_features=weight.shape[1],
                      full_out_features=weight.shape[0]),
      ActivationLayout("replicate", "shard_last"),
    )
  else:
    start, length = local_chunk_bounds(weight.shape[1], 2, rank)
    local_w = weight[:, start:start + length].contiguous()
    local_b = None if bias is None else bias.contiguous()
    inner = nn.Linear(local_w.shape[1], local_w.shape[0], bias=False, dtype=torch.bfloat16)
    inner.weight = nn.Parameter(local_w, requires_grad=False)
    wrapper = RowParallelLinear(
      inner,
      runtime,
      LinearShardSpec(mode="rowwise",
                      full_in_features=weight.shape[1],
                      full_out_features=weight.shape[0]),
      ActivationLayout("shard_last", "replicate"),
      bias=local_b,
    )
  wrapper._cache_dit_native_kind = kind
  wrapper._cache_dit_native_mode = mode
  setattr(root, path, wrapper)
  return root


def _reference_nvfp4_slice(global_layer: nn.Module, slice_mode: str, rank: int):
  from cache_dit.quantization.fp4.linear import _scale_shape
  from cache_dit.quantization.svdquant.packing import swizzle_fp4_scales
  from cache_dit.quantization.svdquant.packing import unswizzle_fp4_scales

  out_features = global_layer.out_features
  in_features = global_layer.in_features
  n_pad = global_layer.quantized_out_features
  k_pad = global_layer.quantized_in_features
  groups = k_pad // 16
  row_major = unswizzle_fp4_scales(global_layer.wscales.contiguous().view(torch.uint8).reshape(-1),
                                   n_pad, groups).view(torch.uint8)
  q_bytes = global_layer.qweight.contiguous().view(torch.uint8)
  if slice_mode == "colwise":
    out_start, out_len = local_chunk_bounds(out_features, 2, rank)
    in_start, in_len = 0, in_features
  else:
    out_start, out_len = 0, out_features
    in_start, in_len = local_chunk_bounds(in_features, 2, rank)
  local_out = _round_up(out_len, 128)
  local_in = _round_up(in_len, 256)
  local_groups = local_in // 16
  scales = torch.zeros((local_out, local_groups), dtype=torch.uint8)
  copy_groups = min(local_groups, groups - in_start // 16)
  scales[:out_len, :copy_groups] = row_major[out_start:out_start + out_len,
                                             in_start // 16:in_start // 16 + copy_groups]
  local_wscales = swizzle_fp4_scales(scales.view(torch.float8_e4m3fn)).view(
    torch.float8_e4m3fn).reshape(_scale_shape(local_out, local_in))
  local_q = torch.zeros((local_out, local_in // 2), dtype=torch.uint8)
  copy_bytes = min((in_len + 1) // 2, local_in // 2, q_bytes.shape[1] - in_start // 2)
  local_q[:out_len, :copy_bytes] = q_bytes[out_start:out_start + out_len,
                                           in_start // 2:in_start // 2 + copy_bytes]
  local_global = torch.zeros((local_out, ), dtype=torch.float32)
  local_global[:out_len] = global_layer.wglobal_scales[out_start:out_start + out_len]
  return local_out, local_in, local_q.view(torch.float4_e2m1fn_x2), local_wscales, local_global


def _reference_fp8_slice(global_layer: nn.Module, slice_mode: str, rank: int):
  out_features = global_layer.out_features
  in_features = global_layer.in_features
  if slice_mode == "colwise":
    out_start, out_len = local_chunk_bounds(out_features, 2, rank)
    in_start, in_len = 0, in_features
  else:
    out_start, out_len = 0, out_features
    in_start, in_len = local_chunk_bounds(in_features, 2, rank)
  weight_only = bool(getattr(global_layer, "weight_only", False))
  if global_layer.mode == "per_block":
    n_multiple = k_multiple = 128
  elif weight_only:
    n_multiple, k_multiple = 128, 64
  else:
    n_multiple, k_multiple = 8, 16
  local_out = _round_up(out_len, n_multiple)
  local_in = _round_up(in_len, k_multiple)
  local_q = torch.zeros((local_out, local_in), dtype=torch.float8_e4m3fn)
  local_q[:out_len, :in_len] = global_layer.qweight[out_start:out_start + out_len,
                                                    in_start:in_start + in_len]
  if global_layer.mode == "per_tensor":
    local_scales = global_layer.wscales.reshape(1).clone()
  elif global_layer.mode == "per_block":
    local_scales = torch.zeros((local_out // 128, local_in // 128), dtype=torch.float32)
    local_scales[:out_len // 128, :in_len //
                 128] = global_layer.wscales[out_start // 128:out_start // 128 + out_len // 128,
                                             in_start // 128:in_start // 128 + in_len // 128]
  else:
    local_scales = torch.zeros((local_out, ), dtype=torch.float32)
    local_scales[:out_len] = global_layer.wscales[out_start:out_start + out_len]
  return local_out, local_in, local_q, local_scales


def _assert_nvfp4_local_matches(global_layer: nn.Module, local: nn.Module, slice_mode: str,
                                rank: int) -> None:
  local_out, local_in, qweight, wscales, wglobal = _reference_nvfp4_slice(
    global_layer, slice_mode, rank)
  assert local.qweight.shape == qweight.shape
  assert torch.equal(local.qweight.view(torch.uint8), qweight.view(torch.uint8))
  assert torch.equal(local.wscales.view(torch.uint8), wscales.view(torch.uint8))
  assert torch.equal(local.wglobal_scales, wglobal)
  global_dense = global_layer.dequantize_weight()
  local_dense = local.dequantize_weight()
  if slice_mode == "colwise":
    start, length = local_chunk_bounds(global_layer.out_features, 2, rank)
    assert torch.equal(local_dense, global_dense[start:start + length])
  else:
    start, length = local_chunk_bounds(global_layer.in_features, 2, rank)
    assert torch.equal(local_dense, global_dense[:, start:start + length])
  assert local.quantized_out_features == local_out
  assert local.quantized_in_features == local_in


def _assert_fp8_local_matches(global_layer: nn.Module, local: nn.Module, slice_mode: str,
                              rank: int) -> None:
  local_out, local_in, qweight, wscales = _reference_fp8_slice(global_layer, slice_mode, rank)
  assert local.qweight.shape == qweight.shape
  assert torch.equal(local.qweight, qweight)
  assert torch.equal(local.wscales, wscales)
  global_dense = global_layer.dequantize_weight()
  local_dense = local.dequantize_weight()
  if slice_mode == "colwise":
    start, length = local_chunk_bounds(global_layer.out_features, 2, rank)
    assert torch.equal(local_dense, global_dense[start:start + length])
  else:
    start, length = local_chunk_bounds(global_layer.in_features, 2, rank)
    assert torch.equal(local_dense, global_dense[:, start:start + length])
  assert local.quantized_out_features == local_out
  assert local.quantized_in_features == local_in


@pytest.mark.parametrize("weight_only", [False, True])
@pytest.mark.parametrize("slice_mode", ["colwise", "rowwise"])
def test_native_nvfp4_packed_slice_matches_global_slice(
  cpu_native_packers,
  weight_only: bool,
  slice_mode: str,
) -> None:
  del cpu_native_packers
  weight = _hetero_weight(256, 512, seed=11, split_dim=1)
  bias = torch.arange(256, dtype=torch.bfloat16) if slice_mode == "colwise" else None
  layer = _make_nvfp4(weight, weight_only=weight_only, bias=bias)
  for rank in (0, 1):
    root = _tail_module(layer)
    shard_mod.dequantize_native_weights(root)
    assert hasattr(root, "_cache_dit_native_packed_sources")
    root = _native_tp_root(root, "proj", slice_mode, rank)
    assert shard_mod.requantize_native_shards(root) == 1
    assert not hasattr(root, "_cache_dit_native_packed_sources")
    assert not hasattr(root.proj, "_cache_dit_native_kind")
    assert isinstance(root.proj.linear, fp4_linear_mod.NVFP4Linear)
    if weight_only:
      assert isinstance(root.proj.linear, fp4_linear_mod.NVFP4WeightOnlyLinear)
    _assert_nvfp4_local_matches(layer, root.proj.linear, slice_mode, rank)
    if slice_mode == "colwise" and bias is not None:
      start, length = local_chunk_bounds(weight.shape[0], 2, rank)
      local_bias = root.proj.linear.bias
      assert torch.equal(local_bias[:length], bias[start:start + length])
      assert torch.count_nonzero(local_bias[length:]) == 0
    if slice_mode == "rowwise":
      assert root.proj.bias is None


@pytest.mark.parametrize("weight_only", [False, True])
@pytest.mark.parametrize("slice_mode", ["colwise", "rowwise"])
def test_native_fp8_packed_slice_matches_global_slice(
  cpu_native_packers,
  weight_only: bool,
  slice_mode: str,
) -> None:
  del cpu_native_packers
  weight = _hetero_weight(256, 512, seed=17, split_dim=1)
  layer = _make_fp8(weight, mode="per_row", weight_only=weight_only)
  for rank in (0, 1):
    root = _tail_module(layer)
    shard_mod.dequantize_native_weights(root)
    root = _native_tp_root(root, "proj", slice_mode, rank)
    assert shard_mod.requantize_native_shards(root) == 1
    assert isinstance(root.proj.linear, fp8_linear_mod.QW8A8Linear)
    if weight_only:
      assert isinstance(root.proj.linear, fp8_linear_mod.QW8A16Linear)
    _assert_fp8_local_matches(layer, root.proj.linear, slice_mode, rank)


@pytest.mark.parametrize("mode", ["per_row", "per_tensor", "per_block"])
@pytest.mark.parametrize("slice_mode", ["colwise", "rowwise"])
def test_native_fp8_all_modes_packed_slice_exact(
  cpu_native_packers,
  mode: str,
  slice_mode: str,
) -> None:
  del cpu_native_packers
  weight = _hetero_weight(512, 512, seed=23, split_dim=1)
  layer = _make_fp8(weight, mode=mode)
  for rank in (0, 1):
    root = _tail_module(layer)
    shard_mod.dequantize_native_weights(root)
    root = _native_tp_root(root, "proj", slice_mode, rank)
    assert shard_mod.requantize_native_shards(root) == 1
    _assert_fp8_local_matches(layer, root.proj.linear, slice_mode, rank)


def test_old_requantize_path_drifts_on_heteroscedastic_weights(cpu_native_packers, ) -> None:
  from cache_dit.kernels.fp8 import fp8_quantize_torch

  pack_four_over_six = cpu_native_packers
  weight = _hetero_weight(256, 512, seed=31, split_dim=1)
  nvfp4 = _make_nvfp4(weight)
  dense = nvfp4.dequantize_weight()
  start, length = local_chunk_bounds(weight.shape[1], 2, 1)
  local_in = _round_up(length, 256)
  old_padded = F.pad(dense[:, start:start + length], (0, local_in - length))
  old_q, old_ws, old_gw = pack_four_over_six(old_padded)
  _o, _i, new_q, new_ws, new_gw = _reference_nvfp4_slice(nvfp4, "rowwise", 1)
  assert not torch.equal(old_gw[:length], new_gw[:length])
  assert not torch.equal(old_q.view(torch.uint8), new_q.view(torch.uint8))
  assert not torch.equal(old_ws.view(torch.uint8), new_ws.view(torch.uint8))

  fp8 = _make_fp8(weight, mode="per_row")
  fp8_dense = fp8.dequantize_weight()
  start_k, length_k = local_chunk_bounds(weight.shape[1], 2, 1)
  old_padded_fp8 = F.pad(fp8_dense[:, start_k:start_k + length_k].to(torch.bfloat16),
                         (0, _round_up(length_k, 16) - length_k))
  old_fq, old_fs = fp8_quantize_torch(old_padded_fp8, mode="per_row", is_weight=True)
  _o, _i, ref_fq, ref_fs = _reference_fp8_slice(fp8, "rowwise", 1)
  assert not torch.equal(old_fs[:weight.shape[0]], ref_fs[:weight.shape[0]])
  assert not torch.equal(old_fq, ref_fq)

  weight_rows = _hetero_weight(256, 512, seed=33, split_dim=0)
  per_tensor = _make_fp8(weight_rows, mode="per_tensor")
  start_n, len_n = local_chunk_bounds(weight_rows.shape[0], 2, 1)
  old_local_t = per_tensor.dequantize_weight()[start_n:start_n + len_n].to(torch.bfloat16)
  old_q_t, old_s_t = fp8_quantize_torch(F.pad(
    old_local_t, (0, _round_up(weight_rows.shape[1], 16) - weight_rows.shape[1], 0,
                  _round_up(len_n, 8) - len_n)),
                                        mode="per_tensor",
                                        is_weight=True)
  _o, _i, _ref_q_t, ref_s_t = _reference_fp8_slice(per_tensor, "colwise", 1)
  assert not torch.equal(old_s_t, ref_s_t)
  assert not torch.equal(old_q_t[:len_n], _ref_q_t[:len_n])


def test_legacy_shard_path_uses_packed_direct_slice(
  cpu_native_packers,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  del cpu_native_packers
  from cache_dit.quantization.fp8.dtensor import QW8A8ShardLinear

  specs: dict[str, tuple[str, int]] = {}
  mesh = SimpleNamespace(get_group=lambda: None)

  def _fake_localize(linear, style_flags, full_name):
    del style_flags
    mode, rank = specs[full_name]
    weight = linear.weight.detach()
    bias = linear.bias.detach() if linear.bias is not None else None
    if mode == "col":
      out_start, out_len = local_chunk_bounds(weight.shape[0], 2, rank)
      local_w = weight[out_start:out_start + out_len].contiguous()
      local_b = None if bias is None else bias[out_start:out_start + out_len].contiguous()
    else:
      in_start, in_len = local_chunk_bounds(weight.shape[1], 2, rank)
      local_w = weight[:, in_start:in_start + in_len].contiguous()
      local_b = None if bias is None else bias.contiguous()
    local = nn.Linear(local_w.shape[1], local_w.shape[0], bias=False, dtype=torch.bfloat16)
    local.weight = nn.Parameter(local_w, requires_grad=False)
    if local_b is not None:
      local.bias = nn.Parameter(local_b, requires_grad=False)
    spec = shard_mod.ShardSpec(mesh=mesh,
                               tp_size=2,
                               tp_rank=rank,
                               mode=mode,
                               full_in_features=linear.in_features,
                               full_out_features=linear.out_features)
    return local, spec

  monkeypatch.setattr(native_shard_mod, "localize_linear", _fake_localize)
  weight = _hetero_weight(256, 512, seed=41, split_dim=1)
  nvfp4 = _make_nvfp4(weight)
  fp8 = _make_fp8(weight, mode="per_row")
  for kind_name, layer, shard_mode, module_cls in (
    ("fp4", nvfp4, "row", native_shard_mod.NVFP4ShardLinear),
    ("fp8", fp8, "col", QW8A8ShardLinear),
  ):
    for rank in (0, 1):
      root = _tail_module(layer)
      native_shard_mod.dequantize_native_weights(root)
      specs["proj"] = (shard_mode, rank)
      assert native_shard_mod.requantize_native_shards(root) == 1
      assert isinstance(root.proj, module_cls)
      assert root.proj._cache_dit_tp_spec.mode == shard_mode
      assert root.proj._cache_dit_tp_spec.tp_rank == rank
      slice_mode = "colwise" if shard_mode == "col" else "rowwise"
      if kind_name == "fp4":
        _assert_nvfp4_local_matches(layer, root.proj, slice_mode, rank)
      else:
        _assert_fp8_local_matches(layer, root.proj, slice_mode, rank)


def test_legacy_full_copy_uses_packed_direct_clone(cpu_native_packers) -> None:
  del cpu_native_packers
  weight = _hetero_weight(256, 512, seed=43, split_dim=1)
  layer = _make_nvfp4(weight)
  root = _tail_module(layer)
  native_shard_mod.dequantize_native_weights(root)
  assert native_shard_mod.requantize_native_shards(root) == 1
  local = root.proj
  assert isinstance(local, native_shard_mod.NVFP4Linear)
  assert torch.equal(local.qweight.view(torch.uint8), layer.qweight.view(torch.uint8))
  assert torch.equal(local.wscales.view(torch.uint8), layer.wscales.view(torch.uint8))
  assert torch.equal(local.wglobal_scales, layer.wglobal_scales)


def test_misaligned_nvfp4_rowwise_falls_back_with_warning(
  cpu_native_packers,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  del cpu_native_packers
  warnings: list[str] = []
  monkeypatch.setattr(native_shard_mod.logger, "warning",
                      lambda message, *_args, **_kw: warnings.append(message))
  weight = _hetero_weight(128, 393, seed=47, split_dim=1)
  layer = _make_nvfp4(weight)
  for rank in (0, 1):
    warnings.clear()
    root = _tail_module(layer)
    shard_mod.dequantize_native_weights(root)
    root = _native_tp_root(root, "proj", "rowwise", rank)
    assert shard_mod.requantize_native_shards(root) == 1
    assert len(warnings) == 1
    message = warnings[0]
    assert "split_alignment=1" in message
    assert "proj (split_alignment)" in message
    assert "dequantize + local re-quantize" in message
    local = root.proj.linear
    assert isinstance(local, fp4_linear_mod.NVFP4Linear)
    assert local.in_features == local_chunk_bounds(weight.shape[1], 2, rank)[1]
    assert torch.isfinite(local.dequantize_weight().float()).all()


def test_misaligned_fp8_per_block_falls_back_with_warning(
  cpu_native_packers,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  del cpu_native_packers
  warnings: list[str] = []
  monkeypatch.setattr(native_shard_mod.logger, "warning",
                      lambda message, *_args, **_kw: warnings.append(message))
  weight = _hetero_weight(384, 256, seed=53, split_dim=1)
  layer = _make_fp8(weight, mode="per_block")
  for rank in (0, 1):
    warnings.clear()
    root = _tail_module(layer)
    shard_mod.dequantize_native_weights(root)
    root = _native_tp_root(root, "proj", "colwise", rank)
    assert shard_mod.requantize_native_shards(root) == 1
    assert len(warnings) == 1
    assert "split_alignment=1" in warnings[0]
    assert "proj (split_alignment)" in warnings[0]
    local = root.proj.linear
    assert isinstance(local, fp8_linear_mod.QW8A8Linear)
    assert local.mode == "per_block"


def test_fused_projection_falls_back_with_warning(
  cpu_native_packers,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  del cpu_native_packers
  warnings: list[str] = []
  monkeypatch.setattr(native_shard_mod.logger, "warning",
                      lambda message, *_args, **_kw: warnings.append(message))
  weight = _hetero_weight(256, 512, seed=59, split_dim=1)
  layer = _make_nvfp4(weight)
  root = _tail_module(layer)
  shard_mod.dequantize_native_weights(root)
  dense = root.proj
  local_w = dense.weight[:128].contiguous()
  inner = nn.Linear(local_w.shape[1], local_w.shape[0], bias=False, dtype=torch.bfloat16)
  inner.weight = nn.Parameter(local_w, requires_grad=False)
  wrapper = ColumnParallelLinear(
    inner,
    SimpleNamespace(tp_size=2, tp_rank=0, tp_group=None),
    LinearShardSpec(mode="colwise",
                    packed_blocks=(2, ),
                    full_in_features=512,
                    full_out_features=256),
    ActivationLayout("replicate", "shard_last"),
  )
  wrapper._cache_dit_native_kind = "fp4"
  wrapper._cache_dit_native_mode = None
  root.proj = wrapper
  assert shard_mod.requantize_native_shards(root) == 1
  assert len(warnings) == 1
  assert "fused_projection=1" in warnings[0]
  assert "proj (fused_projection)" in warnings[0]


def test_geometry_mismatch_and_missing_record_fallbacks(
  cpu_native_packers,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  del cpu_native_packers
  warnings: list[str] = []
  monkeypatch.setattr(native_shard_mod.logger, "warning",
                      lambda message, *_args, **_kw: warnings.append(message))
  weight = _hetero_weight(256, 512, seed=61, split_dim=1)
  layer = _make_nvfp4(weight)
  root = _tail_module(layer)
  shard_mod.dequantize_native_weights(root)
  dense = root.proj
  inner = nn.Linear(512, 128, bias=False, dtype=torch.bfloat16)
  inner.weight = nn.Parameter(torch.zeros((128, 512), dtype=torch.bfloat16), requires_grad=False)
  wrapper = RowParallelLinear(
    inner,
    SimpleNamespace(tp_size=2, tp_rank=0, tp_group=None),
    LinearShardSpec(mode="rowwise", full_in_features=512, full_out_features=256),
    ActivationLayout("shard_last", "replicate"),
  )
  wrapper._cache_dit_native_kind = dense._cache_dit_native_kind
  wrapper._cache_dit_native_mode = dense._cache_dit_native_mode
  root.proj = wrapper
  assert shard_mod.requantize_native_shards(root) == 1
  assert len(warnings) == 1 and "geometry_mismatch=1" in warnings[0]

  warnings.clear()
  root2 = _tail_module(_make_nvfp4(weight))
  shard_mod.dequantize_native_weights(root2)
  extra = nn.Linear(512, 256, bias=False, dtype=torch.bfloat16)
  extra._cache_dit_native_kind = "fp4"
  extra._cache_dit_native_mode = None
  root2.extra = extra
  assert shard_mod.requantize_native_shards(root2) == 2
  assert len(warnings) == 1 and "missing_record=1" in warnings[0]


def test_direct_requantize_without_records_keeps_legacy_behavior(
  cpu_native_packers,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  del cpu_native_packers
  warnings: list[str] = []
  monkeypatch.setattr(native_shard_mod.logger, "warning",
                      lambda message, *_args, **_kw: warnings.append(message))
  dense = nn.Linear(512, 256, bias=False, dtype=torch.bfloat16)
  dense._cache_dit_native_kind = "fp4"
  dense._cache_dit_native_mode = None
  root = _tail_module(dense)
  assert shard_mod.requantize_native_shards(root) == 1
  assert isinstance(root.proj, fp4_linear_mod.NVFP4Linear)
  assert warnings == []


def test_unaligned_logical_dims_match_reference(cpu_native_packers) -> None:
  del cpu_native_packers
  weight = _hetero_weight(200, 300, seed=71, split_dim=1)
  nvfp4 = _make_nvfp4(weight)
  for rank in (0, 1):
    root = _tail_module(nvfp4)
    shard_mod.dequantize_native_weights(root)
    root = _native_tp_root(root, "proj", "colwise", rank)
    assert shard_mod.requantize_native_shards(root) == 1
    _assert_nvfp4_local_matches(nvfp4, root.proj.linear, "colwise", rank)

  fp8 = _make_fp8(weight, mode="per_row")
  for slice_mode in ("colwise", "rowwise"):
    for rank in (0, 1):
      root = _tail_module(fp8)
      shard_mod.dequantize_native_weights(root)
      root = _native_tp_root(root, "proj", slice_mode, rank)
      assert shard_mod.requantize_native_shards(root) == 1
      _assert_fp8_local_matches(fp8, root.proj.linear, slice_mode, rank)


def test_rearranged_dense_weight_falls_back_with_mismatch_warning(
  cpu_native_packers,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  del cpu_native_packers
  warnings: list[str] = []
  monkeypatch.setattr(native_shard_mod.logger, "warning",
                      lambda message, *_args, **_kw: warnings.append(message))
  weight = _hetero_weight(128, 512, seed=71, split_dim=1)
  layer = _make_nvfp4(weight)
  root = _tail_module(layer)
  shard_mod.dequantize_native_weights(root)
  dense = root.proj
  # Simulate a planner layout transformation (for example an interleaved SwiGLU projection).
  rearranged = dense.weight.detach().clone()
  rearranged[:, :256], rearranged[:, 256:] = (
    dense.weight.detach()[:, 256:].clone(),
    dense.weight.detach()[:, :256].clone(),
  )
  with torch.no_grad():
    dense.weight.copy_(rearranged)
  for rank in (0, 1):
    warnings.clear()
    # Reload the dense state for each rank because requantize replaces the child in place.
    test_root = _tail_module(layer)
    shard_mod.dequantize_native_weights(test_root)
    with torch.no_grad():
      test_root.proj.weight.copy_(rearranged)
    test_root = _native_tp_root(test_root, "proj", "rowwise", rank)
    assert shard_mod.requantize_native_shards(test_root) == 1
    assert len(warnings) == 1
    assert "dense_weight_mismatch=1" in warnings[0]
    assert "proj (dense_weight_mismatch)" in warnings[0]
    local = test_root.proj.linear
    assert isinstance(local, fp4_linear_mod.NVFP4Linear)
    assert torch.isfinite(local.dequantize_weight().float()).all()


def _qk04_cpu_ref_stub(module: nn.Module) -> SimpleNamespace:
  from cache_dit.quantization.fp4.linear import NVFP4Linear

  is_fp4 = isinstance(module, NVFP4Linear)
  return SimpleNamespace(
    kind="fp4" if is_fp4 else "fp8",
    mode=None if is_fp4 else module.mode,
    in_features=module.in_features,
    out_features=module.out_features,
    quantized_in_features=module.quantized_in_features,
    quantized_out_features=module.quantized_out_features,
    weight_only=bool(getattr(module, "weight_only", False)),
    qweight=module.qweight.detach().cpu(),
    wscales=module.wscales.detach().cpu(),
    wglobal_scales=(module.wglobal_scales.detach().cpu()
                    if getattr(module, "wglobal_scales", None) is not None else None),
    bias=(module.bias.detach().cpu() if getattr(module, "bias", None) is not None else None),
  )


def _qk04_gpu_ref_local(
  cpu_ref: SimpleNamespace,
  local_module: nn.Module,
  ref_buffers: tuple[torch.Tensor, ...],
  slice_mode: str,
  rank: int,
  device: torch.device,
) -> nn.Module:
  if cpu_ref.kind == "fp4":
    from cache_dit.quantization.fp4.linear import NVFP4Linear
    from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear

    cls = NVFP4WeightOnlyLinear if cpu_ref.weight_only else NVFP4Linear
    module = cls(local_module.in_features,
                 local_module.out_features,
                 bias=local_module.bias is not None,
                 device=device)
    with torch.no_grad():
      module.qweight.copy_(ref_buffers[0].to(device=device))
      module.wscales.copy_(ref_buffers[1].to(device=device))
      module.wglobal_scales.copy_(ref_buffers[2].to(device=device))
  else:
    from cache_dit.quantization.fp8.linear import QW8A8Linear
    from cache_dit.quantization.fp8.linear import QW8A16Linear

    cls = QW8A16Linear if cpu_ref.weight_only else QW8A8Linear
    module = cls(local_module.in_features,
                 local_module.out_features,
                 mode=local_module.mode,
                 bias=local_module.bias is not None,
                 device=device)
    with torch.no_grad():
      module.qweight.copy_(ref_buffers[0].to(device=device))
      module.wscales.copy_(ref_buffers[1].to(device=device))
  if module.bias is not None:
    full_bias = cpu_ref.bias
    with torch.no_grad():
      module.bias.data.zero_()
      if slice_mode == "colwise":
        start, length = local_chunk_bounds(cpu_ref.out_features, 2, rank)
        module.bias.data[:length].copy_(full_bias[start:start + length].to(device=device))
      else:
        module.bias.data[:local_module.out_features].copy_(
          full_bias[:local_module.out_features].to(device=device))
  module._is_inner_quantized = True
  module.mark_native_buffers_ready()
  return module


def _qk04_gpu_init(rank: int, world_size: int, rdzv_dir: str, name: str):
  from datetime import timedelta
  from pathlib import Path

  import torch.distributed as dist

  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  dist.init_process_group(
    "nccl",
    init_method=(Path(rdzv_dir) / f"{name}_rdzv").as_uri(),
    rank=rank,
    world_size=world_size,
    device_id=device,
    timeout=timedelta(minutes=5),
  )
  return device


def _qk04_gpu_native_worker(rank: int, world_size: int, rdzv_dir: str, out_dir: str) -> None:
  import faulthandler
  import json
  import os
  import sys
  import time
  import traceback
  from pathlib import Path

  import torch
  import torch.distributed as dist
  import torch.nn as nn

  import cache_dit.quantization.shard as shard_mod
  from cache_dit.distributed.tensor_parallel import ActivationLayout
  from cache_dit.distributed.tensor_parallel import LinearShardSpec
  from cache_dit.distributed.tensor_parallel import TPPlan
  from cache_dit.distributed.tensor_parallel import TPWeightPlan
  from cache_dit.distributed.tensor_parallel import apply_tensor_parallel_plan
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp8.linear import QW8A8Linear

  faulthandler.dump_traceback_later(240, exit=True)
  device = _qk04_gpu_init(rank, world_size, rdzv_dir, "native")
  try:
    assert world_size == 2

    def _cuda_weight(rows, cols, seed, split_dim):
      gen = torch.Generator(device="cpu").manual_seed(seed)
      weight = torch.randn((rows, cols), generator=gen, dtype=torch.bfloat16)
      if split_dim == 0:
        weight[:rows // 2] *= 10.0
        weight[rows // 2:] *= 0.1
      else:
        weight[:, :cols // 2] *= 10.0
        weight[:, cols // 2:] *= 0.1
      return weight.to(device=device)

    def _linear(weight, bias):
      linear = nn.Linear(weight.shape[1],
                         weight.shape[0],
                         bias=bias is not None,
                         dtype=torch.bfloat16,
                         device=device)
      with torch.no_grad():
        linear.weight.copy_(weight)
        if bias is not None:
          linear.bias.copy_(bias)
      return linear

    bias512 = (torch.arange(512, dtype=torch.bfloat16) * 0.01).to(device=device)
    orig_layers = {
      "row_nvfp4":
      NVFP4Linear.from_linear(_linear(_cuda_weight(256, 1024, 201, 1), None)),
      "col_nvfp4":
      NVFP4Linear.from_linear(_linear(_cuda_weight(512, 1024, 203, 0), bias512)),
      "row_fp8":
      QW8A8Linear.from_linear(_linear(_cuda_weight(256, 1024, 207, 1), None), mode="per_row"),
      "col_fp8":
      QW8A8Linear.from_linear(_linear(_cuda_weight(512, 1024, 211, 0), bias512), mode="per_row"),
    }
    x = torch.randn((2, 8, 1024),
                    generator=torch.Generator(device="cpu").manual_seed(223),
                    dtype=torch.bfloat16).to(device=device)
    ref_full = {name: layer(x) for name, layer in orig_layers.items()}
    cpu_refs = {name: _qk04_cpu_ref_stub(layer) for name, layer in orig_layers.items()}
    specs = {}
    layouts = {}
    for name, layer in orig_layers.items():
      mode = "rowwise" if name.startswith("row_") else "colwise"
      specs[name] = LinearShardSpec(mode=mode,
                                    full_in_features=1024,
                                    full_out_features=layer.out_features)
      layouts[name] = ActivationLayout("replicate", "replicate")
    plan = TPPlan(TPWeightPlan(linear_specs=specs), activation_layouts=layouts)

    root = nn.Module()
    for name, layer in orig_layers.items():
      setattr(root, name, layer)
    assert shard_mod.dequantize_native_weights(root) == len(orig_layers)
    apply_tensor_parallel_plan(root, plan, dist.group.WORLD)
    assert shard_mod.requantize_native_shards(root) == len(orig_layers)
    assert not hasattr(root, "_cache_dit_native_packed_sources")

    metrics = {"rank": rank, "inner_max_abs": {}, "rel_l2": {}, "old_rel_l2": {}}
    for name, orig in orig_layers.items():
      local = getattr(root, name).linear
      cpu_ref = cpu_refs[name]
      if cpu_ref.kind == "fp4":
        _lo, _li, ref_q, ref_ws, ref_wg = _reference_nvfp4_slice(cpu_ref, specs[name].mode, rank)
        assert torch.equal(local.qweight.detach().cpu().view(torch.uint8),
                           ref_q.view(torch.uint8)), name
        assert torch.equal(local.wscales.detach().cpu().view(torch.uint8),
                           ref_ws.view(torch.uint8)), name
        assert torch.equal(local.wglobal_scales.detach().cpu(), ref_wg), name
        ref_buffers = (ref_q, ref_ws, ref_wg)
      else:
        _lo, _li, ref_q, ref_ws = _reference_fp8_slice(cpu_ref, specs[name].mode, rank)
        assert torch.equal(local.qweight.detach().cpu(), ref_q), name
        assert torch.equal(local.wscales.detach().cpu(), ref_ws), name
        ref_buffers = (ref_q, ref_ws)
      ref_local = _qk04_gpu_ref_local(cpu_ref, local, ref_buffers, specs[name].mode, rank, device)
      if specs[name].mode == "colwise":
        inner_in = x
      else:
        start, length = local_chunk_bounds(1024, 2, rank)
        inner_in = x[..., start:start + length]
      inner_out = local(inner_in)
      ref_inner_out = ref_local(inner_in)
      max_abs = (inner_out.float() - ref_inner_out.float()).abs().max().item()
      assert torch.equal(inner_out, ref_inner_out), (name, max_abs)
      metrics["inner_max_abs"][name] = max_abs
      out = getattr(root, name)(x)
      ref_out = ref_full[name]
      rel_l2 = ((out.float() - ref_out.float()).norm() /
                ref_out.float().norm().clamp_min(1e-12)).item()
      metrics["rel_l2"][name] = rel_l2
      assert torch.isfinite(out).all() and rel_l2 < 0.25, (name, rel_l2)

    old_root = nn.Module()
    for name, layer in orig_layers.items():
      setattr(old_root, name, layer)
    assert shard_mod.dequantize_native_weights(old_root) == len(orig_layers)
    delattr(old_root, "_cache_dit_native_packed_sources")
    apply_tensor_parallel_plan(old_root, plan, dist.group.WORLD)
    assert shard_mod.requantize_native_shards(old_root) == len(orig_layers)
    for name in orig_layers:
      old_local = getattr(old_root, name).linear
      cpu_ref = cpu_refs[name]
      if cpu_ref.kind == "fp4":
        _lo, _li, ref_q, ref_ws, ref_wg = _reference_nvfp4_slice(cpu_ref, specs[name].mode, rank)
        equal_flags = {
          "qweight":
          torch.equal(old_local.qweight.detach().cpu().view(torch.uint8), ref_q.view(torch.uint8)),
          "wscales":
          torch.equal(old_local.wscales.detach().cpu().view(torch.uint8), ref_ws.view(torch.uint8)),
          "wglobal_scales":
          torch.equal(old_local.wglobal_scales.detach().cpu(), ref_wg),
        }
      else:
        _lo, _li, ref_q, ref_ws = _reference_fp8_slice(cpu_ref, specs[name].mode, rank)
        equal_flags = {
          "qweight": torch.equal(old_local.qweight.detach().cpu(), ref_q),
          "wscales": torch.equal(old_local.wscales.detach().cpu(), ref_ws),
        }
      metrics.setdefault("old_buffers_equal", {})[name] = equal_flags
      old_out = getattr(old_root, name)(x)
      old_rel = ((old_out.float() - ref_full[name].float()).norm() /
                 ref_full[name].float().norm().clamp_min(1e-12)).item()
      metrics["old_rel_l2"][name] = old_rel
    del old_root
    torch.cuda.empty_cache()

    timing_layers = [
      NVFP4Linear.from_linear(_linear(_cuda_weight(2048, 2048, 300 + index, 1), None))
      for index in range(4)
    ]
    timing_specs = {
      f"l{index}": LinearShardSpec(mode="rowwise", full_in_features=2048, full_out_features=2048)
      for index in range(4)
    }
    timing_layouts = {f"l{index}": ActivationLayout("replicate", "replicate") for index in range(4)}
    timing_plan = TPPlan(TPWeightPlan(linear_specs=timing_specs), activation_layouts=timing_layouts)

    def _run_timing(force_old: bool, repeats: int = 3) -> float:
      samples = []
      for _ in range(repeats + 1):
        root_t = nn.Module()
        for index, layer in enumerate(timing_layers):
          setattr(root_t, f"l{index}", layer)
        assert shard_mod.dequantize_native_weights(root_t) == len(timing_layers)
        if force_old:
          delattr(root_t, "_cache_dit_native_packed_sources")
        apply_tensor_parallel_plan(root_t, timing_plan, dist.group.WORLD)
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        assert shard_mod.requantize_native_shards(root_t) == len(timing_layers)
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start_time)
        del root_t
        torch.cuda.empty_cache()
      return sum(samples[1:]) / len(samples[1:])

    timing_new = _run_timing(force_old=False)
    timing_old = _run_timing(force_old=True)
    metrics["timing_new_s"] = timing_new
    metrics["timing_old_s"] = timing_old
    metrics["speedup"] = timing_old / max(timing_new, 1e-12)
    assert timing_new > 0 and timing_old > 0
    Path(out_dir, f"rank{rank}.json").write_text(json.dumps(metrics, indent=2))
    dist.barrier()
  except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
  finally:
    faulthandler.cancel_dump_traceback_later()
    if dist.is_initialized():
      dist.destroy_process_group()


def _qk04_gpu_legacy_worker(rank: int, world_size: int, rdzv_dir: str, out_dir: str) -> None:
  import faulthandler
  import json
  import os
  import sys
  import traceback
  from pathlib import Path

  import torch
  import torch.distributed as dist
  import torch.nn as nn
  from torch.distributed.device_mesh import init_device_mesh
  from torch.distributed.tensor.parallel import ColwiseParallel
  from torch.distributed.tensor.parallel import RowwiseParallel

  import cache_dit.quantization.native_shard as native_shard_mod
  from cache_dit.distributed.tensor_parallel import parallelize_module
  from cache_dit.distributed.tensor_parallel.sharding import use_legacy_dtensor_tp
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp8.linear import QW8A8Linear
  from cache_dit.quantization.fp8.dtensor import QW8A8ShardLinear

  faulthandler.dump_traceback_later(240, exit=True)
  device = _qk04_gpu_init(rank, world_size, rdzv_dir, "legacy")
  try:
    assert world_size == 2
    mesh = init_device_mesh("cuda", (world_size, ))

    def _weight(rows, cols, seed, split_dim):
      gen = torch.Generator(device="cpu").manual_seed(seed)
      weight = torch.randn((rows, cols), generator=gen, dtype=torch.bfloat16)
      if split_dim == 0:
        weight[:rows // 2] *= 10.0
        weight[rows // 2:] *= 0.1
      else:
        weight[:, :cols // 2] *= 10.0
        weight[:, cols // 2:] *= 0.1
      return weight.to(device=device)

    def _make_linear(weight):
      linear = nn.Linear(weight.shape[1],
                         weight.shape[0],
                         bias=False,
                         dtype=torch.bfloat16,
                         device=device)
      with torch.no_grad():
        linear.weight.copy_(weight)
      return linear

    orig_c = QW8A8Linear.from_linear(_make_linear(_weight(512, 512, 401, 1)), mode="per_row")
    orig_r = NVFP4Linear.from_linear(_make_linear(_weight(512, 512, 403, 1)))
    x = torch.randn((2, 8, 512),
                    generator=torch.Generator(device="cpu").manual_seed(407),
                    dtype=torch.bfloat16).to(device=device)
    ref_full = orig_r(orig_c(x))
    cpu_ref_c = _qk04_cpu_ref_stub(orig_c)
    cpu_ref_r = _qk04_cpu_ref_stub(orig_r)
    plan = {"c": ColwiseParallel(), "r": RowwiseParallel()}

    def _parallelize(force_old: bool):
      root = nn.Module()
      root.c = orig_c
      root.r = orig_r
      assert native_shard_mod.dequantize_native_weights(root) == 2
      if force_old:
        delattr(root, "_cache_dit_native_packed_sources")
      with use_legacy_dtensor_tp():
        parallelize_module(root, mesh, plan)
      assert native_shard_mod.requantize_native_shards(root) == 2
      return root

    root = _parallelize(force_old=False)
    assert isinstance(root.c, QW8A8ShardLinear)
    assert isinstance(root.r, native_shard_mod.NVFP4ShardLinear)
    _lo, _li, ref_c_q, ref_c_s = _reference_fp8_slice(cpu_ref_c, "colwise", rank)
    assert torch.equal(root.c.qweight.detach().cpu(), ref_c_q)
    assert torch.equal(root.c.wscales.detach().cpu(), ref_c_s)
    _lo, _li, ref_r_q, ref_r_s, ref_r_g = _reference_nvfp4_slice(cpu_ref_r, "rowwise", rank)
    assert torch.equal(root.r.qweight.detach().cpu().view(torch.uint8), ref_r_q.view(torch.uint8))
    assert torch.equal(root.r.wscales.detach().cpu().view(torch.uint8), ref_r_s.view(torch.uint8))
    assert torch.equal(root.r.wglobal_scales.detach().cpu(), ref_r_g)
    got_y = root.r(root.c(x))
    rel_l2 = ((got_y.float() - ref_full.float()).norm() /
              ref_full.float().norm().clamp_min(1e-12)).item()
    assert torch.isfinite(got_y).all() and rel_l2 < 0.25, rel_l2

    old_root = _parallelize(force_old=True)
    old_r_equal = {
      "qweight":
      torch.equal(old_root.r.qweight.detach().cpu().view(torch.uint8), ref_r_q.view(torch.uint8)),
      "wscales":
      torch.equal(old_root.r.wscales.detach().cpu().view(torch.uint8), ref_r_s.view(torch.uint8)),
      "wglobal_scales":
      torch.equal(old_root.r.wglobal_scales.detach().cpu(), ref_r_g),
    }
    old_y = old_root.r(old_root.c(x))
    old_rel_l2 = ((old_y.float() - ref_full.float()).norm() /
                  ref_full.float().norm().clamp_min(1e-12)).item()
    metrics = {
      "rank": rank,
      "rel_l2": rel_l2,
      "old_rel_l2": old_rel_l2,
      "old_r_buffers_equal": old_r_equal,
      "c_type": type(root.c).__name__,
      "r_type": type(root.r).__name__,
    }
    Path(out_dir, f"rank{rank}.json").write_text(json.dumps(metrics, indent=2))
    dist.barrier()
  except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
  finally:
    faulthandler.cancel_dump_traceback_later()
    if dist.is_initialized():
      dist.destroy_process_group()


def _qk04_has_cuda(count: int = 2) -> bool:
  return torch.cuda.is_available() and torch.cuda.device_count() >= count


@pytest.mark.skipif(not _qk04_has_cuda(2), reason="requires 2 CUDA GPUs")
def test_gpu_tp2_native_packed_reslice(tmp_path) -> None:
  import json

  import torch.multiprocessing as mp

  rdzv = tmp_path / "rdzv_native"
  rdzv.mkdir()
  out = tmp_path / "out_native"
  out.mkdir()
  mp.spawn(_qk04_gpu_native_worker, args=(2, str(rdzv), str(out)), nprocs=2, join=True)
  metrics = [json.loads((out / f"rank{rank}.json").read_text()) for rank in (0, 1)]
  for item in metrics:
    assert max(item["inner_max_abs"].values()) == 0.0
    assert max(item["rel_l2"].values()) < 0.25
    assert item["timing_new_s"] > 0 and item["timing_old_s"] > 0
  for name in ("row_nvfp4", "row_fp8"):
    assert any(not all(item["old_buffers_equal"][name].values())
               for item in metrics), (name, [item["old_buffers_equal"][name] for item in metrics])


@pytest.mark.skipif(not _qk04_has_cuda(2), reason="requires 2 CUDA GPUs")
def test_gpu_tp2_legacy_dtensor_packed_reslice(tmp_path) -> None:
  import json

  import torch.multiprocessing as mp

  rdzv = tmp_path / "rdzv_legacy"
  rdzv.mkdir()
  out = tmp_path / "out_legacy"
  out.mkdir()
  mp.spawn(_qk04_gpu_legacy_worker, args=(2, str(rdzv), str(out)), nprocs=2, join=True)
  metrics = [json.loads((out / f"rank{rank}.json").read_text()) for rank in (0, 1)]
  for item in metrics:
    assert item["c_type"] == "QW8A8ShardLinear"
    assert item["r_type"] == "NVFP4ShardLinear"
    assert item["rel_l2"] < 0.25
    assert item["old_rel_l2"] >= 0.0
  assert any(not all(item["old_r_buffers_equal"].values())
             for item in metrics), [item["old_r_buffers_equal"] for item in metrics]
