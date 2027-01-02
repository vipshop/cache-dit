"""SVDQ NVFP4 residual block-scale search packing (qk09)."""

import pytest
import torch
from torch import nn

import cache_dit.quantization.svdquant.quantizer as svdq_quantizer
from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization.svdquant.quantizer import _compute_nvfp4_channel_and_group_scales
from cache_dit.quantization.svdquant.quantizer import _quantize_from_smooth_scale


def _base_reference_scales(weight, math_dtype, output_dtype):
  """Reimplement the pre-opt-in `_compute_nvfp4_channel_and_group_scales` math."""
  out_features, in_features = weight.shape
  group_size = 16
  grouped = weight.to(dtype=math_dtype).view(out_features, 1, in_features // group_size, group_size)
  block_absmax = grouped.abs().amax(dim=-1, keepdim=True)
  channels = block_absmax.amax(dim=2, keepdim=True).div_(448.0 * 6.0)
  channels[channels == 0] = 1
  channels[~torch.isfinite(channels)] = 1
  groups = block_absmax.div(channels).div_(6.0)
  groups[groups == 0] = 1
  groups[~torch.isfinite(groups)] = 1
  return channels.to(dtype=output_dtype), groups.to(dtype=output_dtype)


def _synthetic_residual(rows=256, cols=512, seed=0, dtype=torch.bfloat16):
  generator = torch.Generator().manual_seed(seed)
  column_scale = torch.linspace(0.5, 2.0, cols, dtype=torch.float32)
  weight = torch.randn(rows, cols, generator=generator, dtype=torch.float32) * column_scale
  weight[3, :32] = 0.0
  return weight.to(dtype=dtype)


def _simulated_rel_error(weight, channels, groups):
  codebook = torch.tensor(svdq_quantizer._NVFP4_CODEBOOK, dtype=torch.float32)
  normalized = weight.float().view(weight.shape[0], 1, -1, 16) / channels.float()
  indexed = svdq_quantizer.fp_quantize(normalized / groups.float(), codebook=codebook)
  dequantized = (codebook[indexed] * groups.float().to(torch.float8_e4m3fn).float() *
                 channels.float())
  return float(
    (dequantized.view_as(weight.float()) - weight.float()).norm() / weight.float().norm())


def _qk09_quantize_config(quant_type: str = "svdq_nvfp4_r32_dq", **svdq_kwargs):
  from cache_dit import QuantizeConfig

  return QuantizeConfig(quant_type=quant_type, svdq_kwargs=dict(svdq_kwargs) or None)


def test_quantize_config_wires_the_nvfp4_residual_scale_search():
  """QuantizeConfig resolves the new kwarg to `default` and accepts the `4o6` opt-in."""
  assert _qk09_quantize_config().get_svdq_kwargs()["nvfp4_residual_scale_search"] == "default"
  opted = _qk09_quantize_config(nvfp4_residual_scale_search="4o6")
  assert opted.get_svdq_kwargs()["nvfp4_residual_scale_search"] == "4o6"


@pytest.mark.parametrize("quant_type", ["svdq_int4_r32_dq", "svdq_fp8_r32_dq", "svdq_w4a8_r32_dq"])
def test_nvfp4_residual_scale_search_is_nvfp4_only(quant_type):
  """The NVFP4 residual packing search is rejected for other SVDQ weight formats."""
  with pytest.raises(ValueError, match="only supported for SVDQ NVFP4"):
    _qk09_quantize_config(quant_type=quant_type, nvfp4_residual_scale_search="4o6")


@pytest.mark.parametrize("math_dtype", [torch.float32, torch.bfloat16])
def test_default_scale_search_matches_the_legacy_formula_bitwise(math_dtype):
  """Omitting the kwarg and passing `default` both reproduce the legacy scales exactly."""
  weight = _synthetic_residual()
  channels, groups = _compute_nvfp4_channel_and_group_scales(weight,
                                                             math_dtype=math_dtype,
                                                             output_dtype=torch.bfloat16)
  ref_channels, ref_groups = _base_reference_scales(weight, math_dtype, torch.bfloat16)
  assert torch.equal(channels, ref_channels)
  assert torch.equal(groups, ref_groups)
  explicit_channels, explicit_groups = _compute_nvfp4_channel_and_group_scales(
    weight, math_dtype=math_dtype, output_dtype=torch.bfloat16, scale_search="default")
  assert torch.equal(channels, explicit_channels)
  assert torch.equal(groups, explicit_groups)


def test_four_over_six_scales_are_e4m3_representable_and_reduce_residual_error():
  """The opt-in 4o6 search stays in the E4M3 range and lowers residual error."""
  weight = _synthetic_residual()
  base_channels, base_groups = _compute_nvfp4_channel_and_group_scales(weight,
                                                                       math_dtype=torch.bfloat16,
                                                                       output_dtype=torch.bfloat16)
  channels, groups = _compute_nvfp4_channel_and_group_scales(weight,
                                                             math_dtype=torch.bfloat16,
                                                             output_dtype=torch.bfloat16,
                                                             scale_search="4o6")
  assert channels.shape == base_channels.shape == torch.Size([256, 1, 1, 1])
  assert groups.shape == base_groups.shape == torch.Size([256, 1, 32, 1])
  assert channels.dtype == groups.dtype == torch.bfloat16
  group_f32 = groups.float()
  assert torch.equal(group_f32, group_f32.to(torch.float8_e4m3fn).float())
  assert float(group_f32.max()) <= 448.0
  assert float(group_f32.min()) > 0.0
  assert _simulated_rel_error(weight, channels,
                              groups) < _simulated_rel_error(weight, base_channels, base_groups)


def test_four_over_six_selects_between_m4_and_m6_scales_per_block():
  """Every active block takes either the M=4 or the M=6 E4M3 scale, and both are used."""
  weight = _synthetic_residual()
  channels, groups = _compute_nvfp4_channel_and_group_scales(weight,
                                                             math_dtype=torch.bfloat16,
                                                             output_dtype=torch.bfloat16,
                                                             scale_search="4o6")
  normalized = weight.float().view(256, 1, 32, 16) / channels.float()
  block_amax = normalized.abs().amax(dim=-1, keepdim=True)
  active = block_amax > 0
  m6 = block_amax.div(6.0).to(torch.float8_e4m3fn).float()
  m4 = block_amax.div(4.0).to(torch.float8_e4m3fn).float()
  selected = groups.float()
  assert torch.all(((selected == m4) | (selected == m6))[active])
  assert int((selected[active] == m4[active]).sum()) > 0
  assert int((selected[active] == m6[active]).sum()) > 0


def test_quantize_from_smooth_scale_default_state_dict_is_bitwise_stable():
  """Default packing produces identical packed tensors whether the kwarg is passed or not."""
  torch.manual_seed(0)
  linear = nn.Linear(128, 128, bias=True, dtype=torch.bfloat16)
  smooth = torch.ones(linear.in_features, dtype=torch.bfloat16)
  kwargs = dict(
    smooth_scale_orig=smooth,
    quant_type="svdq_nvfp4_r32_dq",
    rank=32,
    precision="nvfp4",
    torch_dtype=torch.bfloat16,
    device="cpu",
    return_state_dict=True,
    calibrate_precision="low",
  )
  torch.manual_seed(0)
  omitted = _quantize_from_smooth_scale(linear, smooth, **kwargs)
  torch.manual_seed(0)
  explicit = _quantize_from_smooth_scale(linear,
                                         smooth,
                                         nvfp4_residual_scale_search="default",
                                         **kwargs)
  assert set(omitted) == set(explicit)
  for key in omitted:
    assert torch.equal(omitted[key], explicit[key]), key


def test_quantize_from_smooth_scale_4o6_only_changes_residual_scales():
  """The opt-in keeps the low-rank and smooth factors while repacking residual scales."""
  torch.manual_seed(0)
  linear = nn.Linear(128, 128, bias=True, dtype=torch.bfloat16)
  smooth = torch.ones(linear.in_features, dtype=torch.bfloat16)
  kwargs = dict(
    smooth_scale_orig=smooth,
    quant_type="svdq_nvfp4_r32_dq",
    rank=32,
    precision="nvfp4",
    torch_dtype=torch.bfloat16,
    device="cpu",
    return_state_dict=True,
    calibrate_precision="low",
  )
  torch.manual_seed(0)
  default_state = _quantize_from_smooth_scale(linear, smooth, **kwargs)
  torch.manual_seed(0)
  search_state = _quantize_from_smooth_scale(linear,
                                             smooth,
                                             nvfp4_residual_scale_search="4o6",
                                             **kwargs)
  assert set(default_state) == set(search_state)
  for key in default_state:
    assert default_state[key].shape == search_state[key].shape, key
  assert torch.equal(default_state["proj_down"], search_state["proj_down"])
  assert torch.equal(default_state["proj_up"], search_state["proj_up"])
  assert any(not torch.equal(default_state[key], search_state[key]) for key in default_state
             if key not in ("proj_down", "proj_up"))


@pytest.mark.parametrize("bad, error", [("foo", ValueError), (1, TypeError)])
def test_quantize_from_smooth_scale_rejects_invalid_residual_scale_search(bad, error):
  """Invalid search values fail before any SVD or packing work."""
  linear = nn.Linear(128, 128, bias=True, dtype=torch.bfloat16)
  smooth = torch.ones(linear.in_features, dtype=torch.bfloat16)
  with pytest.raises(error, match="nvfp4_residual_scale_search"):
    _quantize_from_smooth_scale(
      linear,
      smooth,
      quant_type="svdq_nvfp4_r32_dq",
      rank=32,
      precision="nvfp4",
      torch_dtype=torch.bfloat16,
      device="cpu",
      return_state_dict=True,
      nvfp4_residual_scale_search=bad,
    )


@pytest.mark.skipif(
  not torch.cuda.is_available() or not cuda_ext_is_available(),
  reason="SVDQ NVFP4 runtime requires CUDA and the built cache_dit extension.",
)
def test_opt_in_4o6_quantized_linear_forward_is_finite_on_cuda():
  """The opt-in residual scales still load and run through the packed CUDA GEMM."""
  import cache_dit
  from cache_dit import QuantizeConfig

  torch.manual_seed(0)
  for search in ("default", "4o6"):
    layer = nn.Linear(128, 128, bias=True, device="cuda", dtype=torch.bfloat16)
    config = QuantizeConfig(
      quant_type="svdq_nvfp4_r32_dq",
      regional_quantize=False,
      svdq_kwargs={"nvfp4_residual_scale_search": search},
    )
    quantized = cache_dit.quantize(layer, config)
    hidden = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    output = quantized(hidden)
    assert output.shape == (2, 128)
    assert torch.isfinite(output).all()


# On CPU-only runners the compiled extension / torchao are unavailable, so QuantizeConfig's
# construction-time platform gate rejects config-only test fixtures. Treat those backends as
# supported on CPU only; real GPU runs always take the passthrough branch.
def _mock_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch

  if torch.cuda.is_available():
    return
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


@pytest.fixture(autouse=True)
def _mock_quant_backend_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  _mock_platform_support(monkeypatch)
