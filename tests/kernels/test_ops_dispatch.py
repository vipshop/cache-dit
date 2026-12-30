import importlib
import types

import pytest

import cache_dit.kernels as kernels
import cache_dit.kernels.attn as attn_ops
import cache_dit.kernels.ulysses as ulysses_ops
import cache_dit.kernels.cuda_ext as cuda_ext
import cache_dit.kernels.fp4 as fp4_ops
import cache_dit.kernels.fp6 as fp6_ops
import cache_dit.kernels.fp8 as fp8_ops
import cache_dit.kernels.gc_tp as gc_tp_ops
import cache_dit.kernels.models as models_ops
import cache_dit.kernels.svdquant as svdq_ops


@pytest.mark.parametrize(
  "op_name,source_module",
  [
    ("fused_merge_attn_states", attn_ops),
    ("fp4_quantize", fp4_ops),
    ("fp4_quantize_swiglu", fp4_ops),
    ("fp4_gemm", fp4_ops),
    ("fp4_gemm_weight_only", fp4_ops),
    ("fp6_quantize", fp6_ops),
    ("fp6_dequantize", fp6_ops),
    ("fp6_gemm", fp6_ops),
    ("fp8_quantize", fp8_ops),
    ("fp8_quantize_gemm", fp8_ops),
    ("fp8_quantize_swiglu", fp8_ops),
    ("fp8_quantize_swiglu_concat", fp8_ops),
    ("fp8_quantize_swiglu_gate_first", fp8_ops),
    ("fp8_gemm", fp8_ops),
    ("fp8_gemm_weight_only", fp8_ops),
    ("gc_tp_plans", gc_tp_ops),
    ("gc_tp_bf16_allgather_gemm", gc_tp_ops),
    ("gc_tp_bf16_gemm_allreduce", gc_tp_ops),
    ("gc_tp_bf16_gemm_reducescatter", gc_tp_ops),
    ("gc_tp_fp8_allgather_gemm", gc_tp_ops),
    ("gc_tp_fp8_gemm_allreduce", gc_tp_ops),
    ("gc_tp_fp8_scaled_gemm_allreduce", gc_tp_ops),
    ("gc_tp_fp8_scaled_gemm_reducescatter", gc_tp_ops),
    ("gc_tp_nvfp4_gemm_allreduce", gc_tp_ops),
    ("gc_tp_svdq_w8a8_allgather_gemm", gc_tp_ops),
    ("gc_tp_svdq_w8a8_gemm_allreduce", gc_tp_ops),
    ("gc_tp_svdq_w8a8_gemm_reducescatter", gc_tp_ops),
    ("ulysses_fp4_o_permute_quant", ulysses_ops),
    ("ulysses_fp4_o_permute_dequant", ulysses_ops),
    ("ulysses_fp4_per_token_quant", ulysses_ops),
    ("ulysses_fp4_per_token_dequant", ulysses_ops),
    ("ulysses_fp4_qkv_permute_quant", ulysses_ops),
    ("ulysses_fp4_qkv_permute_dequant", ulysses_ops),
    ("ulysses_fp8_o_permute_quant", ulysses_ops),
    ("ulysses_fp8_o_permute_dequant", ulysses_ops),
    ("ulysses_fp8_per_token_quant", ulysses_ops),
    ("ulysses_fp8_per_token_dequant", ulysses_ops),
    ("ulysses_fp8_qkv_permute_quant", ulysses_ops),
    ("ulysses_fp8_qkv_permute_dequant", ulysses_ops),
    ("cuda_ext_is_available", cuda_ext),
    ("cuda_ext_get_load_error", cuda_ext),
    ("boogu_scaled_rms_norm", models_ops),
    ("boogu_gated_rms_norm", models_ops),
    ("boogu_fused_qk_norm_rope", models_ops),
    ("flux3_klein_qk_norm_rope", models_ops),
    ("flux3_klein_ln_modulate", models_ops),
    ("flux3_klein_ln_modulate_cat", models_ops),
    ("flux3_klein_gated_residual", models_ops),
    ("flux3_klein_gated_residual_split", models_ops),
    ("svdq_quantize_w4a4", svdq_ops),
    ("svdq_gemm_w4a4", svdq_ops),
    ("svdq_quantize_w8a8", svdq_ops),
    ("svdq_gemm_w8a8", svdq_ops),
    ("svdq_gemm_w8a8_act", svdq_ops),
    ("svdq_gemm_w8a8_residual", svdq_ops),
    ("svdq_gemm_w8a8_gate_up", svdq_ops),
    ("svdq_gemm_w8a8_qkv", svdq_ops),
    ("svdq_quantize_w8a8_concat", svdq_ops),
    ("svdq_lora_down_w8a8", svdq_ops),
    ("svdq_quantize_w4a8", svdq_ops),
    ("svdq_gemm_w4a8", svdq_ops),
  ],
)
def test_public_api_is_reexported_from_domain_module(op_name: str, source_module) -> None:
  assert getattr(kernels, op_name) is getattr(source_module, op_name)


def test_ulysses_internal_bridges_are_not_public() -> None:
  assert all(not name.startswith("_call_") for name in ulysses_ops.__all__)


def test_public_api_matches_all() -> None:
  # Submodules (attn / comm / cuda_ext / models / svdquant) are public attributes of the
  # package but are not part of the operator API surface, so they are excluded here.
  public_names = sorted(
    name for name, value in vars(kernels).items()
    if not name.startswith("_") and name != "kernels" and not isinstance(value, types.ModuleType))
  assert sorted(kernels.__all__) == public_names
  assert all(getattr(kernels, name) is not None for name in kernels.__all__)


@pytest.mark.parametrize(
  "module",
  [kernels, attn_ops, fp4_ops, fp6_ops, fp8_ops, gc_tp_ops, ulysses_ops, models_ops, svdq_ops])
@pytest.mark.parametrize(
  "symbol",
  [
    "comm_extension_is_available",
    "comm_get_load_error",
    "attn_extension_is_available",
    "attn_get_load_error",
    "models_extension_is_available",
    "models_get_load_error",
    "svdq_is_available",
    "svdq_get_load_error",
  ],
)
def test_per_family_availability_getters_removed(module, symbol: str) -> None:
  # The package-level check alone would still pass if a domain module kept its own copy.
  assert not hasattr(module, symbol)


def test_single_extension_module_name() -> None:
  assert cuda_ext._EXTENSION_MODULE_NAME == "cache_dit._C_ops"


def test_svdq_has_single_public_gemm() -> None:
  assert not hasattr(kernels, "svdq_gemm_w4a4_ext")
  assert not hasattr(svdq_ops, "_svdq_gemm_w4a4_ext")
  assert not hasattr(svdq_ops, "_call_svdq_gemm_w4a4_native")


@pytest.mark.skipif(not kernels.cuda_ext_is_available(),
                    reason="requires the cache-dit CUDA extension")
def test_svdq_pybind_exports_are_module_prefixed() -> None:
  ops = cuda_ext._get_required_ops_module()
  for name in ("svdq_gemm_w4a4", "svdq_quantize_w4a4", "svdq_gemm_w8a8", "svdq_quantize_w8a8",
               "svdq_gemm_w8a8_act", "svdq_gemm_w8a8_residual", "svdq_gemm_w8a8_gate_up",
               "svdq_gemm_w8a8_qkv", "svdq_quantize_w8a8_concat", "svdq_lora_down_w8a8",
               "svdq_gemm_w4a8", "svdq_quantize_w4a8"):
    assert hasattr(ops, name)
  for name in ("gemm_w4a4", "quantize_w4a4", "gemm_w8a8", "quantize_w8a8", "gemm_w4a8",
               "quantize_w4a8"):
    assert not hasattr(ops, name)


@pytest.mark.skipif(not kernels.cuda_ext_is_available(),
                    reason="requires the cache-dit CUDA extension")
def test_gc_tp_pybind_exports_are_module_prefixed() -> None:
  ops = cuda_ext._get_required_ops_module()
  if not hasattr(ops, "gc_tp_fp8_plan"):
    if hasattr(ops, "overlap_fp8_plan"):
      pytest.fail("stale cache-dit CUDA extension: rebuild it to pick up the gc_tp_* rename")
    pytest.skip("requires a CUDA extension built with sm120a overlap support")
  assert hasattr(ops, "gc_tp_pcie_workspace")
  assert not hasattr(ops, "_Fp8Bf16PcieWorkspace")
  assert not hasattr(ops, "_Fp8GemmAllReducePlan")


@pytest.mark.parametrize(
  "symbol",
  [
    "KernelBackend",
    "_ERROR_TEMPLATE",
    "_KERNEL_BE_SELECTOR_MAP",
    "_get_backend_selector",
    "_resolve_backend",
    "_select_cuda_backend",
    "_select_mindiesd_backend",
  ],
)
def test_backend_dispatch_layer_removed(symbol: str) -> None:
  assert not hasattr(kernels, symbol)


@pytest.mark.parametrize("module", ["backend", "ops", "_cuda_ops", "_ops_registery"])
def test_removed_dispatch_modules(module: str) -> None:
  with pytest.raises(ModuleNotFoundError):
    importlib.import_module(f"cache_dit.kernels.{module}")
