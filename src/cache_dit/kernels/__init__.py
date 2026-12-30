"""Public CUDA operator APIs provided by Cache-DiT."""

from .attn import fused_merge_attn_states
from .ulysses import ulysses_fN_o_permute_dequant
from .ulysses import ulysses_fN_o_permute_quant
from .ulysses import ulysses_fN_per_token_dequant
from .ulysses import ulysses_fN_per_token_quant
from .ulysses import ulysses_fN_qkv_permute_dequant
from .ulysses import ulysses_fN_qkv_permute_quant
from .ulysses import ulysses_fN_fused_qkv_dequant
from .ulysses import ulysses_fN_fused_qkv_quant
from .ulysses import ulysses_fp4_o_permute_dequant
from .ulysses import ulysses_fp4_o_permute_quant
from .ulysses import ulysses_fp4_per_token_dequant
from .ulysses import ulysses_fp4_per_token_quant
from .ulysses import ulysses_fp4_qkv_permute_dequant
from .ulysses import ulysses_fp4_qkv_permute_quant
from .ulysses import ulysses_fp6_o_permute_dequant
from .ulysses import ulysses_fp6_o_permute_quant
from .ulysses import ulysses_fp6_per_token_dequant
from .ulysses import ulysses_fp6_per_token_quant
from .ulysses import ulysses_fp6_qkv_permute_dequant
from .ulysses import ulysses_fp6_qkv_permute_quant
from .ulysses import ulysses_fp8_o_permute_dequant
from .ulysses import ulysses_fp8_o_permute_quant
from .ulysses import ulysses_fp8_per_token_dequant
from .ulysses import ulysses_fp8_per_token_quant
from .ulysses import ulysses_fp8_qkv_permute_dequant
from .ulysses import ulysses_fp8_qkv_permute_quant
from .cuda_ext import cuda_ext_get_load_error
from .cuda_ext import cuda_ext_is_available
from .fp4 import fp4_gemm
from .fp4 import fp4_gemm_weight_only
from .fp4 import fp4_quantize
from .fp4 import fp4_quantize_swiglu
from .fp6 import fp6_dequantize
from .fp6 import fp6_gemm
from .fp6 import fp6_quantize
from .fp8 import fp8_gemm
from .fp8 import fp8_gemm_weight_only
from .fp8 import fp8_quantize
from .fp8 import fp8_quantize_gemm
from .fp8 import fp8_quantize_swiglu
from .fp8 import fp8_quantize_swiglu_concat
from .fp8 import fp8_quantize_swiglu_gate_first
from .models import boogu_fused_qk_norm_rope
from .models import boogu_gated_rms_norm
from .models import boogu_scaled_rms_norm
from .models import flux2_klein_gated_residual
from .models import flux2_klein_ln_modulate
from .models import flux2_klein_qk_norm_rope
from .models import flux2_klein_qk_norm_rope_join
from .models import flux2_klein_residual_ln_modulate
from .models import flux2_klein_silu_mul
from .models import qwen_image21_gated_residual
from .models import qwen_image21_ln_modulate
from .models import flux3_klein_gated_residual
from .models import flux3_klein_gated_residual_split
from .models import flux3_klein_ln_modulate
from .models import flux3_klein_ln_modulate_cat
from .models import flux3_klein_qk_norm_rope
from .models import qwen_image21_qk_norm_rope
from .models import qwen_image21_silu_mul
from .svdquant import svdq_gemm_w4a4
from .svdquant import svdq_quantize_w4a4
from .svdquant import svdq_gemm_w8a8
from .svdquant import svdq_gemm_w8a8_act
from .svdquant import svdq_gemm_w8a8_gate_up
from .svdquant import svdq_gemm_w8a8_qkv
from .svdquant import svdq_gemm_w8a8_residual
from .svdquant import svdq_lora_down_w8a8
from .svdquant import svdq_quantize_w8a8
from .svdquant import svdq_quantize_w8a8_concat
from .svdquant import svdq_gemm_w4a8
from .svdquant import svdq_gemm_w6a6
from .svdquant import expand_wna4
from .svdquant import svdq_gemm_wna4
from .svdquant import svdq_quantize_w4a8
from .svdquant import svdq_quantize_w6a6

__all__ = [
  "gc_tp_plans",
  "gc_tp_bf16_allgather_gemm",
  "gc_tp_bf16_gemm_allreduce",
  "gc_tp_bf16_gemm_reducescatter",
  "gc_tp_fp8_allgather_gemm",
  "gc_tp_fp8_gemm_allreduce",
  "gc_tp_fp8_scaled_gemm_allreduce",
  "gc_tp_fp8_scaled_gemm_reducescatter",
  "gc_tp_fp8_weight_only_gemm_allreduce",
  "gc_tp_nvfp4_gemm_allreduce",
  "gc_tp_nvfp4_weight_only_gemm_allreduce",
  "gc_tp_svdq_w8a8_allgather_gemm",
  "gc_tp_svdq_w8a8_gemm_allreduce",
  "gc_tp_svdq_w8a8_gemm_reducescatter",
  "ulysses_fN_o_permute_quant",
  "ulysses_fN_o_permute_dequant",
  "ulysses_fN_per_token_quant",
  "ulysses_fN_per_token_dequant",
  "ulysses_fN_qkv_permute_quant",
  "ulysses_fN_qkv_permute_dequant",
  "ulysses_fN_fused_qkv_quant",
  "ulysses_fN_fused_qkv_dequant",
  "ulysses_fp4_o_permute_quant",
  "ulysses_fp4_o_permute_dequant",
  "ulysses_fp4_per_token_quant",
  "ulysses_fp4_per_token_dequant",
  "ulysses_fp4_qkv_permute_quant",
  "ulysses_fp4_qkv_permute_dequant",
  "ulysses_fp6_o_permute_quant",
  "ulysses_fp6_o_permute_dequant",
  "ulysses_fp6_per_token_quant",
  "ulysses_fp6_per_token_dequant",
  "ulysses_fp6_qkv_permute_quant",
  "ulysses_fp6_qkv_permute_dequant",
  "ulysses_fp8_o_permute_quant",
  "ulysses_fp8_o_permute_dequant",
  "ulysses_fp8_per_token_quant",
  "ulysses_fp8_per_token_dequant",
  "ulysses_fp8_qkv_permute_quant",
  "ulysses_fp8_qkv_permute_dequant",
  "fused_merge_attn_states",
  "fp4_quantize",
  "fp4_quantize_swiglu",
  "fp4_gemm",
  "fp4_gemm_weight_only",
  "fp6_quantize",
  "fp6_dequantize",
  "fp6_gemm",
  "fp8_quantize",
  "fp8_quantize_gemm",
  "fp8_quantize_swiglu",
  "fp8_quantize_swiglu_concat",
  "fp8_quantize_swiglu_gate_first",
  "fp8_gemm",
  "fp8_gemm_weight_only",
  "cuda_ext_is_available",
  "cuda_ext_get_load_error",
  "boogu_scaled_rms_norm",
  "boogu_gated_rms_norm",
  "boogu_fused_qk_norm_rope",
  "flux2_klein_qk_norm_rope",
  "flux2_klein_qk_norm_rope_join",
  "flux2_klein_ln_modulate",
  "flux2_klein_residual_ln_modulate",
  "flux2_klein_gated_residual",
  "flux2_klein_silu_mul",
  "qwen_image21_qk_norm_rope",
  "qwen_image21_ln_modulate",
  "qwen_image21_gated_residual",
  "qwen_image21_silu_mul",
  "flux3_klein_qk_norm_rope",
  "flux3_klein_ln_modulate",
  "flux3_klein_ln_modulate_cat",
  "flux3_klein_gated_residual",
  "flux3_klein_gated_residual_split",
  "svdq_quantize_w4a4",
  "svdq_gemm_w4a4",
  "svdq_gemm_w8a8",
  "svdq_quantize_w8a8",
  "svdq_gemm_w8a8_act",
  "svdq_gemm_w8a8_residual",
  "svdq_gemm_w8a8_gate_up",
  "svdq_gemm_w8a8_qkv",
  "svdq_quantize_w8a8_concat",
  "svdq_lora_down_w8a8",
  "svdq_gemm_w4a8",
  "svdq_gemm_w6a6",
  "svdq_gemm_wna4",
  "expand_wna4",
  "svdq_quantize_w4a8",
  "svdq_quantize_w6a6",
]

_LAZY_GC_TP_EXPORTS = frozenset({
  "gc_tp_plans",
  "gc_tp_bf16_allgather_gemm",
  "gc_tp_bf16_gemm_allreduce",
  "gc_tp_bf16_gemm_reducescatter",
  "gc_tp_fp8_allgather_gemm",
  "gc_tp_fp8_gemm_allreduce",
  "gc_tp_fp8_scaled_gemm_allreduce",
  "gc_tp_fp8_scaled_gemm_reducescatter",
  "gc_tp_fp8_weight_only_gemm_allreduce",
  "gc_tp_nvfp4_gemm_allreduce",
  "gc_tp_nvfp4_weight_only_gemm_allreduce",
  "gc_tp_svdq_w8a8_allgather_gemm",
  "gc_tp_svdq_w8a8_gemm_allreduce",
  "gc_tp_svdq_w8a8_gemm_reducescatter",
})


def __getattr__(name: str):
  if name in _LAZY_GC_TP_EXPORTS:
    from . import gc_tp

    value = getattr(gc_tp, name)
    globals()[name] = value
    return value
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
