"""Cache-DiT's native online FP8 quantization backend."""

from .fused import fused_gelu_mlp
from .fused import fused_gelu_proj
from .fused import fused_swiglu_mlp
from .linear import FP8WeightOnlyLinear
from .linear import QW8A16Linear
from .linear import QW8A8Linear
from .linear import QW8WeightOnlyLinear
from .passes import apply_fused_mlp_passes
from .quantize import quantize_fp8

__all__ = [
  "FP8WeightOnlyLinear",
  "QW8A16Linear",
  "QW8A8Linear",
  "QW8WeightOnlyLinear",
  "apply_fused_mlp_passes",
  "fused_gelu_mlp",
  "fused_gelu_proj",
  "fused_swiglu_mlp",
  "quantize_fp8",
]
