"""SVDQ W4A4 quantization entry points.

Call chain overview
-------------------

Offline quantization path used by tests and model conversion:

    tests.quantization._svdq_test_utils.quantize_toy_model(...)
        -> _quantize_svdq_w4a4_layer(...)
            -> standardize_calibration_activations(...)
            -> compute_smooth_scale(...)
            -> decompose_lowrank_residual(...)
            -> _compute_group_scales(...)
            -> export_raw_svdq_w4a4_state_dict(...)
                -> pack_svdq_w4a4_linear_tensors(...)
                    -> residual / scale
                    -> round to INT4 in [-8, 7]
                    -> SVDQWeightPacker.pack_weight(...)
                    -> SVDQWeightPacker.pack_scale(...)
            -> adapt_svdq_module_state_dict(...)
            -> SVDQW4A4Linear.from_linear(...)
            -> load_state_dict(...)

Runtime path after the packed tensors have been loaded:

    SVDQW4A4Linear.forward(...)
        -> quantize(...)
            -> svdq_quantize_w4a4(lora_layout='native', ...) for native runtime
            -> svdq_quantize_w4a4(lora_layout='row_major', ...) for default CuTe runtime
        -> forward_quant(...)
            -> svdq_gemm_w4a4(runtime='native', lora_layout='native', ...) for INT4/NVFP4 native
            -> svdq_gemm_w4a4(runtime='cute', lora_layout='row_major', ...) for default NVFP4 CuTe

Notes:
- The main flow quantizes weights offline in Python and stores packed
    qweight/wscales tensors in the module state dict.
- SVDQWeightPacker exists to serialize tensors into the warp-oriented W4A4
    kernel layout, not to define an arbitrary checkpoint packing format.
"""

from .fused import fused_gelu_mlp
from .fused import fused_gelu_proj
from .fused import fused_swiglu_mlp
from .linear import SVDQW4A4Linear
from .linear import SVDQW8A8Linear
from .linear import SVDQW4A8Linear
from .linear import SVDQW6A6Linear
from .linear import SVDQWNA4Linear
from .linear import SVDQW1A4Linear
from .linear import SVDQW2A4Linear
from .linear import SVDQW3A4Linear
from .linear import SVDQW4A4ShardLinear
from .linear import SVDQW4A8ShardLinear
from .linear import SVDQW6A6ShardLinear
from .linear import SVDQW8A8ShardLinear
from .linear import SVDQWNA4ShardLinear
from .passes import apply_passes
from .passes import BasePass
from .passes import DEFAULT_FUSED_MLP_PASSES
from .passes import FusedGegluMlpPass
from .passes import FusedGeluMlpPass
from .passes import FusedGeluProjPass
from .passes import FusedSwiGluMlpPass
from .passes import get_pass
from .passes import register_pass
from .quantizer import CalibrationInputs
from .quantizer import compute_smooth_scale
from .wNa8 import _quantize_svdq_w8a8
from .w6a6 import _quantize_svdq_w6a6
from .wNa8 import _quantize_svdq_w4a8
from .wNa4 import _quantize_svdq_wNa4
from .wNaN import quantize_svdq_wNaN
from .ptq import load_svdq
from .quantizer import _quantize_svdq_w4a4_layer
from .quantizer import standardize_calibration_activations
from .quantizer import validate_linear_geometry

__all__ = [
  "apply_passes",
  "BasePass",
  "DEFAULT_FUSED_MLP_PASSES",
  "FusedGegluMlpPass",
  "FusedGeluMlpPass",
  "fused_gelu_mlp",
  "fused_gelu_proj",
  "fused_swiglu_mlp",
  "FusedGeluProjPass",
  "FusedSwiGluMlpPass",
  "get_pass",
  "register_pass",
  "CalibrationInputs",
  "SVDQW4A4ShardLinear",
  "SVDQW4A8ShardLinear",
  "SVDQW6A6ShardLinear",
  "SVDQW8A8ShardLinear",
  "SVDQWNA4ShardLinear",
  "SVDQW4A4Linear",
  "compute_smooth_scale",
  "SVDQWNA4Linear",
  "SVDQW1A4Linear",
  "SVDQW2A4Linear",
  "SVDQW3A4Linear",
  "quantize_svdq_wNaN",
  "load_svdq",
  "SVDQW8A8Linear",
  "SVDQW4A8Linear",
  "SVDQW6A6Linear",
  "standardize_calibration_activations",
  "validate_linear_geometry",
]
