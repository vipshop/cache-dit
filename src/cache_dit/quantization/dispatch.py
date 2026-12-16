import torch
import copy
from pathlib import Path
from typing import Optional
from .backend import QuantizeBackend
from .config import QuantizeConfig
from ..logger import init_logger

logger = init_logger(__name__)


# TODO(tp-sp): Gate unsupported quantization configs (SVDQ, FP4/MXFP4, bnb_4bit, SP per-tensor) on
# zero-DTensor native TP / TP-SP modules before dispatching to backend quantizers.
def _validate_module_tp_quantize(
  module: torch.nn.Module,
  quantize_config: QuantizeConfig,
) -> bool:
  from ..distributed.config import module_tp_flags, validate_tp_compatibility

  tp_backend, has_overlap, has_sp = module_tp_flags(module)
  if tp_backend != "native" and not has_overlap:
    return False
  svdq_kwargs = quantize_config.get_svdq_kwargs() if quantize_config.is_svdq() else {}
  svdq_offload = bool(
    svdq_kwargs.get("layerwise_offload") or svdq_kwargs.get("offload_quantized_layers_to_cpu"))
  validate_tp_compatibility(
    tp_backend=tp_backend,
    tp_overlap=has_overlap,
    tp_sequence_parallel=has_sp,
    quant_type=quantize_config.quant_type,
    offload_type="svdq" if svdq_offload else None,
    svdq_few_shot=quantize_config.is_svdq_dq_few_shot(),
  )
  for qtype in (quantize_config.precision_plan or {}).values():
    validate_tp_compatibility(
      tp_backend=tp_backend,
      tp_overlap=has_overlap,
      tp_sequence_parallel=False,
      quant_type=qtype,
    )
  return tp_backend == "native"


def quantize(
  module: torch.nn.Module,
  quantize_config: Optional[QuantizeConfig] = None,
  **kwargs,
) -> torch.nn.Module:
  """Quantize a module with the backend resolved from `QuantizeConfig`.

  :param module: The module to quantize in place or replace with a quantized variant.
  :param quantize_config: Structured quantization configuration. When omitted,
    legacy keyword arguments are converted into a `QuantizeConfig` for
    backward compatibility.
  :param kwargs: Additional keyword arguments forwarded to the underlying implementation.

  :returns: The quantized module produced by the selected quantization backend.
  """

  # For backward compatibility, we still accept the old style of quantization arguments,
  # but they will be ignored if quantize_config is specified.
  if quantize_config is None:
    if kwargs:
      logger.warning("The quantization arguments in kwargs will be deprecated, "
                     "please use QuantizeConfig to specify quantization configurations.")
      quantize_config = QuantizeConfig.from_kwargs(**kwargs)
    else:
      raise ValueError("quantize_config should be specified for quantization.")
  else:
    if kwargs:
      logger.warning("The quantization arguments in kwargs will be ignored since "
                     "quantize_config is specified, please use QuantizeConfig to "
                     "specify quantization configurations.")

  is_native_tp = _validate_module_tp_quantize(module, quantize_config)

  # Detach active TP overlap before quantization replaces layers, then rebind every original owner
  # on the legacy DTensor path.
  # TODO(tp-sp): Hot detach+rebind of an active IPC overlap session during late quantize() is not
  # yet supported on native TensorParallelLinear (TP-SP) modules; callers must quantize via
  # enable_cache() or release_tp_overlap() first.
  original_module = module
  rebind_tp_overlap = bool(getattr(module, "_cache_dit_tp_overlap_sessions", None))
  rebind_roots = [module]
  if rebind_tp_overlap:
    if is_native_tp:
      raise RuntimeError(
        "Cannot quantize a module while TP overlap is active; pass quantize_config to "
        "enable_cache() or call release_tp_overlap() before quantize().")
    from ..distributed.tp_overlap import _tp_overlap_rebind_roots, release_tp_overlap

    rebind_roots = _tp_overlap_rebind_roots(module)
    release_tp_overlap(module)

  # Dispatch according to the resolved backend and quant_type.
  if quantize_config.backend == QuantizeBackend.TORCHAO:
    from .torchao import quantize_ao

    module = quantize_ao(module, quantize_config, **kwargs)
  elif quantize_config.backend == QuantizeBackend.MINDIESD:
    from .mindiesd import quantize_mindiesd

    module = quantize_mindiesd(module, quantize_config)
  elif quantize_config.backend == QuantizeBackend.CACHE_DIT:
    if quantize_config.is_svdq():
      from .svdquant.wNaN import quantize_svdq_wNaN

      module = quantize_svdq_wNaN(module, quantize_config)
    elif quantize_config.quant_type == "nvfp4":
      from .fp4 import quantize_fp4

      module = quantize_fp4(module, quantize_config)
    elif quantize_config.is_mxfp4():
      from .mxfp4 import quantize_mxfp4

      module = quantize_mxfp4(module, quantize_config)
    else:
      from .fp8 import quantize_fp8

      module = quantize_fp8(module, quantize_config)
  else:
    raise ValueError(f"backend: {quantize_config.backend} is not supported now!")

  if rebind_tp_overlap:
    from ..distributed.tp_overlap import enable_tp_overlap

    enable_tp_overlap([module if root is original_module else root for root in rebind_roots])

  return module


def load(
  module: torch.nn.Module,
  quantize_config_or_path: QuantizeConfig | str,
) -> torch.nn.Module:
  """Load a serialized quantized module according to the inferred backend.

  :param module: The float module shell that should receive the quantized weights.
  :param quantize_config_or_path: Either a `QuantizeConfig` or a serialized checkpoint
  path. String paths currently imply cache-dit's native quantized format.

  :returns: The module with quantized weights or quantized submodules loaded.
  """

  if isinstance(quantize_config_or_path, str):
    component_dir = Path(quantize_config_or_path)
    if component_dir.is_dir() and (component_dir / "component_manifest.json").is_file():
      from .serialization import load_quantized_component

      return load_quantized_component(module, component_dir)

  if isinstance(quantize_config_or_path, QuantizeConfig):
    backend = quantize_config_or_path.backend
  elif isinstance(quantize_config_or_path, str):
    backend = QuantizeBackend.CACHE_DIT
  else:
    raise TypeError(
      "quantize_config_or_path must be a QuantizeConfig or a serialized checkpoint path, "
      f"got {type(quantize_config_or_path)}.")

  if backend == QuantizeBackend.CACHE_DIT:
    if isinstance(quantize_config_or_path,
                  QuantizeConfig) and not (quantize_config_or_path.is_svdq()):
      raise ValueError("Pass a component checkpoint directory containing component_manifest.json "
                       "to load native FP8/NVFP4 weights; QuantizeConfig loading only supports "
                       "SVDQuant.")
    from .svdquant.ptq import load_svdq

    return load_svdq(module, quantize_config_or_path)

  raise ValueError(f"backend: {backend} does not support module loading now.")


def remove_quantization_stats(module: torch.nn.Module) -> torch.nn.Module:
  """Remove cache-dit quantization bookkeeping attributes from a module.

  Installed fused forward patches are intentionally not reverted; re-quantize a float module to
  rebuild its pass state. This helper only removes metadata.

  :param module: Module that may carry cache-dit quantization metadata.
  :returns: The same module with the quantization-related bookkeeping fields removed from the root
    module and any configured extra quantized modules.
  """

  components_to_quantize = None
  if hasattr(module, "_quantize_config"):
    components_to_quantize = copy.deepcopy(module._quantize_config.components_to_quantize, )

  def _remove_quantization_stats(module: torch.nn.Module) -> None:
    if hasattr(module, "_svdq_cleanup_pending_quantization"):
      module._svdq_cleanup_pending_quantization()
    if hasattr(module, "_quantize_config"):
      del module._quantize_config
    if hasattr(module, "_is_quantized"):
      del module._is_quantized
    if hasattr(module, "_quantize_type"):
      del module._quantize_type
    if hasattr(module, "_exclude_layers"):
      del module._exclude_layers
    if hasattr(module, "_svdq_quantized_layers"):
      del module._svdq_quantized_layers
    if hasattr(module, "_svdq_kwargs"):
      del module._svdq_kwargs
    if hasattr(module, "_svdq_checkpoint_path"):
      del module._svdq_checkpoint_path
    if hasattr(module, "_svdq_runtime_quantize_time_s"):
      del module._svdq_runtime_quantize_time_s
    if hasattr(module, "_svdq_runtime_quantized_after_forwards"):
      del module._svdq_runtime_quantized_after_forwards
    if hasattr(module, "_svdq_fused_mlp_targets"):
      del module._svdq_fused_mlp_targets
    if hasattr(module, "_svdq_fused_mlp_passes"):
      del module._svdq_fused_mlp_passes
    if hasattr(module, "_svdq_fused_mlp_skipped"):
      del module._svdq_fused_mlp_skipped
    if hasattr(module, "_fp8_quantized_layers"):
      del module._fp8_quantized_layers
    if hasattr(module, "_fp8_skipped_layers"):
      del module._fp8_skipped_layers
    if hasattr(module, "_fp8_fused_mlp_targets"):
      del module._fp8_fused_mlp_targets
    if hasattr(module, "_fp4_quantized_layers"):
      del module._fp4_quantized_layers
    if hasattr(module, "_fp4_skipped_layers"):
      del module._fp4_skipped_layers
    if hasattr(module, "_fp4_fused_mlp_targets"):
      del module._fp4_fused_mlp_targets
    if hasattr(module, "_mxfp4_quantized_layers"):
      del module._mxfp4_quantized_layers
    if hasattr(module, "_mxfp4_skipped_layers"):
      del module._mxfp4_skipped_layers

  _remove_quantization_stats(module)

  # Only use 1 depth for the recursion of removing stats in sub modules.
  if components_to_quantize is not None:
    from ..utils import parse_extra_modules

    extra_modules = parse_extra_modules(module, components_to_quantize)
    for extra_module in extra_modules:
      _remove_quantization_stats(extra_module)
  return module
