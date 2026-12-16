"""Online BF16-to-W8A8 quantization with the optional MindIE-SD runtime."""

from collections import Counter
from itertools import chain

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from ..logger import init_logger
from .config import QuantizeConfig
from .observers import QuantizeObserver

logger = init_logger(__name__)


def quantize_mindiesd_transformer(pipe, config: QuantizeConfig) -> None:
  """Quantize the single denoising Transformer owned by a pipeline."""
  from ..utils import assign_transformer, declare_repeated_blocks, iter_transformer_modules

  transformers = iter_transformer_modules(pipe)
  if len(transformers) != 1 or not isinstance(transformers[0][1], nn.Module):
    raise ValueError("MindIE-SD W8A8 requires a pipeline with one denoising Transformer.")
  name, transformer = transformers[0]
  declare_repeated_blocks(transformer)
  assign_transformer(pipe, quantize_mindiesd(transformer, config), name=name)


def require_mindiesd_runtime():
  """Resolve the online API and active Ascend device before loading weights."""
  from ..platforms import current_platform

  if current_platform.device_type != "npu" or not current_platform.is_accelerator_available():
    raise RuntimeError("MindIE-SD W8A8 requires an available Ascend NPU with torch_npu.")
  try:
    from mindiesd import OnlineQuantConfig, quantize
    from mindiesd.quantization.config import QuantAlgorithm

    dynamic = QuantAlgorithm.W8A8_DYNAMIC
    floating = QuantAlgorithm.W16A16
  except (ImportError, OSError, AttributeError) as exc:
    raise ImportError("MindIE-SD W8A8 requires a compatible mindiesd installation exposing "
                      "OnlineQuantConfig and the W8A8_DYNAMIC and W16A16 algorithms.") from exc

  device = torch.device("npu", current_platform.current_device())
  return device, quantize, OnlineQuantConfig, dynamic, floating


def quantize_mindiesd(module: nn.Module, config: QuantizeConfig) -> nn.Module:
  """Quantize eligible BF16 Linear layers on the current NPU, in place."""
  from ..utils import check_parallelized, check_quantized

  if not isinstance(module, nn.Module):
    raise TypeError(f"MindIE-SD W8A8 expects an nn.Module, got {type(module)}.")
  if getattr(module, "_mindiesd_quantization_incomplete", False):
    raise ValueError("MindIE-SD W8A8 conversion did not complete. Reload the original weights "
                     "before retrying.")
  if check_quantized(module):
    raise ValueError("MindIE-SD W8A8 requires a floating-point Transformer.")
  # TODO(tp-sp): support Ascend MindIE-SD W8A8 quantization on TensorParallelLinear layers.
  if check_parallelized(module) or (torch.distributed.is_initialized()
                                    and torch.distributed.get_world_size() > 1):
    raise ValueError("MindIE-SD W8A8 requires an unsharded, single-device Transformer.")

  device, quantize, online_config_type, dynamic, floating = require_mindiesd_runtime()
  modules = dict(module.named_modules(remove_duplicate=False))
  for tensor in chain(module.parameters(), module.buffers()):
    if isinstance(tensor, DTensor):
      raise ValueError("MindIE-SD W8A8 does not support sharded tensors.")
    if tensor.device.type != "cpu" and tensor.device != device:
      raise ValueError(f"MindIE-SD W8A8 expected CPU or {device} tensors, got {tensor.device}.")

  repeated = getattr(module, "_repeated_blocks", None) or config.repeated_blocks
  regions = ()
  if config.regional_quantize and repeated:
    regions = tuple(name for name, submodule in modules.items()
                    if type(submodule).__name__ in repeated)
    if not regions:
      raise ValueError(f"Regional MindIE-SD W8A8 found no blocks matching {repeated}.")
  elif config.regional_quantize:
    logger.warning(
      "%s declares no repeated blocks; MindIE-SD W8A8 will consider the whole "
      "Transformer.",
      type(module).__name__)

  # MindIE-SD visits each Linear object once and replaces its first name. Keep
  # aliased modules floating to preserve both sharing and all name exclusions.
  linears = {name: child for name, child in modules.items() if isinstance(child, nn.Linear)}
  counts = Counter(map(id, linears.values()))

  eligible = {}
  fallback_layers = {}
  for name, child in linears.items():
    if (not name or type(child) is not nn.Linear or counts[id(child)] > 1
        or child.weight.dtype != torch.bfloat16
        or (child.bias is not None and child.bias.dtype != torch.bfloat16)):
      fallback_layers[name] = floating
    elif regions and not any(not region or name.startswith(region + ".") for region in regions):
      fallback_layers[name] = floating
    elif config.filter_fn is not None and not config.filter_fn(child, name):
      fallback_layers[name] = floating
    elif any(pattern in name for pattern in config.exclude_layers):
      fallback_layers[name] = floating
    else:
      eligible[name] = (id(child), child.training)

  if not eligible:
    raise ValueError("MindIE-SD W8A8 found no eligible BF16 Linear layers. Check the model, "
                     "repeated_blocks and exclude_layers.")

  observer = None
  if config.observer is not None and config.observer.enabled:
    observer = QuantizeObserver(config.observer)
    observer.capture_references(module, layer_names=eligible)

  retained = {name: id(linears[name]) for name in fallback_layers}
  # Release references to the original modules before MindIE-SD installs the replacements.
  del child, linears, modules
  online_config = online_config_type(quant_type=dynamic, fallback_layers=fallback_layers)
  source = module
  source._mindiesd_quantization_incomplete = True
  module = quantize(source, online_config=online_config, dtype=torch.bfloat16)
  for name, (original_id, training) in eligible.items():
    replacement = module.get_submodule(name)
    weight = getattr(replacement, "weight", None)
    if id(replacement) == original_id or weight is None or weight.dtype != torch.int8:
      raise RuntimeError(f"MindIE-SD W8A8 did not install an INT8 Linear at {name!r}.")
    replacement.train(training)
  for name, original_id in retained.items():
    if id(module.get_submodule(name)) != original_id:
      raise RuntimeError(f"MindIE-SD W8A8 replaced a retained Linear at {name!r}.")
  # MindIE-SD creates INT8 weights on the active NPU but keeps bias on the
  # original device. Co-locate both with the retained floating-point layers.
  module.to(device)

  if observer is not None:
    observer.attach(module,
                    quantized_linears={name: module.get_submodule(name)
                                       for name in eligible})

  module._is_quantized = True
  module._quantize_config = config
  module._quantize_type = config.quant_type
  module._exclude_layers = list(config.exclude_layers)
  del source._mindiesd_quantization_incomplete
  retained_count = len(set(retained.values()))
  logger.info("MindIE-SD W8A8 quantized %d Linear layers and retained %d in floating point.",
              len(eligible), retained_count)
  if config.verbose:
    logger.info("MindIE-SD W8A8 quantized: %s; retained: %s", list(eligible), list(retained))
  return module
