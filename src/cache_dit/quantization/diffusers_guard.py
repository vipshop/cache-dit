"""Fail-fast guard against re-quantizing components diffusers already quantized."""

from typing import Any, Optional


def _quantization_method_label(module: Any, quantizer: Any) -> str:
  """Resolve the diffusers quantization method name without importing diffusers.

  :param module: Component that may carry ``quantization_method``.
  :param quantizer: Optional ``hf_quantizer`` attached to the component.
  :returns: Method name string, or ``"unknown"`` when neither object exposes one.
  """

  method = getattr(module, "quantization_method", None)
  if method is None and quantizer is not None:
    config = getattr(quantizer, "quantization_config", None)
    method = getattr(config, "quant_method", None)
  if method is None:
    return "unknown"
  return str(getattr(method, "value", method))


def diffusers_quantized_reason(module: Any) -> Optional[str]:
  """Describe how diffusers quantized ``module``, or ``None`` when it is not quantized.

  Only the public diffusers lifecycle attributes ``is_quantized`` and ``hf_quantizer`` are read
  (``quantization_method`` and ``hf_quantizer.quantization_config.quant_method`` supply the label).
  A stale ``quantization_method`` left behind by ``dequantize()`` does not count, because diffusers
  clears ``is_quantized`` and removes ``hf_quantizer`` there. cache-dit's own private
  ``_is_quantized`` marker is ignored on purpose so its repeat-quantization guard keeps working.

  :param module: Candidate component, typically a transformer or text encoder root.
  :returns: ``"quantization_method='<method>', <flags>"`` or ``None``.
  """

  is_quantized = bool(getattr(module, "is_quantized", False))
  quantizer = getattr(module, "hf_quantizer", None)
  if not is_quantized and quantizer is None:
    return None
  method = _quantization_method_label(module, quantizer)
  flags = []
  if is_quantized:
    flags.append("is_quantized=True")
  if quantizer is not None:
    flags.append(f"hf_quantizer={type(quantizer).__name__}")
  return f"quantization_method={method!r}, {', '.join(flags)}"


def assert_not_diffusers_quantized(module: Any, *, component: Optional[str] = None) -> None:
  """Reject online quantization when diffusers has already quantized ``module``.

  :param module: Component cache-dit is about to quantize.
  :param component: Optional component name included in the error message.
  :raises ValueError: When diffusers already quantized ``module``.
  """

  reason = diffusers_quantized_reason(module)
  if reason is None:
    return
  label = (f"component '{component}' ({type(module).__name__})"
           if component else f"module ({type(module).__name__})")
  raise ValueError(f"Cannot online-quantize {label}: diffusers already quantized it ({reason}). "
                   "cache-dit does not quantize an already-quantized component a second time. "
                   "Either load the unquantized checkpoint and let cache-dit quantize it online, "
                   "or remove --quantize / quantize_config for this component and keep only "
                   "caching or parallelism.")
