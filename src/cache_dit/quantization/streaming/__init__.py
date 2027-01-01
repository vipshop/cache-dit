"""Bounded-memory streaming conversion for native FP8/NVFP4 and SVDQ checkpoints."""

from __future__ import annotations

from typing import Any

__all__ = [
  "SUPPORTED_STREAMING_DESCRIPTION",
  "SVDQ_PTQ_STREAMING_REASON",
  "BindingRecord",
  "ComponentBinding",
  "CopyJob",
  "FileRecord",
  "LinearJob",
  "ResourceMonitor",
  "ShardedSafetensorsWriter",
  "SourceReader",
  "SourceSlice",
  "SourceWeightIndex",
  "StreamingJournal",
  "SvdqJobContext",
  "TensorRecord",
  "build_binding",
  "plan_tensor_parallel",
  "quantize_svdq_local_linear",
  "run_streaming_conversion",
  "streaming_quant_supported",
]

_EXPORTS = {
  "SUPPORTED_STREAMING_DESCRIPTION": (".support", "SUPPORTED_STREAMING_DESCRIPTION"),
  "SVDQ_PTQ_STREAMING_REASON": (".support", "SVDQ_PTQ_STREAMING_REASON"),
  "BindingRecord": (".binding", "BindingRecord"),
  "ComponentBinding": (".binding", "ComponentBinding"),
  "CopyJob": (".binding", "CopyJob"),
  "LinearJob": (".binding", "LinearJob"),
  "SourceSlice": (".binding", "SourceSlice"),
  "SourceWeightIndex": (".binding", "SourceWeightIndex"),
  "build_binding": (".binding", "build_binding"),
  "plan_tensor_parallel": (".binding", "plan_tensor_parallel"),
  "FileRecord": (".writer", "FileRecord"),
  "ShardedSafetensorsWriter": (".writer", "ShardedSafetensorsWriter"),
  "TensorRecord": (".writer", "TensorRecord"),
  "StreamingJournal": (".journal", "StreamingJournal"),
  "SvdqJobContext": (".svdq", "SvdqJobContext"),
  "quantize_svdq_local_linear": (".svdq", "quantize_svdq_local_linear"),
  "streaming_quant_supported": (".support", "streaming_quant_supported"),
  "ResourceMonitor": (".runner", "ResourceMonitor"),
  "SourceReader": (".runner", "SourceReader"),
  "run_streaming_conversion": (".runner", "run_streaming_conversion"),
}


def __getattr__(name: str) -> Any:
  target = _EXPORTS.get(name)
  if target is None:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  import importlib

  module_name, attribute = target
  module = importlib.import_module(module_name, __name__)
  return getattr(module, attribute)
