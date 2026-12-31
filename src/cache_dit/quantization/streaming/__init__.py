"""Bounded-memory streaming conversion for cache-dit native FP8/NVFP4 checkpoints."""

from __future__ import annotations

from typing import Any

__all__ = [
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
  "TensorRecord",
  "build_binding",
  "plan_tensor_parallel",
  "run_streaming_conversion",
]

_EXPORTS = {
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
