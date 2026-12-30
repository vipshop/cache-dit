"""Guard native quantized linears against silent ``load_state_dict`` weight loss."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

__all__ = ["NativeQuantizedLinearMixin", "native_component_load"]

_NATIVE_COMPONENT_LOAD: ContextVar[bool] = ContextVar("cache_dit_native_component_load",
                                                      default=False)


@contextmanager
def native_component_load() -> Iterator[None]:
  """Exempt internal manifest-driven native component loading from the load guard.

  Native ``qweight``/``wscales`` buffers are non-persistent and restored right after
  ``load_state_dict`` inside ``_load_native_component`` (or left with an empty ``expected``
  set when ``bias=False``), so only that loader may bypass the fail-closed check.
  """
  token = _NATIVE_COMPONENT_LOAD.set(True)
  try:
    yield
  finally:
    _NATIVE_COMPONENT_LOAD.reset(token)


class NativeQuantizedLinearMixin:
  """Fail-closed load guard for native packed Linear modules with non-persistent buffers.

  This mixin intentionally defines neither ``__init__`` nor ``forward`` so subclass
  constructor signatures and forward MRO stay unchanged. Subclasses set
  ``_cache_dit_native_buffers_ready`` to ``False`` in ``__init__`` and call
  :meth:`mark_native_buffers_ready` after packing buffers in ``from_linear``.
  """

  _cache_dit_native_buffers_ready: bool = False

  def mark_native_buffers_ready(self) -> None:
    """Mark packed non-persistent buffers as materialized after manual population."""
    self._cache_dit_native_buffers_ready = True

  def _load_from_state_dict(
    self,
    state_dict: Any,
    prefix: str,
    local_metadata: dict,
    strict: bool,
    missing_keys: list,
    unexpected_keys: list,
    error_msgs: list,
  ) -> None:
    if _NATIVE_COMPONENT_LOAD.get():
      super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys,
                                    unexpected_keys, error_msgs)
      return

    error_count = len(error_msgs)
    if f"{prefix}weight" in state_dict:
      error_msgs.append(
        f"{prefix}weight: native quantized linear layers store packed non-persistent buffers "
        "(qweight/wscales), not a dense 'weight'. Load with load_quantized_component() / "
        "cache_dit.load() or call cache_dit.quantize() on a dense model.")

    buffers_unready = not getattr(self, "_cache_dit_native_buffers_ready", False)
    for name in self._non_persistent_buffers_set:
      buf = self._buffers.get(name)
      if buf is not None and buf.is_meta:
        buffers_unready = True
        break
    if buffers_unready:
      label = prefix.rstrip(".") or type(self).__name__
      error_msgs.append(
        f"{label}: native quantized buffers (qweight/wscales) have persistent=False and are "
        "not restored by load_state_dict. Use load_quantized_component() or cache_dit.load() "
        "to load a quantized checkpoint, or cache_dit.quantize() to quantize a dense model "
        "(call mark_native_buffers_ready() only after manually populating the packed buffers).")

    if len(error_msgs) == error_count:
      super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys,
                                    unexpected_keys, error_msgs)
