"""Block input/output contracts used by the v2 scheduler."""

import dataclasses
import inspect
from typing import Any, Callable, Optional

import torch

from ...normalization.contracts import NormalizedModelContract
from ..forward_pattern import ForwardPattern


def switched_on(value: Any) -> bool:
  """Whether a forward argument counts as switching an optional branch on.

  `None`, `False`, `0`, `0.0`, `""` and empty containers all leave a branch off; tensors and
  other non-empty objects count as on. Probed watch lists and runtime checks must share this
  exact predicate so passing `0` at runtime never looks like switching a branch on.

  :param value: Argument value to classify.
  :returns: Whether the value switches a branch on.
  """
  if value is None:
    return False
  if torch.is_tensor(value):
    return True
  if isinstance(value, (bool, int, float, str, bytes)):
    return bool(value)
  if isinstance(value, (list, tuple, set, frozenset, dict)):
    return len(value) > 0
  return True


@dataclasses.dataclass(frozen=True)
class V2Contract:
  """Declare stock-model semantics that are not encoded by ``ForwardPattern``.

  The defaults describe the ordinary two-stream DBCache contract. Functional loop updates are
  deliberately not a cacheability flag: when control/hint inputs are present, adapters must list
  them in ``force_compute_inputs`` so v2 computes the pass instead of applying side effects a
  different number of times.

  :param hidden_name: Name of the evolving denoising input stream.
  :param encoder_name: Name of the second cached stream, or None for hidden-only stacks.
  :param hidden_output_index: Optional stock-output position of the hidden stream.
  :param readonly_names: Additional block inputs whose object identity must stay unchanged.
  :param allow_conditional_skips: Whether a stable, CFG-branch-local skip signature may cross Fn/Bn.
  :param force_compute_all: Whether every pass has functional loop updates requiring full compute.
  :param force_compute_inputs: Inputs that require an ordinary full-compute denoising pass.
  :param auxiliary_inputs: Inputs that require full compute without advancing cache history.
  :param geometry_inputs: Tensor inputs whose shape/origin changes require full compute.
  :param auxiliary_geometry_inputs: Geometry inputs whose changes denote an auxiliary pass.
  :param allowed_kv_modes: Optional replacement for the default None/extract/cached KV protocol.
  :param force_compute_kv_modes: KV modes that must compute every block.
  :param auxiliary_kv_modes: Forced KV modes that must not advance cache history.
  :param kv_mode_input: Optional container input that owns the KV mode instead of a forward kwarg.
  :param kv_mode_attribute: Mode attribute read from the container or its first layer.
  :param refresh_on_mode_transition: Refresh before a cacheable read following a forced pass.
  :param refresh_kv_modes: Read modes that trigger the transition refresh; defaults to ``inject``.
  :param normalized_surface: Optional normalized model surface contract consumed instead of stock fields.
  """

  hidden_name: str = "hidden_states"
  encoder_name: Optional[str] = "encoder_hidden_states"
  hidden_output_index: Optional[int] = None
  readonly_names: frozenset[str] = frozenset()
  allow_conditional_skips: bool = False
  force_compute_all: bool = False
  force_compute_inputs: frozenset[str] = frozenset()
  auxiliary_inputs: frozenset[str] = frozenset()
  geometry_inputs: frozenset[str] = frozenset()
  auxiliary_geometry_inputs: frozenset[str] = frozenset()
  allowed_kv_modes: Optional[frozenset[Optional[str]]] = None
  force_compute_kv_modes: frozenset[str] = frozenset()
  auxiliary_kv_modes: frozenset[str] = frozenset()
  kv_mode_input: Optional[str] = None
  kv_mode_attribute: str = "mode"
  refresh_on_mode_transition: bool = False
  refresh_kv_modes: Optional[frozenset[str]] = None
  normalized_surface: NormalizedModelContract = dataclasses.field(
    default_factory=NormalizedModelContract)


@dataclasses.dataclass
class BlockCall:
  """One physical block and its position in a logical cache stack."""

  block: torch.nn.Module
  index: int
  original_forward: Callable
  signature: inspect.Signature
  had_instance_forward: bool
  attribute: str = "forward"
  wrapper: Any = None
  output_kind: Optional[str] = None
  hidden_output_index: Optional[int] = None
  output_is_list: bool = False
  outer_forward: Optional[Any] = None


class BlockContract:
  """Bind and rebuild block streams without changing the transformer's loop."""

  def __init__(self, pattern: ForwardPattern, spec: Optional[V2Contract] = None):
    self.pattern = pattern
    self.spec = spec or V2Contract()
    normalized = getattr(self.spec, "normalized_surface", None)
    self.surface = (normalized
                    if normalized is not None and normalized.surface_id != "stock" else None)

  @property
  def hidden_name(self) -> str:
    return self.surface.hidden_name if self.surface is not None else self.spec.hidden_name

  @property
  def encoder_name(self) -> Optional[str]:
    return self.surface.encoder_name if self.surface is not None else self.spec.encoder_name

  @property
  def hidden_output_index(self) -> Optional[int]:
    return (self.surface.hidden_output_index
            if self.surface is not None else self.spec.hidden_output_index)

  @property
  def readonly_names(self) -> frozenset[str]:
    return self.surface.readonly_names if self.surface is not None else self.spec.readonly_names

  @property
  def allow_conditional_skips(self) -> bool:
    return (self.surface.allow_conditional_skips
            if self.surface is not None else self.spec.allow_conditional_skips)

  @property
  def allowed_kv_modes(self) -> Optional[frozenset[Optional[str]]]:
    return (self.surface.allowed_kv_modes
            if self.surface is not None else self.spec.allowed_kv_modes)

  @property
  def kv_mode_input(self) -> Optional[str]:
    return self.surface.kv_mode_input if self.surface is not None else self.spec.kv_mode_input

  def _resolve(self, name: str, default: Any = None):
    if self.surface is not None:
      return getattr(self.surface, name, default)
    return getattr(self.spec, name, default)

  @property
  def kv_mode_attribute(self) -> str:
    return self._resolve("kv_mode_attribute", "mode")

  @property
  def force_compute_all(self) -> bool:
    return self._resolve("force_compute_all", False)

  @property
  def force_compute_inputs(self) -> frozenset[str]:
    return self._resolve("force_compute_inputs", frozenset())

  @property
  def auxiliary_inputs(self) -> frozenset[str]:
    return self._resolve("auxiliary_inputs", frozenset())

  @property
  def geometry_inputs(self) -> frozenset[str]:
    return self._resolve("geometry_inputs", frozenset())

  @property
  def auxiliary_geometry_inputs(self) -> frozenset[str]:
    return self._resolve("auxiliary_geometry_inputs", frozenset())

  @property
  def force_compute_kv_modes(self) -> frozenset[str]:
    return self._resolve("force_compute_kv_modes", frozenset())

  @property
  def auxiliary_kv_modes(self) -> frozenset[str]:
    return self._resolve("auxiliary_kv_modes", frozenset())

  @property
  def refresh_on_mode_transition(self) -> bool:
    return self._resolve("refresh_on_mode_transition", False)

  @property
  def refresh_kv_modes(self) -> Optional[frozenset[str]]:
    return self._resolve("refresh_kv_modes", None)

  def bind(self, call: BlockCall, args, kwargs) -> tuple[Any, Any]:
    """Bind the hidden and optional encoder streams from one block invocation."""
    bound = call.signature.bind_partial(*args, **kwargs)
    hidden = bound.arguments.get(self.hidden_name)
    if hidden is None:
      raise ValueError(f"v2 block {call.index} did not receive required "
                       f"'{self.hidden_name}'.")
    encoder = None
    if not self.pattern.Forward_H_only and self.encoder_name is not None:
      encoder = bound.arguments.get(self.encoder_name)
    return hidden, encoder

  def replace(self, call: BlockCall, args, kwargs, hidden, encoder):
    """Replace cached streams in an invocation that must still execute its block."""
    bound = call.signature.bind_partial(*args, **kwargs)
    bound.arguments[self.hidden_name] = hidden
    if (not self.pattern.Forward_H_only and self.encoder_name is not None
        and self.encoder_name in call.signature.parameters):
      bound.arguments[self.encoder_name] = encoder
    return bound.args, bound.kwargs

  def validate_readonly(self, call: BlockCall, args, kwargs, cursor) -> None:
    """Check that auxiliary read-only streams are not rebuilt between block calls."""
    readonly_names = self.readonly_names
    if not readonly_names:
      return
    bound = call.signature.bind_partial(*args, **kwargs)
    identities = cursor.metadata.setdefault("readonly_stream_ids", {})
    for name in readonly_names:
      value = bound.arguments.get(name)
      marker = None if value is None else id(value)
      if call.index == 0:
        identities[name] = marker
      elif identities.get(name) != marker:
        raise RuntimeError(f"v2 block {call.index} rebuilt readonly stream '{name}'; "
                           "the declared stock contract requires the same object across blocks.")

  def _record_output(self, call: Optional[BlockCall], output, kind: str,
                     hidden_index: Optional[int]):
    if call is None:
      return
    call.output_kind = kind
    call.hidden_output_index = hidden_index
    call.output_is_list = isinstance(output, list)

  def split_output(self,
                   output,
                   encoder_input=None,
                   call: Optional[BlockCall] = None) -> tuple[Any, Any]:
    """Return ``(hidden, encoder)`` using the declared stock block contract."""
    if self.pattern in (ForwardPattern.Pattern_0, ForwardPattern.Pattern_1,
                        ForwardPattern.Pattern_2):
      if isinstance(output, torch.Tensor):
        self._record_output(call, output, "tensor", None)
        return output, encoder_input
      if not isinstance(output, (tuple, list)) or len(output) != 2:
        raise ValueError(f"v2 expected two block outputs for {self.pattern}, got {type(output)}.")
      hidden_index = (self.hidden_output_index if self.hidden_output_index is not None else
                      (0 if self.pattern.Return_H_First else 1))
      if hidden_index not in (0, 1):
        raise ValueError(f"v2 hidden_output_index must be 0 or 1, got {hidden_index}.")
      self._record_output(call, output, "tuple2", hidden_index)
      return output[hidden_index], output[1 - hidden_index]

    if isinstance(output, torch.Tensor):
      self._record_output(call, output, "tensor", None)
      return output, None
    if not isinstance(output, (tuple, list)):
      raise ValueError(f"v2 expected a tensor or tuple for {self.pattern}, got {type(output)}.")
    if len(output) == 1:
      self._record_output(call, output, "tuple1", 0)
      return output[0], None
    if len(output) != 2:
      raise ValueError(f"v2 expected at most two outputs for {self.pattern}, got {len(output)}.")
    if isinstance(output[1], torch.Tensor):
      hidden_index = (self.hidden_output_index if self.hidden_output_index is not None else
                      (0 if self.pattern.Return_H_First else 1))
      self._record_output(call, output, "tuple2", hidden_index)
      return output[hidden_index], output[1 - hidden_index]
    if isinstance(output[0], torch.Tensor):
      self._record_output(call, output, "tuple2", 0)
      return output[0], None
    raise ValueError(f"v2 could not identify hidden_states in outputs for {self.pattern}.")

  def make_output(self, hidden, encoder, call: BlockCall):
    """Rebuild the exact stock output shape observed for this physical block."""
    if call.output_kind == "tensor":
      return hidden
    if call.output_kind == "tuple1":
      output = (hidden, )
    elif call.output_kind == "tuple2":
      hidden_index = call.hidden_output_index
      if hidden_index not in (0, 1):
        raise RuntimeError(f"v2 block {call.index} has no validated hidden output position.")
      output = (hidden, encoder) if hidden_index == 0 else (encoder, hidden)
    else:
      raise RuntimeError(f"v2 block {call.index} has no stock output template; run a full-compute "
                         "pass before using cache.")
    return list(output) if call.output_is_list else output
