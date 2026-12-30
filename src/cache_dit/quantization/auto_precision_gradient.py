"""Teacher-forced gradient attribution for ``auto_precision`` (AP-6).

``policy="gradient"`` measures, for every candidate low-precision layer, how far the quantized
module output moves along the direction that layer is responsible for, and projects that error
onto the layer's own output Jacobian. One gradient step is a three-phase measurement of the root
module:

* ``reference`` runs the BF16 surface under ``no_grad`` and records the root inputs, the root
  outputs and every candidate's BF16-trajectory input/output,
* ``quantized`` rebuilds the low-precision surface, replays the recorded root inputs and records
  the low root outputs plus a teacher-forced local low evaluation of every candidate at its
  recorded BF16 input,
* ``reference_grad`` restores the BF16 surface, replays the recorded root inputs with autograd
  enabled and measured saved-tensor offload, and hands one globally normalised multi-output
  gradient to exactly one ``torch.autograd.backward`` call.

Nothing here routes gradient statistics through the observer or ``aggregate_group_scores``:
per-layer gradient scores are means of ``|signed_dot|``, and group scores/benefits are the sums
of their member-layer scores.
"""

import contextlib
import gc
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import torch
from torch import nn

from ..logger import init_logger
from .auto_precision_distributed import DistributedContext
from .auto_precision_transaction import AutoPrecisionTransaction
from .config import QuantizeConfig
from .precision_plan import LayerMeta, require_exact_quantized_layers, run_group

logger = init_logger(__name__)

_GRADIENT_PHASES = ("reference", "quantized", "reference_grad")
_CONSISTENCY_WINDOW = (0.7, 1.3)
_ALIGNMENT_ERROR = 1e-2
_ALIGNMENT_WARNING = 1e-3
_NO_SIGNAL_RATIO = 1e-12
_SCALAR_TYPES = (bool, int, float, str)


class GradientCalibrationError(RuntimeError):
  """Raised when gradient calibration cannot produce trustworthy attributions."""


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
  cpu = tensor.detach().to("cpu").contiguous()
  if cpu.numel() == 0:
    return b""
  try:
    return cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
  except (RuntimeError, TypeError, ValueError):
    storage = cpu.untyped_storage()
    offset = cpu.storage_offset() * cpu.element_size()
    nbytes = cpu.numel() * cpu.element_size()
    return bytes(storage[offset:offset + nbytes])


def _tensor_digest(tensor: torch.Tensor) -> str:
  return hashlib.sha256(_tensor_bytes(tensor)).hexdigest()


def _tensor_nbytes(tensor: torch.Tensor) -> int:
  return int(tensor.numel()) * int(tensor.element_size())


@dataclass(frozen=True)
class _TensorReplay:
  """One recorded root argument tensor plus the metadata needed to replay it."""

  cpu: torch.Tensor
  device: torch.device
  dtype: torch.dtype
  shape: tuple[int, ...]
  digest: str


def _record_replay(value: Any, path: str) -> Any:
  """Deep-copy one root argument node into replayable nodes.

  :param value: Argument node to copy.
  :param path: Human-readable position used in error messages.
  :returns: Scalars, :class:`_TensorReplay` nodes or copied container nodes.
  :raises GradientCalibrationError: When the structure is not replayable.
  """

  if value is None or type(value) in _SCALAR_TYPES:
    return value
  if isinstance(value, torch.Tensor):
    if value.layout != torch.strided or value.is_meta:
      raise GradientCalibrationError(
        f"auto_precision gradient cannot replay root argument {path}: only dense strided tensors "
        f"are supported, got layout {value.layout} and is_meta={value.is_meta}.")
    return _TensorReplay(cpu=value.detach().to("cpu", copy=True),
                         device=value.device,
                         dtype=value.dtype,
                         shape=tuple(int(dim) for dim in value.shape),
                         digest=_tensor_digest(value))
  if type(value) is tuple:
    return tuple(_record_replay(item, f"{path}[{index}]") for index, item in enumerate(value))
  if type(value) is list:
    return [_record_replay(item, f"{path}[{index}]") for index, item in enumerate(value)]
  if type(value) is dict:
    result: dict[Any, Any] = {}
    for key, item in value.items():
      if key is not None and type(key) not in _SCALAR_TYPES:
        raise GradientCalibrationError(
          f"auto_precision gradient cannot replay root argument {path}: keyword {key!r} has "
          f"unsupported type {type(key).__name__}.")
      result[key] = _record_replay(item, f"{path}[{key!r}]")
    return result
  raise GradientCalibrationError(
    f"auto_precision gradient cannot replay root argument {path} of type "
    f"{type(value).__name__}; only None, bool, int, float, str, torch.Tensor, tuple, list and "
    "dict containers with a well-defined recursive copy are supported. Wrap or drop dynamic "
    "objects before calibrating.")


def _replay_host_bytes(node: Any) -> int:
  if isinstance(node, _TensorReplay):
    return _tensor_nbytes(node.cpu)
  if type(node) in (tuple, list):
    return sum(_replay_host_bytes(item) for item in node)
  if type(node) is dict:
    return sum(_replay_host_bytes(item) for item in node.values())
  return 0


def _replay_devices(node: Any) -> set[torch.device]:
  if isinstance(node, _TensorReplay):
    return {node.device}
  if type(node) in (tuple, list):
    devices: set[torch.device] = set()
    for item in node:
      devices |= _replay_devices(item)
    return devices
  if type(node) is dict:
    devices = set()
    for item in node.values():
      devices |= _replay_devices(item)
    return devices
  return set()


def _rebuild_replay(node: Any, path: str) -> tuple[Any, list[tuple[torch.Tensor, str]]]:
  """Rebuild a recorded argument node with fresh tensors on their recorded device/dtype.

  :param node: Recorded replay node.
  :param path: Human-readable position used in error messages.
  :returns: The rebuilt value and every rebuilt tensor paired with its recorded digest.
  :raises GradientCalibrationError: When the rebuilt shape no longer matches the record.
  """

  if isinstance(node, _TensorReplay):
    tensor = node.cpu.clone().to(device=node.device, dtype=node.dtype)
    if tuple(int(dim) for dim in tensor.shape) != node.shape:
      raise GradientCalibrationError(
        f"auto_precision gradient replay produced shape {tuple(tensor.shape)} for {path}, "
        f"expected {node.shape}.")
    return tensor, [(tensor, node.digest)]
  if type(node) is tuple:
    items = [_rebuild_replay(item, f"{path}[{index}]") for index, item in enumerate(node)]
    return tuple(item[0] for item in items), [ref for item in items for ref in item[1]]
  if type(node) is list:
    items = [_rebuild_replay(item, f"{path}[{index}]") for index, item in enumerate(node)]
    return [item[0] for item in items], [ref for item in items for ref in item[1]]
  if type(node) is dict:
    rebuilt: dict[Any, Any] = {}
    refs: list[tuple[torch.Tensor, str]] = []
    for key, item in node.items():
      value, item_refs = _rebuild_replay(item, f"{path}[{key!r}]")
      rebuilt[key] = value
      refs.extend(item_refs)
    return rebuilt, refs
  return node, []


@dataclass(frozen=True)
class _FlatOutput:
  """Shape and position of one flattened root output tensor."""

  index: int
  shape: tuple[int, ...]
  dtype: torch.dtype
  device: torch.device
  numel: int
  offset: int


def _flatten_outputs(output: Any) -> list[torch.Tensor]:
  """Flatten a Tensor, a single-level tensor sequence or an object exposing ``.sample``.

  :param output: Root forward output.
  :returns: Tensor outputs in flatten order.
  :raises GradientCalibrationError: When the output structure is unsupported.
  """

  if isinstance(output, torch.Tensor):
    return [output]
  if type(output) in (tuple, list):
    if not output:
      raise GradientCalibrationError(
        "auto_precision gradient cannot flatten an empty root output sequence.")
    items = list(output)
    if not all(isinstance(item, torch.Tensor) for item in items):
      raise GradientCalibrationError(
        "auto_precision gradient can only flatten a single-level sequence of tensors; got "
        f"{sorted({type(item).__name__ for item in items})}.")
    return items
  sample = getattr(output, "sample", None)
  if isinstance(sample, torch.Tensor):
    return [sample]
  raise GradientCalibrationError(
    "auto_precision gradient can only flatten a Tensor, a single-level sequence of Tensors or an "
    f"object with a tensor '.sample' attribute; got {type(output).__name__}.")


class _SavedTensorStash:
  """Innermost saved-tensor hook pair that offloads to CPU and accounts every saved byte."""

  def __init__(self) -> None:
    self._entries: list[tuple[torch.device, torch.Tensor]] = []
    self.bytes = 0
    self.pack_calls = 0

  def pack(self, tensor: torch.Tensor) -> tuple[torch.device, torch.Tensor]:
    """Copy one saved tensor to CPU and account the exact retained bytes."""
    packed = tensor.detach().to("cpu", copy=True)
    self._entries.append((tensor.device, packed))
    self.bytes += _tensor_nbytes(packed)
    self.pack_calls += 1
    return tensor.device, packed

  def unpack(self, packed: tuple[torch.device, torch.Tensor]) -> torch.Tensor:
    """Restore one packed saved tensor onto its recorded device."""
    device, tensor = packed
    return tensor.to(device)

  def release(self) -> None:
    self._entries.clear()
    self.bytes = 0


class _PhaseCapture:
  """Everything one measured phase captured, plus the cleanup needed after it."""

  def __init__(self, phase: str) -> None:
    self.phase = phase
    self.signature: tuple[_FlatOutput, ...] = ()
    self.cpu_outputs: list[torch.Tensor] = []
    self.live_outputs: list[torch.Tensor] = []
    self.source_refs: list[tuple[torch.Tensor, int]] = []
    self.replayed_refs: list[tuple[torch.Tensor, str]] = []
    self.candidate_calls: dict[str, int] = {}
    self.layer_x: dict[str, torch.Tensor] = {}
    self.layer_y: dict[str, torch.Tensor] = {}
    self.layer_x_device: dict[str, torch.device] = {}
    self.gradients: dict[str, torch.Tensor] = {}
    self.saved: _SavedTensorStash | None = None
    self.original_requires_grad: list[tuple[nn.Parameter, bool]] = []
    self.parameter_handles: list[Any] = []
    self.wall_seconds = 0.0
    self._released = False

  def check_versions(self) -> None:
    """Fail closed when any recorded source tensor was mutated in place."""
    for tensor, version in self.source_refs:
      if tensor._version != version:
        raise GradientCalibrationError(
          f"auto_precision gradient detected an in-place mutation of a source tensor during the "
          f"{self.phase!r} phase (version {tensor._version} != recorded {version}); a downstream "
          "in-place update would silently break the recorded statistics.")

  def check_replayed_digests(self) -> None:
    """Fail closed when a replayed root input no longer matches its recorded content."""
    for tensor, digest in self.replayed_refs:
      if _tensor_digest(tensor) != digest:
        raise GradientCalibrationError(
          f"auto_precision gradient replayed input content changed during the {self.phase!r} "
          "phase; the forced replay must stay bit-identical to the reference input.")

  def release(self) -> list[str]:
    """Drop device and host references and restore the autograd surface.

    :returns: Problems found while restoring (non-``None`` parameter gradients); they are cleared
      and reported rather than shadowing an in-flight failure.
    """

    if self._released:
      return []
    self._released = True
    problems: list[str] = []
    if self.original_requires_grad:
      for parameter, _flag in self.original_requires_grad:
        if parameter.grad is not None:
          problems.append(f"parameter id={id(parameter)} retained a gradient")
      for parameter, flag in self.original_requires_grad:
        if parameter.grad is not None:
          parameter.grad = None
        parameter.requires_grad_(flag)
      self.original_requires_grad = []
    for handle in self.parameter_handles:
      handle.remove()
    self.parameter_handles = []
    if self.saved is not None:
      self.saved.release()
    self.live_outputs = []
    self.source_refs = []
    self.replayed_refs = []
    self.cpu_outputs = []
    self.layer_x = {}
    self.layer_y = {}
    self.layer_x_device = {}
    self.gradients = {}
    return problems


def _iter_tensors(node: Any) -> list[torch.Tensor]:
  if isinstance(node, torch.Tensor):
    return [node]
  if type(node) in (tuple, list):
    tensors: list[torch.Tensor] = []
    for item in node:
      tensors.extend(_iter_tensors(item))
    return tensors
  if type(node) is dict:
    tensors = []
    for item in node.values():
      tensors.extend(_iter_tensors(item))
    return tensors
  return []


@dataclass
class _PhaseRuntime:
  """Mutable state of the single root call observed in one phase."""

  calls: int = 0
  in_flight: bool = False
  post_calls: int = 0
  output: Any = None
  replayed_refs: list[tuple[torch.Tensor, str]] = field(default_factory=list)
  input_refs: list[tuple[torch.Tensor, int]] = field(default_factory=list)


class _GradientPhaseRunner:
  """Run exactly one measured root forward per gradient calibration phase.

  Exactly one non-nested ``module(...)`` call must happen per phase. The callback runs through the
  shared calibration callback dispatcher and its return value is never used as the root output.
  Inputs recorded by the ``reference`` phase are replayed verbatim to the later phases.
  """

  def __init__(self,
               module: nn.Module,
               callback: Any,
               call_plan: Any,
               *,
               candidates: Iterable[str] = (),
               phase_guard: Any = None) -> None:
    if not isinstance(module, nn.Module):
      raise TypeError(f"gradient calibration expects an nn.Module root, got {type(module)}.")
    if not callable(callback):
      raise TypeError("gradient calibration expects a callable calibration_fn, got "
                      f"{type(callback)}.")
    self.module = module
    self.callback = callback
    self.call_plan = call_plan
    self.candidates = tuple(dict.fromkeys(str(name) for name in candidates))
    self.phase_guard = phase_guard
    self.phase_forwards = 0
    self._replay_args: Any = None
    self._replay_kwargs: Any = None
    self._replay_recorded = False
    self._rng_cpu: torch.Tensor | None = None
    self._rng_cuda: dict[int, torch.Tensor] = {}

  @property
  def replay_host_bytes(self) -> int:
    """Host bytes currently retained by the recorded replay inputs."""
    return _replay_host_bytes(self._replay_args) + _replay_host_bytes(self._replay_kwargs)

  def run(self, phase: str) -> _PhaseCapture:
    """Run one phase and return everything the state machine needs.

    :param phase: ``reference``, ``quantized`` or ``reference_grad``.
    :returns: The measured phase capture; the caller owns its release.
    :raises ValueError: When ``phase`` is unknown.
    :raises GradientCalibrationError: When the measured phase is not trustworthy.
    """

    if phase not in _GRADIENT_PHASES:
      raise ValueError(f"Unknown gradient calibration phase {phase!r}; expected one of "
                       f"{list(_GRADIENT_PHASES)}.")
    grad_phase = phase == "reference_grad"
    if phase != "reference" and not self._replay_recorded:
      raise GradientCalibrationError(
        "auto_precision gradient requires the 'reference' phase before "
        f"{phase!r}; forced input replay has nothing to replay yet.")
    capture = _PhaseCapture(phase)
    if grad_phase:
      capture.saved = _SavedTensorStash()
    runtime = _PhaseRuntime()
    handles: list[Any] = []
    started = time.perf_counter()
    try:
      if grad_phase:
        self._enter_grad_phase(capture)
      handles.extend(self._install_root_hooks(runtime, phase))
      handles.extend(self._install_candidate_hooks(capture, phase))
      self.phase_forwards += 1
      if grad_phase:
        with torch.enable_grad():
          with torch.autograd.graph.saved_tensors_hooks(capture.saved.pack, capture.saved.unpack):
            self._invoke(phase)
      else:
        with torch.no_grad():
          self._invoke(phase)
      self._finish_phase(runtime, capture, phase)
    except BaseException:
      capture.release()
      raise
    finally:
      for handle in handles:
        handle.remove()
      capture.wall_seconds = time.perf_counter() - started
    return capture

  def _invoke(self, phase: str) -> None:
    from .auto_precision import _invoke_calibration_callback

    with contextlib.ExitStack() as stack:
      if self.phase_guard is not None:
        stack.enter_context(self.phase_guard())
      _invoke_calibration_callback(self.callback,
                                   self.module,
                                   self.call_plan,
                                   policy="gradient",
                                   phase=phase)

  def _install_root_hooks(self, runtime: _PhaseRuntime, phase: str) -> list[Any]:

    def _pre_hook(_module, args, kwargs):
      return self._root_pre_hook(runtime, phase, args, kwargs)

    def _post_hook(_module, _args, _kwargs, output):
      self._root_post_hook(runtime, output)

    pre_handle = self.module.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    try:
      post_handle = self.module.register_forward_hook(_post_hook,
                                                      with_kwargs=True,
                                                      always_call=True)
    except BaseException:
      pre_handle.remove()
      raise
    return [pre_handle, post_handle]

  def _root_pre_hook(self, runtime: _PhaseRuntime, phase: str, args: Any, kwargs: Any) -> Any:
    if runtime.in_flight:
      raise GradientCalibrationError(
        f"auto_precision gradient observed a nested root forward call during the {phase!r} "
        "phase; each phase must contain exactly one non-nested module(...) call.")
    if runtime.calls:
      raise GradientCalibrationError(
        f"auto_precision gradient observed multiple root forward calls during the {phase!r} "
        "phase; one gradient step measures the root module exactly once per phase.")
    runtime.calls += 1
    runtime.in_flight = True
    if phase == "reference":
      self._replay_args = _record_replay(tuple(args), "args")
      self._replay_kwargs = _record_replay(dict(kwargs), "kwargs")
      self._replay_recorded = True
      self._save_rng()
      runtime.input_refs = [(tensor, tensor._version)
                            for tensor in _iter_tensors((tuple(args), dict(kwargs)))]
      return None
    rebuilt_args, argument_refs = _rebuild_replay(self._replay_args, "args")
    rebuilt_kwargs, keyword_refs = _rebuild_replay(self._replay_kwargs, "kwargs")
    runtime.replayed_refs = argument_refs + keyword_refs
    runtime.input_refs = [(tensor, tensor._version) for tensor, _digest in runtime.replayed_refs]
    # Restore the RNG state saved by the reference pre-hook right before this forward runs, so a
    # callback that consumes phase-dependent randomness before module(...) cannot desynchronise
    # the three measured forwards.
    self._restore_rng()
    return rebuilt_args, rebuilt_kwargs

  def _root_post_hook(self, runtime: _PhaseRuntime, output: Any) -> None:
    runtime.in_flight = False
    runtime.post_calls += 1
    if runtime.post_calls > 1:
      # A rejected nested or repeated root call still unwinds through the always-called post
      # hook; the first recorded output and the pre-hook error stay authoritative.
      return
    runtime.output = output

  def _finish_phase(self, runtime: _PhaseRuntime, capture: _PhaseCapture, phase: str) -> None:
    if runtime.calls == 0:
      raise GradientCalibrationError(
        f"auto_precision gradient {phase!r} phase never called the root module; calibration_fn "
        "must call the root module through module(...) and not module.forward(...).")
    if runtime.in_flight or runtime.post_calls == 0:
      raise GradientCalibrationError(
        f"auto_precision gradient {phase!r} phase left the root forward unclosed; the root call "
        "was interrupted before the post-forward hook ran.")
    if runtime.output is None:
      raise GradientCalibrationError(
        f"auto_precision gradient {phase!r} phase produced no root output; the root forward "
        "raised an exception that the calibration callback swallowed, or returned None. Gradient "
        "phases must not swallow forward failures.")
    outputs = _flatten_outputs(runtime.output)
    capture.replayed_refs = list(runtime.replayed_refs)
    capture.source_refs.extend(runtime.input_refs)
    signature: list[_FlatOutput] = []
    cpu_outputs: list[torch.Tensor] = []
    offset = 0
    for index, tensor in enumerate(outputs):
      if tensor.layout != torch.strided or tensor.is_meta:
        raise GradientCalibrationError(
          f"auto_precision gradient cannot measure root output {index} with layout "
          f"{tensor.layout} or a meta device in the {phase!r} phase.")
      if not bool(torch.isfinite(tensor.detach()).all()):
        raise GradientCalibrationError(
          f"auto_precision gradient measured non-finite values in root output {index} during the "
          f"{phase!r} phase.")
      numel = int(tensor.numel())
      signature.append(
        _FlatOutput(index=index,
                    shape=tuple(int(dim) for dim in tensor.shape),
                    dtype=tensor.dtype,
                    device=tensor.device,
                    numel=numel,
                    offset=offset))
      offset += numel
      cpu_outputs.append(tensor.detach().to("cpu", copy=True))
    capture.signature = tuple(signature)
    capture.cpu_outputs = cpu_outputs
    if phase == "reference_grad":
      for index, tensor in enumerate(outputs):
        if not tensor.requires_grad:
          raise GradientCalibrationError(
            f"auto_precision gradient root output {index} does not require grad during the "
            "'reference_grad' phase; do not run gradient calibration inside torch.no_grad() or "
            "torch.inference_mode(), and make sure the output depends on a candidate weight.")
      capture.live_outputs = list(outputs)
    capture.check_versions()
    capture.check_replayed_digests()
    runtime.output = None

  def _install_candidate_hooks(self, capture: _PhaseCapture, phase: str) -> list[Any]:
    handles: list[Any] = []
    try:
      for name in self.candidates:
        layer = self.module.get_submodule(name)
        handle = layer.register_forward_hook(self._candidate_hook(capture, phase, name),
                                             with_kwargs=True)
        handles.append(handle)
    except BaseException:
      for handle in handles:
        handle.remove()
      raise
    return handles

  def _candidate_hook(self, capture: _PhaseCapture, phase: str, name: str):

    def hook(_module, args, kwargs, output):
      calls = capture.candidate_calls.get(name, 0) + 1
      capture.candidate_calls[name] = calls
      if calls > 1:
        raise GradientCalibrationError(
          f"candidate layer {name!r} was called {calls} times during the {phase!r} phase; "
          "gradient calibration requires exactly one call per candidate per root forward and "
          "never overwrites, defaults or sums repeated calls.")
      if len(args) != 1 or kwargs:
        raise GradientCalibrationError(
          f"candidate layer {name!r} must be called as layer(input) during the {phase!r} phase; "
          f"got {len(args)} positional and {sorted(kwargs)} keyword argument(s).")
      value = args[0]
      if not isinstance(value, torch.Tensor) or not isinstance(output, torch.Tensor):
        raise GradientCalibrationError(
          f"candidate layer {name!r} must map one tensor to one tensor during the {phase!r} "
          f"phase; got input {type(value).__name__} and output {type(output).__name__}.")
      capture.source_refs.append((value, value._version))
      capture.source_refs.append((output, output._version))
      if phase == "reference":
        capture.layer_x[name] = value.detach().to("cpu", copy=True)
        capture.layer_y[name] = output.detach().to("cpu", copy=True)
        capture.layer_x_device[name] = value.device
      elif phase == "reference_grad":
        if not torch.is_grad_enabled() or not output.requires_grad:
          raise GradientCalibrationError(
            f"candidate layer {name!r} output does not require grad during the 'reference_grad' "
            "phase; do not wrap this phase in torch.no_grad() or torch.inference_mode() and make "
            "sure the candidate weight requires grad.")
        output.register_hook(self._grad_hook(capture, name))

    return hook

  def _grad_hook(self, capture: _PhaseCapture, name: str):

    def hook(gradient):
      if name in capture.gradients:
        raise GradientCalibrationError(
          f"candidate layer {name!r} received more than one output gradient; gradient "
          "calibration performs exactly one global backward per signaled gradient step.")
      if gradient is None:
        raise GradientCalibrationError(
          f"candidate layer {name!r} received an undefined output gradient during the backward "
          "pass.")
      capture.gradients[name] = gradient.detach().to("cpu", copy=True)

    return hook

  def _enter_grad_phase(self, capture: _PhaseCapture) -> None:
    if torch.is_inference_mode_enabled():
      raise GradientCalibrationError(
        "auto_precision gradient 'reference_grad' cannot run inside torch.inference_mode(); "
        "inference tensors cannot participate in the measured autograd graph.")
    for name in self.candidates:
      layer = self.module.get_submodule(name)
      if type(layer) is not nn.Linear:
        raise GradientCalibrationError(
          "auto_precision gradient requires every captured target to be an exact nn.Linear BF16 "
          f"shell during 'reference_grad'; candidate {name!r} is {type(layer).__name__}.")
      weight = getattr(layer, "weight", None)
      if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
        raise GradientCalibrationError(
          "auto_precision gradient requires BF16 candidate weights during 'reference_grad'; "
          f"candidate {name!r} has weight dtype "
          f"{getattr(weight, 'dtype', type(weight).__name__)}.")
    dirty = [
      name for name, parameter in self.module.named_parameters() if parameter.grad is not None
    ]
    if dirty:
      raise GradientCalibrationError(
        f"auto_precision gradient refuses to calibrate while {len(dirty)} parameter(s) already "
        f"carry gradients ({dirty[:5]}); calibration must never overwrite user gradients. Call "
        "optimizer.zero_grad(set_to_none=True) before quantizing.")
    parameters = list(self.module.parameters())
    capture.original_requires_grad = [(parameter, bool(parameter.requires_grad))
                                      for parameter in parameters]
    for parameter in parameters:
      parameter.requires_grad_(False)
    for name in self.candidates:
      layer = self.module.get_submodule(name)
      layer.weight.requires_grad_(True)
      capture.parameter_handles.append(
        layer.weight.register_post_accumulate_grad_hook(_clear_parameter_grad))

  def _involved_devices(self) -> list[torch.device]:
    devices = {parameter.device for parameter in self.module.parameters()}
    devices |= {buffer.device for buffer in self.module.buffers()}
    devices |= _replay_devices(self._replay_args)
    devices |= _replay_devices(self._replay_kwargs)
    return sorted(devices, key=str)

  def _save_rng(self) -> None:
    self._rng_cpu = torch.random.get_rng_state()
    self._rng_cuda = {}
    if not torch.cuda.is_available():
      return
    for device in self._involved_devices():
      if device.type != "cuda":
        continue
      index = device.index if device.index is not None else torch.cuda.current_device()
      self._rng_cuda[int(index)] = torch.cuda.get_rng_state(int(index))

  def _restore_rng(self) -> None:
    if self._rng_cpu is None:
      raise GradientCalibrationError(
        "auto_precision gradient requires the 'reference' phase to save the RNG state before "
        "the later phases; stochastic eval-mode ops would otherwise break phase alignment.")
    torch.random.set_rng_state(self._rng_cpu)
    for index, state in self._rng_cuda.items():
      torch.cuda.set_rng_state(state, index)


def _clear_parameter_grad(parameter: torch.Tensor) -> None:
  parameter.grad = None


class _LowSurfaceFingerprint:
  """Byte-exact fingerprint of the first accepted low-precision surface."""

  def __init__(self) -> None:
    self._entries: dict[str, tuple[Any, ...]] | None = None
    self.low_type: str | None = None
    self.digest = ""
    self.builds = 0

  def verify(self, modules: dict[str, nn.Module], low_type: str) -> None:
    """Record the first low surface and require byte equality on every later build.

    :param modules: Exact low modules keyed by layer name.
    :param low_type: Low quant type used for this build.
    :raises RuntimeError: When the surface is missing packed fields or changed.
    """

    build = self.builds + 1
    entries = {
      name: _low_layer_fingerprint(name, module, low_type)
      for name, module in sorted(modules.items())
    }
    if self._entries is None:
      self._entries = entries
      self.low_type = low_type
      payload = json.dumps([[name, repr(entry)] for name, entry in sorted(entries.items())],
                           sort_keys=True)
      self.digest = hashlib.sha256(payload.encode()).hexdigest()
      self.builds = build
      return
    if low_type != self.low_type:
      raise RuntimeError(
        f"auto_precision gradient low rebuild #{build} used quant type {low_type!r} but the "
        f"first accepted low surface used {self.low_type!r}.")
    if set(entries) != set(self._entries):
      raise RuntimeError(
        f"auto_precision gradient low rebuild #{build} quantized {sorted(entries)} but the first "
        f"accepted low surface covered {sorted(self._entries)}.")
    changed = [name for name in sorted(entries) if entries[name] != self._entries[name]]
    if changed:
      raise RuntimeError(
        f"auto_precision gradient low rebuild #{build} does not match the first accepted low "
        f"surface byte-for-byte for {len(changed)} layer(s): {changed[:5]}.")
    self.builds = build


def _low_layer_fingerprint(name: str, module: nn.Module, low_type: str) -> tuple[Any, ...]:
  from .precision_plan import native_family

  family = native_family(low_type)
  fields = ("qweight", "wscales") if family == "fp8" else (
    "qweight",
    "wscales",
    "wglobal_scales",
  )
  parts = []
  for field_name in fields:
    value = getattr(module, field_name, None)
    if not isinstance(value, torch.Tensor):
      raise RuntimeError(
        f"auto_precision gradient low surface layer {name!r} ({type(module).__name__}) is "
        f"missing the required packed field {field_name!r}; gradient calibration refuses to "
        "fingerprint a reduced low surface.")
    parts.append(
      (field_name, str(value.dtype), tuple(int(dim) for dim in value.shape), _tensor_digest(value)))
  return (type(module).__name__, tuple(parts))


class _HostStash:
  """Track the formula-defined host stash bytes and enforce the configured cap."""

  def __init__(self, weights_bytes: int, limit: int | None) -> None:
    self.weights = int(weights_bytes)
    self.limit = limit
    self.peak = self.weights
    self.peak_by_stage: dict[str, int] = {}
    self.components_by_stage: dict[str, dict[str, int]] = {}
    self.last: dict[str, Any] = {}

  def check(self, stage: str, *, replay: int, root: int, saved: int, layers: int) -> int:
    """Account one checkpoint and reject the measurement when the cap is exceeded.

    :param stage: Checkpoint label.
    :param replay: Host bytes retained by the forced input replay.
    :param root: Host bytes retained by root output and delta stashes.
    :param saved: Host bytes retained by the saved-tensor stash.
    :param layers: Host bytes retained by per-candidate refs, deltas and captured gradients.
    :returns: The total host stash bytes.
    :raises GradientCalibrationError: When the configured host cap is exceeded.
    """

    total = self.weights + replay + root + saved + layers
    self.last = {
      "stage": stage,
      "weights": self.weights,
      "replay": replay,
      "root": root,
      "saved": saved,
      "layers": layers,
      "total": total,
    }
    self.peak = max(self.peak, total)
    self.peak_by_stage[stage] = max(self.peak_by_stage.get(stage, 0), total)
    record = self.components_by_stage.setdefault(stage, {})
    for key, value in (("replay", replay), ("root", root), ("saved", saved), ("layers", layers),
                       ("total", total)):
      record[key] = max(record.get(key, 0), value)
    if self.limit is not None and total > self.limit:
      raise GradientCalibrationError(
        f"auto_precision gradient_max_host_bytes={self.limit} exceeded at the {stage!r} "
        f"checkpoint: host stash is {total} bytes (weights={self.weights}, replay={replay}, "
        f"root={root}, saved={saved}, per_layer={layers}).")
    return total


class _DevicePeakTracker:
  """Reset and record per-phase CUDA peak statistics on every involved device."""

  def __init__(self, devices: Iterable[torch.device], limit: int | None) -> None:
    self.devices = tuple(sorted({device for device in devices if device.type == "cuda"}, key=str))
    self.limit = limit
    self.all_allocated = 0
    self.all_reserved = 0
    self.by_phase: dict[str, dict[str, int]] = {}
    self._active: str | None = None

  def begin(self, phase: str) -> None:
    """Reset the peak statistics of every involved device before a phase."""
    self._active = phase
    for device in self.devices:
      torch.cuda.reset_peak_memory_stats(device)

  def end(self, phase: str) -> dict[str, int]:
    """Record the peak statistics of one phase and enforce the device cap.

    :param phase: Phase label that is being closed.
    :returns: The recorded ``allocated``/``reserved`` peaks.
    :raises GradientCalibrationError: When the configured device cap is exceeded.
    """

    if self._active != phase:
      raise RuntimeError(f"auto_precision gradient device peaks were not reset before {phase!r}.")
    self._active = None
    allocated = 0
    reserved = 0
    for device in self.devices:
      allocated = max(allocated, int(torch.cuda.max_memory_allocated(device)))
      reserved = max(reserved, int(torch.cuda.max_memory_reserved(device)))
    record = self.by_phase.setdefault(phase, {"allocated": 0, "reserved": 0})
    record["allocated"] = max(record["allocated"], allocated)
    record["reserved"] = max(record["reserved"], reserved)
    self.all_allocated = max(self.all_allocated, allocated)
    self.all_reserved = max(self.all_reserved, reserved)
    if self.limit is not None and max(allocated, reserved) > self.limit:
      raise GradientCalibrationError(
        f"auto_precision gradient_max_device_bytes={self.limit} exceeded during the {phase!r} "
        f"phase: peak allocated {allocated} bytes and peak reserved {reserved} bytes.")
    return {"allocated": allocated, "reserved": reserved}


def _host_weight_stash_bytes(module: nn.Module, supported_low: Sequence[str]) -> int:
  total = 0
  for name in supported_low:
    layer = module.get_submodule(name)
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor):
      raise GradientCalibrationError(
        f"auto_precision gradient found no weight tensor on candidate {name!r}.")
    total += _tensor_nbytes(weight)
    bias = getattr(layer, "bias", None)
    if isinstance(bias, torch.Tensor):
      total += _tensor_nbytes(bias)
  return total


def _process_memory_bytes() -> dict[str, int]:
  report: dict[str, int] = {}
  try:
    with open("/proc/self/status", "r", encoding="ascii") as handle:
      for line in handle:
        if line.startswith("VmRSS:"):
          report["rss_bytes"] = int(line.split()[1]) * 1024
          break
  except OSError:
    pass
  try:
    with open("/proc/self/smaps_rollup", "r", encoding="ascii") as handle:
      for line in handle:
        if line.startswith("Rss:"):
          report["smaps_rollup_rss_bytes"] = int(line.split()[1]) * 1024
          break
  except OSError:
    pass
  return report


def _resolve_gradient_options(auto: dict[str, Any]) -> tuple[int, str, int | None, int | None]:
  steps = auto.get("gradient_steps", 1)
  if type(steps) is not int or steps < 1:
    raise ValueError(f"auto_precision['gradient_steps'] must be an integer >= 1, got {steps!r}.")
  action = auto.get("gradient_consistency", "warn")
  if action not in ("warn", "error"):
    raise ValueError("auto_precision['gradient_consistency'] must be 'warn' or 'error', got "
                     f"{action!r}.")
  limits: list[int | None] = []
  for key in ("gradient_max_host_bytes", "gradient_max_device_bytes"):
    value = auto.get(key)
    if value is not None and (type(value) is not int or value <= 0):
      raise ValueError(f"auto_precision[{key!r}] must be a positive integer or None, got "
                       f"{value!r}.")
    limits.append(value)
  return steps, action, limits[0], limits[1]


@dataclass(frozen=True)
class _GradientGuards:
  """Surface facts collected by the gradient preflight."""

  devices: tuple[torch.device, ...]
  phase_guard: Any
  pending_installers: tuple[Any, ...]


def _pending_cache_v2_installers(module: nn.Module) -> list[Any]:
  found: list[Any] = []
  seen: set[int] = set()
  for _name, sub in module.named_modules():
    candidates = [sub.__dict__.get("_cache_dit_v2_installer")]
    reference = sub.__dict__.get("_cache_dit_v2_installer_ref")
    if reference is not None:
      candidates.append(reference() if callable(reference) else reference)
    for installer in candidates:
      if installer is None or getattr(installer, "installed", True):
        continue
      if id(installer) in seen:
        continue
      seen.add(id(installer))
      found.append(installer)
  return found


def _gradient_live_surface_reason(module: nn.Module) -> str | None:
  from .auto_precision import _compiled_surface_reason

  for name, sub in module.named_modules():
    label = name or "<root>"
    installer = sub.__dict__.get("_cache_dit_v2_installer")
    if installer is not None and getattr(installer, "installed", False):
      return f"cache v2 is installed at {label!r}"
    if getattr(sub, "_cache_dit_v2_installed", False):
      return f"cache v2 is installed at {label!r}"
    if getattr(sub, "_cache_dit_instrumentation", None) is not None:
      return f"cache v2 instrumentation is live at {label!r}"
    if getattr(sub, "_cache_dit_cache_mode", None) == "v2":
      return f"cache v2 mode is installed at {label!r}"
    if getattr(sub, "_cache_dit_cache_mode",
               None) != "v2" and (getattr(sub, "_is_cached", False)
                                  or getattr(sub, "_cache_dit_cached_forward", None) is not None
                                  or getattr(sub, "_original_forward", None) is not None):
      return f"cache v1 is live at {label!r}"
  compiled = _compiled_surface_reason(module)
  if compiled is not None:
    return compiled
  for name, sub in module.named_modules():
    label = name or "<root>"
    if getattr(sub, "_cache_dit_layerwise_offload_handles", None):
      return f"layerwise offload is live at {label!r}"
    hf_hook = getattr(sub, "_hf_hook", None)
    if hf_hook is not None and (getattr(hf_hook, "pre_forward", None) is not None
                                or getattr(hf_hook, "hooks", None) is not None):
      return f"accelerate/offload hook is live at {label!r}"
  return None


def _preflight_gradient_surface(module: nn.Module, config: QuantizeConfig,
                                metas: dict[str, LayerMeta], supported_low: Sequence[str],
                                transaction: AutoPrecisionTransaction, calibration_fn: Any,
                                calibration_plan: Any, pending_v2_installers: list[Any],
                                ctx: DistributedContext) -> _GradientGuards:
  """Fail closed on every surface gradient calibration cannot measure safely.

  :param module: Root module about to be calibrated.
  :param config: Resolved quantization config.
  :param metas: Candidate layer metadata collected by S0.
  :param supported_low: Exact candidate set for the low-precision surface.
  :param transaction: Pre-mutation snapshot transaction.
  :param calibration_fn: User calibration callable.
  :param calibration_plan: Preflighted callback invocation plan.
  :param pending_v2_installers: Pending cache-v2 installers whose suspension may wrap callbacks.
  :param ctx: Resolved distributed context.
  :returns: Guard facts reused by the state machine.
  :raises NotImplementedError: For unsupported distributed, TP, CP or fused surfaces.
  :raises GradientCalibrationError: For dirty gradients, stale snapshots or live wrappers.
  """

  from ..distributed.context_parallel.hooks import HookRegistry
  from .auto_precision import (
    _CalibrationCallPlan,
    _cp_output_hook_owners,
    _preflight_calibration_callback,
    _preflight_tp_surface,
    preflight_tp_overlap_sessions,
  )
  from .shard import TpShardLinearMixin

  if not callable(calibration_fn):
    raise TypeError("auto_precision policy='gradient' requires a callable calibration_fn.")
  _preflight_calibration_callback(calibration_fn, "gradient")
  if not isinstance(calibration_plan, _CalibrationCallPlan):
    raise TypeError("auto_precision gradient requires the preflighted calibration call plan.")
  if ctx.world_size != 1:
    raise NotImplementedError(
      "auto_precision policy='gradient' only supports single-rank calibration; the resolved "
      f"group has world_size={ctx.world_size}. Distributed gradient generation is unsupported.")
  if getattr(ctx, "native_tp", False):
    raise NotImplementedError(
      "auto_precision policy='gradient' does not support native tensor-parallel groups.")
  if getattr(config, "fp8_fused_mlp", False) or getattr(config, "fp4_fused_mlp", False):
    raise NotImplementedError(
      "auto_precision policy='gradient' does not support fp8_fused_mlp/fp4_fused_mlp passes; "
      "disable the fused MLP passes.")
  surface = _preflight_tp_surface(module, config, ctx)
  if surface.native_wrappers:
    raise NotImplementedError(
      "auto_precision policy='gradient' does not support native TensorParallelLinear layers "
      f"{list(surface.native_wrappers)[:5]}.")
  if surface.cp_hook_owners or _cp_output_hook_owners(module):
    raise NotImplementedError(
      "auto_precision policy='gradient' does not support context-parallel output-gather hooks "
      "on the module tree.")
  if surface.cp_size > 1:
    raise NotImplementedError(
      "auto_precision policy='gradient' does not support context parallelism "
      f"(cp_size={surface.cp_size}).")
  preflight_tp_overlap_sessions(module)
  if not isinstance(transaction, AutoPrecisionTransaction):
    raise TypeError("auto_precision gradient requires the shared AutoPrecisionTransaction.")
  if not supported_low:
    raise ValueError("auto_precision gradient requires at least one candidate layer.")
  for name in supported_low:
    meta = metas.get(name)
    if meta is None:
      raise ValueError(f"auto_precision gradient candidate {name!r} has no layer metadata.")
    if meta.tp_size != 1 or meta.shard_mode is not None:
      raise NotImplementedError(
        f"auto_precision policy='gradient' does not support sharded candidate layer {name!r} "
        f"(shard_mode={meta.shard_mode!r}, tp_size={meta.tp_size}).")
    layer = module.get_submodule(name)
    if isinstance(layer, TpShardLinearMixin):
      raise NotImplementedError(
        f"auto_precision policy='gradient' does not support legacy DTensor TP layer {name!r}.")
    if type(layer) is not nn.Linear:
      raise NotImplementedError(
        "auto_precision policy='gradient' requires every candidate to be a plain nn.Linear BF16 "
        f"shell; candidate {name!r} is {type(layer).__name__}.")
    registry = layer.__dict__.get(HookRegistry._registry_attr)
    if registry is not None and getattr(registry, "_module_ref", None) is layer:
      raise NotImplementedError(
        f"auto_precision policy='gradient' cannot calibrate candidate {name!r} carrying a "
        "HookRegistry: backend replacement does not preserve it and a later restore would fail "
        "closed. Remove the registered hooks before quantizing.")
    if "forward" in layer.__dict__:
      raise NotImplementedError(
        f"auto_precision policy='gradient' requires candidate {name!r} to use the plain "
        "nn.Linear forward without an instance forward wrapper.")
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16:
      raise NotImplementedError(
        f"auto_precision policy='gradient' requires BF16 candidate weights; candidate {name!r} "
        f"has dtype {getattr(weight, 'dtype', type(weight).__name__)}.")
  missing_refs = [name for name in supported_low if name not in transaction.refs]
  if missing_refs:
    raise GradientCalibrationError("auto_precision gradient transaction has no BF16 references for "
                                   f"{missing_refs[:5]}; it was already committed or rolled back.")
  for name in supported_low:
    if not transaction.is_bf16_shell(name):
      raise GradientCalibrationError(
        f"auto_precision gradient expected candidate {name!r} to still be its pre-mutation BF16 "
        "surface before calibration.")
  dirty = [name for name, parameter in module.named_parameters() if parameter.grad is not None]
  if dirty:
    raise GradientCalibrationError(
      f"auto_precision policy='gradient' refuses to calibrate while {len(dirty)} parameter(s) "
      f"already carry gradients ({dirty[:5]}); calibration must never overwrite user gradients. "
      "Call optimizer.zero_grad(set_to_none=True) before quantizing.")
  pending = _pending_cache_v2_installers(module)
  provided = list(pending_v2_installers or ())
  for installer in provided:
    if not callable(getattr(installer, "suspend_calibration", None)):
      raise NotImplementedError(
        "auto_precision policy='gradient' may only suspend pending cache-v2 through "
        "BlockDispatchInstaller.suspend_calibration; the supplied installer exposes no "
        "suspend_calibration method.")
  uncovered = [
    installer for installer in pending if not any(installer is candidate for candidate in provided)
  ]
  if uncovered:
    raise RuntimeError(
      "auto_precision policy='gradient' cannot run while a pending cache-v2 installer is live "
      "and not suspended through pending_v2_installers; enable cache after quantizing or pass "
      "the installer so AP-8 suspension wraps every calibration callback.")
  stale = [
    installer for installer in provided if not any(installer is candidate for candidate in pending)
  ]
  if stale:
    raise RuntimeError(
      "auto_precision gradient pending_v2_installers contains installer(s) that are not pending "
      "on this module.")
  reason = _gradient_live_surface_reason(module)
  if reason is not None:
    raise RuntimeError(
      f"auto_precision policy='gradient' cannot run while {reason}; installed cache, compile and "
      "layerwise offload wrappers are not supported by gradient calibration.")
  devices = {parameter.device for parameter in module.parameters()}
  devices |= {buffer.device for buffer in module.buffers()}

  @contextlib.contextmanager
  def phase_guard():
    with contextlib.ExitStack() as stack:
      for installer in provided:
        entered = installer.suspend_calibration()
        if entered is not None:
          stack.enter_context(entered)
      yield

  return _GradientGuards(devices=tuple(sorted(devices, key=str)),
                         phase_guard=phase_guard,
                         pending_installers=tuple(provided))


def _build_low_surface(module: nn.Module, config: QuantizeConfig, supported_low: Sequence[str],
                       fingerprint: _LowSurfaceFingerprint) -> tuple[list[str], dict[str, str]]:
  """Build the low-precision surface and require the exact requested candidate set.

  :param module: Root module quantized in place.
  :param config: Resolved quantization config carrying the low quant type.
  :param supported_low: Exact requested candidate set.
  :param fingerprint: Shared low-surface fingerprint.
  :returns: Quantized names and skip reasons.
  """

  low_q, low_skip = run_group(module, config, config.quant_type, list(supported_low))
  require_exact_quantized_layers("gradient low", supported_low, low_q)
  modules = {name: module.get_submodule(name) for name in low_q}
  fingerprint.verify(modules, config.quant_type)
  return list(low_q), dict(low_skip)


def _teacher_forced_deltas(
  reference: _PhaseCapture,
  quantized: _PhaseCapture,
  candidates: Sequence[str],
  low_modules: dict[str, nn.Module],
) -> dict[str, torch.Tensor]:
  """Evaluate every low candidate at its recorded BF16 input and return ``delta_y``.

  :param reference: Completed reference phase capture.
  :param quantized: Completed quantized phase capture.
  :param candidates: Exact candidate layer names.
  :param low_modules: Real low modules keyed by candidate name.
  :returns: One float32 CPU ``y_low - y_ref`` tensor per evaluated candidate.
  :raises GradientCalibrationError: When phase participation or shapes disagree.
  """

  reference_called = set(reference.layer_x)
  quantized_called = {name for name, count in quantized.candidate_calls.items() if count}
  if reference_called != quantized_called:
    raise GradientCalibrationError(
      "auto_precision gradient candidate participation changed between the reference and "
      f"quantized phases: only reference {sorted(reference_called - quantized_called)}, only "
      f"quantized {sorted(quantized_called - reference_called)}.")
  missing = [name for name in candidates if name not in reference_called]
  if missing:
    logger.warning(
      "[auto_precision] %d candidate(s) were not called in the root forward and "
      "stay unobserved for this step: %s.", len(missing), missing[:5])
  deltas: dict[str, torch.Tensor] = {}
  with torch.no_grad():
    for name in sorted(reference_called):
      deltas[name] = _local_delta(name, low_modules[name], reference.layer_x[name],
                                  reference.layer_x_device[name], reference.layer_y[name])
  return deltas


def _local_delta(name: str, module: nn.Module, x_ref: torch.Tensor, x_device: torch.device,
                 y_ref: torch.Tensor) -> torch.Tensor:
  y_low = module.forward(x_ref.to(device=x_device))
  if not isinstance(y_low, torch.Tensor):
    raise GradientCalibrationError("auto_precision gradient teacher-forced low evaluation of "
                                   f"{name!r} returned {type(y_low).__name__} instead of a tensor.")
  if tuple(y_low.shape) != tuple(y_ref.shape):
    raise GradientCalibrationError(
      f"auto_precision gradient teacher-forced low evaluation of {name!r} produced shape "
      f"{tuple(y_low.shape)} but the recorded BF16 output has shape {tuple(y_ref.shape)}.")
  delta = y_low.detach().to("cpu", copy=True).float() - y_ref.detach().float()
  if not bool(torch.isfinite(delta).all()):
    raise GradientCalibrationError(
      f"auto_precision gradient teacher-forced delta for {name!r} contains non-finite values.")
  return delta


def _output_delta(quantized: _PhaseCapture, reference: _PhaseCapture) -> list[torch.Tensor]:
  if not quantized.cpu_outputs:
    raise GradientCalibrationError("auto_precision gradient measured no quantized root outputs.")
  if quantized.signature != reference.signature:
    raise GradientCalibrationError(
      "auto_precision gradient root output structure changed between the reference and quantized "
      f"phases: {reference.signature} != {quantized.signature}.")
  deltas = []
  for index, (low, high) in enumerate(zip(quantized.cpu_outputs, reference.cpu_outputs)):
    delta = low.double() - high.double()
    if not bool(torch.isfinite(delta).all()):
      raise GradientCalibrationError(
        f"auto_precision gradient delta_v for root output {index} contains non-finite values.")
    deltas.append(delta)
  return deltas


def _alignment_report(actual: _PhaseCapture, expected: _PhaseCapture) -> float:
  if actual.signature != expected.signature:
    raise GradientCalibrationError(
      "auto_precision gradient 'reference_grad' output structure does not match the reference "
      f"phase: {expected.signature} != {actual.signature}.")
  numerator = 0.0
  denominator = 0.0
  for index, (left, right) in enumerate(zip(actual.cpu_outputs, expected.cpu_outputs)):
    difference = left.float() - right.float()
    if not bool(torch.isfinite(difference).all()):
      raise GradientCalibrationError(
        f"auto_precision gradient alignment check found non-finite values in root output {index} "
        "during the 'reference_grad' phase.")
    numerator += float(difference.square().sum())
    denominator += float(right.float().square().sum())
  rel_l2 = math.sqrt(numerator) / max(math.sqrt(denominator), 1e-30)
  if rel_l2 > _ALIGNMENT_ERROR:
    raise GradientCalibrationError(
      "auto_precision gradient 'reference_grad' outputs deviate from the reference outputs by "
      f"rel_l2={rel_l2:.6g} > {_ALIGNMENT_ERROR}; forced replay and RNG restoration must keep "
      "the BF16 measurement aligned.")
  if rel_l2 > _ALIGNMENT_WARNING:
    logger.warning(
      "[auto_precision] gradient 'reference_grad' outputs deviate from the reference outputs by "
      "rel_l2=%.6g > %.0e.", rel_l2, _ALIGNMENT_WARNING)
  return rel_l2


@dataclass
class _GradientCalibrationResult:
  """Aggregated gradient attribution handed to the AP-6 plan builder."""

  low_q: list[str]
  low_skip: dict[str, str]
  scores: dict[str, float]
  benefits: dict[str, float]
  observed_layers: set[str]
  report_fields: dict[str, Any]


def _layer_stash_bytes(*captures: _PhaseCapture) -> int:
  total = 0
  for capture in captures:
    for mapping in (capture.layer_x, capture.layer_y, capture.gradients):
      total += sum(_tensor_nbytes(tensor) for tensor in mapping.values())
  return total


def _root_stash_bytes(*captures: _PhaseCapture) -> int:
  return sum(_tensor_nbytes(tensor) for capture in captures for tensor in capture.cpu_outputs)


def _raise_release_problems(problems: list[str], step: int) -> None:
  if not problems:
    return
  raise GradientCalibrationError(
    f"auto_precision gradient left {len(problems)} parameter gradient(s) behind after gradient "
    f"step {step}: {problems[:5]}; calibration must release every accumulated gradient.")


def _assert_clean_autograd_surface(module: nn.Module) -> None:
  dirty = [name for name, parameter in module.named_parameters() if parameter.grad is not None]
  if dirty:
    raise GradientCalibrationError(
      f"auto_precision gradient finished with {len(dirty)} parameter(s) still carrying "
      f"gradients ({dirty[:5]}); calibration must never leave gradients on the module.")


def run_gradient_calibration(
  module: nn.Module,
  config: QuantizeConfig,
  auto: dict[str, Any],
  metas: dict[str, LayerMeta],
  supported_low: list[str],
  transaction: AutoPrecisionTransaction,
  calibration_fn: Any,
  calibration_plan: Any,
  pending_v2_installers: list[Any],
  ctx: DistributedContext,
) -> _GradientCalibrationResult:
  """Measure teacher-forced gradient attribution for ``policy="gradient"``.

  :param module: Root module; it ends in the fully low-quantized surface.
  :param config: Resolved quantization config.
  :param auto: Resolved ``auto_precision`` mapping.
  :param metas: Candidate layer metadata collected by S0.
  :param supported_low: Exact candidate set for the low-precision surface.
  :param transaction: Pre-mutation snapshot transaction used for BF16 restores.
  :param calibration_fn: User calibration callable invoked once per phase.
  :param calibration_plan: Preflighted callback invocation plan.
  :param pending_v2_installers: Pending cache-v2 installers suspended around each callback.
  :param ctx: Resolved distributed context; gradient requires world size one.
  :returns: Aggregated group scores, benefits, observed layers and bounded report fields.
  :raises GradientCalibrationError: When the measurement is not trustworthy.
  :raises NotImplementedError: For surfaces gradient calibration does not support.
  """

  from .auto_precision import build_role_groups

  started = time.perf_counter()
  steps, consistency_action, max_host_bytes, max_device_bytes = _resolve_gradient_options(auto)
  guards = _preflight_gradient_surface(module, config, metas, supported_low, transaction,
                                       calibration_fn, calibration_plan,
                                       list(pending_v2_installers or ()), ctx)
  host_weight_bytes = _host_weight_stash_bytes(module, supported_low)
  if max_host_bytes is not None and host_weight_bytes > max_host_bytes:
    raise GradientCalibrationError(
      f"auto_precision gradient_max_host_bytes={max_host_bytes} is smaller than the exact BF16 "
      f"weight stash of {host_weight_bytes} bytes for {len(supported_low)} candidate(s).")
  runner = _GradientPhaseRunner(module,
                                calibration_fn,
                                calibration_plan,
                                candidates=supported_low,
                                phase_guard=guards.phase_guard)
  fingerprint = _LowSurfaceFingerprint()
  stash = _HostStash(host_weight_bytes, max_host_bytes)
  peaks = _DevicePeakTracker(guards.devices, max_device_bytes)
  per_layer_steps: dict[str, list[float]] = {}
  step_consistency: list[float] = []
  no_signal_steps = 0
  signaled_steps = 0
  saved_bytes_peak = 0
  saved_pack_calls = 0
  low_q: list[str] = []
  low_skip: dict[str, str] = {}
  alignment = 0.0
  active: list[_PhaseCapture] = []
  try:
    for step in range(steps):
      peaks.begin("reference")
      reference = runner.run("reference")
      peaks.end("reference")
      active.append(reference)
      stash.check("reference",
                  replay=runner.replay_host_bytes,
                  root=_root_stash_bytes(reference),
                  saved=0,
                  layers=_layer_stash_bytes(reference))
      peaks.begin("low_build")
      low_q, low_skip = _build_low_surface(module, config, supported_low, fingerprint)
      peaks.end("low_build")
      peaks.begin("quantized")
      quantized = runner.run("quantized")
      peaks.end("quantized")
      active.append(quantized)
      peaks.begin("teacher_forced")
      delta_y = _teacher_forced_deltas(reference, quantized, supported_low,
                                       {name: module.get_submodule(name)
                                        for name in low_q})
      peaks.end("teacher_forced")
      delta_layers = sum(_tensor_nbytes(tensor) for tensor in delta_y.values())
      stash.check("quantized",
                  replay=runner.replay_host_bytes,
                  root=_root_stash_bytes(reference, quantized),
                  saved=0,
                  layers=_layer_stash_bytes(reference, quantized) + delta_layers)
      reference.layer_x.clear()
      reference.layer_y.clear()
      reference.layer_x_device.clear()
      delta_v = _output_delta(quantized, reference)
      delta_v_bytes = sum(_tensor_nbytes(tensor) for tensor in delta_v)
      peaks.begin("restore")
      transaction.restore_bf16_surface()
      peaks.end("restore")
      peaks.begin("reference_grad")
      grad_capture = runner.run("reference_grad")
      peaks.end("reference_grad")
      active.append(grad_capture)
      alignment = _alignment_report(grad_capture, reference)
      saved_bytes_peak = max(saved_bytes_peak, grad_capture.saved.bytes)
      saved_pack_calls += grad_capture.saved.pack_calls
      stash.check("reference_grad",
                  replay=runner.replay_host_bytes,
                  root=_root_stash_bytes(reference, quantized) + delta_v_bytes,
                  saved=grad_capture.saved.bytes,
                  layers=_layer_stash_bytes(reference, grad_capture) + delta_layers)
      squared = 0.0
      for tensor in delta_v:
        squared += float(tensor.square().sum())
      ref_norm = 0.0
      for tensor in reference.cpu_outputs:
        ref_norm += float(tensor.double().square().sum())
      if not (math.isfinite(squared) and math.isfinite(ref_norm)):
        raise GradientCalibrationError(
          f"auto_precision gradient produced non-finite energy statistics S={squared!r} and "
          f"ref_norm={ref_norm!r} in gradient step {step}.")
      no_signal = squared == 0.0 or (ref_norm > 0.0 and squared <= _NO_SIGNAL_RATIO * ref_norm)
      if no_signal:
        no_signal_steps += 1
        problems = grad_capture.release() + quantized.release() + reference.release()
        active.clear()
        _raise_release_problems(problems, step)
        del delta_y, delta_v, grad_capture, quantized, reference
        continue
      signaled_steps += 1
      gradient_inputs = [(2.0 * tensor / squared).to(device=output.device, dtype=output.dtype)
                         for tensor, output in zip(delta_v, grad_capture.live_outputs)]
      grad_capture.check_versions()
      peaks.begin("backward")
      torch.autograd.backward(grad_capture.live_outputs,
                              grad_tensors=gradient_inputs,
                              retain_graph=False)
      peaks.end("backward")
      if not grad_capture.gradients:
        raise GradientCalibrationError(
          "auto_precision gradient signal S > 0 but no candidate output tensor hook fired during "
          "the single global backward; the captured graph does not match the measured candidates.")
      stash.check("backward",
                  replay=runner.replay_host_bytes,
                  root=_root_stash_bytes(reference, quantized) + delta_v_bytes,
                  saved=grad_capture.saved.bytes,
                  layers=_layer_stash_bytes(reference, grad_capture) + delta_layers)
      step_dots: list[float] = []
      for name in sorted(grad_capture.gradients):
        delta = delta_y.get(name)
        if delta is None:
          raise GradientCalibrationError(
            f"auto_precision gradient captured a gradient for {name!r} but no teacher-forced "
            "local delta was measured for it; the reference and reference_grad graphs differ.")
        gradient = grad_capture.gradients[name]
        flat_gradient = gradient.double().reshape(-1)
        flat_delta = delta.double().reshape(-1)
        if flat_gradient.numel() != flat_delta.numel():
          raise GradientCalibrationError(
            f"auto_precision gradient for {name!r} has {flat_gradient.numel()} element(s) but its "
            f"teacher-forced delta has {flat_delta.numel()}.")
        if not (bool(torch.isfinite(flat_gradient).all())
                and bool(torch.isfinite(flat_delta).all())):
          raise GradientCalibrationError(
            f"auto_precision gradient for {name!r} contains non-finite values in gradient step "
            f"{step}.")
        dot = float(torch.dot(flat_gradient, flat_delta))
        if not math.isfinite(dot):
          raise GradientCalibrationError(
            f"auto_precision gradient signed dot for {name!r} is non-finite in gradient step "
            f"{step}.")
        per_layer_steps.setdefault(name, []).append(dot)
        step_dots.append(dot)
      step_consistency.append(math.fsum(step_dots) / 2.0)
      problems = grad_capture.release() + quantized.release() + reference.release()
      active.clear()
      _raise_release_problems(problems, step)
      del delta_y, delta_v, gradient_inputs, grad_capture, quantized, reference
  except BaseException:
    for capture in reversed(active):
      capture.release()
    active.clear()
    raise
  if signaled_steps == 0:
    raise GradientCalibrationError(
      f"auto_precision gradient produced no signal in any of the {steps} gradient step(s); "
      "refusing to select high-precision groups from zero attribution.")
  if not per_layer_steps:
    raise GradientCalibrationError(
      "auto_precision gradient observed no candidate gradient in any signaled gradient step; "
      "refusing to select high-precision groups without attribution evidence.")
  observed_layers = {name for name, values in per_layer_steps.items() if values}
  if not observed_layers:
    raise GradientCalibrationError(
      "auto_precision gradient observed no per-layer attribution; refusing to select "
      "high-precision groups from zero scores.")
  consistency = math.fsum(step_consistency) / float(signaled_steps)
  if not math.isfinite(consistency):
    raise GradientCalibrationError(
      f"auto_precision gradient consistency is non-finite: {consistency!r}.")
  lower, upper = _CONSISTENCY_WINDOW
  if not lower <= consistency <= upper:
    message = (
      f"auto_precision gradient consistency {consistency:.6g} is outside the accepted window "
      f"[{lower}, {upper}]; the gradient surrogate no longer explains the measured low-precision "
      "error direction.")
    if consistency_action == "error":
      raise GradientCalibrationError(message)
    logger.warning("[auto_precision] %s", message)
  layer_scores = {
    name: math.fsum(abs(value) for value in values) / float(len(values))
    for name, values in per_layer_steps.items()
  }
  layer_signed = {
    name: math.fsum(values) / float(len(values))
    for name, values in per_layer_steps.items()
  }
  # Group ``score`` and ``benefit`` are both sums of the member-layer magnitude score; the signed
  # per-layer mean is diagnostic evidence and never feeds selection.
  layer_benefits = dict(layer_scores)
  gc.collect()
  peaks.begin("final_low_build")
  low_q, low_skip = _build_low_surface(module, config, supported_low, fingerprint)
  peaks.end("final_low_build")
  groups = build_role_groups(module, metas, set(low_q))
  scores = {
    group.name: math.fsum(layer_scores.get(name, 0.0) for name in group.layer_names)
    for group in groups
  }
  benefits = {
    group.name: math.fsum(layer_benefits.get(name, 0.0) for name in group.layer_names)
    for group in groups
  }
  observed_layer_steps = sum(len(values) for values in per_layer_steps.values())
  report_fields: dict[str, Any] = {
    "gradient_steps": int(steps),
    "phase_forwards": int(runner.phase_forwards),
    "gradient_builds": int(fingerprint.builds),
    "no_signal_steps": int(no_signal_steps),
    "signaled_steps": int(signaled_steps),
    "consistency": float(consistency),
    "consistency_action": consistency_action,
    "consistency_window": [lower, upper],
    "consistency_per_step": [float(value) for value in step_consistency],
    "reference_grad_alignment_rel_l2": float(alignment),
    "observed_layers": sorted(observed_layers),
    "observed_layer_steps": int(observed_layer_steps),
    "layer_scores": {
      name: float(layer_scores[name])
      for name in sorted(layer_scores)
    },
    "layer_signed_benefits": {
      name: float(layer_signed[name])
      for name in sorted(layer_signed)
    },
    "layer_observed_steps": {
      name: int(len(per_layer_steps[name]))
      for name in sorted(per_layer_steps)
    },
    "low_fingerprint": fingerprint.digest,
    "saved_tensor_bytes": int(saved_bytes_peak),
    "saved_tensor_pack_calls": int(saved_pack_calls),
    "pending_v2_installers": len(guards.pending_installers),
    "host_stash": {
      "limit_bytes": max_host_bytes,
      "weights_bytes": int(host_weight_bytes),
      "peak_bytes": int(stash.peak),
      "peak_by_stage": {
        key: int(value)
        for key, value in sorted(stash.peak_by_stage.items())
      },
      "components_by_stage": {
        stage: {
          key: int(value)
          for key, value in sorted(record.items())
        }
        for stage, record in sorted(stash.components_by_stage.items())
      },
      "formula": "weights + replay + root + saved + sum(layer_x_ref, y_ref, delta_y, grad)",
    },
    "process_memory": _process_memory_bytes(),
    "device_peaks": {
      "limit_bytes": max_device_bytes,
      "allocated_bytes": int(peaks.all_allocated),
      "reserved_bytes": int(peaks.all_reserved),
      "by_phase": {
        phase: {
          "allocated": int(record["allocated"]),
          "reserved": int(record["reserved"]),
        }
        for phase, record in sorted(peaks.by_phase.items())
      },
    },
    "calibration_wall_seconds": float(time.perf_counter() - started),
  }
  _assert_clean_autograd_surface(module)
  return _GradientCalibrationResult(low_q=list(low_q),
                                    low_skip=dict(low_skip),
                                    scores=scores,
                                    benefits=benefits,
                                    observed_layers=set(observed_layers),
                                    report_fields=report_fields)


def _build_gradient_payload(module: nn.Module, config: QuantizeConfig, metas: dict[str, LayerMeta],
                            supported_low: list[str], result: _GradientCalibrationResult, *,
                            auto: dict[str, Any], surface: Any, tp_mode: str,
                            ctx: DistributedContext) -> dict[str, Any]:
  """Build the exact plan and bounded report for a gradient-calibrated selection.

  :param module: Root module in its low-precision surface.
  :param config: Resolved quantization config.
  :param metas: Candidate layer metadata collected by S0.
  :param supported_low: Exact candidate set for the low-precision surface.
  :param result: Aggregated gradient calibration result.
  :param auto: Resolved ``auto_precision`` mapping.
  :param surface: Preflight TP/CP surface.
  :param tp_mode: Resolved TP mode string.
  :param ctx: Resolved distributed context.
  :returns: ``{"plan", "report"}`` compatible with the observer payload schema.
  """

  from .auto_precision import (
    _distributed_section,
    _group_payload,
    _group_semantics,
    _plan_payload,
    _statistics_notes,
    build_role_groups,
    select_groups,
  )

  del supported_low
  low_type = config.quant_type
  high_type = auto["high_quant_type"]
  budget_ratio = auto["budget_ratio"]
  budget_scope = auto.get("budget_scope", "eligible")
  allocator = auto.get("allocator", "score")
  groups = build_role_groups(module, metas, set(result.low_q))
  if not groups:
    raise ValueError("auto_precision gradient found no eligible role group.")
  eligible_groups = []
  ineligible_reasons: dict[str, list[str]] = {}
  for group in groups:
    reasons = [
      f"{name}: unobserved_gradient" for name in group.layer_names
      if name not in result.observed_layers
    ]
    reasons.extend(f"{name}: {metas[name].high_reason}" for name in group.layer_names
                   if high_type != "bf16" and metas[name].high_reason is not None)
    if reasons:
      ineligible_reasons[group.name] = reasons
      logger.warning("[auto_precision] group %s ineligible for high precision: %s", group.name,
                     reasons[0])
      continue
    eligible_groups.append(group)
  scores = dict(result.scores)
  benefits = dict(result.benefits)
  selected, budget_params, selected_params = select_groups(groups,
                                                           budget_ratio,
                                                           scores,
                                                           policy="gradient",
                                                           eligible_groups=eligible_groups,
                                                           budget_scope=budget_scope,
                                                           allocator=allocator,
                                                           benefit_by_group=benefits)
  selected_names = {name for group in selected for name in group.layer_names}
  high_names = sorted(selected_names)
  total_params = sum(group.num_params for group in groups)
  eligible_params = sum(group.num_params for group in eligible_groups)
  remaining_low = [name for name in result.low_q if name not in selected_names]
  statistics, token_domain = _group_semantics(groups, metas, surface, measure=True)
  gradient_fields = dict(result.report_fields)
  auto_result = {
    "policy":
    "gradient",
    "low_quant_type":
    low_type,
    "high_quant_type":
    high_type,
    "budget_ratio":
    budget_ratio,
    "total_params":
    total_params,
    "eligible_params":
    eligible_params,
    "budget_scope":
    budget_scope,
    "budget_base":
    total_params if budget_scope == "total" else eligible_params,
    "budget_params":
    budget_params,
    "selected_params":
    selected_params,
    "precision_plan": {},
    "exclude_layers":
    list(config.exclude_layers or []),
    "unsupported_layers": [{
      "name": name,
      "reason": meta.low_reason,
    } for name, meta in metas.items() if meta.low_reason is not None],
    "ineligible_groups": [{
      "name": name,
      "reasons": reasons,
    } for name, reasons in sorted(ineligible_reasons.items())],
    "allocator":
    allocator,
    "aggregation":
    "gradient_step_mean",
    "gradient_steps":
    gradient_fields["gradient_steps"],
    "phase_forwards":
    gradient_fields["phase_forwards"],
    "distributed":
    _distributed_section(ctx,
                         surface,
                         tp_mode,
                         statistics="global_rank_order_fsum" if ctx.reduces else "local"),
    "observed_layers":
    sorted(result.observed_layers),
    "statistics_notes":
    _statistics_notes(groups, statistics, surface, ctx),
    "gradient":
    gradient_fields,
    "groups":
    _group_payload(groups,
                   scores, {group.name
                            for group in selected},
                   ineligible_reasons=ineligible_reasons,
                   observed_layers=result.observed_layers,
                   benefits=benefits if allocator == "density" else None,
                   statistics=statistics,
                   token_domain=token_domain),
  }
  return _plan_payload(module,
                       metas,
                       low_type,
                       high_type,
                       high_names,
                       remaining_low,
                       auto_result,
                       config=config)


__all__ = [
  "GradientCalibrationError",
  "run_gradient_calibration",
]
