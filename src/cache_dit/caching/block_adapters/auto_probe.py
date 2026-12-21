import torch

import dataclasses
import inspect
import weakref
from typing import Any, Dict, List, Optional, Tuple

from ...logger import init_logger

logger = init_logger(__name__)

# Name the hidden-state stream carries at the block call site. Single definition point;
# `auto_block_adapters` imports it for the pattern inference.
HIDDEN_STATES_KEY = "hidden_states"


def _accelerator_devices() -> List[int]:
  """Indices of every visible accelerator of the current platform.

  :returns: Device indices, empty when no accelerator is available.
  """

  accelerator = torch.accelerator.current_accelerator()
  if accelerator is None:
    return []
  return list(range(torch.accelerator.device_count()))


def fork_rng_for(
  module: torch.nn.Module,
  all_devices: bool = False,
  devices: Optional[List[int]] = None,
):
  """Fork the global RNG so a probe never shifts the caller's random stream.

  A real-tensor probe samples tensors, and a `probe_fn` runs the pipeline front half (latent
  sampling included), both of which draw from the global RNG. A shifted stream would silently
  change every later generation under a fixed seed, breaking same-seed A/B comparisons.

  :param module: Module whose parameter devices seed the fork list.
  :param all_devices: Fork every visible accelerator instead of only the module's own devices.
    Needed when the random draws happen outside the module, e.g. inside a pipeline that keeps the
    transformer on CPU under offload while sampling latents on the accelerator.
  :param devices: Explicit accelerator indices to fork, which wins over both other modes. Needed
    when the module's own parameters say nothing about where the draws happen: an offloaded
    transformer may park its weights on the meta device or CPU behind offload hooks, so the
    parameter-derived list can be empty while the probe still samples on a real accelerator.
  :returns: A `torch.random.fork_rng` context manager.
  """

  if devices is not None:
    # The indices have to be read in the accelerator's own device type: passing them as CUDA on an
    # Ascend NPU would raise a misleading "Torch not compiled with CUDA enabled" from inside the
    # probe. Without an accelerator the type is left to `fork_rng`, which infers it.
    accelerator = torch.accelerator.current_accelerator()
    device_type = accelerator.type if accelerator is not None else None
    return torch.random.fork_rng(devices=sorted(set(devices)), device_type=device_type)
  if all_devices:
    devices = _accelerator_devices()
  else:
    accelerator = torch.accelerator.current_accelerator()
    acc_type = accelerator.type if accelerator is not None else "cuda"
    devices = sorted(
      {param.device.index
       for param in module.parameters() if param.device.type == acc_type})
  return torch.random.fork_rng(devices=devices)


def _probe_devices(
  transformer: torch.nn.Module,
  probe_inputs: Dict[str, Any],
) -> List[int]:
  """Accelerator indices a probe forward can draw from.

  The probe runs `transformer(**probe_inputs)` on its own, so the draws happen where the probe
  inputs live and where the weights live. Reading only the parameters misses the offloaded case:
  layerwise offload may park every weight on the meta device or on CPU behind hooks, which leaves
  the parameter-derived list empty even though a real-tensor probe still samples on the accelerator.

  :param transformer: Transformer about to be probed.
  :param probe_inputs: Keyword arguments the probe forward will run with.
  :returns: Accelerator device indices, empty when no accelerator is involved.
  """

  accelerator = torch.accelerator.current_accelerator()
  if accelerator is None:
    return []
  acc_type = accelerator.type
  devices = {
    param.device.index
    for param in transformer.parameters() if param.device.type == acc_type
  }

  def _visit(value: Any) -> None:
    if torch.is_tensor(value) and value.device.type == acc_type:
      devices.add(value.device.index)
    elif isinstance(value, (list, tuple, set)):
      for item in value:
        _visit(item)
    elif isinstance(value, dict):
      for item in value.values():
        _visit(item)

  # A pipeline may nest tensors in a container (e.g. a list of latents or dict of conditioning
  # tensors), so the inputs are walked rather than only read at the top level.
  for value in probe_inputs.values():
    _visit(value)
  return sorted(d for d in devices if d is not None)


@dataclasses.dataclass
class ProbeCall:
  """One observed block invocation during a probe forward.

  :param fqn: Fully qualified name of the block inside the transformer.
  :param cls_name: Class name of the block module.
  :param tensor_kwargs: Mapping of keyword argument name to identity token, for tensor inputs only.
  :param tensor_args: Identity tokens of the positional tensor inputs.
  :param non_tensor_kwargs: Mapping of keyword argument name to the type name of non-tensor inputs.
  :param scalar_kwargs: Mapping of keyword argument name to the value of a scalar input, for
    `None` / `bool` / `int` / `float` / `str` / `bytes` only. A scalar is the one non-tensor input
    whose identity can be compared across calls without ambiguity, so a value that changes from
    block to block is observable.
  :param bound_tensor_args: Mapping of the block's own parameter name to identity token, for tensors
    passed positionally. A stack may be called positionally (FLUX.3 runs its per-mode blocks as
    `block(hidden_states, early_mod, rotary_emb)`), so the parameter names have to be recovered from
    the block signature rather than read off the call site.
  :param bound_scalar_args: The same for scalars passed positionally, so a per-layer `None` or flag
    is observable too.
  :param object_kwargs: Mapping of keyword argument name to the fingerprint of an input that is
    neither a tensor nor a comparable scalar, taken when the block is called. A per-layer KV cache is
    such an object: two calls handing the block different ones is what collapses every layer onto
    layer 0's cache. The fingerprint compares leaf identities through per-probe identity tokens;
    only leaves and cycle containers that cannot be weak-referenced are held in
    `ProbeResult.refs` so their ids stay unique.
  :param bound_object_args: The same for objects passed positionally.
  :param positional_names: The block's own positional parameter names, in order. The cached-blocks
    wrapper re-calls every block positionally, so these decide which parameter a threaded stream
    lands on.
  :param has_var_args: Whether the block absorbs extra positional arguments through `*args`.
  :param outputs: Identity tokens of the tensor outputs, in returned order.
  :param output_is_sequence: Whether the block returned a tuple or list rather than a bare tensor.
  :param output_kinds: Type name of every returned element, tensor or not.
  :param shapes: Mapping of tensor identity token to shape, covering both inputs and outputs of
    this call.
  """

  fqn: str
  cls_name: str
  tensor_kwargs: Dict[str, int]
  tensor_args: List[int]
  non_tensor_kwargs: Dict[str, str]
  scalar_kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)
  object_kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)
  bound_tensor_args: Dict[str, int] = dataclasses.field(default_factory=dict)
  bound_scalar_args: Dict[str, Any] = dataclasses.field(default_factory=dict)
  bound_object_args: Dict[str, Any] = dataclasses.field(default_factory=dict)
  positional_names: List[str] = dataclasses.field(default_factory=list)
  has_var_args: bool = False
  outputs: List[int] = dataclasses.field(default_factory=list)
  output_is_sequence: bool = False
  output_kinds: List[str] = dataclasses.field(default_factory=list)
  shapes: Dict[int, Tuple[int, ...]] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class ProbeResult:
  """Structured record of every block call observed during one probe forward.

  :param calls: Block invocations in forward order.
  :param call_counts: Mapping of block fqn to how many times it was called.
  :param block_fqns: Fqn of every block module that was hooked for this probe.
  :param refs: Strong references kept only for objects that cannot be weak-referenced (including
    cycle containers), because those objects need a strong reference to keep their object id from
    being reused. Tensors and other weak-referencable objects are released as soon as the forward
    drops them, so the probe does not hold every block output alive until analysis finishes.
  """

  calls: List[ProbeCall]
  call_counts: Dict[str, int]
  block_fqns: List[str]
  refs: List[Any]


class _ProbeIdentities:
  """Per-probe identity tokens that preserve object identity without holding tensors alive.

  `id(value)` alone is not a stable identity: a temporary the loop builds inline is freed as soon
  as the block returns, and the next layer's temporary can be allocated at the same address. Tokens
  are monotonic and never reused; a weak reference detects whether the object that owned an id is
  still alive, so a new object at a recycled address gets a fresh token. Objects that cannot be
  weak-referenced keep a strong reference in `refs` instead.
  """

  def __init__(self):
    self._entries: Dict[int, Tuple[Any, int]] = {}
    self._next = 0
    self._refs: List[Any] = []

  def token(self, value: Any) -> int:
    """Return the stable identity token for a live object.

    :param value: Object to identify for the duration of one probe.
    :returns: A monotonic token that changes only when the object identity changes.
    """

    key = id(value)
    entry = self._entries.get(key)
    if entry is not None:
      ref, token = entry
      if ref() is value:
        return token
    token = self._next
    self._next += 1
    try:
      ref = weakref.ref(value)
    except TypeError:
      self._refs.append(value)
      ref = lambda: value
    self._entries[key] = (ref, token)
    return token

  @property
  def refs(self) -> List[Any]:
    return self._refs


def _flatten_outputs(
  output: Any,
  identities: _ProbeIdentities,
) -> Tuple[List[int], bool, List[str], Dict[int, Tuple[int, ...]]]:
  is_sequence = isinstance(output, (tuple, list))
  elements = list(output) if is_sequence else [output]

  tensor_tokens: List[int] = []
  kinds: List[str] = []
  shapes: Dict[int, Tuple[int, ...]] = {}
  for element in elements:
    if torch.is_tensor(element):
      token = identities.token(element)
      tensor_tokens.append(token)
      kinds.append("Tensor")
      shapes[token] = tuple(element.shape)
    elif element is None:
      kinds.append("None")
    else:
      kinds.append(type(element).__name__)
  return tensor_tokens, is_sequence, kinds, shapes


def _positional_parameter_names(module: torch.nn.Module) -> List[str]:
  """Names of the block's own positional parameters, in order.

  The cached-blocks wrapper re-calls every block positionally, so whether a stream the wrapper
  threads lands on the right parameter depends on these names.

  :param module: Block module being called.
  :returns: Positional parameter names, empty when the signature can not be read.
  """

  try:
    signature = inspect.signature(module.forward)
  except (TypeError, ValueError):
    return []
  return [
    name for name, param in signature.parameters.items()
    if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
  ]


def _accepts_var_args(module: torch.nn.Module) -> bool:
  """Whether the block's forward absorbs extra positional arguments through `*args`.

  A block that does takes the wrapper's second slot even when it declares only one positional
  parameter, so the slot check must not read the parameter count alone.

  :param module: Block module being called.
  :returns: Whether the signature has a variadic positional parameter.
  """

  try:
    signature = inspect.signature(module.forward)
  except (TypeError, ValueError):
    return False
  return any(param.kind is param.VAR_POSITIONAL for param in signature.parameters.values())


def _bind_positional_tensor_names(
  module: torch.nn.Module,
  args: Tuple[Any, ...],
  identities: _ProbeIdentities,
) -> Dict[str, int]:
  """Map the block's own parameter names to the tensors passed positionally.

  A block stack may be called positionally, so the call site alone does not say which argument is
  the hidden states. Binding against the block's forward signature recovers the names.

  :param module: Block module being called.
  :param args: Positional arguments of the call.
  :param identities: Per-probe identity token registry.
  :returns: Mapping of parameter name to identity token, for positional tensors only.
  """

  if not args:
    return {}
  names = _positional_parameter_names(module)
  bound: Dict[str, int] = {}
  for name, value in zip(names, args):
    if torch.is_tensor(value):
      bound[name] = identities.token(value)
  return bound


def _is_comparable_scalar(value: Any) -> bool:
  """Whether a non-tensor value can be compared across calls without ambiguity.

  A scalar's identity is its value, so two calls passing different ones are observable. Anything
  else is fingerprinted by :func:`_object_fingerprint` instead.

  :param value: Value to classify.
  :returns: Whether the value is a comparable scalar.
  """

  return value is None or isinstance(value, (bool, int, float, str, bytes))


def _fingerprint_sort_key(value: Any) -> Tuple[int, Any]:
  """Total ordering key for fingerprints that compares tokens numerically.

  Fingerprints mix strings, numbers and nested tuples; sorting by `repr` would compare token numbers
  lexicographically ("10" < "2"), which can flip the canonical order as tokens grow wider.

  :param value: Fingerprint node to order.
  :returns: A comparable key preserving the original canonical order.
  """

  if isinstance(value, tuple):
    return (0, tuple(_fingerprint_sort_key(item) for item in value))
  if isinstance(value, (int, float)):
    return (1, value)
  return (2, repr(value))


def _object_fingerprint(value: Any,
                        identities: _ProbeIdentities,
                        visited: Optional[set] = None) -> Any:
  """Fingerprint a non-tensor, non-scalar input, at the moment the block receives it.

  Identity alone reads two shapes wrong: a container the loop rebuilds per layer out of the same
  elements (Joy-Image's `image_rotary_emb=(vis_freqs, txt_freqs)`) looks per-layer, and one object
  the loop rewrites per layer (FLUX.2's `kv_attn_kwargs['kv_cache']`) looks constant. Structure plus
  leaf identity tells the three apart at any nesting depth; a container that holds itself is cut at
  the cycle and compared by identity from there on.

  The fingerprint is taken when the block is called and never recomputed later: a dict rewritten
  inside the loop would otherwise read as one final state in every call. Every leaf it visits is
  compared through the per-probe identity token registry, so a value the loop drops cannot hand its
  id to the next one and make two different per-layer objects read as the same.

  :param value: Value to fingerprint.
  :param identities: Per-probe identity token registry.
  :param visited: Ids of the containers on the current path, used to stop at a cycle.
  :returns: A hashable fingerprint.
  """

  if _is_comparable_scalar(value):
    return ("scalar", type(value).__name__, value)
  if not isinstance(value, (dict, list, tuple, set, frozenset)):
    return ("id", identities.token(value))
  if visited is None:
    visited = set()
  if id(value) in visited:
    return ("cycle", identities.token(value))
  visited.add(id(value))
  try:
    if isinstance(value, dict):
      # Keys are fingerprinted too, so a tensor key is compared by identity rather than by the value
      # its `repr` renders, and insertion order does not decide the fingerprint.
      items = [(_object_fingerprint(key, identities,
                                    visited), _object_fingerprint(item, identities, visited))
               for key, item in value.items()]
      items.sort(key=_fingerprint_sort_key)
      return ("dict", tuple(items))
    if isinstance(value, (set, frozenset)):
      return (type(value).__name__,
              frozenset(_object_fingerprint(item, identities, visited) for item in value))
    return (type(value).__name__,
            tuple(_object_fingerprint(item, identities, visited) for item in value))
  finally:
    # Leaving the container pops it off the path, so a sibling that happens to hold the same
    # sub-container is walked in full instead of being read as a cycle.
    visited.discard(id(value))


def _bind_positional_scalar_names(
  module: torch.nn.Module,
  args: Tuple[Any, ...],
) -> Dict[str, Any]:
  """Map the block's own parameter names to the scalars passed positionally.

  A block stack may be called positionally, so a per-layer `None` or flag would otherwise be
  invisible: only tensors are recovered by :func:`_bind_positional_tensor_names`.

  :param module: Block module being called.
  :param args: Positional arguments of the call.
  :returns: Mapping of parameter name to scalar value, for positional scalars only.
  """

  if not args:
    return {}
  names = _positional_parameter_names(module)
  bound: Dict[str, Any] = {}
  for name, value in zip(names, args):
    if _is_comparable_scalar(value):
      bound[name] = value
  return bound


def _bind_positional_object_names(
  module: torch.nn.Module,
  args: Tuple[Any, ...],
  identities: _ProbeIdentities,
) -> Dict[str, Any]:
  """Map the block's own parameter names to the fingerprints of the positional objects.

  :param module: Block module being called.
  :param args: Positional arguments of the call.
  :param identities: Per-probe identity token registry.
  :returns: Mapping of parameter name to object fingerprint.
  """

  if not args:
    return {}
  names = _positional_parameter_names(module)
  bound: Dict[str, Any] = {}
  for name, value in zip(names, args):
    if torch.is_tensor(value) or _is_comparable_scalar(value):
      continue
    bound[name] = _object_fingerprint(value, identities)
  return bound


def _find_cpu_offload_hook(
  transformer: torch.nn.Module, ) -> Optional[Tuple[str, torch.nn.Module, Any]]:
  """Find a `CpuOffload` hook anywhere in the transformer's module tree.

  `_find_offload_related_hf_hook` returns the first offload-related hook, which may be an
  `AlignDevicesHook(offload=True)`; restoring only that hook would skip a `CpuOffload` parked on
  another module or later in a `SequentialHook` chain. This lookup filters for `CpuOffload`
  specifically.

  :param transformer: Transformer to inspect.
  :returns: `(submodule_name, module, hook)` for the first `CpuOffload`, or None.
  """

  from ...offload.layerwise import _AccelerateCpuOffload

  def _iter_hooks(hook):
    if hook is None:
      return
    yield hook
    children = getattr(hook, "hooks", None)
    if not isinstance(children, (list, tuple)):
      return
    for child in children:
      yield from _iter_hooks(child)

  for name, module in transformer.named_modules():
    for hook in _iter_hooks(getattr(module, "_hf_hook", None)):
      if _AccelerateCpuOffload is not None:
        if isinstance(hook, _AccelerateCpuOffload):
          return name, module, hook
      elif type(hook).__name__ == "CpuOffload":
        return name, module, hook
  return None


def _restore_cpu_offload_after_probe(transformer: torch.nn.Module) -> None:
  """Park a `CpuOffload`-hooked transformer back on CPU after the probe forward.

  `accelerate.CpuOffload` keeps the model on the execution device after a forward until the next
  pipeline component's hook offloads it. A probe runs the transformer outside the pipeline chain, so
  the transformer would stay resident on the accelerator while the pipeline's front half reloads;
  the next component hook then pushes peak memory up. Calling the hook's `init_hook` restores the
  CPU-parked state `CpuOffload` starts from.

  :param transformer: Transformer whose probe just ran.
  """

  found = _find_cpu_offload_hook(transformer)
  if found is None:
    return
  _, module, hook = found
  init_hook = getattr(hook, "init_hook", None)
  if callable(init_hook):
    init_hook(module)


def probe_transformer(
  transformer: torch.nn.Module,
  probe_inputs: Dict[str, Any],
  block_fqns: List[str],
  fake: bool = True,
) -> ProbeResult:
  """Run one forward and record the real block I/O contract.

  Weights stay real tensors while activations are fake, so the probe allocates no activation
  memory and never touches the compute device. This observes what the transformer actually
  passes to each block and what each block actually returns, which is the only reliable way to
  infer a `ForwardPattern`: a block's return annotation may claim a tuple while the forward
  returns a single tensor, and a signature cannot express which output carries the hidden
  states.

  A few transformers derive a tensor shape from tensor *values* (Qwen-Image-2.1 expands its image
  slots with `repeat_interleave` driven by `img_mask`), which fake tensors can not represent. Those
  need `fake=False`, which runs the real forward and therefore allocates real activations.

  :param transformer: Transformer module to probe. Must not have cache wrappers installed yet.
  :param probe_inputs: Keyword arguments for `transformer.forward`.
  :param block_fqns: Fqns of the candidate block modules to hook.
  :param fake: Whether to run under `FakeTensorMode`. Set `False` for value-dependent shapes.
  :returns: A `ProbeResult` holding the observed block calls.
  """

  modules_by_id: Dict[int, str] = {}
  for fqn, module in transformer.named_modules():
    if fqn not in block_fqns:
      continue
    modules_by_id[id(module)] = fqn

  params = list(transformer.parameters())
  cpu_before = bool(params) and all(param.device.type == "cpu" for param in params)

  calls: List[ProbeCall] = []
  pending: Dict[int, ProbeCall] = {}
  identities = _ProbeIdentities()
  handles = []

  def _pre_hook(module: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
    tensor_kwargs = {}
    non_tensor_kwargs = {}
    scalar_kwargs = {}
    object_kwargs = {}
    shapes: Dict[int, Tuple[int, ...]] = {}
    for name, value in kwargs.items():
      if torch.is_tensor(value):
        token = identities.token(value)
        tensor_kwargs[name] = token
        shapes[token] = tuple(value.shape)
      else:
        non_tensor_kwargs[name] = type(value).__name__
        if _is_comparable_scalar(value):
          scalar_kwargs[name] = value
        else:
          # Fingerprinted here rather than at check time: a container the loop rewrites would
          # otherwise read as one final state in every call. Identity tokens keep each leaf's
          # identity without holding the leaf alive.
          object_kwargs[name] = _object_fingerprint(value, identities)

    bound_tensor_args = _bind_positional_tensor_names(module, args, identities)

    tensor_args = []
    for value in args:
      # Positional tensors are bound to their parameter names and compared by identity too.
      if torch.is_tensor(value):
        token = identities.token(value)
        tensor_args.append(token)
        shapes[token] = tuple(value.shape)

    call = ProbeCall(
      fqn=modules_by_id.get(id(module), module.__class__.__name__),
      cls_name=module.__class__.__name__,
      tensor_kwargs=tensor_kwargs,
      tensor_args=tensor_args,
      non_tensor_kwargs=non_tensor_kwargs,
      scalar_kwargs=scalar_kwargs,
      object_kwargs=object_kwargs,
      bound_tensor_args=bound_tensor_args,
      bound_scalar_args=_bind_positional_scalar_names(module, args),
      bound_object_args=_bind_positional_object_names(module, args, identities),
      positional_names=_positional_parameter_names(module),
      has_var_args=_accepts_var_args(module),
      shapes=shapes,
    )
    calls.append(call)
    pending[id(module)] = call

  def _post_hook(
    module: torch.nn.Module,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    output: Any,
  ):
    # Match by module id rather than by "last call": a hooked block may call another hooked
    # module, and the inner record would otherwise be overwritten with the outer block's output.
    call = pending.pop(id(module), None)
    if call is None:
      raise RuntimeError("Block forward hook fired without a matching pre-hook; "
                         f"module: {module.__class__.__name__}.")
    tensor_tokens, is_sequence, kinds, shapes = _flatten_outputs(output, identities)
    call.outputs = tensor_tokens
    call.output_is_sequence = is_sequence
    call.output_kinds = kinds
    call.shapes.update(shapes)

  for module in transformer.modules():
    if id(module) in modules_by_id and module is not transformer:
      handles.append(module.register_forward_pre_hook(_pre_hook, with_kwargs=True))
      handles.append(module.register_forward_hook(_post_hook, with_kwargs=True))

  try:
    # Fork the RNG for both parameter and probe-input devices: offloaded weights may be on meta or
    # CPU, so a parameter-only list would skip the accelerator where a real-tensor probe runs.
    with fork_rng_for(transformer, devices=_probe_devices(transformer, probe_inputs)):
      with torch.no_grad():
        if fake:
          with torch._subclasses.fake_tensor.FakeTensorMode(
              allow_non_fake_inputs=True) as fake_mode:
            fake_inputs = {
              name: fake_mode.from_tensor(value) if torch.is_tensor(value) else value
              for name, value in probe_inputs.items()
            }
            transformer(**fake_inputs)
        else:
          transformer(**probe_inputs)
  except Exception as e:
    # Never fall back to signature inspection: a probe failure means the real I/O contract is
    # unknown, and guessing it would silently install the wrong block wrapper.
    message = f"{type(e).__name__}: {e}"
    if fake:
      hint = ("Pass `probe_fake=False` (Python: `enable_cache(..., probe_fake=False)` or "
              "`AutoBlockAdapter(..., probe_fake=False)`; CLI: `--cache-config "
              "'auto=true,probe_fake=false'`) if this model derives a shape from tensor values, or "
              "pass explicit `probe_inputs`.")
      data_dependent = ("DataDependentOutputException", "DynamicOutputShapeException",
                        "GuardOnDataDependentSymNode", "CouldNotExtractSpecializedInt")
      if (any(name in message for name in data_dependent) or "data-dependent" in message.lower()
          or "could not extract specialized integer" in message.lower()):
        hint = ("The forward derives a tensor shape from input tensor values, which fake tensors "
                "cannot represent. " + hint)
    else:
      hint = (
        "Pass explicit `probe_inputs` to AutoBlockAdapter, or set the block adapter manually.")
    raise RuntimeError("Auto block adapter probe failed while running "
                       f"{transformer.__class__.__name__}.forward "
                       f"({'fake' if fake else 'real'} tensors): {message}. {hint}") from e
  finally:
    for handle in handles:
      handle.remove()
    if cpu_before:
      try:
        _restore_cpu_offload_after_probe(transformer)
      except Exception as restore_error:
        logger.warning(f"Could not restore CpuOffload state after the auto probe: "
                       f"{type(restore_error).__name__}: {restore_error}")

  call_counts: Dict[str, int] = {}
  for call in calls:
    call_counts[call.fqn] = call_counts.get(call.fqn, 0) + 1

  logger.info(f"Probed {transformer.__class__.__name__}: {len(calls)} block calls across "
              f"{len(call_counts)} distinct blocks.")

  return ProbeResult(
    calls=calls,
    call_counts=call_counts,
    block_fqns=sorted(modules_by_id.values()),
    refs=identities.refs,
  )
