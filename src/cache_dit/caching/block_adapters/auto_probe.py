import torch

import dataclasses
import inspect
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
    transformer parks its weights on the meta device, so the parameter-derived list is empty while
    the probe still samples on a real accelerator.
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
  layerwise offload parks every weight on the meta device, which leaves the parameter-derived list
  empty even though a real-tensor probe still samples on the accelerator. The inputs are therefore
  part of the answer.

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
    if torch.is_tensor(value):
      if value.device.type == acc_type:
        devices.add(value.device.index)
    elif isinstance(value, (list, tuple, set)):
      for item in value:
        _visit(item)
    elif isinstance(value, dict):
      for item in value.values():
        _visit(item)

  # A pipeline may nest tensors in a container (a list of latents per batch item, a dict of
  # conditioning tensors), so the inputs are walked rather than only read at the top level.
  for value in probe_inputs.values():
    _visit(value)
  return sorted(d for d in devices if d is not None)


@dataclasses.dataclass
class ProbeCall:
  """One observed block invocation during a probe forward.

  :param fqn: Fully qualified name of the block inside the transformer.
  :param cls_name: Class name of the block module.
  :param tensor_kwargs: Mapping of keyword argument name to tensor id, for tensor inputs only.
  :param tensor_args: Tensor ids of the positional tensor inputs.
  :param non_tensor_kwargs: Mapping of keyword argument name to the type name of non-tensor inputs.
  :param bound_tensor_args: Mapping of the block's own parameter name to tensor id, for tensors
    passed positionally. A stack may be called positionally (FLUX.3 runs its per-mode blocks as
    `block(hidden_states, early_mod, rotary_emb)`), so the parameter names have to be recovered from
    the block signature rather than read off the call site.
  :param outputs: Tensor ids of the tensor outputs, in returned order.
  :param output_is_sequence: Whether the block returned a tuple or list rather than a bare tensor.
  :param output_kinds: Type name of every returned element, tensor or not.
  :param shapes: Mapping of tensor id to shape, covering both inputs and outputs of this call.
  """

  fqn: str
  cls_name: str
  tensor_kwargs: Dict[str, int]
  tensor_args: List[int]
  non_tensor_kwargs: Dict[str, str]
  bound_tensor_args: Dict[str, int]
  outputs: List[int]
  output_is_sequence: bool
  output_kinds: List[str]
  shapes: Dict[int, Tuple[int, ...]]


@dataclasses.dataclass
class ProbeResult:
  """Structured record of every block call observed during one probe forward.

  :param calls: Block invocations in forward order.
  :param call_counts: Mapping of block fqn to how many times it was called.
  :param block_fqns: Fqn of every block module that was hooked for this probe.
  :param refs: Tensors whose ids the ordering inference compares: each block's hidden-states input
    and every block output. Holding them keeps those ids unique for the lifetime of the result,
    since a freed temporary's id can be reused by a later tensor and would make the identity chain
    point at the wrong tensor. Other tensors are recorded by shape only.
  """

  calls: List[ProbeCall]
  call_counts: Dict[str, int]
  block_fqns: List[str]
  refs: List[torch.Tensor]


def _flatten_outputs(output: Any) -> Tuple[List[int], bool, List[str], Dict[int, Tuple[int, ...]]]:
  is_sequence = isinstance(output, (tuple, list))
  elements = list(output) if is_sequence else [output]

  tensor_ids: List[int] = []
  kinds: List[str] = []
  shapes: Dict[int, Tuple[int, ...]] = {}
  for element in elements:
    if torch.is_tensor(element):
      tensor_ids.append(id(element))
      kinds.append("Tensor")
      shapes[id(element)] = tuple(element.shape)
    elif element is None:
      kinds.append("None")
    else:
      kinds.append(type(element).__name__)
  return tensor_ids, is_sequence, kinds, shapes


def _bind_positional_tensor_names(
  module: torch.nn.Module,
  args: Tuple[Any, ...],
) -> Dict[str, int]:
  """Map the block's own parameter names to the tensors passed positionally.

  A block stack may be called positionally, so the call site alone does not say which argument is
  the hidden states. Binding against the block's forward signature recovers the names.

  :param module: Block module being called.
  :param args: Positional arguments of the call.
  :returns: Mapping of parameter name to tensor id, for positional tensors only.
  """

  if not args:
    return {}
  try:
    signature = inspect.signature(module.forward)
  except (TypeError, ValueError):
    return {}

  names = [
    name for name, param in signature.parameters.items()
    if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
  ]
  bound: Dict[str, int] = {}
  for name, value in zip(names, args):
    if torch.is_tensor(value):
      bound[name] = id(value)
  return bound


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

  calls: List[ProbeCall] = []
  pending: Dict[int, ProbeCall] = {}
  refs: List[torch.Tensor] = []
  handles = []

  def _keep(value: Any, tracked: bool = False) -> bool:
    # Only tensors the ordering inference compares by identity need a strong reference: the
    # hidden-states input of each block and every block output. Holding the rest (modulation,
    # rope tables, masks) would grow a real-tensor probe's peak memory with the block count and
    # could OOM a video DiT, while adding nothing -- their shapes are already recorded.
    if torch.is_tensor(value):
      if tracked:
        refs.append(value)
      return True
    return False

  def _pre_hook(module: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
    tensor_kwargs = {}
    non_tensor_kwargs = {}
    shapes: Dict[int, Tuple[int, ...]] = {}
    for name, value in kwargs.items():
      if _keep(value, tracked=(name == HIDDEN_STATES_KEY)):
        tensor_kwargs[name] = id(value)
        shapes[id(value)] = tuple(value.shape)
      else:
        non_tensor_kwargs[name] = type(value).__name__

    bound_tensor_args = _bind_positional_tensor_names(module, args)
    hidden_id = bound_tensor_args.get(HIDDEN_STATES_KEY)

    tensor_args = []
    for value in args:
      # Only the positional hidden states take part in the identity chain; a stack called
      # positionally (FLUX.3's per-mode blocks) would otherwise retain every positional tensor.
      if _keep(value, tracked=(hidden_id is not None and id(value) == hidden_id)):
        tensor_args.append(id(value))
        shapes[id(value)] = tuple(value.shape)

    call = ProbeCall(
      fqn=modules_by_id.get(id(module), module.__class__.__name__),
      cls_name=module.__class__.__name__,
      tensor_kwargs=tensor_kwargs,
      tensor_args=tensor_args,
      non_tensor_kwargs=non_tensor_kwargs,
      bound_tensor_args=bound_tensor_args,
      outputs=[],
      output_is_sequence=False,
      output_kinds=[],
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
    tensor_ids, is_sequence, kinds, shapes = _flatten_outputs(output)
    # Every output is an end of the identity chain, so all of them stay referenced.
    for element in (output if is_sequence else [output]):
      _keep(element, tracked=True)
    call.outputs = tensor_ids
    call.output_is_sequence = is_sequence
    call.output_kinds = kinds
    call.shapes.update(shapes)

  for module in transformer.modules():
    if id(module) in modules_by_id and module is not transformer:
      handles.append(module.register_forward_pre_hook(_pre_hook, with_kwargs=True))
      handles.append(module.register_forward_hook(_post_hook, with_kwargs=True))

  try:
    # Fork the RNG so the probe never shifts the caller's random stream. The device list comes from
    # the probe inputs as well as the parameters: under layerwise offload every weight sits on the
    # meta device, so a parameter-only list would fork nothing but the CPU generator while a
    # real-tensor probe still samples on the accelerator.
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
    hint = ("Pass explicit `probe_inputs` to AutoBlockAdapter, or set the block adapter manually."
            if not fake else "Pass `probe_fake=False` if this model derives a shape from tensor "
            "values, or pass explicit `probe_inputs`.")
    raise RuntimeError("Auto block adapter probe failed while running "
                       f"{transformer.__class__.__name__}.forward "
                       f"({'fake' if fake else 'real'} tensors): "
                       f"{type(e).__name__}: {e}. {hint}") from e
  finally:
    for handle in handles:
      handle.remove()

  call_counts: Dict[str, int] = {}
  for call in calls:
    call_counts[call.fqn] = call_counts.get(call.fqn, 0) + 1

  logger.info(f"Probed {transformer.__class__.__name__}: {len(calls)} block calls across "
              f"{len(call_counts)} distinct blocks.")

  return ProbeResult(
    calls=calls,
    call_counts=call_counts,
    block_fqns=sorted(modules_by_id.values()),
    refs=refs,
  )
