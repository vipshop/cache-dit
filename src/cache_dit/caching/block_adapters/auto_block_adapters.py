import torch

import inspect
import dataclasses
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from ..forward_pattern import ForwardPattern
from .auto_probe import (
  HIDDEN_STATES_KEY,
  ProbeCall,
  ProbeResult,
  fork_rng_for,
  probe_transformer,
)
from .block_adapters import BlockAdapter, FakeDiffusionPipeline
from .block_registers import BlockAdapterRegister

from ...logger import init_logger
from ...utils import iter_transformer_modules

logger = init_logger(__name__)

# Name the hidden-state stream is passed under at the block call site. A block that consumes a
# second stream uses `encoder_hidden_states`; the joint FLUX-style blocks name theirs differently
# but still return both.
ENCODER_STATES_KEY = "encoder_hidden_states"


@dataclasses.dataclass
class BlockStack:
  """One candidate repeated block stack discovered on a transformer.

  :param name: Attribute path of the container, e.g. `transformer_blocks` or `mode_blocks.image`.
  :param blocks: The `ModuleList` holding the repeated blocks.
  :param block_fqns: Fqn of every block in this stack, in container order.
  """

  name: str
  blocks: torch.nn.ModuleList
  block_fqns: List[str]


def _collect_stacks(transformer: torch.nn.Module) -> Tuple[List[BlockStack], Dict[str, str]]:
  """Collect every repeated block stack reachable from a transformer.

  A stack nested in an `nn.ModuleDict` is addressed by its dotted path (e.g. `mode_blocks.image`),
  which is what FLUX.3 uses for its per-modality stacks.

  A transformer also holds `ModuleList`s that are not block stacks at all -- an attention module's
  `to_out` holds `[Linear, Dropout]`, and some models list their output projections in one. Those
  never receive `hidden_states`, which every cache-dit forward pattern requires, so they are
  filtered out here instead of failing the probe later.

  :param transformer: Transformer module to scan.
  :returns: Candidate stacks in `named_modules` order, plus a mapping of rejected stack name to
    the reason it was rejected, so a caller can name them in `exclude_blocks_names`.
  """

  stacks: List[BlockStack] = []
  rejected: Dict[str, str] = {}
  seen: set = set()
  for name, module in transformer.named_modules():
    if isinstance(module, torch.nn.ModuleList):
      containers = [(name, module)]
    elif isinstance(module, torch.nn.ModuleDict):
      containers = []
      for key, child in module.items():
        if isinstance(child, torch.nn.ModuleList):
          containers.append((f"{name}.{key}" if name else key, child))
    else:
      continue

    for stack_name, blocks in containers:
      # `named_modules` also yields a ModuleDict's children on their own, so the same list can be
      # reached twice: once under its dotted path and once under the bare key. Keep the dotted
      # path, which is the name a caller would use in `include`/`exclude_blocks_names`.
      if id(blocks) in seen:
        continue
      seen.add(id(blocks))
      if len(blocks) == 0:
        rejected[stack_name] = "holds no blocks"
        continue
      # A repeated stack holds one block class; a mixed container is not a cacheable unit.
      cls_names = {block.__class__.__name__ for block in blocks}
      if len(cls_names) != 1:
        rejected[stack_name] = f"holds mixed block classes {sorted(cls_names)}"
        continue
      if not _accepts_hidden_states(blocks[0]):
        rejected[stack_name] = (f"its block forward does not take '{HIDDEN_STATES_KEY}', so no "
                                "cache-dit forward pattern applies")
        continue
      fqns = [f"{stack_name}.{index}" for index in range(len(blocks))]
      stacks.append(BlockStack(name=stack_name, blocks=blocks, block_fqns=fqns))
  return stacks, rejected


def _accepts_hidden_states(block: torch.nn.Module) -> bool:
  """Whether a block's forward declares a `hidden_states` parameter.

  :param block: Candidate block module.
  :returns: `True` when the forward signature has a `hidden_states` parameter.
  """

  try:
    parameters = inspect.signature(block.forward).parameters
  except (TypeError, ValueError):
    return False
  return HIDDEN_STATES_KEY in parameters


def _calls_for_stack(probe: ProbeResult, stack: BlockStack) -> Optional[List[ProbeCall]]:
  """Return the probe calls of one stack, when it ran as a clean repeated sequence.

  A stack qualifies only when the probe called each of its blocks exactly once, consecutively and
  in container order. The cached-blocks wrapper iterates the `ModuleList` in container order, so a
  transformer that ran the stack reversed or interleaved with another stack would be rewritten
  into a different execution order. A stack the probe never reached (data-dependent branch not
  taken) or that ran a subset of its blocks cannot be described by a single pattern either. All
  of those are rejected rather than guessed.

  :param probe: Probe result to read.
  :param stack: Candidate stack.
  :returns: Calls in container order, or `None` when the stack is not selectable.
  """

  for fqn in stack.block_fqns:
    if probe.call_counts.get(fqn, 0) != 1:
      return None

  positions = {call.fqn: index for index, call in enumerate(probe.calls)}
  ordered = [positions[fqn] for fqn in stack.block_fqns]
  if ordered != list(range(ordered[0], ordered[0] + len(ordered))):
    return None

  by_fqn = {call.fqn: call for call in probe.calls}
  return [by_fqn[fqn] for fqn in stack.block_fqns]


def _tensor_inputs(call: ProbeCall) -> Dict[str, int]:
  """All tensor inputs of a call, keyed by the block's own parameter name.

  Positional and keyword tensor inputs are merged so a stack called either way reads the same.

  :param call: Probe call to read.
  :returns: Mapping of parameter name to tensor id.
  """

  inputs = dict(call.bound_tensor_args)
  inputs.update(call.tensor_kwargs)
  return inputs


def _hidden_states_id(call: ProbeCall) -> Optional[int]:
  return _tensor_inputs(call).get(HIDDEN_STATES_KEY)


def _infer_hidden_output_index(
  calls: List[ProbeCall],
  stack_name: str,
) -> int:
  """Decide which of a block's two tensor outputs carries the hidden states.

  Two independent signals are tried in order. The first is the tensor identity chain inside the
  stack: whatever the next block receives as `hidden_states` is the hidden output. The second is
  shape matching against the block's own `hidden_states` input, which covers single-block stacks
  and stacks whose id chain is broken by a `torch.cat` between stacks. When neither is
  conclusive the pattern is ambiguous and must not be guessed.

  :param calls: Probe calls of the stack, in container order.
  :param stack_name: Stack name, used in error messages.
  :returns: Index of the hidden-states output.
  """

  for current, following in zip(calls, calls[1:]):
    next_hidden_id = _hidden_states_id(following)
    if next_hidden_id is None:
      continue
    matching = [
      index for index, output_id in enumerate(current.outputs) if output_id == next_hidden_id
    ]
    # The same tensor object in both slots carries no ordering information: a block that returns
    # `encoder_hidden_states = hidden_states` would otherwise be read as "hidden first".
    if len(matching) == 1:
      return matching[0]

  first = calls[0]
  input_hidden_id = _hidden_states_id(first)
  output_shapes = [first.shapes.get(output_id) for output_id in first.outputs]
  if input_hidden_id is not None and len(first.outputs) == 2:
    input_shape = first.shapes.get(input_hidden_id)
    # Shape matching only carries information when the two outputs actually differ. Two
    # same-shaped outputs make the order unobservable, and picking one would install a wrapper
    # that swaps the streams.
    if output_shapes[0] != output_shapes[1]:
      matching = [index for index, shape in enumerate(output_shapes) if shape == input_shape]
      if len(matching) == 1:
        return matching[0]

  raise ValueError(
    f"Can not decide which output of stack '{stack_name}' carries the hidden states: "
    f"no unambiguous in-stack tensor identity chain and output shapes {output_shapes} do not "
    f"identify one output against the hidden-states input. Set the block adapter manually, or "
    f"pass `probe_inputs` that exercise the full stack.")


def _infer_pattern(calls: List[ProbeCall], stack_name: str) -> ForwardPattern:
  """Infer the `ForwardPattern` of one stack from its probe calls.

  :param calls: Probe calls of the stack, in container order.
  :param stack_name: Stack name, used in error messages.
  :returns: The inferred pattern.
  """

  first = calls[0]
  inputs = _tensor_inputs(first)
  if HIDDEN_STATES_KEY not in inputs:
    raise ValueError(f"Stack '{stack_name}' does not receive '{HIDDEN_STATES_KEY}' "
                     f"(observed tensor inputs: {sorted(inputs)}). "
                     "cache-dit block patterns require it; set the block adapter manually.")

  has_encoder = ENCODER_STATES_KEY in inputs
  num_outputs = len(first.outputs)

  if not first.output_is_sequence and num_outputs != 1:
    raise ValueError(f"Stack '{stack_name}' returned a non-sequence with {num_outputs} tensor "
                     f"outputs ({first.output_kinds}); no supported pattern matches.")

  if num_outputs == 1:
    # A wrapper unpacks a two-element sequence, so a one-element tuple (or a tuple carrying a
    # non-tensor) would break at run time rather than at install time.
    if first.output_is_sequence:
      raise ValueError(f"Stack '{stack_name}' returned a sequence with one tensor output "
                       f"({first.output_kinds}), which the cached-blocks wrapper can not unpack. "
                       "Use a PatchFunctor or set the block adapter manually.")
    if has_encoder:
      return ForwardPattern.Pattern_2
    return ForwardPattern.Pattern_3

  if num_outputs == 2:
    hidden_index = _infer_hidden_output_index(calls, stack_name)
    return_h_first = hidden_index == 0
    if has_encoder:
      return (ForwardPattern.Pattern_0 if return_h_first else ForwardPattern.Pattern_1)
    return (ForwardPattern.Pattern_4 if return_h_first else ForwardPattern.Pattern_5)

  raise ValueError(f"Stack '{stack_name}' returned {num_outputs} tensor outputs "
                   f"({first.output_kinds}), which no supported forward pattern describes. "
                   "Use a PatchFunctor or set the block adapter manually.")


def _takes_4d_hidden_states(transformer: torch.nn.Module) -> bool:
  """Decide whether a transformer expects `hidden_states` as a 4D latent.

  The FLUX family takes pre-patchified `(B, seq, C)` tokens, while Qwen-Image and the other
  pixel-unshuffle transformers take `(B, C, H, W)` and patchify inside the forward. The forward's
  own source is the authority: only a 4D forward indexes the spatial dims of `hidden_states`.

  :param transformer: Transformer module to inspect.
  :returns: `True` when the forward expects a 4D latent.
  """

  try:
    source = inspect.getsource(transformer.forward)
  except (OSError, TypeError):
    return False
  return bool(re.search(r"hidden_states\.shape\[2\]|hidden_states\.shape\[-2\]", source))


class _ProbeCaptured(Exception):
  """Sentinel that stops `probe_fn` as soon as the transformer inputs are captured.

  A pipeline call would run the whole denoising loop, so the capture hook aborts the run once it
  holds the transformer's first forward arguments.
  """


def _capture_transformer_inputs(
  transformers: List[torch.nn.Module],
  probe_fn: Callable[[], Any],
) -> Dict[str, Any]:
  """Run `probe_fn` far enough to capture a transformer's real forward arguments.

  The pipeline's own logic builds every derived input (latents, ids, rope tables, masks), so this
  avoids asking the user to hand-assemble tensors. The run is aborted right after the capture, so
  no denoising step executes and no activations are kept.

  Every denoiser is hooked and whichever one the pipeline reaches first aborts the run. A staged
  pipeline such as Wan 2.2 only calls its second denoiser once the schedule passes the boundary, so
  waiting for a particular one would mean running a large part of the denoising loop.

  :param transformers: Transformers to capture from, in execution order.
  :param probe_fn: Zero-argument callable that drives the pipeline, e.g.
    `lambda: pipe(prompt="a cat", num_inference_steps=2)`.
  :returns: Keyword arguments of the captured `transformer.forward` call.
  """

  captured: Dict[str, Any] = {}

  def _make_capture_hook():

    def _capture_hook(module: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
      if captured:
        return
      inputs = dict(kwargs)
      signature = inspect.signature(module.forward)
      names = [
        name for name, param in signature.parameters.items()
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
      ]
      for name, value in zip(names, args):
        inputs[name] = value
      captured.update(inputs)
      raise _ProbeCaptured()

    return _capture_hook

  handles = [
    transformer.register_forward_pre_hook(_make_capture_hook(), with_kwargs=True)
    for transformer in transformers
  ]
  try:
    # `probe_fn` runs the pipeline's front half for real (text encoder, latent sampling), which
    # draws from the global RNG on the pipeline's own device, not necessarily the transformer's.
    with fork_rng_for(transformers[0], all_devices=True):
      with torch.no_grad():
        probe_fn()
  except _ProbeCaptured:
    pass
  finally:
    for handle in handles:
      handle.remove()

  if not captured:
    names = ", ".join(transformer.__class__.__name__ for transformer in transformers)
    raise ValueError(f"probe_fn never called {names}.forward, so no transformer inputs could "
                     "be captured. Make sure probe_fn runs the pipeline far enough to reach the "
                     "denoising loop.")
  return captured


def _synthesize_probe_inputs(transformer: torch.nn.Module) -> Dict[str, Any]:
  """Synthesize minimal legal inputs for a transformer forward from its signature and config.

  Batch is 1 and sequences are kept as short as the config allows, so the fake-tensor probe stays
  cheap. Parameters with a default are left to the forward; a required parameter with no known
  rule raises instead of being guessed, because a wrong guess would produce a misleading probe.

  :param transformer: Transformer module whose forward will be probed.
  :returns: Keyword arguments for `transformer.forward`.
  """

  config = getattr(transformer, "config", None)
  signature = inspect.signature(transformer.forward)

  def _config(name: str, default: Any = None) -> Any:
    if config is None:
      return default
    return getattr(config, name, default)

  in_channels = _config("in_channels", 4)
  # Qwen-Image-2.1 names its text conditioning width `context_in_dim` and leaves
  # `joint_attention_dim` unset; the FLUX family does the opposite.
  joint_dim = _config("joint_attention_dim", None) or _config("context_in_dim", None) or 16
  pooled_dim = _config("pooled_projection_dim", 16)
  patch_size = int(_config("patch_size", 1) or 1)
  axes_dims = _config("axes_dims_rope", None)
  num_axes = len(axes_dims) if axes_dims else 3
  first_param = next(transformer.parameters(), None)
  dtype = first_param.dtype if first_param is not None else torch.float32
  # Synthesized inputs must live where the weights do, otherwise a GPU transformer-only probe
  # fails on a device mismatch.
  device = first_param.device if first_param is not None else torch.device("cpu")

  seq_len = 4 * patch_size
  text_len = 4
  # Qwen-Image and the other pixel-unshuffle transformers take the latent as (B, C, H, W) and
  # patchify it inside the forward; the FLUX family takes pre-patchified (B, seq, C). A 4D rule
  # would break the FLUX family and vice versa, so the shape follows the forward annotation.
  hidden_is_4d = _takes_4d_hidden_states(transformer)
  # Qwen-Image-2.1 takes a VLM sequence of image slots instead of a latent grid: each masked slot
  # stands for 4 latent tokens, and `img_shapes[-1]` must account for all of them.
  takes_img_mask = "img_mask" in signature.parameters
  img_slots = 2
  grid = 2 * img_slots

  def _tensor(*shape: int) -> torch.Tensor:
    return torch.zeros(*shape, dtype=dtype, device=device)

  def _index(*shape: int) -> torch.Tensor:
    return torch.zeros(*shape, dtype=torch.long, device=device)

  def _flag(*shape: int) -> torch.Tensor:
    return torch.ones(*shape, dtype=torch.bool, device=device)

  # Qwen-Image only accepts a guidance tensor when the checkpoint embeds it; otherwise the
  # forward takes the guidance-free timestep overload. Passing guidance to a model that does not
  # embed it raises inside the timestep embedding, so the rule follows the config.
  guidance_embeds = bool(_config("guidance_embeds", False))

  def _hidden_states_input() -> torch.Tensor:
    if hidden_is_4d:
      return _tensor(1, in_channels, seq_len, seq_len)
    if takes_img_mask:
      return _tensor(1, img_slots, in_channels)
    return _tensor(1, seq_len, in_channels)

  rules: Dict[str, Callable[[], Any]] = {
    HIDDEN_STATES_KEY:
    _hidden_states_input,
    ENCODER_STATES_KEY:
    lambda: _tensor(1, text_len, joint_dim),
    "pooled_projections":
    lambda: _tensor(1, pooled_dim),
    "timestep":
    lambda: _tensor(1),
    "timesteps":
    lambda: _tensor(1),
    "target_timestep":
    lambda: _tensor(1),
    "img_ids":
    lambda: _index(seq_len, num_axes),
    "txt_ids":
    lambda: _index(text_len, num_axes),
    "img_shapes": (lambda: [(1, grid, grid)]
                   if takes_img_mask else [(1, seq_len // patch_size, seq_len // patch_size)]),
    "img_mask":
    lambda: _flag(1, img_slots),
    "target_token_mask":
    lambda: _flag(1, seq_len),
    "guidance":
    lambda: _tensor(1) if guidance_embeds else None,
    "attention_mask":
    lambda: torch.ones(1, seq_len, dtype=torch.long, device=device),
    "encoder_hidden_states_mask":
    lambda: torch.ones(1, text_len, dtype=torch.long, device=device),
    "return_dict":
    lambda: False,
  }

  # FLUX.3 only accepts its reference-image ids together with the reference latents, so the pair
  # is synthesized or omitted as a unit. Passing one without the other raises inside the forward.
  if "image_cond_ids" in signature.parameters:
    if "image_cond_hidden_states" in signature.parameters:
      cond_in_channels = _config("cond_in_channels", in_channels)
      rules["image_cond_hidden_states"] = lambda: _tensor(1, seq_len, cond_in_channels)
      rules["image_cond_ids"] = lambda: _index(seq_len, num_axes)
    else:
      rules["image_cond_ids"] = lambda: None

  inputs: Dict[str, Any] = {}
  missing: List[str] = []
  for name, param in signature.parameters.items():
    if name == "self" or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
      continue
    if name in rules:
      inputs[name] = rules[name]()
    elif param.default is not inspect.Parameter.empty:
      continue
    else:
      missing.append(name)

  if missing:
    raise ValueError(f"Can not synthesize probe inputs for {transformer.__class__.__name__}: "
                     f"no rule for required forward argument(s) {missing}. Pass `probe_inputs` "
                     "to AutoBlockAdapter explicitly.")
  return inputs


@dataclasses.dataclass
class AutoBlockAdapter(BlockAdapter):
  """`BlockAdapter` that discovers its block stacks and forward patterns by probing.

  Instead of requiring `blocks`, `blocks_name` and `forward_pattern` up front, this adapter runs
  one fake-tensor forward over the transformer and reads the real block I/O contract off the
  observed calls: which stacks exist, whether each is a clean repeated sequence, what the call
  site passes, and how many tensors each block returns. That is what makes the inference reliable
  where signature inspection is not -- a block may annotate a tuple return while its forward
  returns a single tensor, and a signature cannot say which output carries the hidden states.

  Nothing about the existing `BlockAdapter` or the adapter registry changes: this class is opt-in
  and never widens `BlockAdapterRegister.is_supported()`.

  By default the probe is deferred to the first inference and captures the transformer's real inputs
  from it. `probe_fn`, `probe_inputs` and `probe_now=True` force an eager probe at construction time
  instead; `probe_fn` is the eager form that lets the pipeline build every derived input itself::

    AutoBlockAdapter(pipe=pipe, probe_fn=lambda: pipe(prompt="a cat", num_inference_steps=2))

  The transformer's first forward call is captured from that run and the run is aborted right
  after, so no denoising step executes. `probe_inputs` remains available for transformer-only use.
  """

  # Probe inputs for `transformer.forward`: a dict of kwargs or a callable returning one. Only
  # needed to probe eagerly; by default the probe is deferred to the first forward and captures
  # the real inputs from it.
  probe_inputs: Optional[Union[Dict[str, Any], Callable[[], Dict[str, Any]]]] = None

  # Zero-argument callable that drives the pipeline, e.g.
  # `lambda: pipe(prompt="a cat", num_inference_steps=2)`. Setting it probes eagerly at
  # construction time instead of deferring to the first forward.
  probe_fn: Optional[Callable[[], Any]] = None

  # Whether the probe runs under FakeTensorMode. Set False for transformers that derive a tensor
  # shape from tensor values, which fake tensors can not represent.
  probe_fake: bool = True

  # Probe at construction time with synthesized inputs instead of deferring to the first
  # inference. The result is only available when the transformer's real inputs do not matter, e.g.
  # for a transformer whose forward shape is fully described by its signature and config.
  probe_now: bool = False

  # Stack selection. The name filters take precedence so a model that must recompute a stack
  # every step (FLUX.3's per-modality stacks) can opt it out.
  include_blocks_names: Optional[List[str]] = None
  exclude_blocks_names: Optional[List[str]] = None

  # How many discovered stacks to cache when neither filter is given. `longest` caches only the
  # longest homogeneous stack, so a short auxiliary stack (MiniMax-H3's two-block `token_refiner`)
  # does not pollute the residual statistics; `all` caches every discovered stack (FLUX.1's double
  # and single stacks are both cached by the handwritten adapter).
  stacks_policy: str = dataclasses.field(default="longest",
                                         metadata={"allowed_values": ["longest", "all"]})

  def __post_init__(self):
    if self.skip_post_init:
      return

    # `auto=True` is the legacy spelling of "discover the blocks for me". It now routes here, so it
    # defers to the first inference like every other AutoBlockAdapter.
    self.auto = False

    # Snapshot what the caller asked for before anything overwrites these fields, so the override
    # below can be reported instead of silently applied.
    self._requested_checks = {
      attr: bool(getattr(self, attr, False))
      for attr in ("check_forward_pattern", "check_num_outputs")
    }

    self.maybe_fake_pipe()
    transformers = self._resolve_transformers()
    if not transformers:
      # Nothing to probe yet (registry probing, cfg-only lookup): keep the base behaviour.
      super().__post_init__()
      return

    for transformer in transformers:
      if getattr(transformer, "_is_cached", False):
        raise ValueError(f"{transformer.__class__.__name__} already has cache wrappers installed, "
                         "so a probe would read the wrapper's contract instead of the block's. "
                         "Build the adapter before enabling cache.")

    # The functor rewrites block forwards, so it must be applied before the probe reads the
    # contract: probing the stock forwards would describe a contract the wrapper never sees.
    self.maybe_patchify()

    if self.probe_fn is None and self.probe_inputs is None and not self.probe_now:
      # Deferred probing wraps the pipeline's `__call__`. A transformer-only adapter has no
      # callable pipeline -- `maybe_fake_pipe` substitutes a `FakeDiffusionPipeline` placeholder
      # that nothing ever calls -- so the probe would never fire and the cache would silently never
      # be installed. Probe eagerly instead, which is all a transformer-only adapter can do.
      if isinstance(self.pipe, FakeDiffusionPipeline):
        logger.info("Transformer-only adapter: probing now, since there is no pipeline call to "
                    "defer the probe to.")
        self._auto_populate(transformers)
        self._finish_post_init()
        return
      # Deferred: the first inference carries the real transformer inputs, so no separate probe
      # run is needed. `enable_cache` routes this to `AutoCacheAdapter`, which probes and wires
      # the cache from inside that first call.
      self._deferred_transformers = transformers
      # The first denoiser is what `enable_cache`, the Ray worker and the release path have always
      # read; it stays as the marker that a probe is still pending.
      self._deferred_transformer = transformers[0]
      # Backfill the field so later stages that read `adapter.transformer` -- parallelism and
      # quantization dispatch in particular -- see the real modules before the probe has run. Every
      # denoiser is listed, otherwise `auto=True` with a parallel or quantize config would only
      # reach the first one.
      self.transformer = transformers[0] if len(transformers) == 1 else list(transformers)
      return

    self._auto_populate(transformers)
    self._finish_post_init()

  @classmethod
  def from_pipe(cls, pipe_or_transformer: Any, **kwargs: Any) -> "AutoBlockAdapter":
    """Build a deferred adapter from a pipeline or a bare transformer.

    This is what `enable_cache(..., auto=True)` uses: it bypasses the adapter registry, because
    the point is to adapt a model cache-dit has no registered adapter for.

    :param pipe_or_transformer: A pipeline, or a transformer module for transformer-only use.
    :param kwargs: Forwarded to `AutoBlockAdapter`, e.g. `exclude_blocks_names`.
    :returns: An adapter that probes on the first inference.
    """

    if isinstance(pipe_or_transformer,
                  torch.nn.Module) and not hasattr(pipe_or_transformer, "transformer"):
      return cls(transformer=pipe_or_transformer, **kwargs)
    return cls(pipe=pipe_or_transformer, **kwargs)

  @classmethod
  def from_legacy(cls, adapter: BlockAdapter, **kwargs: Any) -> "AutoBlockAdapter":
    """Rebuild a legacy `BlockAdapter(auto=True)` as a probing adapter.

    The legacy `auto` mode selected one stack by name prefix and required `forward_pattern` up
    front. Both are replaced by the probe, which discovers every stack and infers the pattern, so
    only the pipeline and transformer are carried over.

    :param adapter: The legacy adapter with `auto=True`.
    :param kwargs: Forwarded to `AutoBlockAdapter`, e.g. `exclude_blocks_names` or `probe_now`.
    :returns: An adapter that probes, eagerly when `probe_now=True`, otherwise on the first
      inference.
    """

    logger.warning("`BlockAdapter(auto=True)` now probes the transformer and infers the forward "
                   "pattern; the legacy prefix-based block selection is no longer used.")
    if adapter.forward_pattern is not None:
      logger.warning("The `forward_pattern` passed with `auto=True` is ignored: the probe infers "
                     "it from the observed block calls.")
    # Fields the probe cannot reproduce, so they are carried over rather than silently dropped.
    if adapter.blocks_policy != "max":
      logger.warning(f"`blocks_policy={adapter.blocks_policy}` is ignored: stack selection uses "
                     "`stacks_policy` or `include_blocks_names` / `exclude_blocks_names`.")
    return cls(
      pipe=adapter.pipe,
      transformer=adapter.transformer,
      patch_functor=adapter.patch_functor,
      params_modifiers=adapter.params_modifiers,
      dummy_blocks_names=adapter.dummy_blocks_names,
      has_separate_cfg=adapter.has_separate_cfg,
      **kwargs,
    )

  def _finish_post_init(self) -> None:
    """Run the base post-init steps that follow block discovery."""

    # `maybe_patchify` already ran, so the base post-init is replayed without it.
    self.maybe_fill_attrs()
    self.maybe_skip_checks()
    # `maybe_skip_checks` re-enables the signature check for diffusers transformers, but the probe
    # already verified the real contract, so both checks stay off.
    for attr, requested in self._requested_checks.items():
      if requested:
        logger.warning(f"AutoBlockAdapter forces {attr}=False although it was set to True: the "
                       "probe already observed the real block contract, and the signature and "
                       "annotation checks would reject contracts it verified (a block may name "
                       "its parameter differently from the call site, and may annotate a tuple "
                       "while returning one tensor).")
    self.check_forward_pattern = False
    self.check_num_outputs = False

  def _resolve_transformers(self) -> List[torch.nn.Module]:
    """Every denoising transformer this adapter has to probe, in execution order.

    A pipeline may own a second denoiser (`transformer_2` / `unconditional_transformer`), as Wan
    2.2 does for its high-noise and low-noise stages. Probing only the primary one would cache
    half the model and say nothing about it, so all of them are returned.

    :returns: The transformers to probe, empty when there is nothing to probe yet.
    """

    if self.transformer is not None:
      if isinstance(self.transformer, list):
        return list(self.transformer)
      return [self.transformer]
    if isinstance(self.pipe, FakeDiffusionPipeline):
      transformer = self.pipe.transformer
      return [] if transformer is None else [transformer]
    modules = [module for _, module in iter_transformer_modules(self.pipe)]
    if len(modules) > 1:
      logger.info(f"{self.pipe.__class__.__name__} owns {len(modules)} denoising transformers; "
                  "the probe describes every one of them.")
    return modules

  def _auto_populate(self,
                     transformers: List[torch.nn.Module],
                     captured_inputs: Optional[Dict[str, Any]] = None) -> None:
    """Discover the block stacks and forward patterns of every transformer.

    :param transformers: Transformers to probe, in execution order.
    :param captured_inputs: Real `transformer.forward` kwargs captured from the first inference,
      used for every transformer. A probe only reads the block I/O contract, so the inputs one
      denoiser was called with describe the others as well when their forward signatures match --
      which is what a staged pipeline such as Wan 2.2 needs, since reaching the second denoiser
      would otherwise mean running the schedule past its boundary.
    """

    all_blocks: List[List[torch.nn.ModuleList]] = []
    all_blocks_name: List[List[str]] = []
    all_patterns: List[List[ForwardPattern]] = []
    if self.probe_fn is not None:
      # `probe_fn` drives the pipeline once and captures whichever denoiser it reaches first, the
      # same way the deferred path does. Capturing per transformer would run the pipeline once per
      # denoiser and fail outright on a staged one, whose second denoiser is never reached in a
      # short probe run.
      if self.probe_inputs is not None:
        raise ValueError("Pass either `probe_fn` or `probe_inputs`, not both: `probe_fn` lets the "
                         "pipeline build the transformer inputs itself.")
      captured_inputs = _capture_transformer_inputs(transformers, self.probe_fn)
    for index, transformer in enumerate(transformers):
      try:
        blocks, blocks_name, patterns = self._probe_one(transformer, captured_inputs)
      except (ValueError, RuntimeError) as e:
        # The denoisers of a staged pipeline usually share one class, so the probe's own message
        # cannot say which half failed.
        if len(transformers) > 1:
          raise type(e)(f"denoiser {index + 1} of {len(transformers)} "
                        f"({transformer.__class__.__name__}): {e}") from e
        raise
      all_blocks.append(blocks)
      all_blocks_name.append(blocks_name)
      all_patterns.append(patterns)

    single = len(transformers) == 1
    self.transformer = transformers[0] if single else list(transformers)
    # A single transformer keeps the flat layout the handwritten adapters use; several transformers
    # use one stack list per transformer, which is what `BlockAdapter.normalize` reads as "already
    # grouped". A flat list of every stack would be read as one transformer's stacks instead, and
    # its length assert would reject the adapter.
    self.blocks = all_blocks[0] if single else all_blocks
    self.blocks_name = all_blocks_name[0] if single else all_blocks_name
    self.forward_pattern = all_patterns[0] if single else all_patterns
    # The probe observed the real contract, so neither signature- nor annotation-based check may
    # run afterwards: both would reject a contract the probe already verified (a block may name
    # its parameter differently from the call site, and may annotate a tuple while returning one
    # tensor).
    self.check_num_outputs = False
    self.check_forward_pattern = False
    if self.has_separate_cfg is False:
      self.has_separate_cfg = BlockAdapterRegister.has_separate_cfg(self.pipe)

  def _probe_one(
    self,
    transformer: torch.nn.Module,
    captured_inputs: Optional[Dict[str, Any]] = None,
  ) -> Tuple[List[torch.nn.ModuleList], List[str], List[ForwardPattern]]:
    """Discover the block stacks and forward patterns of one transformer.

    :param transformer: Transformer to probe.
    :param captured_inputs: Real `transformer.forward` kwargs captured from the first inference.
    :returns: The selected stacks, their names and their inferred patterns.
    """

    stacks, rejected = _collect_stacks(transformer)
    if rejected:
      # A real DiT builds one `to_out` ModuleList per attention layer, so listing every rejected
      # name would print kilobytes on each construction. Group by reason and show a sample.
      by_reason: Dict[str, List[str]] = {}
      for name, reason in rejected.items():
        by_reason.setdefault(reason, []).append(name)
      summary = "; ".join(f"{reason}: {len(names)} ({', '.join(sorted(names)[:3])}"
                          f"{', ...' if len(names) > 3 else ''})"
                          for reason, names in by_reason.items())
      logger.info(f"{transformer.__class__.__name__} holds ModuleList(s) that are not block stacks "
                  f"and are left uncached -- {summary}.")
    if not stacks:
      reasons = "; ".join(f"{name}: {reason}" for name, reason in rejected.items()) or "none found"
      raise ValueError(f"No repeated block stack found on {transformer.__class__.__name__} "
                       f"(rejected: {reasons}). cache-dit block patterns need a block forward "
                       f"with a '{HIDDEN_STATES_KEY}' parameter; if this model names it "
                       "differently, set the block adapter manually.")

    selected = self._select_stacks(stacks, rejected)
    if not selected:
      raise ValueError(f"No block stack left after filtering on {transformer.__class__.__name__} "
                       f"(include={self.include_blocks_names}, "
                       f"exclude={self.exclude_blocks_names}); set the block adapter manually.")

    probe_inputs = self._resolve_probe_inputs(transformer, captured_inputs)
    block_fqns = [fqn for stack in selected for fqn in stack.block_fqns]
    probe = probe_transformer(transformer,
                              probe_inputs,
                              block_fqns,
                              fake=self._probe_fake_for(transformer, probe_inputs))

    blocks: List[torch.nn.ModuleList] = []
    blocks_name: List[str] = []
    patterns: List[ForwardPattern] = []
    skipped: List[str] = []
    for stack in selected:
      calls = _calls_for_stack(probe, stack)
      if calls is None:
        skipped.append(stack.name)
        continue
      pattern = _infer_pattern(calls, stack.name)
      logger.info(f"Auto selected stack '{stack.name}': {stack.blocks[0].__class__.__name__} "
                  f"x{len(stack.blocks)}, pattern {pattern}, "
                  f"in={sorted(_tensor_inputs(calls[0]))}, out={calls[0].output_kinds}.")
      blocks.append(stack.blocks)
      blocks_name.append(stack.name)
      patterns.append(pattern)

    # A selected stack that the probe could not describe would silently leave part of the model
    # uncached, so it is reported instead. Exclude it explicitly if that is what you want.
    if skipped:
      raise ValueError(
        f"Probing {transformer.__class__.__name__} could not describe stack(s) {skipped}: the "
        "probe did not call each of their blocks exactly once, consecutively and in container "
        "order. Pass `probe_inputs`/`probe_fn` that exercise them, add them to "
        "`exclude_blocks_names` to leave them uncached, or set the block adapter manually.")

    return blocks, blocks_name, patterns

  def _select_stacks(self, stacks: List[BlockStack], rejected: Dict[str, str]) -> List[BlockStack]:
    """Choose which discovered stacks to cache.

    Explicit `include` / `exclude_blocks_names` win. By default only the **longest** homogeneous
    stack is cached: a short auxiliary stack (MiniMax-H3's two-block `token_refiner`, which carries
    no AdaLN parameters and only processes the text stream) adds noise to the residual statistics
    instead of paying for itself. `max` keeps the first stack on a tie, so the choice is stable.

    :param stacks: Candidate stacks that passed discovery.
    :param rejected: Stacks discovery rejected, keyed by name with the reason. Naming one of them is
        allowed so a caller can acknowledge a list that is deliberately left uncached.
    :returns: The stacks to cache.
    """

    known = {stack.name for stack in stacks} | set(rejected)

    def _unknown(names: List[str], arg: str) -> None:
      unknown = set(names) - known
      if unknown:
        raise ValueError(f"{arg} names unknown stack(s) {sorted(unknown)}; discovered stacks: "
                         f"{[stack.name for stack in stacks]}, rejected: {sorted(rejected)}.")

    if self.include_blocks_names is not None:
      _unknown(self.include_blocks_names, "include_blocks_names")
      wanted = set(self.include_blocks_names)
      return [stack for stack in stacks if stack.name in wanted]

    if self.exclude_blocks_names is not None:
      _unknown(self.exclude_blocks_names, "exclude_blocks_names")
      excluded = set(self.exclude_blocks_names)
      return [stack for stack in stacks if stack.name not in excluded]

    if self.stacks_policy not in ("longest", "all"):
      raise ValueError(f"stacks_policy must be 'longest' or 'all', got {self.stacks_policy!r}.")
    if self.stacks_policy == "all":
      return stacks
    if len(stacks) > 1:
      longest = max(stacks, key=lambda stack: len(stack.blocks))
      logger.info(
        "Multiple block stacks discovered; caching only the longest one "
        f"('{longest.name}', {len(longest.blocks)} blocks). The others "
        f"({[stack.name for stack in stacks if stack is not longest]}) are left uncached; "
        "pass `stacks_policy='all'` or `include_blocks_names` to cache more than one.")
      return [longest]
    return stacks

  def _probe_fake_for(self, transformer: torch.nn.Module, probe_inputs: Dict[str, Any]) -> bool:
    """Decide whether the probe can run under FakeTensorMode.

    An offloaded transformer keeps its weights on the meta device, and fake activations on the real
    execution device then fail with `FakeTensorDeviceMismatchError`. A real-tensor probe is the only
    option there: the offload hooks stream each block's weights in as it executes. This is automatic
    so leaving `probe_fake` at its default still works under layerwise offload.

    :param transformer: Transformer about to be probed.
    :param probe_inputs: Inputs the probe will run with.
    :returns: Whether the probe may use fake tensors.
    """

    if not self.probe_fake:
      return False
    meta_params = [
      name for name, param in transformer.named_parameters() if param.device.type == "meta"
    ]
    if not meta_params:
      return True
    logger.warning(
      f"{transformer.__class__.__name__} has {len(meta_params)} parameter(s) on the "
      "meta device (layerwise offload), so the probe runs with real tensors instead of "
      "fake ones: fake activations cannot mix with meta weights.")
    return False

  def _resolve_probe_inputs(self,
                            transformer: torch.nn.Module,
                            captured_inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Decide which inputs one transformer's probe forward runs with.

    Explicit inputs win over captured ones, so a caller can still override the probe for a
    transformer whose signature the captured kwargs do not fit.

    :param transformer: Transformer about to be probed.
    :param captured_inputs: Real `transformer.forward` kwargs captured from the first inference.
    :returns: Keyword arguments for `transformer.forward`.
    """

    if self.probe_fn is not None:
      # Already captured once in `_auto_populate`, so every denoiser reuses it. Capturing again
      # here would run the pipeline once per denoiser and fail on a staged one.
      return captured_inputs if captured_inputs is not None else {}
    if callable(self.probe_inputs):
      # The callable may sample tensors, so it runs under the same forked RNG as the probe.
      with fork_rng_for(transformer, all_devices=True):
        return self.probe_inputs()
    if isinstance(self.probe_inputs, dict):
      return self.probe_inputs
    if captured_inputs is not None:
      return captured_inputs
    return _synthesize_probe_inputs(transformer)
