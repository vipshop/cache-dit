import torch

import inspect
import dataclasses
import warnings
from collections.abc import Iterable

from typing import Any, Tuple, List, Optional, Union

from diffusers import DiffusionPipeline, ModelMixin
from ..v1.lowering import PatchFunctor
from ..forward_pattern import ForwardPattern
from ..params_modifier import ParamsModifier
from ..cache_contexts.cache_config import normalize_cache_mode
from ..v2.contracts import V2Contract
from ...normalization.contracts import NormalizationRecipe

from ...logger import init_logger
from ...utils import resolve_transformer, TRANSFORMER_ATTR_NAMES

logger = init_logger(__name__)


def attach_v2_normalization(adapter: Optional["BlockAdapter"]) -> Optional["BlockAdapter"]:
  """Attach a registered v2 normalized surface and recipe to an adapter.

  The model target is resolved from the adapter's transformer class. Fresh adapters built by
  model-specific factories get the registered surface automatically; adapters that already carry
  an explicit normalized surface/recipe (for example Qwen-Image 2.1 opt-in) are left untouched.

  :param adapter: Adapter to enrich, or None.
  :returns: The adapter with ``v2_contract.normalized_surface`` and ``v2_normalization`` attached
    when its transformer target has a registered v2 pass. Required adapters fail closed with
    ``v2_unsupported_reason`` when the target cannot be normalized; for them an already
    legacy-patched transformer is only accepted when its rewrite was applied by a parallel planner
    and the adapter declares that parallel legacy rewrite v2-safe (Wan-Animate-2).
  """

  if adapter is None:
    return None
  if hasattr(adapter, "__dict__"):
    if getattr(adapter, "_v2_normalization_attempted", False):
      return adapter
    adapter._v2_normalization_attempted = True
  if getattr(adapter, "v2_normalization", None) is not None:
    return adapter
  contract = getattr(adapter, "v2_contract", None)
  if contract is not None:
    existing = getattr(contract, "normalized_surface", None)
    if existing is not None and getattr(existing, "surface_id", "stock") != "stock":
      return adapter

  def fail_closed(reason: str):
    if getattr(adapter, "v2_normalization_required", False):
      if not getattr(adapter, "v2_unsupported_reason", None):
        adapter.v2_unsupported_reason = (
          "cache v2 requires a registered normalized surface for this model, but " + reason + ".")
      logger.warning(f"v2 normalization is required for {adapter.__class__.__name__}, but "
                     f"{reason}; cache v2 will be rejected.")
    return adapter

  transformers = getattr(adapter, "transformer", None)
  if transformers is None:
    transformers = getattr(getattr(adapter, "pipe", None), "transformer", None)
  if isinstance(transformers, list):
    transformers = BlockAdapter.flatten(transformers)
  elif transformers is not None:
    transformers = [transformers]
  else:
    return fail_closed("the adapter has no transformer to inspect")
  transformers = [item for item in transformers if isinstance(item, torch.nn.Module)]
  if not transformers:
    return fail_closed("the adapter has no transformer module")
  patched = [item for item in transformers if getattr(item, "_is_patched", False)]
  if patched:
    # A parallel planner may have already installed its legacy v1 rewrite before the adapter is
    # rebuilt; v2 wraps that rewritten callable directly and must not normalize it as stock.
    logger.warning(f"skipping v2 normalization attachment for {adapter.__class__.__name__}: "
                   "the transformer was already rewritten by a legacy PatchFunctor.")
    if len(patched) != len(transformers):
      return fail_closed("only some transformers were rewritten by a legacy PatchFunctor")
    if any(not (getattr(item, "_is_parallelized", False)
                or getattr(item, "_parallelism_config", None) is not None) for item in patched):
      return fail_closed("the transformer was already rewritten by a legacy PatchFunctor")
    if (getattr(adapter, "v2_normalization_required", False)
        and not getattr(adapter, "v2_parallel_patch_safe", False)):
      return fail_closed("the transformer was already rewritten by a legacy PatchFunctor")
    return adapter

  from ...normalization.guards import NormalizationGuardError, validate_surface_compatibility
  from ...normalization.passes.v2 import v2_normalization_for_model

  resolved = [v2_normalization_for_model(transformer) for transformer in transformers]
  if any(item is None for item in resolved):
    if any(item is not None for item in resolved):
      logger.warning(f"skipping v2 normalization attachment for {adapter.__class__.__name__}: "
                     "not every transformer has a registered v2 normalization target.")
    return fail_closed("no registered normalization target matched the transformer class")
  surface, recipe = resolved[0]
  if any(item[0] != surface for item in resolved[1:]):
    logger.warning(f"skipping v2 normalization attachment for {adapter.__class__.__name__}: "
                   "transformers resolve to different normalized surfaces.")
    return fail_closed("transformers resolve to different normalized surfaces")
  if contract is None:
    contract = V2Contract()
  candidate = dataclasses.replace(contract, normalized_surface=surface)
  try:
    validate_surface_compatibility(candidate)
  except NormalizationGuardError as exc:
    # An explicit contract that conflicts with the registered surface is the caller's safety
    # decision; keep it instead of replacing it with a surface that would fail validation later.
    logger.warning(f"keeping the explicit v2 contract for {adapter.__class__.__name__} instead "
                   f"of attaching normalized surface '{surface.surface_id}': {exc}")
    return fail_closed(f"the explicit v2 contract conflicts with surface '{surface.surface_id}'")
  adapter.v2_contract = candidate
  adapter.v2_normalization = recipe
  return adapter


class FakeDiffusionPipeline:
  # A placeholder for pipelines when pipe is None.
  def __init__(
    self,
    transformer: Optional[torch.nn.Module | ModelMixin] = None,
  ):
    self.transformer = transformer  # Reference only


@dataclasses.dataclass
class BlockAdapter:
  """Describe how cache-dit should discover and patch transformer blocks.

  `BlockAdapter` is the main advanced integration surface for unsupported or custom models. It can
  wrap a full pipeline or a transformer-only module, point cache-dit at one or more `ModuleList`
  block collections, declare the block forward I/O contract via `ForwardPattern`, and optionally
  apply a model-specific `PatchFunctor` before caching hooks are installed.
  """

  # Transformer configurations.
  pipe: Union[
    DiffusionPipeline,
    FakeDiffusionPipeline,
    Any,
  ] = None

  # single transformer (most cases) or list of transformers (Wan2.2, etc)
  transformer: Union[
    torch.nn.Module,
    List[torch.nn.Module],
  ] = None

  # Block Level Flags
  # Each transformer contains a list of blocks-list,
  # blocks_name-list, dummy_blocks_names-list, etc.
  blocks: Union[
    torch.nn.ModuleList,
    List[torch.nn.ModuleList],
    List[List[torch.nn.ModuleList]],
  ] = None

  # transformer_blocks, blocks, etc.
  blocks_name: Union[
    str,
    List[str],
    List[List[str]],
  ] = None

  unique_blocks_name: Union[
    str,
    List[str],
    List[List[str]],
  ] = dataclasses.field(default_factory=list)

  dummy_blocks_names: Union[
    List[str],
    List[List[str]],
  ] = dataclasses.field(default_factory=list)

  forward_pattern: Union[
    ForwardPattern,
    List[ForwardPattern],
    List[List[ForwardPattern]],
  ] = None

  # modify cache context params for specific blocks.
  params_modifiers: Optional[Union[
    ParamsModifier,
    List[ParamsModifier],
    List[List[ParamsModifier]],
  ]] = None

  check_forward_pattern: Optional[bool] = None
  check_num_outputs: bool = False

  # Pipeline Level Flags
  # Patch Functor: Flux, etc.
  patch_functor: Optional[PatchFunctor] = None
  # Flags for separate cfg
  has_separate_cfg: bool = False

  # Flags to control auto block adapter
  # NOTE: `auto=True` routes to `AutoBlockAdapter`, which probes every denoiser the pipeline owns.
  auto: bool = False
  allow_prefixes: List[str] = dataclasses.field(default_factory=lambda: [
    "transformer",
    "single_transformer",
    "blocks",
    "layers",
    "single_stream_blocks",
    "double_stream_blocks",
  ])
  check_prefixes: bool = True
  allow_suffixes: List[str] = dataclasses.field(default_factory=lambda: ["TransformerBlock"])
  check_suffixes: bool = False
  blocks_policy: str = dataclasses.field(default="max", metadata={"allowed_values": ["max", "min"]})

  # Other Flags
  skip_post_init: bool = False
  # Set when the forward derives a tensor shape from tensor values (for example Qwen-Image 2.1's
  # `repeat_interleave` driven by `img_mask`), so an auto probe must run with real tensors.
  requires_real_probe: bool = False
  v2_contract: V2Contract = dataclasses.field(default_factory=V2Contract)
  v2_normalization: Optional[NormalizationRecipe] = None
  v2_normalization_required: bool = False
  v2_parallel_patch_safe: bool = False
  v2_unsupported_reason: Optional[str] = None
  # Cache implementation this model requires (e.g. `"v2"` when the loop reads per-call KV-cache
  # state that the v1 block lowering does not preserve). `None` keeps the historical default mode;
  # an unspecified cache mode resolves to this value and a conflicting explicit mode fails closed.
  required_cache_mode: Optional[str] = None

  def __post_init__(self):
    if self.skip_post_init:
      return

    self.maybe_fake_pipe()
    if any((self.pipe is not None, self.transformer is not None)):
      self.maybe_fill_attrs()
      self.maybe_skip_checks()
      attach_v2_normalization(self)

  def maybe_fake_pipe(self):
    if self.pipe is None:
      self.pipe = FakeDiffusionPipeline()
      logger.warning("pipe is None, use FakeDiffusionPipeline instead.")

  def maybe_skip_checks(self):
    if self.check_forward_pattern is None:
      if self.transformer is not None:
        if self.nested_depth(self.transformer) == 0:
          transformer = self.transformer
        elif self.nested_depth(self.transformer) == 1:
          transformer = self.transformer[0]
        else:
          raise ValueError("transformer nested depth can't more than 1, "
                           f"current is: {self.nested_depth(self.transformer)}")
        if transformer.__module__.startswith("diffusers"):
          self.check_forward_pattern = True
          logger.info(f"Found transformer from diffusers: {transformer.__module__} "
                      "enable check_forward_pattern by default.")
        else:
          self.check_forward_pattern = False
          logger.info(f"Found transformer NOT from diffusers: {transformer.__module__} "
                      "disable check_forward_pattern by default.")

    # Only a real accelerate offload hook rewrites the forward signature. cache-dit's layerwise
    # offload also tags `_hf_hook` on the module it streams, to advertise the execution device, but
    # it leaves `forward` intact, so that marker must not disable the pattern check.
    _hf_hook = getattr(self.transformer, "_hf_hook", None)
    if _hf_hook is not None and hasattr(_hf_hook, "pre_forward"):
      logger.warning("_hf_hook is not None, force skip pattern check!")
      self.check_forward_pattern = False
      self.check_num_outputs = False
    elif getattr(self.transformer, "_diffusers_hook", None) is not None:
      logger.warning("_diffusers_hook is not None, force skip pattern check!")
      self.check_forward_pattern = False
      self.check_num_outputs = False

  def maybe_fill_attrs(self):
    # NOTE: This func should be call before normalize.
    # Allow empty `blocks_names`, we will auto fill it.
    # TODO: preprocess more empty attrs.
    if self.transformer is not None and self.blocks is not None and self.blocks_name is None:

      def _find(transformer, blocks):
        attr_names = dir(transformer)
        assert isinstance(blocks, torch.nn.ModuleList)
        blocks_name = None
        for attr_name in attr_names:
          if (attr := getattr(transformer, attr_name, None)) is not None:
            if isinstance(attr, torch.nn.ModuleList) and id(attr) == id(blocks):
              blocks_name = attr_name
              break
        assert blocks_name is not None, "No blocks_name match, please set it manually!"
        return blocks_name

      if self.nested_depth(self.transformer) == 0:
        if self.nested_depth(self.blocks) == 0:  # str
          self.blocks_name = _find(self.transformer, self.blocks)
        elif self.nested_depth(self.blocks) == 1:
          self.blocks_name = [_find(self.transformer, blocks) for blocks in self.blocks]
        else:
          raise ValueError("Blocks nested depth can't more than 1 if transformer "
                           f"is not a list, current is: {self.nested_depth(self.blocks)}")
      elif self.nested_depth(self.transformer) == 1:  # List[str]
        if self.nested_depth(self.blocks) == 1:  # List[str]
          assert len(self.transformer) == len(self.blocks)
          self.blocks_name = [
            _find(transformer, blocks) for transformer, blocks in zip(self.transformer, self.blocks)
          ]
        elif self.nested_depth(self.blocks) == 2:  # List[List[str]]
          assert len(self.transformer) == len(self.blocks)
          self.blocks_name = []
          for i in range(len(self.blocks)):
            self.blocks_name.append(
              [_find(self.transformer[i], blocks) for blocks in self.blocks[i]])
        else:
          raise ValueError("Blocks nested depth can only be 1 or 2 "
                           "if transformer is a list, current is: "
                           f"{self.nested_depth(self.blocks)}")
      else:
        raise ValueError("transformer nested depth can't more than 1, "
                         f"current is: {self.nested_depth(self.transformer)}")
      logger.info(f"Auto fill blocks_name: {self.blocks_name}.")

  def maybe_patchify(self, *args, **kwargs):
    # Process some specificial cases, specific for transformers
    # that has different forward patterns between single_transformer_blocks
    # and transformer_blocks , such as Flux (diffusers < 0.35.0).

    if self.patch_functor is not None:
      if self.transformer is not None:
        if self.nested_depth(self.transformer) == 0:
          self.patch_functor.apply(self.transformer, *args, **kwargs)
        elif self.nested_depth(self.transformer) == 1:
          for transformer in self.transformer:
            self.patch_functor.apply(transformer, *args, **kwargs)
        else:
          raise ValueError("transformer nested depth can't more than 1, "
                           f"current is: {self.nested_depth(self.transformer)}")
      else:
        assert hasattr(self.pipe,
                       "transformer"), ("pipe.transformer can not be None when patch_functor "
                                        "is provided and transformer is None.")
        self.patch_functor.apply(self.pipe.transformer, *args, **kwargs)

  def apply_patch_functor(self, mode: Optional[str] = None, transformers=None) -> None:
    """Apply the v1 forward rewrite during assembly, never for per-block cache v2.

    :param mode: Effective cache mode; None preserves the v1 default.
    :param transformers: Optional explicit denoiser list used by auto probing.
    """
    if normalize_cache_mode(mode) == "v2":
      if self.patch_functor is not None:
        logger.info(
          f"Cache v2 keeps the stock contract; skip {self.patch_functor.__class__.__name__}.")
      return
    if self.skip_post_init or self.patch_functor is None:
      return
    if not type(self.patch_functor).__module__.startswith("cache_dit."):
      warnings.warn(
        "BlockAdapter.patch_functor is deprecated and will be removed after cache-dit v2.0.0. "
        "Use cache_dit.normalization / BlockAdapter.v2_normalization for v2, or "
        "cache_dit.caching.v1.lowering for v1 lowering.",
        DeprecationWarning,
        stacklevel=3,
      )
    installed = transformers
    if installed is None:
      installed = self.transformer
      if installed is None:
        installed = getattr(self.pipe, "transformer", None)
    if isinstance(installed, list):
      installed = BlockAdapter.flatten(installed)
    elif installed is not None:
      installed = [installed]
    else:
      installed = []
    if any(
        getattr(transformer, "_cache_dit_cache_mode", None) == "v2"
        or hasattr(transformer, "_cache_dit_v2_installer") for transformer in installed):
      return
    if transformers is None:
      self.maybe_patchify()
      return
    for transformer in transformers:
      if not getattr(transformer, "_is_patched", False):
        self.patch_functor.apply(transformer)

  @staticmethod
  def auto_block_adapter(adapter: "BlockAdapter",
                         cache_mode: Optional[str] = None) -> "BlockAdapter":
    """Populate block metadata by probing the transformer.

    `auto=True` now routes to `AutoBlockAdapter`, which discovers every block stack and infers the
    forward pattern from the observed block calls, so `forward_pattern` is no longer required. The
    adapter is returned already probed, because `CachedAdapter.cachify` continues to install the
    cache from the returned adapter.

    The prefix-based selection this replaced is kept in `_legacy_auto_block_adapter` for reference.

    :param adapter: Adapter with `auto=True`.
    :returns: An `AutoBlockAdapter` with inferred blocks, names and patterns.
    """

    from .auto_block_adapters import AutoBlockAdapter

    return AutoBlockAdapter.from_legacy(adapter, probe_now=True, cache_mode=cache_mode)

  @staticmethod
  def _legacy_auto_block_adapter(adapter: "BlockAdapter", ) -> "BlockAdapter":
    """Select one block list by name prefix and validate it against a declared pattern.

    Superseded by :meth:`auto_block_adapter`, which probes instead of matching names. Kept so the
    old behaviour stays readable and can be restored.

    :param adapter: Partially configured adapter whose pipeline and forward pattern are already set.
    :returns: A new adapter with inferred transformer block metadata.
    """

    assert adapter.auto, ("Please manually set `auto` to True, or, manually "
                          "set all the transformer blocks configuration.")
    assert adapter.pipe is not None, "adapter.pipe can not be None."
    assert adapter.forward_pattern is not None, "adapter.forward_pattern can not be None."
    pipe = adapter.pipe
    if isinstance(pipe, FakeDiffusionPipeline):
      raise ValueError("Can not auto block adapter for FakeDiffusionPipeline.")

    # A pipeline may expose its denoising transformer under another name: MiniMax-H3 loads
    # `transformer_ref` instead of `transformer` for the `ref2va` workflow, and only ever one of the
    # two exists.
    _, transformer = resolve_transformer(pipe)
    assert transformer is not None, (
      f"Neither {' nor '.join(TRANSFORMER_ATTR_NAMES)} is set on the pipeline; "
      "auto block adapter needs one of them.")

    # "transformer_blocks", "blocks", "single_transformer_blocks", "layers"
    blocks, blocks_name = BlockAdapter.find_match_blocks(
      transformer=transformer,
      allow_prefixes=adapter.allow_prefixes,
      allow_suffixes=adapter.allow_suffixes,
      check_prefixes=adapter.check_prefixes,
      check_suffixes=adapter.check_suffixes,
      blocks_policy=adapter.blocks_policy,
      forward_pattern=adapter.forward_pattern,
      check_num_outputs=adapter.check_num_outputs,
      # `None` means "not decided yet" for the adapter, and the selection stage must keep
      # validating: passing it through would read as `not None` and silently skip the check.
      check_forward_pattern=(True if adapter.check_forward_pattern is None else
                             adapter.check_forward_pattern),
    )

    return BlockAdapter(
      pipe=pipe,
      transformer=transformer,
      blocks=blocks,
      blocks_name=blocks_name,
      forward_pattern=adapter.forward_pattern,
    )

  @staticmethod
  def check_block_adapter(adapter: "BlockAdapter", ) -> bool:
    """Validate that the adapter has the minimum fields required for caching.

    :param adapter: Adapter instance to validate.
    :returns: `True` when the adapter contains enough information for cache installation.
    """

    if getattr(adapter, "_is_normalized", False):
      return True

    def _check_warning(attr: str):
      if getattr(adapter, attr, None) is None:
        logger.warning(f"{attr} is None!")
        return False
      return True

    if not _check_warning("pipe"):
      return False

    if not _check_warning("transformer"):
      return False

    if not _check_warning("blocks"):
      return False

    if not _check_warning("blocks_name"):
      return False

    if not _check_warning("forward_pattern"):
      return False

    if BlockAdapter.nested_depth(adapter.blocks) == 0:
      blocks = adapter.blocks
    else:
      blocks = BlockAdapter.flatten(adapter.blocks)[0]

    if not isinstance(blocks, torch.nn.ModuleList):
      logger.warning("blocks is not ModuleList.")
      return False

    return True

  @staticmethod
  def find_match_blocks(
    transformer: torch.nn.Module,
    allow_prefixes: List[str] = [
      "transformer_blocks",
      "single_transformer_blocks",
      "blocks",
      "layers",
      "single_stream_blocks",
      "double_stream_blocks",
    ],
    allow_suffixes: List[str] = [
      "TransformerBlock",
    ],
    check_prefixes: bool = True,
    check_suffixes: bool = False,
    **kwargs,
  ) -> Tuple[torch.nn.ModuleList, str]:
    """Find the most likely transformer block list for a module.

    :param transformer: Transformer module being inspected.
    :param allow_prefixes: Attribute prefixes considered likely block-list names.
    :param allow_suffixes: Block class-name suffixes used as an optional filter.
    :param check_prefixes: Whether to restrict the search to `allow_prefixes`.
    :param check_suffixes: Whether to restrict candidate blocks to `allow_suffixes`.
    :param kwargs: Additional pattern-matching options such as `forward_pattern`,
      `check_forward_pattern`, and `blocks_policy`.
    :returns: A tuple `(blocks, blocks_name)` for the selected non-empty `ModuleList` (empty
      `ModuleList` attributes are ignored with a warning).
    :raises ValueError: When no non-empty candidate `ModuleList` matches.
    """

    # Check prefixes
    if check_prefixes:
      blocks_names = []
      for attr_name in dir(transformer):
        for prefix in allow_prefixes:
          if attr_name.startswith(prefix):
            blocks_names.append(attr_name)
    else:
      blocks_names = dir(transformer)

    # Check ModuleList
    valid_names = []
    valid_count = []
    empty_blocks_names = []
    forward_pattern = kwargs.pop("forward_pattern", None)
    for blocks_name in blocks_names:
      if (blocks := getattr(transformer, blocks_name, None)) is not None:
        if isinstance(blocks, torch.nn.ModuleList):
          # Ignore empty stacks before `blocks[0]` and before pattern matching: pattern matching
          # vacuously returns True on an empty ModuleList (`all([])`).
          if len(blocks) == 0:
            empty_blocks_names.append(blocks_name)
            continue
          block = blocks[0]
          block_cls_name: str = block.__class__.__name__
          # Check suffixes
          if isinstance(block, torch.nn.Module) and (any(
            (block_cls_name.endswith(allow_suffix)
             for allow_suffix in allow_suffixes)) or (not check_suffixes)):
            # May check forward pattern
            if forward_pattern is not None:
              if BlockAdapter.match_blocks_pattern(
                  blocks,
                  forward_pattern,
                  logging=False,
                  **kwargs,
              ):
                valid_names.append(blocks_name)
                valid_count.append(len(blocks))
            else:
              valid_names.append(blocks_name)
              valid_count.append(len(blocks))

    if empty_blocks_names:
      logger.warning("Ignoring empty ModuleList attributes during block matching: "
                     f"{', '.join(empty_blocks_names)}.")

    if not valid_names:
      msg = "Auto selected transformer blocks failed, please set it manually."
      if empty_blocks_names:
        msg += f" Empty ModuleList attributes were ignored: {', '.join(empty_blocks_names)}."
      raise ValueError(msg)

    final_name = valid_names[0]
    final_count = valid_count[0]
    block_policy = kwargs.get("blocks_policy", "max")

    for blocks_name, count in zip(valid_names, valid_count):
      blocks = getattr(transformer, blocks_name)
      logger.info(f"Auto selected transformer blocks: {blocks_name}, "
                  f"class: {blocks[0].__class__.__name__}, "
                  f"num blocks: {count}")
      if block_policy == "max":
        if final_count < count:
          final_count = count
          final_name = blocks_name
      else:
        if final_count > count:
          final_count = count
          final_name = blocks_name

    final_blocks = getattr(transformer, final_name)

    logger.info(f"Final selected transformer blocks: {final_name}, "
                f"class: {final_blocks[0].__class__.__name__}, "
                f"num blocks: {final_count}, block_policy: {block_policy}.")

    return final_blocks, final_name

  @staticmethod
  def find_blocks(transformer: torch.nn.Module, ) -> List[torch.nn.ModuleList]:
    total_blocks = []
    for attr in dir(transformer):
      if (blocks := getattr(transformer, attr, None)) is not None:
        if isinstance(blocks, torch.nn.ModuleList) and len(blocks) > 0:
          if isinstance(blocks[0], torch.nn.Module):
            total_blocks.append(blocks)
    return total_blocks

  @staticmethod
  def match_block_pattern(
    block: torch.nn.Module,
    forward_pattern: ForwardPattern,
    **kwargs,
  ) -> bool:
    """Check whether one block satisfies a declared `ForwardPattern`.

    :param block: Transformer block instance to inspect.
    :param forward_pattern: Expected block I/O signature pattern.
    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    :returns: `True` when the block matches the requested forward pattern.
    """

    if not kwargs.get("check_forward_pattern", True):
      return True

    assert (forward_pattern.Supported and forward_pattern in ForwardPattern.supported_patterns()
            ), f"Pattern {forward_pattern} is not support now!"

    # NOTE: Special case for HiDreamBlock
    if hasattr(block, "block"):
      if isinstance(block.block, torch.nn.Module):
        block = block.block

    forward_parameters = set(inspect.signature(block.forward).parameters.keys())

    in_matched = all(name in forward_parameters for name in forward_pattern.In)
    contract = kwargs.get("v2_contract")
    if not in_matched and contract is not None:
      surface = getattr(contract, "normalized_surface", None)
      if surface is not None and surface.surface_id != "stock":
        hidden_name = surface.hidden_name
        encoder_name = surface.encoder_name
      else:
        hidden_name = contract.hidden_name
        encoder_name = contract.encoder_name
      stock_names = [hidden_name]
      if not forward_pattern.Forward_H_only and encoder_name is not None:
        stock_names.append(encoder_name)
      in_matched = all(name in forward_parameters for name in stock_names)
    out_matched = True

    # Default to the `BlockAdapter.check_num_outputs` field (False): a block's return annotation
    # may claim a tuple while its forward returns a single tensor, so the annotation must not
    # reject a pattern unless the caller opts into trusting it.
    if kwargs.get("check_num_outputs", False):
      num_outputs = str(inspect.signature(block.forward).return_annotation).count("torch.Tensor")

      if num_outputs > 0 and len(forward_pattern.Out) != num_outputs:
        # output pattern not match
        out_matched = False

    return in_matched and out_matched

  @staticmethod
  def match_blocks_pattern(
    transformer_blocks: torch.nn.ModuleList,
    forward_pattern: ForwardPattern,
    logging: bool = True,
    **kwargs,
  ) -> bool:
    """Check whether every block in a block list satisfies one pattern.

    :param transformer_blocks: Transformer blocks to use for the operation.
    :param forward_pattern: Expected block I/O signature pattern.
    :param logging: Whether to emit informational logs about successful matching.
    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    :returns: `True` when all blocks satisfy the declared pattern.
    """

    if not kwargs.get("check_forward_pattern", True):
      if logging:
        logger.warning(f"Skipped Forward Pattern Check: {forward_pattern}")
      return True

    assert (forward_pattern.Supported and forward_pattern in ForwardPattern.supported_patterns()
            ), f"Pattern {forward_pattern} is not support now!"

    assert isinstance(transformer_blocks, torch.nn.ModuleList)

    pattern_matched_states = []
    for block in transformer_blocks:
      pattern_matched_states.append(
        BlockAdapter.match_block_pattern(
          block,
          forward_pattern,
          **kwargs,
        ))

    pattern_matched = all(pattern_matched_states)  # all block match
    if pattern_matched and logging:
      block_cls_names = [block.__class__.__name__ for block in transformer_blocks]
      block_cls_names = list(set(block_cls_names))
      if len(block_cls_names) == 1:
        block_cls_names = block_cls_names[0]
      logger.info(f"Match Block Forward Pattern: {block_cls_names}, {forward_pattern}"
                  f"\nIN:{forward_pattern.In}, OUT:{forward_pattern.Out})")

    return pattern_matched

  @staticmethod
  def normalize(
    adapter: "BlockAdapter",
    unique: bool = True,
    cache_mode: Optional[str] = None,
  ) -> "BlockAdapter":
    """Normalize nested adapter fields into a predictable internal layout.

    :param adapter: Adapter to normalize.
    :param unique: Whether duplicated nested entries should be deduplicated.
    :param cache_mode: Effective cache implementation used to select the signature contract.
    :returns: The normalized adapter.
    """

    if getattr(adapter, "_is_normalized", False):
      return adapter

    if normalize_cache_mode(cache_mode) != "v2" and adapter.patch_functor is not None:
      targets = (adapter.transformer
                 if isinstance(adapter.transformer, list) else [adapter.transformer])
      if any(not getattr(transformer, "_is_patched", False) for transformer in targets):
        adapter.apply_patch_functor("v1")

    if BlockAdapter.nested_depth(adapter.transformer) == 0:
      adapter.transformer = [adapter.transformer]

    def _normalize_attr(attr: Any):
      normalized_attr = attr
      if attr is None:
        return normalized_attr

      if BlockAdapter.nested_depth(attr) == 0:
        normalized_attr = [[attr]]
      elif BlockAdapter.nested_depth(attr) == 1:  # List
        if attr:  # not-empty
          if len(attr) == len(adapter.transformer):
            normalized_attr = [[a] for a in attr]
          else:
            normalized_attr = [attr]
        else:  # [] empty
          normalized_attr = [[] for _ in range(len(adapter.transformer))]

      assert len(adapter.transformer) == len(normalized_attr)
      return normalized_attr

    adapter.blocks = _normalize_attr(adapter.blocks)
    adapter.blocks_name = _normalize_attr(adapter.blocks_name)
    adapter.forward_pattern = _normalize_attr(adapter.forward_pattern)
    adapter.dummy_blocks_names = _normalize_attr(adapter.dummy_blocks_names)
    raw_modifiers = adapter.params_modifiers
    # Reject a flat modifier list shorter than the transformer list before `_normalize_attr` trips
    # a bare length assert; an already grouped list (`[[PM], []]`) explicitly scopes each denoiser.
    modifiers = [] if raw_modifiers is None else BlockAdapter.flatten([raw_modifiers])
    grouped_modifiers = raw_modifiers is not None and BlockAdapter.nested_depth(raw_modifiers) > 1
    if not grouped_modifiers and 0 < len(modifiers) < len(adapter.transformer):
      raise ValueError(f"params_modifiers supplies {len(modifiers)} modifier(s) for "
                       f"{len(adapter.transformer)} transformer(s); pass one ParamsModifier "
                       "per cache context (one per block group), or none at all.")
    adapter.params_modifiers = _normalize_attr(adapter.params_modifiers)
    # Some times, the cache_config will be None.
    # So we do not perform unique check here.
    if unique:
      BlockAdapter.unique(adapter, cache_mode=cache_mode)

    adapter._is_normalized = True

    return adapter

  @classmethod
  def unique(cls, adapter: "BlockAdapter", cache_mode: Optional[str] = None):
    # NOTE: Users should never call this function
    for i in range(len(adapter.blocks)):
      assert len(adapter.blocks[i]) == len(adapter.blocks_name[i])
      assert len(adapter.blocks[i]) == len(adapter.forward_pattern[i])

    # Generate unique blocks names
    if len(adapter.unique_blocks_name) == 0:
      for i in range(len(adapter.transformer)):
        adapter.unique_blocks_name.append([
          f"{name}_{hash(id(blocks))}" for blocks, name in zip(
            adapter.blocks[i],
            adapter.blocks_name[i],
          )
        ])
    else:
      assert len(adapter.transformer) == len(adapter.unique_blocks_name)

    # Also check Match Forward Pattern
    for i in range(len(adapter.transformer)):
      for forward_pattern, blocks in zip(adapter.forward_pattern[i], adapter.blocks[i]):
        assert BlockAdapter.match_blocks_pattern(
          blocks,
          forward_pattern=forward_pattern,
          check_num_outputs=adapter.check_num_outputs,
          check_forward_pattern=adapter.check_forward_pattern,
          v2_contract=(adapter.v2_contract if normalize_cache_mode(cache_mode) == "v2" else None),
        ), ("No block forward pattern matched, "
            f"supported lists: {ForwardPattern.supported_patterns()}")

  @classmethod
  def assert_normalized(cls, adapter: "BlockAdapter"):
    if not getattr(adapter, "_is_normalized", False):
      raise RuntimeError("block_adapter must be normailzed.")

  @classmethod
  def is_normalized(cls, adapter: "BlockAdapter") -> bool:
    return getattr(adapter, "_is_normalized", False)

  @classmethod
  def is_cached(cls, adapter: Any) -> bool:
    """Return whether the target (and all of its transformers, for multi-transformer inputs) is
    cached.

    :param adapter: A `BlockAdapter`, pipeline/transformer module, list of transformer modules, or
      an object carrying `_is_cached`.
    :returns: `True` only when every transformer in a `BlockAdapter` or list is cached (and the
      adapter's pipeline is marked cached for a `BlockAdapter`); `False` for an empty list.
    """
    if isinstance(adapter, cls):
      cls.assert_normalized(adapter)
      transformers = (adapter.transformer
                      if isinstance(adapter.transformer, list) else [adapter.transformer])
      return bool(transformers) and all((
        getattr(adapter.pipe, "_is_cached", False),
        all(getattr(t, "_is_cached", False) for t in transformers),
      ))
    elif isinstance(
        adapter,
      (DiffusionPipeline, torch.nn.Module),
    ):
      return getattr(adapter, "_is_cached", False)
    elif isinstance(adapter, list):  # [TRN_0,...]
      if not adapter:
        return False
      assert all(isinstance(t, torch.nn.Module) for t in adapter)
      return all(getattr(t, "_is_cached", False) for t in adapter)
    else:
      return getattr(adapter, "_is_cached", False)

  @classmethod
  def is_parallelized(cls, adapter: Any) -> bool:
    if isinstance(adapter, cls):
      cls.assert_normalized(adapter)
      return getattr(adapter.transformer[0], "_is_parallelized", False)
    elif isinstance(adapter, DiffusionPipeline):
      return getattr(adapter.transformer, "_is_parallelized", False)
    elif isinstance(adapter, torch.nn.Module):
      return getattr(adapter, "_is_parallelized", False)
    elif isinstance(adapter, list):  # [TRN_0,...]
      assert isinstance(adapter[0], torch.nn.Module)
      return getattr(adapter[0], "_is_parallelized", False)
    else:
      return getattr(adapter, "_is_parallelized", False)

  @classmethod
  def is_quantized(cls, adapter: Any) -> bool:
    if isinstance(adapter, cls):
      cls.assert_normalized(adapter)
      return getattr(adapter.transformer[0], "_is_quantized", False)
    elif isinstance(adapter, DiffusionPipeline):
      return getattr(adapter.transformer, "_is_quantized", False)
    elif isinstance(adapter, torch.nn.Module):
      return getattr(adapter, "_is_quantized", False)
    elif isinstance(adapter, list):  # [TRN_0,...]
      assert isinstance(adapter[0], torch.nn.Module)
      return getattr(adapter[0], "_is_quantized", False)
    else:
      return getattr(adapter, "_is_quantized", False)

  @classmethod
  def nested_depth(cls, obj: Any):
    # str: 0; List[str]: 1; List[List[str]]: 2
    atom_types = (
      str,
      bytes,
      torch.nn.ModuleList,
      torch.nn.Module,
      torch.Tensor,
    )
    if isinstance(obj, atom_types):
      return 0
    if not isinstance(obj, Iterable):
      return 0
    if isinstance(obj, dict):
      items = obj.values()
    else:
      items = obj

    max_depth = 0
    for item in items:
      current_depth = cls.nested_depth(item)
      if current_depth > max_depth:
        max_depth = current_depth
    return 1 + max_depth

  @classmethod
  def flatten(cls, attr: List[Any]) -> List[Any]:
    atom_types = (
      str,
      bytes,
      torch.nn.ModuleList,
      torch.nn.Module,
      torch.Tensor,
    )
    if not isinstance(attr, list):
      return attr
    flattened = []
    for item in attr:
      if isinstance(item, list) and not isinstance(item, atom_types):
        flattened.extend(cls.flatten(item))
      else:
        flattened.append(item)
    return flattened
