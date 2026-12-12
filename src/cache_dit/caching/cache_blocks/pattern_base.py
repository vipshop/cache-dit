import inspect
import logging
import sys
import torch
import torch.distributed as dist
from ..cache_contexts.cache_context import CachedContext
from ..cache_contexts.cache_manager import (
  CachedContextManager,
  ContextNotExistError,
)
from ..forward_pattern import ForwardPattern
from ..cache_types import CacheType
from ...logger import init_logger

logger = init_logger(__name__)

try:
  from diffusers.hooks.context_parallel import ContextParallelSplitHook
except ImportError:
  ContextParallelSplitHook = None
  logger.debug("Context parallelism in cache-dit requires 'diffusers>=0.36.dev0.\n"
               "Please install latest version of diffusers from source via: \n"
               "pip install git+https://github.com/huggingface/diffusers.git")

try:
  from ...distributed.parallel.context_parallel import (
    _ContextParallelSplitHook as _CacheDiTContextParallelSplitHook, )
except ImportError:
  _CacheDiTContextParallelSplitHook = None
  logger.debug("cache-dit context parallelism hooks are unavailable; the "
               "cache residual will not be sharded under context parallelism.")


class CachedBlocks_Pattern_Base(torch.nn.Module):
  _supported_patterns = [
    ForwardPattern.Pattern_0,
    ForwardPattern.Pattern_1,
    ForwardPattern.Pattern_2,
  ]

  def __init__(
    self,
    # 0. Transformer blocks configuration
    transformer_blocks: torch.nn.ModuleList,
    transformer: torch.nn.Module = None,
    forward_pattern: ForwardPattern = ForwardPattern.Pattern_0,
    check_forward_pattern: bool = True,
    check_num_outputs: bool = True,
    # 1. Cache context configuration
    cache_prefix: str = None,  # maybe un-need.
    cache_context: CachedContext | str = None,
    context_manager: CachedContextManager = None,
    cache_type: CacheType = CacheType.DBCache,
    **kwargs,
  ):
    super().__init__()

    # 0. Transformer blocks configuration
    self.transformer = transformer
    self.transformer_blocks = transformer_blocks
    self.forward_pattern = forward_pattern
    self.check_forward_pattern = check_forward_pattern
    self.check_num_outputs = check_num_outputs
    # 1. Cache context configuration
    self.cache_prefix = cache_prefix
    self.cache_context = cache_context
    self.context_manager = context_manager
    self.cache_type = cache_type

    self._check_forward_pattern()
    self._check_cache_type()
    logger.info(f"Match Blocks: {self.__class__.__name__}, for "
                f"{self.cache_prefix}, cache_context: {self.cache_context}, "
                f"context_manager: {self.context_manager.name}.")

  def _check_forward_pattern(self):
    if not self.check_forward_pattern:
      logger.warning(f"Skipped Forward Pattern Check: {self.forward_pattern}")
      return

    assert (self.forward_pattern.Supported and self.forward_pattern
            in self._supported_patterns), f"Pattern {self.forward_pattern} is not supported now!"

    if self.transformer_blocks is not None:
      for block in self.transformer_blocks:
        # Special case for HiDreamBlock
        if hasattr(block, "block"):
          if isinstance(block.block, torch.nn.Module):
            block = block.block

        forward_parameters = set(inspect.signature(block.forward).parameters.keys())

        if self.check_num_outputs:
          num_outputs = str(inspect.signature(
            block.forward).return_annotation).count("torch.Tensor")

          if num_outputs > 0:
            assert len(self.forward_pattern.Out) == num_outputs, (
              f"The number of block's outputs is {num_outputs} don't not "
              f"match the number of the pattern: {self.forward_pattern}, "
              f"Out: {len(self.forward_pattern.Out)}.")

        for required_param in self.forward_pattern.In:
          assert (required_param
                  in forward_parameters), f"The input parameters must contains: {required_param}."

  @torch.compiler.disable
  def _check_cache_type(self):
    assert (self.cache_type == CacheType.DBCache
            ), f"Cache type {self.cache_type} is not supported for CachedBlocks."

  @torch.compiler.disable
  def _check_cache_params(self):
    self._check_cache_type()
    assert self.context_manager.Fn_compute_blocks() <= len(self.transformer_blocks), (
      f"Fn_compute_blocks {self.context_manager.Fn_compute_blocks()} must be less than "
      f"the number of transformer blocks {len(self.transformer_blocks)}")
    assert self.context_manager.Bn_compute_blocks() <= len(self.transformer_blocks), (
      f"Bn_compute_blocks {self.context_manager.Bn_compute_blocks()} must be less than "
      f"the number of transformer blocks {len(self.transformer_blocks)}")

  def call_blocks(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    *args,
    **kwargs,
  ):
    # Call all blocks to process the hidden states without cache.
    for block in self.transformer_blocks:
      hidden_states = block(
        hidden_states,
        encoder_hidden_states,
        *args,
        **kwargs,
      )
      hidden_states, encoder_hidden_states = self._process_block_outputs(
        hidden_states, encoder_hidden_states)
    return hidden_states, encoder_hidden_states

  @torch.compiler.disable
  def _process_block_outputs(
    self,
    hidden_states: torch.Tensor | tuple,
    encoder_hidden_states: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not isinstance(hidden_states, torch.Tensor):
      hidden_states, encoder_hidden_states = hidden_states
      if not self.forward_pattern.Return_H_First:
        hidden_states, encoder_hidden_states = (
          encoder_hidden_states,
          hidden_states,
        )
    return hidden_states, encoder_hidden_states

  @torch.compiler.disable
  def _process_forward_outputs(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor | None] | torch.Tensor:
    return (hidden_states if self.forward_pattern.Return_H_Only else
            ((hidden_states, encoder_hidden_states) if self.forward_pattern.Return_H_First else
             (encoder_hidden_states, hidden_states)))

  @torch.compiler.disable
  def _iter_cp_split_hooks(self, module: torch.nn.Module):
    # Yield outer CP split hooks in registration order first, then inner TP-SP split hooks.
    if hasattr(module, "_diffusers_hook"):
      for hook in module._diffusers_hook.hooks.values():
        if ContextParallelSplitHook is not None and isinstance(hook, ContextParallelSplitHook):
          yield hook
    registry = getattr(module, "_cache_dit_hook", None)
    if registry is None:
      return
    if _CacheDiTContextParallelSplitHook is not None:
      for hook_name in registry._hook_order:
        hook = registry.hooks.get(hook_name)
        if isinstance(hook, _CacheDiTContextParallelSplitHook):
          yield hook
    tp_sp = sys.modules.get("cache_dit.distributed.tp.sequence_parallel")
    sp_hook_cls = getattr(tp_sp, "SequenceParallelSplitHook", None)
    if sp_hook_cls is not None:
      for hook_name in registry._hook_order:
        hook = registry.hooks.get(hook_name)
        if isinstance(hook, sp_hook_cls):
          yield hook

  @torch.compiler.disable
  def _check_if_context_parallel_enabled(
    self,
    module: torch.nn.Module,
  ) -> bool:
    return next(self._iter_cp_split_hooks(module), None) is not None

  @torch.compiler.disable
  def _shard_with_cp_split_hook(
    self,
    hook,
    hidden_states: torch.Tensor,
    target_shape: torch.Size,
  ) -> torch.Tensor | None:
    # Replay one CP or TP-SP primary hidden_states split hook; return an exact match immediately or
    # the first changed shard so outer-CP + inner-TP-SP hooks compose without double-splitting.
    metadata = getattr(hook, "metadata", None)
    if not metadata:
      return None
    is_sp = hasattr(hook, "_prepare_split_input")
    prepare = hook._prepare_split_input if is_sp else hook._prepare_cp_input
    fallback: torch.Tensor | None = None
    for spec in metadata.values():
      if is_sp and not getattr(spec, "is_primary", False):
        continue
      if not hasattr(spec, "split_dim") or getattr(spec, "split_output", False):
        continue
      expected_dims = getattr(spec, "expected_dims", None)
      if expected_dims is not None and hidden_states.ndim != expected_dims:
        continue
      sharded = prepare(hidden_states, spec)
      if sharded is None:
        continue
      if sharded.shape == target_shape:
        return sharded
      if (fallback is None and sharded.shape != hidden_states.shape
          and sharded.ndim == len(target_shape)
          and all(t <= s <= h for t, s, h in zip(target_shape, sharded.shape,
                                                 hidden_states.shape))):
        fallback = sharded
    return fallback

  def _get_Fn_residual(
    self,
    original_hidden_states: torch.Tensor,
    hidden_states: torch.Tensor,
  ) -> torch.Tensor:
    # NOTE: CP and/or TP-SP hooks split the sequence inside the first Fn block, so wrapper-level
    # `original_hidden_states` stays full-length while `hidden_states` is already sharded. Replay
    # at most one primary CP split hook and one primary TP-SP split hook outer-to-inner.
    if original_hidden_states.shape == hidden_states.shape:
      return hidden_states - original_hidden_states.to(hidden_states.device)
    split_hooks = list(self._iter_cp_split_hooks(self.transformer_blocks[0]))
    if not split_hooks:
      return hidden_states - original_hidden_states.to(hidden_states.device)
    current = original_hidden_states
    applied_cp = False
    applied_sp = False
    for split_hook in split_hooks:
      is_sp = hasattr(split_hook, "_prepare_split_input")
      if (is_sp and applied_sp) or (not is_sp and applied_cp):
        continue
      sharded = self._shard_with_cp_split_hook(split_hook, current, hidden_states.shape)
      if sharded is None:
        continue
      current = sharded
      if is_sp:
        applied_sp = True
      else:
        applied_cp = True
      if current.shape == hidden_states.shape:
        return hidden_states - current.to(hidden_states.device)
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(f"Sequence split hooks are active in Fn blocks, and the shape of "
                   f"original_hidden_states {original_hidden_states.shape} and "
                   f"hidden_states {hidden_states.shape} differ after Fn blocks, "
                   f"but no matching split hook chain produced the target shape. Use "
                   f"hidden_states as Fn_hidden_states_residual directly.")
    return hidden_states

  def forward(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    *args,
    **kwargs,
  ):
    # Use it's own cache context.
    try:
      self.context_manager.set_context(self.cache_context)
      self._check_cache_params()
    except ContextNotExistError as e:
      logger.warning(f"Cache context not exist: {e}, skip cache.")
      # Call all blocks to process the hidden states.
      hidden_states, encoder_hidden_states = self.call_blocks(
        hidden_states,
        encoder_hidden_states,
        *args,
        **kwargs,
      )
      return self._process_forward_outputs(
        hidden_states,
        encoder_hidden_states,
      )

    original_hidden_states = hidden_states
    # Call first `n` blocks to process the hidden states for
    # more stable diff calculation.
    hidden_states, encoder_hidden_states = self.call_Fn_blocks(
      hidden_states,
      encoder_hidden_states,
      *args,
      **kwargs,
    )

    Fn_hidden_states_residual = self._get_Fn_residual(original_hidden_states, hidden_states)
    del original_hidden_states

    self.context_manager.mark_step_begin()
    # Residual L1 diff or Hidden States L1 diff
    can_use_cache = self.context_manager.can_cache(
      (Fn_hidden_states_residual
       if not self.context_manager.is_l1_diff_enabled() else hidden_states),
      parallelized=self._is_parallelized(),
      prefix=(f"{self.cache_prefix}_Fn_residual" if not self.context_manager.is_l1_diff_enabled()
              else f"{self.cache_prefix}_Fn_hidden_states"),
    )

    if can_use_cache:
      self.context_manager.add_cached_step()
      del Fn_hidden_states_residual
      hidden_states, encoder_hidden_states = self.context_manager.apply_cache(
        hidden_states,
        encoder_hidden_states,
        prefix=(f"{self.cache_prefix}_Bn_residual" if self.context_manager.is_cache_residual() else
                f"{self.cache_prefix}_Bn_hidden_states"),
        encoder_prefix=(f"{self.cache_prefix}_Bn_residual"
                        if self.context_manager.is_encoder_cache_residual() else
                        f"{self.cache_prefix}_Bn_hidden_states"),
      )

      # Call last `n` blocks to further process the hidden states
      # for higher precision.
      hidden_states, encoder_hidden_states = self.call_Bn_blocks(
        hidden_states,
        encoder_hidden_states,
        *args,
        **kwargs,
      )
    else:
      self.context_manager.set_Fn_buffer(
        Fn_hidden_states_residual,
        prefix=f"{self.cache_prefix}_Fn_residual",
      )
      if self.context_manager.is_l1_diff_enabled():
        # for hidden states L1 diff
        self.context_manager.set_Fn_buffer(
          hidden_states,
          f"{self.cache_prefix}_Fn_hidden_states",
        )
      del Fn_hidden_states_residual

      (
        hidden_states,
        encoder_hidden_states,
        hidden_states_residual,
        encoder_hidden_states_residual,
      ) = self.call_Mn_blocks(  # middle
        hidden_states,
        encoder_hidden_states,
        *args,
        **kwargs,
      )

      if self.context_manager.is_cache_residual():
        self.context_manager.set_Bn_buffer(
          hidden_states_residual,
          prefix=f"{self.cache_prefix}_Bn_residual",
        )
      else:
        self.context_manager.set_Bn_buffer(
          hidden_states,
          prefix=f"{self.cache_prefix}_Bn_hidden_states",
        )

      if self.context_manager.is_encoder_cache_residual():
        self.context_manager.set_Bn_encoder_buffer(
          encoder_hidden_states_residual,
          prefix=f"{self.cache_prefix}_Bn_residual",
        )
      else:
        self.context_manager.set_Bn_encoder_buffer(
          encoder_hidden_states,
          prefix=f"{self.cache_prefix}_Bn_hidden_states",
        )

      # Call last `n` blocks to further process the hidden states
      # for higher precision.
      hidden_states, encoder_hidden_states = self.call_Bn_blocks(
        hidden_states,
        encoder_hidden_states,
        *args,
        **kwargs,
      )

    # patch cached stats for blocks or remove it.
    return self._process_forward_outputs(
      hidden_states,
      encoder_hidden_states,
    )

  @torch.compiler.disable
  def _is_parallelized(self):
    # Compatible with distributed inference.
    return any((
      all((
        self.transformer is not None,
        getattr(self.transformer, "_is_parallelized", False),
      )),
      (dist.is_initialized() and dist.get_world_size() > 1),
    ))

  @torch.compiler.disable
  def _is_in_cache_step(self):
    # Check if the current step is in cache steps.
    # If so, we can skip some Bn blocks and directly
    # use the cached values.
    return (self.context_manager.get_current_step() in self.context_manager.get_cached_steps()) or (
      self.context_manager.get_current_step() in self.context_manager.get_cfg_cached_steps())

  @torch.compiler.disable
  def _Fn_blocks(self):
    # Select first `n` blocks to process the hidden states for
    # more stable diff calculation.
    # Fn: [0,...,n-1]
    selected_Fn_blocks = self.transformer_blocks[:self.context_manager.Fn_compute_blocks()]
    return selected_Fn_blocks

  @torch.compiler.disable
  def _Mn_blocks(self):  # middle blocks
    # M(N-2n): only transformer_blocks [n,...,N-n], middle
    if self.context_manager.Bn_compute_blocks() == 0:  # WARN: x[:-0] = []
      selected_Mn_blocks = self.transformer_blocks[self.context_manager.Fn_compute_blocks():]
    else:
      selected_Mn_blocks = self.transformer_blocks[self.context_manager.Fn_compute_blocks(
      ):-self.context_manager.Bn_compute_blocks()]
    return selected_Mn_blocks

  @torch.compiler.disable
  def _Bn_blocks(self):
    # Bn: transformer_blocks [N-n+1,...,N-1]
    selected_Bn_blocks = self.transformer_blocks[-self.context_manager.Bn_compute_blocks():]
    return selected_Bn_blocks

  def call_Fn_blocks(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    *args,
    **kwargs,
  ):
    for block in self._Fn_blocks():
      hidden_states = block(
        hidden_states,
        encoder_hidden_states,
        *args,
        **kwargs,
      )
      hidden_states, encoder_hidden_states = self._process_block_outputs(
        hidden_states, encoder_hidden_states)

    return hidden_states, encoder_hidden_states

  def call_Mn_blocks(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    *args,
    **kwargs,
  ):
    original_hidden_states = hidden_states
    original_encoder_hidden_states = encoder_hidden_states

    for block in self._Mn_blocks():
      hidden_states = block(
        hidden_states,
        encoder_hidden_states,
        *args,
        **kwargs,
      )
      hidden_states, encoder_hidden_states = self._process_block_outputs(
        hidden_states, encoder_hidden_states)

    # compute hidden_states residual
    hidden_states = hidden_states.contiguous()

    hidden_states_residual = hidden_states - original_hidden_states

    if encoder_hidden_states is not None and original_encoder_hidden_states is not None:
      encoder_hidden_states = encoder_hidden_states.contiguous()
      encoder_hidden_states_residual = encoder_hidden_states - original_encoder_hidden_states
    else:
      encoder_hidden_states_residual = None

    return (
      hidden_states,
      encoder_hidden_states,
      hidden_states_residual,
      encoder_hidden_states_residual,
    )

  def call_Bn_blocks(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    *args,
    **kwargs,
  ):
    if self.context_manager.Bn_compute_blocks() == 0:
      return hidden_states, encoder_hidden_states

    for block in self._Bn_blocks():
      hidden_states = block(
        hidden_states,
        encoder_hidden_states,
        *args,
        **kwargs,
      )
      hidden_states, encoder_hidden_states = self._process_block_outputs(
        hidden_states, encoder_hidden_states)

    return hidden_states, encoder_hidden_states
