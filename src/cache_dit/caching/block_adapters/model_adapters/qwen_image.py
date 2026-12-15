from typing import Optional

from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ....logger import init_logger
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _default_call_float, _relaxed_assert

logger = init_logger(__name__)


def _qwenimage21_default_cfg_scale(pipe) -> Optional[float]:
  """Return the pipeline's default classifier-free guidance scale, if discoverable.

  :param pipe: Pipeline instance.
  :returns: The default `true_cfg_scale` / `guidance_scale`, or `None` when unknown.
  """

  default = _default_call_float(pipe, "true_cfg_scale")
  if default is not None:
    return default

  guider = getattr(pipe, "guider", None)
  if guider is not None:
    for attr in ("guidance_scale", "true_cfg_scale"):
      value = getattr(guider, attr, None)
      if isinstance(value, (int, float)):
        return float(value)
      config = getattr(guider, "config", None)
      value = getattr(config, attr, None)
      if isinstance(value, (int, float)):
        return float(value)

  return None


# NOTE: The registry returns the first class-name prefix that matches, so "QwenImage21" must be
# registered before "QwenImage" ("QwenImage21*" class names also start with "QwenImage").
@BlockAdapterRegister.register("_QwenImage21")
@BlockAdapterRegister.register("QwenImage21")
def qwenimage21_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import QwenImage21Transformer2DModel
  except ImportError:
    QwenImage21Transformer2DModel = None  # requires a diffusers build with Qwen-Image 2.1

  _relaxed_assert(pipe.transformer, QwenImage21Transformer2DModel)

  from ...patch_functors import QwenImage21PatchFunctor

  if pipe.__class__.__name__.startswith("_QwenImage21"):
    # cache-dit's own optimisation pass: install the fused forwards instead of the stock ones.
    from ....models.pipelines.qwen_image21.functor import _QwenImage21PatchFunctor

    patch_functor = _QwenImage21PatchFunctor()
  else:
    patch_functor = QwenImage21PatchFunctor()

  cfg_scale = _qwenimage21_default_cfg_scale(pipe)
  # Qwen-Image 2.1 samples without guidance by default, so each step runs the transformer once.
  # Cache-dit would otherwise assume two forwards per step (cond -> uncond) and count every step
  # as half a step. Unknown defaults keep the previous, guidance-enabled behavior.
  has_separate_cfg = True if cfg_scale is None else cfg_scale > 1.0
  if not has_separate_cfg:
    logger.warning(
      f"Qwen-Image 2.1 defaults to true_cfg_scale={cfg_scale}, which runs a single transformer "
      "forward per step; separate CFG bookkeeping is disabled. Set `enable_separate_cfg=True` in "
      "the cache config if you pass `true_cfg_scale > 1` together with a negative prompt.")

  # The transformer ships a custom parallel planner that v2 does not implement, so v2 must reject
  # it instead of guessing. The default None/extract/cached KV lifecycle is left untouched.
  kwargs.setdefault("v2_contract", V2Contract(reject_parallel=True))

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    # Single-stream blocks; the transformer forward is patched by the functor so that the
    # per-layer prefix KV cache survives the cached-blocks wrapper.
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    patch_functor=patch_functor,
    check_forward_pattern=True,
    has_separate_cfg=has_separate_cfg,
    **kwargs,
  )


@BlockAdapterRegister.register("QwenImage")
def qwenimage_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import QwenImageTransformer2DModel
  except ImportError:
    QwenImageTransformer2DModel = None  # requires diffusers>=0.35.2

  _relaxed_assert(pipe.transformer, QwenImageTransformer2DModel)

  pipe_cls_name: str = pipe.__class__.__name__
  if pipe_cls_name.startswith("QwenImageControlNet"):
    from ...patch_functors import (
      QwenImageControlNetPatchFunctor, )

    return BlockAdapter(
      pipe=pipe,
      transformer=pipe.transformer,
      blocks=pipe.transformer.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_1,
      patch_functor=QwenImageControlNetPatchFunctor(),
      check_forward_pattern=True,
      has_separate_cfg=True,
      # The ControlNet residuals are injected into every block's stream from outside the block
      # call, so a cached pass would apply them a different number of times; v2 must recompute.
      v2_contract=V2Contract(force_compute_inputs=frozenset(
        {"controlnet_block_samples", "controlnet_single_block_samples"}), ),
    )
  else:
    return BlockAdapter(
      pipe=pipe,
      transformer=pipe.transformer,
      blocks=pipe.transformer.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_1,
      check_forward_pattern=True,
      has_separate_cfg=True,
      **kwargs,
    )
