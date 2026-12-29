from typing import Optional

from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ....logger import init_logger
from ....normalization import (
  QWEN_IMAGE21_CACHE_PASS,
  QWEN_IMAGE21_CP_PASS,
  NormalizationRecipe,
  NormalizedModelContract,
)
from ...forward_pattern import ForwardPattern
from ...parallel_request import requested_parallel_axes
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
@BlockAdapterRegister.register("_QwenImage21", requires_real_probe=True)
@BlockAdapterRegister.register("QwenImage21", requires_real_probe=True)
def qwenimage21_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import QwenImage21Transformer2DModel
  except ImportError:
    QwenImage21Transformer2DModel = None  # requires a diffusers build with Qwen-Image 2.1

  _relaxed_assert(pipe.transformer, QwenImage21Transformer2DModel)

  kwargs.setdefault("requires_real_probe", True)

  from ...v1.lowering import QwenImage21PatchFunctor

  fused_reason = getattr(pipe.transformer, "_cache_dit_v2_unsupported_reason", None)
  fused_pipeline = (pipe.__class__.__name__.startswith("_QwenImage21") or fused_reason is not None)
  if fused_pipeline:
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

  # The normalized-v2 surface uses the shared Qwen21 CP normalizer. The CP planner installs its
  # split/gather through that pass, so the surface is selected whenever parallelism is requested
  # -- and again when the transformer already carries that normalization record, or re-enabling
  # without parallelism would contradict the surface the model is on.
  requested_axes = requested_parallel_axes() or frozenset()
  record = getattr(pipe.transformer, "_cache_dit_normalization", None)
  already_normalized = record is not None and getattr(record, "surface_id", "stock") != "stock"
  if (bool(requested_axes) or already_normalized) and not fused_pipeline:
    # TP shards `attn.to_q/k/v`, `attn.to_out.0` and `img_mlp.*` inside a block and leaves the block
    # contract alone, so it needs no pass of its own and composes with the CP surface.
    normalized_surface = NormalizedModelContract(
      surface_id="qwen_image21.cp",
      required_passes=(QWEN_IMAGE21_CACHE_PASS, ),
      allowed_parallel_axes=frozenset({"cp_ulysses", "tp"}),
      required_passes_by_axis=(("cp_ulysses", QWEN_IMAGE21_CP_PASS), ),
    )
    kwargs.setdefault("v2_contract", V2Contract(normalized_surface=normalized_surface))
    kwargs.setdefault(
      "v2_normalization",
      NormalizationRecipe(surface=normalized_surface, passes=(QWEN_IMAGE21_CACHE_PASS, )),
    )
  else:
    kwargs.setdefault("v2_contract", V2Contract())

  if fused_pipeline:
    kwargs.setdefault(
      "v2_unsupported_reason",
      fused_reason
      or ("cache v2 does not support cache-dit's fused Qwen-Image 2.1 pipeline; use the stock "
          "QwenImage21Pipeline for mode=v2 or use mode=v1."),
    )
  adapter = BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    # Single-stream blocks; the v1 functor patches the forward for the collapsed wrapper while
    # normalized-v2 uses the shared normalization pass.
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_3,
    patch_functor=patch_functor,
    check_forward_pattern=True,
    has_separate_cfg=has_separate_cfg,
    **kwargs,
  )
  return adapter


@BlockAdapterRegister.register("QwenImage")
def qwenimage_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import QwenImageTransformer2DModel
  except ImportError:
    QwenImageTransformer2DModel = None  # requires diffusers>=0.35.2

  _relaxed_assert(pipe.transformer, QwenImageTransformer2DModel)

  pipe_cls_name: str = pipe.__class__.__name__
  if pipe_cls_name.startswith("QwenImageControlNet"):
    from ...v1.lowering import (
      QwenImageControlNetPatchFunctor, )

    # The ControlNet residuals are injected into every block's stream from outside the block
    # call, so a cached pass would apply them a different number of times; v2 must recompute.
    # Callers passing their own `v2_contract` (or `skip_post_init` from probe/CFG checks) win.
    kwargs.setdefault(
      "v2_contract",
      V2Contract(force_compute_inputs=frozenset(
        {"controlnet_block_samples", "controlnet_single_block_samples"}), ))
    return BlockAdapter(
      pipe=pipe,
      transformer=pipe.transformer,
      blocks=pipe.transformer.transformer_blocks,
      forward_pattern=ForwardPattern.Pattern_1,
      patch_functor=QwenImageControlNetPatchFunctor(),
      check_forward_pattern=True,
      has_separate_cfg=True,
      **kwargs,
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
