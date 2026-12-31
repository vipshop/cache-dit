from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _default_call_float, _relaxed_assert


# NOTE: the registry dispatches by the first matching class-name prefix, so "Ideogram46" must come before
# "Ideogram4": `Ideogram46Pipeline` and `Ideogram46Transformer2DModel` both start with "Ideogram4".
@BlockAdapterRegister.register("Ideogram46")
def ideogram46_adapter(pipe, **kwargs) -> BlockAdapter:
  """BlockAdapter for Ideogram 4.6 dev (single-stream transformer with optional sequential CFG).

  `Ideogram46Pipeline` packs `[pad][text][reference latents][image]` into one sequence and runs a
  single `Ideogram46Transformer2DModel` whose blocks are `(hidden_states, attention_mask,
  image_rotary_emb, adaln_input) -> hidden_states` (Pattern_3) with no loop-body ops. Unlike
  Ideogram 4 there is no sibling `unconditional_transformer`: the default `guidance_scale=1.0` is
  one transformer pass per step, while `guidance_scale > 1.0` runs a second sequential pass on the
  negative prompt (separate CFG branch bookkeeping, which the caller enables through
  `enable_separate_cfg=True`). `has_separate_cfg` is derived from the pipeline's default
  `guidance_scale` so a guidance-free default keeps the v2 inferred-cadence guard armed.

  The single input stream carries no encoder output stream, so the v2 contract declares
  `encoder_name=None` explicitly.

  :param pipe: `Ideogram46Pipeline`, or a wrapper exposing only the `transformer`.
  :param kwargs: Additional keyword arguments forwarded to the `BlockAdapter`.
  :returns: The BlockAdapter covering the `layers` stack of the transformer.
  """
  try:
    from diffusers import Ideogram46Transformer2DModel
  except ImportError:
    Ideogram46Transformer2DModel = None  # requires a diffusers build with Ideogram 4.6

  _relaxed_assert(pipe.transformer, Ideogram46Transformer2DModel)

  cfg_scale = _default_call_float(pipe, "guidance_scale")
  has_separate_cfg = cfg_scale is not None and cfg_scale > 1.0

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.layers,
    forward_pattern=ForwardPattern.Pattern_3,
    check_forward_pattern=True,
    has_separate_cfg=has_separate_cfg,
    v2_contract=V2Contract(encoder_name=None),
    **kwargs,
  )


@BlockAdapterRegister.register("Ideogram4")
def ideogram4_adapter(pipe, **kwargs) -> BlockAdapter:
  """BlockAdapter for Ideogram 4 (asymmetric-CFG transformer pair).

  `Ideogram4Pipeline` denoises with two independent `Ideogram4Transformer2DModel` partitions:
  `transformer` runs the packed [text, image] sequence and `unconditional_transformer` runs the
  image-only positions with zeroed text features, then the two velocities are blended. Each
  partition owns its own `layers` stack and is called exactly once per denoising step, so both are
  cached as sibling entries (the Wan 2.2 `transformer` / `transformer_2` layout) instead of one
  merged stack: every cache context then sees one forward per step, which is why
  `has_separate_cfg` stays False and the per-branch step counters line up 1:1 with the steps.
  Checkpoints that ship without the unconditional partition (and transformer-only usage) fall back
  to a single cached stack.

  The block contract is `(hidden_states, attention_mask, image_rotary_emb, adaln_input)` ->
  `hidden_states` (Pattern_3) and the block loop carries no extra body ops, so no PatchFunctor is
  needed.

  :param pipe: `Ideogram4Pipeline`, or a wrapper exposing only the transformer partitions.
  :param kwargs: Additional keyword arguments forwarded to the `BlockAdapter`.
  :returns: The BlockAdapter covering the `layers` stack of every loaded partition.
  """
  from diffusers import Ideogram4Transformer2DModel

  _relaxed_assert(pipe.transformer, Ideogram4Transformer2DModel)

  transformers = [pipe.transformer]
  unconditional_transformer = getattr(pipe, "unconditional_transformer", None)
  if unconditional_transformer is not None:
    _relaxed_assert(unconditional_transformer, Ideogram4Transformer2DModel)
    transformers.append(unconditional_transformer)

  return BlockAdapter(
    pipe=pipe,
    transformer=transformers,
    blocks=[transformer.layers for transformer in transformers],
    blocks_name=["layers"] * len(transformers),
    forward_pattern=[ForwardPattern.Pattern_3] * len(transformers),
    check_forward_pattern=True,
    has_separate_cfg=False,
    **kwargs,
  )
