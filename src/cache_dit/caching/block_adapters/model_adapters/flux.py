from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ....envs import ENV
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert

# FLUX.2-Klein-KV replaces every block's attention processor with one of these two classes: they
# read `kv_cache_mode` / `kv_cache` / `num_ref_tokens` from the forward kwargs and keep per-layer
# reference-token K/V, so the model's loop contract differs from the plain FLUX.2 transformer.
_FLUX2_KV_PROCESSORS = frozenset({"Flux2KVAttnProcessor", "Flux2KVParallelSelfAttnProcessor"})


def _flux2_kv_processor_types() -> tuple:
  """Return the FLUX.2 KV attention processor classes when this diffusers build ships them.

  :returns: The processor classes, or an empty tuple on diffusers builds without KV processors.
  """

  try:
    from diffusers.models.transformers.transformer_flux2 import (
      Flux2KVAttnProcessor,
      Flux2KVParallelSelfAttnProcessor,
    )
  except ImportError:
    return ()
  return (Flux2KVAttnProcessor, Flux2KVParallelSelfAttnProcessor)


def _flux2_uses_kv_cache(transformer) -> bool:
  """Whether a FLUX.2 transformer runs the FLUX.2-Klein-KV reference-KV attention processors.

  The check looks at the block attention processors themselves (instance type, with a class-name
  fallback for vendored processors), never at the pipeline class name: plain FLUX.2 and FLUX.2-Klein
  transformers share the same class and must keep their old contract.

  :param transformer: Candidate FLUX.2 transformer.
  :returns: True when the transformer carries the FLUX.2 KV-cache attention processors.
  """

  processor_types = _flux2_kv_processor_types()
  for blocks_attr in ("transformer_blocks", "single_transformer_blocks"):
    blocks = getattr(transformer, blocks_attr, None)
    if not blocks:
      continue
    processor = getattr(getattr(blocks[0], "attn", None), "processor", None)
    if processor_types and isinstance(processor, processor_types):
      return True
    if type(processor).__name__ in _FLUX2_KV_PROCESSORS:
      return True
  return False


def _flux2_kv_v2_contract(base: V2Contract) -> V2Contract:
  """Add the FLUX.2-Klein-KV extract/cached KV protocol to a FLUX.2 contract.

  `extract` is step 0 of the sampled schedule: every block must compute and the pass must not
  record its reference-token residual as cache history for the shorter cached passes. The first
  `cached` pass after an extract refreshes the residual buffers (coordinator default KV protocol),
  and passes without reference images (`kv_cache_mode=None`) stay cacheable.

  :param base: Contract carrying the shared FLUX.2 inputs.
  :returns: Contract extended with the KV mode protocol.
  """

  return V2Contract(
    force_compute_inputs=base.force_compute_inputs,
    allowed_kv_modes=frozenset({None, "extract", "cached"}),
    force_compute_kv_modes=frozenset({"extract"}),
  )


# NOTE: The registry returns the first class-name prefix that matches, so "_Flux3Klein" must be
# registered before "Flux3". A modular pipeline still resolves through its own class name
# ("Flux3DistilledModularPipeline" starts with "Flux3", and `_verified_modular_pipelines` covers
# it), so this entry is what makes the *transformer-only* path work: `get_adapter(transformer)`,
# `has_separate_cfg(transformer)` and the `FakeDiffusionPipeline` wrapper all dispatch on
# `_Flux3KleinTransformer2DModel`, which does not start with "Flux3" and would otherwise fall
# through every entry.
@BlockAdapterRegister.register("_Flux3Klein")
def flux3_klein_adapter(pipe, **kwargs) -> BlockAdapter:
  """Block adapter for cache-dit's fused FLUX.3 pass.

  Same blocks and pattern as `flux3_adapter`: only the joint stack is cached, and the fused
  block forwards live on those same block instances.

  :param pipe: FLUX.3 modular pipeline whose transformer was upgraded in place.
  :param kwargs: Forwarded to `flux3_adapter`.
  :returns: The block adapter for the fused FLUX.3 transformer.
  """

  return flux3_adapter(pipe, **kwargs)


# NOTE: The registry returns the first class-name prefix that matches, so "Flux3" must be
# registered before "Flux" ("Flux3*" class names also start with "Flux").
@BlockAdapterRegister.register("Flux3")
def flux3_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import Flux3Transformer2DModel

  _relaxed_assert(pipe.transformer, Flux3Transformer2DModel)

  # FLUX.3 first runs one per-mode block stack per token mode (text / image / reference image),
  # then a single joint stack over [text, image(+reference)] tokens. The joint stack
  # `single_transformer_blocks` is the one cached: it carries the whole sequence and holds most of
  # the FLOPs, while the per-mode stacks are recomputed every step so that the cached joint
  # residuals stay anchored to the current per-mode features. See `docs/` for the modular pipeline
  # template.
  guider = getattr(pipe, "guider", None)
  has_separate_cfg = bool(guider is not None and getattr(guider, "num_conditions", 1) > 1)

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.single_transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_1,
    check_forward_pattern=True,
    has_separate_cfg=has_separate_cfg,
    **kwargs,
  )


@BlockAdapterRegister.register("Flux")
def flux_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import FluxTransformer2DModel
  from ...v1.lowering import FluxPatchFunctor

  supported_transformers = (FluxTransformer2DModel, )
  try:
    from diffusers import Flux2Transformer2DModel

    supported_transformers += (Flux2Transformer2DModel, )
  except ImportError:
    Flux2Transformer2DModel = None  # requires diffusers>=0.36.dev0

  _relaxed_assert(pipe.transformer, supported_transformers)

  # FLUX ControlNet applies `controlnet_block_samples` / `controlnet_single_block_samples` to the
  # residual streams between block calls, so v2 must recompute such passes instead of reusing a
  # cache decision.
  v2_contract = V2Contract(force_compute_inputs=frozenset({
    "controlnet_block_samples",
    "controlnet_single_block_samples",
  }))

  transformer_cls_name: str = pipe.transformer.__class__.__name__
  if not transformer_cls_name.startswith("Nunchaku") and not transformer_cls_name.startswith(
      "Flux2"):
    # NOTE(DefTruth): Users should never use this variable directly,
    # it is only for developers to control whether to enable dummy
    # blocks, default to enabled.

    if not ENV.CACHE_DIT_FLUX_ENABLE_DUMMY_BLOCKS:
      return BlockAdapter(
        pipe=pipe,
        transformer=pipe.transformer,
        blocks=[
          pipe.transformer.transformer_blocks,
          pipe.transformer.single_transformer_blocks,
        ],
        forward_pattern=[
          ForwardPattern.Pattern_1,
          ForwardPattern.Pattern_1,
        ],
        check_forward_pattern=True,
        v2_contract=v2_contract,
        **kwargs,
      )
    else:
      return BlockAdapter(
        pipe=pipe,
        transformer=pipe.transformer,
        blocks=(pipe.transformer.transformer_blocks + pipe.transformer.single_transformer_blocks),
        blocks_name="transformer_blocks",
        dummy_blocks_names=["single_transformer_blocks"],
        patch_functor=FluxPatchFunctor(),
        forward_pattern=ForwardPattern.Pattern_1,
        v2_contract=v2_contract,
        **kwargs,
      )
  else:
    # Case for Flux2Transformer2DModel and NunchakuFluxTransformer2DModel
    uses_kv_cache = _flux2_uses_kv_cache(pipe.transformer)
    if uses_kv_cache:
      v2_contract = _flux2_kv_v2_contract(v2_contract)
    return BlockAdapter(
      pipe=pipe,
      transformer=pipe.transformer,
      blocks=[
        pipe.transformer.transformer_blocks,
        pipe.transformer.single_transformer_blocks,
      ],
      forward_pattern=[
        ForwardPattern.Pattern_1,
        ForwardPattern.Pattern_3,
      ],
      check_forward_pattern=True,
      v2_contract=v2_contract,
      required_cache_mode="v2" if uses_kv_cache else None,
      **kwargs,
    )


# FLUX.2-Klein's own optimisation pass (`_Flux2KleinPipeline`) renames the transformer class, so
# no registered prefix matches it any more: `BlockAdapterRegister.get_adapter` then returns
# `None` and `enable_cache` fails outright. Registering the `_` prefix keeps the FLUX.2 shape -
# two block lists, `Pattern_1`/`Pattern_3`, no patch functor - and is resolved before `Flux`
# because the registry takes the first matching prefix.
@BlockAdapterRegister.register("_Flux2Klein")
def flux2_klein_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import Flux2Transformer2DModel

  transformer = pipe.transformer
  # Same policy as the other diffusers-family adapters: diffusers' own class is still checked
  # strictly, a vendored copy that exposes the identical two block stacks is accepted.
  _relaxed_assert(transformer, Flux2Transformer2DModel)
  if _flux2_uses_kv_cache(transformer):
    kwargs.setdefault("v2_contract", _flux2_kv_v2_contract(V2Contract()))
    kwargs.setdefault("required_cache_mode", "v2")

  return BlockAdapter(
    pipe=pipe,
    transformer=transformer,
    blocks=[
      transformer.transformer_blocks,
      transformer.single_transformer_blocks,
    ],
    forward_pattern=[
      ForwardPattern.Pattern_1,
      ForwardPattern.Pattern_3,
    ],
    check_forward_pattern=True,
    **kwargs,
  )
