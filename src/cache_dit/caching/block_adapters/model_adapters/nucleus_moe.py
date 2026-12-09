from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ....patches import maybe_patch_nucleus_moe_grouped_mm_offsets
from ...forward_pattern import ForwardPattern
from .common import _default_call_float, _relaxed_assert


@BlockAdapterRegister.register("NucleusMoE")
def nucleus_moe_adapter(pipe, **kwargs) -> BlockAdapter:
  """BlockAdapter for NucleusMoE-Image (`NucleusMoEImagePipeline`).

  The denoising stack is `transformer.transformer_blocks`, a single-stream DiT block list whose
  blocks take `(hidden_states, encoder_hidden_states, temb, image_rotary_emb, attention_kwargs)`
  and return only `hidden_states` (Pattern_2). The transformer calls them with keyword arguments
  whose first two names match the cache wrapper, so the cached loop forwards the extra arguments
  (`temb`, the rotary embedding, the joint text+image mask) unchanged and no PatchFunctor is
  needed.

  Two model specifics matter here:

  * `has_separate_cfg` follows the pipeline default (`guidance_scale=4.0`), i.e. one
    `transformer.forward()` per CFG branch, so the cond / uncond passes need independent cache
    contexts sharing one step counter.
  * The block stack mixes dense and Mixture-of-Experts layers (`dense_moe_strategy`), but the
    block I/O contract is identical for both: a skipped block also skips its routing, so the
    cached residual stays valid.

  `NucleusMoEImageTransformer2DModel` already declares `_repeated_blocks`, so regional
  quantization and `compile_repeated_blocks()` discover the stack without help.

  A third model-specific gotcha only shows up with `torch.compile`: upstream's grouped-GEMM
  offsets lose their `dtype` inside a compiled graph, so `aten._grouped_mm` rejects them. Set
  `CACHE_DIT_NUCLEUS_MOE_GROUPED_MM_OFFSETS_FIX=1` to install cache-dit's int32-safe copy of
  `SwiGLUExperts._run_experts_grouped_mm` (see `cache_dit.patches`). The install happens here so
  that users who call `torch.compile()` themselves are covered as well; the CLI `--compile` path
  hooks the compile funnel instead.

  :param pipe: `NucleusMoEImagePipeline` instance.
  :param kwargs: Additional keyword arguments forwarded to the `BlockAdapter`.
  :returns: The BlockAdapter covering the `transformer_blocks` denoising stack.
  """
  from diffusers import NucleusMoEImageTransformer2DModel

  _relaxed_assert(pipe.transformer, NucleusMoEImageTransformer2DModel)

  maybe_patch_nucleus_moe_grouped_mm_offsets()

  guidance_scale = _default_call_float(pipe, "guidance_scale")
  has_separate_cfg = True if guidance_scale is None else guidance_scale > 1.0

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_2,
    check_forward_pattern=True,
    has_separate_cfg=has_separate_cfg,
    **kwargs,
  )
