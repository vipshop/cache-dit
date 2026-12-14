from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert


@BlockAdapterRegister.register("GlmImage")
def glm_image_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import GlmImageTransformer2DModel
  except ImportError:
    GlmImageTransformer2DModel = None  # requires diffusers>=0.37.dev

  from ...patch_functors import GlmImagePatchFunctor

  _relaxed_assert(pipe.transformer, GlmImageTransformer2DModel)
  # The reference/generation loop drives the caller-owned KV cache through `kv_caches[layer].mode`:
  # the `write` pass populates it (every block must run, but the pass still counts like in v1), and
  # the `read` pass consumes it, so entering `read` after a capture has to refresh the residual
  # buffers instead of reusing the ones written by the capture.
  kwargs.setdefault(
    "v2_contract",
    V2Contract(
      allowed_kv_modes=frozenset({None, "write", "read", "skip"}),
      force_compute_kv_modes=frozenset({"write"}),
      kv_mode_input="kv_caches",
      kv_mode_attribute="mode",
      refresh_on_mode_transition=True,
      refresh_kv_modes=frozenset({"read"}),
    ),
  )
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
    patch_functor=GlmImagePatchFunctor(),
    check_forward_pattern=True,
    has_separate_cfg=True,  # default, guidance_scale > 1
    **kwargs,
  )
