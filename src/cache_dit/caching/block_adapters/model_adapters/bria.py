from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ....logger import init_logger
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _default_call_float, _relaxed_assert

logger = init_logger(__name__)


# NOTE: The registry returns the first class-name prefix that matches, so "BriaFibo2" must be
# registered before "BriaFibo" ("BriaFibo2*" class names also start with "BriaFibo").
@BlockAdapterRegister.register("BriaFibo2")
def bria_fibo2_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import BriaFibo2Transformer2DModel
  except ImportError:
    BriaFibo2Transformer2DModel = None  # requires a diffusers build with Bria Fibo 2.0

  from ...patch_functors import BriaFibo2PatchFunctor

  _relaxed_assert(pipe.transformer, BriaFibo2Transformer2DModel)

  # Fibo 2.0 runs a real CFG pass (two transformer forwards per step) unless the caller lowers
  # `guidance_scale` to 1, which is what the distilled `Fibo-2.0-edit-turbo` checkpoint does. The
  # pipeline default is authoritative here; a turbo run must set `enable_separate_cfg=False` in the
  # cache config, otherwise cache-dit counts two forwards as one step and almost nothing is cached.
  guidance_scale = _default_call_float(pipe, "guidance_scale")
  has_separate_cfg = True if guidance_scale is None else guidance_scale > 1.0
  if not has_separate_cfg:
    logger.info(
      f"Bria Fibo 2.0 defaults to guidance_scale={guidance_scale}, i.e. a single transformer "
      "forward per step; separate CFG bookkeeping is disabled. Pass "
      "`enable_separate_cfg=True` in the cache config if the run enables guidance.")

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    # Fibo 2.0 has a single-stream `layers` stack; `noise_refiner` and `perceiver` run before it
    # and stay uncached. The functor distributes the per-injection-layer text bundles.
    blocks=pipe.transformer.layers,
    forward_pattern=ForwardPattern.Pattern_3,
    patch_functor=BriaFibo2PatchFunctor(),
    # Fibo 2.0 blocks take `x` instead of `hidden_states`.
    check_forward_pattern=False,
    # v2 keeps the stock loop, which already hands each layer its own slice of the text
    # bundles, so there is no second cached stream to rebuild.
    v2_contract=V2Contract(hidden_name="x", encoder_name=None),
    has_separate_cfg=has_separate_cfg,
    **kwargs,
  )


@BlockAdapterRegister.register("BriaFibo")
def bria_fibo_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import BriaFiboTransformer2DModel
  from ...patch_functors import BriaFiboPatchFunctor

  _relaxed_assert(pipe.transformer, BriaFiboTransformer2DModel)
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
    check_forward_pattern=False,  # single blocks are patched to Pattern_1 later
    patch_functor=BriaFiboPatchFunctor(),
    # The stock double/single loops rewrite the streams between block calls; the functor
    # absorbs those updates into each block, which v2 never does, so every pass must compute
    # every block (safe passthrough instead of a cached reconstruction).
    v2_contract=V2Contract(force_compute_all=True),
    **kwargs,
  )


@BlockAdapterRegister.register("Bria")
def bria_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import BriaTransformer2DModel
  except ImportError:
    BriaTransformer2DModel = None  # requires diffusers>=0.36.dev0

  _relaxed_assert(pipe.transformer, BriaTransformer2DModel)
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=[
      pipe.transformer.transformer_blocks,
      pipe.transformer.single_transformer_blocks,
    ],
    forward_pattern=[
      ForwardPattern.Pattern_0,
      ForwardPattern.Pattern_0,
    ],
    check_forward_pattern=True,
    **kwargs,
  )
