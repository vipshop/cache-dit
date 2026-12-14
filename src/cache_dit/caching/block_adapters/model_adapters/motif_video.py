import torch

from ..block_adapters import BlockAdapter
from ..block_registers import BlockAdapterRegister
from ....logger import init_logger
from ...forward_pattern import ForwardPattern
from ...v2.contracts import V2Contract
from .common import _relaxed_assert

logger = init_logger(__name__)


@BlockAdapterRegister.register("MotifVideo")
def motif_video_adapter(pipe, **kwargs) -> BlockAdapter:
  from diffusers import MotifVideoTransformer3DModel
  from ...patch_functors import MotifVideoPatchFunctor

  _relaxed_assert(pipe.transformer, MotifVideoTransformer3DModel)

  # The functor that v1 applies during assembly is what splits the sliced single-stream loops
  # into `_motif_single_encoder_blocks` / `_motif_single_decoder_blocks`; v2 keeps the stock
  # forward, which already walks those two slices of `single_transformer_blocks`, so it needs no
  # patch. Slice the same block objects into local `ModuleList`s here so the three stacks exist
  # before the functor runs, and keep them off the transformer: registering them would add
  # duplicate `state_dict` keys, while offload / quantization / `modules()` must keep seeing only
  # the two stock lists.
  single_blocks = pipe.transformer.single_transformer_blocks
  num_decoder = pipe.transformer.config.num_decoder_layers
  split = len(single_blocks) - num_decoder
  assert 0 <= split <= len(single_blocks), (
    f"num_decoder_layers {num_decoder} out of range for {len(single_blocks)} single blocks")
  encoder_blocks = torch.nn.ModuleList(list(single_blocks[:split]))
  decoder_blocks = torch.nn.ModuleList(list(single_blocks[split:]))
  blocks = [pipe.transformer.transformer_blocks]
  blocks_name = ["transformer_blocks"]
  forward_pattern = [ForwardPattern.Pattern_0]
  if len(encoder_blocks) > 0:
    blocks.append(encoder_blocks)
    blocks_name.append("_motif_single_encoder_blocks")
    forward_pattern.append(ForwardPattern.Pattern_0)
  if len(decoder_blocks) > 0:
    blocks.append(decoder_blocks)
    blocks_name.append("_motif_single_decoder_blocks")
    forward_pattern.append(ForwardPattern.Pattern_0)

  # Motif-Video guides via `AdaptiveProjectedGuidance`: `num_conditions == 2` runs the
  # conditional and unconditional passes as two sequential transformer calls (the batch
  # is never doubled), so the cond/uncond cache contexts must be tracked separately.
  guider = getattr(pipe, "guider", None)
  has_separate_cfg = bool(guider is not None and getattr(guider, "num_conditions", 1) > 1)
  if guider is not None and (float(getattr(guider, "start", 0.0) or 0.0),
                             float(getattr(guider, "stop", 1.0) or 1.0)) != (0.0, 1.0):
    # `num_conditions` is a dynamic property: a split [start, stop) window would flip the
    # parity of the two-pass bookkeeping mid-run and silently misalign the cache contexts.
    logger.warning("MotifVideo guider start/stop != (0.0, 1.0): num_conditions varies per "
                   "step, separate-CFG cache bookkeeping may be misaligned.")

  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=blocks,
    blocks_name=blocks_name,
    forward_pattern=forward_pattern,
    check_forward_pattern=True,
    # The return annotation of MotifVideoSingleTransformerBlock is `torch.Tensor`
    # while it actually returns a (hidden_states, encoder_hidden_states) tuple.
    check_num_outputs=False,
    has_separate_cfg=has_separate_cfg,
    patch_functor=MotifVideoPatchFunctor(),
    # The model ships its own CP planner, which v2 does not implement.
    v2_contract=V2Contract(reject_parallel=True),
    **kwargs,
  )
