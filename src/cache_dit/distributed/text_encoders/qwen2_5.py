import torch
from typing import Dict, List, Tuple, Union
from transformers import (Qwen2_5OmniThinkerForConditionalGeneration,
                          Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLTextModel)
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniDecoderLayer
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLDecoderLayer

from torch.distributed import DeviceMesh

from torch.distributed.tensor.parallel import (
  ParallelStyle,
  ColwiseParallel,
  RowwiseParallel,
)

from ...logger import init_logger
from ...utils import maybe_empty_cache
from ..config import ParallelismConfig
from ..tensor_parallel import parallelize_module

from .register import (
  TextEncoderTensorParallelismPlanner,
  TextEncoderTensorParallelismPlannerRegister,
)

logger = init_logger(__name__)


def _qwen_decoder_layer_plan() -> Dict[str, ParallelStyle]:
  """The per-decoder-layer TP plan shared by the Qwen2.5 VL and Omni thinker text towers.

  Both towers use the same decoder layout (`self_attn` with a q/k/v/o projection set and an SwiGLU
  `mlp`), so the column/row parallel pairs are identical. Attention heads must be divisible by the
  TP size; the block forwards reshape with an inferred local head count, so no extra attribute
  sharding is needed.

  :returns: The parallelize plan applied to every decoder layer.
  """
  return {
    "self_attn.q_proj": ColwiseParallel(),
    "self_attn.k_proj": ColwiseParallel(),
    "self_attn.v_proj": ColwiseParallel(),
    "self_attn.o_proj": RowwiseParallel(),
    "mlp.gate_proj": ColwiseParallel(),
    "mlp.up_proj": ColwiseParallel(),
    "mlp.down_proj": RowwiseParallel(),
  }


# Text Encoder for Qwen-Image, HunyuanImage-2.1, HunyuanVideo-1.5, Kandinsky-5 series models.
@TextEncoderTensorParallelismPlannerRegister.register("Qwen2_5_VLTextModel")
@TextEncoderTensorParallelismPlannerRegister.register("Qwen2_5_VLForConditionalGeneration")
class Qwen2_5_VLTensorParallelismPlanner(TextEncoderTensorParallelismPlanner):

  def _apply(
    self,
    text_encoder: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    assert isinstance(
      text_encoder,
      (Qwen2_5_VLForConditionalGeneration,
       Qwen2_5_VLTextModel)), ("Qwen2_5_VLTensorParallelismPlanner can only be applied to "
                               "Qwen2_5_VLForConditionalGeneration or Qwen2_5_VLTextModel")
    tp_mesh = self.mesh(parallelism_config=parallelism_config)
    text_encoder, layer_plans = self.parallelize_text_encoder(
      text_encoder=text_encoder,
      tp_mesh=tp_mesh,
    )

    return text_encoder, layer_plans

  def parallelize_text_encoder(
    self,
    text_encoder: Union[Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLTextModel],
    tp_mesh: DeviceMesh,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:

    if isinstance(text_encoder, Qwen2_5_VLForConditionalGeneration):
      model = text_encoder.model.language_model
    else:
      model = text_encoder

    layer_plans = []
    for _, block in model.layers.named_children():
      assert isinstance(block, Qwen2_5_VLDecoderLayer)
      layer_plan = _qwen_decoder_layer_plan()

      parallelize_module(
        module=block,
        device_mesh=tp_mesh,
        parallelize_plan=layer_plan,
      )
      layer_plans.append(layer_plan)

    if isinstance(text_encoder, Qwen2_5_VLForConditionalGeneration):
      text_encoder.model.language_model = model
    else:
      text_encoder = model

    maybe_empty_cache()

    return text_encoder, layer_plans


# Text Encoder for Kandinsky-S2V: the Qwen2.5-Omni thinker text tower shares the Qwen2.5-VL decoder
# layout (`model.language_model.layers`), so the per-layer plan is reused; the vision and audio
# towers stay replicated. Registered under the exact class-name prefix so the `Qwen2_5_VL*`
# planners keep matching their own families.
@TextEncoderTensorParallelismPlannerRegister.register("Qwen2_5OmniThinkerForConditionalGeneration")
class Qwen2_5OmniTensorParallelismPlanner(Qwen2_5_VLTensorParallelismPlanner):

  def _apply(
    self,
    text_encoder: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    assert isinstance(text_encoder, Qwen2_5OmniThinkerForConditionalGeneration), (
      "Qwen2_5OmniTensorParallelismPlanner can only be applied to "
      "Qwen2_5OmniThinkerForConditionalGeneration")
    tp_mesh = self.mesh(parallelism_config=parallelism_config)
    text_encoder, layer_plans = self.parallelize_text_encoder(
      text_encoder=text_encoder,
      tp_mesh=tp_mesh,
    )

    return text_encoder, layer_plans

  def parallelize_text_encoder(
    self,
    text_encoder: Qwen2_5OmniThinkerForConditionalGeneration,
    tp_mesh: DeviceMesh,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:

    model = text_encoder.model.language_model
    layer_plans = []
    for _, block in model.layers.named_children():
      assert isinstance(block, Qwen2_5OmniDecoderLayer)
      layer_plan = _qwen_decoder_layer_plan()

      parallelize_module(
        module=block,
        device_mesh=tp_mesh,
        parallelize_plan=layer_plan,
      )
      layer_plans.append(layer_plan)

    text_encoder.model.language_model = model

    maybe_empty_cache()

    return text_encoder, layer_plans
