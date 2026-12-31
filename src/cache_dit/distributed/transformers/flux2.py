from typing import Dict, List, Optional, Tuple

import torch
from diffusers import Flux2Transformer2DModel
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.transformers.transformer_flux2 import (
  Flux2Attention,
  Flux2KVAttnProcessor,
  Flux2KVParallelSelfAttnProcessor,
  Flux2SingleTransformerBlock,
  Flux2TransformerBlock,
)
from torch.distributed import DeviceMesh
from torch.distributed.tensor.parallel import (
  ColwiseParallel,
  ParallelStyle,
  RowwiseParallel,
)

from ...distributed.context_parallel import (
  _ContextParallelInput,
  _ContextParallelModelPlan,
  _ContextParallelOutput,
)
from .async_ulysses import AsyncUlyssesRegistry
from ...logger import init_logger
from ...platforms import current_platform
from ..config import ParallelismConfig
from ..tensor_parallel import parallelize_module
from ...utils import maybe_empty_cache
from ..utils import shard_div_attr
from .register import (
  ContextParallelismPlanner,
  ContextParallelismPlannerRegister,
  TensorParallelismPlanner,
  TensorParallelismPlannerRegister,
)

logger = init_logger(__name__)


@ContextParallelismPlannerRegister.register("Flux2Transformer2DModel")
class Flux2ContextParallelismPlanner(ContextParallelismPlanner):

  def _apply(
    self,
    transformer: Optional[torch.nn.Module | ModelMixin] = None,
    parallelism_config: Optional[ParallelismConfig] = None,
    **kwargs,
  ) -> _ContextParallelModelPlan:

    if parallelism_config.ulysses_async and transformer is not None:
      assert not _is_klein_kv(transformer), "Async Ulysses is not supported for Klein-KV now."
      applied = AsyncUlyssesRegistry.apply(transformer)
      # The patch above lands on the stock processors' class, which a fused subclass overrides.
      # Restore the stock processors rather than silently running a non-async path.
      from ...models.pipelines.flux2_klein.attention import (
        attention_patch_is_installed,
        uninstall_attention_patch,
      )
      if applied and attention_patch_is_installed(transformer):
        uninstall_attention_patch(transformer)
        logger.warning("FLUX.2 Klein: fusion disabled because async Ulysses patches the "
                       "class-level `__call__` of the stock processors. Restoring them also "
                       "drops the async overlap for this run; set `ulysses_async=False` to keep "
                       "the fused operators, or load the unoptimised pipeline to keep async "
                       "Ulysses.")
      elif not applied and attention_patch_is_installed(transformer):
        logger.warning("FLUX.2 Klein: `ulysses_async` was requested but no async Ulysses planner "
                       "matched this transformer; the fused operators stay installed.")

    if _is_klein_kv(transformer):
      raise ValueError(
        "FLUX.2-Klein-KV context parallelism is not supported: the KV attention processors "
        "(Flux2KVAttnProcessor / Flux2KVParallelSelfAttnProcessor) run extract/cached attention "
        "through _flux2_kv_causal_attention without the CP parallel config, so the Ulysses/Ring "
        "all-to-all is skipped and CP would silently produce wrong images. Use tensor parallelism "
        "(e.g. --parallel-config 'tp=N') or disable ulysses/ring for this model.")

    # Use custom CP plan in cache-dit for better control and flexibility.
    _cp_plan = {
      "": {
        "hidden_states":
        _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        "encoder_hidden_states":
        _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        "img_ids":
        _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        "txt_ids":
        _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
      },
      "proj_out": _ContextParallelOutput(gather_dim=1, expected_dims=3),
    }
    return _cp_plan


def _is_klein_kv(transformer: Flux2Transformer2DModel) -> bool:
  attn: Flux2Attention = transformer.transformer_blocks[0].attn
  return isinstance(attn.processor, Flux2KVAttnProcessor) or isinstance(
    attn.processor, Flux2KVParallelSelfAttnProcessor)


@TensorParallelismPlannerRegister.register("Flux2Transformer2DModel")
class Flux2TensorParallelismPlanner(TensorParallelismPlanner):

  def _apply(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    tp_mesh = self.mesh(parallelism_config=parallelism_config)
    transformer, layer_plans = self.parallelize_transformer(
      transformer=transformer,
      tp_mesh=tp_mesh,
    )

    return transformer, layer_plans

  @classmethod
  def rerangege_swiglu_weight(cls, weight: torch.Tensor, tp_size: int):
    from einops import rearrange
    weight = rearrange(weight, "r (g h d) -> r (h g d)", g=2, h=tp_size)
    return weight

  @classmethod
  def rearrange_feedforward_weight(cls, block: Flux2TransformerBlock, tp_size: int):

    block.ff.linear_in.weight.data = cls.rerangege_swiglu_weight(block.ff.linear_in.weight.data.T,
                                                                 tp_size).T
    block.ff_context.linear_in.weight.data = cls.rerangege_swiglu_weight(
      block.ff_context.linear_in.weight.data.T, tp_size).T

  @classmethod
  def rearrange_singleblock_weight(cls, block: Flux2SingleTransformerBlock, tp_size: int):
    from einops import rearrange
    attn = block.attn
    to_qkv_mlp_proj_weight = attn.to_qkv_mlp_proj.weight.data.T
    qkv, mlp = torch.split(
      to_qkv_mlp_proj_weight,
      [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor],
      dim=-1,
    )

    mlp = cls.rerangege_swiglu_weight(mlp, tp_size)

    def rerangege_qkv_weight(weight: torch.Tensor, tp_size: int):
      weight = rearrange(weight, "r (g h d) -> r (h g d)", g=3, h=tp_size)
      return weight

    qkv = rerangege_qkv_weight(qkv, tp_size)
    qkv = rearrange(qkv, "r (h d) -> r h d", h=tp_size)
    mlp = rearrange(mlp, "r (h d) -> r h d", h=tp_size)
    to_qkv_mlp_proj_weight = torch.cat([qkv, mlp], dim=-1)
    to_qkv_mlp_proj_weight = to_qkv_mlp_proj_weight.flatten(1)
    attn.to_qkv_mlp_proj.weight.data = to_qkv_mlp_proj_weight.T

    # rearrange out projection weight
    out_weight = attn.to_out.weight.data.T
    # FLUX.2-dev, FLUX.2-klein, divide by 4
    attn_out_dim = out_weight.shape[0] // 4
    attn_out_weight = out_weight[:attn_out_dim, ...]
    mlp_out_weight = out_weight[attn_out_dim:, ...]

    attn_out_weight = rearrange(attn_out_weight, "(g d) c -> g d c", g=tp_size)
    mlp_out_weight = rearrange(mlp_out_weight, "(g d) c -> g d c", g=tp_size)

    new_out_weight = torch.cat([attn_out_weight, mlp_out_weight], dim=1)
    new_out_weight = rearrange(new_out_weight, "g d c -> (g d) c")
    attn.to_out.weight.data = new_out_weight.T

  def parallelize_transformer(
    self,
    transformer: Flux2Transformer2DModel,
    tp_mesh: DeviceMesh,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    tp_size = tp_mesh.get_group().size()
    layer_plans = []

    for _, block in transformer.transformer_blocks.named_children():
      # moving to cuda speed up the rearrangement process significantly
      old_device = next(block.parameters()).device
      block.to(current_platform.device_type)
      self.rearrange_feedforward_weight(block, tp_size)
      block.to(old_device)
      shard_div_attr(block.attn, "heads", tp_size)
      layer_plan = {
        "attn.to_q": ColwiseParallel(),
        "attn.to_k": ColwiseParallel(),
        "attn.to_v": ColwiseParallel(),
        "attn.to_out.0": RowwiseParallel(),
        "attn.add_q_proj": ColwiseParallel(),
        "attn.add_k_proj": ColwiseParallel(),
        "attn.add_v_proj": ColwiseParallel(),
        "attn.to_add_out": RowwiseParallel(),
        "ff.linear_in": ColwiseParallel(),
        "ff.linear_out": RowwiseParallel(),
        "ff_context.linear_in": ColwiseParallel(),
        "ff_context.linear_out": RowwiseParallel(),
      }

      parallelize_module(
        module=block,
        device_mesh=tp_mesh,
        parallelize_plan=layer_plan,
      )
      layer_plans.append(layer_plan)
    maybe_empty_cache()

    for _, block in transformer.single_transformer_blocks.named_children():
      # moving to cuda speed up the rearrangement process significantly
      old_device = next(block.parameters()).device
      block.to(current_platform.device_type)
      self.rearrange_singleblock_weight(block, tp_size)
      block.to(old_device)
      shard_div_attr(block.attn, "heads", tp_size)
      shard_div_attr(block.attn, "inner_dim", tp_size)
      shard_div_attr(block.attn, "mlp_hidden_dim", tp_size)
      layer_plan = {
        "attn.to_qkv_mlp_proj": ColwiseParallel(),
        "attn.to_out": RowwiseParallel(),
      }

      parallelize_module(
        module=block,
        device_mesh=tp_mesh,
        parallelize_plan=layer_plan,
      )
      layer_plans.append(layer_plan)
    maybe_empty_cache()

    return transformer, layer_plans


# Cache-dit's second-pass FLUX.2-Klein transformer is a subclass of the diffusers class, so its
# name no longer starts with "Flux2Transformer2DModel" and the prefix registry above would miss
# it entirely (a missing planner raises instead of degrading, but the failure message points at
# the wrong thing). Both plans are inherited unchanged: the fusion only rebinds block forwards
# and attention processors, neither of which the plans enumerate.
@ContextParallelismPlannerRegister.register("_Flux2KleinTransformer2DModel")
class Flux2KleinContextParallelismPlanner(Flux2ContextParallelismPlanner):
  """Context-parallel plan for the fused FLUX.2-Klein transformer."""


@TensorParallelismPlannerRegister.register("_Flux2KleinTransformer2DModel")
class Flux2KleinTensorParallelismPlanner(Flux2TensorParallelismPlanner):
  """Tensor-parallel plan for the fused FLUX.2-Klein transformer."""
