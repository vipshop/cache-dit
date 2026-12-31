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
from einops import rearrange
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
from ..weight_layout import check_weight_layout_available, record_weight_layout
from .register import (
  ContextParallelismPlanner,
  ContextParallelismPlannerRegister,
  TensorParallelismPlanner,
  TensorParallelismPlannerRegister,
)

logger = init_logger(__name__)

_SWIGLU_LAYOUT = "flux2_swiglu"
_SINGLE_BLOCK_LAYOUT = "flux2_single_block"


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

    # Use custom CP plan in cache-dit for better control and flexibility.
    if not _is_klein_kv(transformer):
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
    else:
      num_double_blocks = len(transformer.transformer_blocks)
      num_single_blocks = len(transformer.single_transformer_blocks)
      # NOTE: The result still not good in Klein-KV case, but we don't have better choice for now.
      # We will keep improving it in the future. User should use tensor parallelism to get accurate
      # results in Klein-KV case. We need to totally rewrite the Klein-KV implementation to support
      # better context parallelism, which is on the roadmap but not in the near term.
      _cp_plan = {
        "pos_embed": {
          "ids": _ContextParallelInput(split_dim=0, expected_dims=2, split_output=False)
        },
        "transformer_blocks.0": {
          "hidden_states":
          _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
          "encoder_hidden_states":
          _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        },
        "transformer_blocks.*": {
          # Will auto skip splitting in cached mode (the dim of temb_mod_img is 2)
          "temb_mod_img": _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        },
        f"transformer_blocks.{num_double_blocks - 1}": (
          _ContextParallelOutput(gather_dim=1, expected_dims=3),  # Gather encoder hidden states
          _ContextParallelOutput(gather_dim=1, expected_dims=3),  # Gather hidden states
        ),
        "single_transformer_blocks.0": {
          "hidden_states": _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        },
        "single_transformer_blocks.*": {
          # Will auto skip splitting in cached mode (the dim of temb_mod is 2)
          "temb_mod": _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        },
        f"single_transformer_blocks.{num_single_blocks - 1}":
        _ContextParallelOutput(gather_dim=1, expected_dims=3),
        "norm_out": {
          "x": _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False)
        },
        "proj_out":
        _ContextParallelOutput(gather_dim=1, expected_dims=3),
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
    weight = rearrange(weight, "r (g h d) -> r (h g d)", g=2, h=tp_size)
    return weight

  @classmethod
  def rearrange_feedforward_weight(cls, block: Flux2TransformerBlock, tp_size: int):
    linears = (block.ff.linear_in, block.ff_context.linear_in)
    for linear in linears:
      check_weight_layout_available(linear, _SWIGLU_LAYOUT)

    block.ff.linear_in.weight.data = cls.rerangege_swiglu_weight(block.ff.linear_in.weight.data.T,
                                                                 tp_size).T
    block.ff_context.linear_in.weight.data = cls.rerangege_swiglu_weight(
      block.ff_context.linear_in.weight.data.T, tp_size).T
    for linear in linears:
      cls._record_swiglu_restore(linear, tp_size)

  @staticmethod
  def _record_swiglu_restore(linear: torch.nn.Linear, tp_size: int) -> None:

    def _restore(linear=linear, tp_size=tp_size) -> None:
      restored = rearrange(linear.weight.data.T, "r (h g d) -> r (g h d)", g=2, h=tp_size)
      linear.weight.data.copy_(restored.T)

    record_weight_layout(linear, _SWIGLU_LAYOUT, _restore)

  @classmethod
  def rearrange_singleblock_weight(cls, block: Flux2SingleTransformerBlock, tp_size: int):
    attn = block.attn
    check_weight_layout_available(attn.to_qkv_mlp_proj, _SINGLE_BLOCK_LAYOUT)
    check_weight_layout_available(attn.to_out, _SINGLE_BLOCK_LAYOUT)
    inner_dim = attn.inner_dim
    mlp_dim = attn.mlp_hidden_dim * attn.mlp_mult_factor
    qkv_mlp_in_dim = attn.to_qkv_mlp_proj.weight.shape[1]
    to_qkv_mlp_proj_weight = attn.to_qkv_mlp_proj.weight.data.T
    qkv, mlp = torch.split(
      to_qkv_mlp_proj_weight,
      [3 * inner_dim, mlp_dim],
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

    def _restore_qkv_mlp(
      linear=attn.to_qkv_mlp_proj,
      tp_size=tp_size,
      inner_dim=inner_dim,
      mlp_dim=mlp_dim,
      in_dim=qkv_mlp_in_dim,
    ) -> None:
      local = linear.weight.data.T.reshape(in_dim, tp_size, -1)
      qkv_local = local[:, :, :(3 * inner_dim) // tp_size]
      mlp_local = local[:, :, (3 * inner_dim) // tp_size:]
      qkv_local = qkv_local.reshape(in_dim, tp_size, 3, inner_dim // tp_size).permute(0, 2, 1, 3)
      qkv_local = qkv_local.reshape(in_dim, 3 * inner_dim)
      mlp_local = mlp_local.reshape(in_dim, tp_size, 2,
                                    (mlp_dim // 2) // tp_size).permute(0, 2, 1, 3)
      mlp_local = mlp_local.reshape(in_dim, mlp_dim)
      linear.weight.data.copy_(torch.cat([qkv_local, mlp_local], dim=1).T)

    record_weight_layout(attn.to_qkv_mlp_proj, _SINGLE_BLOCK_LAYOUT, _restore_qkv_mlp)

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

    def _restore_to_out(
      linear=attn.to_out,
      tp_size=tp_size,
      attn_out_dim=attn_out_dim,
      out_dim=out_weight.shape[1],
    ) -> None:
      chunks = linear.weight.data.T.reshape(tp_size, -1, out_dim)
      attn_rows = attn_out_dim // tp_size
      attn_parts = [chunks[index, :attn_rows] for index in range(tp_size)]
      mlp_parts = [chunks[index, attn_rows:] for index in range(tp_size)]
      restored = torch.cat(
        [torch.cat(attn_parts, dim=0), torch.cat(mlp_parts, dim=0)],
        dim=0,
      )
      linear.weight.data.copy_(restored.T)

    record_weight_layout(attn.to_out, _SINGLE_BLOCK_LAYOUT, _restore_to_out)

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
