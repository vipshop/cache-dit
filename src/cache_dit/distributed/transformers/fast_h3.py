"""FastH3 transformer distributed parallelism planners (CP + TP).

FastH3 keeps MiniMax-H3's packed-sequence layout, so the context-parallel plan is inherited
unchanged: the split still happens at the first block, `rope` output rows and `adaln_indices` are
split alongside it, and the two output heads gather back. The video sparse attention itself needs
the full sequence to rank tiles, so the attention processor rejects context parallelism with an
explicit error for now.

The tensor-parallel plan is the MiniMax-H3 one plus the FastH3 compression gate: `to_gate_compress`
is a plain `hidden -> heads * head_dim` projection whose output is reshaped per head, so it shards
column-wise exactly like `to_q`. Every rank then owns `heads / tp_size` gate rows, which is what the
processor's `unflatten(-1, (attn.heads, -1))` expects after `shard_div_attr` updated `heads`.
"""

import torch

from ..tp import ActivationLayout, LinearShardSpec, TPPlan
from ..tp.plans import SequenceLayout
from .minimax_h3 import (
  MiniMaxH3ContextParallelismPlanner,
  MiniMaxH3TensorParallelismPlanner,
)
from .register import (
  ContextParallelismPlannerRegister,
  TensorParallelismPlannerRegister,
)

__all__ = [
  "FastH3ContextParallelismPlanner",
  "FastH3TensorParallelismPlanner",
]


@ContextParallelismPlannerRegister.register("FastH3Transformer3DModel")
class FastH3ContextParallelismPlanner(MiniMaxH3ContextParallelismPlanner):
  r"""Context parallelism planner for `FastH3Transformer3DModel`.

  The plan is the MiniMax-H3 one: the packed sequence is sharded once at the first block, the
  per-row tensors (`rope` outputs, `adaln_indices`, `timestep_indices`) are split with it, and the
  two output heads gather the rows back. Only the attention path differs, and the FastH3 processor
  raises while video sparse attention is enabled because VSA has to rank tiles over the full
  sequence and the compression gate would have to ride the same all-to-all as Q/K/V.
  """

  def _apply(
    self,
    transformer: torch.nn.Module,
    parallelism_config,
    **kwargs,
  ) -> dict:
    # Video sparse attention is context-parallel safe: the FastH3 processor runs the Ulysses
    # all-to-all itself, carrying the compression gate along with Q/K/V, so every rank holds the
    # full packed sequence and ranks tiles identically. The MiniMax-H3 plan is reused unchanged.
    return super()._apply(transformer, parallelism_config, **kwargs)


@TensorParallelismPlannerRegister.register("FastH3Transformer3DModel")
class FastH3TensorParallelismPlanner(MiniMaxH3TensorParallelismPlanner):
  r"""Tensor parallelism planner for `FastH3Transformer3DModel`.

  Reuses the MiniMax-H3 TP weight plan (including packed SwiGLU sharding) with separate Q/K/V
  projections and adds column-wise sharding for ``attn.to_gate_compress`` when present.
  """

  _default_fuse_qkv: bool = False

  def build_tp_plan(
    self,
    transformer: torch.nn.Module,
    tp_size: int,
    *,
    sequence_layout: SequenceLayout = "replicated",
    fuse_qkv: bool | None = None,
  ) -> TPPlan:
    if getattr(transformer, "enable_vsa", False) and not getattr(transformer,
                                                                 "_vsa_state_resolved", False):
      transformer.refresh_vsa_gate_state()
    tp_plan = super().build_tp_plan(
      transformer,
      tp_size,
      sequence_layout=sequence_layout,
      fuse_qkv=fuse_qkv,
    )
    for i, block in enumerate(transformer.transformer_blocks):
      if getattr(block.attn, "to_gate_compress", None) is not None:
        gate_path = f"transformer_blocks.{i}.attn.to_gate_compress"
        tp_plan.weight_plan.linear_specs[gate_path] = LinearShardSpec(mode="colwise")
        tp_plan.activation_layouts[gate_path] = ActivationLayout(
          input_layout="replicate",
          output_layout="shard_last",
        )
    return tp_plan
