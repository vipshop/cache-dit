"""MiniMax-H3 transformer distributed parallelism planners (CP + TP).

MiniMax-H3 denoises **one packed sequence** through a single stack of blocks: text rows, keyframe
conditioning rows, audio rows and video rows all live in the same 1-D sequence, and a block reads
per-row `adaln_indices` to pick its modulation from a `(timestep, modality)` table. There is no
cross-attention, no attention mask and no classifier-free guidance, so every step is one forward
pass.

The two planners follow that shape:

* CP shards the packed sequence once, at the first block, and carries the per-row tensors that the
  block stack, the output norm and the rotary embedding read.
* TP shards the attention and FFN projections of every block, keeps the token refiner and the
  per-modality input / output projections replicated, and shards the AdaLN tables while
  all-gathering their output.
"""

from typing import Dict, List, Tuple

import torch
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import (
  ColwiseParallel,
  ParallelStyle,
  RowwiseParallel,
)

from ...logger import init_logger
from ..config import ParallelismConfig, native_tp_enabled
from ..linear_sharding import (
  local_parameter,
  local_shard,
  shard_linear_weights,
  validate_local_weight_shards,
)
from ..context_parallel import (
  _ContextParallelInput,
  _ContextParallelOutput,
)
from ..utils import shard_div_attr
from ..tensor_parallel import (
  ActivationLayout,
  AttrShardSpec,
  FusedProjectionSpec,
  LinearShardSpec,
  SequenceGatherSpec,
  SequenceSplitSpec,
  TPPlan,
  TPWeightPlan,
  apply_tensor_parallel_plan,
)
from ..tensor_parallel.plans import SequenceLayout, TensorLayout
from ..tensor_parallel.sharding import mesh_target_device
from .register import (
  ContextParallelismPlanner,
  ContextParallelismPlannerRegister,
  TensorParallelismPlanner,
  TensorParallelismPlannerRegister,
)

logger = init_logger(__name__)


@ContextParallelismPlannerRegister.register("MiniMaxH3Transformer3DModel")
class MiniMaxH3ContextParallelismPlanner(ContextParallelismPlanner):
  r"""Context parallelism planner for `MiniMaxH3Transformer3DModel`.

  **The split happens at the first block, not at the root forward.** `forward` scatters the three
  input streams into the packed buffer with `index_copy` over *global* row indices
  (`video_indices`, `audio_indices`, `text_indices`), so its inputs cannot be sharded: a sliced
  `hidden_states` would be scattered with indices that address the full sequence. Everything the
  block stack then reads per row is sharded alongside the packed buffer instead:

  * `rope` returns one `(cos, sin)` row of angles per row of the sequence, so both outputs are
    split (`split_output=True`);
  * `transformer_blocks.0` splits `hidden_states` once, after the buffer is built;
  * every block splits its own copy of `adaln_indices`, since each one reads it from `forward`'s
    unsharded tensor;
  * `norm_out` splits `timestep_indices` for the same reason;
  * both output heads gather their rows back before `forward` selects the video / audio rows with
    global indices again.

  **The plan order matters.** The cached path replays the first split hook of the first block to
  re-derive the residual of a skipped step, so `transformer_blocks.0` has to register
  `hidden_states` before `transformer_blocks.*` registers `adaln_indices` on the same block.
  Otherwise the replayed hook would slice a 3-D hidden state with a 1-D plan, silently leave the
  hidden state unsharded, and change what the cache compares. Keep the key order below.

  `position_ids`, `token_tags` and `timestep_indices` must **not** be split: `forward` validates
  their shapes against the full sequence and uses them for the global scatter.

  The packed sequence is `video_rows + audio_rows + text_rows`, and the text length follows the
  prompt, so it rarely divides by the CP size — prefer `ulysses_anything=true` in
  `--parallel-config` unless the length is known to divide.
  """

  def _apply(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> dict:
    if getattr(parallelism_config, "ulysses_async", False):
      raise ValueError("Async Ulysses (`ulysses_async=true` in `--parallel-config`) is not "
                       "supported for MiniMaxH3Transformer3DModel: the async registry has no patch "
                       "for its attention processor. Drop the flag or use another model.")

    ulysses_size = parallelism_config.ulysses_size or 1
    ring_size = parallelism_config.ring_size or 1
    tp_size = parallelism_config.tp_size or 1
    heads = transformer.config.num_attention_heads

    # CP runs before TP, and Ulysses shards the heads of the *local* attention, so the constraint
    # is on the post-TP head count: 56 heads give 28 (tp2) or 14 (tp4). Both divide by cp2; only the
    # tp2 count divides by cp4 as well.
    if ulysses_size > 1 and not parallelism_config.ulysses_anything:
      local_heads = heads // tp_size
      if local_heads % ulysses_size != 0:
        raise ValueError(
          f"MiniMaxH3Transformer3DModel has {heads} attention heads, i.e. {local_heads} per rank "
          f"after tp_size={tp_size}, which is not divisible by ulysses_size={ulysses_size}. "
          "Ulysses shards heads, so pick a combination that divides, e.g. tp2+cp2 (28 heads) or "
          "tp4+cp2 (14 heads), or enable `ulysses_anything=true` in `--parallel-config`.")

    if (ulysses_size > 1 or ring_size > 1) and not parallelism_config.ulysses_anything:
      logger.warning(
        "MiniMaxH3Transformer3DModel packs text + audio + video rows into one sequence whose length "
        "follows the prompt, so it rarely divides by the context-parallel size; pass "
        "`ulysses_anything=true` in `--parallel-config` unless that length is known to divide.")

    return {
      # `rope` computes one row of angles per row of the packed sequence.
      "rope": {
        0: _ContextParallelInput(split_dim=0, expected_dims=2, split_output=True),
        1: _ContextParallelInput(split_dim=0, expected_dims=2, split_output=True),
      },
      # Must stay first on block 0: the cached path replays this hook.
      "transformer_blocks.0": {
        "hidden_states": _ContextParallelInput(split_dim=1, expected_dims=3),
      },
      "transformer_blocks.*": {
        "adaln_indices": _ContextParallelInput(split_dim=0, expected_dims=1),
      },
      "norm_out": {
        "timestep_indices": _ContextParallelInput(split_dim=0, expected_dims=1),
      },
      "proj_out": _ContextParallelOutput(gather_dim=1, expected_dims=3),
      "audio_proj_out": _ContextParallelOutput(gather_dim=1, expected_dims=3),
    }


@TensorParallelismPlannerRegister.register(
  "MiniMaxH3Transformer3DModel",
  local_weight_shards=True,
  supports_tp_sp=True,
)
class MiniMaxH3TensorParallelismPlanner(TensorParallelismPlanner):
  r"""Tensor parallelism planner for `MiniMaxH3Transformer3DModel`.

  Only the block stack and `norm_out.linear` are sharded using plain local tensors (no DTensor).
  `token_refiner`, `proj_in`, `audio_proj_in`, `context_embedder`, `proj_out`, `audio_proj_out`
  and `time_embedder` stay replicated.
  """

  _default_fuse_qkv: bool = True
  _sp_gather_targets: tuple[str, ...] = ("proj_out", "audio_proj_out")

  def _apply(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    *,
    local_shard_mesh: DeviceMesh | None = None,
    **kwargs,
  ) -> Tuple[torch.nn.Module, TPPlan | List[Dict[str, ParallelStyle]]]:
    if not native_tp_enabled(parallelism_config):
      tp_mesh = self.mesh(parallelism_config) if local_shard_mesh is None else local_shard_mesh
      return self._legacy_parallelize_transformer(
        transformer,
        tp_mesh,
        local_weight_shards=local_shard_mesh is not None,
      )
    tp_mesh = self.mesh(parallelism_config) if local_shard_mesh is None else local_shard_mesh
    return self.parallelize_transformer(
      transformer,
      tp_mesh,
      sequence_layout=parallelism_config.sequence_layout,
    )

  def _legacy_parallelize_transformer(
    self,
    transformer: torch.nn.Module,
    tp_mesh: DeviceMesh,
    *,
    local_weight_shards: bool = False,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    """Legacy PyTorch DTensor planner used when neither native opt-in key is set."""
    from torch.distributed.tensor.parallel import parallelize_module

    tp_size = tp_mesh.size()
    blocks = transformer.transformer_blocks
    layer_plan = self._legacy_block_plan()
    norm_out_plan = {"linear": ColwiseParallel(output_layouts=Replicate())}

    for block in blocks:
      if not local_weight_shards:
        self._check_attention(block)
        self.rearrange_ffn_weight(block, tp_size)
        shard_div_attr(block.attn, "heads", tp_size)
        parallelize_module(module=block, device_mesh=tp_mesh, parallelize_plan=layer_plan)
        continue

      shard_div_attr(block.attn, "heads", tp_size)
      for path, style in layer_plan.items():
        linear = block.get_submodule(path)
        if path == "ff.net.0.proj":
          self._legacy_shard_swiglu(linear, tp_mesh)
        elif self._legacy_initialize_locally(path):
          shard_linear_weights(linear, tp_mesh, style)
        parallelize_module(linear, tp_mesh, style)

    if local_weight_shards:
      shard_linear_weights(transformer.norm_out.linear, tp_mesh, norm_out_plan["linear"])
    parallelize_module(module=transformer.norm_out,
                       device_mesh=tp_mesh,
                       parallelize_plan=norm_out_plan)

    if not local_weight_shards:
      heads = transformer.config.num_attention_heads
      head_dim = transformer.config.attention_head_dim
      local_q_rows = blocks[0].attn.to_q.weight.to_local().shape[0]
      if local_q_rows != (heads // tp_size) * head_dim:
        raise ValueError(f"Sharded Q projection has {local_q_rows} rows per rank, expected "
                         f"{heads // tp_size} heads x {head_dim} channels.")
    return transformer, [layer_plan] * len(blocks) + [norm_out_plan]

  @staticmethod
  def _legacy_block_plan() -> Dict[str, ParallelStyle]:
    return {
      "attn.to_q": ColwiseParallel(),
      "attn.to_k": ColwiseParallel(),
      "attn.to_v": ColwiseParallel(),
      "attn.to_out.0": RowwiseParallel(),
      "ff.net.0.proj": ColwiseParallel(),
      "ff.net.2": RowwiseParallel(),
      "adaln_proj.linear": ColwiseParallel(output_layouts=Replicate()),
    }

  @staticmethod
  def _legacy_initialize_locally(path: str) -> bool:
    return path != "ff.net.2"

  def rearrange_ffn_weight(self, block: torch.nn.Module, tp_size: int) -> None:
    """Interleave the fused SwiGLU projection into one (up, gate) pair per TP chunk."""
    proj = block.ff.net[0].proj
    if getattr(proj, "_cache_dit_swiglu_rearranged", False):
      raise RuntimeError("The fused SwiGLU projection of this block was already rearranged for "
                         "tensor parallelism.")
    self._check_swiglu(proj, tp_size)
    proj._cache_dit_swiglu_rearranged = True
    for param in proj.parameters(recurse=False):
      up, gate = param.data.chunk(2, dim=0)
      shards = []
      for up_shard, gate_shard in zip(up.chunk(tp_size, dim=0), gate.chunk(tp_size, dim=0)):
        shards.extend((up_shard, gate_shard))
      param.data = torch.cat(shards, dim=0)

  @staticmethod
  def _legacy_shard_swiglu(proj: torch.nn.Linear, tp_mesh: DeviceMesh) -> None:
    proj._cache_dit_swiglu_rearranged = True
    for name, param in proj.named_parameters(recurse=False):
      up, gate = param.detach().chunk(2, dim=0)
      up = local_shard(up, tp_mesh, dim=0)
      gate = local_shard(gate, tp_mesh, dim=0)
      rows = up.size(0)
      local = torch.empty((2 * rows, *up.shape[1:]), dtype=param.dtype, device=param.device)
      local[:rows].copy_(up)
      local[rows:].copy_(gate)
      proj.register_parameter(name, local_parameter(param, local, tp_mesh, Shard(0)))

  @classmethod
  def _sp_boundary_plan(cls) -> dict[str, dict[str, SequenceSplitSpec] | SequenceGatherSpec]:
    plan: dict[str, dict[str, SequenceSplitSpec] | SequenceGatherSpec] = {
      "transformer_blocks.0": {
        "hidden_states": SequenceSplitSpec(split_dim=1, expected_dims=3, is_primary=True),
      },
      "transformer_blocks.*": {
        "adaln_indices": SequenceSplitSpec(split_dim=0, expected_dims=1, is_primary=False),
      },
      "norm_out": {
        "timestep_indices": SequenceSplitSpec(split_dim=0, expected_dims=1, is_primary=False),
      },
    }
    for target in cls._sp_gather_targets:
      plan[target] = SequenceGatherSpec(gather_dim=1, expected_dims=3)
    return plan

  def _preflight_local_weight_shards(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
  ) -> DeviceMesh:
    tp_mesh = self.mesh(parallelism_config)
    replica_mesh = parallelism_config._flat_mesh if parallelism_config.hybrid_enabled() else tp_mesh
    tp_size = tp_mesh.size()
    paths = (
      "attn.to_q",
      "attn.to_k",
      "attn.to_v",
      "attn.to_out.0",
      "ff.net.0.proj",
      "ff.net.2",
      "adaln_proj.linear",
    )

    def projections():
      head_dim = transformer.config.attention_head_dim
      for i, block in enumerate(transformer.transformer_blocks):
        self._check_attention(block)
        self._check_swiglu(block.ff.net[0].proj, tp_size)
        heads = block.attn.heads
        if heads % tp_size != 0:
          raise ValueError(
            f"transformer_blocks.{i}.attn.heads must be divisible by tp_size={tp_size}.")
        rows = block.attn.to_q.weight.shape[0]
        if rows != heads * head_dim:
          raise ValueError(f"transformer_blocks.{i}.attn.to_q has {rows} rows, "
                           f"expected {heads * head_dim}.")
        for path in paths:
          yield f"transformer_blocks.{i}.{path}", self._legacy_initialize_locally(path)
      yield "norm_out.linear", True

    validate_local_weight_shards(transformer, projections(), replica_mesh)
    return tp_mesh

  @staticmethod
  def _check_attention(block: torch.nn.Module) -> None:
    if getattr(block.attn, "fused_projections", False):
      raise ValueError(
        "MiniMaxH3Transformer3DModel has `attn.fused_projections` set (by "
        "`fuse_qkv_projections()`), which this plan does not shard: the block runs one `to_qkv` "
        "projection and would reshape Q/K/V with the already-sharded `heads`. Keep the "
        "projections separate.")

  @staticmethod
  def _check_swiglu(proj: torch.nn.Linear, tp_size: int) -> None:
    if getattr(proj, "_cache_dit_swiglu_rearranged", False):
      raise RuntimeError("The fused SwiGLU projection of this block was already rearranged for "
                         "tensor parallelism.")
    if proj.weight.shape[0] % (2 * tp_size) != 0:
      raise ValueError(
        f"Cannot split the fused SwiGLU projection of shape {tuple(proj.weight.shape)} "
        f"into {tp_size} equal (up, gate) chunks.")

  def build_tp_plan(
    self,
    transformer: torch.nn.Module,
    tp_size: int,
    *,
    sequence_layout: SequenceLayout = "replicated",
    fuse_qkv: bool | None = None,
  ) -> TPPlan:
    """Build the single-source weight + activation layout ``TPPlan``."""

    is_sp = sequence_layout == "token_sharded"
    use_fuse_qkv = (self._default_fuse_qkv and is_sp) if fuse_qkv is None else fuse_qkv
    weight_plan = TPWeightPlan()
    activation_layouts: Dict[str, ActivationLayout] = {}
    col_in: TensorLayout = "shard_seq" if is_sp else "replicate"
    row_out: TensorLayout = "shard_seq" if is_sp else "replicate"

    for i, block in enumerate(transformer.transformer_blocks):
      self._check_attention(block)
      self._check_swiglu(block.ff.net[0].proj, tp_size)
      prefix = f"transformer_blocks.{i}"
      weight_plan.attr_shards.append(AttrShardSpec(f"{prefix}.attn", "heads", tp_size))
      if use_fuse_qkv:
        qkv_path = f"{prefix}.attn.to_qkv"
        weight_plan.fused_projections.append(
          FusedProjectionSpec(
            target_path=qkv_path,
            source_paths=(f"{prefix}.attn.to_q", f"{prefix}.attn.to_k", f"{prefix}.attn.to_v"),
            shard_spec=LinearShardSpec(mode="colwise"),
            flag_attr="fused_projections",
          ))
        activation_layouts[qkv_path] = ActivationLayout(
          input_layout=col_in,
          output_layout="shard_last",
        )
      else:
        for proj in ("to_q", "to_k", "to_v"):
          path = f"{prefix}.attn.{proj}"
          weight_plan.linear_specs[path] = LinearShardSpec(mode="colwise")
          activation_layouts[path] = ActivationLayout(
            input_layout=col_in,
            output_layout="shard_last",
          )
      out_path = f"{prefix}.attn.to_out.0"
      weight_plan.linear_specs[out_path] = LinearShardSpec(mode="rowwise")
      activation_layouts[out_path] = ActivationLayout(
        input_layout="shard_last",
        output_layout=row_out,
      )
      ff_up_path = f"{prefix}.ff.net.0.proj"
      weight_plan.linear_specs[ff_up_path] = LinearShardSpec(mode="colwise", packed_blocks=(1, 1))
      activation_layouts[ff_up_path] = ActivationLayout(
        input_layout=col_in,
        output_layout="shard_last",
      )
      ff_down_path = f"{prefix}.ff.net.2"
      weight_plan.linear_specs[ff_down_path] = LinearShardSpec(mode="rowwise")
      activation_layouts[ff_down_path] = ActivationLayout(
        input_layout="shard_last",
        output_layout=row_out,
      )
      adaln_path = f"{prefix}.adaln_proj.linear"
      weight_plan.linear_specs[adaln_path] = LinearShardSpec(mode="colwise")
      activation_layouts[adaln_path] = ActivationLayout(
        input_layout="replicate",
        output_layout="replicate",
      )

    weight_plan.linear_specs["norm_out.linear"] = LinearShardSpec(mode="colwise")
    activation_layouts["norm_out.linear"] = ActivationLayout(
      input_layout="replicate",
      output_layout="replicate",
    )
    return TPPlan(
      weight_plan=weight_plan,
      sequence_layout=sequence_layout,
      activation_layouts=activation_layouts,
      sp_boundary_plan=self._sp_boundary_plan() if is_sp else None,
    )

  def _build_sp_runtime_plan(
    self,
    transformer: torch.nn.Module,
    recorded_plan: TPPlan,
  ) -> TPPlan:
    layouts = dict(recorded_plan.activation_layouts)
    for i in range(len(transformer.transformer_blocks)):
      prefix = f"transformer_blocks.{i}"
      for path in (
          f"{prefix}.attn.to_qkv",
          f"{prefix}.attn.to_q",
          f"{prefix}.attn.to_k",
          f"{prefix}.attn.to_v",
          f"{prefix}.ff.net.0.proj",
      ):
        if path in layouts:
          layouts[path] = ActivationLayout("shard_seq", "shard_last")
      for path in (f"{prefix}.attn.to_out.0", f"{prefix}.ff.net.2"):
        if path in layouts:
          layouts[path] = ActivationLayout("shard_last", "shard_seq")
    return TPPlan(
      weight_plan=recorded_plan.weight_plan,
      sequence_layout="token_sharded",
      activation_layouts=layouts,
      exceptions=set(recorded_plan.exceptions),
      sp_boundary_plan=self._sp_boundary_plan(),
    )

  def parallelize_transformer(
    self,
    transformer: torch.nn.Module,
    tp_mesh: DeviceMesh,
    *,
    sequence_layout: SequenceLayout = "replicated",
    fuse_qkv: bool | None = None,
  ) -> Tuple[torch.nn.Module, TPPlan]:
    """Shard the block stack and output modulation using pure local tensors.

    :param transformer: MiniMax-H3 transformer.
    :param tp_mesh: TP device mesh.
    :param sequence_layout: Either ``replicated`` or ``token_sharded``.
    :param fuse_qkv: Whether to fuse ``to_q``/``to_k``/``to_v`` into ``to_qkv``.
    :returns: The sharded transformer and the applied ``TPPlan``.
    """
    tp_size = tp_mesh.size()
    tp_plan = self.build_tp_plan(
      transformer,
      tp_size,
      sequence_layout=sequence_layout,
      fuse_qkv=fuse_qkv,
    )
    apply_tensor_parallel_plan(
      transformer,
      tp_plan,
      tp_mesh.get_group(),
      device=mesh_target_device(tp_mesh),
    )

    heads = transformer.config.num_attention_heads
    head_dim = transformer.config.attention_head_dim
    expected_q_rows = (heads // tp_size) * head_dim
    attn0 = transformer.transformer_blocks[0].attn
    fused = bool(tp_plan.weight_plan.fused_projections)
    proj = attn0.to_qkv if fused else attn0.to_q
    expected_rows = (3 if fused else 1) * expected_q_rows
    if proj.local_out_features != expected_rows:
      raise ValueError(f"Sharded {'fused QKV' if fused else 'Q'} projection has "
                       f"{proj.local_out_features} rows per rank, expected {expected_rows}.")
    return transformer, tp_plan
