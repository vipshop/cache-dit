"""Pure-data tensor parallelism weight and activation layout specifications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ShardMode = Literal["colwise", "rowwise", "replicate", "embedding_colwise"]
TensorLayout = Literal["replicate", "shard_last", "shard_seq"]
SequenceLayout = Literal["replicated", "token_sharded"]


@dataclass(frozen=True)
class LinearShardSpec:
  """Weight sharding contract for a single projection layer."""

  mode: ShardMode
  packed_blocks: tuple[int, ...] = (1, )
  quant_block_size: int = 1
  full_in_features: int = 0
  full_out_features: int = 0

  def __post_init__(self) -> None:
    if not self.packed_blocks or any(block <= 0 for block in self.packed_blocks):
      raise ValueError(f"packed_blocks must contain positive ints, got {self.packed_blocks!r}.")
    if self.quant_block_size < 1:
      raise ValueError(f"quant_block_size must be >= 1, got {self.quant_block_size!r}.")


@dataclass(frozen=True)
class FusedProjectionSpec:
  """Fuse multiple source linear projections into one sharded target projection."""

  target_path: str
  source_paths: tuple[str, ...]
  shard_spec: LinearShardSpec
  flag_attr: str | None = "fused_projections"
  source_out_features: tuple[int, ...] = ()

  def __post_init__(self) -> None:
    if len(self.source_paths) < 2:
      raise ValueError(
        f"FusedProjectionSpec '{self.target_path}' requires at least 2 source_paths.")


@dataclass(frozen=True)
class AttrShardSpec:
  """Integer attribute divided by the TP degree (for example attention heads)."""

  module_path: str
  attr_name: str
  divisor: int


@dataclass
class TPWeightPlan:
  """Weight sharding plan invariant to whether sequence parallelism is enabled."""

  linear_specs: dict[str, LinearShardSpec] = field(default_factory=dict)
  fused_projections: list[FusedProjectionSpec] = field(default_factory=list)
  attr_shards: list[AttrShardSpec] = field(default_factory=list)


@dataclass(frozen=True)
class ActivationLayout:
  """Input/output tensor layout semantics for one parallel linear layer."""

  input_layout: TensorLayout = "replicate"
  output_layout: TensorLayout = "shard_last"
  seq_dim: int = 1


@dataclass(frozen=True)
class SequenceSplitSpec:
  """Sequence-parallel entry split specification for one input argument."""

  split_dim: int = 1
  expected_dims: int = 3
  is_primary: bool = False


@dataclass(frozen=True)
class SequenceGatherSpec:
  """Sequence-parallel exit gather specification for one module output."""

  gather_dim: int = 1
  expected_dims: int = 3


def default_activation_layout(mode: ShardMode) -> ActivationLayout:
  """Return the standard non-SP activation layout for one sharding mode."""

  if mode in ("colwise", "embedding_colwise"):
    return ActivationLayout(input_layout="replicate", output_layout="shard_last")
  if mode == "rowwise":
    return ActivationLayout(input_layout="shard_last", output_layout="replicate")
  return ActivationLayout(input_layout="replicate", output_layout="replicate")


@dataclass
class TPPlan:
  """Single-source TP plan pairing orthogonal weight sharding with activation layouts."""

  weight_plan: TPWeightPlan
  sequence_layout: SequenceLayout = "replicated"
  activation_layouts: dict[str, ActivationLayout] = field(default_factory=dict)
  exceptions: set[str] = field(default_factory=set)
  sp_boundary_plan: dict[str, dict[str, SequenceSplitSpec] | SequenceGatherSpec] | None = None

  def layout_for(self, path: str, mode: ShardMode) -> ActivationLayout:
    """Resolve the effective activation layout for ``path``."""

    return self.activation_layouts.get(path, default_activation_layout(mode))


__all__ = [
  "ActivationLayout",
  "AttrShardSpec",
  "FusedProjectionSpec",
  "LinearShardSpec",
  "SequenceGatherSpec",
  "SequenceLayout",
  "SequenceSplitSpec",
  "ShardMode",
  "TPPlan",
  "TPWeightPlan",
  "TensorLayout",
  "default_activation_layout",
]
