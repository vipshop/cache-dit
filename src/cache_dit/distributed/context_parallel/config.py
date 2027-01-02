"""Adapted from diffusers' modeling_parallel config primitives for cache-dit CP."""

import dataclasses
from typing import Any, Literal

import torch

from ..config import _MAX_HEAD_GROUPS
from ..quant_utils import normalize_quant_communicate_kwargs


@dataclasses.dataclass
class _ContextParallelConfig:
  """Describe one internal context-parallel region.

  :param ring_degree: Number of ranks used by Ring attention.
  :param ulysses_degree: Number of ranks used by Ulysses attention.
  :param convert_to_fp32: Whether Ring attention outputs should be accumulated in fp32.
  :param rotate_method: KV rotation strategy for Ring attention. Only "p2p" is supported now.
  :param mesh: Optional user-provided device mesh.
  :param ulysses_anything: Whether uneven sequence/head Ulysses mode is enabled.
  :param quant_communicate_kwargs: Low-precision communication options with bits, quant_type, and
    quantize_k (default True when enabled); empty disables quantization. CP GQA strategies are
    rejected with a ValueError while it is enabled.
  :param ulysses_async: Whether model-specific async Ulysses QKV-overlap patches are enabled.
  :param ulysses_head_chunk: Whether Generalize Async Ulysses with Head Chunk is enabled. It reuses
    the regular forward op and needs no model-specific async-QKV planner; mutually exclusive with
    ulysses_async, and combinable with ulysses_anything and quant_communicate_kwargs. FFPA + head
    chunk is recommended on PRO 5000 for the measured FLUX workloads.
  :param ulysses_head_chunk_groups: Number of head groups in flight at once; 0 auto-selects from the
    backend, shape, batch, Ulysses degree, and device.
  :param extra_kwargs: Reserved extension storage for cache-dit specific runtime hints.
  """

  ring_degree: int | None = None
  ulysses_degree: int | None = None
  convert_to_fp32: bool = True
  rotate_method: Literal["allgather", "alltoall", "p2p"] = "p2p"
  mesh: torch.distributed.device_mesh.DeviceMesh | None = None
  ulysses_anything: bool = False
  quant_communicate_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
  ulysses_async: bool = False
  ulysses_head_chunk: bool = False
  ulysses_head_chunk_groups: int = 0
  extra_kwargs: dict[str, Any] | None = None

  _rank: int | None = None
  _world_size: int | None = None
  _device: torch.device | None = None
  _mesh: torch.distributed.device_mesh.DeviceMesh | None = None
  _flattened_mesh: torch.distributed.device_mesh.DeviceMesh | None = None
  _ring_mesh: torch.distributed.device_mesh.DeviceMesh | None = None
  _ulysses_mesh: torch.distributed.device_mesh.DeviceMesh | None = None
  _ring_local_rank: int | None = None
  _ulysses_local_rank: int | None = None
  _uaa_slot: str | None = None
  _uaa_cache: list[Any] | None = None

  def __post_init__(self) -> None:
    if self.ring_degree is None:
      self.ring_degree = 1
    if self.ulysses_degree is None:
      self.ulysses_degree = 1

    if self.ring_degree == 1 and self.ulysses_degree == 1:
      raise ValueError(
        "Either ring_degree or ulysses_degree must be greater than 1 in order to use context parallel inference"
      )
    if self.ring_degree < 1 or self.ulysses_degree < 1:
      raise ValueError("ring_degree and ulysses_degree must be greater than or equal to 1.")
    if self.rotate_method not in {"p2p"}:
      raise NotImplementedError(
        f"Only rotate_method='p2p' is supported now, but got {self.rotate_method}.")
    self.quant_communicate_kwargs = normalize_quant_communicate_kwargs(
      self.quant_communicate_kwargs)
    if (self.ulysses_anything or self.quant_communicate_kwargs or self.ulysses_async
        or self.ulysses_head_chunk) and self.ulysses_degree == 1:
      raise ValueError(
        "ulysses_degree must be greater than 1 when ulysses_anything, quant_communicate_kwargs, "
        "ulysses_async, or ulysses_head_chunk is enabled.")
    if self.ulysses_anything:
      if self.ring_degree > 1:
        raise ValueError("ulysses_anything cannot be enabled when ring_degree > 1.")
    self._validate_ulysses_head_chunk()

  def _validate_ulysses_head_chunk(self) -> None:
    groups = self.ulysses_head_chunk_groups
    if (isinstance(groups, bool) or not isinstance(groups, int)
        or not 0 <= groups <= _MAX_HEAD_GROUPS):
      raise ValueError(
        f"ulysses_head_chunk_groups must be >= 0 and <= {_MAX_HEAD_GROUPS}, where 0 auto-selects "
        f"one, got {groups!r}.")
    if not self.ulysses_head_chunk and groups:
      raise ValueError("ulysses_head_chunk_groups requires ulysses_head_chunk=True.")
    if not self.ulysses_head_chunk:
      return
    if self.ring_degree > 1:
      raise ValueError(
        "ulysses_head_chunk supports pure Ulysses attention only, but ring_degree > 1.")
    if self.ulysses_async:
      raise ValueError("ulysses_head_chunk and ulysses_async are mutually exclusive.")
    if self.ulysses_degree not in (2, 4):
      raise ValueError("ulysses_head_chunk supports CP2 and CP4 only, got ulysses_degree="
                       f"{self.ulysses_degree}.")

  @property
  def mesh_shape(self) -> tuple[int, int]:
    """Return the logical CP mesh shape.

    :returns: Tuple of `(ring_degree, ulysses_degree)`.
    """

    return (self.ring_degree, self.ulysses_degree)

  @property
  def mesh_dim_names(self) -> tuple[str, str]:
    """Return the CP mesh dimension names.

    :returns: Mesh dimension names consumed by `init_device_mesh`.
    """

    return ("ring", "ulysses")

  @property
  def context_parallel_config(self) -> "_ContextParallelConfig":
    """Return `self` for diffusers-style compatibility.

    Some diffusers utilities expect a wrapper object exposing
    `config.context_parallel_config`. Cache-dit now passes the
    `_ContextParallelConfig` directly, so this property keeps those
    call sites working while avoiding an extra wrapper class.
    """

    return self

  @property
  def tensor_parallel_config(self) -> Any:
    """Return the active tensor-parallel config for diffusers `ParallelConfig` compatibility.

    Cache-dit stores this config in `model._parallel_config`, which diffusers treats as a
    `ParallelConfig`. Its tensor-parallel guard (`_is_tensor_parallel`) reads
    `parallel_config.tensor_parallel_config` directly, so without this property enabling
    diffusers CPU offload on a context-parallel model fails with an `AttributeError` before any
    offload hook is installed. Context parallelism is not diffusers tensor parallelism, so pure
    CP returns `None`; a hybrid CP + TP model records its tensor-parallel config through
    :meth:`mark_tensor_parallel_active`, which keeps diffusers' tensor-parallel offload guard
    rejecting the hybrid layout instead of silently letting it through. The returned object is a
    cache-dit `ParallelismConfig` or `None`; this duck-type contract only guarantees the
    `is not None` check performed by diffusers today.
    """

    return getattr(self, "_cache_dit_tensor_parallel_config", None)

  def mark_tensor_parallel_active(self, parallelism_config: Any) -> None:
    """Mark this context-parallel config as belonging to a hybrid tensor-parallel model.

    :param parallelism_config: Active cache-dit tensor-parallel configuration to expose through
      :attr:`tensor_parallel_config`.
    """

    self._cache_dit_tensor_parallel_config = parallelism_config

  def setup(
    self,
    rank: int,
    world_size: int,
    device: torch.device,
    mesh: torch.distributed.device_mesh.DeviceMesh,
  ) -> None:
    """Attach runtime mesh metadata to the config.

    :param rank: Current distributed rank.
    :param world_size: Total process count.
    :param device: Current device for this rank.
    :param mesh: Device mesh backing the CP region.
    """

    self._rank = rank
    self._world_size = world_size
    self._device = device
    self._mesh = mesh

    if self.ulysses_degree * self.ring_degree > world_size:
      raise ValueError(
        f"The product of ring_degree ({self.ring_degree}) and ulysses_degree ({self.ulysses_degree}) must not exceed world size ({world_size})."
      )

    self._flattened_mesh = self._mesh["ring", "ulysses"]._flatten()
    self._ring_mesh = self._mesh["ring"]
    self._ulysses_mesh = self._mesh["ulysses"]
    self._ring_local_rank = self._ring_mesh.get_local_rank()
    self._ulysses_local_rank = self._ulysses_mesh.get_local_rank()


@dataclasses.dataclass(frozen=True)
class _ContextParallelInput:
  """Describe how one forward input should be sharded.

  :param split_dim: Dimension to split.
  :param expected_dims: Optional dimensionality check.
  :param split_output: Whether the tensor should be split after forward.
  """

  split_dim: int
  expected_dims: int | None = None
  split_output: bool = False


@dataclasses.dataclass(frozen=True)
class _ContextParallelOutput:
  """Describe how one forward output should be gathered.

  :param gather_dim: Dimension to gather.
  :param expected_dims: Optional dimensionality check.
  """

  gather_dim: int
  expected_dims: int | None = None


_ContextParallelInputType = dict[str | int, _ContextParallelInput | list[_ContextParallelInput]
                                 | tuple[_ContextParallelInput, ...]]
_ContextParallelOutputEntry = _ContextParallelOutput | None
_ContextParallelOutputType = _ContextParallelOutputEntry | list[
  _ContextParallelOutputEntry] | tuple[_ContextParallelOutputEntry, ...]

# One module-id entry can be either:
# 1. A single input-plan dict, which registers one split hook.
# 2. A single output-plan object/tuple, which registers one gather hook.
# 3. A list/tuple of subplans, which registers multiple hooks on the same module.
#
# The third form is the "sub CP plan". It lets one key carry both input and output
# hooks without creating a synthetic wrapper module. Example:
#
#   {
#     "transformer_blocks.*.attn.to_v": [
#       {"input": _ContextParallelInput(split_dim=1, expected_dims=3)},
#       _ContextParallelOutput(gather_dim=1, expected_dims=3),
#     ]
#   }
#
# This means:
# - split `to_v`'s input before `to_v.forward()`;
# - gather `to_v`'s output after `to_v.forward()`.
#
# A plain tuple/list of outputs is still treated as one gather hook for tuple-valued
# module outputs, not as a subplan container. Example:
#
#   {
#     "transformer_blocks.11": (
#       _ContextParallelOutput(gather_dim=1, expected_dims=3),
#       _ContextParallelOutput(gather_dim=1, expected_dims=3),
#     )
#   }
#
# The runtime interprets this as one output hook that gathers both returned tensors.
_ContextParallelSubPlan = _ContextParallelInputType | _ContextParallelOutputType
_ContextParallelModelPlan = dict[
  str,
  _ContextParallelSubPlan | list[_ContextParallelSubPlan] | tuple[_ContextParallelSubPlan, ...],
]
