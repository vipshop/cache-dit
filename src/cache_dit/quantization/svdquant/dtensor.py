"""DTensor-specific runtime and serialization helpers for SVDQ.

This module centralizes the tensor-parallel support that would otherwise be
scattered across the generic SVDQ runtime, the quantizer, and the PTQ save
path. `SVDQW4A4ShardLinear` covers colwise and rowwise W4A4 layouts and the
packed/fp8/A8 families get one shard class each (`SVDQW8A8ShardLinear`,
`SVDQW4A8ShardLinear`, `SVDQW6A6ShardLinear`, `SVDQWNA4ShardLinear`). All of
them express layout differences through a small shard spec/helper layer
instead of splitting the runtime further.

The legacy DTensor checkpoint format stores each rank's *local padded*
buffers for the padded families (W4A4, W4A8, W6A6, packed W1/W2/W3) and
logical tensors for W8A8. A global gather is therefore only exact when every
rank owns an identically shaped local buffer, which the gather validates
before writing; uneven local shapes must use the per-rank baked checkpoints
written by `cache-dit-convert --parallel-config tp=N`.
"""

from __future__ import annotations

import dataclasses
import typing as tp
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from ...kernels import svdq_gemm_w8a8
from ..shard import (
  TpShardLinearMixin,
  finalize_non_rowwise_output,
  localize_linear,
  prepare_non_rowwise_input,
  slice_rowwise_input,
)
from .wNa4 import SVDQW4A4Linear
from .wNa4 import SVDQWNA4Linear

if TYPE_CHECKING:
  from torch.distributed import ProcessGroup
  from torch.distributed._tensor import DeviceMesh
  from torch.distributed._tensor import Placement

_SVDQ_PADDED_FAMILY_RULES: dict[str, dict[str, dict[str, tuple[str, int | None]]]] = {
  # Padded local buffers, concatenated along the sharded axis. `smooth_factor` is replicated
  # because colwise ranks share one MAX-reduced weight span, and rowwise shards own disjoint
  # input channels. Per-rank derived tensors that cannot be recovered from a global view use
  # `stack`, which stores one copy per rank.
  "w4a4": {
    "colwise": {
      "qweight": ("cat", 0),
      "wscales": ("cat", 1),
      "proj_up": ("cat", 0),
      "bias": ("cat", 0),
      "wcscales": ("cat", 0),
      "proj_down": ("stack", 0),
      "smooth_factor": ("replicate", None),
      "smooth_factor_orig": ("replicate", None),
    },
    "rowwise": {
      "qweight": ("cat", 1),
      "wscales": ("cat", 0),
      "proj_down": ("cat", 0),
      "smooth_factor": ("cat", 0),
      "smooth_factor_orig": ("cat", 0),
      "proj_up": ("stack", 0),
      "wcscales": ("stack", 0),
    },
  },
  "w4a8": {
    "colwise": {
      "qweight": ("cat", 0),
      "wscales": ("cat", 0),
      "proj_up": ("cat", 0),
      "bias": ("cat", 0),
      "proj_down": ("stack", 0),
      "smooth_factor": ("replicate", None),
    },
    "rowwise": {
      "qweight": ("cat", 1),
      "smooth_factor": ("cat", 0),
      "proj_down": ("cat", 1),
      "wscales": ("stack", 0),
      "proj_up": ("stack", 0),
    },
  },
  "w6a6": {
    "colwise": {
      "qweight": ("cat", 0),
      # `wsf` is stored tile-blocked as `[row-block][K-tile][row%32][row/32][group]`, so only
      # the row-block axis is a plain concatenation; the K axis must stay per-rank.
      "wsf": ("cat", 0),
      "proj_up": ("cat", 0),
      "bias": ("cat", 0),
      "proj_down": ("stack", 0),
      "smooth_factor": ("replicate", None),
    },
    "rowwise": {
      "qweight": ("cat", 1),
      "smooth_factor": ("cat", 0),
      "proj_down": ("cat", 1),
      "wsf": ("stack", 0),
      "proj_up": ("stack", 0),
    },
  },
  "wNa4": {
    "colwise": {
      "qweight": ("cat", 0),
      "qweight_hi": ("cat", 0),
      "wmicroscales": ("cat", 0),
      # The 1-D swizzled FP4 scale buffer keeps row-blocks outermost, so concatenating the
      # per-rank flat buffers concatenates row-blocks exactly.
      "wscales": ("cat", 0),
      "wcscales": ("cat", 0),
      "proj_up": ("cat", 0),
      "bias": ("cat", 0),
      "proj_down": ("stack", 0),
      "smooth_factor": ("replicate", None),
    },
    "rowwise": {
      "qweight": ("cat", 1),
      "qweight_hi": ("cat", 1),
      "wmicroscales": ("cat", 1),
      "smooth_factor": ("cat", 0),
      "proj_down": ("cat", 0),
      # Both the swizzled scale buffer and the per-output-channel coarse scale depend on the
      # rank-local K slab and cannot be re-sliced from a global view.
      "wscales": ("stack", 0),
      "wcscales": ("stack", 0),
      "proj_up": ("stack", 0),
    },
  },
}

_SVDQ_PRECISION_FAMILY = {
  "int4": "w4a4",
  "nvfp4": "w4a4",
  "w8a8": "fp8",
  "fp8": "fp8",
  "w4a8": "w4a8",
  "w6a6": "w6a6",
  "fp6": "w6a6",
  "w1a4": "wNa4",
  "w2a4": "wNa4",
  "w3a4": "wNa4",
}


def _padded_shard_rule(family: str, mode: str, param_name: str) -> tuple[str, int | None]:
  """Return the ``(kind, dim)`` shard rule of one padded-family SVDQ tensor."""

  rules = _SVDQ_PADDED_FAMILY_RULES[family][mode]
  return rules.get(param_name, ("replicate", None))


def svdq_family_for_precision(precision: str) -> str:
  """Map a manifest precision spelling onto its shard-rule family key.

  :param precision: SVDQ precision spelling such as `int4`, `w8a8` or `w3a4`.
  :returns: One of `w4a4`, `fp8`, `w4a8`, `w6a6` or `wNa4`.
  :raises ValueError: If `precision` is not a known SVDQ spelling.
  """

  family = _SVDQ_PRECISION_FAMILY.get(str(precision).lower())
  if family is None:
    raise ValueError(f"Unsupported SVDQ precision for TP sharding: {precision!r}.")
  return family


@dataclasses.dataclass
class SVDQShardSpec:
  """Runtime and save/load metadata for a TP-sharded SVDQ linear."""

  mesh: DeviceMesh
  placement: Placement
  tp_size: int
  tp_rank: int
  output_replicate: bool = False
  family: str = "w4a4"

  @property
  def group(self) -> ProcessGroup:
    return self.mesh.get_group()

  @property
  def is_colwise(self) -> bool:
    return bool(self.placement.is_shard(0))

  @property
  def is_rowwise(self) -> bool:
    return bool(self.placement.is_shard(1))

  def with_output_replicate(self, enabled: bool = True) -> "SVDQShardSpec":
    return dataclasses.replace(self, output_replicate=enabled)

  def state_dict_rule(self, param_name: str) -> tuple[str, int | None]:
    """Return the ``(kind, dim)`` shard rule of one checkpoint tensor for this shard.

    :param param_name: State-dict key of the tensor being saved or loaded.
    :returns: The shard kind plus its shard axis.
    :raises ValueError: If `family` has no padded-family rule table.
    :raises NotImplementedError: For placements other than `Shard(0)` and `Shard(1)`.
    """

    if self.family not in _SVDQ_PADDED_FAMILY_RULES:
      raise ValueError(f"Unknown SVDQ shard-rule family {self.family!r}; expected one of "
                       f"{sorted(_SVDQ_PADDED_FAMILY_RULES)}.")
    if self.is_colwise:
      return _padded_shard_rule(self.family, "colwise", param_name)
    if self.is_rowwise:
      return _padded_shard_rule(self.family, "rowwise", param_name)
    raise NotImplementedError(
      "SVDQ DTensor support only handles linear TP placements Shard(0) and Shard(1), "
      f"got {self.placement}.")


def _all_gather_tensor_objects(local_tensor: torch.Tensor,
                               shard_spec: SVDQShardSpec) -> list[torch.Tensor]:
  return _all_gather_state_tensors(local_tensor, shard_spec.group, shard_spec.tp_size)


def _all_gather_objects(payload: tp.Any, group: tp.Any, tp_size: int) -> list[tp.Any]:
  gathered: list[tp.Any] = [None] * tp_size
  dist.all_gather_object(gathered, payload, group=group)
  return gathered


def encode_svdq_gather_tensor(tensor: torch.Tensor) -> tuple[str, tuple[int, ...], bytes]:
  """Encode one CPU tensor into a pickle-safe payload for cross-rank gathers.

  `all_gather_object` cannot transport float8 tensors directly because their storage type has no
  legacy pickle dtype, so tensors travel as raw bytes plus a dtype/shape header.

  :param tensor: Tensor to encode; moved to CPU and made contiguous first.
  :returns: ``(dtype_name, shape, raw_bytes)``.
  """

  cpu = tensor.detach().cpu().contiguous()
  dtype_name = str(cpu.dtype).removeprefix("torch.")
  raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes() if cpu.numel() else b""
  return dtype_name, tuple(cpu.shape), raw


def decode_svdq_gather_tensor(payload: tuple[str, tuple[int, ...], bytes]) -> torch.Tensor:
  """Decode a payload produced by `encode_svdq_gather_tensor`.

  :param payload: ``(dtype_name, shape, raw_bytes)`` tuple received from a peer.
  :returns: The reconstructed CPU tensor.
  """

  dtype_name, shape, raw = payload
  dtype = getattr(torch, dtype_name)
  if not raw:
    return torch.empty(shape, dtype=dtype)
  flat = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
  return flat.view(dtype).reshape(shape).clone()


def _all_gather_state_tensors(
  local_tensor: torch.Tensor,
  group: tp.Any,
  tp_size: int,
) -> list[torch.Tensor]:
  """All-gather one rank-local tensor through the byte payload encoding."""

  encoded = encode_svdq_gather_tensor(local_tensor)
  return [decode_svdq_gather_tensor(item) for item in _all_gather_objects(encoded, group, tp_size)]


def gather_padded_svdq_state_dict(
  inner: torch.nn.Module,
  *,
  family: str,
  mode: str,
  tp_size: int,
  tp_rank: int,
  group: tp.Any,
) -> tuple[dict[str, torch.Tensor], bool]:
  """Gather one padded-family SVDQ shard into a global state dict.

  :param inner: Local SVDQ runtime module holding this rank's padded buffers.
  :param family: Shard-rule family key (`w4a4`, `w4a8`, `w6a6` or `wNa4`).
  :param mode: `"colwise"` or `"rowwise"`.
  :param tp_size: TP group size.
  :param tp_rank: This rank's position inside the TP group.
  :param group: TP process group.
  :returns: ``(state_dict, is_writer)`` where only `tp_rank == 0` receives global tensors.
  :raises NotImplementedError: If per-rank local buffer shapes differ, because a padded
    local layout cannot be re-sliced from a global concatenation.
  """

  local_state = {
    key: tensor.detach().cpu().contiguous()
    for key, tensor in inner.state_dict().items()
  }
  if tp_size <= 1 or not dist.is_initialized():
    return local_state, tp_rank == 0
  shapes = {key: (tuple(tensor.shape), str(tensor.dtype)) for key, tensor in local_state.items()}
  per_rank_shapes = _all_gather_objects(shapes, group, tp_size)
  if any(rank_shapes != per_rank_shapes[0] for rank_shapes in per_rank_shapes[1:]):
    raise NotImplementedError(
      "SVDQ TP checkpoint gather requires identical per-rank local buffer shapes for the "
      f"padded {family} layout; got {per_rank_shapes}. Use "
      "cache-dit-convert --parallel-config tp=N to write per-rank baked checkpoints instead.")
  state_dict: dict[str, torch.Tensor] = {}
  for key, local_tensor in local_state.items():
    shard_kind, shard_dim = _padded_shard_rule(family, mode, key)
    gathered = _all_gather_state_tensors(local_tensor, group, tp_size)
    if tp_rank != 0:
      continue
    if shard_kind == "replicate":
      for other in gathered[1:]:
        if not torch.equal(other, local_tensor):
          raise ValueError(f"SVDQ-{family.upper()} TP replicated tensor {key!r} differs across "
                           "ranks; cannot gather a consistent checkpoint.")
      state_dict[key] = gathered[0]
    elif shard_kind == "stack":
      state_dict[key] = torch.stack(gathered, dim=0).contiguous()
    else:
      assert shard_dim is not None
      state_dict[key] = torch.cat(gathered, dim=shard_dim).contiguous()
  return state_dict, tp_rank == 0


def shard_padded_svdq_state_dict(
  state_dict: dict[str, torch.Tensor],
  *,
  family: str,
  mode: str,
  tp_size: int,
  tp_rank: int,
) -> dict[str, torch.Tensor]:
  """Slice a gathered padded-family SVDQ state dict for one TP rank.

  :param state_dict: Global state dict as produced by `gather_padded_svdq_state_dict`.
  :param family: Shard-rule family key (`w4a4`, `w4a8`, `w6a6` or `wNa4`).
  :param mode: `"colwise"` or `"rowwise"`.
  :param tp_size: TP group size.
  :param tp_rank: Rank whose local buffers are extracted.
  :returns: The rank-local padded buffers.
  :raises ValueError: If a stacked tensor has no leading rank axis.
  """

  from ...distributed.tensor_parallel.layers import require_non_empty_local_chunk

  local_state: dict[str, torch.Tensor] = {}
  for key, tensor in state_dict.items():
    shard_kind, shard_dim = _padded_shard_rule(family, mode, key)
    if shard_kind == "replicate":
      local_state[key] = tensor
      continue
    if shard_kind == "stack":
      if tensor.dim() < 1 or tensor.shape[0] != tp_size:
        raise ValueError(f"SVDQ-{family.upper()} TP stacked tensor {key!r} has shape "
                         f"{tuple(tensor.shape)}, expected leading rank dim {tp_size}.")
      local_state[key] = tensor[tp_rank].contiguous()
      continue
    assert shard_dim is not None
    start, end = require_non_empty_local_chunk(int(tensor.shape[shard_dim]), tp_size, tp_rank)
    local_state[key] = tensor.narrow(shard_dim, start, end - start).contiguous()
  return local_state


class SVDQW4A4ShardLinear(SVDQW4A4Linear):
  """SVDQ runtime module for TP local shards."""

  _svdq_shard_family: str = "w4a4"

  def __init__(self, *args, tp_spec: SVDQShardSpec, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    if self.runtime_kernel.startswith("flashinfer"):
      raise NotImplementedError(
        "runtime_kernel='flashinfer' does not support tensor parallelism; use 'native' or "
        "'cute' for SVDQ TP shards.")
    self._tp_spec = tp_spec
    self._tp_output_replicate = tp_spec.output_replicate
    self._tp_mesh = tp_spec.mesh
    self._tp_placement = tp_spec.placement

  @staticmethod
  def resolve_local(
    tensor: torch.Tensor | None,
    *,
    family: str = "w4a4",
  ) -> tuple[torch.Tensor | None, SVDQShardSpec | None]:
    """Return the rank-local weight slab plus its shard spec for one possibly-sharded tensor.

    :param tensor: Candidate weight or bias, plain or DTensor-sharded.
    :param family: Padded rule family key recorded on the returned shard spec.
    :returns: ``(local_tensor, shard_spec)``, with ``shard_spec=None`` for unsharded tensors.
    """

    from torch.distributed.tensor import DTensor

    if tensor is None:
      return None, None
    if not isinstance(tensor, DTensor):
      return tensor, None

    placement = tensor.placements[0]
    local_tensor = tensor.to_local() if hasattr(tensor, "to_local") else tensor._local_tensor
    return local_tensor, SVDQShardSpec(
      mesh=tensor.device_mesh,
      placement=placement,
      tp_size=tensor.device_mesh.size(),
      tp_rank=tensor.device_mesh.get_local_rank(),
      family=family,
    )

  @staticmethod
  def slice_input(vector: torch.Tensor,
                  shard_spec: SVDQShardSpec | None,
                  full_in_features: int | None = None) -> torch.Tensor:
    """Return the rank-local slice of a rowwise-sharded per-channel vector.

    :param vector: Per-channel vector, either the global length or already rank-local.
    :param shard_spec: Shard metadata of the owning layer, or ``None`` for unsharded layers.
    :param full_in_features: Optional global input width. When it is given and `vector` already
      has a different length, the vector is treated as a rank-local slice and returned as is.
    :returns: The rank-local contiguous vector.
    """

    if shard_spec is None or not shard_spec.is_rowwise:
      return vector
    if full_in_features is not None and vector.shape[0] != full_in_features:
      return vector.contiguous()
    from ...distributed.tensor_parallel.layers import require_non_empty_local_chunk

    start, end = require_non_empty_local_chunk(vector.shape[0], shard_spec.tp_size,
                                               shard_spec.tp_rank)
    return vector[start:end].contiguous()

  @staticmethod
  def shard_for_load(
    state_dict: dict[str, torch.Tensor],
    shard_spec: SVDQShardSpec | None,
  ) -> dict[str, torch.Tensor]:
    if shard_spec is None:
      return state_dict
    from ...distributed.tensor_parallel.layers import require_non_empty_local_chunk

    local_state_dict: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
      shard_kind, shard_dim = shard_spec.state_dict_rule(key)
      if shard_kind == "replicate":
        local_state_dict[key] = tensor
        continue
      if shard_kind == "stack":
        local_state_dict[key] = tensor[shard_spec.tp_rank].contiguous()
        continue
      dim = tp.cast(int, shard_dim)
      start, end = require_non_empty_local_chunk(int(tensor.shape[dim]), shard_spec.tp_size,
                                                 shard_spec.tp_rank)
      local_state_dict[key] = tensor.narrow(dim, start, end - start).contiguous()
    return local_state_dict

  def mark_replicate(self) -> None:
    self._tp_spec = self._tp_spec.with_output_replicate(True)
    self._tp_output_replicate = True

  def gather_for_save(self) -> tuple[dict[str, torch.Tensor], bool]:
    """Collect a full CPU state_dict for save and report whether this rank writes."""

    return gather_padded_svdq_state_dict(self,
                                         family=self._svdq_shard_family,
                                         mode="colwise" if self._tp_spec.is_colwise else "rowwise",
                                         tp_size=self._tp_spec.tp_size,
                                         tp_rank=self._tp_spec.tp_rank,
                                         group=self._tp_spec.group)

  def forward(self, x: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
    from ...distributed.tensor_parallel.layers import require_non_empty_local_chunk
    from torch.distributed.tensor import DTensor

    local_x = x._local_tensor if isinstance(x, DTensor) else x
    local_output = output._local_tensor if isinstance(output, DTensor) else output

    if self._tp_spec.is_colwise:
      if local_x.shape[-1] != self.in_features:
        local_x = _all_gather_features(local_x, self._tp_spec)
      result = self._forward_plain(local_x, local_output)
      if self._tp_output_replicate:
        result = _all_gather_features(result, self._tp_spec)
      return result

    if self._tp_spec.is_rowwise:
      if local_x.shape[-1] != self.in_features:
        start, end = require_non_empty_local_chunk(int(local_x.shape[-1]), self._tp_spec.tp_size,
                                                   self._tp_spec.tp_rank)
        local_x = local_x[..., start:end].contiguous()
      result = self._forward_plain(local_x, local_output, include_bias=False)
      if not result.is_contiguous():
        result = result.contiguous()
      dist.all_reduce(result, op=dist.ReduceOp.SUM, group=self._tp_spec.group)
      bias = getattr(self, "bias", None)
      return result if bias is None else result + bias[:self.out_features]

    raise NotImplementedError(
      "SVDQ DTensor runtime only supports linear TP placements Shard(0) and Shard(1), "
      f"got {self._tp_spec.placement}.")


def _all_gather_features(result: torch.Tensor, shard_spec: SVDQShardSpec) -> torch.Tensor:
  """All-gather colwise shard outputs along the feature axis."""

  contiguous = result.contiguous()
  gather_list = [
    torch.empty(contiguous.shape, dtype=contiguous.dtype, device=contiguous.device)
    for _ in range(shard_spec.tp_size)
  ]
  dist.all_gather(gather_list, contiguous, group=shard_spec.group)
  return torch.cat(gather_list, dim=-1)


# Imported after SVDQShardSpec/SVDQW4A4ShardLinear because wNa8 -> quantizer imports SVDQShardSpec.
from .wNa8 import SVDQW4A8Linear, SVDQW8A8Linear, _quantize_svdq_w4a8, _quantize_svdq_w8a8
from .w6a6 import SVDQW6A6Linear, _quantize_svdq_w6a6


class SVDQW8A8ShardLinear(SVDQW8A8Linear, TpShardLinearMixin):
  """TP local-shard ``SVDQW8A8Linear`` with explicit collectives and optional SM120 overlap."""

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    spec = self._cache_dit_tp_spec
    if not spec.is_rowwise:
      local_x = prepare_non_rowwise_input(x, spec)
      out = super().forward(local_x)
      return finalize_non_rowwise_output(out, spec)

    local_x = slice_rowwise_input(x, spec)
    rows = local_x.numel() // local_x.shape[-1]
    if rows == 0:
      return local_x.new_empty((*local_x.shape[:-1], self.out_features))
    qact, ascales, lora_act = self._quantize_input(local_x)
    lora_up = self.proj_up if self.rank else None
    plan = self._active_overlap_plan(qact.size(0))
    if plan is None:
      out = svdq_gemm_w8a8(qact,
                           self.qweight,
                           ascales,
                           self.wscales,
                           lora_act_in=lora_act,
                           lora_up=lora_up,
                           bias=None)
      # Reduce the full padded buffer (matching QW8A8ShardLinear) to avoid mutating a
      # slice view, which triggers AOTAutograd slice_scatter and alters downstream fusion.
      dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
    else:
      from ...kernels import gc_tp as gc_tp_ops

      out = gc_tp_ops.gc_tp_svdq_w8a8_gemm_allreduce(qact, self.qweight, ascales, self.wscales,
                                                     lora_act, lora_up, plan, rows)
    out = out[:rows, :self.out_features].reshape(*local_x.shape[:-1], self.out_features)
    return out if self.bias is None else out + self.bias[:self.out_features]


class _SVDQPaddedShardLinear(TpShardLinearMixin):
  """Shared legacy DTensor forward and checkpoint rules for padded SVDQ families."""

  _svdq_shard_family: str = "w4a4"

  def _tp_output_replicate_requested(self) -> bool:
    return bool(self._cache_dit_tp_spec.output_replicate)

  def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
    spec = self._cache_dit_tp_spec
    if not spec.is_rowwise:
      local_x = prepare_non_rowwise_input(x, spec)
      out = super().forward(local_x)
      return finalize_non_rowwise_output(out, spec)

    local_x = slice_rowwise_input(x, spec)
    out = super().forward(local_x, include_bias=False)
    if not out.is_contiguous():
      out = out.contiguous()
    dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
    bias = getattr(self, "bias", None)
    return out if bias is None else out + bias[:self.out_features]

  def gather_for_save(self) -> tuple[dict[str, torch.Tensor], bool]:
    """Collect a full CPU state_dict for save and report whether this rank writes."""

    spec = self._cache_dit_tp_spec
    return gather_padded_svdq_state_dict(self,
                                         family=self._svdq_shard_family,
                                         mode="colwise" if spec.is_colwise else "rowwise",
                                         tp_size=spec.tp_size,
                                         tp_rank=spec.tp_rank,
                                         group=spec.group)

  @classmethod
  def shard_for_load(
    cls,
    state_dict: dict[str, torch.Tensor],
    shard_spec: tp.Any,
  ) -> dict[str, torch.Tensor]:
    """Slice a gathered state dict down to one rank's local padded buffers."""

    return shard_padded_svdq_state_dict(state_dict,
                                        family=cls._svdq_shard_family,
                                        mode="colwise" if shard_spec.is_colwise else "rowwise",
                                        tp_size=shard_spec.tp_size,
                                        tp_rank=shard_spec.tp_rank)


class SVDQW4A8ShardLinear(_SVDQPaddedShardLinear, SVDQW4A8Linear):
  """TP local-shard ``SVDQW4A8Linear`` with explicit collectives."""

  _svdq_shard_family = "w4a8"


class SVDQW6A6ShardLinear(_SVDQPaddedShardLinear, SVDQW6A6Linear):
  """TP local-shard ``SVDQW6A6Linear`` with explicit collectives."""

  _svdq_shard_family = "w6a6"


class SVDQWNA4ShardLinear(_SVDQPaddedShardLinear, SVDQWNA4Linear):
  """TP local-shard packed W1/W2/W3 runtime with explicit collectives."""

  _svdq_shard_family = "wNa4"


def _svdq_style_lookup(module: torch.nn.Module) -> dict[str, str]:
  style_flags = getattr(module, "_tp_layer_style_flags", {})
  return ({
    id(sub): name
    for name, sub in module.named_modules()
  } if style_flags and isinstance(module, torch.nn.Module) else {})


def _quantize_svdq_sharded_module(
  module: torch.nn.Module,
  quantize_config,
  *,
  precision: str,
  quantize_linear_fn: tp.Callable,
  linear_cls: type[torch.nn.Module] | None,
  shard_linear_cls: type[torch.nn.Module],
) -> torch.nn.Module:
  """Quantize a module whose candidate linears may be legacy DTensor TP shards.

  :param module: Root module to quantize.
  :param quantize_config: SVDQ quantize config whose precision matches `precision`.
  :param precision: Runtime precision spelling of the family being quantized.
  :param quantize_linear_fn: Family single-layer quantizer accepting `linear_cls`,
    `colwise_tp_group` and `precomputed_weight_span`.
  :param linear_cls: Runtime class used for non-sharded candidate linears, or ``None`` to let
    the family quantizer pick its own default class.
  :param shard_linear_cls: Legacy DTensor shard class used for sharded candidates.
  :returns: The module with eligible linears replaced by their SVDQ runtime modules.
  """

  from .wNaN import _quantize_svdq_wNaN

  style_flags = getattr(module, "_tp_layer_style_flags", {})
  id_to_name = _svdq_style_lookup(module)

  def _quantize_linear(linear: torch.nn.Linear,
                       act_span=None,
                       colwise_tp_group=None,
                       **kw) -> torch.nn.Module:
    source, spec = localize_linear(linear, style_flags, id_to_name.get(id(linear), ""))
    if act_span is not None and spec is not None and spec.is_rowwise:
      act_span = slice_rowwise_input(act_span, spec)
    target_cls = shard_linear_cls if spec is not None else linear_cls
    if spec is not None and not spec.is_rowwise:
      colwise_tp_group = spec.group
    packed = quantize_linear_fn(source,
                                act_span,
                                linear_cls=target_cls,
                                colwise_tp_group=colwise_tp_group,
                                **kw)
    if spec is not None:
      packed._init_tp_shard(spec)
    return packed

  return _quantize_svdq_wNaN(module, quantize_config, _quantize_linear, precision)


def quantize_svdq_w8a8_module(
  module: torch.nn.Module,
  quantize_config,
  *,
  precision: str,
) -> torch.nn.Module:
  """Quantize plain or TP-sharded BF16 linears in ``module`` into SVDQ W8A8 modules."""

  return _quantize_svdq_sharded_module(
    module,
    quantize_config,
    precision=precision,
    quantize_linear_fn=_quantize_svdq_w8a8,
    linear_cls=SVDQW8A8Linear,
    shard_linear_cls=SVDQW8A8ShardLinear,
  )


def quantize_svdq_w4a8_module(
  module: torch.nn.Module,
  quantize_config,
  *,
  precision: str = "w4a8",
) -> torch.nn.Module:
  """Quantize plain or TP-sharded BF16 linears in ``module`` into SVDQ W4A8 modules."""

  return _quantize_svdq_sharded_module(
    module,
    quantize_config,
    precision=precision,
    quantize_linear_fn=_quantize_svdq_w4a8,
    linear_cls=SVDQW4A8Linear,
    shard_linear_cls=SVDQW4A8ShardLinear,
  )


def quantize_svdq_w6a6_module(
  module: torch.nn.Module,
  quantize_config,
  *,
  precision: str = "w6a6",
) -> torch.nn.Module:
  """Quantize plain or TP-sharded BF16 linears in ``module`` into SVDQ W6A6 modules."""

  return _quantize_svdq_sharded_module(
    module,
    quantize_config,
    precision=precision,
    quantize_linear_fn=_quantize_svdq_w6a6,
    linear_cls=SVDQW6A6Linear,
    shard_linear_cls=SVDQW6A6ShardLinear,
  )


def quantize_svdq_packed_a4_module(
  module: torch.nn.Module,
  quantize_config,
  *,
  precision: str,
) -> torch.nn.Module:
  """Quantize plain or TP-sharded BF16 linears in ``module`` into packed W1/W2/W3 modules."""

  from .wNa4 import _quantize_svdq_w1a4, _quantize_svdq_w2a4, _quantize_svdq_w3a4

  packed_quantizers = {
    "w1a4": _quantize_svdq_w1a4,
    "w2a4": _quantize_svdq_w2a4,
    "w3a4": _quantize_svdq_w3a4,
  }
  return _quantize_svdq_sharded_module(
    module,
    quantize_config,
    precision=precision,
    quantize_linear_fn=packed_quantizers[precision],
    linear_cls=None,
    shard_linear_cls=SVDQWNA4ShardLinear,
  )


__all__ = [
  "SVDQShardSpec",
  "SVDQW4A4ShardLinear",
  "SVDQW4A8ShardLinear",
  "SVDQW6A6ShardLinear",
  "SVDQW8A8ShardLinear",
  "SVDQWNA4ShardLinear",
  "gather_padded_svdq_state_dict",
  "quantize_svdq_packed_a4_module",
  "quantize_svdq_w4a8_module",
  "quantize_svdq_w6a6_module",
  "quantize_svdq_w8a8_module",
  "shard_padded_svdq_state_dict",
  "svdq_family_for_precision",
]
