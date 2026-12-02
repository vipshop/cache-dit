"""Initialize TP linear weights from identical CPU parameters on every rank."""

from collections.abc import Iterable
from hashlib import sha256

import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel


def validate_local_weight_shards(
  component: nn.Module,
  projections: Iterable[tuple[str, bool]],
  replica_mesh: DeviceMesh,
) -> None:
  """Validate local projections and their metadata across the whole replica.

  Collect one metadata signature per rank and ``all_gather_object`` them on the replica mesh.
  This function is a collective: every rank in the replica must reach it, so any local failure is
  converted into a report instead of being raised before the gather. All gathered errors are raised
  after the collective.

  :param component: Component whose projections are validated.
  :param projections: ``(path, initialize_locally)`` pairs of the planned projections.
  :param replica_mesh: Mesh spanning every rank that must agree on the metadata.
  """

  try:
    metadata = list(_projection_metadata(component, projections))
  except Exception as exc:
    # A rank that raises here would leave the others blocked in the collective below.
    report = (str(exc), None)
  else:
    report = (None, sha256(repr(metadata).encode()).digest())

  # Every rank must reach the collective even when its local weights fail validation.
  reports = [None] * replica_mesh.size()
  dist.all_gather_object(reports, report, group=replica_mesh.get_group())
  component_name = type(component).__name__
  for rank, (error, _) in enumerate(reports):
    if error is not None:
      raise ValueError(f"{component_name} local weight sharding: replica rank {rank}: {error}")
  if len({signature for _, signature in reports}) != 1:
    raise ValueError(f"{component_name} local weight sharding requires matching weight metadata "
                     "across the replica.")


def _projection_metadata(
  component: nn.Module,
  projections: Iterable[tuple[str, bool]],
) -> Iterable[tuple]:
  for path, initialize_locally in projections:
    linear = component.get_submodule(path)
    if initialize_locally and (type(linear) is not nn.Linear or linear.weight is None):
      raise ValueError(f"{path} must be a Linear with a weight parameter.")
    for name, param in linear.named_parameters(recurse=False):
      metadata = (path, name, param.shape, param.dtype)
      if initialize_locally:
        if type(param) is not nn.Parameter or not param.is_cpu or not param.is_contiguous():
          raise ValueError(f"{path}.{name} must be a contiguous CPU parameter.")
        metadata += (param.stride(), param.requires_grad)
      yield metadata


def local_shard(tensor: Tensor, mesh: DeviceMesh, dim: int) -> Tensor:
  """Select one chunk using DTensor's chunk sizes, including trailing empty shards.

  :param tensor: Global CPU tensor to slice.
  :param mesh: One-dimensional mesh whose local rank selects the chunk.
  :param dim: Dimension to shard.
  :returns: This rank's contiguous slice of ``tensor``.
  """

  size = tensor.size(dim)
  chunk = (size + mesh.size() - 1) // mesh.size()
  start = min(chunk * mesh.get_local_rank(), size)
  return tensor.narrow(dim, start, min(chunk, size - start))


def local_parameter(
  param: nn.Parameter,
  local: Tensor,
  mesh: DeviceMesh,
  placement: Shard | Replicate,
) -> nn.Parameter:
  """Create a DTensor parameter on the mesh with the original global shape and stride.

  :param param: Original parameter carrying the global metadata and ``requires_grad``.
  :param local: This rank's already-sliced tensor.
  :param mesh: Mesh the DTensor is placed on.
  :param placement: Placement of ``local`` on ``mesh``.
  :returns: A parameter wrapping the local DTensor.
  """

  dtensor = DTensor.from_local(
    local,
    mesh,
    (placement, ),
    run_check=False,
    shape=param.shape,
    stride=param.stride(),
  )
  return nn.Parameter(dtensor, requires_grad=param.requires_grad)


def shard_linear_weights(
  linear: nn.Linear,
  mesh: DeviceMesh,
  style: ColwiseParallel | RowwiseParallel,
) -> None:
  """Materialize the placements expected by the native linear TP style.

  The placements mirror `_partition_linear_fn` so the subsequent ``parallelize_module`` call sees
  matching DTensors and keeps them as-is instead of redistributing the full weight.

  :param linear: Linear layer whose parameters are replaced in place.
  :param mesh: One-dimensional TP mesh.
  :param style: Native parallel style driving the placement of each parameter.
  """

  colwise = isinstance(style, ColwiseParallel)
  for name, param in linear.named_parameters(recurse=False):
    local = param.detach()
    if not colwise and name == "bias":
      placement = Replicate()
    else:
      placement = Shard(0 if colwise else 1)
      local = local_shard(local, mesh, placement.dim)
    local = local.contiguous()
    linear.register_parameter(name, local_parameter(param, local, mesh, placement))
