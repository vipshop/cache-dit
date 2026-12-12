"""Initialize TP linear weights from identical CPU parameters on every rank."""

from collections.abc import Iterable
from hashlib import sha256

import torch.distributed as dist
from torch import nn
from torch.distributed import DeviceMesh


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
        if type(param) is not nn.Parameter or not param.is_cpu:
          raise ValueError(f"{path}.{name} must be a CPU parameter.")
        metadata += (param.requires_grad, )
      yield metadata
