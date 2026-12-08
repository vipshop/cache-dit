from __future__ import annotations

import os

import torch
import torch.distributed as dist


def resolve_worker_device() -> torch.device:
  """Map Ray's assigned GPU into the worker's visible CUDA device list.

  :returns: Assigned CUDA device, current CUDA device when Ray has no assignment, or CPU.
  """
  if not torch.cuda.is_available():
    return torch.device("cpu")
  try:
    import ray

    gpu_ids = ray.get_gpu_ids() if ray.is_initialized() else []
  except Exception:
    gpu_ids = []
  if not gpu_ids:
    return torch.device("cuda", torch.cuda.current_device())
  gpu_id = str(gpu_ids[0])
  visible = os.environ.get("CUDA_VISIBLE_DEVICES")
  if visible is not None:
    devices = [device.strip() for device in visible.split(",") if device.strip()]
    if gpu_id in devices:
      return torch.device("cuda", devices.index(gpu_id))
  return torch.device("cuda", int(gpu_id) if gpu_id.isdigit() else torch.cuda.current_device())


def init_worker_process_group(
  rank: int,
  world_size: int,
  master_port: int,
  device: torch.device | None = None,
) -> None:
  """Initialize torch.distributed inside one Ray worker actor.

  :param rank: Global rank assigned by the Ray engine.
  :param world_size: Number of Ray workers participating in the model-parallel group.
  :param master_port: TCPStore port shared by all workers.
  :param device: Optional actor CUDA device to bind NCCL to when peer GPUs stay visible.
  """

  if dist.is_available() and dist.is_initialized():
    return

  backend = "cpu:gloo,cuda:nccl" if torch.cuda.is_available() else "gloo"
  store = dist.TCPStore(
    host_name="127.0.0.1",
    port=master_port,
    world_size=world_size,
    is_master=(rank == 0),
  )
  dist.init_process_group(
    backend=backend,
    store=store,
    rank=rank,
    world_size=world_size,
    device_id=device if device is not None and device.type == "cuda" else None,
  )
  dist.barrier()


def destroy_worker_process_group() -> None:
  """Destroy the process group owned by a Ray worker actor."""

  if dist.is_available() and dist.is_initialized():
    dist.barrier()
    dist.destroy_process_group()
