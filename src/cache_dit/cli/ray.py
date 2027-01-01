"""Launch the generate CLI on several GPUs or Ascend NPUs without torchrun.

`--parallel-config` already carries the explicit degrees, so when the user does not start under
torchrun this module derives the world size from them and starts one worker per rank on the first
`world_size` visible accelerators.
On CUDA, Ray schedules the workers when it is installed (each task reserves one GPU). On Ascend,
local subprocesses use the same visible devices and rank mapping as torchrun.
"""

import os
import socket
import subprocess
import sys
import time

import torch

from ..logger import init_logger
from ..platforms import current_platform

logger = init_logger(__name__)

# Ports this process already handed out. A burst of launches (a benchmark loop, a sweep script)
# otherwise keeps offering the same freshly released port, and the previous run may still be
# tearing down the listener that `TCPStore` bound to it.
_RECENT_PORTS: list[int] = []
_MAX_PORT_ATTEMPTS = 64
_RENDEZVOUS_ATTEMPTS = 3

# `TCPStore` reports a lost port as a DistNetworkError that names EADDRINUSE. Retrying the launch with
# a different port is safe because this failure happens before any worker does real work.
_RENDEZVOUS_MARKERS = ("address already in use", "eaddrinuse", "server socket has failed to listen")


class _RendezvousCollision(RuntimeError):
  """A worker lost the rendezvous port to another process; the caller retries with a new one."""


def _is_rendezvous_collision(message: str) -> bool:
  lowered = message.lower()
  return any(marker in lowered for marker in _RENDEZVOUS_MARKERS)


def _visible_devices() -> list[str]:
  """Return the GPU ids the parent process was given, in order."""

  raw = os.environ.get("CUDA_VISIBLE_DEVICES")
  if raw is not None:
    return [device.strip() for device in raw.split(",") if device.strip()]
  import torch

  return [str(index) for index in range(torch.cuda.device_count())]


def _free_port() -> int:
  """Pick a loopback port that neither `TCPStore` nor a previous launch is likely to want.

  `bind(("127.0.0.1", 0))` only proves the port was free at that instant and releases it on return,
  so back-to-back launches can be offered the same port while the previous run is still shutting its
  store down. Strict binding (without `SO_REUSEADDR`) also rejects ports whose server side sits in
  `TIME_WAIT`, and the recently used ones are skipped outright, which keeps
  :class:`_RendezvousCollision` rare instead of routine.

  :returns: A loopback port that the current process has not handed out recently.
  :raises RuntimeError: When no candidate passes the probe.
  """

  for _ in range(_MAX_PORT_ATTEMPTS):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
      sock.bind(("127.0.0.1", 0))
      port = sock.getsockname()[1]
    if port in _RECENT_PORTS:
      continue
    _RECENT_PORTS.append(port)
    del _RECENT_PORTS[:-32]
    return port
  raise RuntimeError("Could not find a free rendezvous port for the parallel launcher.")


def _rank_env(rank: int, world_size: int, port: int, cwd: str) -> dict[str, str]:
  """The environment torchrun exports for one rank: `dist.init_process_group()` reads it."""

  return {
    "RANK": str(rank),
    "LOCAL_RANK": str(rank),
    "WORLD_SIZE": str(world_size),
    "LOCAL_WORLD_SIZE": str(world_size),
    "MASTER_ADDR": "127.0.0.1",
    "MASTER_PORT": str(port),
    "CACHE_DIT_LAUNCH_CWD": cwd,
  }


def _world_size(args) -> int:
  # CFG degree is intentionally absent: `cfg=2` requires an explicit
  # WORLD_SIZE and is rejected before the Ray launcher starts workers.
  degrees = args.parallel_degrees
  return degrees["ulysses"] * degrees["ring"] * degrees["tp"]


def _run_rank_in_process(rank: int, argv: list[str]) -> None:
  """Run one rank in the current process (a Ray worker owns exactly one GPU)."""

  cwd = os.environ.get("CACHE_DIT_LAUNCH_CWD")
  if cwd:
    os.chdir(cwd)
  sys.argv = ["cache_dit.generate", *argv]
  from .generate import entrypoint

  entrypoint()


# How long a local launcher waits for a worker to react to SIGTERM before escalating to SIGKILL.
# A worker stuck in NCCL or DataLoader teardown ignores SIGTERM, and the launcher's shutdown
# must not hang on it forever.
_LOCAL_EXIT_GRACE_SECONDS = 10.0


def _terminate_pending(pending: list[tuple[int, subprocess.Popen]],
                       *,
                       grace_seconds: float = 10.0) -> None:
  """Stop the workers that have not exited yet, escalating from SIGTERM to SIGKILL.

  SIGTERM alone cannot reclaim a worker that ignores it or is stuck in an uninterruptible
  teardown, and an unbounded `wait()` would hang the launcher's shutdown forever.

  :param pending: The `(rank, process)` pairs of the workers that have not exited yet, as
    collected by :func:`_run_local`.
  :param grace_seconds: How long each worker may take to exit after SIGTERM before it is killed.
  """

  for _, process in pending:
    if process.poll() is None:
      process.terminate()
  for _, process in pending:
    try:
      process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
      process.kill()
      process.wait(timeout=grace_seconds)


def _run_local(
  argv: list[str],
  world_size: int,
  port: int,
  module: str = "cache_dit.generate",
  *,
  share_visible_devices: bool = False,
  use_npu: bool = False,
) -> None:
  cwd = os.getcwd()
  cuda_devices = [] if use_npu else _visible_devices()
  pending = []
  try:
    for rank in range(world_size):
      env = os.environ.copy()
      env.update(_rank_env(rank, world_size, port, cwd))
      if use_npu:
        # Ascend workers inherit the parent's visibility, so LOCAL_RANK is the logical device.
        logger.info("Launching rank %d/%d on logical NPU %d ...", rank, world_size, rank)
      else:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(cuda_devices) if share_visible_devices else (
          cuda_devices[rank])
        logger.info("Launching rank %d/%d on GPU %s ...", rank, world_size, cuda_devices[rank])
      process = subprocess.Popen([sys.executable, "-m", module, *argv], env=env)
      pending.append((rank, process))
    while pending:
      for rank, process in list(pending):
        return_code = process.poll()
        if return_code is None:
          continue
        pending.remove((rank, process))
        if return_code != 0:
          raise SystemExit(f"rank {rank} exited with code {return_code}")
      if pending:
        time.sleep(0.5)
  finally:
    _terminate_pending(pending, grace_seconds=_LOCAL_EXIT_GRACE_SECONDS)


def _run_ray(
  argv: list[str],
  world_size: int,
  port: int,
  *,
  share_visible_devices: bool = False,
) -> None:
  try:
    import ray
  except ImportError as error:
    raise ImportError("--launcher ray requires the 'ray' package; install it or pass "
                      "--launcher local.") from error

  ray.init(include_dashboard=False, log_to_driver=True)
  try:
    available = int(ray.cluster_resources().get("GPU", 0))
    if available < world_size:
      raise ValueError(f"Ray reports {available} GPU(s) but --parallel-config needs "
                       f"{world_size} workers.")
    cwd = os.getcwd()

    @ray.remote(num_gpus=1)
    def DiTWorker(rank: int) -> None:
      from ..ray.dist import resolve_worker_device

      device = resolve_worker_device()
      if device.type == "cuda":
        torch.cuda.set_device(device)
      _run_rank_in_process(rank, argv)

    tasks = []
    for rank in range(world_size):
      env_vars = _rank_env(rank, world_size, port, cwd)
      if share_visible_devices:
        # Keep peer GPUs visible in CUDA_VISIBLE_DEVICES for CUDA P2P and symmetric-memory IPC.
        env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
      tasks.append(DiTWorker.options(runtime_env={"env_vars": env_vars}).remote(rank))
    try:
      ray.get(tasks)
    except Exception as error:  # RayTaskError carries the worker traceback in its message
      logger.error("A parallel worker failed: %s", error)
      if _is_rendezvous_collision(str(error)):
        raise _RendezvousCollision(str(error)) from error
      raise SystemExit(1) from error
  finally:
    ray.shutdown()


def maybe_launch_parallel(args, argv: list[str]) -> bool:
  """Start the parallel workers and return True when this process is only the launcher.

  Under torchrun the workers already exist (`WORLD_SIZE` is exported), so the normal single-process
  path continues. Without it, the explicit degrees must not exceed the number of visible
  accelerators; extra visible devices stay unused.

  :param args: Parsed CLI namespace.
  :param argv: The original command line, replayed by every worker.
  :returns: Whether workers were launched (the caller must then stop).
  """

  if args.parallel_type is None or os.environ.get("WORLD_SIZE"):
    return False
  world_size = _world_size(args)
  if world_size <= 1:
    return False

  launcher = getattr(args, "launcher", "auto")
  use_npu = current_platform.device_type == "npu"
  if use_npu and launcher == "ray":
    raise ValueError("--launcher ray does not support multi-NPU generation; use --launcher local "
                     "or torchrun.")

  if use_npu:
    visible_count = current_platform.device_count()
    device_label = "NPU"
    visible_devices_var = current_platform.device_control_env_var
  else:
    visible_count = len(_visible_devices())
    device_label = "GPU"
    visible_devices_var = "CUDA_VISIBLE_DEVICES"
  if visible_count < world_size:
    raise ValueError(
      f"--parallel-config degrees (ulysses={args.parallel_degrees['ulysses']},"
      f"ring={args.parallel_degrees['ring']},tp={args.parallel_degrees['tp']}) multiply to "
      f"{world_size}, but only {visible_count} {device_label}(s) are visible; expose at least "
      f"{world_size} devices through {visible_devices_var} or use torchrun.")

  port = _free_port()
  if use_npu:
    _run_local(argv, world_size, port, use_npu=True)
    return True
  launch_kwargs = {"share_visible_devices": True} if getattr(args, "tp_overlap", False) else {}
  if launcher == "local":
    _run_local(argv, world_size, port, **launch_kwargs)
    return True
  if launcher == "auto":
    try:
      import ray  # noqa: F401
    except ImportError:
      logger.info("Ray is not installed; launching %d local processes instead.", world_size)
      _run_local(argv, world_size, port, **launch_kwargs)
      return True
  for attempt in range(1, _RENDEZVOUS_ATTEMPTS + 1):
    try:
      _run_ray(argv, world_size, port, **launch_kwargs)
      return True
    except _RendezvousCollision as error:
      if attempt == _RENDEZVOUS_ATTEMPTS:
        raise SystemExit(f"rendezvous port {port} stayed occupied: {error}") from error
      port = _free_port()
      logger.warning(
        "The rendezvous port was taken before the workers bound it (%s); retrying with port %d "
        "(%d/%d).", error, port, attempt, _RENDEZVOUS_ATTEMPTS)
  return True
