"""CLI coverage for the non-torchrun parallel launcher."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from cache_dit.cli import ray as launcher
from cache_dit.cli import utils as cli_utils
from cache_dit.cli.entrypoint import get_args
from cache_dit.platforms.platform import CudaPlatform, NPUPlatform

parser = get_args(parse=False)


@pytest.fixture(autouse=True)
def mock_cuda_platform(monkeypatch):
  monkeypatch.setattr(launcher, "current_platform", CudaPlatform())


def _args(ulysses=2, ring=1, tp=1):
  return SimpleNamespace(
    parallel_type="ulysses" if ulysses > 1 else None,
    parallel_degrees={
      "ulysses": ulysses,
      "ring": ring,
      "tp": tp,
    },
  )


def test_rank_env_matches_what_torchrun_exports():
  env = launcher._rank_env(1, 2, 29500, "/work")
  assert env == {
    "RANK": "1",
    "LOCAL_RANK": "1",
    "WORLD_SIZE": "2",
    "LOCAL_WORLD_SIZE": "2",
    "MASTER_ADDR": "127.0.0.1",
    "MASTER_PORT": "29500",
    "CACHE_DIT_LAUNCH_CWD": "/work",
  }


def test_visible_devices_follows_cuda_visible_devices(monkeypatch):
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
  assert launcher._visible_devices() == ["4", "5"]


def test_world_size_is_the_degree_product():
  assert launcher._world_size(_args(ulysses=2, ring=2, tp=2)) == 8


def test_no_launch_without_parallelism(monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  monkeypatch.setattr(launcher, "_visible_devices", lambda: ["4", "5"])
  assert launcher.maybe_launch_parallel(_args(ulysses=1), []) is False


def test_no_launch_under_torchrun(monkeypatch):
  monkeypatch.setenv("WORLD_SIZE", "2")
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
  assert launcher.maybe_launch_parallel(_args(), []) is False


def test_degree_product_must_not_exceed_the_visible_gpus(monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  monkeypatch.setattr(launcher, "_visible_devices", lambda: ["4"])
  with pytest.raises(ValueError, match="multiply to 2, but only 1 GPU"):
    launcher.maybe_launch_parallel(_args(ulysses=2), [])


def test_degree_product_below_the_visible_gpus_is_allowed(monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  monkeypatch.setattr(launcher, "_visible_devices", lambda: ["4", "5", "6", "7"])
  monkeypatch.setattr(launcher, "_free_port", lambda: 29500)
  run = Mock()
  monkeypatch.setattr(launcher, "_run_local", run.local)
  monkeypatch.setattr(launcher, "_run_ray", run.ray)
  args = _args(ulysses=2)
  args.launcher = "local"
  assert launcher.maybe_launch_parallel(args, []) is True
  assert run.mock_calls == [call.local([], 2, 29500)]


@pytest.mark.parametrize("launcher_name", ["local", "ray"])
def test_launcher_receives_rank_count_and_argv(launcher_name, monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
  monkeypatch.setattr(launcher, "_free_port", lambda: 29500)
  run = Mock()
  monkeypatch.setattr(launcher, "_run_local", run.local)
  monkeypatch.setattr(launcher, "_run_ray", run.ray)
  argv = ["--parallel-params", "tp=2,local_weight_shards=true", "--launcher", launcher_name]
  args = cli_utils.maybe_postprocess_args(parser.parse_args(argv))
  assert launcher.maybe_launch_parallel(args, argv) is True
  assert run.mock_calls == [getattr(call, launcher_name)(argv, 2, 29500)]


@pytest.mark.parametrize("launcher_name", ["auto", "local"])
def test_ascend_launch_preserves_visible_npus_and_rank(launcher_name, monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,5")
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
  monkeypatch.setattr(NPUPlatform, "device_count", staticmethod(lambda: 2))
  monkeypatch.setattr(launcher, "current_platform", NPUPlatform())
  monkeypatch.setattr(launcher, "_free_port", lambda: 29500)
  spawn = Mock(return_value=Mock(poll=Mock(return_value=0)))
  monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
  run_ray = Mock()
  monkeypatch.setattr(launcher, "_run_ray", run_ray)
  argv = ["--parallel-config", "ulysses=2", "--launcher", launcher_name]
  args = cli_utils.maybe_postprocess_args(parser.parse_args(argv))

  assert launcher.maybe_launch_parallel(args, argv) is True
  assert spawn.call_count == 2
  for rank, spawn_call in enumerate(spawn.call_args_list):
    assert spawn_call.args[0][1:] == ["-m", "cache_dit.generate", *argv]
    env = spawn_call.kwargs["env"]
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "3,5"
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["RANK"] == env["LOCAL_RANK"] == str(rank)
    assert env["WORLD_SIZE"] == env["LOCAL_WORLD_SIZE"] == "2"
  run_ray.assert_not_called()


def test_ascend_launch_checks_runtime_device_count(monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,5")
  monkeypatch.setattr(NPUPlatform, "device_count", staticmethod(lambda: 1))
  monkeypatch.setattr(launcher, "current_platform", NPUPlatform())

  with pytest.raises(
      ValueError,
      match=r"multiply to 2, but only 1 NPU\(s\) are visible; expose at least 2 devices through "
      r"ASCEND_RT_VISIBLE_DEVICES"):
    launcher.maybe_launch_parallel(_args(), [])


def test_ascend_launch_rejects_explicit_multi_rank_ray(monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  monkeypatch.setattr(launcher, "current_platform", NPUPlatform())
  args = _args()
  args.launcher = "ray"
  with pytest.raises(ValueError, match="--launcher ray does not support multi-NPU"):
    launcher.maybe_launch_parallel(args, [])


def test_local_launch_reaps_worker_when_spawn_fails(monkeypatch):
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
  worker = Mock(poll=Mock(return_value=None))
  spawn = Mock(side_effect=[worker, OSError("cannot spawn second worker")])
  monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
  with pytest.raises(OSError, match="cannot spawn second worker"):
    launcher._run_local([], 2, 29500)
  worker.terminate.assert_called_once()
  worker.wait.assert_called_once()


def test_cli_accepts_auto_launcher():
  assert parser.parse_args(["--launcher", "auto"]).launcher == "auto"


def test_cli_rejects_an_unknown_launcher():
  with pytest.raises(SystemExit):
    parser.parse_args(["--launcher", "slurm"])


def test_free_port_never_repeats_a_recent_port(monkeypatch):
  monkeypatch.setattr(launcher, "_RECENT_PORTS", [])
  ports = [launcher._free_port() for _ in range(24)]
  assert len(set(ports)) == len(ports)
  assert all(port > 0 for port in ports)


@pytest.mark.parametrize("message, expected", [
  ("torch.distributed.DistNetworkError: The server socket has failed to listen on any local network "
   "address. port: 43201, useIpv6: false, code: -98, name: EADDRINUSE, message: address already in "
   "use", True),
  ("Rank 0 exited with code 1 while loading the model", False),
])
def test_rendezvous_collision_detection(message, expected):
  assert launcher._is_rendezvous_collision(message) is expected


def test_launcher_retries_a_lost_rendezvous_port(monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
  ports = iter([29500, 29501])
  monkeypatch.setattr(launcher, "_free_port", lambda: next(ports))
  attempts = []

  def _run_ray(argv, world_size, port):
    attempts.append(port)
    if len(attempts) == 1:
      raise launcher._RendezvousCollision("name: EADDRINUSE")

  monkeypatch.setattr(launcher, "_run_ray", _run_ray)
  assert launcher.maybe_launch_parallel(_args(ulysses=2), []) is True
  assert attempts == [29500, 29501]


def test_launcher_gives_up_after_repeated_rendezvous_collisions(monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
  ports = iter([29500, 29501, 29502])
  monkeypatch.setattr(launcher, "_free_port", lambda: next(ports))

  def _run_ray(argv, world_size, port):
    raise launcher._RendezvousCollision("name: EADDRINUSE")

  monkeypatch.setattr(launcher, "_run_ray", _run_ray)
  with pytest.raises(SystemExit, match="stayed occupied"):
    launcher.maybe_launch_parallel(_args(ulysses=2), [])


@pytest.mark.parametrize("launcher_name, target", [
  ("local", "local"),
  ("ray", "ray"),
  ("auto", "ray"),
])
def test_tp_overlap_shares_visible_devices_across_launchers(launcher_name, target, monkeypatch):
  monkeypatch.delenv("WORLD_SIZE", raising=False)
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
  monkeypatch.setattr(launcher, "_free_port", lambda: 29500)
  run = Mock()
  monkeypatch.setattr(launcher, "_run_local", run.local)
  monkeypatch.setattr(launcher, "_run_ray", run.ray)
  argv = ["--parallel-config", "tp=2,tp_overlap=true", "--launcher", launcher_name]
  args = cli_utils.maybe_postprocess_args(parser.parse_args(argv))
  assert launcher.maybe_launch_parallel(args, argv) is True
  assert run.mock_calls == [getattr(call, target)(argv, 2, 29500, share_visible_devices=True)]


def test_run_local_and_ray_share_cuda_visible_devices_when_requested(monkeypatch):
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
  seen_local: list[tuple[str, str]] = []
  proc = Mock(poll=Mock(return_value=0), wait=Mock(return_value=0))
  monkeypatch.setattr(
    launcher.subprocess,
    "Popen",
    lambda _cmd, env: seen_local.append((env["RANK"], env["CUDA_VISIBLE_DEVICES"])) or proc,
  )
  launcher._run_local([], 2, 29500, share_visible_devices=False)
  assert seen_local == [("0", "4"), ("1", "5")]
  seen_local.clear()
  launcher._run_local([], 2, 29500, share_visible_devices=True)
  assert seen_local == [("0", "4,5"), ("1", "4,5")]

  seen_ray_envs: list[dict[str, str]] = []
  seen_devices: list[torch.device] = []
  seen_ranks: list[int] = []

  class _FakeRemoteFn:

    def __init__(self, fn):
      self.fn = fn

    def options(self, *, runtime_env):
      seen_ray_envs.append(runtime_env["env_vars"])
      return SimpleNamespace(remote=self._remote)

    def _remote(self, rank):
      self.fn(rank)
      return rank

  assigned_gpus = iter((["4"], ["5"]))
  fake_ray = SimpleNamespace(
    init=Mock(),
    shutdown=Mock(),
    is_initialized=lambda: True,
    cluster_resources=lambda: {"GPU": 2},
    remote=lambda **_kw: (lambda fn: _FakeRemoteFn(fn)),
    get=lambda tasks: tasks,
    get_gpu_ids=lambda: next(assigned_gpus),
  )
  monkeypatch.setitem(__import__("sys").modules, "ray", fake_ray)
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "set_device", seen_devices.append)
  monkeypatch.setattr(launcher, "_run_rank_in_process", lambda rank, _argv: seen_ranks.append(rank))
  launcher._run_ray([], 2, 29500, share_visible_devices=True)
  assert [env.get("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES") for env in seen_ray_envs] == [
    "1",
    "1",
  ]
  assert seen_devices == [torch.device("cuda", 0), torch.device("cuda", 1)]
  assert seen_ranks == [0, 1]


# Regression guards for auto_precision CLI help and the streaming replay rejection message.
# Pure CPU: argparse help text plus a config-level validation with is_supported monkeypatched.


def test_quantize_help_lists_auto_precision_and_core_keys():
  help_text = parser.format_help()
  core_keys = (
    "quant_type",
    "backend",
    "exclude_layers",
    "regional_quantize",
    "per_tensor_fallback",
    "fp8_fused_mlp",
    "fp4_fused_mlp",
    "precision_plan",
    "observer",
    "fp4_kwargs",
    "auto_precision",
  )
  for key in core_keys:
    assert key in help_text, f"missing {key} in --quantize-config help"
  for phrase in ("fixed_role", "replay", "plan_path", "budget_ratio", "high_quant_type",
                 "budget_scope", "Python-only", "--launch-config"):
    assert phrase in help_text, f"missing {phrase} in --quantize-config help"


def test_streaming_replay_auto_precision_error_points_to_auto_precision_plan(monkeypatch):
  from cache_dit.quantization import QuantizeConfig
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.streaming.runner import _validate_streaming_config

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))

  def build(auto_precision):
    return QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          exclude_layers=[],
                          auto_precision=auto_precision)

  with pytest.raises(ValueError) as replay:
    _validate_streaming_config(build({"policy": "replay", "plan_path": "plan.json"}))
  replay_message = str(replay.value)
  assert "does not replay a plan from --quantize-config" in replay_message
  assert "--auto-precision-plan" in replay_message
  assert "--quantize-config" in replay_message

  with pytest.raises(ValueError) as fixed:
    _validate_streaming_config(
      build({
        "policy": "fixed_role",
        "high_quant_type": "bf16",
        "budget_ratio": 0.25
      }))
  fixed_message = str(fixed.value)
  assert "does not run live auto_precision calibration" in fixed_message
  assert "--auto-precision-plan" in fixed_message
  assert "non-streaming" in fixed_message
