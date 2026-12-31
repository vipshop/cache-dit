from argparse import Namespace
from types import SimpleNamespace

import torch
from PIL import Image

from cache_dit.cli import registers as model_registers
from cache_dit.cli.registers import ModelAdapter
from cache_dit.cli.registers import ModelConfig
from cache_dit.cli.registers import ModelInput
from cache_dit.cli.registers import TaskType
from cache_dit.cli.utils import get_args
from cache_dit.cli.utils import maybe_postprocess_args


def test_examples_cli_accepts_warmup_seed() -> None:
  parser = get_args(parse=False)

  args = maybe_postprocess_args(parser.parse_args(["--warmup-seed", "123"]))

  assert args.warmup_seed == 123


def test_examples_cli_accepts_warmup_prompt() -> None:
  parser = get_args(parse=False)

  args = maybe_postprocess_args(parser.parse_args(["--warmup-prompt", "warmup text"]))

  assert args.warmup_prompt == "warmup text"


def test_example_new_generator_uses_warmup_seed_only_for_warmup(monkeypatch, ) -> None:
  monkeypatch.setattr(model_registers, "maybe_init_distributed", lambda _args: (0, "cpu"))
  monkeypatch.setattr(model_registers, "get_rank_device", lambda: (0, torch.device("cpu")))
  args = Namespace(generator_device=None, seed=11, warmup_seed=23)
  model = ModelAdapter(args=args, input_data=ModelInput(seed=7))

  warmup_kwargs = model.new_generator({}, args, warmup=True)
  inference_kwargs = model.new_generator({}, args, warmup=False)

  assert warmup_kwargs["generator"].initial_seed() == 23
  assert inference_kwargs["generator"].initial_seed() == 11


def test_example_new_generator_warmup_falls_back_to_regular_seed_when_unset(monkeypatch, ) -> None:
  monkeypatch.setattr(model_registers, "maybe_init_distributed", lambda _args: (0, "cpu"))
  monkeypatch.setattr(model_registers, "get_rank_device", lambda: (0, torch.device("cpu")))
  args = Namespace(generator_device=None, seed=11, warmup_seed=None)
  model = ModelAdapter(args=args, input_data=ModelInput(seed=7))

  warmup_kwargs = model.new_generator({}, args, warmup=True)

  assert warmup_kwargs["generator"].initial_seed() == 11


def test_example_run_uses_warmup_prompt_only_for_warmup(monkeypatch) -> None:
  parser = get_args(parse=False)
  args = maybe_postprocess_args(
    parser.parse_args([
      "--prompt",
      "formal prompt",
      "--warmup-prompt",
      "warmup prompt",
      "--warmup",
      "1",
      "--repeat",
      "1",
    ]))
  args.track_memory = False
  args.profile = False
  args.cache_summary = False
  args.model = None

  class _DummyPipe:

    def __init__(self):
      self.prompts = []

    def set_progress_bar_config(self, **_kwargs) -> None:
      return None

    def __call__(self, **kwargs):
      self.prompts.append(kwargs["prompt"])
      return Namespace(images=[Image.new("RGB", (1, 1))])

  pipe = _DummyPipe()

  monkeypatch.setattr(model_registers, "maybe_init_distributed", lambda _args: (1, "cpu"))
  monkeypatch.setattr(model_registers, "get_rank_device", lambda: (1, torch.device("cpu")))
  monkeypatch.setattr(model_registers, "maybe_apply_optimization",
                      lambda _args, _pipe, **_kwargs: _pipe)
  monkeypatch.setattr(model_registers, "maybe_destroy_distributed", lambda: None)
  monkeypatch.setattr(model_registers, "strify", lambda _args, _pipe: "test")

  init_config = ModelConfig(
    task_type=TaskType.T2I,
    model_name_or_path="dummy",
    pipeline_class=None,
  )
  monkeypatch.setattr(init_config, "get_pipe", lambda _args: pipe)

  model = ModelAdapter(
    args=args,
    init_config=init_config,
    input_data=ModelInput(prompt="default prompt", num_inference_steps=2),
  )

  model.run()

  assert pipe.prompts == ["warmup prompt", "formal prompt"]


def test_example_init_config_summary_includes_warmup_overrides() -> None:
  init_config = ModelConfig(
    task_type=TaskType.T2I,
    model_name_or_path="dummy-model",
    pipeline_class=None,
  )
  args = Namespace(
    model_path=None,
    warmup_seed=23,
    warmup_prompt="warmup prompt",
  )

  summary = init_config.summary(args)

  assert "- Warmup Seed: 23" in summary
  assert "- Warmup Prompt: warmup prompt" in summary


def test_example_input_data_defaults_generator_to_rank_accelerator(monkeypatch) -> None:
  monkeypatch.setattr(model_registers, "get_rank_device", lambda: (0, torch.device("cuda", 0)))

  data = ModelInput(prompt="x")

  assert data.resolved_gen_device() == "cuda:0"


def test_example_input_data_keeps_explicit_generator_device(monkeypatch) -> None:
  monkeypatch.setattr(model_registers, "get_rank_device", lambda: (0, torch.device("cuda", 0)))

  data = ModelInput(prompt="x", gen_device="cpu")

  assert data.resolved_gen_device() == "cpu"


def test_example_input_data_falls_back_to_cpu_on_non_cuda_accelerator(monkeypatch) -> None:
  # A bare device stand-in: `torch.device("npu")` only parses when torch_npu is installed.
  monkeypatch.setattr(model_registers, "get_rank_device", lambda: (0, SimpleNamespace(type="npu")))

  data = ModelInput(prompt="x")

  assert data.resolved_gen_device() == "cpu"


def _free_tcp_port() -> int:
  """Bind an ephemeral loopback port and release it for a launcher run."""
  import socket

  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return sock.getsockname()[1]


def test_terminate_pending_escalates_to_sigkill_when_sigterm_is_ignored() -> None:
  """A worker that ignores SIGTERM must be SIGKILLed once the grace window expires.

  `subprocess.Popen` starts the child, but its signal handler is only installed after the
  interpreter boots, so the test waits for the child to print `ready` before calling the helper:
  without that handshake the SIGTERM could land before `SIG_IGN` is in place and the test would
  not exercise the escalation at all.
  """
  import subprocess
  import sys
  import time

  from cache_dit.cli.ray import _terminate_pending

  proc = subprocess.Popen([
    sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "print('ready', flush=True); time.sleep(60)"
  ],
                          stdout=subprocess.PIPE,
                          text=True)
  try:
    assert proc.stdout.readline().strip() == "ready"

    started = time.monotonic()
    _terminate_pending([(0, proc)], grace_seconds=0.5)
    elapsed = time.monotonic() - started

    assert proc.poll() is not None, "the SIGTERM-ignoring worker was not reaped"
    assert proc.returncode == -9, f"expected SIGKILL, got {proc.returncode}"
    assert elapsed < 5.0, f"the escalation took {elapsed:.1f}s"
  finally:
    if proc.poll() is None:
      proc.kill()
      proc.wait()


def test_terminate_pending_terminates_cooperative_processes_within_grace() -> None:
  """A worker with the default SIGTERM handler exits inside the grace window, without SIGKILL."""
  import subprocess
  import sys

  from cache_dit.cli.ray import _terminate_pending

  proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
  try:
    _terminate_pending([(1, proc)], grace_seconds=5.0)

    assert proc.poll() is not None, "the worker was not reaped"
    assert proc.returncode == -15, f"expected SIGTERM, got {proc.returncode}"
  finally:
    if proc.poll() is None:
      proc.kill()
      proc.wait()


def test_run_local_success_path_is_unchanged(tmp_path, monkeypatch) -> None:
  """A launch whose single rank exits 0 must return normally, exactly as before the watchdog."""
  from cache_dit.cli import ray

  (tmp_path / "ok_worker.py").write_text("import time; time.sleep(0.2)\n")
  monkeypatch.setenv("PYTHONPATH", str(tmp_path))
  # The launcher names a GPU per rank from the visible devices; the worker here is a pure CPU
  # script, so a fake id in the child's CUDA_VISIBLE_DEVICES never touches real hardware.
  monkeypatch.setattr(ray, "_visible_devices", lambda: ["0"])

  ray._run_local([], world_size=1, port=_free_tcp_port(), module="ok_worker")


def test_run_local_recovers_when_a_rank_ignores_sigterm(tmp_path, monkeypatch) -> None:
  """One rank failing while another ignores SIGTERM must still end the launcher.

  Rank 0 exits 1 only after rank 1 has confirmed (through the ready file) that its `SIG_IGN`
  handler is installed, so the launcher's shutdown path is guaranteed to meet a worker that
  SIGTERM cannot stop. The rank 1 worker sleeps a bounded 20s so even the unfixed launcher
  cannot leak it past that point. A spy on the shutdown helper additionally pins that the
  launcher forwards the module's grace constant, without relying on wall-clock margins: hard-
  coding the grace period inside `_run_local` must fail this test.
  """
  import threading

  from cache_dit.cli import ray

  ready_file = tmp_path / "ready"
  (tmp_path / "rank_worker.py").write_text(
    "import os, signal, sys, time\n"
    "if int(os.environ['LOCAL_RANK']) == 0:\n"
    "    for _ in range(100):\n"
    "        if os.path.exists(os.environ['LAUNCH_READY_FILE']):\n"
    "            break\n"
    "        time.sleep(0.05)\n"
    "    sys.exit(1)\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "open(os.environ['LAUNCH_READY_FILE'], 'w').close()\n"
    "time.sleep(20)\n")
  monkeypatch.setenv("PYTHONPATH", str(tmp_path))
  monkeypatch.setenv("LAUNCH_READY_FILE", str(ready_file))
  monkeypatch.setattr(ray, "_visible_devices", lambda: ["0", "1"])
  grace_seconds = 0.5
  monkeypatch.setattr(ray, "_LOCAL_EXIT_GRACE_SECONDS", grace_seconds, raising=False)
  orig_terminate = ray._terminate_pending
  received_grace = []

  def spy_terminate_pending(*args, **kwargs):
    received_grace.append(kwargs.get("grace_seconds"))
    return orig_terminate(*args, **kwargs)

  monkeypatch.setattr(ray, "_terminate_pending", spy_terminate_pending)

  outcome = {}

  def target() -> None:
    try:
      ray._run_local([], world_size=2, port=_free_tcp_port(), module="rank_worker")
      outcome["error"] = None
    except BaseException as error:
      outcome["error"] = error

  thread = threading.Thread(target=target, daemon=True)
  thread.start()
  thread.join(timeout=12)

  assert not thread.is_alive(), "the launcher stayed stuck shutting down a SIGTERM-ignoring rank"
  assert received_grace == [
    grace_seconds
  ], (f"the launcher did not forward the grace constant: {received_grace}")
  assert isinstance(outcome["error"], SystemExit), repr(outcome["error"])
  assert "rank 0" in str(outcome["error"])
