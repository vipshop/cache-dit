import os
import threading
from types import SimpleNamespace

import pytest
from PIL import Image

from comfyui import runtime as runtime_module


class _FakeEngine:
  world_size = 1

  def cache_stats(self, logging=False):
    del logging
    return [
      {
        "accumulated_cached_steps": 2,
        "accumulated_executed_steps": 4
      },
      {
        "accumulated_cached_steps": 1,
        "accumulated_executed_steps": 4
      },
    ]


class _FakePipe:
  _cache_dit_ray_pipeline_engine = _FakeEngine()


class _FakeMapper:
  task = SimpleNamespace(name="T2I")

  def __init__(self, model, name):
    self.model = model
    self.name = name

  def map(self, data, images=None, mask=None):
    del images, mask
    return {"prompt": data["prompt"]}, int(data.get("seed", 0)), "8x8"


class _FakeAdapter:

  def __init__(self):
    self.pipe = _FakePipe()
    self.input_kwargs = {"prompt": "warmup"}
    self.closed = 0
    self.inferred = 0

  def setup(self):
    pass

  def warmup(self):
    pass

  def infer(self, kwargs=None, seed=None):
    del kwargs, seed
    self.inferred += 1
    return {"image": Image.new("RGB", (8, 8), "blue")}

  def output_from_output(self, output):
    return SimpleNamespace(image=output["image"], video=None, audio=None)

  def close(self):
    self.closed += 1


@pytest.fixture
def fake_runtime(monkeypatch):
  adapters = []

  def make_adapter(args, task):
    del args, task
    adapter = _FakeAdapter()
    adapters.append(adapter)
    return adapter

  monkeypatch.setattr("cache_dit.cli.ray_pipeline.prepare_ray_model", make_adapter)
  monkeypatch.setattr("cache_dit.cli.serve.mapping.RequestMapper", _FakeMapper)
  monkeypatch.setattr("cache_dit.quantization.svdquant.deferred.few_shot_ready", lambda pipe: True)
  manager = runtime_module.RuntimeManager()
  args = SimpleNamespace(
    model="flux",
    task_type="T2I",
    served_model_name="flux",
    cache_params={
      "type": "dbcache",
      "residual_diff_threshold": "0.12"
    },
    output_dir="/tmp",
  )
  return manager, args, adapters


def test_runtime_reuses_and_infers(fake_runtime):
  manager, args, adapters = fake_runtime
  first = manager.acquire(args)
  second = manager.acquire(args)
  assert first is second
  assert len(adapters) == 1
  output, stats, metadata = first.infer({"prompt": "cat", "seed": 1})
  assert output.image.size == (8, 8)
  assert stats[0]["accumulated_cached_steps"] == 2
  assert metadata["size"] == "8x8"
  assert manager.status()["cache_steps"] == 2
  assert manager.status()["cache_steps_by_rank"] == [2, 1]


def test_runtime_reloads_on_recipe_change_and_closes(fake_runtime):
  manager, args, adapters = fake_runtime
  first = manager.acquire(args)
  args.cache_params = {"type": "dbcache", "residual_diff_threshold": "0.2"}
  second = manager.acquire(args)
  assert first is not second
  assert len(adapters) == 2
  assert adapters[0].closed == 1
  assert manager.unload() is True
  assert adapters[1].closed == 1
  assert manager.status()["state"] == "UNINITIALIZED"


def test_runtime_removes_comfyui_allocator_env(fake_runtime, monkeypatch):
  manager, args, _ = fake_runtime
  monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")
  manager.acquire(args)
  assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ


def test_status_visible_and_unload_rejected_while_starting(fake_runtime):
  manager, args, _ = fake_runtime
  runtime = runtime_module.ModelRuntime(args)
  runtime.state = "STARTING"
  manager._runtime = runtime
  assert manager.status()["state"] == "STARTING"
  assert manager.unload() is False


def test_ensure_steps_rebuilds_non_fixed_runtime(fake_runtime, monkeypatch):
  manager, args, _ = fake_runtime
  runtime = runtime_module.ModelRuntime(args)
  runtime.mapper = SimpleNamespace(native_steps=50, locked_steps=None)
  runtime.state = "READY"
  manager._runtime = runtime
  captured = {}

  def fake_acquire(new_args):
    captured["args"] = new_args
    return "rebuilt"

  monkeypatch.setattr(manager, "acquire", fake_acquire)
  assert manager.ensure_steps(runtime, 30) == "rebuilt"
  assert captured["args"].num_inference_steps == 30


def test_ensure_steps_reuses_matching_current_runtime(fake_runtime):
  manager, args, _ = fake_runtime
  runtime = runtime_module.ModelRuntime(args)
  runtime.mapper = SimpleNamespace(native_steps=50, locked_steps=None)
  runtime.state = "READY"
  current = runtime_module.ModelRuntime(args)
  current.mapper = SimpleNamespace(native_steps=30, locked_steps=None)
  current.state = "READY"
  manager._runtime = current
  assert manager.ensure_steps(runtime, 30) is current


def test_ensure_steps_keeps_fixed_step_runtime(fake_runtime):
  manager, args, _ = fake_runtime
  runtime = runtime_module.ModelRuntime(args)
  runtime.mapper = SimpleNamespace(native_steps=6, locked_steps=6)
  runtime.state = "READY"
  manager._runtime = runtime
  assert manager.ensure_steps(runtime, 7) is runtime


def test_ensure_steps_rejects_closed_handle(fake_runtime):
  manager, args, _ = fake_runtime
  stale = runtime_module.ModelRuntime(args)
  stale.mapper = SimpleNamespace(native_steps=50, locked_steps=None)
  stale.state = "CLOSED"
  manager._runtime = None
  with pytest.raises(runtime_module.RuntimeFailure, match="stale"):
    manager.ensure_steps(stale, 50)


def test_ensure_steps_rejects_different_model_same_steps(fake_runtime):
  manager, args, _ = fake_runtime
  old = runtime_module.ModelRuntime(args)
  old.mapper = SimpleNamespace(native_steps=8, locked_steps=None)
  old.state = "READY"
  new_args = SimpleNamespace(**vars(args))
  new_args.model = "qwen_image_21_turbo"
  current = runtime_module.ModelRuntime(new_args)
  current.mapper = SimpleNamespace(native_steps=8, locked_steps=None)
  current.state = "READY"
  manager._runtime = current
  with pytest.raises(runtime_module.RuntimeFailure, match="replaced"):
    manager.ensure_steps(old, 8)


def test_status_not_blocked_during_slow_start(fake_runtime, monkeypatch):
  manager, args, _ = fake_runtime
  entered = threading.Event()
  release = threading.Event()

  class SlowAdapter(_FakeAdapter):

    def setup(self):
      entered.set()
      assert release.wait(5)

  def make_slow(_args, _task):
    return SlowAdapter()

  monkeypatch.setattr("cache_dit.cli.ray_pipeline.prepare_ray_model", make_slow)
  result = {}
  worker = threading.Thread(target=lambda: result.setdefault("runtime", manager.acquire(args)))
  worker.start()
  assert entered.wait(2)
  assert manager.status()["state"] == "STARTING"
  assert manager.unload() is False
  release.set()
  worker.join(5)
  assert not worker.is_alive()
  assert result["runtime"].state == "READY"
