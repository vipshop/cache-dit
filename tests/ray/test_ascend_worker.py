"""Exercise Ray NPU scheduling and worker binding without accelerator hardware."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from diffusers import DiffusionPipeline

ray = pytest.importorskip("ray")

from cache_dit import DBCacheConfig, ParallelismConfig, QuantizeConfig  # noqa: E402
from cache_dit.quantization import mindiesd  # noqa: E402
from cache_dit.ray import worker  # noqa: E402
from cache_dit.ray.engine import RayPipelineEngine  # noqa: E402
from cache_dit.ray.tree import RayGeneratorSpec  # noqa: E402


class ToyPipeline(DiffusionPipeline):

  def __init__(self, transformer, vae):
    super().__init__()
    self.register_modules(transformer=transformer, vae=vae)


@pytest.fixture
def fake_ray(monkeypatch):
  """Mock Ray to exercise the driver's scheduling and actor lifecycle."""
  actor = Mock()
  remote_worker = Mock()
  remote_worker.options.return_value.remote.return_value = actor
  methods = {
    "is_initialized": Mock(return_value=False),
    "init": Mock(),
    "shutdown": Mock(),
    "cluster_resources": Mock(return_value={"NPU": 1}),
    "available_resources": Mock(return_value={"NPU": 1}),
    "remote": Mock(return_value=remote_worker),
    "get": Mock(side_effect=lambda refs: refs),
    "put": Mock(),
    "kill": Mock(),
  }
  for name, method in methods.items():
    monkeypatch.setattr(ray, name, method)
  return SimpleNamespace(actor=actor, remote_worker=remote_worker, **methods)


@pytest.fixture
def npu_config():
  """Use the same single-NPU resource option as the serving CLI."""
  return ParallelismConfig(
    use_ray=True,
    ray_allow_single_worker=True,
    ray_worker_options={"resources": {
      "NPU": 1
    }},
    ray_transfer_fn=lambda: None,
  )


def test_pipeline_requests_one_npu(fake_ray, npu_config):
  """Reserve the NPU resource through the pipeline factory path."""
  engine = RayPipelineEngine(None, npu_config)
  fake_ray.remote_worker.options.assert_called_once_with(resources={"NPU": 1})
  assert engine.world_size == 1
  engine.shutdown()
  engine.shutdown()
  fake_ray.kill.assert_called_once_with(fake_ray.actor)
  fake_ray.shutdown.assert_called_once()


def test_pipeline_defaults_to_cuda_resources(fake_ray, npu_config):
  """Preserve GPU resource requests for existing Ray pipeline callers."""
  npu_config.ray_worker_options = {}
  fake_ray.cluster_resources.return_value = {"GPU": 1}
  engine = RayPipelineEngine(None, npu_config)
  fake_ray.remote_worker.options.assert_called_once_with(num_gpus=1)
  fake_ray.available_resources.assert_not_called()
  engine.shutdown()


def test_pipeline_object_store_transfer_reserves_one_npu(fake_ray, npu_config):
  """Use the NPU resource even when loading a serialized pipeline."""
  npu_config.ray_transfer_fn = None
  npu_config.ray_transfer_backend = "object_store"
  pipe = SimpleNamespace(transformer=None, components={})

  engine = RayPipelineEngine(pipe, npu_config)

  fake_ray.remote_worker.options.assert_called_once_with(resources={"NPU": 1})
  fake_ray.put.assert_called_once_with(pipe)
  fake_ray.actor.load_pipeline.remote.assert_called_once_with(fake_ray.put.return_value)
  engine.shutdown()


@pytest.mark.parametrize(
  ("total", "available", "message"),
  [(0, 0, "no NPU resources"), (1, 0, "NPU resources are in use")],
)
def test_pipeline_fails_before_starting_actors(fake_ray, npu_config, total, available, message):
  """Report missing and occupied NPU resources before actor creation."""
  fake_ray.cluster_resources.return_value = {"NPU": total}
  fake_ray.available_resources.return_value = {"NPU": available}
  with pytest.raises(ValueError, match=message):
    RayPipelineEngine(None, npu_config)
  fake_ray.remote.assert_not_called()
  fake_ray.shutdown.assert_called_once()


@pytest.mark.parametrize("failed_call", [1, 3], ids=["constructor", "model-load"])
def test_pipeline_kills_actor_after_startup_failure(fake_ray, npu_config, failed_call):
  """Release the actor after a failure without stopping an existing Ray cluster."""
  fake_ray.is_initialized.return_value = True
  results = [None, None, None]
  results[failed_call - 1] = RuntimeError("startup failure")
  fake_ray.get.side_effect = results
  with pytest.raises(RuntimeError, match="startup failure"):
    RayPipelineEngine(None, npu_config)
  fake_ray.kill.assert_called_once_with(fake_ray.actor)
  fake_ray.shutdown.assert_not_called()


@pytest.mark.parametrize(("assigned", "visible"), [([], "5"), (["5"], "0,5"), (["5"], None)])
def test_worker_rejects_missing_or_unisolated_assignment(monkeypatch, assigned, visible):
  """Reject any worker without a single, isolated Ray assignment."""
  runtime = SimpleNamespace(get_accelerator_ids=lambda: {"NPU": assigned})
  monkeypatch.setattr(ray, "get_runtime_context", lambda: runtime)
  if visible is None:
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
  else:
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible)
  with pytest.raises(RuntimeError, match="Expected one Ray-assigned NPU"):
    worker._bind_ray_npu()


def test_worker_binds_local_npu_index_without_process_group(monkeypatch, npu_config):
  """Translate a nonzero Ray node assignment to local device zero."""
  runtime = SimpleNamespace(get_accelerator_ids=lambda: {"NPU": ["5"]})
  monkeypatch.setattr(ray, "get_runtime_context", lambda: runtime)
  monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "5")
  monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
  set_device = Mock()
  npu = SimpleNamespace(
    is_available=lambda: True,
    current_device=lambda: 0,
    device_count=lambda: 1,
    set_device=set_device,
  )
  device = SimpleNamespace(type="npu", index=0)
  make_device = Mock(return_value=device)
  init_process_group = Mock()
  monkeypatch.setattr(torch, "npu", npu, raising=False)
  real_device = torch.device
  monkeypatch.setattr(
    torch, "device", lambda kind, *index: make_device(kind, *index)
    if kind == "npu" else real_device(kind, *index))
  monkeypatch.setattr(worker, "init_worker_process_group", init_process_group)

  actor = worker.DiTPipelineWorker(0, 1, npu_config, None, None, 0)

  set_device.assert_called_once_with(0)
  make_device.assert_called_once_with("npu", 0)
  assert actor.device is device
  assert actor._npu_id == "5"
  init_process_group.assert_not_called()
  assert RayGeneratorSpec(seed=7).materialize(device).device.type == "cpu"


def test_worker_reports_unavailable_npu_runtime(monkeypatch):
  """Identify a Ray-assigned device that torch_npu cannot use."""
  runtime = SimpleNamespace(get_accelerator_ids=lambda: {"NPU": ["0"]})
  monkeypatch.setattr(ray, "get_runtime_context", lambda: runtime)
  monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
  monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
  monkeypatch.setattr(worker.NPUPlatform, "device_count", lambda: 0)

  with pytest.raises(RuntimeError, match="Expected one worker-local NPU"):
    worker._bind_ray_npu()


@pytest.mark.parametrize("cache", [False, True], ids=["no-cache", "dbcache"])
def test_pipeline_quantizes_once_after_binding_and_cache(monkeypatch, npu_config, cache):
  device = torch.device("cpu")
  bind = Mock(return_value=(device, "5"))
  runtime = Mock(side_effect=lambda: bind.assert_called_once_with())
  monkeypatch.setattr(worker, "_bind_ray_npu", bind)
  monkeypatch.setattr(mindiesd, "require_mindiesd_runtime", runtime)
  monkeypatch.setattr(worker.DiTPipelineWorker, "device_info", lambda self: {})
  transformer = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
  vae = torch.nn.Linear(2, 2)
  transformer_move = Mock(wraps=transformer.to)
  vae_move = Mock(wraps=vae.to)
  monkeypatch.setattr(transformer, "to", transformer_move)
  monkeypatch.setattr(vae, "to", vae_move)
  pipe = ToyPipeline(transformer, vae)
  cache_context = {"cache_config": DBCacheConfig()} if cache else None

  def apply_cache(current_pipe, **kwargs):
    assert current_pipe is pipe
    assert kwargs["cache_config"] == cache_context["cache_config"]
    assert kwargs["quantize_config"] is None
    return current_pipe

  setup_cache = Mock(side_effect=apply_cache)
  monkeypatch.setattr("cache_dit.caching.cache_interface._enable_cache_impl", setup_cache)

  def quantize(module, config):
    assert module is transformer
    assert config.quant_type == "w8a8_npu"
    assert setup_cache.call_count == int(cache)
    transformer_move.assert_not_called()
    vae_move.assert_not_called()
    return module

  convert = Mock(side_effect=quantize)
  monkeypatch.setattr(mindiesd, "quantize_mindiesd", convert)
  config = QuantizeConfig(quant_type="w8a8_npu")
  actor = worker.DiTPipelineWorker(0, 1, npu_config, cache_context, config, 0)
  runtime.assert_called_once_with()

  actor.load_pipeline_with_init_fn(lambda: pipe, cache_context, config)

  convert.assert_called_once()
  transformer_move.assert_not_called()
  vae_move.assert_called_once_with(device)
