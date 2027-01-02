from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
import torch
from diffusers import DiffusionPipeline
from diffusers.models.modeling_utils import ModelMixin

import cache_dit
from cache_dit import ParallelismConfig
from cache_dit.caching.cache_contexts import DBCacheConfig
from cache_dit.metrics import compute_psnr
from cache_dit.quantization import QuantizeConfig
from cache_dit.ray.tree import RayGeneratorSpec

ray = pytest.importorskip("ray")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_BIN = Path(sys.executable)
_DEFAULT_VISIBLE_DEVICES = os.getenv("CACHE_DIT_TEST_RAY_CUDA_VISIBLE_DEVICES", "6,7")
_ENABLE_FLUX_TEST = os.getenv("CACHE_DIT_TEST_RAY_FLUX", "0").lower() == "1"
_DEFAULT_MODEL_SOURCE = os.getenv(
  "FLUX_2_KLEIN_BASE_9B_DIR",
  "/workspace/dev/vipdev/hf_models/FLUX.2-klein-9B",
)
_TEST_OUTPUT_DIR = _REPO_ROOT / ".tmp" / "tests" / "ray_wrapper"


class ToyPipeline(DiffusionPipeline):
  """Minimal DiffusionPipeline-shaped object with a transformer attribute."""

  def __init__(self, transformer: torch.nn.Module) -> None:
    super().__init__()
    self.register_modules(transformer=transformer)

  def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.transformer(hidden_states)


class ToyCompilableTransformer(torch.nn.Module):
  """Tiny transformer that exposes compile_repeated_blocks for Ray compile tests."""

  def __init__(self) -> None:
    super().__init__()
    self.linear = torch.nn.Linear(4, 4)
    self.repeated_blocks_compiled = False
    with torch.no_grad():
      self.linear.weight.copy_(torch.eye(4))
      self.linear.bias.zero_()

  def compile_repeated_blocks(self) -> None:
    """Mark repeated blocks as compiled without invoking torch.compile in unit tests."""

    self.repeated_blocks_compiled = True

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    marker = torch.tensor(float(self.repeated_blocks_compiled), device=hidden_states.device)
    return self.linear(hidden_states) + marker


class ToyExecutionContextTransformer(torch.nn.Module):
  """Tiny transformer that validates Ray worker execution context."""

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if torch.is_inference_mode_enabled():
      raise RuntimeError("Ray worker forward should not run under torch.inference_mode().")
    if torch.is_grad_enabled():
      raise RuntimeError("Ray worker forward should run with gradients disabled.")
    return hidden_states + 1.0


class ToyGeneratorPipeline(DiffusionPipeline):
  """Minimal pipeline that exposes the worker-local generator through random output."""

  def __init__(self, transformer: torch.nn.Module) -> None:
    super().__init__()
    self.register_modules(transformer=transformer)

  def __call__(self, hidden_states: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(hidden_states.shape, generator=generator, device=hidden_states.device)


@pytest.fixture(autouse=True)
def shutdown_ray_runtime():
  yield
  if ray.is_initialized():
    ray.shutdown()


def _toy_transformer() -> torch.nn.Sequential:
  linear = torch.nn.Linear(4, 4)
  with torch.no_grad():
    linear.weight.copy_(torch.eye(4))
    linear.bias.copy_(torch.arange(4, dtype=torch.float32))
  return torch.nn.Sequential(linear, torch.nn.Sigmoid())


def _toy_parallel_config() -> ParallelismConfig:
  return ParallelismConfig(
    ulysses_size=2,
    use_ray=True,
    ray_runtime_env={
      "env_vars": {
        "PYTHONPATH": f"{_REPO_ROOT / 'tests' / 'ray'}:{_REPO_ROOT / 'src'}",
      },
    },
    ray_worker_options={"num_gpus": 0},
    _ray_skip_native_parallelism=True,
  )


def _toy_single_worker_config() -> ParallelismConfig:
  return ParallelismConfig(
    use_ray=True,
    ray_runtime_env={
      "env_vars": {
        "PYTHONPATH": f"{_REPO_ROOT / 'tests' / 'ray'}:{_REPO_ROOT / 'src'}",
      },
    },
    ray_worker_options={"num_gpus": 0},
    ray_allow_single_worker=True,
    _ray_skip_native_parallelism=True,
  )


def _toy_init_fn() -> ToyPipeline:
  """Module-level init-fn for tests; returns a fresh ToyPipeline."""

  return ToyPipeline(_toy_transformer())


def test_ray_auto_precision_preflight_and_callback_warning(tmp_path, caplog, monkeypatch) -> None:
  from cache_dit.caching.cache_interface import _enable_cache_with_ray_impl
  from cache_dit.caching.cache_interface import _validate_ray_quantize_config_serializable
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  plan_path = tmp_path / "plan.json"
  plan_path.write_text("{}", encoding="utf-8")
  replay = QuantizeConfig(backend="cache_dit",
                          quant_type="float8_per_row",
                          auto_precision={"plan_path": str(plan_path)})
  _validate_ray_quantize_config_serializable(replay)
  missing = QuantizeConfig(backend="cache_dit",
                           quant_type="float8_per_row",
                           auto_precision={"plan_path": str(tmp_path / "missing.json")})
  with pytest.raises(ValueError, match="not readable on the Ray driver"):
    _validate_ray_quantize_config_serializable(missing)

  calibration = lambda module=None, model=None: None
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          auto_precision={"calibration_fn": calibration})
  monkeypatch.setattr("cache_dit.ray.enable_ray_parallelism", lambda *args, **kwargs: kwargs)
  with caplog.at_level("WARNING"):
    result = _enable_cache_with_ray_impl(quantize_config=config)
  assert result["quantize_config"].get_auto_precision()["calibration_fn"] is calibration
  assert "auto_precision.calibration_fn is executed symmetrically" in caplog.text


def test_parallelism_config_rejects_short_aliases() -> None:
  """ParallelismConfig should require canonical size field names."""

  with pytest.raises(TypeError):
    ParallelismConfig(ulysses=2)
  with pytest.raises(TypeError):
    ParallelismConfig(ring=2)
  with pytest.raises(TypeError):
    ParallelismConfig(tp=2)


def test_ray_wrapper_transformer_only_toy_model() -> None:
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  transformer = _toy_transformer()
  baseline = transformer(hidden_states)

  returned = cache_dit.enable_cache(transformer, parallelism_config=_toy_parallel_config())

  assert returned is transformer
  assert getattr(transformer, "_cache_dit_ray_enabled", False)
  original_dtype = next(transformer.parameters()).dtype
  assert transformer.to(torch.float64) is transformer
  assert next(transformer.parameters()).dtype == original_dtype
  result = transformer(hidden_states)
  torch.testing.assert_close(result, baseline)

  cache_dit.disable_cache(transformer)
  assert not hasattr(transformer, "_cache_dit_ray_enabled")
  transformer.to(torch.float64)
  assert next(transformer.parameters()).dtype == torch.float64
  transformer.to(original_dtype)
  torch.testing.assert_close(transformer(hidden_states), baseline)


def test_ray_wrapper_pipeline_level_toy_model() -> None:
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  pipe = ToyPipeline(_toy_transformer())
  baseline = pipe(hidden_states)

  returned = cache_dit.enable_cache(pipe, parallelism_config=_toy_parallel_config())

  assert returned is pipe
  assert getattr(pipe, "_cache_dit_ray_pipeline_enabled", False)
  result = pipe(hidden_states)
  torch.testing.assert_close(result, baseline)

  cache_dit.disable_cache(pipe)
  assert not hasattr(pipe, "_cache_dit_ray_pipeline_enabled")
  torch.testing.assert_close(pipe(hidden_states), baseline)


def test_ray_wrapper_single_worker_opt_in_toy_model() -> None:
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  pipe = ToyPipeline(_toy_transformer())
  baseline = pipe(hidden_states)

  cache_dit.enable_cache(pipe, parallelism_config=_toy_single_worker_config())

  assert getattr(pipe, "_cache_dit_ray_pipeline_enabled", False)
  engine = pipe._cache_dit_ray_pipeline_engine
  assert engine.world_size == 1
  assert len(engine._actors) == 1
  torch.testing.assert_close(pipe(hidden_states), baseline)
  cache_dit.disable_cache(pipe)


def test_ray_wrapper_single_worker_requires_opt_in() -> None:
  pipe = ToyPipeline(_toy_transformer())
  config = _toy_single_worker_config()
  config.ray_allow_single_worker = False
  with pytest.raises(ValueError, match="ray_allow_single_worker"):
    cache_dit.enable_cache(pipe, parallelism_config=config)


def test_ray_few_shot_readiness_uses_all_actors() -> None:
  from cache_dit.quantization.svdquant.deferred import few_shot_ready
  from cache_dit.ray.engine import RayPipelineEngine

  actors = [
    SimpleNamespace(few_shot_ready=SimpleNamespace(remote=lambda: "rank0")),
    SimpleNamespace(few_shot_ready=SimpleNamespace(remote=lambda: "rank1")),
  ]
  engine = object.__new__(RayPipelineEngine)
  engine._actors = actors
  driver_pipe = SimpleNamespace(_cache_dit_ray_pipeline_engine=engine)
  with patch("cache_dit.ray.engine.ray.get", side_effect=[[False, True], [True, True]]):
    assert not few_shot_ready(driver_pipe)
    assert few_shot_ready(driver_pipe)


def test_ray_worker_reports_local_few_shot_readiness() -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  worker = object.__new__(RayPipelineWorker)
  worker.pipe = ToyPipeline(_toy_transformer())
  worker.pipe.transformer._svdq_pending_quantization = True
  assert not worker.few_shot_ready()
  del worker.pipe.transformer._svdq_pending_quantization
  assert worker.few_shot_ready()


def test_ray_worker_few_shot_layerwise_only_skips_transformer_move(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  pipe = ToyPipeline(_toy_transformer())
  pipe.register_modules(vae=torch.nn.Linear(2, 2))
  monkeypatch.setattr(
    ToyPipeline,
    "components",
    property(lambda self: {
      "transformer": self.transformer,
      "vae": self.vae
    }),
  )
  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.cache_context_kwargs = None
  worker.quantize_config = SimpleNamespace(svdq_kwargs={
    "smooth_strategy": "few_shot",
    "layerwise_offload": True,
  })
  monkeypatch.setattr("cache_dit.caching.cache_interface._enable_cache_impl",
                      lambda pipe, **kwargs: pipe)
  with (patch.object(pipe.transformer, "to", wraps=pipe.transformer.to) as
        transformer_move, patch.object(pipe.vae, "to", wraps=pipe.vae.to) as vae_move):
    worker.load_pipeline(pipe)
  transformer_move.assert_not_called()
  vae_move.assert_called_once_with(worker.device)


def test_ray_worker_parallelizes_before_component_placement(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  pipe = ToyPipeline(_toy_transformer())
  pipe.register_modules(vae=torch.nn.Linear(2, 2))
  monkeypatch.setattr(
    ToyPipeline,
    "components",
    property(lambda self: {
      "transformer": self.transformer,
      "vae": self.vae
    }),
  )
  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_parallel_config()
  worker.parallelism_config._ray_skip_native_parallelism = False
  worker.cache_context_kwargs = worker.quantize_config = None
  with (patch.object(pipe.transformer, "to", wraps=pipe.transformer.to) as
        transformer_move, patch.object(pipe.vae, "to", wraps=pipe.vae.to) as vae_move):

    def parallelize_first(current_pipe, **kwargs):
      assert kwargs["parallelism_config"] is worker.parallelism_config
      transformer_move.assert_not_called()
      vae_move.assert_not_called()
      return current_pipe

    with patch("cache_dit.caching.cache_interface._enable_cache_impl",
               side_effect=parallelize_first):
      worker.load_pipeline(pipe)
  transformer_move.assert_called_once_with(worker.device)
  vae_move.assert_called_once_with(worker.device)


def test_ray_worker_applies_attention_without_cache_or_parallelism(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  pipe = ToyPipeline(_toy_transformer())
  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.parallelism_config.attention_backend = "ffpa_fp8"
  worker.cache_context_kwargs = worker.quantize_config = None
  with patch("cache_dit.attention.set_attn_backend") as set_backend:
    worker.load_pipeline(pipe)
  set_backend.assert_called_once_with(pipe, "ffpa_fp8")


def test_ray_worker_applies_text_encoder_quantization_inside_worker(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  pipe = ToyPipeline(_toy_transformer())
  pipe.register_modules(text_encoder=torch.nn.Linear(2, 2))
  monkeypatch.setattr(
    ToyPipeline,
    "components",
    property(lambda self: {
      "transformer": self.transformer,
      "text_encoder": self.text_encoder
    }),
  )
  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  quantize_config = SimpleNamespace(quant_type="int8")
  worker.parallelism_config.ray_text_encoder_quantize_config = quantize_config
  worker.cache_context_kwargs = worker.quantize_config = None

  with patch("cache_dit.quantization.components.quantize_text_encoder") as apply:
    worker.load_pipeline(pipe)
  apply.assert_called_once_with(pipe, quantize_config)


@pytest.mark.parametrize("offload_type",
                         ["cpu_offload", "sequential_cpu_offload", "layerwise", "svdq"])
def test_ray_worker_offload_owns_component_placement_and_vae_extras(
    offload_type: str, monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  pipe = ToyPipeline(_toy_transformer())
  pipe.register_modules(vae=torch.nn.Linear(2, 2))
  monkeypatch.setattr(
    ToyPipeline,
    "components",
    property(lambda self: {
      "transformer": self.transformer,
      "vae": self.vae
    }),
  )
  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.parallelism_config.ray_offload_type = offload_type
  worker.parallelism_config.ray_offload_kwargs = {
    "cpu_offload": offload_type == "cpu_offload",
    "sequential_cpu_offload": offload_type == "sequential_cpu_offload",
    "module_layerwise_cpu_offload": offload_type in ("layerwise", "svdq"),
  }
  worker.parallelism_config.ray_vae_tiling = True
  worker.parallelism_config.ray_vae_slicing = True
  worker.cache_context_kwargs = worker.quantize_config = None

  with (
      patch.object(pipe.transformer, "to", wraps=pipe.transformer.to) as transformer_move,
      patch.object(pipe.vae, "to", wraps=pipe.vae.to) as vae_move,
      patch("cache_dit.offload.components.maybe_vae_tiling_or_slicing") as vae_extras,
      patch("cache_dit.offload.components.maybe_cpu_offload") as diffusers_offload,
      patch("cache_dit.offload.components.maybe_generic_module_offload") as generic_offload,
  ):
    worker.load_pipeline(pipe)

  transformer_move.assert_not_called()
  vae_move.assert_not_called()
  vae_extras.assert_called_once()
  args = vae_extras.call_args.args[0]
  assert args.vae_tiling and args.vae_slicing
  assert args.cpu_offload is (offload_type == "cpu_offload")
  assert args.sequential_cpu_offload is (offload_type == "sequential_cpu_offload")
  assert args.module_layerwise_cpu_offload is (offload_type in ("layerwise", "svdq"))
  diffusers_offload.assert_called_once_with(args, pipe)
  generic_offload.assert_called_once_with(args, pipe)


def test_ray_worker_adaln_merges_duplicate_offload_kwargs() -> None:
  """AdaLN and generic offload snapshots may share keys without duplicate kwargs."""
  from cache_dit.ray.worker import RayPipelineWorker

  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.parallelism_config.ray_adaln_host_residency = True
  worker.parallelism_config.ray_offload_type = "adaln_host"
  worker.parallelism_config.ray_adaln_kwargs = {"cpu_offload": False}
  worker.parallelism_config.ray_offload_kwargs = {"cpu_offload": True}
  worker.cache_context_kwargs = worker.quantize_config = None
  pipe = ToyPipeline(_toy_transformer())

  with (patch("cache_dit.offload.components.maybe_vae_tiling_or_slicing"),
        patch("cache_dit.offload.components.maybe_adaln_host_residency") as adaln):
    worker.load_pipeline(pipe)

  assert adaln.call_args.args[0].cpu_offload is True


def test_ray_worker_forwards_vae_compile_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  pipe = ToyPipeline(_toy_transformer())
  pipe.register_modules(vae=torch.nn.Linear(2, 2))
  monkeypatch.setattr(
    ToyPipeline,
    "components",
    property(lambda self: {
      "transformer": self.transformer,
      "vae": self.vae
    }),
  )
  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.parallelism_config.ray_compile_vae = True
  worker.parallelism_config.ray_vae_compile_kwargs = {
    "mode": "reduce-overhead",
    "options": {
      "triton.cudagraphs": False
    },
  }
  worker.cache_context_kwargs = worker.quantize_config = None

  with patch("cache_dit.compile.components.compile_vae") as compile_vae:
    worker.load_pipeline(pipe)
  compile_vae.assert_called_once_with(
    pipe,
    mode="reduce-overhead",
    options={"triton.cudagraphs": False},
  )


def test_ray_engine_shutdown_cleans_up_after_actor_error() -> None:
  from cache_dit.ray.engine import RayPipelineEngine

  engine = object.__new__(RayPipelineEngine)
  engine._actors = [
    SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: "rank0")),
    SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: "rank1")),
  ]
  engine.parallelism_config = SimpleNamespace(ray_shutdown_timeout_s=None, ray_auto_shutdown=True)
  engine._ray_initialized_by_engine = True
  engine._source_pipe = engine._source_device = engine._transfer_dir = None
  with (patch("cache_dit.ray.engine.ray.get",
              side_effect=RuntimeError("shutdown failed")), patch("cache_dit.ray.engine.ray.kill")
        as kill, patch("cache_dit.ray.engine.ray.shutdown") as shutdown):
    with pytest.raises(RuntimeError, match="shutdown failed"):
      engine.shutdown()
  assert kill.call_count == 2
  shutdown.assert_called_once_with()
  assert engine._actors == []


def _bare_parallel_engine(actors, *, timeout=None, auto_shutdown=True):
  from cache_dit.ray.engine import RayParallelEngine

  engine = object.__new__(RayParallelEngine)
  engine._actors = list(actors)
  engine.parallelism_config = SimpleNamespace(ray_shutdown_timeout_s=timeout,
                                              ray_auto_shutdown=auto_shutdown)
  engine._ray_initialized_by_engine = True
  engine._source_transformer = None
  engine._source_device = None
  engine._transfer_dir = None
  return engine


def _shutdown_actors() -> list[SimpleNamespace]:
  return [
    SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: "rank0")),
    SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: "rank1")),
  ]


def test_ray_parallel_engine_shutdown_cleans_up_after_actor_error() -> None:
  engine = _bare_parallel_engine(_shutdown_actors())
  with (patch("cache_dit.ray.engine.ray.get",
              side_effect=RuntimeError("RayActorError: worker died (OOM)")) as
        get, patch("cache_dit.ray.engine.ray.kill") as
        kill, patch("cache_dit.ray.engine.ray.shutdown") as shutdown):
    with pytest.raises(RuntimeError, match="worker died"):
      engine.shutdown()
  get.assert_called_once_with(["rank0", "rank1"])
  assert kill.call_count == 2
  shutdown.assert_called_once_with()
  assert engine._actors == []
  assert engine._ray_initialized_by_engine is False


def test_ray_parallel_engine_shutdown_timeout_kills_pending_actors() -> None:
  engine = _bare_parallel_engine(_shutdown_actors(), timeout=1.0, auto_shutdown=False)
  with (patch("cache_dit.ray.engine.ray.wait", return_value=(["rank0"], ["rank1"])) as
        wait, patch("cache_dit.ray.engine.ray.get",
                    return_value=["ok"]) as get, patch("cache_dit.ray.engine.ray.kill") as
        kill, patch("cache_dit.ray.engine.ray.shutdown") as shutdown):
    engine.shutdown()
  wait.assert_called_once_with(["rank0", "rank1"], num_returns=2, timeout=1.0)
  get.assert_called_once_with(["rank0"])
  assert kill.call_count == 2
  shutdown.assert_not_called()
  assert engine._actors == []


def test_ray_parallel_engine_shutdown_success_is_idempotent(tmp_path: Path) -> None:

  class _Source:

    def __init__(self) -> None:
      self.moves = []

    def to(self, device):
      self.moves.append(device)
      return self

  source = _Source()
  transfer_dir = tmp_path / "transfer"
  transfer_dir.mkdir()
  (transfer_dir / "transformer.safetensors").write_bytes(b"weights")
  engine = _bare_parallel_engine(_shutdown_actors())
  engine._source_transformer = source
  engine._source_device = torch.device("cuda", 0)
  engine._transfer_dir = transfer_dir
  with (patch("cache_dit.ray.engine.ray.get", return_value=["ok", "ok"]),
        patch("cache_dit.ray.engine.ray.kill") as kill, patch("cache_dit.ray.engine.ray.shutdown")
        as shutdown, patch("cache_dit.ray.engine.maybe_empty_cache") as empty_cache):
    engine.shutdown()
    assert kill.call_count == 2
    shutdown.assert_called_once_with()
    assert source.moves == [torch.device("cuda", 0)]
    assert engine._source_device is None
    assert not transfer_dir.exists()
    assert engine._transfer_dir is None
    empty_cache.assert_called_once_with()
    engine.shutdown()
  assert kill.call_count == 2
  shutdown.assert_called_once_with()
  assert source.moves == [torch.device("cuda", 0)]


def test_ray_wrapper_recovers_after_a_dead_worker_shutdown_error() -> None:
  """A worker dying outside cache-dit must not leave the wrapper stuck enabled."""
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  transformer = _toy_transformer()
  baseline = transformer(hidden_states)
  config = _toy_parallel_config()
  cache_dit.enable_cache(transformer, parallelism_config=config)
  engine = transformer._cache_dit_ray_engine
  ray.kill(engine._actors[0], no_restart=True)

  cache_dit.disable_cache(transformer)

  assert not hasattr(transformer, "_cache_dit_ray_enabled")
  assert not hasattr(transformer, "_cache_dit_ray_engine")
  assert not hasattr(transformer, "_cache_dit_ray_original_forward")
  assert not hasattr(transformer, "_cache_dit_ray_original_to")
  torch.testing.assert_close(transformer(hidden_states), baseline)

  cache_dit.enable_cache(transformer, parallelism_config=config)
  assert getattr(transformer, "_cache_dit_ray_enabled", False)
  assert transformer._cache_dit_ray_engine is not engine
  torch.testing.assert_close(transformer(hidden_states), baseline)
  cache_dit.disable_cache(transformer)
  assert not hasattr(transformer, "_cache_dit_ray_enabled")


def test_ray_worker_materializes_generator_spec() -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.pipe = ToyGeneratorPipeline(_toy_transformer())
  hidden_states = torch.zeros(2, 4)

  result = worker.call((hidden_states, ), {"generator": RayGeneratorSpec(seed=7)})
  expected = torch.randn(
    hidden_states.shape,
    generator=torch.Generator().manual_seed(7),
  )
  torch.testing.assert_close(result, expected)


def test_ray_worker_component_compile_order(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.parallelism_config.ray_use_compile = True
  worker.parallelism_config.ray_compile_text_encoder = True
  worker.parallelism_config.ray_compile_controlnet = True
  worker.parallelism_config.ray_compile_vae = True
  worker.cache_context_kwargs = worker.quantize_config = None
  calls = []
  monkeypatch.setattr(
    "cache_dit.ray.worker._maybe_compile_transformer",
    lambda transformer, config: calls.append("transformer") or transformer,
  )
  for name in ("text_encoder", "controlnet", "vae"):
    monkeypatch.setattr(
      f"cache_dit.compile.components.compile_{name}",
      lambda pipe, name=name: calls.append(name) or pipe,
    )
  worker.load_pipeline(ToyPipeline(ToyCompilableTransformer()))
  assert calls == ["transformer", "text_encoder", "controlnet", "vae"]


class ToyProbeBlock(torch.nn.Module):
  """Block whose forward declares `hidden_states`, which is what the auto probe requires."""

  def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    return hidden_states * 0.9


class ToyProbeTransformer(torch.nn.Module):
  """Transformer with a real repeated block stack, so the auto probe can describe it."""

  def __init__(self) -> None:
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([ToyProbeBlock() for _ in range(4)])
    self.repeated_blocks_compiled = False

  def compile_repeated_blocks(self, **kwargs) -> None:
    self.repeated_blocks_compiled = True

  def forward(self, hidden_states: torch.Tensor, return_dict: bool = False) -> torch.Tensor:
    for block in self.transformer_blocks:
      hidden_states = block(hidden_states)
    return hidden_states


def test_ray_worker_defers_compile_until_the_auto_probe(monkeypatch: pytest.MonkeyPatch) -> None:
  """`ray_use_compile` must not compile a transformer whose blocks the probe has not found yet.

  Compiling the empty structure would be thrown away by `mock_blocks`, so the worker registers the
  same work as an after-probe callback instead.
  """
  from cache_dit.ray.worker import RayPipelineWorker

  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.parallelism_config.ray_use_compile = True
  worker.cache_context_kwargs = {
    "cache_config":
    DBCacheConfig(Fn_compute_blocks=1,
                  Bn_compute_blocks=1,
                  residual_diff_threshold=1e9,
                  max_warmup_steps=1),
    "auto":
    True,
  }
  worker.quantize_config = None
  calls = []
  monkeypatch.setattr(
    "cache_dit.ray.worker._maybe_compile_transformer",
    lambda transformer, config: calls.append(transformer) or transformer,
  )

  pipe = ToyPipeline(ToyProbeTransformer())
  worker.load_pipeline(pipe)

  adapter = worker.pipe._cache_dit_auto_adapter
  assert calls == [], "the transformer was compiled before the probe ran"
  assert adapter._deferred_transformer is not None
  assert len(adapter._after_probe_callbacks) == 1

  worker.pipe(hidden_states=torch.ones(1, 4))

  assert adapter._deferred_transformer is None
  assert len(calls) == 1, f"compilation did not run after the probe: {calls}"
  # The normalized adapter holds a list, so compare against what the pipeline actually runs.
  assert calls[0] is worker.pipe.transformer


def test_ray_worker_compiles_immediately_without_auto(monkeypatch: pytest.MonkeyPatch) -> None:
  """The non-auto path keeps compiling inside `_setup_pipeline`."""
  from cache_dit.ray.worker import RayPipelineWorker

  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.parallelism_config.ray_use_compile = True
  worker.cache_context_kwargs = worker.quantize_config = None
  calls = []
  monkeypatch.setattr(
    "cache_dit.ray.worker._maybe_compile_transformer",
    lambda transformer, config: calls.append(transformer) or transformer,
  )

  worker.load_pipeline(ToyPipeline(ToyCompilableTransformer()))

  assert len(calls) == 1
  assert not hasattr(worker.pipe, "_cache_dit_auto_adapter")


def test_ray_worker_from_pretrained_ignores_null_component_entries(monkeypatch: pytest.MonkeyPatch,
                                                                   tmp_path: Path) -> None:
  import json
  from cache_dit.ray.worker import RayPipelineWorker

  (tmp_path / "model_index.json").write_text(
    json.dumps({
      "feature_extractor": [None, None],
      "image_encoder": [None, None],
    }))
  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.cache_context_kwargs = worker.quantize_config = None
  worker.pipe = None

  class DummyPipeline:

    @classmethod
    def from_pretrained(cls, _path, **_kwargs):
      return ToyPipeline(_toy_transformer())

  monkeypatch.setattr("cache_dit.ray.worker._resolve_class", lambda _ref: DummyPipeline)
  monkeypatch.setattr(worker, "load_pipeline", lambda pipe: {"loaded": True})
  custom_map = {"Unused": "unused:Unused"}
  result = worker.load_pipeline_from_pretrained("unused", str(tmp_path), None, False, custom_map)
  assert result == {"loaded": True}


def test_ray_wrapper_pipeline_init_fn_toy_model() -> None:
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  pipe = ToyPipeline(_toy_transformer())
  baseline = pipe(hidden_states)

  config = _toy_parallel_config()
  config.ray_transfer_fn = _toy_init_fn
  returned = cache_dit.enable_cache(pipe, parallelism_config=config)

  assert returned is pipe
  assert getattr(pipe, "_cache_dit_ray_pipeline_enabled", False)
  result = pipe(hidden_states)
  torch.testing.assert_close(result, baseline)

  cache_dit.disable_cache(pipe)
  assert not hasattr(pipe, "_cache_dit_ray_pipeline_enabled")
  torch.testing.assert_close(pipe(hidden_states), baseline)


def test_ray_wrapper_single_worker_init_fn_toy_model() -> None:
  """A factory-based single worker survives copying its resolved NONE backend."""
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  pipe = ToyPipeline(_toy_transformer())
  baseline = pipe(hidden_states)

  config = _toy_single_worker_config()
  config.ray_transfer_fn = _toy_init_fn
  returned = cache_dit.enable_cache(pipe, parallelism_config=config)

  assert returned is pipe
  assert getattr(pipe, "_cache_dit_ray_pipeline_enabled", False)
  torch.testing.assert_close(pipe(hidden_states), baseline)
  cache_dit.disable_cache(pipe)


def test_ray_quantized_pipeline_rejects_unsafe_transfer(monkeypatch: pytest.MonkeyPatch) -> None:
  """Snapshot transport cannot silently reconstruct quantized layers as float shells."""
  from cache_dit.ray.engine import _resolve_pipeline_transfer_backend

  pipe = ToyPipeline(_toy_transformer())
  monkeypatch.setattr("cache_dit.ray.engine._pipeline_supports_save_pretrained", lambda _pipe: True)
  assert _resolve_pipeline_transfer_backend(pipe, "auto") == "save_pretrained"
  assert _resolve_pipeline_transfer_backend(pipe, "object_store") == "object_store"

  pipe.transformer._is_quantized = True
  for backend in ("auto", "save_pretrained", "from_pretrained"):
    with pytest.raises(ValueError, match="cannot preserve quantized pipeline components"):
      _resolve_pipeline_transfer_backend(pipe, backend)
  assert _resolve_pipeline_transfer_backend(pipe, "object_store") == "object_store"


def test_ray_wrapper_pipeline_init_fn_none_pipe() -> None:
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  baseline = ToyPipeline(_toy_transformer())(hidden_states)

  config = _toy_parallel_config()
  config.ray_transfer_fn = _toy_init_fn
  engine = cache_dit.enable_cache(parallelism_config=config)

  # engine is a callable RayPipelineEngine
  result = engine(hidden_states)
  torch.testing.assert_close(result, baseline)


def test_ray_wrapper_dispatches_modular_pipeline_to_pipeline_engine(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from diffusers import ModularPipeline
  from cache_dit.ray import wrapper

  pipe = object.__new__(ModularPipeline)
  config = _toy_single_worker_config()
  monkeypatch.setattr(wrapper, "enable_ray_pipeline_parallelism",
                      lambda *args, **kwargs: "pipeline")
  monkeypatch.setattr(
    wrapper,
    "enable_ray_module_parallelism",
    lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("wrong engine")),
  )
  assert wrapper.enable_ray_parallelism(pipe, config) == "pipeline"


def test_ray_wrapper_pipeline_init_fn_none_pipe_rejected_without_fn() -> None:
  config = _toy_parallel_config()
  # ray_transfer_fn is NOT set — pipe=None should be rejected.
  with pytest.raises(ValueError, match="pipe_or_adapter can only be None"):
    cache_dit.enable_cache(None, parallelism_config=config)


@pytest.mark.parametrize("preserve", [False, True])
def test_factory_worker_layerwise_placement(preserve: bool) -> None:
  from cache_dit.offload import layerwise_cpu_offload
  from cache_dit.ray.worker import RayPipelineWorker

  pipe = ToyPipeline(torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)))
  hidden_states = torch.ones(4)
  expected = pipe(hidden_states)
  layerwise_cpu_offload(pipe.transformer, module_names=["0"], onload_device="cpu")

  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_parallel_config()
  worker.parallelism_config.ray_preserve_factory_offload = preserve
  worker.cache_context_kwargs = worker.quantize_config = None
  with patch.object(pipe.transformer, "to", wraps=pipe.transformer.to) as bulk_move:
    worker.load_pipeline_with_init_fn(lambda: pipe, None, None)
  assert bulk_move.call_args_list == ([] if preserve else [call(worker.device)])
  torch.testing.assert_close(worker.call((hidden_states, ), {}), expected)


@pytest.mark.parametrize("mode", ["host", "online"])
def test_ray_worker_adaln_defers_component_placement(mode: str,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  pipe = ToyPipeline(_toy_transformer())
  pipe.register_modules(vae=torch.nn.Linear(2, 2))
  monkeypatch.setattr(
    ToyPipeline,
    "components",
    property(lambda self: {
      "transformer": self.transformer,
      "vae": self.vae
    }),
  )
  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.parallelism_config.ray_adaln_host_residency = mode == "host"
  worker.parallelism_config.ray_adaln_online = mode == "online"
  worker.parallelism_config.ray_adaln_kwargs = {"parallel_type": None}
  worker.cache_context_kwargs = worker.quantize_config = None

  def assert_no_grad(*args):
    assert not torch.is_grad_enabled()
    return True

  with (
      patch.object(pipe.transformer, "to", wraps=pipe.transformer.to) as transformer_move,
      patch.object(pipe.vae, "to", wraps=pipe.vae.to) as vae_move,
      patch("cache_dit.offload.components.maybe_adaln_host_residency", side_effect=assert_no_grad)
      as apply,
  ):
    worker.load_pipeline(pipe)
  transformer_move.assert_not_called()
  vae_move.assert_not_called()
  apply.assert_called_once()
  args, called_pipe = apply.call_args.args
  assert called_pipe is pipe
  assert args.adaln_host_residency is (mode == "host")
  assert args.adaln_online is (mode == "online")
  assert args.parallel_type is None


def test_ray_worker_rejects_adaln_with_deferred_few_shot_placement() -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  worker = object.__new__(RayPipelineWorker)
  worker.device = torch.device("cpu")
  worker.parallelism_config = _toy_single_worker_config()
  worker.parallelism_config.ray_adaln_host_residency = True
  worker.quantize_config = SimpleNamespace(svdq_kwargs={
    "smooth_strategy": "few_shot",
    "layerwise_offload": True,
  })
  with pytest.raises(ValueError, match="quantization controller must own initial placement"):
    worker.load_pipeline(ToyPipeline(_toy_transformer()))


def test_ray_worker_factory_accepts_initialized_modular_pipeline() -> None:
  from diffusers import ModularPipeline
  from cache_dit.ray.worker import RayPipelineWorker

  pipe = object.__new__(ModularPipeline)
  worker = object.__new__(RayPipelineWorker)
  worker.parallelism_config = _toy_single_worker_config()
  with patch.object(worker, "_setup_pipeline", return_value={"rank": 0}) as setup:
    assert worker.load_pipeline_with_init_fn(lambda: pipe, None, None) == {"rank": 0}
  setup.assert_called_once_with(pipe, preserve_factory_offload=False)


def test_ray_worker_from_pretrained_rejects_modular_pipeline_explicitly() -> None:
  from diffusers import ModularPipeline
  from cache_dit.ray.worker import RayPipelineWorker

  pipe = object.__new__(ModularPipeline)
  loader = SimpleNamespace(from_pretrained=lambda *args, **kwargs: pipe)
  worker = object.__new__(RayPipelineWorker)
  with (patch("cache_dit.ray.worker._resolve_class", return_value=loader),
        pytest.raises(ValueError,
                      match="from_pretrained transport does not support ModularPipeline")):
    worker.load_pipeline_from_pretrained("unused", "unused", None, False)


def test_ray_wrapper_transformer_init_fn_rejected() -> None:
  transformer = _toy_transformer()
  config = _toy_parallel_config()
  config.ray_transfer_fn = _toy_init_fn

  with pytest.raises(NotImplementedError, match="pipeline-level"):
    cache_dit.enable_cache(transformer, parallelism_config=config)


def test_ray_wrapper_init_fn_ignores_transfer_backend() -> None:
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  pipe = ToyPipeline(_toy_transformer())
  baseline = pipe(hidden_states)

  config = _toy_parallel_config()
  config.ray_transfer_fn = _toy_init_fn
  config.ray_transfer_backend = "object_store"
  returned = cache_dit.enable_cache(pipe, parallelism_config=config)

  assert returned is pipe
  assert getattr(pipe, "_cache_dit_ray_pipeline_enabled", False)
  result = pipe(hidden_states)
  torch.testing.assert_close(result, baseline)

  cache_dit.disable_cache(pipe)


def test_ray_wrapper_compile_repeated_blocks_toy_model() -> None:
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  transformer = ToyCompilableTransformer()
  baseline = transformer(hidden_states)
  parallelism_config = _toy_parallel_config()
  parallelism_config.ray_use_compile = True

  cache_dit.enable_cache(transformer, parallelism_config=parallelism_config)

  result = transformer(hidden_states)
  torch.testing.assert_close(result, baseline + 1.0)

  cache_dit.disable_cache(transformer)


def test_ray_wrapper_worker_uses_no_grad_not_inference_mode() -> None:
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  transformer = ToyExecutionContextTransformer()

  cache_dit.enable_cache(transformer, parallelism_config=_toy_parallel_config())

  result = transformer(hidden_states)
  torch.testing.assert_close(result, hidden_states + 1.0)

  cache_dit.disable_cache(transformer)


def test_ray_pipeline_worker_uses_no_grad_not_inference_mode() -> None:
  from cache_dit.ray.worker import RayPipelineWorker

  worker = object.__new__(RayPipelineWorker)
  worker.rank = 0
  worker.device = torch.device("cpu")
  worker.pipe = ToyPipeline(ToyExecutionContextTransformer())
  hidden_states = torch.arange(8, dtype=torch.float32).reshape(2, 4)
  result = worker.call((hidden_states, ), {})
  torch.testing.assert_close(result, hidden_states + 1.0)


def test_ray_worker_restores_output_capture_registry(monkeypatch: pytest.MonkeyPatch) -> None:
  from transformers import PretrainedConfig, PreTrainedModel
  from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY
  from cache_dit.ray.worker import _restore_output_capture_registry

  class ToyPreTrainedModel(PreTrainedModel):
    _can_record_outputs = {"hidden_states": torch.nn.Linear}

    def __init__(self, config):
      super().__init__(config)
      self.linear = torch.nn.Linear(2, 2)

  model = ToyPreTrainedModel(PretrainedConfig())
  key = str(model.__class__)
  expected = model._can_record_outputs
  snapshot = dict(_CAN_RECORD_REGISTRY)
  try:
    _CAN_RECORD_REGISTRY.clear()
    _restore_output_capture_registry(ToyPipeline(model))
    assert _CAN_RECORD_REGISTRY[key] is expected
  finally:
    _CAN_RECORD_REGISTRY.clear()
    _CAN_RECORD_REGISTRY.update(snapshot)

  legacy_registry = {}
  monkeypatch.setattr("transformers.utils.output_capturing._CAN_RECORD_REGISTRY", legacy_registry)
  _restore_output_capture_registry(ToyPipeline(model))
  assert legacy_registry[key] is expected


def test_ray_wrapper_defers_cache_hooks_to_workers(monkeypatch: pytest.MonkeyPatch) -> None:
  transformer = _toy_transformer()
  parallelism_config = _toy_parallel_config()
  captured: dict[str, object] = {}

  def fail_main_process_cache_apply(*args, **kwargs):
    raise AssertionError("Ray mode should not apply cache hooks in the main process.")

  def fake_enable_ray_parallelism(
    pipe_or_adapter,
    parallelism_config_arg,
    cache_context_kwargs=None,
    quantize_config=None,
  ):
    captured["pipe_or_adapter"] = pipe_or_adapter
    captured["parallelism_config"] = parallelism_config_arg
    captured["cache_context_kwargs"] = cache_context_kwargs
    captured["quantize_config"] = quantize_config
    return pipe_or_adapter

  monkeypatch.setattr(
    "cache_dit.caching.cache_interface.CachedAdapter.apply",
    fail_main_process_cache_apply,
  )
  monkeypatch.setattr(
    "cache_dit.ray.enable_ray_parallelism",
    fake_enable_ray_parallelism,
  )

  returned = cache_dit.enable_cache(
    transformer,
    cache_config=DBCacheConfig(),
    parallelism_config=parallelism_config,
  )

  assert returned is transformer
  assert captured["pipe_or_adapter"] is transformer
  assert captured["parallelism_config"] is parallelism_config
  cache_context_kwargs = captured["cache_context_kwargs"]
  assert isinstance(cache_context_kwargs, dict)
  assert isinstance(cache_context_kwargs["cache_config"], DBCacheConfig)
  assert captured["quantize_config"] is None


def test_ray_wrapper_defers_quantize_to_workers(monkeypatch: pytest.MonkeyPatch) -> None:
  transformer = _toy_transformer()
  parallelism_config = _toy_parallel_config()
  quantize_config = QuantizeConfig(quant_type="float8_per_row")
  captured: dict[str, object] = {}

  def fail_main_process_quantize(*args, **kwargs):
    raise AssertionError("Ray mode should not quantize in the main process.")

  def fake_enable_ray_parallelism(
    pipe_or_adapter,
    parallelism_config_arg,
    cache_context_kwargs=None,
    quantize_config=None,
  ):
    captured["pipe_or_adapter"] = pipe_or_adapter
    captured["parallelism_config"] = parallelism_config_arg
    captured["cache_context_kwargs"] = cache_context_kwargs
    captured["quantize_config"] = quantize_config
    return pipe_or_adapter

  monkeypatch.setattr(
    "cache_dit.caching.cache_interface.quantize",
    fail_main_process_quantize,
  )
  monkeypatch.setattr(
    "cache_dit.ray.enable_ray_parallelism",
    fake_enable_ray_parallelism,
  )

  returned = cache_dit.enable_cache(
    transformer,
    parallelism_config=parallelism_config,
    quantize_config=quantize_config,
  )

  assert returned is transformer
  assert captured["pipe_or_adapter"] is transformer
  assert captured["parallelism_config"] is parallelism_config
  assert captured["cache_context_kwargs"] is None
  assert isinstance(captured["quantize_config"], QuantizeConfig)
  assert captured["quantize_config"] is not quantize_config


def test_ray_wrapper_forwards_explicit_auto_probe_options(monkeypatch: pytest.MonkeyPatch) -> None:
  transformer = _toy_transformer()
  captured: dict[str, object] = {}

  def fake_enable_ray_parallelism(
    pipe_or_adapter,
    parallelism_config_arg,
    cache_context_kwargs=None,
    quantize_config=None,
  ):
    captured["cache_context_kwargs"] = cache_context_kwargs
    return pipe_or_adapter

  monkeypatch.setattr(
    "cache_dit.ray.enable_ray_parallelism",
    fake_enable_ray_parallelism,
  )

  returned = cache_dit.enable_cache(
    transformer,
    cache_config=DBCacheConfig(),
    parallelism_config=_toy_parallel_config(),
    auto=True,
    probe_fake=False,
    stacks_policy="all",
    min_stack_blocks=4,
    include_blocks_names=["transformer_blocks"],
  )

  assert returned is transformer
  context = captured["cache_context_kwargs"]
  assert context["auto"] is True
  # The worker must receive an unresolved mode so its auto adapter applies the default v2.
  assert context["cache_config"].mode is None
  assert context["probe_fake"] is False
  assert context["stacks_policy"] == "all"
  assert context["min_stack_blocks"] == 4
  assert context["include_blocks_names"] == ["transformer_blocks"]


def test_ray_wrapper_drops_probe_options_for_non_auto_calls(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Non-auto calls must not leak probe knobs into a truthy Ray cache context."""
  transformer = _toy_transformer()
  captured: dict[str, object] = {}

  def fake_enable_ray_parallelism(
    pipe_or_adapter,
    parallelism_config_arg,
    cache_context_kwargs=None,
    quantize_config=None,
  ):
    captured["cache_context_kwargs"] = cache_context_kwargs
    return pipe_or_adapter

  monkeypatch.setattr(
    "cache_dit.ray.enable_ray_parallelism",
    fake_enable_ray_parallelism,
  )

  returned = cache_dit.enable_cache(
    transformer,
    parallelism_config=_toy_parallel_config(),
    quantize_config=QuantizeConfig(quant_type="float8_per_row"),
    stacks_policy="all",
    min_stack_blocks=4,
    include_blocks_names=["transformer_blocks"],
  )

  assert returned is transformer
  assert captured["cache_context_kwargs"] is None


@pytest.mark.skipif(
  not _ENABLE_FLUX_TEST,
  reason="FLUX Ray wrapper test requires CACHE_DIT_TEST_RAY_FLUX=1.",
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLUX Ray wrapper test requires CUDA.")
def test_ray_wrapper_flux_example_psnr() -> None:
  visible_devices = [
    device.strip() for device in _DEFAULT_VISIBLE_DEVICES.split(",") if device.strip()
  ]
  if len(visible_devices) < 2:
    pytest.skip("FLUX Ray wrapper test requires at least two visible CUDA devices.")
  if not _PYTHON_BIN.is_file():
    pytest.skip("The current interpreter's python binary is unavailable.")

  if _TEST_OUTPUT_DIR.exists():
    shutil.rmtree(_TEST_OUTPUT_DIR)
  _TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

  baseline_path = _TEST_OUTPUT_DIR / "baseline.png"
  ray_path = _TEST_OUTPUT_DIR / "ray2.png"
  env = os.environ.copy()
  env["PYTHONPATH"] = str(_REPO_ROOT / "src")
  env["CUDA_VISIBLE_DEVICES"] = _DEFAULT_VISIBLE_DEVICES

  subprocess.run(
    [
      str(_PYTHON_BIN),
      "examples/ray/ray_wrapper_example.py",
      "--model-path",
      _DEFAULT_MODEL_SOURCE,
      "--ulysses",
      "1",
      "--num-inference-steps",
      "4",
      "--warmup",
      "0",
      "--save-path",
      str(baseline_path),
    ],
    cwd=_REPO_ROOT,
    env=env,
    check=True,
  )
  subprocess.run(
    [
      str(_PYTHON_BIN),
      "examples/ray/ray_wrapper_example.py",
      "--model-path",
      _DEFAULT_MODEL_SOURCE,
      "--ulysses",
      "2",
      "--num-inference-steps",
      "4",
      "--warmup",
      "0",
      "--save-path",
      str(ray_path),
    ],
    cwd=_REPO_ROOT,
    env=env,
    check=True,
  )

  psnr, count = compute_psnr(str(baseline_path), str(ray_path))
  assert count == 1
  assert psnr is not None and psnr > 20.0


@pytest.mark.skipif(
  not _ENABLE_FLUX_TEST,
  reason="FLUX Ray wrapper test requires CACHE_DIT_TEST_RAY_FLUX=1.",
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="FLUX Ray wrapper test requires CUDA.")
def test_ray_wrapper_flux_example_init_fn_psnr() -> None:
  visible_devices = [
    device.strip() for device in _DEFAULT_VISIBLE_DEVICES.split(",") if device.strip()
  ]
  if len(visible_devices) < 2:
    pytest.skip("FLUX Ray wrapper test requires at least two visible CUDA devices.")
  if not _PYTHON_BIN.is_file():
    pytest.skip("The current interpreter's python binary is unavailable.")

  if _TEST_OUTPUT_DIR.exists():
    shutil.rmtree(_TEST_OUTPUT_DIR)
  _TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

  baseline_path = _TEST_OUTPUT_DIR / "baseline_init_fn.png"
  ray_path = _TEST_OUTPUT_DIR / "ray_init_fn.png"
  env = os.environ.copy()
  env["PYTHONPATH"] = str(_REPO_ROOT / "src")
  env["CUDA_VISIBLE_DEVICES"] = _DEFAULT_VISIBLE_DEVICES

  subprocess.run(
    [
      str(_PYTHON_BIN),
      "examples/ray/ray_wrapper_example.py",
      "--model-path",
      _DEFAULT_MODEL_SOURCE,
      "--ulysses",
      "1",
      "--num-inference-steps",
      "4",
      "--warmup",
      "0",
      "--save-path",
      str(baseline_path),
    ],
    cwd=_REPO_ROOT,
    env=env,
    check=True,
  )
  subprocess.run(
    [
      str(_PYTHON_BIN),
      "examples/ray/ray_wrapper_example.py",
      "--model-path",
      _DEFAULT_MODEL_SOURCE,
      "--tp",
      "2",
      "--compile",
      "--use-init-fn",
      "--num-inference-steps",
      "4",
      "--warmup",
      "0",
      "--save-path",
      str(ray_path),
    ],
    cwd=_REPO_ROOT,
    env=env,
    check=True,
  )

  psnr, count = compute_psnr(str(baseline_path), str(ray_path))
  assert count == 1
  assert psnr is not None and psnr > 20.0


def test_ray_tp_overlap_options_device_compile_and_shutdown(
    monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify Ray tp_overlap keeps peer GPUs visible, maps gpu_ids, compiles deterministically, and
  releases IPC sessions before destroying the worker process group."""
  from cache_dit.ray import engine as ray_engine
  from cache_dit.ray import worker as ray_worker

  # Config-only CPU test: no kernel launches; native capability is injected for config validation.
  monkeypatch.setattr("cache_dit.kernels.cuda_ext_is_available", lambda: True)
  cfg = ParallelismConfig(
    tp_size=2,
    tp_overlap=True,
    use_ray=True,
    ray_use_compile=True,
    ray_worker_options={
      "num_cpus": 1,
      "runtime_env": {
        "env_vars": {
          "CUSTOM": "1"
        }
      },
    },
  )
  opts = ray_engine._worker_options(cfg)
  assert opts["num_gpus"] == 1 and opts["num_cpus"] == 1
  assert opts["runtime_env"]["env_vars"] == {
    "CUSTOM": "1",
    "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
  }

  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
  monkeypatch.setattr(ray, "is_initialized", lambda: True)
  monkeypatch.setattr(ray, "get_gpu_ids", lambda: ["3"])
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
  assert ray_worker._resolve_worker_device() == torch.device("cuda", 1)
  monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
  monkeypatch.setattr(ray, "get_gpu_ids", lambda: [2])
  assert ray_worker._resolve_worker_device() == torch.device("cuda", 2)

  compile_calls: list[dict] = []
  compilable = SimpleNamespace(compile_repeated_blocks=lambda **kw: compile_calls.append(kw))
  ray_worker._maybe_compile_transformer(compilable, cfg)
  assert compile_calls == [{"options": {"deterministic": True}}]

  from torch._inductor import config as inductor_config

  compile_calls.clear()
  monkeypatch.delattr(inductor_config, "deterministic", raising=False)
  ray_worker._maybe_compile_transformer(compilable, cfg)
  assert compile_calls == [{}]

  order: list[str] = []
  monkeypatch.setattr("cache_dit.distributed.tp_overlap.release_tp_overlap",
                      lambda _obj: order.append("release"))
  monkeypatch.setattr(ray_worker, "destroy_worker_process_group", lambda: order.append("destroy"))

  tf_worker = object.__new__(ray_worker.RayTransformerWorker)
  tf_worker.transformer = torch.nn.Linear(4, 4)
  tf_worker.shutdown()
  assert order == ["release", "destroy"]

  order.clear()
  pipe_worker = object.__new__(ray_worker.RayPipelineWorker)
  pipe_worker.pipe = ToyPipeline(_toy_transformer())
  pipe_worker.shutdown()
  assert order == ["release", "destroy"]

  # DiTTransformerWorker.load_transformer defers `.to(device)` only for TP, not pure CP.
  class _TrackMod(torch.nn.Module):

    def __init__(self, log: list[str]) -> None:
      super().__init__()
      self._log = log
      self.p = torch.nn.Parameter(torch.zeros(2, 2))

    def to(self, *args, **kwargs):
      self._log.append(f"to:{args[0]}")
      self.p = torch.nn.Parameter(self.p.to(args[0]), requires_grad=False)
      return self

  for par_cfg, expected_order in (
    (ParallelismConfig(tp_size=2), ["enable_cache:cpu", "to:meta"]),
    (ParallelismConfig(ulysses_size=2), ["to:meta", "enable_cache:meta"]),
  ):
    worker = object.__new__(ray_worker.DiTTransformerWorker)
    worker.device = torch.device("meta")
    worker.parallelism_config = par_cfg
    worker.cache_context_kwargs = None
    worker.quantize_config = None
    worker.device_info = lambda: {}
    log: list[str] = []
    with pytest.MonkeyPatch.context() as mp_track:
      mp_track.setattr(
        "cache_dit.caching.cache_interface._enable_cache_impl",
        lambda mod, _log=log, **_kw: _log.append(f"enable_cache:{mod.p.device.type}") or mod,
      )
      mp_track.setattr(ray_worker, "_maybe_compile_transformer", lambda m, _c: m)
      worker.load_transformer(_TrackMod(log))
    assert log == expected_order

  # TP + quantize_config aligns remaining unsharded params to the TP target device before
  # quantize() runs. Legacy DTensor TP now rejects SVDQ few_shot (all precisions), so the
  # aligned path is exercised with a plain FP8 config and a few_shot-free SVDQ offload config.
  from cache_dit.caching import cache_interface as ci_mod

  monkeypatch.setattr(ray_worker, "_maybe_compile_transformer", lambda m, _c: m)
  for q_cfg, expected_events in (
    (QuantizeConfig(quant_type="float8_per_row"), ["tp:cpu", "quant:meta"]),
    (
      QuantizeConfig(
        quant_type="svdq_nvfp4_r32_dq",
        svdq_kwargs={
          "smooth_strategy": "identity",
          "layerwise_offload": True
        },
      ),
      ["tp:cpu", "quant:meta"],
    ),
  ):
    events: list[str] = []
    worker = object.__new__(ray_worker.DiTTransformerWorker)
    worker.device = torch.device("meta")
    worker.parallelism_config = ParallelismConfig(tp_size=2)
    worker.cache_context_kwargs = None
    worker.quantize_config = q_cfg
    worker.device_info = lambda: {}

    def _fake_enable_parallelism(transformers, *_a, _ev=events, **_kw):
      _ev.append("tp:" + ",".join(sorted({p.device.type for p in transformers[0].parameters()})))
      transformers[0][0].to("meta")
      return transformers

    def _fake_quantize(mod, *_a, _ev=events, **_kw):
      _ev.append("quant:" + ",".join(sorted({p.device.type for p in mod.parameters()})))
      return mod

    monkeypatch.setattr(ci_mod, "_enable_parallelism", _fake_enable_parallelism)
    monkeypatch.setattr(ci_mod, "quantize", _fake_quantize)
    worker.load_transformer(
      torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)))
    assert events == expected_events

  # The former SVDQ few_shot + layerwise_offload scenario is now rejected up front under
  # legacy DTensor TP (B-3 fail-closed contract).
  few_shot_worker = object.__new__(ray_worker.DiTTransformerWorker)
  few_shot_worker.device = torch.device("meta")
  few_shot_worker.parallelism_config = ParallelismConfig(tp_size=2)
  few_shot_worker.cache_context_kwargs = None
  few_shot_worker.quantize_config = QuantizeConfig(
    quant_type="svdq_int4_r32_dq",
    svdq_kwargs={
      "smooth_strategy": "few_shot",
      "layerwise_offload": True
    },
  )
  few_shot_worker.device_info = lambda: {}
  with pytest.raises(ValueError, match="few_shot"):
    few_shot_worker.load_transformer(
      torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False)))


class _ToyTpOverlapTransformer(ModelMixin):
  """Minimal ModelMixin transformer with a colwise->rowwise TP pair for Ray overlap tests."""

  def __init__(self) -> None:
    super().__init__()
    self.fc1 = torch.nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
    self.fc2 = torch.nn.Linear(256, 128, bias=True, dtype=torch.bfloat16)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.fc2(self.fc1(hidden_states))


def _make_ray_tp_overlap_pipe() -> ToyPipeline:
  from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

  from cache_dit.distributed.tensor_parallel import parallelize_module
  from cache_dit.distributed.transformers.register import (
    TensorParallelismPlanner,
    TensorParallelismPlannerRegister,
  )

  if "_ToyTpOverlap" not in TensorParallelismPlannerRegister._tp_planner_registry:

    @TensorParallelismPlannerRegister.register("_ToyTpOverlap")
    class _ToyTpOverlapPlanner(TensorParallelismPlanner):

      def _apply(self, transformer, parallelism_config, **kwargs):
        plan = {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()}
        return parallelize_module(transformer, self.mesh(parallelism_config), plan), [plan]

  torch.manual_seed(42)
  return ToyPipeline(_ToyTpOverlapTransformer())


@pytest.mark.skipif(not cache_dit.kernels.cuda_ext_is_available() or torch.cuda.device_count() < 2,
                    reason="Requires CUDA extension and two SM120 GPUs")
@pytest.mark.parametrize("quant_type", [None, "float8_per_row"])
def test_ray_pipeline_tp2_overlap_bit_exact(quant_type: str | None) -> None:
  sm120 = all(torch.cuda.get_device_capability(i) == (12, 0) for i in (0, 1))
  if not sm120 or not all(torch.cuda.can_device_access_peer(i, 1 - i) for i in (0, 1)):
    pytest.skip("Requires two peer-accessible SM120 GPUs")

  runtime_env = {"env_vars": {"PYTHONPATH": f"{_REPO_ROOT / 'tests' / 'ray'}:{_REPO_ROOT / 'src'}"}}
  qcfg = (None if quant_type is None else QuantizeConfig(
    backend="cache_dit", quant_type=quant_type, regional_quantize=False))
  torch.manual_seed(7)
  hidden = torch.randn(1, 64, 128, dtype=torch.bfloat16) * 0.25

  base_cfg = ParallelismConfig(
    tp_size=2,
    tp_overlap=False,
    use_ray=True,
    ray_runtime_env=runtime_env,
    ray_transfer_fn=_make_ray_tp_overlap_pipe,
  )
  ov_cfg = ParallelismConfig(
    tp_size=2,
    tp_overlap=True,
    use_ray=True,
    ray_runtime_env=runtime_env,
    ray_transfer_fn=_make_ray_tp_overlap_pipe,
  )
  base_engine = cache_dit.enable_cache(None, parallelism_config=base_cfg, quantize_config=qcfg)
  try:
    ref = base_engine(hidden)
  finally:
    base_engine.shutdown()

  ov_engine = cache_dit.enable_cache(None, parallelism_config=ov_cfg, quantize_config=qcfg)
  try:
    actual = ov_engine(hidden)
  finally:
    ov_engine.shutdown()

  if quant_type is None:
    # DTensor fuses bias into rank-0 addmm before all_reduce; overlap adds bias once after SUM.
    torch.testing.assert_close(actual, ref, rtol=1e-2, atol=1e-2)
  else:
    assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))


@ray.remote(num_cpus=1)
class _CacheStatsRpcActor:
  """Lightweight Ray actor exposing `cache_stats(logging)` for real RPC aggregation tests."""

  def __init__(self, payload: dict) -> None:
    self._payload = payload

  def cache_stats(self, logging: bool = False) -> dict:
    import copy
    result = copy.deepcopy(self._payload)
    result["_received_logging"] = logging
    return result


def _start_local_cpu_ray() -> None:
  import cache_dit as _cd

  src_root = str(Path(_cd.__file__).resolve().parent.parent)
  if not ray.is_initialized():
    ray.init(
      num_cpus=4,
      include_dashboard=False,
      ignore_reinit_error=True,
      runtime_env={
        "env_vars": {
          "PYTHONPATH": f"{src_root}:{_REPO_ROOT}:{_REPO_ROOT / 'tests' / 'ray'}"
        }
      },
    )


def test_ray_engines_cache_stats_aggregate_via_real_actor_rpc() -> None:
  from cache_dit.ray.engine import RayParallelEngine, RayPipelineEngine

  _start_local_cpu_ray()
  actors = [
    _CacheStatsRpcActor.remote({"accumulated_cached_steps": 7}),
    _CacheStatsRpcActor.remote({"accumulated_cached_steps": 9}),
  ]
  try:
    eng = RayParallelEngine.__new__(RayParallelEngine)
    eng._actors = actors
    eng.parallelism_config = SimpleNamespace(cfg_size=None, cfg_enabled=lambda: False)
    stats = eng.cache_stats(logging=True)
    assert len(stats) == 2 and all(s["_received_logging"] is True for s in stats)
    assert eng._cache_rank_mismatch_warned is True

    cfg_eng = RayPipelineEngine.__new__(RayPipelineEngine)
    cfg_eng._actors = actors
    cfg_eng.parallelism_config = SimpleNamespace(cfg_size=2, cfg_enabled=lambda: True)
    cfg_stats = cfg_eng.cache_stats(logging=False)
    assert len(cfg_stats) == 2 and cfg_stats[0]["_received_logging"] is False
    assert not getattr(cfg_eng, "_cache_rank_mismatch_warned", False)
  finally:
    for a in actors:
      ray.kill(a)


class _BareRayBlock(torch.nn.Module):

  def __init__(self, idx: int) -> None:
    super().__init__()
    self.scale = 0.85 + 0.03 * idx
    self.idx = idx

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return hidden_states * self.scale + 0.01 * (self.idx + 1)


class _BareRayTransformer(torch.nn.Module):

  def __init__(self, n: int = 8) -> None:
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_BareRayBlock(i) for i in range(n)])

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    h = hidden_states
    for block in self.transformer_blocks:
      h = block(hidden_states=h)
    return h


@ray.remote(num_cpus=1)
class _BareTransformerCacheActor:
  """Runs cache-enabled bare transformer requests via `DiTTransformerWorker`'s enable path."""

  def run_requests(self, mode: str) -> tuple[list, list, dict]:
    from cache_dit.caching.cache_interface import _enable_cache_impl
    from cache_dit.ray.worker import DiTTransformerWorker

    torch.manual_seed(0)
    t = _BareRayTransformer(8)
    # Unregistered toy model wraps its blocks in BlockAdapter (registered models resolve to the
    # same BlockAdapter inside CachedAdapter); `enable_cache` internals are identical.
    adapter = cache_dit.BlockAdapter(
      transformer=t,
      blocks=t.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=cache_dit.ForwardPattern.Pattern_3,
    )
    _enable_cache_impl(
      adapter,
      parallelism_config=None,
      quantize_config=None,
      attention_backend="native",
      cache_config=DBCacheConfig(
        mode=mode,
        Fn_compute_blocks=1,
        Bn_compute_blocks=1,
        max_warmup_steps=1,
        max_cached_steps=-1,
        max_continuous_cached_steps=-1,
        residual_diff_threshold=1e9,
        num_inference_steps=4,
      ),
    )
    stock = _BareRayTransformer(8)
    manager = t._context_manager
    ordinal_map: dict[int, int] = {}
    ctx_ids: list[int] = []
    records: list[tuple] = []
    with torch.no_grad():
      for req in range(3):
        for step in range(4):
          x = torch.ones(1, 8) * (1.0 + req * 10.0 + step * 0.25)
          y = t(hidden_states=x)
          ys = stock(hidden_states=x)
          ctx = manager.get_context(t._context_names[0])
          ordinal_map.setdefault(id(ctx), len(ordinal_map))
          ctx_ids.append(ordinal_map[id(ctx)])
          records.append((y, ys, len(ctx.get_cached_steps()), ctx.executed_steps))
    worker = DiTTransformerWorker.__new__(DiTTransformerWorker)
    worker.transformer = t
    stats = worker.cache_stats(logging=False)
    return ctx_ids, records, stats


@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_ray_bare_transformer_worker_cross_request_refresh_in_actor(mode: str) -> None:
  _start_local_cpu_ray()
  actor = _BareTransformerCacheActor.remote()
  try:
    ctx_ids, records, stats = ray.get(actor.run_requests.remote(mode))
  finally:
    ray.kill(actor)

  assert ctx_ids == [0] * 4 + [1] * 4 + [2] * 4
  for req in range(3):
    for step in range(4):
      y, ys, cached_len, executed_steps = records[req * 4 + step]
      if step == 0:
        assert torch.equal(y, ys), f"{mode} request {req} first step reused stale cache"
        assert executed_steps == 1
    assert any(records[req * 4 + s][2] > 0
               for s in (1, 2, 3)), f"{mode} request {req} never hit cache"
  assert stats.get("accumulated_cached_steps", 0) > 0


def test_ray_rank_mismatch_summary_and_warn_once(monkeypatch, caplog) -> None:
  import logging
  from cache_dit.ray import engine as ray_engine_mod
  from cache_dit.ray.engine import _cache_rank_mismatch_summary, _warn_rank_mismatch_once

  s0 = {
    "accumulated_cached_steps": 3,
    "cached_steps": [0],
    "v2_contexts": [{
      "blocks_name": "b",
      "cached_steps_total": 3
    }],
  }
  s_same_diff_request = {
    "accumulated_cached_steps": 3,
    "cached_steps": [1, 2],
    "v2_contexts": [{
      "blocks_name": "b",
      "cached_steps_total": 3
    }],
  }
  s_diff = {
    "accumulated_cached_steps": 5,
    "cached_steps": [0],
    "v2_contexts": [{
      "blocks_name": "b",
      "cached_steps_total": 5
    }],
  }
  assert _cache_rank_mismatch_summary([s0, s_same_diff_request],
                                      ParallelismConfig(tp_size=2)) is None
  assert _cache_rank_mismatch_summary([s0, s_diff], ParallelismConfig(tp_size=2)) is not None
  assert _cache_rank_mismatch_summary([s0, s_diff], ParallelismConfig(cfg_size=2)) is None
  assert _cache_rank_mismatch_summary([s0, s_diff], SimpleNamespace(cfg_enabled=False,
                                                                    cfg_size=4)) is not None
  assert _cache_rank_mismatch_summary([s0, s_diff], SimpleNamespace(cfg_enabled=False,
                                                                    cfg_size=2)) is None

  eng = SimpleNamespace(parallelism_config=ParallelismConfig(tp_size=2))
  with caplog.at_level(logging.WARNING):
    _warn_rank_mismatch_once(eng, [s0, s_same_diff_request])
    assert not getattr(eng, "_cache_rank_mismatch_warned", False)
    _warn_rank_mismatch_once(eng, [s0, s_diff])
    _warn_rank_mismatch_once(eng, [s0, s_diff])
  hits = [r for r in caplog.records if "Ray cache counters diverge" in r.getMessage()]
  assert len(hits) == 1
  assert eng._cache_rank_mismatch_warned is True

  class _Method:

    def __init__(self, val):
      self.val = val

    def remote(self, logging_flag=False):
      return ("ok", self.val)

  class _Actor:

    def __init__(self, val):
      self.cache_stats = _Method(val)

  fake_ray = SimpleNamespace(get=lambda refs: [r[1] for r in refs])
  monkeypatch.setattr(ray_engine_mod, "ray", fake_ray)
  for engine_cls in (ray_engine_mod.RayParallelEngine, ray_engine_mod.RayPipelineEngine):
    eng2 = engine_cls.__new__(engine_cls)
    eng2._actors = [_Actor(s0), _Actor(s_diff)]
    eng2.parallelism_config = ParallelismConfig(cfg_size=2)
    assert eng2.cache_stats(logging=False) == [s0, s_diff]
    assert not getattr(eng2, "_cache_rank_mismatch_warned", False)
  for engine_cls in (ray_engine_mod.RayParallelEngine, ray_engine_mod.RayPipelineEngine):
    eng3 = engine_cls.__new__(engine_cls)
    eng3._actors = [_Actor(s0), _Actor(s_diff)]
    eng3.parallelism_config = ParallelismConfig(tp_size=2)
    assert eng3.cache_stats(logging=False) == [s0, s_diff]
    assert eng3._cache_rank_mismatch_warned is True
