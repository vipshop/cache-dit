from types import SimpleNamespace

import pytest
import torch
from diffusers.models.modeling_utils import ModelMixin

from cache_dit.distributed.backend import ParallelismBackend
from cache_dit.distributed.config import ParallelismConfig
import cache_dit.distributed.controlnets as controlnet_entrypoints
import cache_dit.distributed.dispatch as distributed_dispatch
import cache_dit.distributed.context_parallel.sharding as cp_context
import cache_dit.distributed.context_parallel.runtime as cp_runtime
import cache_dit.distributed.transformers as transformer_entrypoints
from cache_dit.distributed.context_parallel import _ContextParallelConfig, _ContextParallelInput
import cache_dit.distributed.controlnets.dispatch as controlnet_dispatch
import cache_dit.distributed.transformers.async_ulysses.flux as async_flux
import cache_dit.distributed.transformers.flux as cp_plan_flux
import cache_dit.distributed.transformers.dispatch as transformer_dispatch
import cache_dit.distributed.controlnets.zimage_controlnet as cp_plan_zimage_controlnet


class _DummyControlNet(ModelMixin):

  def __init__(self):
    super().__init__()


class _DummyBackendAwareModule(ModelMixin):

  def __init__(self):
    super().__init__()
    self.backends: list[str] = []

  def set_attention_backend(self, backend: str) -> None:
    self.backends.append(backend)


@pytest.mark.parametrize("backend_str", ["CACHE_DIT", "cache_dit", "Native_Diffuser"])
def test_parallelism_backend_from_str_canonicalizes_cache_dit(backend_str):
  assert ParallelismBackend.from_str(backend_str) == ParallelismBackend.CACHE_DIT


def test_parallelism_backend_canonicalize_converts_legacy_diffuser_name():
  assert (ParallelismBackend.canonicalize(
    ParallelismBackend.NATIVE_DIFFUSER) == ParallelismBackend.CACHE_DIT)


def test_parallelism_config_canonicalizes_legacy_diffuser_backend():
  parallelism_config = ParallelismConfig(
    backend=ParallelismBackend.NATIVE_DIFFUSER,
    ulysses_size=2,
  )

  assert parallelism_config.backend == ParallelismBackend.CACHE_DIT


def test_parallelism_config_auto_selects_cache_dit_for_context_parallelism():
  parallelism_config = ParallelismConfig(ulysses_size=2)

  assert parallelism_config.backend == ParallelismBackend.CACHE_DIT


def test_local_weight_shards_rejects_core_ray():
  with pytest.raises(ValueError, match="local_weight_shards requires CPU weights"):
    ParallelismConfig(tp_size=2, local_weight_shards=True, use_ray=True)


def test_local_weight_shards_requires_tp_or_a_text_encoder():
  with pytest.raises(ValueError, match="requires tp_size > 1 or a text encoder"):
    ParallelismConfig(ulysses_size=2, local_weight_shards=True)

  config = ParallelismConfig(ulysses_size=2,
                             local_weight_shards=True,
                             extra_parallel_modules=["text_encoder"])
  assert config.local_weight_shards is True
  assert config.strify(True).endswith("local_weight_shards=True)")


def test_tp_overlap_validation_and_strify():
  for tp_size in (2, 4, 8):
    cfg = ParallelismConfig(tp_size=tp_size, tp_overlap=True)
    assert cfg.tp_overlap is True and cfg.strify() == f"TP{tp_size}_TPOV"
    assert "tp_overlap=True" in cfg.strify(True)

  assert ParallelismConfig(tp_size=2, tp_overlap=True, use_ray=True).tp_overlap is True
  assert "TPOV" not in ParallelismConfig(tp_size=2).strify()

  for bad in ("auto", None):
    with pytest.raises(ValueError, match="tp_overlap must be a bool"):
      ParallelismConfig(tp_size=2, tp_overlap=bad)  # type: ignore[arg-type]
  for kwargs in ({"ulysses_size": 2}, {"tp_size": 16}):
    with pytest.raises(ValueError, match="tp_size in"):
      ParallelismConfig(tp_overlap=True, **kwargs)


def test_parallelize_transformer_context_uses_custom_cp_plan(monkeypatch):
  transformer = torch.nn.Linear(4, 4)
  cp_plan = {"": {"hidden_states": object()}}
  parallelism_config = ParallelismConfig(ulysses_size=2, cp_plan=cp_plan)
  calls = []

  def _raise_if_called(_transformer):
    raise AssertionError("planner registry should not be consulted when custom cp_plan is provided")

  def _record_enable(_transformer, *, config, cp_plan):
    calls.append(("enable", config, cp_plan))

  def _record_patch(_transformer, **kwargs):
    calls.append(("patch", _transformer))
    return _transformer

  monkeypatch.setattr(transformer_dispatch.ContextParallelismPlannerRegister, "get_planner",
                      _raise_if_called)
  monkeypatch.setattr(transformer_dispatch, "_enable_context_parallelism", _record_enable)
  monkeypatch.setattr(transformer_dispatch, "_maybe_patch_parallel_config", _record_patch)

  result = transformer_dispatch._parallelize_transformer_context(transformer, parallelism_config)

  assert result is transformer
  assert len(calls) == 2
  assert calls[0][0] == "enable"
  assert calls[0][2] is cp_plan
  assert calls[1][0] == "patch"


def test_parallelize_controlnet_cp_uses_custom_cp_plan(monkeypatch):
  controlnet = _DummyControlNet()
  cp_plan = {"": {"hidden_states": object()}}
  parallelism_config = ParallelismConfig(
    ulysses_size=2,
    ulysses_head_chunk=True,
    ulysses_head_chunk_groups=2,
    cp_plan=cp_plan,
  )
  calls = []

  def _raise_if_called(_controlnet):
    raise AssertionError("planner registry should not be consulted when custom cp_plan is provided")

  def _record_enable(_controlnet, *, config, cp_plan):
    calls.append(("enable", config, cp_plan))

  monkeypatch.setattr(controlnet_dispatch.ControlNetContextParallelismPlannerRegister,
                      "get_planner", _raise_if_called)
  monkeypatch.setattr(controlnet_dispatch, "_enable_context_parallelism", _record_enable)

  result = controlnet_dispatch._parallelize_controlnet_cp(controlnet, parallelism_config)

  assert result is controlnet
  assert len(calls) == 1
  assert calls[0][0] == "enable"
  assert (calls[0][1].ulysses_head_chunk, calls[0][1].ulysses_head_chunk_groups) == (True, 2)
  assert calls[0][2] is cp_plan


@pytest.mark.parametrize(
  ("backend", "expected_backends"),
  [
    (ParallelismBackend.CACHE_DIT, ["native"]),
    (ParallelismBackend.NATIVE_HYBRID, ["native"]),
    (ParallelismBackend.NATIVE_PYTORCH, []),
  ],
)
def test_enable_parallelism_defaults_native_backend_only_for_diffusers_cp_or_hybrid(
  monkeypatch,
  backend,
  expected_backends,
):
  monkeypatch.setattr("cache_dit.attention._maybe_register_custom_attn_backends", lambda: None)
  monkeypatch.setattr(transformer_entrypoints,
                      "parallelize_transformer",
                      lambda transformer, parallelism_config, *, tp_apply=None: transformer)
  monkeypatch.setattr(distributed_dispatch, "maybe_empty_cache", lambda: None)

  module = _DummyBackendAwareModule()
  parallelism_config = SimpleNamespace(
    backend=backend,
    attention_backend=None,
    extra_parallel_modules=None,
    local_weight_shards=False,
  )

  result = distributed_dispatch.enable_parallelism(module, parallelism_config)

  assert result is module
  assert module.backends == expected_backends


def test_enable_parallelism_applies_attention_backend_to_parallelized_controlnet(monkeypatch):
  monkeypatch.setattr("cache_dit.attention._maybe_register_custom_attn_backends", lambda: None)
  monkeypatch.setattr(transformer_entrypoints,
                      "parallelize_transformer",
                      lambda transformer, parallelism_config, *, tp_apply=None: transformer)
  monkeypatch.setattr(controlnet_entrypoints, "parallelize_controlnet",
                      lambda controlnet, parallelism_config: controlnet)
  monkeypatch.setattr(distributed_dispatch, "check_text_encoder", lambda _module: False)
  monkeypatch.setattr(distributed_dispatch, "check_controlnet", lambda _module: True)
  monkeypatch.setattr(distributed_dispatch, "check_auto_encoder", lambda _module: False)
  monkeypatch.setattr(distributed_dispatch, "check_parallelized", lambda _module: False)
  monkeypatch.setattr(distributed_dispatch, "maybe_empty_cache", lambda: None)

  transformer = _DummyBackendAwareModule()
  controlnet = _DummyBackendAwareModule()
  parallelism_config = SimpleNamespace(
    backend=ParallelismBackend.NATIVE_DIFFUSER,
    attention_backend=None,
    extra_parallel_modules=[controlnet],
    local_weight_shards=False,
  )

  result = distributed_dispatch.enable_parallelism(transformer, parallelism_config)

  assert result is transformer
  assert transformer.backends == ["native"]
  assert controlnet.backends == ["native"]


def test_patch_flux_attn_processor_falls_back_without_cp_config(monkeypatch):
  hidden_states = torch.randn(1, 2, 3)
  calls = []

  def _original(self, attn, hidden_states, **kwargs):
    calls.append((self, attn, hidden_states, kwargs))
    return "fallback"

  wrapper = async_flux.FluxAsyncUlyssesPlanner._build_flux_attn_patch(_original)

  result = wrapper(
    SimpleNamespace(),
    SimpleNamespace(),
    hidden_states,
  )

  assert result == "fallback"
  assert len(calls) == 1


def test_async_ulysses_flux_requires_cp_config():
  with pytest.raises(RuntimeError, match="_cp_config"):
    async_flux.FluxAsyncUlyssesPlanner._async_ulysses_attn_flux(
      SimpleNamespace(),
      SimpleNamespace(),
      torch.randn(1, 2, 3),
    )


def test_flux_planner_uses_async_ulysses_registry(monkeypatch):
  planner = cp_plan_flux.FluxContextParallelismPlanner()
  planner._cp_planner_preferred_native_diffusers = False
  calls = []

  monkeypatch.setattr(cp_plan_flux.AsyncUlyssesRegistry, "apply",
                      lambda transformer: calls.append(transformer) or True)

  transformer = object()
  cp_plan = planner._apply(
    transformer=transformer,
    parallelism_config=SimpleNamespace(ulysses_async=True),
  )

  assert transformer in calls
  assert "proj_out" in cp_plan


def test_controlnet_planner_uses_async_ulysses_registry(monkeypatch):
  planner = cp_plan_zimage_controlnet.ZImageControlNetContextParallelismPlanner()
  planner._cp_planner_preferred_native_diffusers = False
  calls = []

  monkeypatch.setattr(cp_plan_zimage_controlnet.AsyncUlyssesRegistry, "apply",
                      lambda controlnet: calls.append(controlnet) or True)

  controlnet = SimpleNamespace(
    control_layers=[object()],
    control_noise_refiner=[object()],
  )
  cp_plan = planner._apply(
    controlnet=controlnet,
    parallelism_config=SimpleNamespace(ulysses_async=True),
  )

  assert controlnet in calls
  assert "control_layers.0" in cp_plan


class _FakeAttn(torch.nn.Module):

  def __init__(self, processor=None):
    super().__init__()
    self.processor = processor if processor is not None else SimpleNamespace()


class _RepeatedBlock(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.attn = _FakeAttn()


class _UniqueBlock(_RepeatedBlock):
  pass


class _UaaSlotToyModel(torch.nn.Module):
  _repeated_blocks = ["_RepeatedBlock"]
  _cp_plan = None

  def __init__(self):
    super().__init__()
    self.blocks = torch.nn.ModuleList([_RepeatedBlock(), _RepeatedBlock()])
    self.extra_blocks = torch.nn.ModuleList([_UniqueBlock(), _UniqueBlock()])
    shared_processor = SimpleNamespace()
    self.shared_a = _FakeAttn(processor=shared_processor)
    self.shared_b = _FakeAttn(processor=shared_processor)

  def forward(self, hidden_states: torch.Tensor, pdd_step_index: int = 0):
    return hidden_states


def test_uaa_slot_folding_root_pre_hook_and_cleanup(monkeypatch):
  model = _UaaSlotToyModel()
  config = _ContextParallelConfig(ulysses_degree=2, ulysses_anything=True)
  fake_mesh = SimpleNamespace(
    size=lambda: 2,
    get_group=lambda: object(),
    mesh=torch.tensor([0, 1]),
  )
  config._rank = 0
  config._world_size = 2
  config._device = torch.device("cpu")
  config._mesh = fake_mesh
  config._flattened_mesh = fake_mesh
  config._ulysses_mesh = fake_mesh

  monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
  monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
  monkeypatch.setattr(torch.distributed, "get_rank", lambda *args, **kwargs: 0)
  monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args, **kwargs: 2)
  monkeypatch.setattr(cp_runtime, "validate_context_parallel_attention_backend",
                      lambda *args, **kwargs: None)
  monkeypatch.setattr(cp_runtime, "warn_if_cross_numa", lambda *args, **kwargs: None)
  monkeypatch.setattr(cp_runtime,
                      "get_diffusers_attention_classes",
                      lambda attn_classes_extra=None: (_FakeAttn, ))
  monkeypatch.setattr(
    cp_context._PartitionAnythingSharder, "shard_anything",
    classmethod(lambda cls, tensor, dim, mesh: tensor.tensor_split(2, dim=dim)[0]))

  # Missing cp_plan must fail before installing `_uaa_split_hook`.
  with pytest.raises(ValueError, match="cp_plan"):
    cp_runtime._enable_context_parallelism(model, config=config)
  assert not hasattr(model, "_uaa_split_hook")

  cp_plan = {"": {"hidden_states": _ContextParallelInput(split_dim=1, expected_dims=3)}}
  cp_runtime._enable_context_parallelism(model, config=config, cp_plan=cp_plan)

  # Repeated blocks share one wildcard view; non-repeated blocks keep distinct slots;
  # a processor instance shared across distinct slots stays unslotted.
  b0_cfg = model.blocks[0].attn.processor._cp_config
  assert b0_cfg is model.blocks[1].attn.processor._cp_config
  assert b0_cfg._uaa_slot == "blocks.*.attn"
  assert b0_cfg._uaa_cache is config._uaa_cache
  assert model.extra_blocks[0].attn.processor._cp_config._uaa_slot == "extra_blocks.0.attn"
  assert model.extra_blocks[1].attn.processor._cp_config._uaa_slot == "extra_blocks.1.attn"
  assert model.shared_a.processor._cp_config is config
  assert model.shared_a.processor._cp_config._uaa_slot is None

  # Root pre-hook runs before HookRegistry's split hook, so uaa_cache[0] records unsharded shape.
  out = model(torch.zeros(1, 11, 4), pdd_step_index=0)
  assert out.shape == (1, 6, 4)
  assert config._uaa_cache[0] == (((1, 11, 4), ), (("pdd_step_index", None), ))

  # Varying scalar step index keeps cached splits; changing tensor shape clears them.
  config._uaa_cache[1]["blocks.*.attn"] = ([6, 5], [6, 5], [6, 5])
  model(torch.zeros(1, 11, 4), pdd_step_index=1)
  assert "blocks.*.attn" in config._uaa_cache[1]

  model(torch.zeros(1, 12, 4), pdd_step_index=0)
  assert config._uaa_cache == [(((1, 12, 4), ), (("pdd_step_index", None), )), {}]

  # Both remove_parallelism_stats and _remove_context_parallel must detach the hook and disarm
  # `_uaa_cache` so subsequent forwards cannot read stale split entries.
  config._uaa_cache[1]["blocks.*.attn"] = ([6, 6], [6, 6], [6, 6])
  model._is_parallelized = True
  distributed_dispatch.remove_parallelism_stats(model)
  assert not hasattr(model, "_uaa_split_hook")
  assert config._uaa_cache == [None, {}]
  model(torch.zeros(1, 13, 4), pdd_step_index=0)
  assert config._uaa_cache == [None, {}]

  cp_context._remove_context_parallel(model, cp_plan)
  cp_runtime._enable_context_parallelism(model, config=config, cp_plan=cp_plan)
  model(torch.zeros(1, 11, 4), pdd_step_index=0)
  config._uaa_cache[1]["blocks.*.attn"] = ([6, 5], [6, 5], [6, 5])
  cp_context._remove_context_parallel(model, cp_plan)
  assert not hasattr(model, "_uaa_split_hook")
  assert config._uaa_cache == [None, {}]
