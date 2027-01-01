import gc
import pytest
import torch
import cache_dit
from cache_dit import ForwardPattern, BlockAdapter, DBCacheConfig
from cache_dit.platforms import current_platform
from utils import RandPipeline

DEVICES = (["cpu"] if not current_platform.is_accelerator_available() else
           ["cpu", current_platform.device_type])
PATTERNS = [
  ForwardPattern.Pattern_0,
  ForwardPattern.Pattern_1,
  ForwardPattern.Pattern_2,
  ForwardPattern.Pattern_3,
  ForwardPattern.Pattern_4,
  ForwardPattern.Pattern_5,
]

DTYPES = ([torch.float32]
          if not current_platform.is_accelerator_available() else [torch.float32, torch.bfloat16])
STEPS = [50]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("steps", STEPS)
def test_forward_pattern(device, pattern, dtype, steps):
  gc.collect()
  pipe = RandPipeline(pattern=pattern)

  cache_dit.enable_cache(
    BlockAdapter(
      pipe=pipe,
      transformer=pipe.transformer,
      blocks=pipe.transformer.transformer_blocks,
      blocks_name="transformer_blocks",
      forward_pattern=pipe.pattern,
    ),
    cache_config=DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      residual_diff_threshold=0.05,
    ),
  )
  bs, seq_len, headdim = 1, 1024, 64

  hidden_states = torch.normal(
    mean=100.0,
    std=20.0,
    size=(bs, seq_len, headdim),
    dtype=dtype,
  )

  encoder_hidden_states = None
  if pattern in [
      ForwardPattern.Pattern_0,
      ForwardPattern.Pattern_1,
      ForwardPattern.Pattern_2,
  ]:
    encoder_hidden_states = torch.normal(
      mean=100.0,
      std=20.0,
      size=(bs, seq_len, headdim),
      dtype=dtype,
    )

  if device == current_platform.device_type:
    pipe.to(device)
    hidden_states = hidden_states.to(device)
    if encoder_hidden_states is not None:
      encoder_hidden_states = encoder_hidden_states.to(device)

  if pattern in [
      ForwardPattern.Pattern_0,
      ForwardPattern.Pattern_1,
      ForwardPattern.Pattern_2,
  ]:
    _ = pipe(
      hidden_states,
      encoder_hidden_states=encoder_hidden_states,
      num_inference_steps=steps,
    )
  else:
    _ = pipe(
      hidden_states,
      num_inference_steps=steps,
    )

  cache_dit.summary(pipe, details=True)
  cache_dit.disable_cache(pipe)

  del pipe
  del hidden_states
  if encoder_hidden_states is not None:
    del encoder_hidden_states
  gc.collect()


def _active_planner_registries():
  from cache_dit.distributed.transformers.planners import (
    _activate_cp_planners,
    _activate_tp_planners,
  )
  from cache_dit.distributed.transformers.register import (
    ContextParallelismPlannerRegister,
    TensorParallelismPlannerRegister,
  )
  _activate_cp_planners()
  _activate_tp_planners()
  return (
    ContextParallelismPlannerRegister,
    ContextParallelismPlannerRegister._cp_planner_registry,
    TensorParallelismPlannerRegister,
    TensorParallelismPlannerRegister._tp_planner_registry,
  )


def _prefix_shadowing_pairs(keys):
  return [(short_key, long_key) for index, short_key in enumerate(keys)
          for long_key in keys[index + 1:] if long_key.startswith(short_key)]


def test_cp_tp_planner_registries_have_no_prefix_shadowing():
  """CP and TP planner registries never register a short prefix before a longer sibling."""
  _, cp_registry, _, tp_registry = _active_planner_registries()
  assert len(cp_registry) > 20
  assert len(tp_registry) > 20
  assert _prefix_shadowing_pairs(list(cp_registry)) == []
  assert _prefix_shadowing_pairs(list(tp_registry)) == []


@pytest.mark.parametrize("registry_kind", ["cp", "tp"])
def test_planner_get_planner_fails_on_shadowed_order(monkeypatch, registry_kind):
  """Putting a short prefix first misroutes production get_planner and trips the order guard."""
  cp_register, cp_registry, tp_register, tp_registry = _active_planner_registries()
  if registry_kind == "cp":
    register_cls, registry, attr_name = cp_register, cp_registry, "_cp_planner_registry"
  else:
    register_cls, registry, attr_name = tp_register, tp_registry, "_tp_planner_registry"

  prefix_pairs = [(short_key, long_key) for short_key in registry for long_key in registry
                  if short_key != long_key and long_key.startswith(short_key)]
  assert prefix_pairs, "expected at least one real planner prefix pair in the active registry"
  short_key, long_key = prefix_pairs[0]
  assert register_cls.get_planner(long_key) is registry[long_key]

  shadowed_registry = {
    short_key: registry[short_key],
    long_key: registry[long_key],
    **{
      key: value
      for key, value in registry.items() if key not in (short_key, long_key)
    },
  }
  monkeypatch.setattr(register_cls, attr_name, shadowed_registry)

  assert (short_key, long_key) in _prefix_shadowing_pairs(list(shadowed_registry))
  assert register_cls.get_planner(long_key) is registry[short_key]


def test_planner_dispatch_and_wan_vace_cp_plan_contract():
  """Exact planner keys self-resolve and Wan VACE CP plan contract stays pinned."""
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.context_parallel.config import (
    _ContextParallelInput,
    _ContextParallelOutput,
  )
  from cache_dit.distributed.transformers.wan import WanVACEContextParallelismPlanner

  cp_register, cp_registry, tp_register, tp_registry = _active_planner_registries()

  for key, planner_cls in cp_registry.items():
    assert cp_register.get_planner(key) is planner_cls
    module = type(key, (torch.nn.Module, ), {})()
    assert cp_register.get_planner(module) is planner_cls

  for key, planner_cls in tp_registry.items():
    assert tp_register.get_planner(key) is planner_cls
    module = type(key, (torch.nn.Module, ), {})()
    assert tp_register.get_planner(module) is planner_cls

  assert "WanTransformer3D" in cp_registry
  assert "WanVACETransformer3D" in cp_registry
  vace_cls = cp_registry["WanVACETransformer3D"]
  assert vace_cls.__name__ == "WanVACEContextParallelismPlanner"
  assert cp_register.get_planner("WanVACETransformer3DModel") is vace_cls
  assert cp_register.get_planner("WanVACETransformer3DModel") is not (
    cp_registry["WanTransformer3D"])

  with pytest.raises(ValueError, match="No planner registered"):
    cp_register.get_planner("DefinitivelyUnregisteredDiTModelXYZ")
  with pytest.raises(ValueError, match="No planner registered"):
    tp_register.get_planner("DefinitivelyUnregisteredDiTModelXYZ")

  cfg = ParallelismConfig(ulysses_size=2)
  tiny = torch.nn.Linear(4, 4)
  plan = WanVACEContextParallelismPlanner().apply(
    transformer=tiny,
    parallelism_config=cfg,
  )
  assert isinstance(plan, dict)
  assert set(plan) == {
    "rope",
    "vace_blocks.0",
    "vace_blocks.*",
    "blocks.0",
    "blocks.*",
    "proj_out",
  }
  assert tiny._cp_plan is plan

  def _input_tuple(spec):
    assert isinstance(spec, _ContextParallelInput)
    return (spec.split_dim, spec.expected_dims, spec.split_output)

  assert _input_tuple(plan["rope"][0]) == (1, 4, True)
  assert _input_tuple(plan["rope"][1]) == (1, 4, True)
  assert _input_tuple(plan["vace_blocks.0"]["control_hidden_states"]) == (1, 3, False)
  assert _input_tuple(plan["vace_blocks.*"]["hidden_states"]) == (1, 3, False)
  assert _input_tuple(plan["vace_blocks.*"]["encoder_hidden_states"]) == (1, 3, False)
  assert _input_tuple(plan["blocks.0"]["hidden_states"]) == (1, 3, False)
  assert _input_tuple(plan["blocks.*"]["encoder_hidden_states"]) == (1, 3, False)

  out_spec = plan["proj_out"]
  assert isinstance(out_spec, _ContextParallelOutput)
  assert (out_spec.gather_dim, out_spec.expected_dims) == (1, 3)
