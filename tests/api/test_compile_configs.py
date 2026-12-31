import inspect
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._inductor import config as inductor_config

from cache_dit.cli.compile import (
  _compile_transformer_module,
  _transformer_compile_options,
  maybe_compile_vae,
)
from cache_dit.compile.components import compile_vae
from cache_dit.compile.utils import set_compile_configs
from cache_dit.envs import ENV


@pytest.mark.parametrize("env_enabled,override,expected", [
  (True, None, True),
  (False, None, False),
  (True, False, False),
  (False, True, True),
])
def test_epilogue_prologue_fusion_controls(monkeypatch, env_enabled, override, expected) -> None:
  monkeypatch.setattr(ENV, "CACHE_DIT_EPILOGUE_PROLOGUE_FUSION", env_enabled)
  option_names = ("epilogue_fusion", "prologue_fusion", "epilogue_fusion_first")
  supported = {name: hasattr(inductor_config, name) for name in option_names}
  # monkeypatch.undo() calls delattr for these dynamic module attributes, which PyTorch
  # interprets as hiding the option for the rest of the process. Use PyTorch's own patch context.
  config_patch = inductor_config.patch({name: None for name in option_names if supported[name]})
  config_patch.__enter__()
  try:
    kwargs = {} if override is None else {"epilogue_prologue_fusion": override}
    set_compile_configs(**kwargs)
    for name, was_supported in supported.items():
      if was_supported:
        assert getattr(inductor_config, name) is expected
      else:
        assert not hasattr(inductor_config, name)
  finally:
    config_patch.__exit__(None, None, None)


def test_transformer_compile_options_guard_deterministic_capability(monkeypatch) -> None:
  args = SimpleNamespace(max_autotune=False, cuda_graph=False)
  monkeypatch.setattr("cache_dit.cli.compile.inductor_config", SimpleNamespace(deterministic=False))
  assert _transformer_compile_options(args) == {"deterministic": True}

  monkeypatch.setattr("cache_dit.cli.compile.inductor_config", SimpleNamespace())
  assert _transformer_compile_options(args) == {}
  args.cuda_graph = True
  assert _transformer_compile_options(args) == {"triton.cudagraphs": True}

  # cuda_graph + tp_overlap disables graph_partition to avoid splitting on ORDERED CPU tokens.
  monkeypatch.setattr(
    "cache_dit.cli.compile.inductor_config",
    SimpleNamespace(graph_partition=True, deterministic=False),
  )
  args.tp_overlap = True
  assert _transformer_compile_options(args) == {
    "triton.cudagraphs": True,
    "graph_partition": False,
    "deterministic": True,
  }
  args.tp_overlap = False
  assert _transformer_compile_options(args) == {
    "triton.cudagraphs": True,
    "deterministic": True,
  }
  # max_autotune + cuda_graph + tp_overlap expands mode options so graph_partition stays False
  # while keeping deterministic=True when supported.
  args.max_autotune = True
  assert _transformer_compile_options(args) is None
  args.tp_overlap = True
  assert _transformer_compile_options(args) == {
    **torch._inductor.list_mode_options("max-autotune"),
    "graph_partition": False,
    "deterministic": True,
  }
  monkeypatch.setattr("cache_dit.cli.compile.inductor_config",
                      SimpleNamespace(graph_partition=True))
  assert _transformer_compile_options(args) == {
    **torch._inductor.list_mode_options("max-autotune"),
    "graph_partition": False,
  }

  # NPU must skip CUDA/Triton deterministic inductor option injection.
  from cache_dit.platforms.platform import NPUPlatform

  monkeypatch.setattr("cache_dit.cli.compile.inductor_config", SimpleNamespace(deterministic=False))
  monkeypatch.setattr("cache_dit.cli.compile.current_platform", NPUPlatform())
  assert _transformer_compile_options(SimpleNamespace(max_autotune=False, cuda_graph=False)) == {}


def test_set_compile_configs_graph_partition(monkeypatch) -> None:
  fake = SimpleNamespace(triton=SimpleNamespace(), graph_partition=True)
  monkeypatch.setitem(sys.modules, "torch._inductor.config", fake)
  monkeypatch.setattr(torch._inductor, "config", fake)
  set_compile_configs(cuda_graphs=False, tp_overlap=True, descent_tuning=False)
  assert fake.graph_partition is True
  set_compile_configs(cuda_graphs=True, tp_overlap=True, descent_tuning=False)
  assert fake.graph_partition is False
  set_compile_configs(cuda_graphs=True, tp_overlap=True, graph_partition=True, descent_tuning=False)
  assert fake.graph_partition is True
  set_compile_configs(cuda_graphs=False, graph_partition=False, descent_tuning=False)
  assert fake.graph_partition is False
  delattr(fake, "graph_partition")
  set_compile_configs(cuda_graphs=True, tp_overlap=True, descent_tuning=False)
  assert not hasattr(fake, "graph_partition")

  # Auto-disabling graph_partition for one tp_overlap call must not leak into later calls.
  fake2 = SimpleNamespace(triton=SimpleNamespace(), graph_partition=True)
  monkeypatch.setitem(sys.modules, "torch._inductor.config", fake2)
  monkeypatch.setattr(torch._inductor, "config", fake2)
  set_compile_configs(cuda_graphs=True, tp_overlap=True, descent_tuning=False)
  assert fake2.graph_partition is False
  set_compile_configs(cuda_graphs=True, tp_overlap=False, descent_tuning=False)
  assert fake2.graph_partition is True
  # Explicit values keep priority over the restore bookkeeping.
  set_compile_configs(cuda_graphs=True,
                      tp_overlap=True,
                      graph_partition=False,
                      descent_tuning=False)
  set_compile_configs(cuda_graphs=False, descent_tuning=False)
  assert fake2.graph_partition is False


@pytest.mark.parametrize("configured_dynamic,expected_dynamic", [
  (None, False),
  (False, False),
  (True, True),
])
def test_vae_compile_uses_static_low_tuning_defaults(configured_dynamic, expected_dynamic) -> None:
  args = SimpleNamespace(
    compile_vae=True,
    max_autotune=False,
    cuda_graph=False,
    compile_dynamic=configured_dynamic,
  )
  vae = torch.nn.Module()
  vae.encoder = torch.nn.Linear(2, 2)
  vae.decoder = torch.nn.Linear(2, 2)
  pipe = SimpleNamespace(vae=vae)
  with patch("cache_dit.compile.components.torch.compile",
             side_effect=lambda module, **_: module) as compile:
    maybe_compile_vae(args, pipe)

  assert compile.call_count == 2
  for call in compile.call_args_list:
    assert call.kwargs["dynamic"] is expected_dynamic
    assert call.kwargs["options"] == {
      "coordinate_descent_tuning": False,
      "coordinate_descent_check_all_directions": False,
    }


def test_full_transformer_compile_runs_in_place_preserving_signature() -> None:

  class _Tiny(torch.nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.linear = torch.nn.Linear(4, 4)

    def forward(self, hidden_states: torch.Tensor, *, token_tags: torch.Tensor) -> torch.Tensor:
      return self.linear(hidden_states) + token_tags

  tr = _Tiny()
  args = SimpleNamespace(max_autotune=False,
                         cuda_graph=True,
                         compile_full_graph=True,
                         disable_compile_repeated_blocks=False,
                         compile_dynamic=False,
                         parallel_type=None,
                         tp_overlap=False)
  with patch.object(tr, "compile", wraps=tr.compile) as spy:
    assert _compile_transformer_module(args, SimpleNamespace(transformer=tr), tr,
                                       "transformer") is tr
    assert spy.call_count == 1 and tr._compiled_call_impl is not None
    assert list(inspect.signature(tr.forward).parameters) == ["hidden_states", "token_tags"]
    assert _compile_transformer_module(args, SimpleNamespace(transformer=tr), tr,
                                       "transformer") is tr
    assert spy.call_count == 1

  tr2 = _Tiny()
  args.max_autotune = args.tp_overlap = True
  with patch.object(tr2, "compile", wraps=tr2.compile) as spy2:
    _compile_transformer_module(args, SimpleNamespace(transformer=tr2), tr2, "transformer")
    assert spy2.call_count == 1 and spy2.call_args.kwargs["mode"] is None
    assert spy2.call_args.kwargs["options"] == {
      **torch._inductor.list_mode_options("max-autotune"),
      "graph_partition": False,
      **({
        "deterministic": True
      } if hasattr(inductor_config, "deterministic") else {}),
    }


@pytest.mark.parametrize("use_tiling,use_slicing,expected_cg", [
  (True, False, False),
  (False, True, False),
  (False, False, True),
])
def test_compile_vae_disables_cudagraphs_for_tiled_or_sliced_vae(
  use_tiling: bool,
  use_slicing: bool,
  expected_cg: bool,
) -> None:
  vae = torch.nn.Module()
  vae.encoder, vae.decoder = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
  vae.use_tiling, vae.use_slicing = use_tiling, use_slicing
  pipe = SimpleNamespace(vae=vae)
  with patch("cache_dit.compile.components.torch.compile",
             side_effect=lambda module, **_: module) as mock_c:
    compile_vae(pipe, options={"triton.cudagraphs": True})
  assert mock_c.call_count == 2
  assert all(c.kwargs["options"]["triton.cudagraphs"] is expected_cg for c in mock_c.call_args_list)

  if use_tiling:
    with patch("cache_dit.compile.components.torch.compile",
               side_effect=lambda module, **_: module) as mock_m:
      compile_vae(pipe, mode="max-autotune")
    assert all(c.kwargs["mode"] == "max-autotune-no-cudagraphs" and c.kwargs["options"] is None
               for c in mock_m.call_args_list)
    with patch("cache_dit.compile.components.torch.compile",
               side_effect=lambda m, **_: m) as mock_r:
      compile_vae(pipe, mode="reduce-overhead")
    assert all(c.kwargs["mode"] is None and c.kwargs["options"] == {"triton.cudagraphs": False}
               for c in mock_r.call_args_list)


@pytest.mark.parametrize("torch_version,capture_scalar_outputs", [
  ("2.8.0", False),
  ("2.9.0+cu128", False),
  ("2.10.0rc1", False),
  ("2.10.0", True),
  ("2.10.0+cu132", True),
  ("2.12.0", True),
  ("2.15.0+cu132", True),
])
def test_ulysses_anything_capture_scalar_outputs_gate_follows_pep440_versions(
  monkeypatch,
  torch_version,
  capture_scalar_outputs,
) -> None:
  # `>= 2.10.0` must be a PEP 440 comparison: local tags (+cu132) stay on the release
  # side while 2.9.0+cu128 and 2.10.0rc1 stay below it.
  monkeypatch.setattr(torch, "__version__", torch_version)
  fake = SimpleNamespace(triton=SimpleNamespace(), graph_partition=True)
  monkeypatch.setitem(sys.modules, "torch._inductor.config", fake)
  monkeypatch.setattr(torch._inductor, "config", fake)
  with torch._dynamo.config.patch(capture_scalar_outputs=False):
    set_compile_configs(ulysses_anything=True, descent_tuning=False)
    assert torch._dynamo.config.capture_scalar_outputs is capture_scalar_outputs


@pytest.mark.parametrize("torch_version,override,expected", [
  ("2.8.0", True, True),
  ("2.15.0+cu132", False, False),
])
def test_ulysses_anything_capture_scalar_outputs_explicit_override_wins(
  monkeypatch,
  torch_version,
  override,
  expected,
) -> None:
  monkeypatch.setattr(torch, "__version__", torch_version)
  fake = SimpleNamespace(triton=SimpleNamespace(), graph_partition=True)
  monkeypatch.setitem(sys.modules, "torch._inductor.config", fake)
  monkeypatch.setattr(torch._inductor, "config", fake)
  with torch._dynamo.config.patch(capture_scalar_outputs=not expected):
    set_compile_configs(ulysses_anything=True,
                        capture_scalar_outputs=override,
                        descent_tuning=False)
    assert torch._dynamo.config.capture_scalar_outputs is expected


@pytest.mark.parametrize("diffusers_version,legacy_plan", [
  ("0.36.0", True),
  ("0.36.0.dev0", True),
  ("0.36.1", False),
  ("0.37.0", False),
  ("0.40.0", False),
])
def test_qwen_image_cp_plan_gate_follows_pep440_versions(
  monkeypatch,
  diffusers_version,
  legacy_plan,
) -> None:
  import diffusers

  from cache_dit.distributed.transformers.qwen_image import QwenImageContextParallelismPlanner

  # `diffusers <= 0.36.0` selects the legacy root-level plan; newer releases shard
  # block zero and per-block text masks (diffusers PR #12702). Prereleases such as
  # 0.36.0.dev0 sort below 0.36.0 under PEP 440, so they keep the legacy plan.
  monkeypatch.setattr(diffusers, "__version__", diffusers_version)
  config = SimpleNamespace(ring_size=1, ulysses_async=False)
  plan = QwenImageContextParallelismPlanner()._apply(parallelism_config=config)
  if legacy_plan:
    assert set(plan) == {"", "pos_embed", "proj_out"}
    assert set(plan[""]) == {
      "hidden_states",
      "encoder_hidden_states",
      "encoder_hidden_states_mask",
    }
  else:
    assert set(plan) == {"transformer_blocks.0", "transformer_blocks.*", "pos_embed", "proj_out"}
    assert set(plan["transformer_blocks.0"]) == {"hidden_states", "encoder_hidden_states"}
    assert set(plan["transformer_blocks.*"]) == {"encoder_hidden_states_mask"}
