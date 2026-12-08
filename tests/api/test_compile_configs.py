from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._inductor import config as inductor_config

from cache_dit.cli.compile import _transformer_compile_options
from cache_dit.cli.compile import maybe_compile_vae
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
  monkeypatch.setattr(inductor_config, "epilogue_fusion", None)
  monkeypatch.setattr(inductor_config, "prologue_fusion", None)
  monkeypatch.setattr(inductor_config, "epilogue_fusion_first", None)
  kwargs = {} if override is None else {"epilogue_prologue_fusion": override}
  set_compile_configs(**kwargs)
  assert inductor_config.epilogue_fusion is expected
  assert inductor_config.prologue_fusion is expected
  assert inductor_config.epilogue_fusion_first is expected


def test_transformer_compile_options_guard_deterministic_capability(monkeypatch) -> None:
  args = SimpleNamespace(max_autotune=False, cuda_graph=False)
  monkeypatch.setattr("cache_dit.cli.compile.inductor_config", SimpleNamespace(deterministic=False))
  assert _transformer_compile_options(args) == {"deterministic": True}

  monkeypatch.setattr("cache_dit.cli.compile.inductor_config", SimpleNamespace())
  assert _transformer_compile_options(args) == {}
  args.cuda_graph = True
  assert _transformer_compile_options(args) == {"triton.cudagraphs": True}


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
