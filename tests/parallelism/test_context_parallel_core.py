import torch
import cache_dit.distributed.context_parallel.sharding as cp_context

from cache_dit.distributed.context_parallel import (
  _ContextParallelConfig,
  _ContextParallelInput,
  _ContextParallelOutput,
  _get_submodule_by_name,
  _normalize_parallel_config,
  validate_context_parallel_attention_backend,
)


def test_cp_split_hook_import_is_not_silently_degraded(monkeypatch):
  """Guard optional split-hook imports for both normal load and missing-module fallback."""
  import importlib.util
  import sys

  from cache_dit.caching.cache_blocks import pattern_base
  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook

  assert pattern_base._CacheDiTContextParallelSplitHook is not None
  assert not hasattr(pattern_base, "SequenceParallelSplitHook")

  # The inner TP-SP hook is resolved through sys.modules only when present, keeping eager imports
  # of cache_dit free of distributed.tensor_parallel.sequence_parallel.
  monkeypatch.setitem(sys.modules, "cache_dit.distributed.tensor_parallel.sequence_parallel", None)
  spec = importlib.util.spec_from_file_location(
    "cache_dit.caching.cache_blocks._isolated_pattern_base",
    pattern_base.__file__,
  )
  isolated = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(isolated)

  # When all optional split hooks are unavailable, hook iteration stays a safe no-op.
  isolated._CacheDiTContextParallelSplitHook = None
  mod = torch.nn.Linear(4, 4)
  HookRegistry.check_if_exists_or_initialize(mod).register_hook(ModelHook(), "noop")
  probe = isolated.CachedBlocks_Pattern_Base.__new__(isolated.CachedBlocks_Pattern_Base)
  assert list(probe._iter_cp_split_hooks(mod)) == []


class _DiffusersLikeContextParallelConfig:

  def __init__(self):
    self.ring_degree = 2
    self.ulysses_degree = 1
    self.convert_to_fp32 = False
    self.rotate_method = "p2p"
    self.mesh = None
    self.ulysses_anything = False
    self._rank = None
    self._world_size = None
    self._device = None
    self._mesh = None
    self._flattened_mesh = None
    self._ring_mesh = None
    self._ulysses_mesh = None
    self._ring_local_rank = None
    self._ulysses_local_rank = None


class _DiffusersLikeParallelConfig:

  def __init__(self):
    self.context_parallel_config = _DiffusersLikeContextParallelConfig()


class _ModuleDictModel(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.blocks = torch.nn.ModuleDict({
      "proj_in": torch.nn.Linear(4, 4),
      "proj_out": torch.nn.Linear(4, 4),
    })


class _ProcessorlessAttention(torch.nn.Module):

  def forward(self, hidden_states):
    return hidden_states


class _ProcessorlessAttentionModel(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.attn = _ProcessorlessAttention()


class _ProjectionModel(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.proj = torch.nn.Linear(4, 4)


def test_normalize_parallel_config_wraps_diffusers_like_config():
  config = _normalize_parallel_config(_DiffusersLikeParallelConfig())

  assert isinstance(config, _ContextParallelConfig)
  assert config.context_parallel_config is config
  assert config.ring_degree == 2
  assert config.ulysses_degree == 1
  assert config.convert_to_fp32 is False


def test_get_submodule_by_name_supports_moduledict_values():
  model = _ModuleDictModel()

  submodules = _get_submodule_by_name(model, "blocks")

  assert isinstance(submodules, list)
  assert [module.__class__.__name__ for module in submodules] == ["Linear", "Linear"]


def test_validate_context_parallel_attention_backend_skips_processorless_attention():
  model = _ProcessorlessAttentionModel()
  config = _ContextParallelConfig(ring_degree=2, ulysses_degree=1)

  validate_context_parallel_attention_backend(
    model,
    config,
    attn_classes_extra=(_ProcessorlessAttention, ),
  )


def test_apply_context_parallel_supports_subplans(monkeypatch):
  model = _ProjectionModel()
  config = _ContextParallelConfig(ring_degree=1, ulysses_degree=2)
  registered_hooks = []

  class _FakeRegistry:

    def register_hook(self, hook, name: str) -> None:
      registered_hooks.append((hook.__class__.__name__, name))

  monkeypatch.setattr(
    cp_context.HookRegistry,
    "check_if_exists_or_initialize",
    classmethod(lambda cls, module: _FakeRegistry()),
  )

  cp_context._apply_context_parallel(
    model,
    config,
    {
      "proj": [
        {
          "input": _ContextParallelInput(split_dim=1, expected_dims=2, split_output=False)
        },
        _ContextParallelOutput(gather_dim=1, expected_dims=2),
      ]
    },
  )

  assert registered_hooks == [
    ("_ContextParallelSplitHook", "cp_input---proj---0"),
    ("_ContextParallelGatherHook", "cp_output---proj---1"),
  ]


def test_apply_context_parallel_treats_output_tuple_as_single_gather_hook(monkeypatch):
  model = _ProjectionModel()
  config = _ContextParallelConfig(ring_degree=1, ulysses_degree=2)
  registered_hooks = []

  class _FakeRegistry:

    def register_hook(self, hook, name: str) -> None:
      registered_hooks.append((hook.__class__.__name__, name))

  monkeypatch.setattr(
    cp_context.HookRegistry,
    "check_if_exists_or_initialize",
    classmethod(lambda cls, module: _FakeRegistry()),
  )

  cp_context._apply_context_parallel(
    model,
    config,
    {"proj": (
      _ContextParallelOutput(gather_dim=1, expected_dims=2),
      None,
    )},
  )

  assert registered_hooks == [
    ("_ContextParallelGatherHook", "cp_output---proj"),
  ]


def test_v1_fn_residual_uses_overridable_cp_hook_methods():
  from cache_dit.caching.cache_blocks.pattern_base import CachedBlocks_Pattern_Base

  wrapper = object.__new__(CachedBlocks_Pattern_Base)
  torch.nn.Module.__init__(wrapper)
  wrapper.transformer_blocks = torch.nn.ModuleList([torch.nn.Identity()])
  hook = object()
  calls = []

  def iter_hooks(module):
    calls.append(("iter", module))
    return iter([hook])

  def shard_fn(actual_hook, hidden_states, target_shape):
    calls.append(("shard", actual_hook, target_shape))
    return hidden_states[:, :1] * 3

  wrapper._iter_cp_split_hooks = iter_hooks
  wrapper._shard_with_cp_split_hook = shard_fn
  original = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
  hidden = torch.ones(1, 1, 3)

  actual = wrapper._get_Fn_residual(original, hidden)

  assert torch.equal(actual, hidden - original[:, :1] * 3)
  assert calls[0] == ("iter", wrapper.transformer_blocks[0])
  assert calls[1] == ("shard", hook, hidden.shape)
