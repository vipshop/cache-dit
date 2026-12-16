"""Regression tests for layerwise offload on diffusers modular pipelines.

A `ModularPipeline` owns the same components (`transformer`, `text_encoder`, `vae`) as a
`DiffusionPipeline`, but it is neither a `DiffusionPipeline` nor an `nn.Module`, and it has no
`enable_(sequential_)cpu_offload` method. These tests pin the two behaviours that make the offload
path work for it:

1. component discovery reads the modular `components` mapping instead of walking `__dict__`;
2. `--cpu-offload` / `--sequential-cpu-offload` fall back to cache-dit's own layerwise CPU offload
   instead of calling the missing diffusers pipeline method.
"""
import argparse

import pytest
import torch

import cache_dit.cli.utils as cli_utils
from cache_dit.cli.optimize import _ray_adaln_kwargs
from cache_dit.offload import (
  get_layerwise_offload_handles,
  layerwise_offload,
  remove_layerwise_offload,
)
from cache_dit.offload import components as offload_components
from cache_dit.offload.layerwise import _collect_public_offload_roots


def _fake_modular_pipeline(components):
  """Build a bare `ModularPipeline` (no __init__) whose `components` mapping is `components`."""
  from diffusers import ModularPipeline

  class _FakeModularPipeline(ModularPipeline):

    @property
    def components(self):
      return self._fake_components

  pipe = object.__new__(_FakeModularPipeline)
  pipe._fake_components = components
  for name, module in components.items():
    if isinstance(module, torch.nn.Module):
      setattr(pipe, name, module)
  return pipe


def _offload_args(**overrides) -> argparse.Namespace:
  args = argparse.Namespace(
    cpu_offload=False,
    sequential_cpu_offload=False,
    module_layerwise_cpu_offload=False,
    layerwise_async_transfer=False,
    layerwise_transfer_buckets=1,
    layerwise_prefetch_limit=False,
    layerwise_max_copy_streams=None,
    layerwise_max_inflight_prefetch_bytes=None,
    layerwise_persistent_buckets=0,
    layerwise_persistent_bins=1,
    layerwise_text_async_transfer=None,
    layerwise_text_transfer_buckets=None,
    layerwise_text_prefetch_limit=None,
    layerwise_text_max_copy_streams=None,
    layerwise_text_max_inflight_prefetch_bytes=None,
    layerwise_text_persistent_buckets=None,
    layerwise_text_persistent_bins=None,
  )
  for key, value in overrides.items():
    setattr(args, key, value)
  return args


def test_collect_offload_roots_reads_modular_components():
  transformer = torch.nn.Linear(4, 4, bias=False)
  text_encoder = torch.nn.Linear(4, 4, bias=False)
  pipe = _fake_modular_pipeline({
    "transformer": transformer,
    "text_encoder": text_encoder,
    "scheduler": object(),
  })
  # an nn.Module that is NOT a declared component must not become an offload root, which is what
  # separates the `components` path from the old `vars(pipe)` fallback
  pipe._internal_helper = torch.nn.Linear(4, 4, bias=False)

  roots = _collect_public_offload_roots(pipe)

  assert roots == [("transformer", transformer), ("text_encoder", text_encoder)]


def test_layerwise_offload_accepts_modular_pipeline():
  transformer = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
  pipe = _fake_modular_pipeline({"transformer": transformer})

  layerwise_offload(pipe, module_names=["transformer"], onload_device="cpu")

  assert len(get_layerwise_offload_handles(pipe)) == 1
  assert remove_layerwise_offload(pipe) == 1


def test_cpu_offload_switch_falls_back_to_layerwise_for_modular(monkeypatch):
  transformer = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
  pipe = _fake_modular_pipeline({"transformer": transformer})

  from cache_dit.offload import components as offload_mod

  applied = []
  monkeypatch.setattr(
    offload_mod,
    "layerwise_cpu_offload",
    lambda module, **kwargs: applied.append((module, kwargs)) or "handle",
  )
  monkeypatch.setattr(offload_mod, "remove_layerwise_offload", lambda module, **kwargs: 0)
  monkeypatch.setattr(offload_mod, "_find_offload_related_hf_hook", lambda module: None)

  for flag in ("cpu_offload", "sequential_cpu_offload"):
    applied.clear()
    used_offload = cli_utils.maybe_cpu_offload(_offload_args(**{flag: True}), pipe)
    # the diffusers pipeline API must not be touched, and the module is streamed layer by layer
    assert used_offload is True
    assert [module for module, _kwargs in applied] == [transformer]


def test_layerwise_offload_moves_mirror_less_targets_whole():
  """Targets without a pinned mirror must still be offloaded (sync and async paths)."""
  from cache_dit.offload import layerwise as offload_module

  module = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False))
  original_supports = offload_module._supports_tensor_state_mirror
  offload_module._supports_tensor_state_mirror = lambda target: False
  try:
    for async_transfer in (False, True):
      if async_transfer and not torch.cuda.is_available():
        continue
      # `torch.float64` keeps the check independent of the CUDA availability of bf16 kernels
      if not async_transfer:
        handle = layerwise_offload(
          module,
          module_names=["0"],
          onload_device="cpu",
          offload_device="cpu",
          async_transfer=False,
        )
      else:
        handle = layerwise_offload(
          module,
          module_names=["0"],
          onload_device="cuda",
          offload_device="cpu",
          async_transfer=True,
        )
        # a whole-module move must have really pushed the weights to CPU at apply time
        assert module[0].weight.device.type == "cpu"
        assert module[0](torch.randn(2, 4, device="cuda")).device.type == "cuda"
        assert module[0].weight.device.type == "cpu"
      handle.remove()
  finally:
    offload_module._supports_tensor_state_mirror = original_supports


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torchao fp8 quantization requires CUDA")
def test_layerwise_offload_skips_mirror_for_quantized_state():
  """A torchao `Float8Tensor` weight must not be routed through the pinned mirror."""
  from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_

  from cache_dit.offload.layerwise import _supports_tensor_state_mirror

  module = torch.nn.Linear(64, 64, bias=False).cuda()
  assert _supports_tensor_state_mirror(module) is True

  quantize_(module, Float8DynamicActivationFloat8WeightConfig())

  assert type(module.weight.data).__module__.startswith("torchao")
  assert _supports_tensor_state_mirror(module) is False


class _TinyAdalnTransformer(torch.nn.Module):
  """Pure-PyTorch stub satisfying `maybe_adaln_host_residency` and `adaln_plan`."""

  def __init__(self):
    super().__init__()
    self.time_embedder = torch.nn.Linear(1, 4, bias=False)
    self.adaln_proj = torch.nn.Sequential()
    self.adaln_proj.add_module("linear", torch.nn.Linear(4, 4, bias=False))

  def time_proj(self, timesteps: torch.Tensor) -> torch.Tensor:
    return timesteps.unsqueeze(-1)


@pytest.mark.parametrize("mode", ["adaln_online", "adaln_host_residency"])
@pytest.mark.parametrize("entry,parallel_text_encoder", [
  ("local", True),
  ("local", False),
  ("ray", True),
])
def test_adaln_residency_respects_parallelized_text_encoder(
  monkeypatch,
  mode: str,
  entry: str,
  parallel_text_encoder: bool,
):
  """Parallelized text encoders stay resident on device; unparallelized ones still stream."""
  args = _offload_args(
    adaln_online=mode == "adaln_online",
    adaln_host_residency=mode == "adaln_host_residency",
  )
  if entry == "ray":
    # Ray workers pass only `_ray_adaln_kwargs` (no `parallel_text_encoder`), so residency must
    # inspect the module's parallelized state rather than CLI flags.
    args = argparse.Namespace(
      adaln_online=args.adaln_online,
      adaln_host_residency=args.adaln_host_residency,
      **_ray_adaln_kwargs(args),
    )
    assert not hasattr(args, "parallel_text_encoder")

  transformer = _TinyAdalnTransformer()
  text_encoder = torch.nn.Linear(4, 4, bias=False)
  if parallel_text_encoder:
    text_encoder._is_parallelized = True
  pipe = _fake_modular_pipeline({
    "transformer": transformer,
    "text_encoder": text_encoder,
    "vae": torch.nn.Linear(4, 4, bias=False),
  })
  pipe._internal_dict = argparse.Namespace(sample_sigmas=[1.0, 0.5, 0.0])

  device = torch.device("cpu")
  applied = []
  moved_to = []
  orig_to = text_encoder.to

  def _record_to(*to_args, **to_kwargs):
    moved_to.append(to_args[0] if to_args else to_kwargs.get("device"))
    return orig_to(*to_args, **to_kwargs)

  monkeypatch.setattr(offload_components, "get_rank_device", lambda: (0, device))
  monkeypatch.setattr(
    offload_components,
    "layerwise_cpu_offload",
    lambda module, **kwargs: applied.append(module) or "handle",
  )
  monkeypatch.setattr(text_encoder, "to", _record_to)

  assert offload_components.maybe_adaln_host_residency(args, pipe) is True
  expected_applied = [] if mode == "adaln_online" else [transformer]
  if not parallel_text_encoder:
    expected_applied.append(text_encoder)
  assert applied == expected_applied
  assert moved_to == ([device] if parallel_text_encoder else [])


@pytest.mark.parametrize("overrides", [
  {
    "quantize": False,
    "parallel_type": ""
  },
  {
    "quantize": True,
    "parallel_type": ""
  },
  {
    "quantize": False,
    "parallel_type": "tp"
  },
])
@pytest.mark.parametrize("flag", ["cuda_graph", "compile_full_graph"])
def test_adaln_online_skips_adaln_proj_and_allows_compile_graphs(monkeypatch, overrides, flag):
  """`adaln_online` moves sibling subtrees via `.to()`, skips `adaln_proj`, and permits graphs."""
  from cache_dit.offload import adaln_plan

  transformer = _TinyAdalnTransformer()
  pipe = _fake_modular_pipeline({"transformer": transformer})
  pipe._internal_dict = argparse.Namespace(sample_sigmas=[1.0, 0.5, 0.0])
  calls = []
  for name in ("time_embedder", "adaln_proj"):
    mod = getattr(transformer, name)
    orig = mod.to
    monkeypatch.setattr(mod,
                        "to",
                        lambda *a, _n=name, _o=orig, **k: calls.append(_n) or _o(*a, **k))
  monkeypatch.setattr(offload_components, "get_rank_device", lambda: (0, torch.device("cpu")))
  monkeypatch.setattr(adaln_plan, "install_adaln_plan_cache", lambda *a, **k: (1, 1))

  args = _offload_args(adaln_online=True, compile=True, **{flag: True, **overrides})
  assert offload_components.maybe_adaln_host_residency(args, pipe) is True
  assert calls == ["time_embedder"]


@pytest.mark.skipif(
  not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
  reason="torchao fp8 _scaled_mm requires sm89+ CUDA",
)
def test_move_to_device_without_adaln_preserves_torchao_quantized_weights():
  """Subtree `.to()` keeps TorchAO `Float8Tensor` runnable and leaves `adaln_proj` on CPU."""
  pytest.importorskip("torchao")
  from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_

  torch.manual_seed(0)
  module = _TinyAdalnTransformer()
  module.proj = torch.nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
  quantize_(module.proj, Float8DynamicActivationFloat8WeightConfig())
  offload_components._move_to_device_without_adaln(module, torch.device("cuda", 0))

  assert module.adaln_proj.linear.weight.device.type == "cpu"
  assert module.time_embedder.weight.device.type == module.proj.weight.device.type == "cuda"
  assert type(module.proj.weight.data).__module__.startswith("torchao")
  with torch.no_grad():
    assert module.proj(torch.randn(4, 64, device="cuda:0", dtype=torch.bfloat16)).shape == (4, 64)


def test_adaln_online_text_flag_streams_parallelized_tp_text_encoder(monkeypatch):
  """`adaln_online,text=true` streams TP text encoders while blocking SP/overlap transformers."""
  from cache_dit.cli.offload import _resolve_cli_offload, parse_offload_params
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    ColumnParallelLinear,
    LinearShardSpec,
    SequenceGatherSpec,
    TPGroupRuntime,
  )
  from cache_dit.distributed.tensor_parallel.sequence_parallel import (
    install_sequence_parallel_hooks,
    remove_sequence_parallel_hooks,
  )
  from cache_dit.offload.layerwise import _supports_tensor_state_mirror

  class _StubGroup:
    group_name = "tp_te_test"

  monkeypatch.setattr(torch.distributed, "get_world_size", lambda _g=None: 1)
  monkeypatch.setattr(torch.distributed, "get_rank", lambda _g=None: 0)

  cli_true = argparse.Namespace(offload_params=parse_offload_params("adaln_online,text=true"))
  _resolve_cli_offload(cli_true)
  assert cli_true.offload_text_encoder is True
  assert _ray_adaln_kwargs(cli_true)["offload_text_encoder"] is True

  cli_false = argparse.Namespace(offload_params=parse_offload_params("adaln_online,text=false"))
  _resolve_cli_offload(cli_false)
  assert cli_false.offload_text_encoder is False

  runtime = TPGroupRuntime(_StubGroup())
  shared_par_cfg = ParallelismConfig(tp_size=2, tp_overlap=True, tp_sequence_parallel=True)
  text_encoder = torch.nn.Sequential(
    ColumnParallelLinear(
      torch.nn.Linear(4, 4, bias=False),
      runtime,
      LinearShardSpec(mode="colwise"),
      ActivationLayout("replicate", "replicate"),
    ))
  text_encoder._is_parallelized = True
  text_encoder._parallelism_config = shared_par_cfg
  text_encoder._parallelized_component = "text_encoder"

  transformer = _TinyAdalnTransformer()
  transformer._is_parallelized = True
  transformer._parallelism_config = shared_par_cfg
  pipe = _fake_modular_pipeline({"transformer": transformer, "text_encoder": text_encoder})
  pipe._internal_dict = argparse.Namespace(sample_sigmas=[1.0, 0.5, 0.0])

  monkeypatch.setattr(offload_components, "get_rank_device", lambda: (0, torch.device("cpu")))
  args = _offload_args(adaln_online=True, offload_text_encoder=True, parallel_type="tp")
  assert offload_components.maybe_adaln_host_residency(args, pipe) is True

  handles = get_layerwise_offload_handles(text_encoder)
  assert len(handles) == 1
  assert _supports_tensor_state_mirror(text_encoder[0].linear) is True
  assert all(len(target.tensor_states) > 0 for target in handles[0].targets)
  fired: list[bool] = []
  text_encoder[0].linear.register_forward_pre_hook(lambda _m, _a: fired.append(True))
  assert text_encoder(torch.randn(1, 4)).shape == (1, 4)
  assert fired == [True]
  remove_layerwise_offload(text_encoder)

  # A transformer carrying tp_overlap or TP-SP hooks is rejected by layerwise/sequential offload.
  with pytest.raises(ValueError, match="tp_overlap"):
    layerwise_offload(transformer, onload_device="cpu")

  sp_mod = torch.nn.Module()
  sp_mod.fc = torch.nn.Linear(4, 4)
  sp_mod._is_parallelized = True
  sp_mod._parallelism_config = shared_par_cfg
  sp_mod._cache_dit_tp_runtime = runtime
  install_sequence_parallel_hooks(sp_mod, {"fc": SequenceGatherSpec()}, runtime)
  with pytest.raises(ValueError, match="offload type 'layerwise'"):
    layerwise_offload(sp_mod, onload_device="cpu")
  with pytest.raises(ValueError, match="offload type 'sequential_cpu_offload'"):
    offload_components.maybe_cpu_offload(
      _offload_args(sequential_cpu_offload=True),
      _fake_modular_pipeline({"transformer": sp_mod}),
    )

  # Removing parallel stats clears metadata while preserving structural SP hooks; explicit
  # remove_sequence_parallel_hooks detaches SP hooks on an OptimizedModule cleanly.
  from cache_dit.distributed.dispatch import remove_parallelism_stats

  compiled_sp = torch.compile(sp_mod, backend="eager")
  remove_parallelism_stats(compiled_sp)
  assert not hasattr(sp_mod, "_is_parallelized") and hasattr(sp_mod, "_cache_dit_tp_sp_hooks")
  assert hasattr(sp_mod, "_cache_dit_tp_runtime")
  remove_sequence_parallel_hooks(compiled_sp)
  assert not hasattr(sp_mod, "_cache_dit_tp_sp_hooks")
  assert not hasattr(sp_mod, "_cache_dit_hook") and not hasattr(sp_mod.fc, "_cache_dit_hook")

  # Removing SP hooks installed directly on an already-compiled OptimizedModule restores forward.
  compiled_first = torch.compile(torch.nn.Linear(4, 4), backend="eager")
  install_sequence_parallel_hooks(compiled_first, {"": SequenceGatherSpec()}, runtime)
  remove_sequence_parallel_hooks(compiled_first)
  assert "_cache_dit_tp_sp_hooks" not in compiled_first.__dict__
  assert "_cache_dit_hook" not in compiled_first.__dict__
  assert compiled_first(torch.randn(1, 2, 4)).shape == (1, 2, 4)
