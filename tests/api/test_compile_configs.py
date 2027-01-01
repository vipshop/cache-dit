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


def test_precision_plan_equal_length_conflicts_fail_closed(monkeypatch):
  """Equal-length conflicting patterns raise on every native path before mutation."""
  from torch import nn

  from cache_dit.quantization import QuantizeConfig, precision_plan, quantize
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.native_select import select_native_targets
  from cache_dit.quantization.precision_plan import collect_explicit_meta, resolve_quant_type
  from cache_dit.quantization.shard import resolve_layer_quant_type

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
  fp8_types = frozenset(
    {"float8_per_row", "float8_per_tensor", "float8_per_block", "float8_weight_only"})

  class Toy(nn.Module):

    def __init__(self):
      super().__init__()
      self.attn = nn.Module()
      self.attn.to_k = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
      self.attn.x_to_q = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
      self.proj_out = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

  plans = ({
    "x_to": "float8_weight_only",
    "to_q": "float8_per_row"
  }, {
    "to_q": "float8_per_row",
    "x_to": "float8_weight_only"
  })
  assert resolve_layer_quant_type(("to_q", ), "float8_per_row",
                                  {"to_q": "float8_weight_only"}) == "float8_weight_only"
  assert resolve_layer_quant_type(("abcde", ), "float8_per_row", {
    "abc": "float8_weight_only",
    "cde": "float8_weight_only"
  }) == "float8_weight_only"
  assert resolve_layer_quant_type(("none", ), "float8_per_row",
                                  {"abc": "float8_weight_only"}) == "float8_per_row"
  for plan in plans:
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      resolve_layer_quant_type(("x_to_q", ), "float8_per_row", plan)
    qtype, matched, conflicts = resolve_quant_type(("x_to_q", ), "float8_per_row", plan)
    assert qtype == "float8_per_row" and sorted(matched) == ["to_q", "x_to"]
    assert {pattern for pattern, _ in conflicts} == {"x_to", "to_q"}
    fp8_config = QuantizeConfig(backend="cache_dit",
                                quant_type="float8_per_row",
                                regional_quantize=False,
                                exclude_layers=[],
                                precision_plan=plan)
    for resolve_conflicts in (True, False):
      for only_layers in (None, {"attn.to_k"}):
        with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
          select_native_targets(Toy(),
                                fp8_config,
                                allowed_types=fp8_types,
                                label="cache-dit FP8",
                                log_tag="FP8",
                                only_layers=only_layers,
                                resolve_conflicts=resolve_conflicts)
    for exclude_layers in ([], ["x_to_q"]):
      model = Toy()
      with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
        quantize(
          model,
          QuantizeConfig(backend="cache_dit",
                         quant_type="float8_per_row",
                         regional_quantize=False,
                         exclude_layers=exclude_layers,
                         precision_plan=plan))
      assert type(model.attn.to_k) is nn.Linear
      assert type(model.attn.x_to_q) is nn.Linear
      assert not hasattr(model, "_is_quantized")
    nvfp4_config = QuantizeConfig(backend="cache_dit",
                                  quant_type="nvfp4",
                                  regional_quantize=False,
                                  exclude_layers=[],
                                  precision_plan={
                                    "x_to": "nvfp4_weight_only",
                                    "to_q": "nvfp4"
                                  })
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      quantize(Toy(), nvfp4_config)
    mixed_config = QuantizeConfig(backend="cache_dit",
                                  quant_type="nvfp4",
                                  regional_quantize=False,
                                  exclude_layers=[],
                                  precision_plan={
                                    "x_to": "float8_per_row",
                                    "to_q": "nvfp4_weight_only"
                                  })
    mixed = Toy()
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      quantize(mixed, mixed_config)
    assert type(mixed.attn.x_to_q) is nn.Linear and not hasattr(mixed, "_is_quantized")
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      collect_explicit_meta(Toy(), mixed_config, {}, {})


def test_precision_plan_exclude_visibility_and_log_counts(monkeypatch):
  """Excluded plan patterns warn, excluded counts balance, and plan types are logged."""
  from torch import nn

  from cache_dit.quantization import QuantizeConfig, native_select, precision_plan, quantize
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.native_select import NativeSelection, select_native_targets
  from cache_dit.quantization.precision_plan import collect_explicit_meta

  import importlib

  from cache_dit.quantization.fp8.linear import QW8A8Linear, QW8A16Linear

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

  @classmethod
  def _fp8(cls, linear, mode):
    tag = f"{cls.__name__}:{mode}"
    fake = nn.Module()
    fake.tag = tag
    fake.weight = torch.nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
    fake.bias = linear.bias
    return fake

  monkeypatch.setattr(QW8A8Linear, "from_linear", _fp8)
  monkeypatch.setattr(QW8A16Linear, "from_linear", _fp8)
  fp8_mod = importlib.import_module("cache_dit.quantization.fp8.quantize")
  warnings: list[str] = []
  infos: list[str] = []

  def _capture(bucket):

    def _spy(msg, *args, **kwargs):
      del kwargs
      bucket.append(msg % args if args else str(msg))

    return _spy

  monkeypatch.setattr(native_select.logger, "warning", _capture(warnings))
  monkeypatch.setattr(precision_plan.logger, "warning", _capture(warnings))
  monkeypatch.setattr(fp8_mod.logger, "info", _capture(infos))

  class Toy(nn.Module):

    def __init__(self):
      super().__init__()
      self.first = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
      self.keep = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
      self.drop_mod = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
      self.bad = nn.Linear(8, 8, bias=False, dtype=torch.float32)

  fp8_types = frozenset(
    {"float8_per_row", "float8_per_tensor", "float8_per_block", "float8_weight_only"})
  config = QuantizeConfig(backend="cache_dit",
                          quant_type="float8_per_row",
                          regional_quantize=False,
                          precision_plan={"drop_mod": "float8_weight_only"})
  selection = select_native_targets(Toy(),
                                    config,
                                    allowed_types=fp8_types,
                                    label="cache-dit FP8",
                                    log_tag="FP8")
  assert NativeSelection._fields == ("targets", "skipped_layers", "num_linear", "regions")
  assert len(selection) == 4
  targets, skipped, num_linear, _regions = selection
  assert {target.full_name for target in targets} == {"first", "keep"}
  assert set(skipped) == {"bad"}
  excluded_count = max(num_linear - len(targets) - len(skipped), 0)
  assert len(targets) + len(skipped) + excluded_count == num_linear == 4
  assert excluded_count == 1
  assert any("'drop_mod' (1 excluded, 0 filtered)" in msg and "exclude_layers" in msg
             for msg in warnings), warnings

  warnings.clear()
  explicit = collect_explicit_meta(
    Toy(),
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   regional_quantize=False,
                   precision_plan={
                     "drop_mod": "nvfp4",
                     "does_not_exist": "nvfp4",
                     "keep": "nvfp4_weight_only"
                   }), {}, {})
  assert "drop_mod" not in explicit and "keep" in explicit
  assert any("'drop_mod'" in msg and "excluded by exclude_layers" in msg for msg in warnings)
  assert any("'does_not_exist'" in msg and "did not match any quantizable layer." in msg
             for msg in warnings)
  assert not any("'keep'" in msg for msg in warnings)

  warnings.clear()
  infos.clear()
  model = Toy()
  quantize(
    model,
    QuantizeConfig(backend="cache_dit",
                   quant_type="float8_per_row",
                   regional_quantize=False,
                   precision_plan={"first": "float8_weight_only"}))
  assert model.first.tag == "QW8A16Linear:per_row"
  assert model.keep.tag == "QW8A8Linear:per_row"
  assert type(model.drop_mod) is nn.Linear and type(model.bad) is nn.Linear
  assert any(
    "Quantized 2/4 linear layers" in msg
    and "[plan: float8_per_row: 1, float8_weight_only: 1]" in msg and "1 skipped, 1 excluded" in msg
    for msg in infos), infos


def _qk02_spec(n_pad, k_pad, mode, collective):
  return SimpleNamespace(n_pad=n_pad, k_pad=k_pad, mode=mode, collective=collective)


def _qk02_nvfp4_spec(collective):
  return _qk02_spec(128, 64, "nvfp4", collective) if collective == "all_reduce" else None


def _qk02_any_spec(mode, n_pad=64, k_pad=64):
  return lambda collective: _qk02_spec(n_pad, k_pad, mode, collective)


def _qk02_quantized_inner(spec_fn=None):
  inner = SimpleNamespace(qweight=torch.empty(0))
  if spec_fn is not None:
    inner.tp_overlap_spec = spec_fn
  return inner


def _qk02_bf16_inner(n=8, k=8):
  return torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)


def _qk02_layer(cls, inner, *, tp_size=2, input_layout, output_layout, full_out=0):
  layer = object.__new__(cls)
  torch.nn.Module.__init__(layer)
  layer.linear = inner
  layer.runtime = SimpleNamespace(tp_size=tp_size, tp_group=None)
  layer.layout = SimpleNamespace(input_layout=input_layout, output_layout=output_layout)
  layer.shard_spec = SimpleNamespace(full_out_features=full_out, packed_blocks=(full_out or 1, ))
  layer._overlap_plan = None
  return layer


def _qk02_ar(inner, *, tp_size=2):
  from cache_dit.distributed.tensor_parallel.layers import RowParallelLinear
  return _qk02_layer(RowParallelLinear,
                     inner,
                     tp_size=tp_size,
                     input_layout="shard_last",
                     output_layout="replicate")


def _qk02_rs(inner):
  from cache_dit.distributed.tensor_parallel.layers import RowParallelLinear
  return _qk02_layer(RowParallelLinear, inner, input_layout="shard_last", output_layout="shard_seq")


def _qk02_ag(inner):
  from cache_dit.distributed.tensor_parallel.layers import ColumnParallelLinear
  return _qk02_layer(ColumnParallelLinear,
                     inner,
                     input_layout="shard_seq",
                     output_layout="shard_last")


class _Qk02Toy(torch.nn.Module):

  def __init__(self, **layers):
    super().__init__()
    for name, layer in layers.items():
      setattr(self, name, layer)


def _qk02_env(monkeypatch):
  from cache_dit.distributed import tp_overlap as tp_overlap_mod
  from cache_dit.kernels.gc_tp import GcTpSession

  monkeypatch.setattr(tp_overlap_mod, "current_platform", SimpleNamespace(device_type="cuda"))
  monkeypatch.setattr(tp_overlap_mod, "_device_error_for_layers", lambda modules: None)
  monkeypatch.setattr(tp_overlap_mod.dist, "is_initialized", lambda: False)
  opened = []
  warnings = []

  def _fake_open(group, specs, **_kwargs):
    opened.append((group, list(specs)))
    return GcTpSession(SimpleNamespace(close=lambda *_args: None), [],
                       list(range(1,
                                  len(specs) + 1)))

  monkeypatch.setattr(tp_overlap_mod, "open_gc_tp_session", _fake_open)
  monkeypatch.setattr(tp_overlap_mod.logger, "warning",
                      lambda message, *_args, **_kw: warnings.append(message))
  return tp_overlap_mod, opened, warnings


def test_qk02_tp_overlap_all_quantized_covered_no_warning(monkeypatch) -> None:
  mod, opened, warnings = _qk02_env(monkeypatch)
  model = _Qk02Toy(
    fp8_ar=_qk02_ar(_qk02_quantized_inner(_qk02_any_spec("per_row"))),
    nvfp4_ar=_qk02_ar(_qk02_quantized_inner(_qk02_nvfp4_spec)),
    svdq_ar=_qk02_ar(_qk02_quantized_inner(_qk02_any_spec("svdq_w8a8", 128, 128))),
  )
  sessions = mod.enable_tp_overlap([model])
  assert sessions
  assert warnings == []
  assert opened[0][1] == [
    (64, 64, "per_row", "all_reduce"),
    (128, 64, "nvfp4", "all_reduce"),
    (128, 128, "svdq_w8a8", "all_reduce"),
  ]
  mod.release_tp_overlap(model)


def test_qk02_tp_overlap_mixed_skips_warn_once(monkeypatch) -> None:
  mod, opened, warnings = _qk02_env(monkeypatch)
  model = _Qk02Toy(
    nvfp4_ar=_qk02_ar(_qk02_quantized_inner(_qk02_nvfp4_spec)),
    nvfp4_rs=_qk02_rs(_qk02_quantized_inner(_qk02_nvfp4_spec)),
    nvfp4_ag=_qk02_ag(_qk02_quantized_inner(_qk02_nvfp4_spec)),
    tp8_svdq=_qk02_ar(_qk02_quantized_inner(_qk02_any_spec("svdq_w8a8")), tp_size=8),
    missing_spec=_qk02_ar(_qk02_quantized_inner()),
    bf16_aligned=_qk02_ar(_qk02_bf16_inner()),
    bf16_unaligned=_qk02_ar(_qk02_bf16_inner(n=6)),
  )
  sessions = mod.enable_tp_overlap([model])
  assert sessions
  assert len(warnings) == 1
  message = warnings[0]
  assert "covers 2/7 collective TP layers" in message
  assert "1 quantized overlapped" in message
  assert "4 quantized skipped" in message
  assert "collective_unsupported=2" in message
  assert "missing_tp_overlap_spec=1" in message
  assert "tp8_mode_unsupported=1" in message
  assert "1 non-quantized skipped" in message
  assert "keep the default collective path" in message
  assert "nvfp4_ag (collective_unsupported)" in message
  assert "missing_spec (missing_tp_overlap_spec)" in message
  assert model.nvfp4_ar.is_overlap_active() and model.bf16_aligned.is_overlap_active()
  for name in ("nvfp4_rs", "nvfp4_ag", "tp8_svdq", "missing_spec", "bf16_unaligned"):
    assert not getattr(model, name).is_overlap_active(), name
  assert opened[0][1] == [(8, 8, "bf16", "all_reduce"), (128, 64, "nvfp4", "all_reduce")]
  mod.release_tp_overlap(model)


def test_qk02_tp_overlap_bf16_unaligned_skip_not_reported_as_quantized(monkeypatch) -> None:
  mod, _, warnings = _qk02_env(monkeypatch)
  model = _Qk02Toy(bf16_unaligned=_qk02_ar(_qk02_bf16_inner(n=6)))
  scan = mod._OverlapScan()
  assert mod._collect_entries([model], scan=scan) == {}
  coverage = scan.coverage_for(None)
  assert (coverage.collective_layers, coverage.overlapped_layers) == (1, 0)
  assert coverage.skipped_quantized_reasons == {}
  assert coverage.skipped_non_quantized == 1
  assert mod._coverage_warning_message([coverage]) is None
  aligned = _Qk02Toy(bf16_aligned=_qk02_ar(_qk02_bf16_inner()))
  assert mod.enable_tp_overlap([aligned]) and warnings == []
  mod.release_tp_overlap(aligned)


def test_qk02_tp_overlap_svdq_without_spec_still_fails_closed(monkeypatch) -> None:
  from cache_dit.quantization.svdquant.wNa4 import SVDQW4A4Linear

  mod, _, warnings = _qk02_env(monkeypatch)
  layer = _qk02_ar(SVDQW4A4Linear(64, 64, rank=32, bias=False, torch_dtype=torch.bfloat16))
  with pytest.raises(ValueError, match="tp_overlap does not support SVDQ layer 'svdq'"):
    mod._entry_for_layer(layer, "svdq")
  with pytest.raises(ValueError, match="tp_overlap does not support SVDQ layer 'svdq'"):
    mod.enable_tp_overlap([_Qk02Toy(svdq=layer)])
  assert warnings == []


def test_qk02_tp_overlap_reenable_restarts_counts(monkeypatch) -> None:
  mod, _, warnings = _qk02_env(monkeypatch)
  model = _Qk02Toy(
    nvfp4_ar=_qk02_ar(_qk02_quantized_inner(_qk02_nvfp4_spec)),
    nvfp4_rs=_qk02_rs(_qk02_quantized_inner(_qk02_nvfp4_spec)),
  )
  first = mod.enable_tp_overlap([model])
  assert len(warnings) == 1 and "covers 1/2 collective TP layers" in warnings[0]
  mod.release_tp_overlap(model)
  assert not model.nvfp4_ar.is_overlap_active()
  second = mod.enable_tp_overlap([model])
  assert second is not first
  assert len(warnings) == 2 and warnings[1] == warnings[0]
  mod.release_tp_overlap(model)


def test_qk02_tp_overlap_zero_match_group_reported(monkeypatch) -> None:
  mod, opened, warnings = _qk02_env(monkeypatch)
  group_a, group_b = object(), object()
  a_ar = _qk02_ar(_qk02_quantized_inner(_qk02_nvfp4_spec))
  a_ar.runtime.tp_group = group_a
  b_missing_1 = _qk02_ar(_qk02_quantized_inner())
  b_missing_1.runtime.tp_group = group_b
  b_missing_2 = _qk02_ar(_qk02_quantized_inner())
  b_missing_2.runtime.tp_group = group_b
  model = _Qk02Toy(a_ar=a_ar, b_missing_1=b_missing_1, b_missing_2=b_missing_2)
  sessions = mod.enable_tp_overlap([model])
  assert len(sessions) == 1 and len(opened) == 1
  assert len(warnings) == 1
  message = warnings[0]
  assert "covers 1/3 collective TP layers" in message
  assert "1 quantized overlapped, 0 non-quantized overlapped" in message
  assert "2 quantized skipped" in message
  assert "missing_tp_overlap_spec=2" in message
  assert "b_missing_1 (missing_tp_overlap_spec)" in message
  assert "b_missing_2 (missing_tp_overlap_spec)" in message
  mod.release_tp_overlap(model)


def test_qk02_tp_overlap_scan_counts_skipped_only_groups(monkeypatch) -> None:
  mod, _, warnings = _qk02_env(monkeypatch)
  group_a, group_b = object(), object()
  a_rs = _qk02_rs(_qk02_quantized_inner(_qk02_nvfp4_spec))
  a_rs.runtime.tp_group = group_a
  b_missing_1 = _qk02_ar(_qk02_quantized_inner())
  b_missing_1.runtime.tp_group = group_b
  b_missing_2 = _qk02_ar(_qk02_quantized_inner())
  b_missing_2.runtime.tp_group = group_b
  model = _Qk02Toy(a_rs=a_rs, b_missing_1=b_missing_1, b_missing_2=b_missing_2)
  scan = mod._OverlapScan()
  assert mod._collect_entries([model], scan=scan) == {}
  assert len(scan.all_coverages()) == 2
  message = mod._coverage_warning_message(scan.all_coverages())
  assert message is not None
  assert "covers 0/3 collective TP layers" in message
  assert "0 quantized overlapped, 0 non-quantized overlapped" in message
  assert "3 quantized skipped" in message
  assert "collective_unsupported=1" in message
  assert "missing_tp_overlap_spec=2" in message
  with pytest.raises(ValueError, match="none were found"):
    mod.enable_tp_overlap([model])
  assert warnings == []
