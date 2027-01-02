"""CLI/YAML ``exclude_layers`` empty-set and auto-precision replay inheritance tests."""

import argparse
import json

import pytest
import torch

from cache_dit.cli.entrypoint import get_base_args, maybe_postprocess_args
from cache_dit.cli.quantize import build_quantize_config
from cache_dit.launch_config import (
  _normalize_exclude_layers,
  _replay_plan_exclude_layers,
  load_launch_config,
)
from cache_dit.quantization import QuantizeConfig, dump_auto_precision_plan, quantize
from cache_dit.quantization.auto_precision_plan import (
  _validate_plan_exclusions,
  validate_auto_precision_plan_data,
)
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.config import DEFAULT_EXCLUDE_LAYERS

DEFAULT = list(DEFAULT_EXCLUDE_LAYERS)
PROJ_OUT_PLAN_EXCLUDES = ["proj_out"]


@pytest.fixture
def parser():
  return get_base_args(parse=False)


@pytest.fixture
def allow_native(monkeypatch):
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


def _minimal_plan_payload(report=None):
  layers = {
    "blocks.0.attn.to_k": {
      "candidate_names": ["blocks.0.attn.to_k"],
      "low_reason": None,
      "high_reason": "toy",
    },
    "blocks.0.attn.to_q": {
      "candidate_names": ["blocks.0.attn.to_q"],
      "low_reason": None,
      "high_reason": None,
    },
  }
  plan = {
    "format_version": 1,
    "match": "exact",
    "model": {
      "class": "tests.toy:Model",
      "candidate_fingerprint": "a" * 64,
    },
    "low_quant_type": "nvfp4",
    "high_layers": {
      "blocks.0.attn.to_k": "float8_per_row"
    },
    "low_layers": {
      "blocks.0.attn.to_q": "nvfp4"
    },
    "candidate_layers": sorted(layers),
    "supported_low_layers": sorted(layers),
    "layer_metadata": {
      name: {
        "candidate_names": entry["candidate_names"],
        "num_params": 64,
        "weight_shape": [8, 8],
        "low_reason": entry["low_reason"],
        "high_reason": entry["high_reason"],
        "shard_mode": None,
        "tp_size": 1,
        "has_bias": False,
      }
      for name, entry in layers.items()
    },
    "fp4_kwargs": {},
    "topology": {
      "world_size": 1
    },
  }
  if report is not None:
    plan["report"] = report
  return plan


def _write_plan(tmp_path, name, report="omit"):
  plan = _minimal_plan_payload(None if report == "omit" else report)
  path = tmp_path / name
  dump_auto_precision_plan(path, plan)
  return path


def _cli_args(parser, quantize_text):
  return maybe_postprocess_args(parser.parse_args(["--quantize-config", quantize_text]))


def _replay_text(plan_path, extra=""):
  return f"nvfp4,cache_dit,regional_quantize=false{extra},auto_precision=policy=replay+plan_path={plan_path}"


def test_normalize_exclude_layers_three_states_and_order():
  assert _normalize_exclude_layers(None) is None
  assert _normalize_exclude_layers([]) == []
  assert _normalize_exclude_layers(PROJ_OUT_PLAN_EXCLUDES) == DEFAULT + PROJ_OUT_PLAN_EXCLUDES
  assert _normalize_exclude_layers(["mod", "proj_out", "proj_out",
                                    "embed"]) == DEFAULT + ["proj_out"]
  assert DEFAULT == ["embedder", "embed", "modulation", "mod"]


def test_cli_exclude_layers_three_states(parser, allow_native):
  args = _cli_args(parser, "float8_per_row")
  assert args.quantize_exclude_layers is None
  assert build_quantize_config(args).exclude_layers == DEFAULT

  args = _cli_args(parser, "float8_per_row,exclude_layers=")
  assert args.quantize_exclude_layers == []
  assert build_quantize_config(args).exclude_layers == []

  args = _cli_args(parser, "float8_per_row,exclude_layers=proj_out")
  assert args.quantize_exclude_layers == ["proj_out"]
  assert build_quantize_config(args).exclude_layers == DEFAULT + ["proj_out"]

  args = _cli_args(parser, "float8_per_row,exclude_layers=mod+proj_out")
  assert args.quantize_exclude_layers == ["mod", "proj_out"]
  assert build_quantize_config(args).exclude_layers == DEFAULT + ["proj_out"]


@pytest.mark.parametrize(
  "section, expected",
  [
    ({
      "quant_type": "nvfp4",
      "backend": "cache_dit"
    }, DEFAULT),
    ({
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "exclude_layers": []
    }, []),
    ({
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "exclude_layers": ["proj_out"]
    }, DEFAULT + ["proj_out"]),
    ({
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "exclude_layers": ["mod", "proj_out"]
    }, DEFAULT + ["proj_out"]),
  ],
)
def test_launch_yaml_and_cli_exclude_layers_agree(parser, allow_native, section, expected):
  launch = load_launch_config({"quantize": section})
  direct = launch.cache_kwargs()["quantize_config"].exclude_layers
  args = parser.parse_args([])
  args.launch_config = launch
  args = maybe_postprocess_args(args)
  from_cli = build_quantize_config(args).exclude_layers
  assert direct == expected
  assert from_cli == expected


def test_replay_without_explicit_exclude_inherits_exact_plan_patterns(parser, allow_native,
                                                                      tmp_path):
  custom_plan = _write_plan(tmp_path, "custom.json", report={"exclude_layers": ["proj_out"]})
  args = _cli_args(parser, _replay_text(custom_plan))
  assert args.quantize_exclude_layers == PROJ_OUT_PLAN_EXCLUDES
  assert args._quantize_exclude_layers_inherited == PROJ_OUT_PLAN_EXCLUDES
  config = build_quantize_config(args)
  assert config.exclude_layers == PROJ_OUT_PLAN_EXCLUDES
  _validate_plan_exclusions(
    validate_auto_precision_plan_data(_minimal_plan_payload({"exclude_layers": ["proj_out"]})),
    config)

  empty_plan = _write_plan(tmp_path, "empty.json", report={"exclude_layers": []})
  args = _cli_args(parser, _replay_text(empty_plan))
  assert args.quantize_exclude_layers == []
  assert args._quantize_exclude_layers_inherited == []
  assert build_quantize_config(args).exclude_layers == []

  default_plan = _write_plan(tmp_path, "default.json", report={"exclude_layers": DEFAULT})
  args = _cli_args(parser, _replay_text(default_plan))
  assert args.quantize_exclude_layers == DEFAULT
  assert build_quantize_config(args).exclude_layers == DEFAULT


def test_replay_inheritance_matches_yaml_cache_kwargs(parser, allow_native, tmp_path):
  for name, recorded in (("custom", ["proj_out"]), ("empty", []), ("default", DEFAULT)):
    plan_path = _write_plan(tmp_path, f"{name}.json", report={"exclude_layers": recorded})
    section = {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "regional_quantize": False,
      "auto_precision": {
        "policy": "replay",
        "plan_path": str(plan_path)
      },
    }
    launch = load_launch_config({"quantize": section})
    direct = launch.cache_kwargs()["quantize_config"].exclude_layers
    args = parser.parse_args([])
    args.launch_config = launch
    args = maybe_postprocess_args(args)
    from_cli = build_quantize_config(args).exclude_layers
    assert direct == recorded
    assert from_cli == recorded


def test_replay_without_report_or_exclude_key_keeps_defaults(parser, allow_native, tmp_path):
  no_report = _write_plan(tmp_path, "no_report.json")
  args = _cli_args(parser, _replay_text(no_report))
  config = build_quantize_config(args)
  assert config.exclude_layers == DEFAULT
  _validate_plan_exclusions(validate_auto_precision_plan_data(_minimal_plan_payload()), config)

  no_key = _write_plan(tmp_path, "no_key.json", report={"policy": "fixed_role"})
  assert _replay_plan_exclude_layers({"policy": "replay", "plan_path": str(no_key)}) is None
  args = _cli_args(parser, _replay_text(no_key))
  config = build_quantize_config(args)
  assert config.exclude_layers == DEFAULT
  _validate_plan_exclusions(
    validate_auto_precision_plan_data(_minimal_plan_payload({"policy": "fixed_role"})), config)

  launch = load_launch_config({
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "replay",
        "plan_path": str(no_report)
      },
    }
  })
  assert launch.cache_kwargs()["quantize_config"].exclude_layers == DEFAULT


@pytest.mark.parametrize(
  "recorded, explicit, expected, should_pass",
  [
    ([], "", [], True),
    ([], "embedder+embed+modulation+mod", DEFAULT, False),
    ([], "proj_out", DEFAULT + ["proj_out"], False),
    (["proj_out"], "", [], False),
    (["proj_out"], "embedder+embed+modulation+mod", DEFAULT, False),
    (["proj_out"], "proj_out", DEFAULT + ["proj_out"], False),
    (DEFAULT, "embedder+embed+modulation+mod", DEFAULT, True),
    (DEFAULT, "", [], False),
  ],
)
def test_replay_explicit_exclude_is_fail_closed(parser, allow_native, tmp_path, recorded, explicit,
                                                expected, should_pass):
  plan_path = _write_plan(tmp_path, "plan.json", report={"exclude_layers": recorded})
  args = _cli_args(parser, _replay_text(plan_path, f",exclude_layers={explicit}"))
  assert args._quantize_exclude_layers_inherited is None
  config = build_quantize_config(args)
  assert config.exclude_layers == expected
  plan = validate_auto_precision_plan_data(_minimal_plan_payload({"exclude_layers": recorded}))
  if should_pass:
    _validate_plan_exclusions(plan, config)
  else:
    with pytest.raises(ValueError, match="exclude_layers mismatch"):
      _validate_plan_exclusions(plan, config)


def test_non_replay_policy_never_inherits(parser, allow_native, tmp_path):
  assert _replay_plan_exclude_layers({"policy": "fixed_role", "plan_path": "/missing.json"}) is None
  assert _replay_plan_exclude_layers({
    "policy": "replay",
    "enabled": False,
    "plan_path": "/missing.json"
  }) is None
  args = _cli_args(
    parser, "nvfp4,cache_dit,regional_quantize=false,"
    "auto_precision=policy=fixed_role+high_quant_type=bf16")
  assert args._quantize_exclude_layers_inherited is None
  assert build_quantize_config(args).exclude_layers == DEFAULT
  args = _cli_args(
    parser, "nvfp4,cache_dit,regional_quantize=false,exclude_layers=,"
    "auto_precision=policy=fixed_role+high_quant_type=bf16")
  assert build_quantize_config(args).exclude_layers == []


def test_plan_path_with_omitted_policy_inherits(parser, allow_native, tmp_path):
  plan_path = _write_plan(tmp_path, "plan.json", report={"exclude_layers": ["proj_out"]})
  text = (f"nvfp4,cache_dit,regional_quantize=false,"
          f"auto_precision=plan_path={plan_path}")
  args = _cli_args(parser, text)
  assert args.quantize_exclude_layers == PROJ_OUT_PLAN_EXCLUDES
  assert build_quantize_config(args).exclude_layers == PROJ_OUT_PLAN_EXCLUDES


def test_missing_plan_is_tolerated_at_config_time(parser, allow_native, tmp_path):
  missing = tmp_path / "absent.json"
  args = _cli_args(parser, _replay_text(missing))
  assert args._quantize_exclude_layers_inherited is None
  assert build_quantize_config(args).exclude_layers == DEFAULT
  launch = load_launch_config({
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "replay",
        "plan_path": str(missing)
      },
    }
  })
  assert launch.cache_kwargs()["quantize_config"].exclude_layers == DEFAULT


def test_corrupt_plan_json_fails_at_config_time(parser, allow_native, tmp_path):
  corrupt = tmp_path / "corrupt.json"
  corrupt.write_text("{not json", encoding="utf-8")
  with pytest.raises(ValueError):
    _cli_args(parser, _replay_text(corrupt))
  with pytest.raises(ValueError):
    load_launch_config({
      "quantize": {
        "quant_type": "nvfp4",
        "backend": "cache_dit",
        "auto_precision": {
          "policy": "replay",
          "plan_path": str(corrupt)
        },
      }
    }).cache_kwargs()


def test_model_exclude_hooks_keep_their_protection_lists():
  from cache_dit.cli.models.fasth3 import _fasth3_quantize_exclusions
  from cache_dit.cli.models.minimax_h3 import _minimax_h3_quantize_exclusions
  from cache_dit.cli.models.minimax_h3_image import _minimax_h3_image_quantize_exclusions
  from cache_dit.cli.models.ph3_image import _ph3_image_quantize_exclusions

  h3_layers = [
    "proj_in", "audio_proj_in", "proj_out", "audio_proj_out", "time_embedder", "rope", "adaln_proj",
    "norm_out"
  ]
  h3_image_layers = ["proj_in", "pdd_proj_out", "time_embedder", "rope", "adaln_proj", "norm_out"]
  cases = ((_minimax_h3_quantize_exclusions, h3_layers), (_minimax_h3_image_quantize_exclusions,
                                                          h3_image_layers),
           (_ph3_image_quantize_exclusions, h3_layers))
  for hook, expected in cases:
    args = argparse.Namespace(quantize=True, quantize_exclude_layers=None)
    hook(args)
    assert args.quantize_exclude_layers == expected
    args = argparse.Namespace(quantize=True, quantize_exclude_layers=[])
    hook(args)
    assert args.quantize_exclude_layers == expected
    args = argparse.Namespace(quantize=True, quantize_exclude_layers=["user_layer"])
    hook(args)
    assert args.quantize_exclude_layers == ["user_layer"]
    args = argparse.Namespace(quantize=False, quantize_exclude_layers=None)
    hook(args)
    assert args.quantize_exclude_layers is None

  args = argparse.Namespace(quantize=True, quantize_exclude_layers=None)
  _fasth3_quantize_exclusions(args)
  assert args.quantize_exclude_layers == h3_layers + ["to_gate_compress"]
  args = argparse.Namespace(quantize=True, quantize_exclude_layers=[])
  _fasth3_quantize_exclusions(args)
  assert args.quantize_exclude_layers == h3_layers + ["to_gate_compress"]
  args = argparse.Namespace(quantize=True, quantize_exclude_layers=["user_layer"])
  _fasth3_quantize_exclusions(args)
  assert args.quantize_exclude_layers == ["user_layer", "to_gate_compress"]
  args = argparse.Namespace(quantize=True,
                            quantize_exclude_layers=["to_gate_compress", "user_layer"])
  _fasth3_quantize_exclusions(args)
  assert args.quantize_exclude_layers == ["to_gate_compress", "user_layer"]
  args = argparse.Namespace(quantize=False, quantize_exclude_layers=None)
  _fasth3_quantize_exclusions(args)
  assert args.quantize_exclude_layers is None


def test_model_hooks_run_after_replay_inheritance(parser, allow_native, tmp_path):
  from cache_dit.cli.models.fasth3 import _fasth3_quantize_exclusions
  from cache_dit.cli.models.minimax_h3 import _minimax_h3_quantize_exclusions

  custom_plan = _write_plan(tmp_path, "custom.json", report={"exclude_layers": ["proj_out"]})
  args = _cli_args(parser, _replay_text(custom_plan))
  assert args._quantize_exclude_layers_inherited == ["proj_out"]
  _minimax_h3_quantize_exclusions(args)
  assert args.quantize_exclude_layers == ["proj_out"]
  assert build_quantize_config(args).exclude_layers == ["proj_out"]

  args = _cli_args(parser, _replay_text(custom_plan))
  _fasth3_quantize_exclusions(args)
  assert args.quantize_exclude_layers == ["proj_out", "to_gate_compress"]
  assert build_quantize_config(args).exclude_layers == DEFAULT + ["proj_out", "to_gate_compress"]

  empty_plan = _write_plan(tmp_path, "empty.json", report={"exclude_layers": []})
  args = _cli_args(parser, _replay_text(empty_plan))
  assert args.quantize_exclude_layers == []
  _minimax_h3_quantize_exclusions(args)
  model_layers = args.quantize_exclude_layers
  assert model_layers[0] == "proj_in" and "adaln_proj" in model_layers
  assert build_quantize_config(
    args).exclude_layers == DEFAULT + [layer for layer in model_layers if layer not in DEFAULT]


class _FakeQuantLinear(torch.nn.Module):

  def __init__(self, linear, tag):
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    self.tag = tag
    self.weight = torch.nn.Parameter(linear.weight.detach().clone() * 0.97, requires_grad=False)
    self.bias = (None if linear.bias is None else torch.nn.Parameter(linear.bias.detach().clone(),
                                                                     requires_grad=False))

  def forward(self, hidden, activation=None):
    del activation
    return torch.nn.functional.linear(hidden, self.weight, self.bias)


class _Block(torch.nn.Module):

  def __init__(self, dim=8):
    super().__init__()
    self.attn = torch.nn.Module()
    for name in ("to_q", "to_k", "to_v", "to_out"):
      setattr(self.attn, name, torch.nn.Linear(dim, dim, bias=(name == "to_q")))
    self.ff = torch.nn.Module()
    self.ff.net = torch.nn.ModuleList(
      [torch.nn.Linear(dim, dim * 2), torch.nn.Linear(dim * 2, dim)])

  def forward(self, hidden):
    attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
    return hidden + self.attn.to_out(attn) + self.ff.net[1](self.ff.net[0](hidden))


class _ToyModel(torch.nn.Module):

  def __init__(self, dim=8, nblocks=2):
    super().__init__()
    self.embed = torch.nn.Linear(dim, dim)
    self.blocks = torch.nn.ModuleList([_Block(dim) for _ in range(nblocks)])
    self.modulation = torch.nn.Linear(dim, dim)
    self.proj_out = torch.nn.Linear(dim, dim, bias=False)

  def forward(self, hidden):
    hidden = self.embed(hidden)
    for block in self.blocks:
      hidden = block(hidden)
    return self.proj_out(self.modulation(hidden))


def _install_cpu_fake_native(monkeypatch):
  from cache_dit.quantization import precision_plan
  from cache_dit.quantization.fp4 import linear as fp4_linear_mod
  from cache_dit.quantization.fp8 import linear as fp8_linear_mod

  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

  @classmethod
  def _fp4(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del quantize_device, weight_scale_search
    return _FakeQuantLinear(linear, "fp4")

  @classmethod
  def _fp8(cls, linear, mode, *, quantize_device=None):
    del quantize_device
    return _FakeQuantLinear(linear, "fp8:" + str(mode))

  monkeypatch.setattr(fp4_linear_mod.NVFP4Linear, "from_linear", _fp4)
  monkeypatch.setattr(fp4_linear_mod.NVFP4WeightOnlyLinear, "from_linear", _fp4)
  monkeypatch.setattr(fp8_linear_mod.QW8A8Linear, "from_linear", _fp8)
  monkeypatch.setattr(fp8_linear_mod.QW8A16Linear, "from_linear", _fp8)


def _toy_model(seed=7):
  torch.manual_seed(seed)
  return _ToyModel().to(torch.bfloat16).eval()


def _module_state(module):
  state = {}
  for name, param in module.named_parameters():
    state[name] = param
  for name, buffer in module.named_buffers():
    state[name] = buffer
  return state


def _toy_plan(tmp_path, name, exclude_layers):
  model = _toy_model()
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    exclude_layers=exclude_layers,
    auto_precision={
      "policy": "fixed_role",
      "high_quant_type": "float8_per_row",
      "budget_ratio": 0.5
    },
  )
  quantize(model, config)
  path = tmp_path / name
  dump_auto_precision_plan(path, model._auto_precision_plan)
  return path, model._auto_precision_plan


@pytest.mark.parametrize("label, excludes", [
  ("p1_empty", []),
  ("p2_custom", ["proj_out"]),
  ("p3_default", DEFAULT),
])
def test_toy_cli_replay_matches_python_config_and_rejects_wrong_sets(parser, monkeypatch, tmp_path,
                                                                     label, excludes):
  _install_cpu_fake_native(monkeypatch)
  plan_path, plan = _toy_plan(tmp_path, f"{label}.json", excludes)

  cli_args = _cli_args(parser, (f"nvfp4,cache_dit,regional_quantize=false,"
                                f"auto_precision=policy=replay+plan_path={plan_path}"))
  cli_config = build_quantize_config(cli_args)
  assert cli_config.exclude_layers == plan["report"]["exclude_layers"]
  python_config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    regional_quantize=False,
    exclude_layers=plan["report"]["exclude_layers"],
    auto_precision={
      "policy": "replay",
      "plan_path": str(plan_path)
    },
  )
  cli_model = _toy_model()
  quantize(cli_model, cli_config)
  python_model = _toy_model()
  quantize(python_model, python_config)
  cli_state = _module_state(cli_model)
  python_state = _module_state(python_model)
  assert set(cli_state) == set(python_state)
  for name in sorted(cli_state):
    assert torch.equal(cli_state[name], python_state[name]), name
  assert {
    name: type(module).__name__
    for name, module in cli_model.named_modules()
  } == {
    name: type(module).__name__
    for name, module in python_model.named_modules()
  }

  wrong_explicit = "embedder+embed+modulation+mod" if not excludes else ""
  if wrong_explicit != "" or excludes:
    bad_args = _cli_args(
      parser, (f"nvfp4,cache_dit,regional_quantize=false,exclude_layers={wrong_explicit},"
               f"auto_precision=policy=replay+plan_path={plan_path}"))
    bad_config = build_quantize_config(bad_args)
    if bad_config.exclude_layers != plan["report"]["exclude_layers"]:
      pristine = _toy_model()
      with pytest.raises(ValueError, match="exclude_layers mismatch"):
        quantize(pristine, bad_config)
      assert isinstance(pristine.blocks[0].attn.to_q, torch.nn.Linear)
      assert not getattr(pristine, "_is_quantized", False)


def test_toy_replay_without_report_replays_with_default_excludes(parser, monkeypatch, tmp_path):
  _install_cpu_fake_native(monkeypatch)
  # A report-less replay falls back to the default exclude table, so its candidate set matches a
  # plan generated with those defaults (P1/P2 derived report-less plans would fail candidate
  # binding, which is intentional).
  plan_path, plan = _toy_plan(tmp_path, "p3.json", DEFAULT)
  data = json.loads(plan_path.read_text(encoding="utf-8"))
  data.pop("report")
  no_report = tmp_path / "p4_no_report.json"
  no_report.write_text(json.dumps(data), encoding="utf-8")
  validate_auto_precision_plan_data(data)

  cli_args = _cli_args(parser, (f"nvfp4,cache_dit,regional_quantize=false,"
                                f"auto_precision=policy=replay+plan_path={no_report}"))
  cli_config = build_quantize_config(cli_args)
  assert cli_config.exclude_layers == DEFAULT
  model = _toy_model()
  quantize(model, cli_config)
  assert isinstance(model.blocks[0].attn.to_q, _FakeQuantLinear)
  assert isinstance(model.embed, torch.nn.Linear)
  assert plan["report"]["exclude_layers"] == DEFAULT


class _QGuardFakeDiffusersQuantizer:

  def __init__(self, method):
    self.quantization_config = type("_Config", (), {"quant_method": method})()


class _QGuardToyTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.proj = torch.nn.Linear(2, 2)

  def forward(self, x):
    return self.proj(x)


class PRXTransformer2DModel(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.proj = torch.nn.Linear(2, 2)


def _qguard_mark_diffusers_quantized(module, method="torchao", with_quantizer=True):
  module.is_quantized = True
  module.quantization_method = method
  if with_quantizer:
    module.hf_quantizer = _QGuardFakeDiffusersQuantizer(method)
  return module


def _qguard_snapshot(module):
  return {
    "state_keys":
    sorted(module.state_dict().keys()),
    "module_types": {
      name: type(sub).__name__
      for name, sub in module.named_modules()
    },
    "repeated_blocks":
    repr(getattr(module, "_repeated_blocks", "<missing>")),
    "bookkeeping":
    sorted(name for name in vars(module)
           if name.startswith(("_is_cached", "_context_manager", "_cache_dit", "_quantize", "_fp8",
                               "_fp4", "_svdq"))),
    "public_attrs": {
      name: repr(getattr(module, name))
      for name in ("is_quantized", "quantization_method") if hasattr(module, name)
    },
  }


def _qguard_pipe(components):
  from diffusers import DiffusionPipeline

  class _QGuardRoutePipe(DiffusionPipeline):

    def __init__(self):
      super().__init__()
      self.register_modules(**components)

  return _QGuardRoutePipe()


def _qguard_cli_args(parser, *extra_args):
  return maybe_postprocess_args(parser.parse_args(list(extra_args)))


def test_qguard_reason_reads_public_diffusers_attributes():
  from cache_dit.quantization.diffusers_guard import (
    assert_not_diffusers_quantized,
    diffusers_quantized_reason,
  )

  plain = _QGuardToyTransformer()
  assert diffusers_quantized_reason(plain) is None

  dequantized = _QGuardToyTransformer()
  dequantized.is_quantized = False
  dequantized.quantization_method = "torchao"
  assert diffusers_quantized_reason(dequantized) is None

  comfy = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(),
                                           method="comfy",
                                           with_quantizer=False)
  reason = diffusers_quantized_reason(comfy)
  assert "quantization_method='comfy'" in reason
  assert "is_quantized=True" in reason
  assert "hf_quantizer=" not in reason

  quantizer_only = _QGuardToyTransformer()
  quantizer_only.hf_quantizer = _QGuardFakeDiffusersQuantizer("torchao")
  reason_only = diffusers_quantized_reason(quantizer_only)
  assert "quantization_method='torchao'" in reason_only
  assert "hf_quantizer=_QGuardFakeDiffusersQuantizer" in reason_only
  assert "is_quantized=True" not in reason_only

  with pytest.raises(ValueError) as excinfo:
    assert_not_diffusers_quantized(comfy, component="transformer")
  message = str(excinfo.value)
  assert "Cannot online-quantize component 'transformer' (_QGuardToyTransformer)" in message
  assert "diffusers already quantized it" in message
  assert "cache-dit does not quantize an already-quantized component a second time." in message
  assert "load the unquantized checkpoint" in message
  assert "remove --quantize / quantize_config" in message


def test_qguard_guard_module_imports_only_typing():
  import ast
  import pathlib

  from cache_dit.quantization import diffusers_guard

  source = pathlib.Path(diffusers_guard.__file__).read_text(encoding="utf-8")
  tree = ast.parse(source)
  imported_roots = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        imported_roots.add(alias.name.split(".")[0])
    elif isinstance(node, ast.ImportFrom):
      assert node.level > 0 or node.module is not None
      if node.level == 0:
        imported_roots.add(node.module.split(".")[0])
  assert imported_roots <= {"typing"}, imported_roots
  assert "__import__" not in source
  assert "importlib" not in source


def test_qguard_public_quantize_rejects_diffusers_quantized_atomically(allow_native, monkeypatch):
  from cache_dit.quantization import QuantizeConfig, quantize

  backend_calls = []
  monkeypatch.setattr("cache_dit.quantization.fp8.quantize_fp8",
                      lambda module, config, **kwargs: backend_calls.append(module) or module)
  transformer = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(), method="torchao")
  before = _qguard_snapshot(transformer)
  config = QuantizeConfig(quant_type="float8_per_row", backend="cache_dit")
  with pytest.raises(ValueError) as excinfo:
    quantize(transformer, config)
  message = str(excinfo.value)
  assert "Cannot online-quantize module (_QGuardToyTransformer)" in message
  assert "quantization_method='torchao'" in message
  assert "is_quantized=True" in message
  assert "hf_quantizer=_QGuardFakeDiffusersQuantizer" in message
  assert backend_calls == []
  assert _qguard_snapshot(transformer) == before


def test_qguard_public_quantize_allows_cache_dit_only_marker(allow_native, monkeypatch):
  from cache_dit.quantization import QuantizeConfig, quantize

  backend_calls = []
  monkeypatch.setattr("cache_dit.quantization.fp8.quantize_fp8",
                      lambda module, config, **kwargs: backend_calls.append(module) or module)
  model = _QGuardToyTransformer()
  model._is_quantized = True
  config = QuantizeConfig(quant_type="float8_per_row", backend="cache_dit")
  quantize(model, config)
  assert backend_calls == [model]
  assert not hasattr(model, "is_quantized")
  assert not hasattr(model, "hf_quantizer")


def test_qguard_cli_maybe_quantize_transformer_rejects_atomically(parser, allow_native, monkeypatch,
                                                                  tmp_path):
  from cache_dit.cli import quantize as cli_quantize_mod

  backend_calls = []
  monkeypatch.setattr(cli_quantize_mod,
                      "quantize",
                      lambda module, quantize_config=None: backend_calls.append(module) or module)
  transformer = _qguard_mark_diffusers_quantized(PRXTransformer2DModel(),
                                                 method="comfy",
                                                 with_quantizer=False)
  before = _qguard_snapshot(transformer)
  save_path = tmp_path / "guard_out.png"
  args = _qguard_cli_args(parser, "--quantize-config", "float8_per_row,backend=cache_dit",
                          "--explain-quant-plan", "--save-path", str(save_path))
  with pytest.raises(ValueError) as excinfo:
    cli_quantize_mod.maybe_quantize_transformer(args,
                                                type("_Holder", (), {"transformer": transformer})())
  message = str(excinfo.value)
  assert "Cannot online-quantize component 'transformer'" in message
  assert "quantization_method='comfy'" in message
  assert "is_quantized=True" in message
  assert backend_calls == []
  assert not hasattr(transformer, "_repeated_blocks")
  assert _qguard_snapshot(transformer) == before
  assert not (tmp_path / "quant_plan_report.json").exists()


def test_qguard_cli_preflight_covers_secondary_transformer(parser, allow_native, monkeypatch):
  from cache_dit.cli import quantize as cli_quantize_mod

  backend_calls = []
  monkeypatch.setattr(cli_quantize_mod,
                      "quantize",
                      lambda module, quantize_config=None: backend_calls.append(module) or module)
  primary = _QGuardToyTransformer()
  secondary = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(), method="torchao")
  before_primary = _qguard_snapshot(primary)
  before_secondary = _qguard_snapshot(secondary)
  args = _cli_args(parser, "float8_per_row,backend=cache_dit")
  pipe = type("_Holder", (), {"transformer": primary, "transformer_2": secondary})()
  with pytest.raises(ValueError) as excinfo:
    cli_quantize_mod.maybe_quantize_transformer(args, pipe)
  message = str(excinfo.value)
  assert "Cannot online-quantize component 'transformer_2'" in message
  assert backend_calls == []
  assert pipe.transformer is primary
  assert _qguard_snapshot(primary) == before_primary
  assert _qguard_snapshot(secondary) == before_secondary


def test_qguard_cli_bitsandbytes_early_return_is_not_blocked(parser, monkeypatch):
  from cache_dit.cli import quantize as cli_quantize_mod

  backend_calls = []
  monkeypatch.setattr(cli_quantize_mod,
                      "quantize",
                      lambda module, quantize_config=None: backend_calls.append(module) or module)
  transformer = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(), method="bitsandbytes")
  before = _qguard_snapshot(transformer)
  args = _cli_args(parser, "quant_type=bitsandbytes_4bit")
  pipe = type("_Holder", (), {"transformer": transformer})()
  returned = cli_quantize_mod.maybe_quantize_transformer(args, pipe)
  assert returned is pipe
  assert pipe.transformer is transformer
  assert backend_calls == []
  assert _qguard_snapshot(transformer) == before


def test_qguard_cli_transformer_quantize_allows_quantized_text_encoder(
    parser, allow_native, monkeypatch):
  from cache_dit.cli import quantize as cli_quantize_mod

  backend_calls = []
  monkeypatch.setattr(cli_quantize_mod,
                      "quantize",
                      lambda module, quantize_config=None: backend_calls.append(module) or module)
  transformer = _QGuardToyTransformer()
  text_encoder = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(), method="torchao")
  pipe = type("_Holder", (), {"transformer": transformer, "text_encoder": text_encoder})()
  args = _cli_args(parser, "float8_per_row,backend=cache_dit")
  cli_quantize_mod.maybe_quantize_transformer(args, pipe)
  assert backend_calls == [transformer]
  assert text_encoder.is_quantized is True


def test_qguard_cli_text_encoder_only_respects_component_scope(parser, allow_native, monkeypatch):
  from cache_dit.cli import quantize as cli_quantize_mod

  te_calls = []
  monkeypatch.setattr(cli_quantize_mod, "quantize_text_encoder",
                      lambda pipe, config: te_calls.append(pipe) or pipe)
  args = _cli_args(parser, "text_encoder=float8_weight_only")
  assert args.quantize is False
  quantized_transformer = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(),
                                                           method="torchao")
  clean_encoder = _QGuardToyTransformer()
  pipe = type("_Holder", (), {
    "transformer": quantized_transformer,
    "text_encoder": clean_encoder
  })()
  returned = cli_quantize_mod.maybe_quantize_text_encoder(args, pipe)
  assert returned is pipe
  assert te_calls == [pipe]

  quantized_encoder = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(), method="torchao")
  before_encoder = _qguard_snapshot(quantized_encoder)
  pipe2 = type("_Holder", (), {
    "transformer": _QGuardToyTransformer(),
    "text_encoder": quantized_encoder
  })()
  with pytest.raises(ValueError) as excinfo:
    cli_quantize_mod.maybe_quantize_text_encoder(args, pipe2)
  message = str(excinfo.value)
  assert "Cannot online-quantize component 'text_encoder'" in message
  assert "quantization_method='torchao'" in message
  assert te_calls == [pipe]
  assert pipe2.text_encoder is quantized_encoder
  assert _qguard_snapshot(quantized_encoder) == before_encoder


def test_qguard_cli_joint_preflight_covers_text_encoder_before_transformer(
    parser, allow_native, monkeypatch):
  from cache_dit.cli import quantize as cli_quantize_mod

  transformer_calls = []
  encoder_calls = []
  monkeypatch.setattr(
    cli_quantize_mod,
    "quantize",
    lambda module, quantize_config=None: transformer_calls.append(module) or module)
  monkeypatch.setattr(cli_quantize_mod, "quantize_text_encoder",
                      lambda pipe, config: encoder_calls.append(pipe) or pipe)
  transformer = _QGuardToyTransformer()
  text_encoder = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(), method="torchao")
  before_transformer = _qguard_snapshot(transformer)
  before_encoder = _qguard_snapshot(text_encoder)
  args = _cli_args(parser, "float8_per_row,backend=cache_dit,text_encoder=true")
  pipe = type("_Holder", (), {"transformer": transformer, "text_encoder": text_encoder})()
  with pytest.raises(ValueError) as excinfo:
    cli_quantize_mod.maybe_quantize_transformer(args, pipe)
  message = str(excinfo.value)
  assert "Cannot online-quantize component 'text_encoder'" in message
  assert transformer_calls == []
  assert encoder_calls == []
  assert _qguard_snapshot(transformer) == before_transformer
  assert _qguard_snapshot(text_encoder) == before_encoder


def test_qguard_prepare_cli_quantize_config_preflights_before_declaring_blocks(
    parser, allow_native, monkeypatch, tmp_path):
  from cache_dit import BlockAdapter
  from cache_dit.cli.quantize import prepare_cli_transformer_quantize_config

  transformer = _qguard_mark_diffusers_quantized(PRXTransformer2DModel(), method="torchao")
  before = _qguard_snapshot(transformer)
  adapter = BlockAdapter(transformer=[transformer])
  args = _qguard_cli_args(parser, "--quantize-config", "float8_per_row,backend=cache_dit",
                          "--explain-quant-plan", "--save-path", str(tmp_path / "planner.png"))
  with pytest.raises(ValueError) as excinfo:
    prepare_cli_transformer_quantize_config(args, adapter)
  message = str(excinfo.value)
  assert "Cannot online-quantize component 'transformer'" in message
  assert "quantization_method='torchao'" in message
  assert not hasattr(transformer, "_repeated_blocks")
  assert adapter.transformer == [transformer]
  assert _qguard_snapshot(transformer) == before
  assert not (tmp_path / "quant_plan_report.json").exists()


def test_qguard_enable_cache_quantize_config_preflights_before_cache_hooks(
    allow_native, monkeypatch):
  from types import SimpleNamespace

  import cache_dit
  from cache_dit import DBCacheConfig, QuantizeConfig
  from cache_dit.caching import cache_interface

  backend_calls = []
  apply_calls = []
  monkeypatch.setattr(cache_interface,
                      "quantize",
                      lambda module, quantize_config=None: backend_calls.append(module) or module)
  monkeypatch.setattr(
    cache_interface, "CachedAdapter",
    SimpleNamespace(apply=staticmethod(lambda pipe, **kwargs: apply_calls.append(pipe) or pipe)))
  transformer = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(), method="torchao")
  before = _qguard_snapshot(transformer)
  pipe = _qguard_pipe({"transformer": transformer})
  config = QuantizeConfig(quant_type="float8_per_row", backend="cache_dit")
  with pytest.raises(ValueError) as excinfo:
    cache_dit.enable_cache(pipe, cache_config=DBCacheConfig(), quantize_config=config)
  message = str(excinfo.value)
  assert "Cannot online-quantize component 'transformer'" in message
  assert "quantization_method='torchao'" in message
  assert "hf_quantizer=_QGuardFakeDiffusersQuantizer" in message
  assert backend_calls == []
  assert apply_calls == []
  assert pipe.transformer is transformer
  assert _qguard_snapshot(transformer) == before
  assert not hasattr(transformer, "_context_manager")


def test_qguard_enable_cache_components_scope_respects_component_selection(
    allow_native, monkeypatch):
  from types import SimpleNamespace

  import cache_dit
  from cache_dit import QuantizeConfig
  from cache_dit.caching import cache_interface

  backend_calls = []
  apply_calls = []
  monkeypatch.setattr(cache_interface,
                      "quantize",
                      lambda module, quantize_config=None: backend_calls.append(module) or module)
  monkeypatch.setattr(
    cache_interface, "CachedAdapter",
    SimpleNamespace(apply=staticmethod(lambda pipe, **kwargs: apply_calls.append(pipe) or pipe)))
  quantized_transformer = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(),
                                                           method="torchao")
  clean_encoder = _QGuardToyTransformer()
  pipe = _qguard_pipe({"transformer": quantized_transformer, "text_encoder": clean_encoder})
  config = QuantizeConfig(quant_type="float8_per_row", components_to_quantize=["text_encoder"])
  cache_dit.enable_cache(pipe, quantize_config=config)
  assert backend_calls == [clean_encoder]
  assert apply_calls == []

  blocked_pipe = _qguard_pipe({
    "transformer":
    _QGuardToyTransformer(),
    "text_encoder":
    _qguard_mark_diffusers_quantized(_QGuardToyTransformer(), method="comfy", with_quantizer=False),
  })
  blocked_config = QuantizeConfig(quant_type="float8_per_row",
                                  components_to_quantize=["text_encoder"])
  backend_calls.clear()
  with pytest.raises(ValueError) as excinfo:
    cache_dit.enable_cache(blocked_pipe, quantize_config=blocked_config)
  message = str(excinfo.value)
  assert "Cannot online-quantize component 'text_encoder'" in message
  assert "quantization_method='comfy'" in message
  assert backend_calls == []


def test_qguard_enable_cache_without_quantize_allows_diffusers_quantized_model(monkeypatch):
  from types import SimpleNamespace

  import cache_dit
  from cache_dit import DBCacheConfig
  from cache_dit.caching import cache_interface

  apply_calls = []
  monkeypatch.setattr(
    cache_interface, "CachedAdapter",
    SimpleNamespace(apply=staticmethod(lambda pipe, **kwargs: apply_calls.append(pipe) or pipe)))
  transformer = _qguard_mark_diffusers_quantized(_QGuardToyTransformer(), method="torchao")
  pipe = _qguard_pipe({"transformer": transformer})
  returned = cache_dit.enable_cache(pipe, cache_config=DBCacheConfig())
  assert returned is pipe
  assert apply_calls == [pipe]
  assert transformer.is_quantized is True
  assert transformer.quantization_method == "torchao"


def test_qguard_diffusers_marker_contract_probe():
  import ast
  import inspect
  import textwrap

  from diffusers.quantizers.base import DiffusersQuantizer
  from diffusers.quantizers.comfy.comfy_quantizer import COMFY_FORMATS
  from diffusers.quantizers.quantization_config import QuantizationMethod

  method_members = {member.value for member in QuantizationMethod}
  expected_methods = {
    "bitsandbytes",
    "bfl",
    "comfy",
    "gguf",
    "nunchaku_lite",
    "torchao",
    "quanto",
    "modelopt",
    "auto-round",
    "sdnq",
    "entropack",
  }
  missing_methods = expected_methods - method_members
  assert not missing_methods, (
    f"diffusers QuantizationMethod lost members {sorted(missing_methods)}; "
    "review cache_dit.quantization.diffusers_guard against the new diffusers contract.")

  expected_comfy_formats = {
    "float8_e4m3fn",
    "float8_e5m2",
    "int8_tensorwise",
    "nvfp4",
    "mxfp8",
    "awq_w4a16",
    "svdquant_w4a4",
    "convrot_w4a4",
  }
  missing_formats = expected_comfy_formats - set(COMFY_FORMATS)
  assert not missing_formats, (f"diffusers COMFY_FORMATS lost {sorted(missing_formats)}; "
                               "update the cache-dit diffusers quantization compatibility probe.")

  def _attribute_ops(func):
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    assigned, deleted = set(), set()
    for node in ast.walk(tree):
      if isinstance(node, ast.Assign):
        for target in node.targets:
          while isinstance(target, ast.Attribute):
            assigned.add(target.attr)
            target = target.value
      elif isinstance(node, ast.AnnAssign):
        target = node.target
        while isinstance(target, ast.Attribute):
          assigned.add(target.attr)
          target = target.value
      elif isinstance(node, ast.Delete):
        for target in node.targets:
          while isinstance(target, ast.Attribute):
            deleted.add(target.attr)
            target = target.value
    return assigned, deleted

  preprocess_assigned, _ = _attribute_ops(DiffusersQuantizer.preprocess_model)
  assert {"is_quantized", "quantization_method"} <= preprocess_assigned, (
    "diffusers preprocess_model no longer sets is_quantized/quantization_method; "
    "review cache_dit.quantization.diffusers_guard detection.")
  dequant_assigned, dequant_deleted = _attribute_ops(DiffusersQuantizer.dequantize)
  assert "hf_quantizer" in dequant_deleted, (
    "diffusers dequantize no longer deletes hf_quantizer; "
    "review cache_dit.quantization.diffusers_guard detection.")
  assert "is_quantized" in dequant_assigned, (
    "diffusers dequantize no longer clears is_quantized; "
    "review cache_dit.quantization.diffusers_guard detection.")
