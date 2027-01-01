"""Coverage for opt-in ``@glob`` and ``=regex`` precision-plan pattern matching."""

from __future__ import annotations

import random

import pytest
import torch
from torch import nn

from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization import QuantizeConfig, precision_plan, quantize
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.fp4.linear import NVFP4Linear, NVFP4WeightOnlyLinear
from cache_dit.quantization.fp8.linear import QW8A8Linear, QW8A16Linear
from cache_dit.quantization.precision_plan import collect_explicit_meta, resolve_quant_type
from cache_dit.quantization.shard import resolve_layer_quant_type

_CUDA_AVAILABLE = torch.cuda.is_available()
requires_native_fp8 = pytest.mark.skipif(
  not _CUDA_AVAILABLE or not cuda_ext_is_available()
  or torch.cuda.get_device_capability() != (12, 0),
  reason="cache-dit native FP8 needs CUDA sm120 and the compiled extension")
requires_native_fp4 = pytest.mark.skipif(
  not _CUDA_AVAILABLE or not cuda_ext_is_available() or torch.cuda.get_device_capability()[0] != 12,
  reason="cache-dit native NVFP4 needs CUDA sm120 and the compiled extension")

REAL_LAYER_NAMES = (
  "transformer_blocks.0.attn.to_q",
  "transformer_blocks.0.attn.to_k",
  "transformer_blocks.0.attn.to_v",
  "transformer_blocks.0.attn.to_out.0",
  "transformer_blocks.0.attn.add_q_proj",
  "transformer_blocks.1.attn.to_q",
  "transformer_blocks.10.attn.to_q",
  "transformer_blocks.12.attn.to_k",
  "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
  "single_transformer_blocks.3.attn.to_qkv_mlp_proj",
  "single_transformer_blocks.0.attn.to_out",
  "time_text_embed.timestep_embedder.linear_1",
  "time_guidance_embed.timestep_embedder.linear_2",
  "double_stream_modulation_img.linear",
  "single_stream_modulation.linear",
  "x_embedder",
  "context_embedder",
  "proj_out",
)
COMMON_SUBSTRING_PATTERNS = (
  "to_q",
  "to_qkv",
  "to_k",
  "to_v",
  "attn",
  "transformer_blocks",
  "single_transformer_blocks",
  "blocks.1",
  "blocks.0",
  "blocks.12",
  "to_out",
  "linear",
  "embed",
  "mod",
  "proj",
  "ff",
  "add_q_proj",
  "x_embedder",
  "missing",
  "blocks.1.",
  "qkv_mlp",
)


@pytest.fixture(autouse=True)
def _native_backend_supported(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


class _Attn(nn.Module):

  def __init__(self, dim: int = 16) -> None:
    super().__init__()
    for name in ("to_q", "to_k", "to_v", "to_qkv", "to_q_norm", "to_qkv_mlp_proj"):
      setattr(self, name, nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16))

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return (self.to_q(hidden) + self.to_k(hidden) + self.to_v(hidden) + self.to_qkv(hidden) +
            self.to_q_norm(hidden) + self.to_qkv_mlp_proj(hidden))


class _Block(nn.Module):

  def __init__(self, dim: int = 16) -> None:
    super().__init__()
    self.attn = _Attn(dim)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.attn(hidden)


class _GlobToy(nn.Module):

  def __init__(self, dim: int = 16) -> None:
    super().__init__()
    self.transformer_blocks = nn.ModuleList([_Block(dim), _Block(dim)])
    self.single_transformer_blocks = nn.ModuleList([_Block(dim)])

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    for block in self.transformer_blocks:
      hidden = block(hidden)
    for block in self.single_transformer_blocks:
      hidden = block(hidden)
    return hidden


class _FakeNativeLinear(nn.Module):

  def __init__(self, linear: nn.Linear, *, tag: str) -> None:
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    self.tag = tag
    self.weight = nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
    self.bias = (None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(),
                                                               requires_grad=False))

  def forward(self, hidden: torch.Tensor, activation=None) -> torch.Tensor:
    del activation
    return torch.nn.functional.linear(hidden, self.weight, self.bias)


def _patch_fake_native(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

  @classmethod
  def _fp8(cls, linear, mode):
    return _FakeNativeLinear(linear, tag=f"{cls.__name__}:{mode}")

  @classmethod
  def _fp4(cls, linear, **kwargs):
    return _FakeNativeLinear(linear, tag=f"{cls.__name__}:{kwargs.get('weight_scale_search')}")

  monkeypatch.setattr(QW8A8Linear, "from_linear", _fp8)
  monkeypatch.setattr(QW8A16Linear, "from_linear", _fp8)
  monkeypatch.setattr(NVFP4Linear, "from_linear", _fp4)
  monkeypatch.setattr(NVFP4WeightOnlyLinear, "from_linear", _fp4)


def _config(quant_type: str = "float8_per_row", **kwargs) -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit",
                        quant_type=quant_type,
                        regional_quantize=False,
                        **kwargs)


def test_glob_pattern_matches_exact_layers_only() -> None:
  weight_only = {"@*.attn.to_q": "float8_weight_only"}
  for name in (
      "transformer_blocks.0.attn.to_q",
      "single_transformer_blocks.3.attn.to_q",
  ):
    assert resolve_layer_quant_type((name, ), "float8_per_row", weight_only) == "float8_weight_only"
  for name in (
      "transformer_blocks.0.attn.to_qkv",
      "transformer_blocks.0.attn.to_qkv_mlp_proj",
      "transformer_blocks.0.attn.to_q_norm",
      "transformer_blocks.0.attn.to_k",
  ):
    assert resolve_layer_quant_type((name, ), "float8_per_row", weight_only) == "float8_per_row"
  block_one = {"@blocks.1.*": "float8_weight_only"}
  assert resolve_layer_quant_type(("blocks.1.attn.to_q", ), "float8_per_row",
                                  block_one) == "float8_weight_only"
  assert resolve_layer_quant_type(("blocks.12.attn.to_q", ), "float8_per_row",
                                  block_one) == "float8_per_row"
  assert resolve_layer_quant_type(("x.blocks.1.attn.to_q", ), "float8_per_row",
                                  block_one) == "float8_per_row"
  assert resolve_layer_quant_type(("transformer_blocks.0.attn.to_q", ), "float8_per_row",
                                  {"@*.TO_Q": "float8_weight_only"}) == "float8_per_row"
  assert resolve_layer_quant_type(("wrapper", "alias.attn.to_q"), "float8_per_row",
                                  {"@*.attn.to_q": "float8_weight_only"}) == "float8_weight_only"
  assert resolve_layer_quant_type(
    ("wrapper", "alias.attn.to_q"), "float8_per_row",
    {"=alias\\.attn\\.to_q": "float8_weight_only"}) == "float8_weight_only"

  assert resolve_layer_quant_type(("attn.to_q", ), "float8_per_row",
                                  {"*to_q": "float8_weight_only"}) == "float8_per_row"
  assert resolve_layer_quant_type(("literal.*to_q", ), "float8_per_row",
                                  {"*to_q": "float8_weight_only"}) == "float8_weight_only"

  for empty in ("@", "="):
    with pytest.raises(ValueError, match="must be followed by a pattern body"):
      resolve_layer_quant_type(("attn.to_q", ), "float8_per_row", {empty: "float8_per_row"})
    with pytest.raises(ValueError, match="must be followed by a pattern body"):
      resolve_quant_type(("attn.to_q", ), "float8_per_row", {empty: "float8_per_row"})


def test_regex_pattern_fullmatch_and_errors() -> None:
  plus_plan = {"=attn\\.(to_q|to_k)\\+proj$": "float8_per_block"}
  assert resolve_layer_quant_type(("attn.to_q+proj", ), "float8_per_row",
                                  plus_plan) == "float8_per_block"
  assert resolve_layer_quant_type(("attn.to_k+proj", ), "float8_per_row",
                                  plus_plan) == "float8_per_block"
  assert resolve_layer_quant_type(("xattn.to_q+proj", ), "float8_per_row",
                                  plus_plan) == "float8_per_row"
  assert resolve_layer_quant_type(("attn.to_q+proj.extra", ), "float8_per_row",
                                  plus_plan) == "float8_per_row"

  brace_plan = {"=attn\\.(to_q|to_k)(\\.\\d{1,3})?$": "float8_per_block"}
  for name in ("attn.to_q", "attn.to_k.12", "attn.to_k.123"):
    assert resolve_layer_quant_type((name, ), "float8_per_row", brace_plan) == "float8_per_block"
  for name in ("attn.to_k.1234", "attn.to_q_extra", "x.attn.to_q"):
    assert resolve_layer_quant_type((name, ), "float8_per_row", brace_plan) == "float8_per_row"

  exact = {"=to_q": "float8_weight_only"}
  assert resolve_layer_quant_type(("to_q", ), "float8_per_row", exact) == "float8_weight_only"
  for name in ("attn.to_q", "to_q_extra", "TO_Q"):
    assert resolve_layer_quant_type((name, ), "float8_per_row", exact) == "float8_per_row"

  with pytest.raises(ValueError, match="Invalid precision_plan regex pattern") as exc:
    resolve_layer_quant_type(("to_q", ), "float8_per_row", {"=([bad": "float8_per_row"})
  assert "=([bad" in str(exc.value)
  with pytest.raises(ValueError, match="Invalid precision_plan regex pattern"):
    resolve_quant_type(("to_q", ), "float8_per_row", {"=([bad": "float8_per_row"})
  assert resolve_layer_quant_type(("to_q", ), "float8_per_row",
                                  {"=to_q": "float8_weight_only"}) == "float8_weight_only"


def test_prefix_length_priority_and_q07_conflicts() -> None:
  assert resolve_layer_quant_type(("a.b", ), "float8_per_row", {
    "@a.b": "float8_weight_only",
    "a.b": "float8_per_block",
  }) == "float8_weight_only"
  conflict_plans = ({
    "@abc": "float8_weight_only",
    "=a.*": "float8_per_row"
  }, {
    "=a.*": "float8_per_row",
    "@abc": "float8_weight_only"
  })
  for plan in conflict_plans:
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      resolve_layer_quant_type(("abc", ), "float8_per_row", plan)
    qtype, matched, conflicts = resolve_quant_type(("abc", ), "float8_per_row", plan)
    assert qtype == "float8_per_row"
    assert sorted(matched) == ["=a.*", "@abc"]
    assert {pattern for pattern, _ in conflicts} == {"=a.*", "@abc"}
  same_type = {"@abc": "float8_weight_only", "=a.*": "float8_weight_only"}
  assert resolve_layer_quant_type(("abc", ), "float8_per_row", same_type) == "float8_weight_only"
  assert resolve_quant_type(("abc", ), "float8_per_row", same_type)[2] == []


def test_default_substring_behavior_is_unchanged_exhaustively() -> None:

  def _matched(pattern: str, name: str) -> bool:
    return resolve_layer_quant_type((name, ), "float8_per_row",
                                    {pattern: "float8_weight_only"}) == "float8_weight_only"

  for pattern in COMMON_SUBSTRING_PATTERNS:
    got = {name for name in REAL_LAYER_NAMES if _matched(pattern, name)}
    expected = {name for name in REAL_LAYER_NAMES if pattern in name}
    assert got == expected
  assert "single_transformer_blocks.0.attn.to_qkv_mlp_proj" in {
    name
    for name in REAL_LAYER_NAMES if _matched("to_q", name)
  }
  assert "transformer_blocks.10.attn.to_q" in {
    name
    for name in REAL_LAYER_NAMES if _matched("blocks.1", name)
  }

  def _legacy(names, base, plan):
    matches = [(p, q.strip().lower()) for p, q in plan.items() if any(p in n for n in names)]
    matched = [p for p, _ in matches]
    if not matches:
      return base, matched, []
    max_len = max(len(p) for p, _ in matches)
    top = [(p, q) for p, q in matches if len(p) == max_len]
    if len({q for _, q in top}) > 1:
      return base, matched, top
    return top[0][1], matched, []

  rng = random.Random(20270101)
  types = ("float8_per_row", "float8_weight_only", "float8_per_block")
  pattern_pool = COMMON_SUBSTRING_PATTERNS + ("a", "ab", "b.", "_q", "to", "q", "0.attn")
  name_pool = REAL_LAYER_NAMES + ("a.b", "abc", "x_to_q", "attn.to_qkv", "blocks.1.attn")
  for _ in range(800):
    chosen = rng.sample(pattern_pool, rng.randint(1, 3))
    plan = {pattern: rng.choice(types) for pattern in chosen}
    name = rng.choice(name_pool)
    names = (name, ) if rng.random() < 0.7 else (name, f"alias.{name}")
    base = rng.choice(("float8_per_row", "nvfp4"))
    assert resolve_quant_type(names, base, plan) == _legacy(names, base, plan)


def test_precision_plan_config_parse_and_cli_glob() -> None:
  from cache_dit.cli.entrypoint import get_args
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.cli.utils import maybe_postprocess_args
  from cache_dit.config_specs import (QUANTIZE_PARAM_SPECS, _precision_plan, parse_quantize_params,
                                      resolve_param_pairs)

  assert _precision_plan("@*.attn.to_q:float8_per_row") == {"@*.attn.to_q": "float8_per_row"}
  assert _precision_plan("@*.attn.to_q:float8_per_row+@*.attn.to_k:float8_weight_only") == {
    "@*.attn.to_q": "float8_per_row",
    "@*.attn.to_k": "float8_weight_only",
  }
  assert _precision_plan("=to_q:float8_per_row") == {"=to_q": "float8_per_row"}
  mapping = {
    "=attn\\.(to_q|to_v)\\+x": "float8_per_block",
    "=attn\\.(to_q|to_k)(\\.\\d{1,3})?$": "float8_per_row",
    "@*.attn.to_q": "float8_weight_only",
  }
  assert _precision_plan(mapping) == mapping
  with pytest.raises(ValueError, match="pattern:quant_type"):
    _precision_plan("=attn\\.(to_q|to_v)+proj$:float8_per_block")

  raw = parse_quantize_params("nvfp4,cache_dit,precision_plan=@*.attn.to_q:float8_per_row")
  fields = resolve_param_pairs(raw, QUANTIZE_PARAM_SPECS, "--quantize-config")
  assert fields["precision_plan"] == {"@*.attn.to_q": "float8_per_row"}

  parser = get_args(parse=False)
  args = maybe_postprocess_args(
    parser.parse_args(
      ["--quantize-config", "nvfp4,cache_dit,precision_plan=@*.attn.to_q:float8_per_row"]))
  assert build_quantize_config(args).precision_plan == {"@*.attn.to_q": "float8_per_row"}
  args = maybe_postprocess_args(
    parser.parse_args(
      ["--quantize-config", "float8_per_row,cache_dit,precision_plan==to_q:float8_per_row"]))
  assert build_quantize_config(args).precision_plan == {"=to_q": "float8_per_row"}
  with pytest.raises(ValueError, match="Invalid --quantize-config"):
    args = maybe_postprocess_args(
      parser.parse_args([
        "--quantize-config",
        "float8_per_row,cache_dit,precision_plan==attn\\.(to_q|to_v)+proj$:float8_per_row"
      ]))
    build_quantize_config(args)


def test_native_quantize_glob_regex_integration_cpu_fake(monkeypatch: pytest.MonkeyPatch) -> None:
  _patch_fake_native(monkeypatch)
  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)

  model = _GlobToy()
  quantize(model, _config(exclude_layers=[], precision_plan={"@*.attn.to_q": "float8_weight_only"}))
  for block in (*model.transformer_blocks, *model.single_transformer_blocks):
    assert block.attn.to_q.tag == "QW8A16Linear:per_row"
    for leaf in ("to_k", "to_qkv", "to_q_norm", "to_qkv_mlp_proj"):
      assert getattr(block.attn, leaf).tag == "QW8A8Linear:per_row"

  regex_model = _GlobToy()
  quantize(
    regex_model,
    _config(exclude_layers=[],
            precision_plan={"=transformer_blocks\\.0\\.attn\\.to_(q|k)": "float8_weight_only"}))
  block0 = regex_model.transformer_blocks[0].attn
  assert block0.to_q.tag == "QW8A16Linear:per_row"
  assert block0.to_k.tag == "QW8A16Linear:per_row"
  assert block0.to_v.tag == "QW8A8Linear:per_row"
  assert regex_model.transformer_blocks[1].attn.to_q.tag == "QW8A8Linear:per_row"
  assert regex_model.single_transformer_blocks[0].attn.to_q.tag == "QW8A8Linear:per_row"

  class _ConflictToy(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.first = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
      self.abc = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

  for plan in ({
      "@abc": "float8_weight_only",
      "=a.*": "float8_per_row"
  }, {
      "=a.*": "float8_per_row",
      "@abc": "float8_weight_only"
  }):
    conflict_model = _ConflictToy()
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      quantize(conflict_model, _config(exclude_layers=[], precision_plan=plan))
    assert type(conflict_model.first) is nn.Linear and type(conflict_model.abc) is nn.Linear
    assert not hasattr(conflict_model, "_is_quantized")

  for bad_plan in ({
      "=([bad": "float8_per_row"
  }, {
      "@": "float8_per_row"
  }, {
      "=": "float8_per_row"
  }, {
      "first": "float8_weight_only",
      "=([bad": "float8_per_row"
  }):
    bad_model = _ConflictToy()
    with pytest.raises(ValueError):
      quantize(bad_model, _config(exclude_layers=[], precision_plan=bad_plan))
    assert type(bad_model.first) is nn.Linear and type(bad_model.abc) is nn.Linear
    assert not hasattr(bad_model, "_is_quantized")

  with pytest.raises(ValueError, match="Invalid precision_plan regex pattern"):
    collect_explicit_meta(
      _ConflictToy(),
      _config(quant_type="nvfp4", exclude_layers=[], precision_plan={"=([bad": "float8_per_row"}),
      {}, {})
  for mix_quant, mix_plan in (("nvfp4", {
      "=([bad": "float8_per_row"
  }), ("nvfp4", {
      "=([bad": "nvfp4_weight_only"
  })):
    mixed_model = _ConflictToy()
    with pytest.raises(ValueError):
      quantize(mixed_model, _config(quant_type=mix_quant,
                                    exclude_layers=[],
                                    precision_plan=mix_plan))
    assert type(mixed_model.first) is nn.Linear and not hasattr(mixed_model, "_is_quantized")

  class _ExcludeToy(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.my_mod = nn.Module()
      self.my_mod.attn = nn.Module()
      self.my_mod.attn.to_q = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
      self.normal = nn.Module()
      self.normal.attn = nn.Module()
      self.normal.attn.to_q = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

  exclude_model = _ExcludeToy()
  quantize(exclude_model,
           _config(exclude_layers=["mod"], precision_plan={"@*.attn.to_q": "float8_weight_only"}))
  assert type(exclude_model.my_mod.attn.to_q) is nn.Linear
  assert exclude_model.normal.attn.to_q.tag == "QW8A16Linear:per_row"


@requires_native_fp8
def test_native_fp8_glob_and_regex_gpu() -> None:
  model = _GlobToy(dim=256).cuda().eval()
  quantize(model, _config(exclude_layers=[], precision_plan={"@*.attn.to_q": "float8_weight_only"}))
  for block in (*model.transformer_blocks, *model.single_transformer_blocks):
    assert isinstance(block.attn.to_q, QW8A16Linear)
    for leaf in ("to_k", "to_qkv", "to_q_norm", "to_qkv_mlp_proj"):
      assert isinstance(getattr(block.attn, leaf), QW8A8Linear)
  inputs = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    output = model(inputs)
  assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()

  regex_model = _GlobToy(dim=256).cuda().eval()
  quantize(
    regex_model,
    _config(exclude_layers=[],
            precision_plan={"=transformer_blocks\\.0\\.attn\\.to_(q|k)": "float8_weight_only"}))
  block0 = regex_model.transformer_blocks[0].attn
  assert isinstance(block0.to_q, QW8A16Linear)
  assert isinstance(block0.to_k, QW8A16Linear)
  assert isinstance(block0.to_v, QW8A8Linear)
  assert isinstance(regex_model.transformer_blocks[1].attn.to_q, QW8A8Linear)
  assert isinstance(regex_model.single_transformer_blocks[0].attn.to_q, QW8A8Linear)
  with torch.no_grad():
    regex_output = regex_model(inputs)
  assert regex_output.dtype == torch.bfloat16 and torch.isfinite(regex_output).all()


@requires_native_fp4
def test_native_fp4_glob_gpu() -> None:
  model = _GlobToy(dim=256).cuda().eval()
  quantize(
    model,
    _config(quant_type="nvfp4",
            exclude_layers=[],
            precision_plan={"@*.attn.to_q": "nvfp4_weight_only"}))
  for block in (*model.transformer_blocks, *model.single_transformer_blocks):
    assert isinstance(block.attn.to_q, NVFP4WeightOnlyLinear)
    for leaf in ("to_k", "to_qkv", "to_q_norm", "to_qkv_mlp_proj"):
      assert isinstance(getattr(block.attn, leaf), NVFP4Linear)
  inputs = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    output = model(inputs)
  assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()
