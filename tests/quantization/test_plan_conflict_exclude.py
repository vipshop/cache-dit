"""Coverage for native precision-plan conflict detection and exclusion visibility."""

from __future__ import annotations

import importlib

import pytest
import torch
from torch import nn

from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization import QuantizeConfig, native_select, precision_plan, quantize
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.fp4.linear import NVFP4Linear, NVFP4WeightOnlyLinear
from cache_dit.quantization.fp8.linear import QW8A8Linear, QW8A16Linear
from cache_dit.quantization.native_select import NativeSelection, select_native_targets
from cache_dit.quantization.precision_plan import collect_explicit_meta, resolve_quant_type
from cache_dit.quantization.shard import resolve_layer_quant_type

FP8_TYPES = frozenset(
  {"float8_per_row", "float8_per_tensor", "float8_per_block", "float8_weight_only"})

_CUDA_AVAILABLE = torch.cuda.is_available()
requires_native_fp8 = pytest.mark.skipif(
  not _CUDA_AVAILABLE or not cuda_ext_is_available()
  or torch.cuda.get_device_capability() != (12, 0),
  reason="cache-dit native FP8 needs CUDA sm120 and the compiled extension")
requires_native_fp4 = pytest.mark.skipif(
  not _CUDA_AVAILABLE or not cuda_ext_is_available() or torch.cuda.get_device_capability()[0] != 12,
  reason="cache-dit native NVFP4 needs CUDA sm120 and the compiled extension")


@pytest.fixture(autouse=True)
def _native_backend_supported(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


class _FakeNativeLinear(nn.Module):

  def __init__(self, linear: nn.Linear, *, tag: str) -> None:
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    self.tag = tag
    self.weight = nn.Parameter(linear.weight.detach().clone() * 0.97, requires_grad=False)
    self.bias = (None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(),
                                                               requires_grad=False))

  def forward(self, hidden: torch.Tensor, activation=None) -> torch.Tensor:
    del activation
    return torch.nn.functional.linear(hidden, self.weight, self.bias)


class _PlanToy(nn.Module):

  def __init__(self, dim: int = 16, *, with_prefix: bool = False) -> None:
    super().__init__()
    if with_prefix:
      self.attn = nn.Module()
      self.attn.to_q = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
      self.attn.to_k = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
      self.attn.x_to_q = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
      self.proj_out = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
      self.mod_proj = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
    else:
      self.first = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
      self.keep = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
      self.drop_mod = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
      self.other = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
      self.bad = nn.Linear(dim, dim, bias=False, dtype=torch.float32)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    if hasattr(self, "attn"):
      attn_out = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.x_to_q(hidden)
      return self.proj_out(attn_out) + self.mod_proj(hidden)
    return (self.first(hidden) + self.keep(hidden) + self.drop_mod(hidden) + self.other(hidden) +
            self.bad(hidden))


def _spy_logger(monkeypatch: pytest.MonkeyPatch, logger, method: str) -> list[str]:
  calls: list[str] = []

  def _spy(msg, *args, **kwargs):
    del kwargs
    calls.append(msg % args if args else str(msg))

  monkeypatch.setattr(logger, method, _spy)
  return calls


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


def test_resolver_parity_and_conflict_detection() -> None:

  def _legacy(names, base, plan):
    if not plan:
      return base
    matches = [(p, q.strip().lower()) for p, q in plan.items() if any(p in n for n in names)]
    if not matches:
      return base
    return max(matches, key=lambda item: len(item[0]))[1]

  cases = (
    (("attn.to_q", ), "float8_per_row", None, "float8_per_row"),
    (("attn.to_q", ), "float8_per_row", {}, "float8_per_row"),
    (("attn.to_q", ), "float8_per_row", {
      "to_q": "float8_weight_only"
    }, "float8_weight_only"),
    (("attn.to_q", ), "float8_per_row", {
      "attn.to_q": "float8_per_block",
      "to_q": "float8_weight_only"
    }, "float8_per_block"),
    (("attn.to_q", ), "float8_per_row", {
      "no_match": "float8_weight_only",
      "absent": "float8_per_block"
    }, "float8_per_row"),
    (("attn.to_q", "alias.to_q.extra"), "nvfp4", {
      "attn.to_q": "float8_per_row"
    }, "float8_per_row"),
    (("attn.to_q", "alias.to_q.extra"), "nvfp4", {
      "alias": "nvfp4_weight_only"
    }, "nvfp4_weight_only"),
    (("abcde", ), "nvfp4", {
      "abc": "float8_weight_only",
      "cde": "float8_weight_only"
    }, "float8_weight_only"),
    (("blocks.1.attn.to_q", ), "float8_per_row", {
      "to_q": "float8_weight_only",
      "attn.to_q": "float8_weight_only"
    }, "float8_weight_only"),
    (("blocks.1.attn.to_q", ), "float8_per_row", {
      "attn.to_": "float8_per_block",
      "to_q": "float8_weight_only"
    }, "float8_per_block"),
  )
  for names, base, plan, expected in cases:
    assert resolve_layer_quant_type(names, base, plan) == expected
    assert resolve_layer_quant_type(names[0], base, plan) == _legacy((names[0], ), base, plan)
    qtype, matched, conflicts = resolve_quant_type(names, base, plan or {})
    assert qtype == expected and conflicts == []
    assert matched == [p for p in (plan or {}) if any(p in n for n in names)]
    assert _legacy(names, base, plan) == expected

  for plan in ({
      "x_to": "float8_weight_only",
      "to_q": "float8_per_row"
  }, {
      "to_q": "float8_per_row",
      "x_to": "float8_weight_only"
  }):
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns") as exc:
      resolve_layer_quant_type(("x_to_q", ), "float8_per_row", plan)
    assert "x_to_q" in str(exc.value)
    qtype, matched, conflicts = resolve_quant_type(("x_to_q", ), "float8_per_row", plan)
    assert qtype == "float8_per_row"
    assert sorted(matched) == ["to_q", "x_to"]
    assert {pattern for pattern, _ in conflicts} == {"x_to", "to_q"}
  assert resolve_layer_quant_type(("x", ), "float8_per_row",
                                  {"x": " FLOAT8_WEIGHT_ONLY "}) == "float8_weight_only"


def test_select_native_targets_conflict_precedes_exclusions() -> None:
  module = _PlanToy(with_prefix=True)
  plans = ({
    "x_to": "float8_weight_only",
    "to_q": "float8_per_row"
  }, {
    "to_q": "float8_per_row",
    "x_to": "float8_weight_only"
  })
  filter_calls: list[str] = []

  def _reject(inner, name):
    del inner
    filter_calls.append(name)
    return False

  for plan in plans:
    variants = (
      {
        "exclude_layers": []
      },
      {
        "exclude_layers": ["x_to_q"]
      },
      {
        "exclude_layers": [],
        "filter_fn": _reject
      },
      {
        "exclude_layers": [],
        "only_layers": {"attn.to_q"}
      },
    )
    for variant in variants:
      settings = dict(variant)
      only_layers = settings.pop("only_layers", None)
      config = _config(precision_plan=plan, **settings)
      for resolve_conflicts in (True, False):
        with pytest.raises(ValueError, match="Conflicting precision_plan patterns") as exc:
          select_native_targets(module,
                                config,
                                allowed_types=FP8_TYPES,
                                label="cache-dit FP8",
                                log_tag="FP8",
                                only_layers=only_layers,
                                resolve_conflicts=resolve_conflicts)
        assert "x_to_q" in str(exc.value)
      assert isinstance(module.attn.x_to_q, nn.Linear)
  assert filter_calls

  same_type = _config(exclude_layers=[],
                      precision_plan={
                        "x_to": "float8_weight_only",
                        "to_q": "float8_weight_only"
                      })
  selection = select_native_targets(module,
                                    same_type,
                                    allowed_types=FP8_TYPES,
                                    label="cache-dit FP8",
                                    log_tag="FP8")
  picked = {target.full_name: target.quant_type for target in selection.targets}
  assert picked == {
    "attn.to_q": "float8_weight_only",
    "attn.to_k": "float8_per_row",
    "attn.x_to_q": "float8_weight_only",
    "proj_out": "float8_per_row",
    "mod_proj": "float8_per_row",
  }


def test_native_selection_contract_and_exclude_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
  warnings = _spy_logger(monkeypatch, native_select.logger, "warning")
  module = _PlanToy()
  config = _config(exclude_layers=["drop"],
                   precision_plan={
                     "drop_mod": "float8_weight_only",
                     "keep": "float8_weight_only"
                   })
  selection = select_native_targets(module,
                                    config,
                                    allowed_types=FP8_TYPES,
                                    label="cache-dit FP8",
                                    log_tag="FP8")
  assert NativeSelection._fields == ("targets", "skipped_layers", "num_linear", "regions")
  assert len(selection) == 4
  targets, skipped, num_linear, regions = selection
  picked = {target.full_name: target.quant_type for target in targets}
  assert picked == {
    "first": "float8_per_row",
    "keep": "float8_weight_only",
    "other": "float8_per_row"
  }
  assert "bad" in skipped and "drop_mod" not in skipped
  assert num_linear == 5 and len(regions) == 1
  excluded_count = max(num_linear - len(targets) - len(skipped), 0)
  assert len(targets) + len(skipped) + excluded_count == num_linear == 5
  assert excluded_count == 1
  swallowed = [msg for msg in warnings if "matched only layers removed" in msg]
  assert len(swallowed) == 1
  assert "'drop_mod' (1 excluded, 0 filtered)" in swallowed[0]
  assert "exclude_layers" in swallowed[0]

  warnings.clear()
  filtered_config = _config(exclude_layers=[],
                            filter_fn=lambda _inner, name: name != "keep",
                            precision_plan={"keep": "float8_weight_only"})
  filtered = select_native_targets(module,
                                   filtered_config,
                                   allowed_types=FP8_TYPES,
                                   label="cache-dit FP8",
                                   log_tag="FP8")
  assert {target.full_name for target in filtered.targets} == {"first", "drop_mod", "other"}
  filtered_messages = [msg for msg in warnings if "matched only layers removed" in msg]
  assert len(filtered_messages) == 1
  assert "'keep' (0 excluded, 1 filtered)" in filtered_messages[0]

  warnings.clear()

  class _Partial(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.blocked_x = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
      self.x_plain = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

  partial_config = _config(exclude_layers=["blocked"], precision_plan={"x": "float8_weight_only"})
  partial = select_native_targets(_Partial(),
                                  partial_config,
                                  allowed_types=FP8_TYPES,
                                  label="cache-dit FP8",
                                  log_tag="FP8")
  assert {target.full_name for target in partial.targets} == {"x_plain"}
  assert not any("matched only layers removed" in msg for msg in warnings)


def test_collect_explicit_meta_warning_variants(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  warnings = _spy_logger(monkeypatch, precision_plan.logger, "warning")
  module = _PlanToy()
  config = _config(quant_type="nvfp4",
                   precision_plan={
                     "drop_mod": "nvfp4",
                     "does_not_exist": "nvfp4",
                     "keep": "nvfp4_weight_only"
                   })
  groups, supports = {}, {}
  metas = collect_explicit_meta(module, config, groups, supports)
  assert "drop_mod" not in metas and "keep" in metas
  assert groups.get("nvfp4_weight_only") == ["keep"]
  assert set(groups.get("nvfp4", [])) == {"first", "other", "bad"}
  assert supports["nvfp4"]["bad"] is False
  assert any("'drop_mod'" in msg and "excluded by exclude_layers" in msg for msg in warnings)
  assert any("'does_not_exist'" in msg and "did not match any quantizable layer." in msg
             for msg in warnings)
  assert not any("'keep'" in msg for msg in warnings)

  warnings.clear()
  filtered = collect_explicit_meta(
    module,
    _config(quant_type="nvfp4",
            exclude_layers=[],
            filter_fn=lambda _inner, name: name != "keep",
            precision_plan={"keep": "nvfp4"}), {}, {})
  assert "keep" not in filtered
  assert any("'keep'" in msg and "excluded by exclude_layers/filter_fn" in msg for msg in warnings)

  warnings.clear()
  explicit = collect_explicit_meta(
    module, _config(quant_type="nvfp4", exclude_layers=[], precision_plan={"drop_mod": "nvfp4"}),
    {}, {})
  assert "drop_mod" in explicit and not warnings

  warnings.clear()

  class _Partial(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.blocked_x = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
      self.x_plain = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

  partial = collect_explicit_meta(
    _Partial(),
    _config(quant_type="nvfp4", exclude_layers=["blocked"], precision_plan={"x": "nvfp4"}), {}, {})
  assert set(partial) == {"x_plain"} and not warnings

  class _Conflict(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.attn = nn.Module()
      self.attn.to_k = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
      self.attn.x_to_q = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

  for plan in ({
      "x_to": "float8_per_row",
      "to_q": "nvfp4_weight_only"
  }, {
      "to_q": "nvfp4_weight_only",
      "x_to": "float8_per_row"
  }):
    conflict_config = _config(quant_type="nvfp4", exclude_layers=[], precision_plan=plan)
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      collect_explicit_meta(_Conflict(), conflict_config, {}, {})


def test_single_family_quantize_atomic_conflict_and_counts(monkeypatch: pytest.MonkeyPatch) -> None:
  _patch_fake_native(monkeypatch)
  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  fp8_mod = importlib.import_module("cache_dit.quantization.fp8.quantize")
  fp4_mod = importlib.import_module("cache_dit.quantization.fp4.quantize")
  fp8_info = _spy_logger(monkeypatch, fp8_mod.logger, "info")
  fp4_info = _spy_logger(monkeypatch, fp4_mod.logger, "info")
  warnings = _spy_logger(monkeypatch, native_select.logger, "warning")

  model = _PlanToy()
  quantize(
    model,
    _config(exclude_layers=["drop"],
            precision_plan={
              "first": "float8_weight_only",
              "keep": "float8_per_block"
            }))
  assert model.first.tag == "QW8A16Linear:per_row"
  assert model.keep.tag == "QW8A8Linear:per_block"
  assert model.other.tag == "QW8A8Linear:per_row"
  assert type(model.drop_mod) is nn.Linear
  assert type(model.bad) is nn.Linear
  assert any("Quantized 3/5" in msg and "[plan: float8_per_block: 1, "
             "float8_per_row: 1, float8_weight_only: 1]" in msg and "1 skipped, 1 excluded" in msg
             for msg in fp8_info), fp8_info

  warnings.clear()
  swallow_model = _PlanToy()
  quantize(swallow_model,
           _config(exclude_layers=["drop"], precision_plan={"drop_mod": "float8_weight_only"}))
  assert any("'drop_mod' (1 excluded, 0 filtered)" in msg for msg in warnings), warnings

  for plan in ({
      "x_to": "float8_weight_only",
      "to_q": "float8_per_row"
  }, {
      "to_q": "float8_per_row",
      "x_to": "float8_weight_only"
  }):
    for exclude_layers in ([], ["attn.x_to_q"]):
      conflict_model = _PlanToy(with_prefix=True)
      conflict_config = _config(exclude_layers=exclude_layers, precision_plan=plan)
      with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
        quantize(conflict_model, conflict_config)
      assert type(conflict_model.attn.to_q) is nn.Linear
      assert type(conflict_model.attn.x_to_q) is nn.Linear
      assert not hasattr(conflict_model, "_is_quantized")

  fp4_model = _PlanToy(with_prefix=True)
  quantize(fp4_model, _config(quant_type="nvfp4", precision_plan={"attn.to_q":
                                                                  "nvfp4_weight_only"}))
  assert fp4_model.attn.to_q.tag == "NVFP4WeightOnlyLinear:rtn"
  assert fp4_model.attn.to_k.tag == "NVFP4Linear:rtn"
  assert type(fp4_model.mod_proj) is nn.Linear
  assert any("Quantized 4/5" in msg and "[plan: nvfp4: 3, nvfp4_weight_only: 1]" in msg
             and "0 skipped, 1 excluded" in msg for msg in fp4_info), fp4_info

  for plan in ({
      "x_to": "nvfp4_weight_only",
      "to_q": "nvfp4"
  }, {
      "to_q": "nvfp4",
      "x_to": "nvfp4_weight_only"
  }):
    conflict_model = _PlanToy(with_prefix=True)
    conflict_config = _config(quant_type="nvfp4", exclude_layers=[], precision_plan=plan)
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      quantize(conflict_model, conflict_config)
    assert type(conflict_model.attn.to_q) is nn.Linear
    assert type(conflict_model.attn.x_to_q) is nn.Linear
    assert not hasattr(conflict_model, "_is_quantized")

  for plan in ({
      "x_to": "float8_per_row",
      "to_q": "nvfp4_weight_only"
  }, {
      "to_q": "nvfp4_weight_only",
      "x_to": "float8_per_row"
  }):
    mixed_model = _PlanToy(with_prefix=True)
    mixed_config = _config(quant_type="nvfp4", exclude_layers=[], precision_plan=plan)
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      quantize(mixed_model, mixed_config)
    assert type(mixed_model.attn.to_k) is nn.Linear
    assert type(mixed_model.attn.x_to_q) is nn.Linear
    assert not hasattr(mixed_model, "_is_quantized")


def test_resolver_exhaustive_nonconflict_equivalence() -> None:
  import random

  layer_names = ("to_q", "attn.to_q", "x_to_q", "blocks.1.attn.to_k", "av", "to_qkv")
  type_choices = ("float8_per_row", "float8_weight_only", "float8_per_block")
  patterns = ("to", "q", "to_q", "attn", "to_", "x_to", "qkv", "blocks.1", "n_to", "absent")
  bases = ("float8_per_row", "nvfp4")
  rng = random.Random(20270101)
  checked = 0
  for _ in range(500):
    plan = {
      pattern: rng.choice(type_choices)
      for pattern in rng.sample(patterns, rng.randint(1, 4))
    }
    base = rng.choice(bases)
    for layer in layer_names:
      names = (layer, ) if rng.random() < 0.7 else (layer, f"alias.{layer}")
      matches = [(pattern, qtype) for pattern, qtype in plan.items()
                 if any(pattern in name for name in names)]
      matched_patterns = [pattern for pattern, _ in matches]
      if not matches:
        expected = base
      else:
        max_len = max(len(pattern) for pattern, _ in matches)
        top = [(pattern, qtype) for pattern, qtype in matches if len(pattern) == max_len]
        if len({qtype for _, qtype in top}) > 1:
          qtype, matched, conflicts = resolve_quant_type(names, base, plan)
          assert qtype == base and matched == matched_patterns
          assert {pattern for pattern, _ in conflicts} == {pattern for pattern, _ in top}
          assert conflicts == top
          with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
            resolve_layer_quant_type(names, base, plan)
          checked += 1
          continue
        expected = max(matches, key=lambda item: len(item[0]))[1]
      assert resolve_layer_quant_type(names, base, plan) == expected
      qtype, matched, conflicts = resolve_quant_type(names, base, plan)
      assert qtype == expected and conflicts == [] and matched == matched_patterns
      checked += 1
  assert checked >= 1500


@requires_native_fp8
def test_native_fp8_plan_conflict_and_exclude_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
  fp8_mod = importlib.import_module("cache_dit.quantization.fp8.quantize")
  fp8_info = _spy_logger(monkeypatch, fp8_mod.logger, "info")
  warnings = _spy_logger(monkeypatch, native_select.logger, "warning")

  model = _PlanToy(dim=256, with_prefix=True).cuda().eval()
  quantize(model, _config(precision_plan={"attn.to_q": "float8_weight_only"}))
  assert isinstance(model.attn.to_q, QW8A16Linear)
  assert isinstance(model.attn.to_k, QW8A8Linear)
  assert isinstance(model.attn.x_to_q, QW8A8Linear)
  assert isinstance(model.proj_out, QW8A8Linear)
  assert isinstance(model.mod_proj, nn.Linear)
  inputs = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    output = model(inputs)
  assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()
  assert any("Quantized 4/5" in msg and "float8_per_row: 3" in msg
             and "float8_weight_only: 1" in msg and "0 skipped, 1 excluded" in msg
             for msg in fp8_info), fp8_info

  warnings.clear()
  swallow_model = _PlanToy(dim=256, with_prefix=True).cuda().eval()
  quantize(swallow_model, _config(precision_plan={"mod_proj": "float8_weight_only"}))
  assert any("'mod_proj' (1 excluded, 0 filtered)" in msg for msg in warnings), warnings

  for plan in ({
      "x_to": "float8_weight_only",
      "to_q": "float8_per_row"
  }, {
      "to_q": "float8_per_row",
      "x_to": "float8_weight_only"
  }):
    conflict_model = _PlanToy(dim=256, with_prefix=True).cuda().eval()
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      quantize(conflict_model, _config(exclude_layers=[], precision_plan=plan))
    assert type(conflict_model.attn.to_q) is nn.Linear
    assert type(conflict_model.attn.to_k) is nn.Linear
    assert type(conflict_model.attn.x_to_q) is nn.Linear
    assert not hasattr(conflict_model, "_is_quantized")


@requires_native_fp4
def test_native_fp4_plan_conflict_and_exclude_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
  fp4_mod = importlib.import_module("cache_dit.quantization.fp4.quantize")
  fp4_info = _spy_logger(monkeypatch, fp4_mod.logger, "info")
  warnings = _spy_logger(monkeypatch, native_select.logger, "warning")

  model = _PlanToy(dim=256, with_prefix=True).cuda().eval()
  quantize(model, _config(quant_type="nvfp4", precision_plan={"attn.to_q": "nvfp4_weight_only"}))
  assert isinstance(model.attn.to_q, NVFP4WeightOnlyLinear)
  assert isinstance(model.attn.to_k, NVFP4Linear)
  assert isinstance(model.attn.x_to_q, NVFP4Linear)
  assert isinstance(model.proj_out, NVFP4Linear)
  assert isinstance(model.mod_proj, nn.Linear)
  inputs = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
  with torch.no_grad():
    output = model(inputs)
  assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()
  assert any("Quantized 4/5" in msg and "nvfp4: 3" in msg and "nvfp4_weight_only: 1" in msg
             and "0 skipped, 1 excluded" in msg for msg in fp4_info), fp4_info

  warnings.clear()
  swallow_model = _PlanToy(dim=256, with_prefix=True).cuda().eval()
  quantize(swallow_model,
           _config(quant_type="nvfp4", precision_plan={"mod_proj": "nvfp4_weight_only"}))
  assert any("'mod_proj' (1 excluded, 0 filtered)" in msg for msg in warnings), warnings

  for plan in ({
      "x_to": "nvfp4_weight_only",
      "to_q": "nvfp4"
  }, {
      "to_q": "nvfp4",
      "x_to": "nvfp4_weight_only"
  }):
    conflict_model = _PlanToy(dim=256, with_prefix=True).cuda().eval()
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      quantize(conflict_model, _config(quant_type="nvfp4", exclude_layers=[], precision_plan=plan))
    assert type(conflict_model.attn.to_q) is nn.Linear
    assert type(conflict_model.attn.to_k) is nn.Linear
    assert type(conflict_model.attn.x_to_q) is nn.Linear
    assert not hasattr(conflict_model, "_is_quantized")


def _counting_filter(drop_name: str = ""):
  counts: dict[str, int] = {}

  def _filter(_inner, name):
    counts[name] = counts.get(name, 0) + 1
    return drop_name not in name

  return _filter, counts


def test_mixed_plan_filter_fn_is_evaluated_once_per_candidate(monkeypatch) -> None:
  _patch_fake_native(monkeypatch)
  filter_fn, counts = _counting_filter("x_to_q")
  model = _PlanToy(with_prefix=True)
  quantize(
    model,
    _config(quant_type="nvfp4",
            exclude_layers=[],
            precision_plan={"attn.to_q": "float8_weight_only"},
            filter_fn=filter_fn))
  assert counts == {
    "attn.to_q": 1,
    "attn.to_k": 1,
    "attn.x_to_q": 1,
    "proj_out": 1,
    "mod_proj": 1,
  }
  assert getattr(model, "_fp8_quantized_layers", ()) == ("attn.to_q", )
  assert sorted(getattr(model, "_fp4_quantized_layers",
                        ())) == ["attn.to_k", "mod_proj", "proj_out"]
  assert type(model.attn.x_to_q) is nn.Linear
  assert model._fp8_skipped_layers == {}
  assert model._fp4_skipped_layers == {}
  assert model._is_quantized is True
  assert model._quantize_type == "nvfp4"

  pure_model = _PlanToy(with_prefix=True)
  quantize(
    pure_model,
    _config(quant_type="nvfp4",
            exclude_layers=[],
            precision_plan={"attn.to_q": "float8_weight_only"},
            filter_fn=lambda _inner, name: "x_to_q" not in name))
  assert getattr(pure_model, "_fp8_quantized_layers", ()) == getattr(model, "_fp8_quantized_layers")
  assert (getattr(pure_model, "_fp4_quantized_layers", ()) == getattr(model,
                                                                      "_fp4_quantized_layers"))
  assert pure_model._fp8_skipped_layers == model._fp8_skipped_layers
  assert pure_model._fp4_skipped_layers == model._fp4_skipped_layers
  assert pure_model._quantize_type == model._quantize_type
  assert pure_model._exclude_layers == model._exclude_layers
  assert pure_model.attn.to_q.tag == model.attn.to_q.tag
  for name in ("attn.to_k", "mod_proj", "proj_out"):
    assert pure_model.get_submodule(name).tag == model.get_submodule(name).tag


def test_mixed_plan_stateful_filter_fn_raises_on_second_call(monkeypatch) -> None:
  _patch_fake_native(monkeypatch)
  seen: set[str] = set()

  def _filter(_inner, name):
    if name in seen:
      raise RuntimeError("filter_fn must be evaluated once per layer")
    seen.add(name)
    return True

  model = _PlanToy(with_prefix=True)
  quantize(
    model,
    _config(quant_type="nvfp4",
            exclude_layers=[],
            precision_plan={"attn.to_q": "float8_weight_only"},
            filter_fn=_filter))
  assert seen == {"attn.to_q", "attn.to_k", "attn.x_to_q", "proj_out", "mod_proj"}
  assert getattr(model, "_fp8_quantized_layers", ()) == ("attn.to_q", )
  assert sorted(getattr(model, "_fp4_quantized_layers",
                        ())) == ["attn.to_k", "attn.x_to_q", "mod_proj", "proj_out"]
  assert model._is_quantized is True


def test_mixed_plan_one_shot_generator_filter_fn_runs_to_completion(monkeypatch) -> None:
  _patch_fake_native(monkeypatch)
  answers = iter([True] * 5)

  def _filter(_inner, name):
    del name
    return next(answers)

  model = _PlanToy(with_prefix=True)
  quantize(
    model,
    _config(quant_type="nvfp4",
            exclude_layers=[],
            precision_plan={"attn.to_q": "float8_weight_only"},
            filter_fn=_filter))
  assert list(answers) == []
  assert getattr(model, "_fp8_quantized_layers", ()) == ("attn.to_q", )
  assert sorted(getattr(model, "_fp4_quantized_layers",
                        ())) == ["attn.to_k", "attn.x_to_q", "mod_proj", "proj_out"]
  assert model._is_quantized is True


def test_execute_groups_passes_filter_free_config_to_run_group(monkeypatch) -> None:
  import inspect

  _patch_fake_native(monkeypatch)
  calls = []
  original_run_group = precision_plan.run_group

  def _spy_run_group(module, config, quant_type, names):
    calls.append((quant_type, list(names), config.filter_fn))
    return original_run_group(module, config, quant_type, names)

  monkeypatch.setattr(precision_plan, "run_group", _spy_run_group)
  filter_fn, counts = _counting_filter("x_to_q")
  model = _PlanToy(with_prefix=True)
  config = _config(quant_type="nvfp4",
                   exclude_layers=[],
                   precision_plan={"attn.to_q": "float8_weight_only"},
                   filter_fn=filter_fn)
  quantize(model, config)
  assert len(calls) == 2
  assert all(group_filter is None for _quant_type, _names, group_filter in calls)
  assert sum(counts.values()) == 5
  assert config.filter_fn is filter_fn

  params = list(inspect.signature(precision_plan.run_group).parameters)
  assert params == ["module", "config", "quant_type", "names"]

  direct_model = _PlanToy(with_prefix=True)
  direct_calls = []

  def _direct_filter(_inner, name):
    direct_calls.append(name)
    return "x_to_q" not in name

  direct_config = _config(quant_type="nvfp4", exclude_layers=[], filter_fn=_direct_filter)
  quantized, _skipped = precision_plan.run_group(direct_model, direct_config, "nvfp4",
                                                 ["attn.to_k", "attn.x_to_q"])
  assert quantized == ["attn.to_k"]
  assert direct_calls == ["attn.to_k", "attn.x_to_q"]
  assert type(direct_model.attn.x_to_q) is nn.Linear


def test_execute_groups_fixed_role_config_keeps_single_filter_evaluation(monkeypatch) -> None:
  import dataclasses

  _patch_fake_native(monkeypatch)
  filter_fn, counts = _counting_filter("x_to_q")
  model = _PlanToy(with_prefix=True)
  auto_cfg = _config(quant_type="nvfp4",
                     exclude_layers=[],
                     auto_precision={
                       "policy": "fixed_role",
                       "high_quant_type": "float8_per_row"
                     },
                     filter_fn=filter_fn)
  metas = precision_plan.collect_auto_meta(model, auto_cfg, "nvfp4", "float8_per_row")
  assert sorted(metas) == ["attn.to_k", "attn.to_q", "mod_proj", "proj_out"]
  assert counts == {
    "attn.to_q": 1,
    "attn.to_k": 1,
    "attn.x_to_q": 1,
    "proj_out": 1,
    "mod_proj": 1,
  }

  calls = []
  original_run_group = precision_plan.run_group

  def _spy_run_group(module, config, quant_type, names):
    calls.append((quant_type, list(names), config.filter_fn))
    return original_run_group(module, config, quant_type, names)

  monkeypatch.setattr(precision_plan, "run_group", _spy_run_group)
  groups = {
    "nvfp4": ["attn.to_k", "mod_proj", "proj_out"],
    "float8_per_row": ["attn.to_q"],
  }
  effective = dataclasses.replace(auto_cfg,
                                  auto_precision=None,
                                  precision_plan=None,
                                  exclude_layers=[])
  precision_plan.execute_groups(model, auto_cfg, effective, groups, None, strict=True)
  assert counts == {
    "attn.to_q": 1,
    "attn.to_k": 1,
    "attn.x_to_q": 1,
    "proj_out": 1,
    "mod_proj": 1,
  }
  assert len(calls) == 2
  assert all(group_filter is None for _quant_type, _names, group_filter in calls)
  assert getattr(model, "_fp8_quantized_layers", ()) == ("attn.to_q", )
  assert sorted(getattr(model, "_fp4_quantized_layers",
                        ())) == ["attn.to_k", "mod_proj", "proj_out"]
  assert type(model.attn.x_to_q) is nn.Linear
  assert model._is_quantized is True
  assert model._quantize_config is effective


def test_mixed_plan_filter_exclude_warnings_and_metadata_stable(monkeypatch) -> None:
  _patch_fake_native(monkeypatch)
  plan_warnings = _spy_logger(monkeypatch, precision_plan.logger, "warning")
  select_warnings = _spy_logger(monkeypatch, native_select.logger, "warning")
  filter_fn, counts = _counting_filter("x_to_q")
  model = _PlanToy(with_prefix=True)
  config = _config(quant_type="nvfp4",
                   precision_plan={
                     "attn.to_q": "float8_weight_only",
                     "attn.x_to_q": "nvfp4_weight_only",
                     "mod_proj": "nvfp4_weight_only",
                   },
                   filter_fn=filter_fn)
  quantize(model, config)
  assert counts == {"attn.to_q": 1, "attn.to_k": 1, "attn.x_to_q": 1, "proj_out": 1}
  matched_msgs = [msg for msg in plan_warnings if "matched layer(s)" in msg]
  assert len(matched_msgs) == 2, plan_warnings
  assert any("'mod_proj'" in msg and "excluded by exclude_layers/filter_fn" in msg
             for msg in matched_msgs)
  assert any("'attn.x_to_q'" in msg and "excluded by exclude_layers/filter_fn" in msg
             for msg in matched_msgs)
  assert not any("matched only layers removed" in msg for msg in select_warnings), select_warnings
  assert getattr(model, "_fp8_quantized_layers", ()) == ("attn.to_q", )
  assert sorted(getattr(model, "_fp4_quantized_layers", ())) == ["attn.to_k", "proj_out"]
  assert type(model.attn.x_to_q) is nn.Linear
  assert type(model.mod_proj) is nn.Linear
  assert model._is_quantized is True
  assert model._quantize_config is config
  assert model._quantize_type == "nvfp4"
  assert model._exclude_layers == list(config.exclude_layers or [])
  assert model._fp8_skipped_layers == {}
  assert model._fp4_skipped_layers == {}
