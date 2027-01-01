"""Regression tests for the owned/family split in `BlockAdapterRegister`.

An adapter registered with `owned=True` encodes knowledge of cache-dit's **own** model
implementation: a class-identity assertion, a layer-KV contract (`force_full_compute`), or a marker
only the vendored transformer sets. A downstream fork can reuse the same class name (sglang's
`LongLive2Transformer3DModel`, vllm-omni's `LongCatVideoAvatarTransformer3DModel`, ...), and before
this split the registry dispatched those foreign classes into the owned adapter, which either
asserted or - worse - silently cached the wrong architecture.

The tests below lock the dispatch boundary:

* a foreign class that merely reuses an owned family name never gets the owned adapter;
* it must not fall through to a shorter family prefix either (a foreign `WanS2V*` must not become a
  plain `Wan` model);
* cache-dit's own classes - including test subclasses of its pipelines - still dispatch;
* family adapters are untouched, and the `_predefined_adapters_has_separate_cfg` fallback keeps
  answering for a rejected class.

Usage:
  python -m pytest tests/api/test_block_adapter_register_owned.py -q
"""

import importlib.util
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import cache_dit
import cache_dit.caching.block_adapters.model_adapters as model_adapters_pkg
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.block_adapters.block_registers import logger as registry_logger


@pytest.fixture(autouse=True)
def _isolate_registry():
  """Restore the registry tables so the cases cannot leak into each other.

  The failure tables are accessed only through `BlockAdapterRegister` attributes (never rebound
  via an imported alias), so rebinding them on teardown below is sufficient.
  """
  adapters = dict(BlockAdapterRegister._adapters)
  owned = set(BlockAdapterRegister._owned_adapters)
  warned = set(BlockAdapterRegister._warned_owned_mismatch)
  real_probe = set(getattr(BlockAdapterRegister, "_requires_real_probe", set()))
  import_failures = dict(getattr(BlockAdapterRegister, "_import_failures", {}))
  failed_prefixes = dict(getattr(BlockAdapterRegister, "_failed_prefixes", {}))
  warned_failed = set(getattr(BlockAdapterRegister, "_warned_failed_prefixes", set()))
  try:
    yield
  finally:
    BlockAdapterRegister._adapters.clear()
    BlockAdapterRegister._adapters.update(adapters)
    BlockAdapterRegister._owned_adapters.clear()
    BlockAdapterRegister._owned_adapters.update(owned)
    BlockAdapterRegister._warned_owned_mismatch.clear()
    BlockAdapterRegister._warned_owned_mismatch.update(warned)
    BlockAdapterRegister._requires_real_probe.clear()
    BlockAdapterRegister._requires_real_probe.update(real_probe)
    BlockAdapterRegister._import_failures = import_failures
    BlockAdapterRegister._failed_prefixes = failed_prefixes
    BlockAdapterRegister._warned_failed_prefixes = warned_failed


class _Block(torch.nn.Module):

  def forward(self, hidden_states, encoder_hidden_states=None):
    return hidden_states


class _TwoStackTransformer(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList([_Block()])
    self.single_transformer_blocks = torch.nn.ModuleList([_Block()])


def test_foreign_class_with_owned_prefix_is_skipped():
  # Same class name as cache-dit's vendored LongLive 2.0 transformer, but defined outside the
  # package: the owned adapter must not be bound to it.
  ForeignLongLive2 = type("LongLive2Transformer3DModel", (torch.nn.Module, ), {})
  foreign = ForeignLongLive2()

  assert not BlockAdapterRegister.is_supported(foreign)
  assert BlockAdapterRegister.get_adapter(foreign) is None


def test_owned_prefix_does_not_fall_through_to_a_wider_family():
  # "WanS2V" is registered before "Wan"; skipping the owned adapter must stop the lookup instead of
  # binding the foreign class to the generic Wan adapter.
  ForeignWanS2V = type("WanS2VTransformer3DModel", (torch.nn.Module, ), {})
  original = BlockAdapterRegister._adapters["Wan"]
  calls = []

  def _sentinel(*args, **kwargs):
    calls.append(1)
    return original(*args, **kwargs)

  BlockAdapterRegister._adapters["Wan"] = _sentinel
  try:
    assert BlockAdapterRegister.get_adapter(ForeignWanS2V()) is None
    assert calls == [], "foreign WanS2V class fell through to the generic Wan adapter"
  finally:
    BlockAdapterRegister._adapters["Wan"] = original


def test_cache_dit_owned_class_still_dispatches():
  from cache_dit.models.pipelines.longlive2 import LongLive2Pipeline
  from cache_dit.models.pipelines.longlive2.transformer import LongLive2Transformer3DModel

  pipeline = LongLive2Pipeline.__new__(LongLive2Pipeline)
  transformer = LongLive2Transformer3DModel.__new__(LongLive2Transformer3DModel)
  assert BlockAdapterRegister.is_supported(pipeline)
  assert BlockAdapterRegister.is_supported(transformer)

  # Downstream tests and users subclass the pipelines they shipped (keeping the class-name prefix,
  # as `tests/api/test_longlive2_adapter.py` does); the ownership probe walks the MRO so such a
  # subclass keeps dispatching even though its own module is not `cache_dit`.
  class LongLive2TestPipeline(LongLive2Pipeline):
    pass

  derived = LongLive2TestPipeline.__new__(LongLive2TestPipeline)
  assert BlockAdapterRegister.is_supported(derived)


def test_family_prefix_still_dispatches():

  class FluxPipeline(torch.nn.Module):
    pass

  original = BlockAdapterRegister._adapters["Flux"]
  sentinel = object()

  BlockAdapterRegister._adapters["Flux"] = lambda *args, **kwargs: sentinel
  try:
    assert BlockAdapterRegister.is_supported(FluxPipeline())
    assert BlockAdapterRegister.get_adapter(FluxPipeline()) is sentinel
  finally:
    BlockAdapterRegister._adapters["Flux"] = original


def test_flux2_klein_accepts_a_non_diffusers_transformer():
  # `_Flux2Klein` is a diffusers family adapter (its reference class lives in diffusers), so a
  # vendored transformer exposing the same two block stacks must still resolve instead of tripping
  # the strict `isinstance` check.
  transformer = type("_Flux2KleinTransformer2DModel", (_TwoStackTransformer, ), {})()

  adapter = BlockAdapterRegister.get_adapter(transformer)

  assert adapter is not None
  assert adapter.blocks_name == ["transformer_blocks", "single_transformer_blocks"]


def test_hidream_o1_does_not_fall_through_to_hidream():
  # `HiDreamO1Image` is registered before `HiDream`, and the generic HiDream adapter does not assert
  # the class identity, so a fall-through here would silently cache a foreign model.
  ForeignHiDreamO1 = type("HiDreamO1ImageTransformer3DModel", (torch.nn.Module, ), {})

  assert BlockAdapterRegister.get_adapter(ForeignHiDreamO1()) is None


def test_owned_mismatch_is_logged_once_per_class(caplog):
  Foreign = type("LongLive2Transformer3DModel", (torch.nn.Module, ), {})

  with caplog.at_level(logging.WARNING):
    for _ in range(3):
      assert BlockAdapterRegister.get_adapter(Foreign()) is None

  records = [r for r in caplog.records if "reuses cache-dit" in r.getMessage()]
  assert len(records) == 1, "the owned-mismatch warning must be de-duplicated per class name"
  assert "Pass an explicit `BlockAdapter" in records[0].getMessage()


def test_owned_registration_must_stay_supported():
  with pytest.raises(ValueError, match="requires `supported=True`"):
    BlockAdapterRegister.register("SomeOwnedFamily", supported=False, owned=True)


def test_rejected_owned_class_does_not_get_the_cfg_prefix_fallback():
  # `BooguImage` sits in `_predefined_adapters_has_separate_cfg`, but the fallback must not speak for
  # a class refused above: a single-forward vendored model would be counted as two forwards.
  ForeignBooguImage = type("BooguImageTransformer2DModel", (torch.nn.Module, ), {})

  assert BlockAdapterRegister.get_adapter(ForeignBooguImage()) is None
  assert BlockAdapterRegister.has_separate_cfg(ForeignBooguImage()) is False


def _literal_register_prefixes(module_path: Path) -> list:
  """Collect literal `BlockAdapterRegister.register(...)` prefixes via the package AST helper."""
  return model_adapters_pkg._declared_register_prefixes(module_path)


def _run_registry_subprocess(tmp_path, script: str, *args) -> subprocess.CompletedProcess:
  """Run a registry probe script in a clean child interpreter with CPU-only env."""
  src_dir = str(Path(cache_dit.__file__).resolve().parents[1])
  env = dict(os.environ)
  env["PYTHONPATH"] = os.pathsep.join(p for p in (src_dir, env.get("PYTHONPATH", "")) if p)
  env["CUDA_VISIBLE_DEVICES"] = ""
  env["CACHE_DIT_LOG_LEVEL"] = "info"
  env["HF_HUB_OFFLINE"] = "1"
  env["TRANSFORMERS_OFFLINE"] = "1"
  env.pop("CACHE_DIT_LOG_DIR", None)
  proc = subprocess.run(
    [sys.executable, "-c", script, *[json.dumps(a) for a in args]],
    cwd=str(tmp_path),
    env=env,
    capture_output=True,
    text=True,
    timeout=120,
  )
  assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
  return proc


def test_registry_import_failure_isolates_modules_and_preserves_survivor_order(tmp_path):
  """ImportError/AttributeError in two series must not wipe out or reorder other prefixes."""
  repo_root = Path(__file__).resolve().parents[2]
  ma_dir = repo_root / "src" / "cache_dit" / "caching" / "block_adapters" / "model_adapters"
  flux_prefixes = set(_literal_register_prefixes(ma_dir / "flux.py"))
  mochi_prefixes = set(_literal_register_prefixes(ma_dir / "mochi.py"))
  expected_survivors = [
    k for k in BlockAdapterRegister._adapters if k not in (flux_prefixes | mochi_prefixes)
  ]

  script = r'''
import importlib.abc
import json
import logging
import sys
from types import SimpleNamespace

TARGETS = {
  "cache_dit.caching.block_adapters.model_adapters.flux": ImportError("simulated flux dep missing"),
  "cache_dit.caching.block_adapters.model_adapters.mochi": AttributeError("simulated mochi attr drift"),
}

class FailingFinder(importlib.abc.MetaPathFinder):
  def find_spec(self, fullname, path=None, target=None):
    if fullname in TARGETS:
      raise TARGETS[fullname]
    return None

sys.meta_path.insert(0, FailingFinder())
import torch
import cache_dit
import cache_dit.caching.block_adapters as ba
from cache_dit.caching.block_adapters import BlockAdapterRegister as R
import cache_dit.caching.block_adapters.block_registers as reg_mod

failures = R.import_failures()
flux_mod = "cache_dit.caching.block_adapters.model_adapters.flux"
mochi_mod = "cache_dit.caching.block_adapters.model_adapters.mochi"
assert flux_mod in failures and mochi_mod in failures, failures
assert "simulated flux dep missing" in failures[flux_mod]
assert "simulated mochi attr drift" in failures[mochi_mod]

keys = list(R._adapters)
expected = json.loads(sys.argv[1])
assert keys == expected, (keys[:12], expected[:12])

failed = R.failed_prefixes()
for p in ("Flux", "Flux3", "_Flux3Klein", "_Flux2Klein"):
  assert p not in R._adapters and p in failed, (p, sorted(failed))
assert set(R._owned_adapters) <= set(R._adapters)
assert set(R._requires_real_probe) <= set(R._adapters)

records = []
class Capture(logging.Handler):
  def emit(self, record):
    records.append(record.getMessage())

handler = Capture()
reg_mod.logger.addHandler(handler)
try:
  assert R.is_supported("FluxPipeline") is False
finally:
  reg_mod.logger.removeHandler(handler)
assert any("Flux" in m and "simulated flux dep missing" in m for m in records), records

try:
  R.get_adapter("FluxPipeline")
  raise AssertionError("get_adapter should raise ImportError for failed prefix")
except ImportError as exc:
  assert "simulated flux dep missing" in str(exc) and "Flux" in str(exc), str(exc)

for attr in ("flux_adapter", "mochi_adapter"):
  fn = getattr(ba, attr)
  assert getattr(fn, "_cache_dit_import_error", False) is True, (attr, fn)
  try:
    fn(object())
    raise AssertionError(attr + " should raise")
  except ImportError as exc:
    assert "failed to import" in str(exc), str(exc)

FluxFakeModel = type("FluxFakeModel", (torch.nn.Module, ), {})
assert isinstance(R.has_separate_cfg(FluxFakeModel()), bool)

# Choosing auto v1 for an unrelated transformer must not re-import the missing FLUX adapter.
pipe = SimpleNamespace(transformer=torch.nn.Identity())
adapter = cache_dit.AutoBlockAdapter(pipe=pipe, cache_mode="v1")
assert adapter.cache_mode == "v1"
print("SUBPROCESS1_OK")
'''
  proc = _run_registry_subprocess(tmp_path, script, expected_survivors)
  assert "SUBPROCESS1_OK" in proc.stdout


def test_registry_partial_module_failure_rolls_back_owned_and_probe_flags(tmp_path):
  """A module failing after decorators ran must leave no partial prefixes in any table."""
  repo_root = Path(__file__).resolve().parents[2]
  ma_dir = repo_root / "src" / "cache_dit" / "caching" / "block_adapters" / "model_adapters"
  wan_prefixes = _literal_register_prefixes(ma_dir / "wan.py")
  expected_survivors = [k for k in BlockAdapterRegister._adapters if k not in set(wan_prefixes)]

  script = r'''
import importlib.abc
import importlib.machinery
import json
import sys

TARGET = "cache_dit.caching.block_adapters.model_adapters.wan"

class LateFailLoader(importlib.abc.Loader):
  def __init__(self, wrapped):
    self.wrapped = wrapped
  def create_module(self, spec):
    return None
  def exec_module(self, module):
    code = self.wrapped.get_code(module.__name__)
    exec(code, module.__dict__)
    raise ImportError("simulated late failure after decorators")

class WrapFinder(importlib.abc.MetaPathFinder):
  def find_spec(self, fullname, path=None, target=None):
    if fullname != TARGET:
      return None
    spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
    if spec is not None:
      spec.loader = LateFailLoader(spec.loader)
    return spec

sys.meta_path.insert(0, WrapFinder())
import cache_dit
from cache_dit.caching.block_adapters import BlockAdapterRegister as R

wan_prefixes = json.loads(sys.argv[1])
expected = json.loads(sys.argv[2])
for p in wan_prefixes:
  assert p not in R._adapters, p
  assert p not in R._owned_adapters, p
  assert p not in R._requires_real_probe, p
  assert p in R.failed_prefixes(), p

assert list(R._adapters) == expected
assert "cache_dit.caching.block_adapters.model_adapters.wan" in R.import_failures()
assert set(R._owned_adapters) <= set(R._adapters)
assert set(R._requires_real_probe) <= set(R._adapters)
print("SUBPROCESS2_OK")
'''
  proc = _run_registry_subprocess(tmp_path, script, wan_prefixes, expected_survivors)
  assert "SUBPROCESS2_OK" in proc.stdout


def test_non_import_attribute_error_not_swallowed_by_series_loader():
  """Unexpected exceptions like `RuntimeError` must still fail loudly."""
  import importlib.abc

  target_name = f"{model_adapters_pkg.__name__}._synthetic_runtime_bug"

  class BugFinder(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname, path=None, target=None):
      if fullname == target_name:
        raise RuntimeError("synthetic module code bug")
      return None

  finder = BugFinder()
  sys.meta_path.insert(0, finder)
  try:
    with pytest.raises(RuntimeError, match="synthetic module code bug"):
      model_adapters_pkg._import_series_module("_synthetic_runtime_bug")
  finally:
    sys.meta_path.remove(finder)


def test_failed_prefix_observable_and_internal_cfg_probe_contained(monkeypatch):
  """`is_supported` warns and returns False for failed prefixes; CFG probes don't raise."""
  BlockAdapterRegister._import_failures[
    "cache_dit.caching.block_adapters.model_adapters.fakeboom"] = "ImportError: simulated boom"
  BlockAdapterRegister._failed_prefixes["FakeBoom"] = "ImportError: simulated boom"

  messages = []

  class _Capture(logging.Handler):

    def emit(self, record):
      messages.append(record.getMessage())

  handler = _Capture()
  registry_logger.addHandler(handler)
  try:
    assert BlockAdapterRegister.is_supported("FakeBoomPipeline") is False
  finally:
    registry_logger.removeHandler(handler)
  assert any("FakeBoom" in m and "simulated boom" in m for m in messages), messages

  with pytest.raises(ImportError, match="simulated boom"):
    BlockAdapterRegister.get_adapter("FakeBoomPipeline")

  def _raise_import_error(cls, *args, **kwargs):
    raise ImportError("simulated boom")

  monkeypatch.setattr(BlockAdapterRegister, "get_adapter", classmethod(_raise_import_error))
  FakeBoomTransformer = type("FakeBoomTransformer", (torch.nn.Module, ), {})
  assert BlockAdapterRegister.has_separate_cfg(FakeBoomTransformer()) is False


def test_parallelism_only_path_survives_get_adapter_import_error(monkeypatch):
  """`parallelism_config`-only `enable_cache` keeps enumerating modules on adapter ImportError."""
  from cache_dit import ParallelismConfig
  from cache_dit.caching import cache_interface as ci_module

  def _raise_import_error(cls, *args, **kwargs):
    raise ImportError("simulated adapter import failure")

  called = []

  def _fake_enable_parallelism(transformers, *args, **kwargs):
    called.append(list(transformers))
    return transformers

  monkeypatch.setattr(BlockAdapterRegister, "get_adapter", classmethod(_raise_import_error))
  monkeypatch.setattr(ci_module, "_enable_parallelism", _fake_enable_parallelism)
  monkeypatch.setattr(ci_module, "check_min_bn_blocks", lambda *args, **kwargs: None)
  monkeypatch.setattr(ci_module, "check_controlnet", lambda pipe: False)

  from cache_dit import ForwardPattern
  from utils import RandPipeline

  monkeypatch.setattr(ParallelismConfig, "_get_world_size", lambda self: 2)
  monkeypatch.setattr(ci_module, "validate_tp_compatibility", lambda *args, **kwargs: None)
  parallel_cfg = ParallelismConfig(ulysses_size=2)
  pipe = type("S1ParallelFallbackPipe", (RandPipeline, ), {})(pattern=ForwardPattern.Pattern_0)
  out = cache_dit.enable_cache(pipe, parallelism_config=parallel_cfg)
  assert out is pipe
  assert len(called) == 1 and len(called[0]) >= 1
  cache_dit.disable_cache(pipe)


def test_registry_health_shadowing_order_and_audit_report_contracts():
  """Pin clean import health, semantic prefix ordering and audit report invariants."""
  assert BlockAdapterRegister.import_failures() == {}
  assert BlockAdapterRegister.failed_prefixes() == {}
  for prefix, factory in BlockAdapterRegister._adapters.items():
    assert not getattr(factory, "_cache_dit_import_error", False), prefix
    assert getattr(factory, "__name__", "") != "import_error_adapter", prefix
  assert set(BlockAdapterRegister._owned_adapters) <= set(BlockAdapterRegister._adapters)
  assert set(BlockAdapterRegister._requires_real_probe) <= set(BlockAdapterRegister._adapters)

  keys = list(BlockAdapterRegister._adapters)

  def _before(earlier, later):
    assert earlier in keys and later in keys, (earlier, later)
    assert keys.index(earlier) < keys.index(later), (earlier, later)

  _before("_Flux3Klein", "Flux")
  _before("Flux3", "Flux")
  _before("MiniMaxH3Image", "MiniMaxH3")
  for prefix in ("WanS2V", "WanSpeechToVideo", "WanAnimate2"):
    _before(prefix, "Wan")
  for prefix in ("QwenImage21", "_QwenImage21"):
    _before(prefix, "QwenImage")
  _before("BriaFibo2", "BriaFibo")
  _before("BriaFibo", "Bria")
  for prefix in ("SanaVideo2", "SanaVideo", "SanaImageToVideo", "SanaWM"):
    _before(prefix, "Sana")
  _before("StableAudio3", "StableAudio")
  _before("HiDreamO1Image", "HiDream")
  # `Ideogram46*` class names also start with `Ideogram4`: the newer family must register first.
  _before("Ideogram46", "Ideogram4")
  # Intentional legacy order pinned by model_adapters/__init__.py docstring: `HunyuanDiT` is
  # registered before `HunyuanDiTPAG` today, and this test pins current behavior rather than
  # changing dispatch to longest-prefix (R24 non-goal).
  _before("HunyuanDiT", "HunyuanDiTPAG")

  ma_dir = Path(model_adapters_pkg.__file__).resolve().parent
  all_py_stems = {p.stem for p in ma_dir.glob("*.py")} - {"__init__", "common"}
  assert set(model_adapters_pkg._SERIES_MODULES) == all_py_stems
  assert len(model_adapters_pkg._SERIES_MODULES) == len(all_py_stems)

  ast_prefixes = set()
  for name in model_adapters_pkg._SERIES_MODULES:
    ast_prefixes.update(model_adapters_pkg._declared_register_prefixes(ma_dir / f"{name}.py"))
  assert ast_prefixes == set(BlockAdapterRegister._adapters)

  audit_path = Path(__file__).resolve().parents[2] / "tools" / "v2_adapter_audit.py"
  spec = importlib.util.spec_from_file_location("v2_adapter_audit_for_test", audit_path)
  audit_mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(audit_mod)
  report = audit_mod.build_report()
  json.dumps(report)

  explicit_prefixes = [row["prefix"] for row in report["explicit"]]
  default_prefixes = [row["prefix"] for row in report["default_only"]]
  assert not (set(explicit_prefixes) & set(default_prefixes))
  assert set(explicit_prefixes) | set(default_prefixes) == set(BlockAdapterRegister._adapters)
  assert len(explicit_prefixes) + len(default_prefixes) == len(BlockAdapterRegister._adapters)

  surfaces = report["v2_surfaces"]
  assert len({s["surface_id"] for s in surfaces}) == len(surfaces)
  # Exact set pin: adding/removing a forcing surface is a deliberate contract change that must
  # update this test (and the audit review) explicitly rather than drifting silently.
  expected_forcing = sorted([
    "chroma.v2",
    "flux.v2",
    "glm_image.v2",
    "hunyuan_dit.v2",
    "ltx2.v2",
    "qwen_image_controlnet.v2",
    "sana_wm_refiner.v2",
    "wan_animate_2.v2",
    "zimage_controlnet.v2",
  ])
  assert sorted(report["forcing_surfaces"]) == expected_forcing
  derived_forcing = sorted(item["surface_id"] for item in surfaces if any([
    item["force_compute_all"],
    item["force_compute_inputs"],
    item["auxiliary_inputs"],
    item["geometry_inputs"],
    item["auxiliary_geometry_inputs"],
    item["force_compute_kv_modes"],
    item["auxiliary_kv_modes"],
  ]))
  assert sorted(report["forcing_surfaces"]) == derived_forcing


def test_declared_register_prefixes_missing_file_and_receiver_filter(tmp_path):
  """AST prefix helper tolerates unreadable/missing files and only matches the registry class."""
  assert model_adapters_pkg._declared_register_prefixes(Path("nonexistent_dir_xyz/nope.py")) == []

  other_file = tmp_path / "other_register.py"
  other_file.write_text(
    "from pkg import Other, BlockAdapterRegister\n"
    "@Other.register('WrongPrefix')\n"
    "def a():\n"
    "  pass\n"
    "@BlockAdapterRegister.register('RightPrefix')\n"
    "def b():\n"
    "  pass\n",
    encoding="utf-8",
  )
  assert model_adapters_pkg._declared_register_prefixes(other_file) == ["RightPrefix"]

  bad_syntax = tmp_path / "bad_syntax.py"
  bad_syntax.write_text("def broken(:\n", encoding="utf-8")
  assert model_adapters_pkg._declared_register_prefixes(bad_syntax) == []
