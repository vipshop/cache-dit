"""Dump throttling, exit tail flush and robustness tests for `QuantizeObserver`."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import cache_dit
import cache_dit.quantization.observers as observers
from cache_dit.quantization.observers import (
  QuantizationObserverConfig,
  QuantizeObserver,
)


class _Block(torch.nn.Module):

  def __init__(self, dim: int = 8):
    super().__init__()
    self.proj_in = torch.nn.Linear(dim, dim, bias=True)
    self.proj_out = torch.nn.Linear(dim, dim, bias=True)

  def forward(self, x):
    return self.proj_out(torch.relu(self.proj_in(x)))


@pytest.fixture
def isolated_observers(monkeypatch):
  monkeypatch.setattr(observers, "_is_quantized_linear", lambda m: isinstance(m, torch.nn.Linear))
  monkeypatch.setattr(observers, "_INSTANCES", [])
  created = []

  def make(max_steps: int = 4, json_path=None) -> QuantizeObserver:
    observer = QuantizeObserver(
      QuantizationObserverConfig(enabled=True, max_steps=max_steps, json_path=json_path))
    created.append(observer)
    return observer

  yield make
  for observer in created:
    observer.detach()


def _model_and_input():
  torch.manual_seed(0)
  model = _Block().to(torch.bfloat16)
  x = torch.randn(3, 8, dtype=torch.bfloat16)
  return model, x


def _attach(observer: QuantizeObserver, model: torch.nn.Module) -> None:
  refs = observer.capture_references(model)
  assert observer.attach(model, refs) == 2


def _wrap_dump(observer: QuantizeObserver):
  steps = []
  original_dump = observer.dump

  def spy(path=None):
    steps.append(observer._steps)
    return original_dump(path)

  observer.dump = spy
  return steps


def _read_rows(path: Path) -> list:
  with open(path, encoding="utf-8") as handle:
    return json.load(handle)


def test_runtime_dump_refreshes_every_max_steps_root_forwards(
  tmp_path,
  isolated_observers,
) -> None:
  model, x = _model_and_input()
  json_path = tmp_path / "obs.json"
  observer = isolated_observers(max_steps=4, json_path=str(json_path))
  _attach(observer, model)
  steps = _wrap_dump(observer)
  for _ in range(10):
    model(x)
  assert steps == [4, 8]
  rows = _read_rows(json_path)
  assert {row["name"] for row in rows} == {"proj_in", "proj_out"}
  assert all(row["n"] == 3 * 8 * 8 for row in rows)


def test_atexit_flushes_tail_once_and_is_idempotent(
  tmp_path,
  isolated_observers,
) -> None:
  model, x = _model_and_input()
  json_path = tmp_path / "obs.json"
  observer = isolated_observers(max_steps=4, json_path=str(json_path))
  _attach(observer, model)
  steps = _wrap_dump(observer)
  for _ in range(10):
    model(x)
  assert steps == [4, 8]
  assert all(row["n"] == 3 * 8 * 8 for row in _read_rows(json_path))

  observers._atexit_dump()
  assert steps == [4, 8, 10]
  assert observer._dumped is True
  assert observer._last_dump_step == 10
  assert all(row["n"] == 3 * 8 * 10 for row in _read_rows(json_path))

  observers._atexit_dump()
  assert steps == [4, 8, 10]
  assert all(row["n"] == 3 * 8 * 10 for row in _read_rows(json_path))


def test_atexit_skips_when_last_refresh_covers_all_steps(
  tmp_path,
  isolated_observers,
) -> None:
  model, x = _model_and_input()
  json_path = tmp_path / "obs.json"
  observer = isolated_observers(max_steps=4, json_path=str(json_path))
  _attach(observer, model)
  steps = _wrap_dump(observer)
  for _ in range(8):
    model(x)
  assert steps == [4, 8]
  observers._atexit_dump()
  assert steps == [4, 8]
  assert all(row["n"] == 3 * 8 * 8 for row in _read_rows(json_path))


@pytest.mark.parametrize("max_steps", [0, -1])
def test_non_positive_max_steps_only_dumps_at_exit(
  tmp_path,
  isolated_observers,
  max_steps: int,
) -> None:
  model, x = _model_and_input()
  json_path = tmp_path / "obs.json"
  observer = isolated_observers(max_steps=max_steps, json_path=str(json_path))
  _attach(observer, model)
  steps = _wrap_dump(observer)
  for _ in range(10):
    model(x)
  assert steps == []
  assert not json_path.exists()
  assert observer._dumped is False

  observers._atexit_dump()
  assert steps == [0]
  assert json_path.exists()
  assert all(row["n"] == 3 * 8 * 10 for row in _read_rows(json_path))
  observers._atexit_dump()
  assert steps == [0]


def test_atexit_skips_observer_without_samples(tmp_path, isolated_observers) -> None:
  model, _ = _model_and_input()
  json_path = tmp_path / "obs.json"
  observer = isolated_observers(max_steps=0, json_path=str(json_path))
  _attach(observer, model)
  steps = _wrap_dump(observer)
  assert observer.has_samples() is False
  observers._atexit_dump()
  assert steps == []
  assert not json_path.exists()


def test_dump_creates_missing_parent_directories(tmp_path, isolated_observers, monkeypatch) -> None:
  model, x = _model_and_input()
  nested = tmp_path / "nested" / "deep" / "obs.json"
  observer = isolated_observers(max_steps=4, json_path=str(nested))
  _attach(observer, model)
  steps = _wrap_dump(observer)
  for _ in range(2):
    model(x)
  written = observer.dump()
  assert written == os.path.abspath(str(nested))
  assert steps == [2]
  assert observer._dumped is True
  assert observer._last_dump_step == 2
  rows = _read_rows(nested)
  assert all(row["n"] == 3 * 8 * 2 for row in rows)
  assert not [p for p in nested.parent.iterdir() if p.name.startswith(".obs_")]
  observer.detach()

  # A bare file name with no directory component lands in the current directory.
  monkeypatch.chdir(tmp_path)
  plain = isolated_observers(max_steps=4, json_path="plain_obs.json")
  _attach(plain, model)
  model(x)
  assert plain.dump() == os.path.abspath(str(tmp_path / "plain_obs.json"))
  assert (tmp_path / "plain_obs.json").exists()
  plain.detach()

  # The exit flush also creates missing parent directories.
  nested_exit = tmp_path / "exit_nested" / "dir" / "obs.json"
  exit_observer = isolated_observers(max_steps=0, json_path=str(nested_exit))
  _attach(exit_observer, model)
  for _ in range(2):
    model(x)
  observers._atexit_dump()
  rows = _read_rows(nested_exit)
  assert all(row["n"] == 3 * 8 * 2 for row in rows)


def test_atexit_exception_is_logged_and_other_observers_still_dump(
  tmp_path,
  isolated_observers,
  monkeypatch,
) -> None:
  model_a, x = _model_and_input()
  model_b, _ = _model_and_input()
  bad_path = tmp_path / "bad.json"
  good_path = tmp_path / "good.json"
  bad = isolated_observers(max_steps=0, json_path=str(bad_path))
  good = isolated_observers(max_steps=0, json_path=str(good_path))
  _attach(bad, model_a)
  _attach(good, model_b)
  model_a(x)
  model_b(x)

  errors = []
  monkeypatch.setattr(
    observers.logger,
    "error",
    lambda message, *args, **kwargs: errors.append(message % args if args else message),
  )

  def failing_dump(path=None):
    raise RuntimeError("disk full")

  bad.dump = failing_dump
  observers._atexit_dump()
  assert len(errors) == 1
  assert "disk full" in errors[0]
  assert not bad_path.exists()
  rows = _read_rows(good_path)
  assert all(row["n"] == 3 * 8 for row in rows)


def test_error_stats_match_oracle_and_ignore_dump_throttling(
  tmp_path,
  isolated_observers,
) -> None:
  torch.manual_seed(1)
  model = _Block().to(torch.bfloat16)
  x = torch.randn(2, 8, dtype=torch.bfloat16)
  reference = isolated_observers(max_steps=0, json_path=str(tmp_path / "ref.json"))
  throttled = isolated_observers(max_steps=4, json_path=str(tmp_path / "thr.json"))
  # Two observers cannot share one model hook set; run the same model twice with fresh hooks
  # on the same weights, then restore the weights between runs.
  state = {k: v.clone() for k, v in model.state_dict().items()}
  _attach(reference, model)
  for _ in range(10):
    model(x)
  ref_stats = reference.error_stats()
  reference.detach()
  model.load_state_dict(state)
  _attach(throttled, model)
  for _ in range(10):
    model(x)
  thr_stats = throttled.error_stats()
  assert thr_stats.keys() == ref_stats.keys()
  for name in ref_stats:
    assert thr_stats[name]["sse"] == pytest.approx(ref_stats[name]["sse"], rel=1e-9, abs=1e-12)
    assert thr_stats[name]["sref"] == pytest.approx(ref_stats[name]["sref"], rel=1e-9)

  # Independent oracle: unquantized linears have zero error, sref grows with 10 forwards.
  with torch.no_grad():
    y_in = torch.nn.functional.linear(x, model.proj_in.weight, model.proj_in.bias)
    y_out = torch.nn.functional.linear(torch.relu(y_in), model.proj_out.weight, model.proj_out.bias)
  assert thr_stats["proj_in"]["sse"] == 0.0
  assert thr_stats["proj_out"]["sse"] == 0.0
  assert thr_stats["proj_in"]["sref"] == pytest.approx(10 * float(y_in.float().pow(2).sum()),
                                                       rel=1e-5)
  assert thr_stats["proj_out"]["sref"] == pytest.approx(10 * float(y_out.float().pow(2).sum()),
                                                        rel=1e-5)


def test_manual_dump_updates_cursor_and_returns_abs_path(tmp_path, isolated_observers) -> None:
  model, x = _model_and_input()
  json_path = tmp_path / "obs.json"
  observer = isolated_observers(max_steps=4, json_path=str(json_path))
  _attach(observer, model)
  for _ in range(2):
    model(x)
  steps = _wrap_dump(observer)
  assert observer.dump() == os.path.abspath(str(json_path))
  assert steps == [2]
  assert observer._last_dump_step == 2
  for _ in range(2):
    model(x)
  assert steps == [2]
  for _ in range(2):
    model(x)
  assert steps == [2, 6]
  assert all(row["n"] == 3 * 8 * 6 for row in _read_rows(json_path))

  custom_path = tmp_path / "custom" / "copy.json"
  written = observer.dump(str(custom_path))
  assert written == os.path.abspath(str(custom_path))
  assert custom_path.exists()
  assert observer._last_dump_step == 6


def test_fresh_interpreter_flushes_tail_at_exit(tmp_path) -> None:
  json_path = tmp_path / "sub_obs.json"
  script = """\
import json

import torch

import cache_dit.quantization.observers as observers
from cache_dit.quantization.observers import QuantizationObserverConfig, QuantizeObserver

observers._is_quantized_linear = lambda module: isinstance(module, torch.nn.Linear)
observers._INSTANCES = []


class Block(torch.nn.Module):

  def __init__(self):
    super().__init__()
    self.proj_in = torch.nn.Linear(8, 8, bias=True)
    self.proj_out = torch.nn.Linear(8, 8, bias=True)

  def forward(self, x):
    return self.proj_out(torch.relu(self.proj_in(x)))


torch.manual_seed(0)
model = Block().to(torch.bfloat16)
x = torch.randn(3, 8, dtype=torch.bfloat16)
observer = QuantizeObserver(
  QuantizationObserverConfig(enabled=True, max_steps=4, json_path=__JSON_PATH__))
refs = observer.capture_references(model)
assert observer.attach(model, refs) == 2

steps = []
original_dump = observer.dump


def spy(path=None):
  steps.append(observer._steps)
  return original_dump(path)


observer.dump = spy
for _ in range(10):
  model(x)
assert steps == [4, 8], steps
print("SUB_OK", steps)
"""
  src_root = Path(cache_dit.__file__).resolve().parents[1]
  repo_root = src_root.parent
  env = os.environ.copy()
  entries = [str(src_root), str(repo_root)]
  existing = env.get("PYTHONPATH")
  if existing:
    entries.append(existing)
  env["PYTHONPATH"] = os.pathsep.join(entries)
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = ""
  result = subprocess.run(
    [sys.executable, "-B", "-c",
     script.replace("__JSON_PATH__", repr(str(json_path)))],
    cwd=str(tmp_path),
    env=env,
    capture_output=True,
    text=True,
    timeout=180,
  )
  assert result.returncode == 0, (result.stdout, result.stderr)
  assert "SUB_OK [4, 8]" in result.stdout
  rows = _read_rows(json_path)
  assert {row["name"] for row in rows} == {"proj_in", "proj_out"}
  assert all(row["n"] == 3 * 8 * 10 for row in rows)
