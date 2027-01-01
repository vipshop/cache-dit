"""Structural contract for the serve CPU CI lane.

`serve-cpu-tests.yml` is the only lane that runs `tests/serve` and the CPU CLI suites the five
shared CPU lanes do not collect. These checks keep the lane fail-closed (CPU-only torch, pytest >=
9.1, install/verify outcome guards, loop steps that propagate failures, offline env) and keep its
extra files disjoint from the shared lanes. They deliberately pin structure only: no test counts
and no per-branch features, so serve test additions can land without touching this contract. The
eight extra file targets the lane collects are frozen below so the workflow cannot silently drop
one while the derived set still matches itself.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
SERVE_LANE_FILE = "serve-cpu-tests.yml"
SHARED_CPU_LANES = (
  "cpu-tests.yml",
  "cache-stability-tests.yml",
  "cache-v2-tests.yml",
  "model-cache-cpu-tests.yml",
  "distributed-cpu-tests.yml",
)
PREEXISTING_WORKFLOWS = (
  "build-wheel.yml",
  "cache-stability-tests.yml",
  "cache-v2-tests.yml",
  "check-mkdocs.yml",
  "cpu-tests.yml",
  "distributed-cpu-tests.yml",
  "gpu-ci.yml",
  "issue-task-bot.yml",
  "issue.yml",
  "model-cache-cpu-tests.yml",
  "pr-review-bot.yml",
  "pre-commit.yml",
)
FROZEN_EXTRA_FILES = (
  "api/test_adaln_plan.py",
  "api/test_attn_params.py",
  "api/test_cuda_alike.py",
  "api/test_env.py",
  "api/test_model_path_cli.py",
  "api/test_package_metadata.py",
  "api/test_parallel_launcher.py",
  "api/test_set_attn_backend.py",
)
TEST_PATH_RE = re.compile(r"(?:api|metrics|parallelism|serve)/[A-Za-z0-9_./-]+\.py")
PYTEST_INVOCATION_RE = re.compile(r"(?m)^\s*pytest(?:\s|$)")
PYTEST_SERVE_DIR_RE = re.compile(r"(?m)^\s*pytest\s+serve\b")


def _load_workflow(name: str) -> dict:
  return yaml.safe_load((WORKFLOW_DIR / name).read_text(encoding="utf-8"))


def _serve_lane_job() -> dict:
  jobs = _load_workflow(SERVE_LANE_FILE)["jobs"]
  assert len(jobs) == 1, f"expected a single serve lane job, got {list(jobs)}"
  return next(iter(jobs.values()))


def _is_pytest_step(step: dict) -> bool:
  return bool(PYTEST_INVOCATION_RE.search(step.get("run", "")))


def _pytest_steps() -> list[dict]:
  return [step for step in _serve_lane_job()["steps"] if _is_pytest_step(step)]


def _serve_lane_extra_files() -> set[str]:
  files: set[str] = set()
  for step in _pytest_steps():
    blob = step.get("run", "") + "\n" + step.get("env", {}).get("TEST_FILES", "")
    files |= set(TEST_PATH_RE.findall(blob))
  return files


def _shared_lane_files() -> set[str]:
  files: set[str] = set()
  for name in SHARED_CPU_LANES:
    files |= set(TEST_PATH_RE.findall((WORKFLOW_DIR / name).read_text(encoding="utf-8")))
  return files


def test_shared_cpu_workflows_are_preserved() -> None:
  missing = [name for name in PREEXISTING_WORKFLOWS if not (WORKFLOW_DIR / name).is_file()]
  assert not missing, f"missing shared workflow files: {missing}"


def test_serve_lane_triggers_and_permissions() -> None:
  workflow = _load_workflow(SERVE_LANE_FILE)
  trigger = workflow.get("on", workflow.get(True))
  assert trigger, "serve lane must declare workflow triggers"
  assert {"push", "pull_request", "workflow_dispatch"} <= set(trigger)
  for event in ("push", "pull_request"):
    assert trigger[event]["branches"] == ["main"]
    assert set(trigger[event]["paths-ignore"]) == {
      "docs/**",
      ".assets/**",
      "**.md",
      ".gitignore",
      ".gitattributes",
      "LICENSE",
    }
  assert workflow["concurrency"] == {
    "group": "${{ github.workflow }}-${{ github.ref }}",
    "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
  }
  assert workflow["permissions"] == {"contents": "read"}


def test_serve_lane_job_is_fail_closed() -> None:
  job = _serve_lane_job()
  assert job["runs-on"] == "ubuntu-latest"
  assert 5 <= job["timeout-minutes"] <= 20
  assert job["env"] == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}

  steps = job["steps"]
  ids = {step["id"]: index for index, step in enumerate(steps) if "id" in step}
  assert {"install_deps", "verify"} <= set(ids), f"missing guarded steps: {sorted(ids)}"
  install_idx, verify_idx = ids["install_deps"], ids["verify"]
  assert install_idx < verify_idx

  install = steps[install_idx]
  assert "uses" not in install and "run" in install
  install_run = install["run"]
  assert "--index-url https://download.pytorch.org/whl/cpu" in install_run
  assert '"pytest>=9.1"' in install_run
  assert '-e ".[serving]" --no-build-isolation' in install_run
  assert "openai" in install_run and "ffmpeg" in install_run

  verify = steps[verify_idx]
  assert "run" in verify and "uses" not in verify
  assert "torch.version.cuda is None" in verify["run"]
  assert "import cache_dit" in verify["run"]

  checkout = next(step for step in steps if step.get("uses") == "actions/checkout@v4")
  assert checkout["with"]["fetch-depth"] == 0
  setup = next(step for step in steps if step.get("uses") == "actions/setup-python@v5")
  assert setup["with"]["python-version"] == "3.12"
  assert setup["with"]["cache"] == "pip"

  test_indices = [i for i, step in enumerate(steps) if _is_pytest_step(step)]
  assert test_indices, "serve lane must run at least one pytest step"
  for index in test_indices:
    assert index > verify_idx, f"test step {index} must run after verify"
    condition = steps[index].get("if", "")
    assert "always()" not in condition, f"test step {index} overrides prior failure"
    assert "!cancelled()" in condition, f"test step {index} must guard on !cancelled()"
    assert "steps.install_deps.outcome" in condition, f"test step {index} ignores install_deps"
    assert "steps.verify.outcome" in condition, f"test step {index} ignores verify"

  loop_steps = [step for step in _pytest_steps() if "TEST_FILES" in step.get("env", {})]
  assert loop_steps, "serve lane must run its extra files through the per-file loop"
  for step in loop_steps:
    run = step["run"]
    assert "for test_file in $TEST_FILES; do" in run
    assert "status=0" in run and "|| status=$?" in run, "loop must capture pytest failures"
    assert 'if [ "$status" -ne 0 ]; then' in run
    assert "failed_files" in run and 'if [ -n "$failed_files" ]; then' in run
    assert "exit 1" in run, "loop step must exit non-zero when a file fails"


def test_serving_extra_declares_httpx_transport() -> None:
  project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
  serving = project["optional-dependencies"]["serving"]
  assert any(re.match(r"httpx(\b|[<>=!~])", requirement) for requirement in serving), serving
  assert not any(requirement.lower().startswith("httpx") for requirement in project["dependencies"])


def test_serve_lane_runs_serve_directory_and_keeps_extra_files_outside_shared_lanes() -> None:
  targets = _serve_lane_extra_files()
  assert targets, "serve lane should list CPU test files besides the serve directory"
  assert set(FROZEN_EXTRA_FILES) <= targets, (
    f"serve lane dropped frozen test files: {sorted(set(FROZEN_EXTRA_FILES) - targets)}")
  # Negative control: removing one frozen file from the derived set must break the subset check.
  dropped = set(FROZEN_EXTRA_FILES) - {FROZEN_EXTRA_FILES[0]}
  assert not set(FROZEN_EXTRA_FILES) <= dropped
  shared = _shared_lane_files()
  assert shared, "shared CPU lanes must still list their collected files"
  for rel_path in sorted(targets):
    assert (REPO_ROOT / "tests" / rel_path).is_file(), f"missing test file: {rel_path}"
    assert rel_path not in shared, f"{rel_path} is already collected by a shared CPU lane"
  serve_steps = [
    step for step in _pytest_steps() if PYTEST_SERVE_DIR_RE.search(step.get("run", ""))
  ]
  assert serve_steps, "serve lane must run the tests/serve directory in its own pytest step"
  assert (REPO_ROOT / "tests" / "serve").is_dir()
