import copy
import re
from pathlib import Path

import pytest
import torch
import yaml

import cache_dit
from cache_dit import BlockAdapter, ForwardPattern
from cache_dit.caching.cache_contexts import ContextManager
from cache_dit.caching.load_configs import load_cache_config
from utils import RandPipeline

CONFIG = [pytest.param(str(Path(__file__).resolve().parent / "config.yaml"), id="api/config.yaml")]


class _ScaleBlock(torch.nn.Module):
  """Deterministic block: identical inputs on every step cache from step 1 on."""

  def forward(self, hidden_states, encoder_hidden_states, *args, **kwargs):
    return hidden_states * 0.7, encoder_hidden_states * 0.7


def _enable_from(configs) -> tuple:
  """Enable the cache from loaded configs on a tiny deterministic pipeline (sglang's entry)."""

  pipeline_cls = type("LoadedConfigPipeline", (RandPipeline, ), {})
  pipe = pipeline_cls(pattern=ForwardPattern.Pattern_0)
  pipe.transformer.transformer_blocks = torch.nn.ModuleList(_ScaleBlock() for _ in range(4))
  adapter = BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_0,
  )
  cache_dit.enable_cache(adapter, **configs)
  with torch.no_grad():
    pipe(
      hidden_states=torch.ones(1, 4, 8),
      encoder_hidden_states=torch.ones(1, 4, 8),
      num_inference_steps=8,
    )
  cached_steps = list(pipe.transformer._cached_steps)
  tag = cache_dit.strify(pipe.transformer)
  cache_dit.disable_cache(adapter)
  return cached_steps, tag


@pytest.mark.parametrize("config", CONFIG)
def test_load_configs(config):
  configs = cache_dit.load_configs(config)
  assert "cache_config" in configs
  assert "calibrator_config" in configs
  assert configs["parallelism_config"].local_weight_shards is True
  assert "attention_backend" in configs
  assert "quantize_config" in configs
  print("Loaded configs:", configs, flush=True)


def test_load_seacache_yaml_keeps_dbcache():
  """The SeaCache YAML selects the optional DBCache probe with global geometry."""

  path = Path(__file__).resolve().parents[2] / "examples" / "configs" / "cache_seacache.yaml"
  configs = cache_dit.load_configs(str(path))
  config = configs["cache_config"]
  assert config.cache_type is cache_dit.CacheType.DBCache
  assert config.enable_seacache is True
  assert config.seacache_mode == "flow"
  assert config.seacache_feature_shape == [64, 64]
  assert config.seacache_power_exp == 2.0


def test_load_softcache_yaml():
  """The SoftCache YAML enables SoftCache on DBCache + SeaCache with Residual Motion."""

  path = Path(__file__).resolve().parents[2] / "examples" / "configs" / "cache_softcache.yaml"
  configs = cache_dit.load_configs(str(path))
  config = configs["cache_config"]
  assert config.cache_type is cache_dit.CacheType.DBCache
  assert config.enable_seacache is True and config.seacache_mode == "flow"
  assert config.enable_softcache is True
  assert config.softcache_tau == 0.5 and config.softcache_jf_max == 8.0
  assert config.max_continuous_cached_steps == -1
  calibrator = configs["calibrator_config"]
  assert calibrator is not None and calibrator.enable_calibrator is True
  assert isinstance(calibrator, cache_dit.ResidualMotionCalibratorConfig)
  assert calibrator.residual_motion_beta == 1.0


def test_seacache_fields_survive_refresh_reset():
  """The refresh/reset loader retains explicit SeaCache fields without a new config branch."""

  config, _ = load_cache_config(
    {
      "cache_config": {
        "enable_seacache": True,
        "seacache_mode": "vp",
        "seacache_feature_shape": [2, 8, 8],
        "seacache_power_exp": 3.0,
        "seacache_ab_schedule": [[0.8, 0.2], [0.7, 0.3]],
      },
    },
    reset=True,
  )
  assert config.enable_seacache is True
  assert config.seacache_mode == "vp"
  assert config.seacache_feature_shape == [2, 8, 8]
  assert config.seacache_power_exp == 3.0
  assert config.seacache_ab_schedule == [[0.8, 0.2], [0.7, 0.3]]


@pytest.mark.parametrize(
  "cache_kwargs",
  [
    pytest.param({
      "cache_type": "DBCache",
      "Fn_compute_blocks": 1
    }, id="flat"),
    pytest.param({"cache_config": {
      "cache_type": "DBCache",
      "Fn_compute_blocks": 1
    }}, id="nested"),
    # A caller that already holds the enum, e.g. one that reloads a parsed configuration.
    pytest.param({"cache_type": cache_dit.CacheType.DBCache}, id="enum"),
    pytest.param(
      {
        "cache_config": {
          "cache_type": "DBCache",
          "enable_seacache": True,
          "seacache_ab_schedule": [[0.9, 0.1], [0.8, 0.2]],
        }
      },
      id="seacache",
    ),
  ],
)
def test_cache_type_from_a_config_source_is_normalized_to_the_enum(cache_kwargs):
  """A config file carries `cache_type` as text; the runtime compares against the enum."""

  config = load_cache_config(cache_kwargs)[0]
  assert config.cache_type is cache_dit.CacheType.DBCache
  assert isinstance(ContextManager(config.cache_type), ContextManager._supported_managers)


@pytest.mark.parametrize("alias", ["dbcache", "DB_CACHE"])
def test_cache_type_aliases_are_normalized(alias):
  config = load_cache_config({"cache_type": alias})[0]
  assert config.cache_type is cache_dit.CacheType.DBCache


def test_loaded_yaml_config_enables_the_cache(tmp_path):
  """`load_configs` feeds `enable_cache` directly (the sglang entry point)."""

  yaml_path = tmp_path / "cache.yaml"
  yaml_path.write_text("cache_config:\n"
                       "  cache_type: DBCache\n"
                       "  Fn_compute_blocks: 1\n"
                       "  Bn_compute_blocks: 0\n"
                       "  max_warmup_steps: 1\n"
                       "  residual_diff_threshold: 0.05\n")

  configs = cache_dit.load_configs(str(yaml_path))
  cached_steps, tag = _enable_from(configs)

  assert cached_steps == [1, 2, 3, 4, 5, 6, 7]
  # The summary tag compares `cache_type` against the enum: a plain string drops the cache part.
  assert tag.startswith("DBCache_")


def test_loaded_dict_config_enables_the_cache():
  configs = cache_dit.load_configs({
    "cache_config": {
      "cache_type": "DBCache",
      "Fn_compute_blocks": 1,
      "Bn_compute_blocks": 0,
      "max_warmup_steps": 1,
      "residual_diff_threshold": 0.05,
    }
  })
  cached_steps, tag = _enable_from(configs)
  assert cached_steps == [1, 2, 3, 4, 5, 6, 7]
  assert tag.startswith("DBCache_")


@pytest.mark.parametrize("cache_type", ["NONE", "typo"])
def test_unsupported_cache_type_is_rejected_with_the_raw_value(cache_type):
  # `pytest.raises` searches the message, so the loader's own prefix does not matter.
  with pytest.raises(ValueError, match=f"Unsupported cache_type: '{cache_type}'"):
    load_cache_config({"cache_type": cache_type})


def test_loaded_mask_policy_string_expands_short_alias():
  """A string `steps_computation_mask` may use the same short policy aliases as the CLI."""

  short = load_cache_config(
    {"cache_config": {
      "num_inference_steps": 12,
      "steps_computation_mask": "f",
    }})[0]
  long = load_cache_config(
    {"cache_config": {
      "num_inference_steps": 12,
      "steps_computation_mask": "fast",
    }})[0]
  assert short.steps_computation_mask == long.steps_computation_mask
  assert len(short.steps_computation_mask) == 12
  assert set(short.steps_computation_mask) == {0, 1}
  with pytest.raises(ValueError, match="mask_policy bogus is not valid"):
    load_cache_config(
      {"cache_config": {
        "num_inference_steps": 12,
        "steps_computation_mask": "bogus",
      }})


CPU_TEST_WORKFLOW_SPECS = {
  "cache-stability-tests.yml": ("Cache_Stability_CPU_Tests", {
    "einops": "true",
    "accelerate": "true"
  }, True),
  "cache-v2-tests.yml": ("Cache_V2_CPU_Tests", {
    "einops": "false",
    "accelerate": "true"
  }, True),
  "model-cache-cpu-tests.yml": ("Model_Cache_CPU_Tests", {
    "einops": "false",
    "accelerate": "false"
  }, True),
  "distributed-cpu-tests.yml": ("Distributed_CPU_Tests", {
    "einops": "true",
    "accelerate": "false"
  }, True),
  "cpu-tests.yml": ("Basic_CPU_Tests", {
    "einops": "false",
    "accelerate": "false"
  }, False),
}


def _stability_job_from_repo() -> dict:
  job_id, _, _ = CPU_TEST_WORKFLOW_SPECS["cache-stability-tests.yml"]
  return _job_from_repo("cache-stability-tests.yml", job_id)


def _job_from_repo(workflow_name: str, job_id: str) -> dict:
  """Load a job mapping from a repository workflow file.

  :param workflow_name: File name under `.github/workflows/`.
  :param job_id: Job key inside `jobs`.
  :returns: Parsed job mapping.
  """
  repo_root = Path(__file__).resolve().parents[2]
  workflow = yaml.safe_load(
    (repo_root / ".github/workflows" / workflow_name).read_text(encoding="utf-8"))
  return workflow["jobs"][job_id]


def _assert_cpu_install_wiring(steps: list,
                               expected_with: dict,
                               outcome_guarded: bool = True) -> None:
  """Assert shared install action wiring, ordering and guards on CPU test steps.

  :param steps: Workflow job `steps` list parsed from YAML.
  :param expected_with: Expected `with` inputs passed to the composite action.
  :param outcome_guarded: Whether test steps must gate on install and verify outcomes.
  """
  install_indices = [i for i, step in enumerate(steps) if step.get("id") == "install_deps"]
  assert len(install_indices) == 1, f"Expected exactly one install_deps step, got {install_indices}"
  install_idx = install_indices[0]

  install_step = steps[install_idx]
  assert install_step.get("name") == "Install dependencies"
  assert install_step.get("uses") == "./.github/actions/install-cpu-deps"
  assert "run" not in install_step
  assert install_step.get("with") == expected_with

  test_indices = [i for i, step in enumerate(steps) if "pytest" in step.get("run", "")]
  assert test_indices, "Expected at least one pytest test step"
  for idx in test_indices:
    condition = steps[idx].get("if", "")
    assert "always()" not in condition, f"Test step {idx} overrides prior failure with always()"
    assert install_idx < idx, f"Test step {idx} must run after install_deps"

  if not outcome_guarded:
    return

  verify_indices = [i for i, step in enumerate(steps) if step.get("id") == "verify"]
  assert len(verify_indices) == 1, f"Expected exactly one verify step, got {verify_indices}"
  verify_idx = verify_indices[0]
  verify_step = steps[verify_idx]
  assert "run" in verify_step and "uses" not in verify_step
  assert install_idx < verify_idx, "Verify step must run after install_deps"

  for idx in test_indices:
    condition = steps[idx].get("if", "")
    assert "!cancelled()" in condition, f"Test step {idx} must guard on !cancelled()"
    assert "steps.install_deps.outcome" in condition, f"Test step {idx} ignores install_deps outcome"
    assert "steps.verify.outcome" in condition, f"Test step {idx} ignores verify outcome"
    assert verify_idx < idx, f"Test step {idx} must run after verify"


def test_cache_stability_workflow_shards_partition_all_files():
  """The three cache-stability matrix shards partition the 54 header files exactly once."""
  repo_root = Path(__file__).resolve().parents[2]
  workflow_path = repo_root / ".github/workflows/cache-stability-tests.yml"
  job = _stability_job_from_repo()
  assert job[
    "name"] == "Cache_Stability_CPU_Tests (${{ matrix.python-version }}, shard ${{ matrix.shard }})"

  include = job["strategy"]["matrix"]["include"]
  assert [item["shard"] for item in include] == [1, 2, 3]
  assert all(item["python-version"] == "3.12" for item in include)

  all_files = []
  for item in include:
    shard_files = item["files"].split()
    assert shard_files == sorted(shard_files)
    all_files.extend(shard_files)

  assert len(all_files) == 54, f"Expected 54 files across 3 shards, got {len(all_files)}"
  assert len(set(all_files)) == len(all_files), "Duplicate test file across stability shards"
  for rel_path in all_files:
    assert rel_path.startswith("api/") and rel_path.endswith(".py"), rel_path
    assert (repo_root / "tests" / rel_path).is_file(), f"Missing test file: {rel_path}"

  lines = workflow_path.read_text(encoding="utf-8").splitlines()
  start = next(i for i, line in enumerate(lines) if line.startswith("# CPU-only coverage"))
  end = next(i for i, line in enumerate(lines) if "keep the list above" in line)
  header = "\n".join(line.lstrip("# ") for line in lines[start:end])
  header_stems = set(re.findall(r"test_[a-z0-9_]+", header))
  assert len(header_stems) == 54
  assert header_stems == {Path(rel_path).stem for rel_path in all_files}


@pytest.mark.parametrize("spec_item",
                         list(CPU_TEST_WORKFLOW_SPECS.items()),
                         ids=lambda item: item[0])
def test_cpu_test_workflows_share_install_cpu_deps(spec_item):
  """All five CPU test workflows reuse install-cpu-deps with lane-specific switches.

  :param spec_item:`(workflow_name, (job_id, expected_with, outcome_guarded))` tuple.
  """
  workflow_name, (job_id, expected_with, outcome_guarded) = spec_item
  steps = _job_from_repo(workflow_name, job_id)["steps"]
  _assert_cpu_install_wiring(steps, expected_with, outcome_guarded)


def test_cpu_test_workflow_install_wiring_checker_rejects_broken_steps():
  """Negative control: each silent-green miswiring is rejected by the wiring checker."""
  _, expected_with, outcome_guarded = CPU_TEST_WORKFLOW_SPECS["cache-stability-tests.yml"]
  steps = _stability_job_from_repo()["steps"]

  drop_id = copy.deepcopy(steps)
  next(s for s in drop_id if s.get("id") == "install_deps").pop("id")

  run_instead_of_uses = copy.deepcopy(steps)
  broken_install = next(s for s in run_instead_of_uses if s.get("id") == "install_deps")
  broken_install.pop("uses")
  broken_install["run"] = "echo install"

  drop_install_guard = copy.deepcopy(steps)
  next(s for s in drop_install_guard if "pytest" in s.get("run", ""))["if"] = "${{ !cancelled() }}"

  verify_after_tests = copy.deepcopy(steps)
  verify_step = next(s for s in verify_after_tests if s.get("id") == "verify")
  verify_after_tests.remove(verify_step)
  verify_after_tests.append(verify_step)

  wrong_inputs = copy.deepcopy(steps)
  next(s for s in wrong_inputs if s.get("id") == "install_deps")["with"]["accelerate"] = "false"

  for broken in (drop_id, run_instead_of_uses, drop_install_guard, verify_after_tests,
                 wrong_inputs):
    with pytest.raises(AssertionError):
      _assert_cpu_install_wiring(broken, expected_with, outcome_guarded)


def test_install_cpu_deps_composite_action_contract():
  """Composite action reuses site-packages safely and never masks install failures."""
  repo_root = Path(__file__).resolve().parents[2]
  action_path = repo_root / ".github/actions/install-cpu-deps/action.yml"
  action = yaml.safe_load(action_path.read_text(encoding="utf-8"))

  assert action["runs"]["using"] == "composite"
  assert action["inputs"]["einops"]["default"] == "false"
  assert action["inputs"]["accelerate"]["default"] == "false"

  inner = action["runs"]["steps"]
  for step in inner:
    if "run" in step:
      assert step.get("shell") == "bash", f"run step missing shell: {step.get('name')}"
      assert "${{" not in step[
        "run"], f"Expression must be passed via env, not run: {step.get('name')}"

  meta_idx = next(i for i, s in enumerate(inner) if s.get("id") == "meta")
  restore_idx = next(i for i, s in enumerate(inner)
                     if str(s.get("uses", "")).startswith("actions/cache/restore@"))
  verify_restored_idx = next(i for i, s in enumerate(inner) if s.get("id") == "verify_restored")
  exact_idx = next(i for i, s in enumerate(inner)
                   if str(s.get("name", "")).startswith("Refresh pytest"))
  full_idx = next(i for i, s in enumerate(inner) if s.get("id") == "full_install")
  verify_pytest_idx = next(i for i, s in enumerate(inner) if s.get("id") == "verify_pytest")
  save_idx = next(i for i, s in enumerate(inner)
                  if str(s.get("uses", "")).startswith("actions/cache/save@"))
  einops_idx = next(i for i, s in enumerate(inner) if "inputs.einops == 'true'" in s.get("if", ""))
  accel_idx = next(i for i, s in enumerate(inner)
                   if "inputs.accelerate == 'true'" in s.get("if", ""))

  assert meta_idx < restore_idx < verify_restored_idx < exact_idx < full_idx < verify_pytest_idx < save_idx
  assert einops_idx > save_idx and accel_idx > save_idx

  restore = inner[restore_idx]
  assert restore.get("continue-on-error") is True
  assert restore["with"]["path"] == "${{ steps.meta.outputs.site-packages }}"
  assert restore["with"]["key"] and restore["with"]["restore-keys"].strip()

  verify_restored = inner[verify_restored_idx]
  assert verify_restored.get("continue-on-error") is True
  assert "torch.version.cuda is None" in verify_restored["run"]
  assert "cache_dit" in verify_restored["run"]

  exact = inner[exact_idx]
  assert not exact.get("continue-on-error", False)
  assert "steps.restore_site_packages.outcome == 'success'" in exact["if"]
  assert "steps.restore_site_packages.outputs.cache-hit == 'true'" in exact["if"]
  assert "steps.verify_restored.outcome == 'success'" in exact["if"]
  assert 'pytest>=9.1' in exact["run"] and "--no-deps -e ." in exact["run"]
  assert '--force-reinstall --no-deps "pytest>=9.1"' in exact["run"]

  full = inner[full_idx]
  assert not full.get("continue-on-error", False)
  assert "steps.restore_site_packages.outcome != 'success'" in full["if"]
  assert "steps.restore_site_packages.outputs.cache-hit != 'true'" in full["if"]
  assert "steps.verify_restored.outcome != 'success'" in full["if"]
  assert "-U torch torchvision --index-url https://download.pytorch.org/whl/cpu" in full["run"]
  assert '-U --force-reinstall "pytest>=9.1"' in full["run"]
  assert "pip install -e . --no-build-isolation" in full["run"]

  verify_pytest = inner[verify_pytest_idx]
  assert verify_pytest["shell"] == "bash"
  assert 'test -x "$SCRIPTS/pytest"' in verify_pytest["run"]
  assert 'sysconfig.get_paths()["scripts"]' in verify_pytest["run"]
  assert "pytest --version" in verify_pytest["run"]

  save = inner[save_idx]
  assert "success()" in save["if"] and "github.event_name != 'pull_request'" in save["if"]
  assert "steps.full_install.outcome == 'success'" in save["if"]
  assert "steps.verify_pytest.outcome == 'success'" in save["if"]
  assert save["with"]["path"] == restore["with"]["path"]
  assert save["with"]["key"] == restore["with"]["key"]

  assert "einops>=0.8.1" in inner[einops_idx]["run"]
  assert "accelerate>=1.0" in inner[accel_idx]["run"]
  for base_run in (exact["run"], full["run"]):
    assert "einops" not in base_run and "accelerate" not in base_run
  for non_optional in (exact, verify_pytest, inner[einops_idx], inner[accel_idx]):
    assert not non_optional.get("continue-on-error", False)
  assert not verify_pytest.get("if")


import types  # noqa: E402 - appended ring LSE gate tests

_RING_LSE_UNSUPPORTED_BACKENDS = (
  "sol_attn",
  "sage3",
  "_sdpa_cudnn",
  "ffpa",
  "ffpa_fp8",
  "ffpa_fp4",
  "ffpa_fp8_per_block",
  "flash_varlen",
  "flashinfer",
  "_native_npu",
  "_npu_fia",
  "_mindiesd_laser",
)


class _RingProbeAttention(torch.nn.Module):

  def __init__(self, backend=None, *, with_processor=True):
    super().__init__()
    if with_processor:
      self.processor = types.SimpleNamespace()
      if backend is not None:
        self.processor._attention_backend = backend
    elif backend is not None:
      self._attention_backend = backend


class _RingProbeModel(torch.nn.Module):

  def __init__(self, backend=None, *, with_processor=True):
    super().__init__()
    self.attn = _RingProbeAttention(backend, with_processor=with_processor)


class _NonCpComponent(torch.nn.Module):
  """A VAE/text-encoder-like child that is not part of the CP attention module set."""

  def __init__(self, backend):
    super().__init__()
    self.processor = types.SimpleNamespace(_attention_backend=backend)
    self._attention_backend = backend


class _DiTWithNonCpSibling(torch.nn.Module):

  def __init__(self, dit_backend, sibling_backend):
    super().__init__()
    self.transformer = _RingProbeModel(dit_backend)
    self.vae = _NonCpComponent(sibling_backend)
    self.text_encoder = _NonCpComponent(sibling_backend)


def test_ring_return_lse_gate_rejects_backends_without_lse():
  """Backends that reject return_lse=True are rejected for Ring at validation time."""
  from cache_dit.attention import _maybe_register_custom_attn_backends
  from cache_dit.attention.backends.register import _AttnBackend, _AttnBackendRegistry
  from cache_dit.distributed.context_parallel.diffusers_bridge import (
    validate_context_parallel_return_lse)

  _maybe_register_custom_attn_backends()
  for backend in _RING_LSE_UNSUPPORTED_BACKENDS:
    assert _AttnBackendRegistry.supports_return_lse(backend) is False, backend
    for ring_degree in (2, 4):
      with pytest.raises(ValueError) as exc_info:
        validate_context_parallel_return_lse(backend, ring_degree)
      message = str(exc_info.value)
      assert "return_lse" in message and "Ring" in message, message
      assert f"ring_degree={ring_degree}" in message and backend in message, message
      assert "ulysses" in message and "native" in message, message
  for enum_value in (
      _AttnBackend.SOL_ATTN,
      _AttnBackend.SAGE3,
      _AttnBackend._SDPA_CUDNN,
      _AttnBackend.FFPA,
      _AttnBackend.FFPA_FP8,
      _AttnBackend.FFPA_FP4,
      _AttnBackend.FFPA_FP8_PER_BLOCK,
      _AttnBackend.FLASH_VARLEN,
      _AttnBackend.FLASHINFER,
      _AttnBackend._NATIVE_NPU,
      _AttnBackend._NPU_FIA,
      _AttnBackend._MINDIESD_LASER,
  ):
    assert _AttnBackendRegistry.supports_return_lse(enum_value) is False, enum_value
    with pytest.raises(ValueError, match="return_lse"):
      validate_context_parallel_return_lse(enum_value, 2)


def test_ring_return_lse_gate_allows_ulysses_and_unknown_backends():
  """Pure Ulysses and LSE-capable or unknown backends are never rejected by the gate."""
  from cache_dit.attention import _maybe_register_custom_attn_backends
  from cache_dit.attention.backends.register import _AttnBackendRegistry
  from cache_dit.distributed.context_parallel.diffusers_bridge import (
    validate_context_parallel_return_lse)

  _maybe_register_custom_attn_backends()
  for backend in _RING_LSE_UNSUPPORTED_BACKENDS:
    for ring_degree in (None, 1):
      assert _AttnBackendRegistry.supports_return_lse(backend) is False
      validate_context_parallel_return_lse(backend, ring_degree)
  validate_context_parallel_return_lse(None, 2)
  for backend in ("native", "flash", "sage", "vendor_custom_backend", "", "diffusers_proxy_x"):
    assert _AttnBackendRegistry.supports_return_lse(backend) is True, backend
    validate_context_parallel_return_lse(backend, 2)


def test_ring_return_lse_gate_runs_inside_context_parallel_backend_validation():
  """The existing CP backend validation entry point enforces the Ring LSE gate."""
  from cache_dit.attention import _maybe_register_custom_attn_backends
  from cache_dit.distributed.context_parallel.config import _ContextParallelConfig
  from cache_dit.distributed.context_parallel.diffusers_bridge import (
    validate_context_parallel_attention_backend)

  _maybe_register_custom_attn_backends()
  classes = (_RingProbeAttention, )
  ring = _ContextParallelConfig(ring_degree=2, ulysses_degree=1)
  ulysses = _ContextParallelConfig(ring_degree=1, ulysses_degree=2)

  for backend in ("sol_attn", "sage3", "_sdpa_cudnn", "ffpa", "flashinfer"):
    with pytest.raises(ValueError, match="return_lse"):
      validate_context_parallel_attention_backend(_RingProbeModel(backend),
                                                  ring,
                                                  attn_classes_extra=classes)
  for backend in ("sol_attn", "sage3", "_sdpa_cudnn", "ffpa", "flashinfer"):
    validate_context_parallel_attention_backend(_RingProbeModel(backend),
                                                ulysses,
                                                attn_classes_extra=classes)
  for backend in ("native", None):
    validate_context_parallel_attention_backend(_RingProbeModel(backend),
                                                ring,
                                                attn_classes_extra=classes)
  processorless = _RingProbeModel(None)
  processorless.attn.processor = None
  validate_context_parallel_attention_backend(processorless, ring, attn_classes_extra=classes)

  # Self-hosted models with only a module-level `_attention_backend` are still gated.
  for backend in ("_sdpa_cudnn", "ffpa", "flashinfer"):
    with pytest.raises(ValueError, match="return_lse"):
      validate_context_parallel_attention_backend(_RingProbeModel(backend, with_processor=False),
                                                  ring,
                                                  attn_classes_extra=classes)

  # Non-CP components (VAE / text encoder) carrying another backend never gate the DiT Ring arm.
  composite = _DiTWithNonCpSibling("native", "_sdpa_cudnn")
  validate_context_parallel_attention_backend(composite, ring, attn_classes_extra=classes)
  composite = _DiTWithNonCpSibling("_sdpa_cudnn", "native")
  with pytest.raises(ValueError, match="return_lse"):
    validate_context_parallel_attention_backend(composite, ring, attn_classes_extra=classes)


def test_ring_return_lse_gate_fails_fast_on_parallelism_config(monkeypatch):
  """Explicit attention_backend on a Ring ParallelismConfig is rejected before CP install."""
  from cache_dit import ParallelismConfig
  from cache_dit.distributed.transformers import dispatch as transformer_dispatch

  calls = []

  def _record_enable(transformer, *, config, cp_plan):
    calls.append((config, cp_plan))

  monkeypatch.setattr(transformer_dispatch, "_enable_context_parallelism", _record_enable)
  monkeypatch.setattr(transformer_dispatch, "_maybe_patch_parallel_config", lambda t, **kw: t)

  transformer = torch.nn.Linear(4, 4)
  cp_plan = {"": {}}
  with pytest.raises(ValueError) as exc_info:
    transformer_dispatch._parallelize_transformer_context(
      transformer,
      ParallelismConfig(ring_size=2, attention_backend="sol_attn", cp_plan=cp_plan),
    )
  message = str(exc_info.value)
  assert "return_lse" in message and "Ring" in message and "sol_attn" in message, message
  assert calls == []

  for config in (
      ParallelismConfig(ring_size=2, attention_backend="native", cp_plan=cp_plan),
      ParallelismConfig(ulysses_size=2, attention_backend="sol_attn", cp_plan=cp_plan),
      ParallelismConfig(ring_size=2, attention_backend="vendor_custom_backend", cp_plan=cp_plan),
  ):
    transformer_dispatch._parallelize_transformer_context(transformer, config)
  assert len(calls) == 3


def test_ring_lse_gate_keeps_supports_context_parallel_contract():
  """The gate leaves supports_context_parallel and existing CP-capable backends untouched."""
  from cache_dit.attention import _maybe_register_custom_attn_backends
  from cache_dit.attention.backends.register import _AttnBackend, _AttnBackendRegistry

  _maybe_register_custom_attn_backends()
  for backend in ("sol_attn", "sage3", "_sdpa_cudnn", "ffpa", "ffpa_fp8", "ffpa_fp4",
                  "ffpa_fp8_per_block", "flashinfer", "native", "sage"):
    assert _AttnBackendRegistry.is_context_parallel_available(backend) is True, backend
  for backend in ("native", "sage"):
    assert _AttnBackendRegistry.supports_return_lse(backend) is True, backend
  assert {
    "sol_attn", "sage3", "_sdpa_cudnn", "ffpa", "ffpa_fp8", "ffpa_fp4", "ffpa_fp8_per_block",
    "flashinfer", "_native_npu", "_npu_fia"
  }.issubset(_AttnBackendRegistry._no_return_lse)
  for backend in _RING_LSE_UNSUPPORTED_BACKENDS:
    assert _AttnBackend(backend).value == backend


def _q19_allow_quantize_backend(monkeypatch):
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


def test_q19_quantize_config_rejects_unknown_keys(monkeypatch):
  """Unknown quantize_config keys fail closed instead of being silently ignored."""
  from cache_dit.caching.load_configs import load_quantize_config

  _q19_allow_quantize_backend(monkeypatch)
  cases = [
    ({
      "quant_typo_unknown_key": 123
    }, "quant_typo_unknown_key"),
    ({
      "precision_plans": {
        "attn.to_q": "float8_per_row"
      }
    }, "precision_plans"),
    ({
      "exclude_layer": ["embed"]
    }, "exclude_layer"),
    ({
      "_auto_precision_has_nvfp4": True
    }, "_auto_precision_has_nvfp4"),
    ({
      1: "value"
    }, "[1]"),
  ]
  for extra, needle in cases:
    with pytest.raises(ValueError) as exc_info:
      load_quantize_config({"quantize_config": {"quant_type": "float8_per_row", **extra}})
    message = str(exc_info.value)
    assert "Unknown quantize_config key(s)" in message
    assert needle in message
    assert "Valid keys:" in message and "quant_type" in message
  with pytest.raises(ValueError) as exc_info:
    load_quantize_config(
      {"quantize_config": {
        "precision_plan": "not-a-pair",
        "unky_unknown_key": 1
      }})
  assert "unky_unknown_key" in str(exc_info.value)
  assert "pattern:quant_type" not in str(exc_info.value)


def test_q19_quantize_config_null_missing_and_non_mapping(monkeypatch):
  """Missing/null sections return None, non-mappings raise ValueError, null keys keep defaults."""
  from cache_dit.caching.load_configs import load_quantize_config
  from cache_dit.quantization import QuantizeConfig

  _q19_allow_quantize_backend(monkeypatch)
  assert load_quantize_config({"cache_config": {"max_warmup_steps": 8}}) is None
  assert load_quantize_config({"quantize_config": None}) is None
  for value, type_name in ((["float8_per_row"], "list"), ("float8_per_row", "str"), (123, "int")):
    with pytest.raises(ValueError) as exc_info:
      load_quantize_config({"quantize_config": value})
    assert "quantize_config must be a mapping" in str(exc_info.value)
    assert type_name in str(exc_info.value)
  config = load_quantize_config({
    "quantize_config": {
      "quant_type": "float8_per_row",
      "exclude_layers": None,
      "verbose": None,
      "precision_plan": None,
      "auto_precision": None,
    }
  })
  default = QuantizeConfig(quant_type="float8_per_row")
  assert config.exclude_layers == default.exclude_layers
  assert config.verbose is False
  assert config.precision_plan is None and config.auto_precision is None
  public_fields = sorted(k for k in QuantizeConfig.__dataclass_fields__ if not k.startswith("_"))
  for field in public_fields:
    cfg = load_quantize_config({"quantize_config": {"quant_type": "float8_per_row", field: None}})
    assert isinstance(cfg, QuantizeConfig)


def test_q19_quantize_config_parses_string_precision_plan(monkeypatch, tmp_path):
  """String precision_plan uses the CLI/YAML caster and matches the mapping form."""
  from cache_dit.caching.load_configs import load_quantize_config

  _q19_allow_quantize_backend(monkeypatch)
  plan = {"attn.to_q": "float8_per_block", "attn.to_v": "float8_per_row"}
  mapping_cfg = load_quantize_config({
    "quantize_config": {
      "quant_type": "float8_per_row",
      "backend": "cache_dit",
      "precision_plan": plan
    }
  })
  string_cfg = load_quantize_config({
    "quantize_config": {
      "quant_type": "float8_per_row",
      "backend": "cache_dit",
      "precision_plan": "attn.to_q:float8_per_block+attn.to_v:float8_per_row"
    }
  })
  assert mapping_cfg.precision_plan == plan
  assert string_cfg.precision_plan == mapping_cfg.precision_plan
  yaml_path = tmp_path / "q19_plan.yaml"
  yaml_path.write_text(
    yaml.safe_dump({
      "quantize_config": {
        "quant_type": "float8_per_row",
        "backend": "cache_dit",
        "precision_plan": "attn.to_q:float8_per_block+attn.to_v:float8_per_row",
      }
    }))
  assert load_quantize_config(str(yaml_path)).precision_plan == plan
  for value in ("attn.to_q:bf16", "no_colon", ""):
    with pytest.raises(ValueError):
      load_quantize_config({"quantize_config": {"precision_plan": value}})


def test_q19_quantize_config_parses_string_auto_precision(monkeypatch):
  """String auto_precision uses the CLI/YAML caster and matches the mapping form."""
  from cache_dit.caching.load_configs import load_quantize_config

  _q19_allow_quantize_backend(monkeypatch)
  mapping = {"policy": "fixed_role", "high_quant_type": "float8_per_row", "budget_ratio": 0.2}
  mapping_cfg = load_quantize_config({
    "quantize_config": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": mapping,
    }
  })
  text = "policy=fixed_role+high_quant_type=float8_per_row+budget_ratio=0.2"
  string_cfg = load_quantize_config(
    {"quantize_config": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": text,
    }})
  assert string_cfg.auto_precision == mapping_cfg.auto_precision
  assert string_cfg.auto_precision == {
    "enabled": True,
    "high_quant_type": "float8_per_row",
    "budget_ratio": 0.2,
    "policy": "fixed_role",
    "calibration_fn": None,
  }
  replay = load_quantize_config({
    "quantize_config": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": "policy=replay+plan_path=./plan.json",
    }
  })
  assert replay.auto_precision["policy"] == "replay"
  assert replay.auto_precision["plan_path"] == "./plan.json"
  for value in ("policy=observer+budget_ratio=0.2", "policy=fixed_role+bogus=1", "not_a_pair"):
    with pytest.raises(ValueError):
      load_quantize_config({
        "quantize_config": {
          "quant_type": "nvfp4",
          "backend": "cache_dit",
          "auto_precision": value,
        }
      })


def test_q19_load_configs_return_contract_unchanged(monkeypatch, tmp_path):
  """load_configs keeps its fixed five keys for cache-only and mixed YAML files."""
  from cache_dit.caching.load_configs import load_quantize_config
  from cache_dit.quantization import QuantizeConfig

  _q19_allow_quantize_backend(monkeypatch)
  expected_keys = {
    "cache_config",
    "calibrator_config",
    "parallelism_config",
    "attention_backend",
    "quantize_config",
  }
  cache_yaml = tmp_path / "q19_cache.yaml"
  cache_yaml.write_text(
    yaml.safe_dump({
      "cache_config": {
        "cache_type": "DBCache",
        "max_warmup_steps": 8,
        "residual_diff_threshold": 0.12,
      }
    }))
  assert load_quantize_config(str(cache_yaml)) is None
  configs = cache_dit.load_configs(str(cache_yaml))
  assert set(configs.keys()) == expected_keys
  assert type(configs["cache_config"]).__name__ == "DBCacheConfig"
  assert configs["quantize_config"] is None
  mixed_yaml = tmp_path / "q19_mixed.yaml"
  mixed_yaml.write_text(
    yaml.safe_dump({
      "cache_config": {
        "cache_type": "DBCache",
        "max_warmup_steps": 4
      },
      "quantize_config": {
        "quant_type": "float8_per_row",
        "backend": "cache_dit",
        "precision_plan": "attn.to_q:float8_per_block+attn.to_v:float8_per_row",
      },
    }))
  mixed = cache_dit.load_configs(str(mixed_yaml))
  assert set(mixed.keys()) == expected_keys
  assert isinstance(mixed["quantize_config"], QuantizeConfig)
  assert mixed["quantize_config"].precision_plan == {
    "attn.to_q": "float8_per_block",
    "attn.to_v": "float8_per_row",
  }
  as_tuple = cache_dit.load_configs(str(mixed_yaml), return_dict=False)
  assert isinstance(as_tuple, tuple) and len(as_tuple) == 5
  assert isinstance(as_tuple[4], QuantizeConfig)


def test_q19_yaml_to_enable_cache_passes_parsed_quantize_config(monkeypatch, tmp_path):
  """YAML -> load_configs -> enable_cache(**configs) (sglang's entry) reaches quantization."""
  import cache_dit.caching.cache_interface as cache_interface
  from cache_dit.quantization import QuantizeConfig

  _q19_allow_quantize_backend(monkeypatch)
  yaml_path = tmp_path / "q19_sglang.yaml"
  yaml_path.write_text(
    "cache_config:\n"
    "  cache_type: DBCache\n"
    "  Fn_compute_blocks: 1\n"
    "  Bn_compute_blocks: 0\n"
    "  max_warmup_steps: 1\n"
    "  residual_diff_threshold: 0.05\n"
    "quantize_config:\n"
    "  quant_type: float8_per_row\n"
    "  backend: cache_dit\n"
    "  precision_plan: \"attn.to_q:float8_per_block+attn.to_v:float8_per_row\"\n")
  configs = cache_dit.load_configs(str(yaml_path))
  calls = []

  def _quantize_spy(module, quantize_config=None):
    calls.append((module, quantize_config))
    return module

  monkeypatch.setattr(cache_interface, "quantize", _quantize_spy)
  cached_steps, tag = _enable_from(configs)
  assert len(calls) == 1
  _, quantize_config = calls[0]
  assert isinstance(quantize_config, QuantizeConfig)
  assert quantize_config.precision_plan == {
    "attn.to_q": "float8_per_block",
    "attn.to_v": "float8_per_row",
  }
  assert cached_steps == [1, 2, 3, 4, 5, 6, 7]
  assert tag.startswith("DBCache_")

  bad_path = tmp_path / "q19_bad_quantize.yaml"
  bad_path.write_text("cache_config:\n"
                      "  cache_type: DBCache\n"
                      "quantize_config:\n"
                      "  quant_type: float8_per_row\n"
                      "  precision_plans:\n"
                      "    attn.to_q: float8_per_row\n")
  with pytest.raises(ValueError) as exc_info:
    cache_dit.load_configs(str(bad_path))
  assert "precision_plans" in str(exc_info.value)
