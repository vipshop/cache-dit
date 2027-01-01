"""`cache_dit.generate {MODEL_PATH}` matching, `--task`, and how the path reaches a model."""

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image

from cache_dit.cli import generate
from cache_dit.cli.models import _MODEL_IMPORT_ERRORS, _MODEL_MODULES, _paths
from cache_dit.cli.registers import ModelRegistry, TaskType, same_model
from cache_dit.cli.utils import get_base_args, maybe_postprocess_args

LOCAL = "/cache-dit-tests/local"
SLOT_KEYS = {
  "lora_path": "lora",
  "controlnet_path": "controlnet",
  "transformer_path": "transformer"
}


def cli(argv, monkeypatch):
  """Run `generate.get_model_args` on `argv` and return the parsed namespace."""

  monkeypatch.setattr(sys, "argv", ["cache_dit.generate", *argv])
  return generate.get_model_args()


# ----------------------------------------------------------------------------------------------
# Matching
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", [
  "black-forest-labs/FLUX.1-dev",
  "/data/FLUX.1-dev",
  "/data/flux.1-dev/",
  "~/models/FLUX.1-dev",
  "$HOME/FLUX.1-dev",
  "/home/u/.cache/huggingface/hub/models--black-forest-labs--FLUX.1-dev",
  "/home/u/.cache/huggingface/hub/models--black-forest-labs--FLUX.1-dev/snapshots/abc",
])
def test_same_model_accepts_local_dirs_repo_ids_and_hf_cache(path):
  assert same_model(path, "black-forest-labs/FLUX.1-dev")
  assert ModelRegistry.select_model(path)[0] == "flux"


@pytest.mark.parametrize("path", [
  "/data/FLUX.1-Fill-dev",
  "/data/FLUX.1-dev-optimized",
  "/data/runs/FLUX.1-dev/ckpt",
  "/data/models--other-org--FLUX.1-dev",
  "",
])
def test_same_model_rejects_other_models(path):
  assert not same_model(path, "black-forest-labs/FLUX.1-dev")


def test_hf_cache_matching_follows_the_repo_layout():
  assert same_model("/hf/models--Qwen--Qwen-Image-2.1/snapshots/x", "Qwen/Qwen-Image-2.1")
  assert not same_model("/hf/models--Qwen/snapshots/x", "Qwen/Qwen-Image-2.1")


def test_registered_aliases_keep_old_repo_paths_matching():
  assert "ph3_image" in ModelRegistry.match_models("PrunaAI/P-H3-Image")
  assert "ph3_image_edit" in ModelRegistry.match_models("PrunaAI/P-H3-Image")
  assert "ph3_image" in ModelRegistry.match_models("/hf/models--PrunaAI--P-H3-Image/snapshots/abc")
  assert "ph3_image" not in ModelRegistry.match_models("/data/P-H3-Image-optimized")
  assert ModelRegistry.select_model("/data/P-H3-Image", TaskType.T2I)[0] == "ph3_image"
  assert ModelRegistry.select_model("/data/P-H3-Image", TaskType.IE2I)[0] == "ph3_image_edit"


# ----------------------------------------------------------------------------------------------
# Default task and --task
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path, task, expected", [
  ("/m/LTX-2", None, "ltx2_t2v"),
  ("/m/LTX-2", TaskType.I2V, "ltx2_i2v"),
  ("/m/LTX-2.5-Diffusers", None, "ltx25_t2v"),
  ("/m/LTX-2.5-Diffusers", TaskType.I2V, "ltx25_i2v"),
  ("/m/MiniMax-H3", None, "minimax_h3"),
  ("/m/MiniMax-H3", TaskType.FL2VA, "minimax_h3_fl2va"),
  ("/m/MiniMax-H3", TaskType.REF2VA, "minimax_h3_ref2va"),
  ("/m/Qwen-Image-2.1", None, "qwen_image_21"),
  ("/m/Qwen-Image-2.1", TaskType.IE2I, "qwen_image_21_edit"),
  ("/m/Qwen-Image-2.1-Turbo", None, "qwen_image_21_turbo"),
  ("/m/Qwen-Image-2.1-Turbo", TaskType.IE2I, "qwen_image_21_turbo_edit"),
  ("/m/flux-3-image-klein", None, "flux3"),
  ("/m/flux-3-image-klein", TaskType.IE2I, "flux3_edit"),
  ("/m/FLUX.2-klein-4B", None, "flux2_klein_4b"),
  ("/m/FLUX.2-klein-4B", TaskType.IE2I, "flux2_klein_4b_edit"),
  ("/m/Cosmos3-Nano", None, "cosmos3_omni_t2i"),
  ("/m/Cosmos3-Nano", TaskType.T2V, "cosmos3_omni_t2v"),
  ("/m/Pika-H3-Flex", None, "pika_h3_flex"),
  ("/m/Pika-H3-Flex", TaskType.FL2VA, "pika_h3_flex_fl2va"),
])
def test_default_task_and_task_selection(path, task, expected):
  assert ModelRegistry.select_model(path, task)[0] == expected


def test_ties_keep_the_registration_order():
  # Both MAGI-2 models drive T2VA.
  assert ModelRegistry.select_model("/m/MAGI-2-preview")[0] == "magi2_t2va"
  assert ModelRegistry.select_model("/m/MAGI-2-preview", TaskType.T2VA)[0] == "magi2_t2va"


def test_errors_name_the_candidates():
  with pytest.raises(KeyError, match="No model matches model path '/m/nope'"):
    ModelRegistry.select_model("/m/nope")
  with pytest.raises(LookupError,
                     match=r"task IE2I; available: ltx2_t2v \(T2V\), ltx2_i2v \(I2V\)"):
    ModelRegistry.select_model("/m/LTX-2", TaskType.IE2I)


# ----------------------------------------------------------------------------------------------
# Registry metadata
# ----------------------------------------------------------------------------------------------


def test_registry_tasks_cover_every_used_task():
  used = {ModelRegistry.get_task(name) for name in ModelRegistry.list_models()}
  priority = generate.ModelRegistry.select_model.__globals__["_DEFAULT_TASK_PRIORITY"]
  assert set(priority) >= used
  assert len(set(priority)) == len(priority)


def test_every_shared_default_is_reachable_by_task():
  defaults = {}
  for name in ModelRegistry.list_models():
    defaults.setdefault(ModelRegistry.get_default(name).lower(), []).append(name)
  for default, names in defaults.items():
    path = f"/m/{default.rsplit('/', 1)[-1]}"
    for task in {ModelRegistry.get_task(name) for name in names}:
      chosen, candidates = ModelRegistry.select_model(path, task)
      assert chosen in candidates
      assert ModelRegistry.get_task(chosen) is task


def test_every_registration_has_complete_metadata_and_a_model_factory():
  slots = {"model_path", "lora_path", "controlnet_path", "transformer_path"}
  owners = set()
  for name in ModelRegistry.list_models():
    spec = ModelRegistry.get_spec(name)
    assert spec.default
    assert spec.task in TaskType
    assert spec.path_slot in slots
    assert spec.factory.__name__.endswith("_model")
    module = spec.factory.__module__
    assert module.startswith("cache_dit.cli.models.")
    owners.add(module.rsplit(".", 1)[-1])
  assert owners == set(_MODEL_MODULES)
  assert len(owners) == len(_MODEL_MODULES)


def test_env_path_mapping_is_unique_and_reversible():
  assert len(_paths._env_path_mapping) == len(_paths._path_env_mapping)
  assert all(value for value in _paths._env_path_mapping.values())
  assert Path(_paths._repo_root(), "pyproject.toml").is_file()


def test_model_family_import_is_safe(monkeypatch):
  import cache_dit.cli.models as models_mod

  before = set(ModelRegistry.list_models())

  def broken_import(name, package=None):

    @ModelRegistry.register("__broken_family__", default="broken/model", task=TaskType.T2I)
    def broken_family_model(args, **kwargs):
      raise AssertionError("must not be called")

    raise AttributeError(f"{name} is missing an optional symbol")

  monkeypatch.setattr(models_mod.importlib, "import_module", broken_import)
  errors = models_mod._import_model_modules(("broken_family", ))
  assert isinstance(errors["broken_family"], AttributeError)
  assert "__broken_family__" not in ModelRegistry.list_models()
  assert set(ModelRegistry.list_models()) == before


def test_all_family_modules_imported_without_errors():
  assert _MODEL_IMPORT_ERRORS == {}


def test_legacy_python_module_is_removed():
  assert importlib.util.find_spec("cache_dit.cli.examples") is None


def test_deprecated_summary_flags_share_one_destination(monkeypatch):
  for flag in ("--model-summary", "--msummary", "--example-summary", "--esummary"):
    assert cli([flag], monkeypatch).model_summary is True


# ----------------------------------------------------------------------------------------------
# CLI resolution
# ----------------------------------------------------------------------------------------------


def test_path_positional_selects_the_model_and_sets_the_model_path(monkeypatch):
  args = cli([f"{LOCAL}/FLUX.1-dev", "--cache-params", "type=DBCache"], monkeypatch)
  assert args.task == "generate"
  assert args.model == "flux"
  assert args.model_path == f"{LOCAL}/FLUX.1-dev"
  assert args.cache is True


def test_task_flag_selects_among_shared_models(monkeypatch):
  args = cli([f"{LOCAL}/LTX-2", "--task", "i2v"], monkeypatch)
  assert (args.model, args.task_type) == ("ltx2_i2v", "I2V")


def test_path_of_a_variant_goes_to_the_slot_its_weights_are_loaded_from(monkeypatch):
  args = cli([f"{LOCAL}/nunchaku-flux.1-dev"], monkeypatch)
  assert (args.model, args.transformer_path) == ("flux_nunchaku", f"{LOCAL}/nunchaku-flux.1-dev")
  assert args.model_path is None
  args = cli([f"{LOCAL}/Qwen-Image-Lightning", "--task", "ie2i"], monkeypatch)
  assert (args.model, args.lora_path) == ("qwen_image_edit_lightning",
                                          f"{LOCAL}/Qwen-Image-Lightning")
  assert args.model_path is None


@pytest.mark.parametrize("argv", [
  [f"{LOCAL}/nope"],
  [f"{LOCAL}/LTX-2", "--task", "T2I"],
  [f"{LOCAL}/FLUX.1-dev", "flux"],
  [f"{LOCAL}/FLUX.1-dev", "--model-path", "/other"],
  [f"{LOCAL}/nunchaku-flux.1-dev", "--transformer-path", "/other"],
  ["ltx2_i2v", "--task", "t2v"],
  ["generate", "nope"],
  ["nope"],
  ["flux", "bar"],
  ["--task", "T2I"],
  ["--task", "nope"],
  ["--task"],
])
def test_bad_input_exits_with_an_error(argv, monkeypatch, capsys):
  with pytest.raises(SystemExit) as exit_info:
    cli(argv, monkeypatch)
  assert exit_info.value.code == 2
  assert "error:" in capsys.readouterr().err


def test_path_environment_variables_are_expanded(monkeypatch):
  monkeypatch.setenv("MY_FLUX_DIR", f"{LOCAL}/FLUX.1-dev")
  args = cli(["$MY_FLUX_DIR"], monkeypatch)
  assert (args.model, args.model_path) == ("flux", f"{LOCAL}/FLUX.1-dev")


def test_model_path_flag_still_moves_the_base_checkpoint_of_a_slot_model(monkeypatch):
  args = cli([f"{LOCAL}/nunchaku-flux.1-dev", "--model-path", f"{LOCAL}/FLUX.1-dev"], monkeypatch)
  assert args.model == "flux_nunchaku"
  assert args.transformer_path == f"{LOCAL}/nunchaku-flux.1-dev"
  assert args.model_path == f"{LOCAL}/FLUX.1-dev"


@pytest.mark.parametrize("argv, expected", [
  (["flux"], "flux"),
  (["generate", "flux"], "flux"),
  (["flux_nunchaku"], "flux_nunchaku"),
])
def test_model_name_form_is_unchanged(argv, expected, monkeypatch):
  args = cli(argv, monkeypatch)
  assert (args.task, args.model, args.model_path) == ("generate", expected, None)


def test_model_name_with_matching_task_is_accepted(monkeypatch):
  args = cli(["ltx2_i2v", "--task", "I2V"], monkeypatch)
  assert args.model == "ltx2_i2v"


def test_list_task(monkeypatch):
  assert cli(["list"], monkeypatch).task == "list"


# ----------------------------------------------------------------------------------------------
# How the model path reaches an model
# ----------------------------------------------------------------------------------------------


class _Capture:
  """Stands in for `ModelAdapter` so a factory can run without the distributed init."""

  def __init__(self, **kwargs):
    self.kwargs = kwargs


BASE = "/cache-dit-tests/base"


def run_factory(name, monkeypatch, sentinel, image_path, calls, base=None):
  """Build one model with `sentinel` in the slot a model path goes to; log the `_path` calls."""

  args = maybe_postprocess_args(get_base_args(parse=False).parse_args([]))
  args.model = name
  args.image_path = image_path
  args.last_image_path = image_path
  if base is not None:
    args.model_path = base
  setattr(args, ModelRegistry.get_path_slot(name), str(sentinel))
  factory = ModelRegistry.get_factory(name)
  owner = importlib.import_module(factory.__module__)
  original = owner._path

  def spy(default, *more, **kwargs):
    result = original(default, *more, **kwargs)
    slot = next((SLOT_KEYS[key] for key, on in (
      ("lora_path", "lora"),
      ("controlnet_path", "controlnet"),
      ("transformer_path", "transformer"),
    ) if kwargs.get(on)), None)
    calls.append((default, slot, result))
    return result

  monkeypatch.setattr(owner, "_path", spy)
  monkeypatch.setattr(owner, "ModelAdapter", _Capture)
  monkeypatch.setattr(owner, "load_image", lambda *a, **k: Image.new("RGB", (8, 8)), raising=False)
  monkeypatch.setattr(owner,
                      "load_video",
                      lambda *a, **k: [Image.new("RGB", (8, 8))] * 4,
                      raising=False)
  return ModelRegistry.get_model(args, name)


def error_chain(error):
  texts = []
  while error is not None and str(error) not in texts:
    texts.append(str(error))
    error = error.__cause__ or error.__context__
  return texts


# Factories that read a real checkpoint (config / weights / adapter file) while building the
# model. A fake directory stops them there, after the `_path` call that took the model path, so
# for these the checks run on the `_path` calls made before the load.
_LOADS_CHECKPOINT_WHILE_BUILDING = frozenset({
  "helios_t2v",
  "helios_t2v_distill",
  "pika_h3_flex",
  "pika_h3_flex_vendored",
  "pika_h3_flex_fl2va",
  "pika_h3_flex_ref2va",
  "pika_h3_flex_fl2va_vendored",
  "pika_h3_flex_ref2va_vendored",
  "qwen_image_controlnet",
  "skyreels_v2",
  "wan2.1_vace",
  "wan2.2_vace",
  "zimage_turbo_controlnet_2.0",
  "zimage_turbo_controlnet_2.1",
})


def init_config_of(model):
  return model.kwargs["init_config"] if isinstance(model, _Capture) else model.init_config


@pytest.mark.parametrize("name", ModelRegistry.list_models())
def test_every_model_loads_the_model_path_from_its_slot(monkeypatch, name, tmp_path):
  sentinel = tmp_path / name
  # A directory that exists: the model loaders then fail on its content, naming the path.
  sentinel.mkdir()
  sentinel = str(sentinel)
  image_path = str(tmp_path / "frame.png")
  Image.new("RGB", (8, 8)).save(image_path)
  calls = []
  base = ModelRegistry.get_base_default(name)
  model = None
  try:
    model = run_factory(name, monkeypatch, sentinel, image_path, calls, base)
  except ModuleNotFoundError as error:
    pytest.skip(f"{name} needs the optional package {error.name}")
  except (OSError, ValueError) as error:
    assert name in _LOADS_CHECKPOINT_WHILE_BUILDING, f"{name}: {error_chain(error)[-1]}"
  registered = ModelRegistry.get_default(name)
  hits = [call for call in calls if call[2] == sentinel]
  assert hits, f"no `_path` call of {name} loads the model path: {calls}"
  # The path lands on exactly the registered model, in the slot its weights are loaded from.
  slot = ModelRegistry.get_path_slot(name)
  assert {hit[0] for hit in hits} == {registered}, calls
  assert {hit[1] for hit in hits} == {SLOT_KEYS.get(slot)}, calls
  if base is not None and model is not None:
    # `--model-path` moves the base checkpoint of a model registered with other weights.
    base_hits = [call for call in calls if call[2] == base]
    assert base_hits and all(hit[1] is None and hit[0] != registered for hit in base_hits), calls
  if model is not None:
    # The registration metadata mirrors what the factory sets.
    assert init_config_of(model).task_type is ModelRegistry.get_task(name)


@pytest.mark.parametrize("name, base_default", [
  ("flux_nunchaku", "black-forest-labs/FLUX.1-dev"),
  ("qwen_image_controlnet", "Qwen/Qwen-Image"),
  ("zimage_turbo_controlnet_2.0", "Tongyi-MAI/Z-Image-Turbo"),
  ("zimage_turbo_controlnet_2.1", "Tongyi-MAI/Z-Image-Turbo"),
])
def test_model_path_flag_reaches_the_base_of_slot_models(monkeypatch, name, base_default):
  # Their factories load the registered weights before the base `_path` call, so check `_path`
  # directly: a plain call borrows the args, the registered weights' call does not.
  args = maybe_postprocess_args(get_base_args(parse=False).parse_args(["--model-path", BASE]))
  monkeypatch.setattr(ModelRegistry, "_active_model", (args, name))
  assert _paths._path(base_default) == BASE
  assert _paths._path("google/gemma-3-12b-it") == "google/gemma-3-12b-it"
  args.model_path = None
  # Without a model path the env var / default lookup is what it was.
  assert _paths._path(base_default) != BASE


def test_auxiliary_models_and_sibling_variants_keep_their_defaults(monkeypatch):
  # gemma is the Echo conditioner, the Wan2.1 base is not the CausVid student.
  for name, kept in (("echo_t2va", "google/gemma-3-12b-it"), ("causvid_wan",
                                                              "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")):
    calls = []
    run_factory(name, monkeypatch, f"/cache-dit-tests/{name}", "frame.png", calls)
    assert [call[2] for call in calls if call[0] == kept] == [kept]


def test_sibling_variant_keeps_its_own_checkpoint(monkeypatch):
  calls = []
  run_factory("flux2_klein_4b", monkeypatch, "/cache-dit-tests/flux2_klein_4b", "frame.png", calls)
  taken = [call[0] for call in calls if call[2] == "/cache-dit-tests/flux2_klein_4b"]
  assert taken == ["black-forest-labs/FLUX.2-klein-4B"]
  assert all("4B" in call[0] or "4b" in call[0] for call in calls
             if call[1] is None and call[2] != call[0])


def test_factory_without_an_active_model_ignores_the_model_path(monkeypatch):
  # Direct factory calls (tests, bench) keep the pre-existing behavior of `_path`.
  monkeypatch.delenv("FLUX_DIR", raising=False)
  assert _paths._path("black-forest-labs/FLUX.1-dev") == "black-forest-labs/FLUX.1-dev"
  assert ModelRegistry.active_model() is None


def test_model_path_flag_now_reaches_models_that_did_not_thread_args(monkeypatch):
  sentinel = "/cache-dit-tests/flux"
  args = maybe_postprocess_args(get_base_args(parse=False).parse_args(["--model-path", sentinel]))
  args.model = "flux"
  factory = ModelRegistry.get_factory("flux")
  owner = importlib.import_module(factory.__module__)
  monkeypatch.setattr(owner, "ModelAdapter", _Capture)
  init_config = ModelRegistry.get_model(args, "flux").kwargs["init_config"]
  assert init_config.model_name_or_path == sentinel


# Launch YAML `auto_precision.plan_path` relative resolution. These run in the CPU-only
# serve lane with only stdlib + yaml (no einops, accelerate, CUDA, torchao).


def _ap_plan_marker(path, marker):
  import json

  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps({"marker": marker}), encoding="utf-8")
  return path


def _ap_yaml_text(form, plan_path_text):
  if form == "mapping":
    return ("quantize:\n  quant_type: nvfp4\n  backend: cache_dit\n"
            f"  auto_precision:\n    policy: replay\n    plan_path: {plan_path_text}\n")
  return ("quantize:\n  quant_type: nvfp4\n  backend: cache_dit\n"
          f"  auto_precision: 'policy=replay+plan_path={plan_path_text}'\n")


@pytest.mark.parametrize("form", ["mapping", "string"])
def test_launch_yaml_relative_plan_path_resolves_from_other_cwd(tmp_path, monkeypatch, form):
  import json

  from cache_dit.launch_config import load_launch_config

  cfg_dir = tmp_path / "cfg"
  other = tmp_path / "other"
  cfg_dir.mkdir()
  other.mkdir()
  plan = _ap_plan_marker(cfg_dir / "plan.json", "yaml_dir")
  yaml_path = cfg_dir / "launch.yaml"
  yaml_path.write_text(_ap_yaml_text(form, "./plan.json"), encoding="utf-8")
  monkeypatch.chdir(other)

  launch = load_launch_config(str(yaml_path))
  resolved = launch.quantize["auto_precision"]["plan_path"]
  assert resolved == str(plan.resolve())
  assert json.loads(Path(resolved).read_text(encoding="utf-8"))["marker"] == "yaml_dir"


def test_launch_yaml_plan_path_keeps_cwd_absolute_and_dict_priority(tmp_path, monkeypatch):
  import json
  import os

  from cache_dit.launch_config import load_launch_config

  class _PathLike(os.PathLike):

    def __init__(self, path):
      self._path = str(path)

    def __fspath__(self):
      return self._path

  cfg_dir = tmp_path / "cfg"
  other = tmp_path / "other"
  cfg_dir.mkdir()
  other.mkdir()
  _ap_plan_marker(cfg_dir / "plan.json", "yaml_dir")
  _ap_plan_marker(other / "plan.json", "cwd")
  yaml_path = cfg_dir / "launch.yaml"
  yaml_path.write_text(_ap_yaml_text("mapping", "./plan.json"), encoding="utf-8")
  monkeypatch.chdir(other)

  launch = load_launch_config(_PathLike(yaml_path))
  assert launch.quantize["auto_precision"]["plan_path"] == "./plan.json"
  assert json.loads(Path("./plan.json").read_text(encoding="utf-8"))["marker"] == "cwd"

  absolute = _ap_plan_marker(tmp_path / "abs" / "plan.json", "absolute")
  yaml_abs = cfg_dir / "abs.yaml"
  yaml_abs.write_text(_ap_yaml_text("mapping", str(absolute.resolve())), encoding="utf-8")
  assert load_launch_config(str(yaml_abs)).quantize["auto_precision"]["plan_path"] == str(
    absolute.resolve())

  mapping = {
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "replay",
        "plan_path": "./plan.json"
      },
    }
  }
  assert load_launch_config(mapping).quantize["auto_precision"]["plan_path"] == "./plan.json"
  missing_mapping = {
    "quantize": {
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "replay",
        "plan_path": "../cfg/plan.json"
      },
    }
  }
  assert load_launch_config(
    missing_mapping).quantize["auto_precision"]["plan_path"] == "../cfg/plan.json"


def test_cli_plan_path_comma_or_plus_reports_launch_yaml_hint():
  import argparse

  from cache_dit.config_specs import (
    QUANTIZE_PARAM_SPECS,
    parse_param_pairs,
    parse_quantize_params,
    resolve_param_pairs,
  )

  with pytest.raises(argparse.ArgumentTypeError) as comma:
    parse_quantize_params("nvfp4,cache_dit,auto_precision=policy=replay+"
                          "plan_path=/tmp/a,b/plan.json")
  comma_message = str(comma.value)
  assert "Expected 'key=value' pairs" in comma_message
  assert "launch YAML mapping" in comma_message and "plan_path" in comma_message

  raw = parse_quantize_params("nvfp4,cache_dit,auto_precision=policy=replay+"
                              "plan_path=/tmp/a+b/plan.json")
  with pytest.raises(ValueError) as plus:
    resolve_param_pairs(raw, QUANTIZE_PARAM_SPECS, "--quantize-config")
  plus_message = str(plus.value)
  assert "expected 'key=value' in auto_precision" in plus_message
  assert "launch YAML mapping" in plus_message and "plan_path" in plus_message

  with pytest.raises(argparse.ArgumentTypeError) as generic:
    parse_param_pairs("DBCache,oops", "--cache-config", "e.g.")
  assert "Expected 'key=value' pairs" in str(generic.value)
  assert "launch YAML mapping" not in str(generic.value)
