"""CPU-only lifecycle regressions for the adjacent full-pipeline benchmark.

Run with ``python -m unittest test_bench_cfg_models`` or pytest. No torch,
Diffusers, checkpoint or CUDA runtime is used.
"""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch


def load_benchmark():
  path = Path(__file__).with_name("bench_cfg_models.py")
  spec = importlib.util.spec_from_file_location("_bench_cfg_models_test_target", path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


bench = load_benchmark()


class FakeTensor:

  def __init__(self, label="latent"):
    self.label = label

  def detach(self):
    return self


class FakeEvent:

  def __init__(self, enable_timing=False):
    self.recorded = False

  def record(self):
    self.recorded = True

  def elapsed_time(self, other):
    return 0.0


FAKE_TORCH = types.SimpleNamespace(Tensor=FakeTensor, cuda=types.SimpleNamespace(Event=FakeEvent))


class DecoratedVAE:
  """Simulate a decode decorator that exposes only *args/**kwargs."""

  def __init__(self):
    self.calls = []
    self.result = object()

  def decode(self, *args, **kwargs):
    self.calls.append((args, kwargs))
    return self.result


class Scheduler:

  def step(self, value, *args, **kwargs):
    return (value, )


class Transformer:

  def forward(self, value):
    return (value, )


class Pipeline:

  def __init__(self):
    self.vae = DecoratedVAE()
    self.scheduler = Scheduler()
    self.transformer = Transformer()

  def encode_prompt(self, value):
    return (value, None)


class RecorderDecodeTests(unittest.TestCase):

  def setUp(self):
    self.pipe = Pipeline()
    self.recorder = bench.Recorder(self.pipe, FAKE_TORCH)
    self.addCleanup(self.recorder.remove)

  def test_decorated_positional_latent_preserves_native_call(self):
    value = FakeTensor()
    result = self.pipe.vae.decode(value, return_dict=False)
    self.assertIs(self.recorder.decode_input, value)
    self.assertIs(result, self.pipe.vae.result)
    self.assertEqual(self.pipe.vae.calls, [((value, ), {"return_dict": False})])

  def test_explicit_latent_keywords_do_not_require_a_named_signature(self):
    for name in ("z", "sample", "latents", "latent"):
      with self.subTest(name=name):
        self.recorder.reset()
        value = FakeTensor(name)
        result = self.pipe.vae.decode(**{name: value, "return_dict": False})
        self.assertIs(self.recorder.decode_input, value)
        self.assertIs(result, self.pipe.vae.result)

  def test_nested_positional_payload_is_found_inside_varargs(self):
    value = FakeTensor()
    nested = ((value, ), )
    self.pipe.vae.decode(nested, return_dict=False)
    self.assertIs(self.recorder.decode_input, value)
    # Instrumentation must observe, not unwrap or alter, the native arguments.
    self.assertIs(self.pipe.vae.calls[0][0][0], nested)

  def test_unrelated_tensor_keyword_is_not_misidentified_as_latent(self):
    for kwargs in ({}, {"timestep": FakeTensor("time")}, {"attention_mask": FakeTensor("mask")}):
      with self.subTest(keys=list(kwargs)):
        self.recorder.reset()
        before = len(self.pipe.vae.calls)
        with self.assertRaisesRegex(RuntimeError, "Cannot find native VAE decode input Tensor"):
          self.pipe.vae.decode(return_dict=False, **kwargs)
        self.assertIsNone(self.recorder.decode_input)
        self.assertEqual(len(self.pipe.vae.calls), before)

  def test_remove_restores_class_descriptors_for_all_instrumented_methods(self):
    value = FakeTensor()
    self.pipe.encode_prompt(value)
    self.pipe.scheduler.step(value)
    self.pipe.transformer.forward(value)
    self.assertEqual(len(self.recorder.encoded_outputs), 1)
    self.assertIs(self.recorder.last_latent, value)
    self.assertEqual(len(self.recorder.events), 1)
    self.recorder.remove()
    for obj, name in ((self.pipe, "encode_prompt"), (self.pipe.vae, "decode"),
                      (self.pipe.scheduler, "step"), (self.pipe.transformer, "forward")):
      self.assertNotIn(name, obj.__dict__)
      self.assertTrue(callable(getattr(obj, name)))
    # Explicit removal plus finally/addCleanup removal must be harmless.
    self.recorder.remove()

  def test_remove_restores_a_preexisting_instance_override_exactly(self):
    self.recorder.remove()
    override = lambda *args, **kwargs: "existing override"
    self.pipe.vae.decode = override
    recorder = bench.Recorder(self.pipe, FAKE_TORCH)
    self.addCleanup(recorder.remove)
    recorder.remove()
    self.assertIs(self.pipe.vae.__dict__["decode"], override)


class CLITests(unittest.TestCase):

  def setUp(self):
    self.directory = tempfile.TemporaryDirectory()
    self.addCleanup(self.directory.cleanup)
    self.image = Path(self.directory.name) / "conditioning.png"
    # CLI only validates the input path; image loading belongs to the runtime.
    self.image.write_bytes(b"CLI path fixture")

  def arguments(self, family="zimage", mode="baseline"):
    args = [
      "--family", family, "--model", "/models/full-checkpoint", "--mode", mode, "--output-dir",
      str(Path(self.directory.name) / "results")
    ]
    if family in ("qwen-edit", "wan-i2v"):
      args.extend(["--image", str(self.image)])
    return args

  def test_every_family_mode_dry_run_reports_required_world_without_heavy_imports(self):
    expected_world = {
      "baseline": 1,
      "cfg2": 2,
      "tp2": 2,
      "sp2": 2,
      "cfg2tp2": 4,
      "cfg2sp2": 4,
      "tp4": 4,
      "sp4": 4
    }
    expected_class = {
      "zimage": "ZImagePipeline",
      "qwen": "QwenImagePipeline",
      "qwen-edit": "QwenImageEditPipeline",
      "wan-i2v": "WanImageToVideoPipeline"
    }
    for family, name in expected_class.items():
      for mode, world in expected_world.items():
        with self.subTest(family=family,
                          mode=mode), contextlib.redirect_stdout(io.StringIO()) as output:
          self.assertEqual(bench.main(self.arguments(family, mode) + ["--dry-run"]), 0)
          plan = json.loads(output.getvalue())
          self.assertEqual(plan["expected_world_size"], world)
          self.assertEqual(plan["pipeline_class"], name)
          self.assertEqual(plan["status"], "dry_run")

  def test_edit_and_i2v_require_existing_conditioning_image(self):
    for family in ("qwen-edit", "wan-i2v"):
      with self.subTest(family=family), contextlib.redirect_stderr(io.StringIO()):
        args = self.arguments(family)
        index = args.index("--image")
        del args[index:index + 2]
        with self.assertRaises(SystemExit) as raised:
          bench.parse_args(args)
        self.assertEqual(raised.exception.code, 2)

  def test_cfg_modes_reject_guidance_that_would_not_run_two_branches(self):
    cases = (("zimage", "--guidance-scale", "0"), ("qwen", "--true-cfg-scale", "1"),
             ("qwen-edit", "--true-cfg-scale", "1"), ("wan-i2v", "--guidance-scale", "1"))
    for family, flag, value in cases:
      with self.subTest(family=family), contextlib.redirect_stderr(io.StringIO()):
        with self.assertRaises(SystemExit) as raised:
          bench.parse_args(self.arguments(family, "cfg2") + [flag, value])
        self.assertEqual(raised.exception.code, 2)

  def test_world_mismatch_is_rejected_without_loading_model_or_using_cuda(self):
    torch = types.ModuleType("torch")
    distributed = types.ModuleType("torch.distributed")
    torch.distributed = distributed
    torch.cuda = types.SimpleNamespace(is_available=Mock(
      side_effect=AssertionError("CUDA must not be queried")))
    modules = {
      "torch": torch,
      "torch.distributed": distributed,
      "numpy": types.ModuleType("numpy"),
      "cache_dit": types.ModuleType("cache_dit"),
      "diffusers": types.ModuleType("diffusers")
    }
    for mode, actual in (("baseline", "2"), ("cfg2", "1"), ("cfg2tp2", "2")):
      with self.subTest(mode=mode), patch.dict(sys.modules, modules), \
           patch.dict(os.environ, {"WORLD_SIZE": actual, "RANK": "0", "LOCAL_RANK": "0"}):
        with self.assertRaisesRegex(ValueError, "needs WORLD_SIZE"):
          bench.main(self.arguments(mode=mode))
    torch.cuda.is_available.assert_not_called()


class BenchmarkCasesTests(unittest.TestCase):

  def test_supplied_cases_map_to_cli_and_conditioning_assets(self):
    manifest = Path(__file__).with_name("benchmark_cases.json")
    dataset = json.loads(manifest.read_text())
    aliases = {"qwen_image": "qwen", "qwen_edit": "qwen-edit", "wan_i2v": "wan-i2v"}
    identifiers = set()
    for case in dataset["cases"]:
      self.assertNotIn(case["case_id"], identifiers)
      identifiers.add(case["case_id"])
      for declared_family in case["families"]:
        family = aliases.get(declared_family, declared_family)
        with self.subTest(case=case["case_id"], family=family):
          argv = [
            "--family", family, "--model", "/models/full-checkpoint", "--mode", "cfg2", "--case-id",
            case["case_id"], "--prompt", case["prompt"], "--negative-prompt",
            case["negative_prompt"], "--seeds",
            str(case["seed"]), "--output-dir",
            str(Path("results") / family / case["case_id"] / "cfg2")
          ]
          if "reference_image" in case:
            spec = dataset["reference_images"][case["reference_image"]]
            image = (manifest.parent / spec["path"]).resolve()
            self.assertEqual(image, (manifest.parents[2] / spec["source_repo_path"]).resolve())
            self.assertEqual(bench.sha256(image), spec["sha256"])
            self.assertEqual(spec["sha256"], case["reference_image_sha256"])
            argv.extend(["--image", str(image)])
          args = bench.parse_args(argv)
          self.assertEqual(args.prompt, case["prompt"])
          self.assertEqual(args.negative_prompt, case["negative_prompt"])
          self.assertEqual(args.seeds, [case["seed"]])
          self.assertEqual(args.case_id, case["case_id"])


class PipelineLoaderTests(unittest.TestCase):

  def setUp(self):
    self.args = types.SimpleNamespace(family="wan-i2v",
                                      model="/models/checkpoint",
                                      dtype="bf16",
                                      vae_dtype="fp32",
                                      allow_download=False,
                                      revision="pinned")
    self.torch = types.SimpleNamespace(bfloat16="BF16", float16="FP16", float32="FP32")
    self.events = []
    # Deliberately no .to(): loading must never rely on a later precision cast.
    self.vae = types.SimpleNamespace(dtype="FP32")
    self.result = types.SimpleNamespace(vae=self.vae)

    def load_config(*args, **kwargs):
      self.events.append("config")
      return {"vae": ["diffusers", "AutoencoderKLWan"]}

    def load_vae(*args, **kwargs):
      self.events.append("vae")
      self.vae.dtype = kwargs["torch_dtype"]
      return self.vae

    def load_pipeline(*args, **kwargs):
      self.events.append("pipeline")
      if "vae" in kwargs:
        self.assertIs(kwargs["vae"], self.vae)
        self.assertEqual(
          self.vae.dtype, self.torch.__dict__[{
            "bf16": "bfloat16",
            "fp16": "float16",
            "fp32": "float32"
          }[self.args.vae_dtype]])
      return self.result

    self.pipeline_class = types.SimpleNamespace(load_config=Mock(side_effect=load_config),
                                                from_pretrained=Mock(side_effect=load_pipeline))
    self.vae_class = types.SimpleNamespace(from_pretrained=Mock(side_effect=load_vae))
    self.diffusers = types.SimpleNamespace(WanImageToVideoPipeline=self.pipeline_class,
                                           AutoencoderKLWan=self.vae_class)

  def test_fp32_vae_is_loaded_before_bf16_pipeline_with_native_dtype(self):
    result = bench.load_pipeline(self.args, self.diffusers, self.torch)
    self.assertIs(result, self.result)
    self.assertEqual(self.events, ["config", "vae", "pipeline"])
    self.pipeline_class.load_config.assert_called_once_with(self.args.model,
                                                            local_files_only=True,
                                                            revision="pinned")
    self.vae_class.from_pretrained.assert_called_once_with(self.args.model,
                                                           subfolder="vae",
                                                           torch_dtype="FP32",
                                                           local_files_only=True,
                                                           revision="pinned")
    self.pipeline_class.from_pretrained.assert_called_once_with(self.args.model,
                                                                torch_dtype="BF16",
                                                                local_files_only=True,
                                                                revision="pinned",
                                                                vae=self.vae)

  def test_inherit_uses_pipeline_loader_without_vae_override_or_extra_config_read(self):
    self.args.vae_dtype = "inherit"
    self.assertIs(bench.load_pipeline(self.args, self.diffusers, self.torch), self.result)
    self.assertEqual(self.events, ["pipeline"])
    self.pipeline_class.load_config.assert_not_called()
    self.vae_class.from_pretrained.assert_not_called()
    self.pipeline_class.from_pretrained.assert_called_once_with(self.args.model,
                                                                torch_dtype="BF16",
                                                                local_files_only=True,
                                                                revision="pinned")

  def test_explicit_fp16_propagates_download_policy_without_empty_revision(self):
    self.args.vae_dtype = "fp16"
    self.args.allow_download = True
    self.args.revision = None
    bench.load_pipeline(self.args, self.diffusers, self.torch)
    self.assertEqual(self.events, ["config", "vae", "pipeline"])
    self.pipeline_class.load_config.assert_called_once_with(self.args.model, local_files_only=False)
    self.vae_class.from_pretrained.assert_called_once_with(self.args.model,
                                                           subfolder="vae",
                                                           torch_dtype="FP16",
                                                           local_files_only=False)
    self.pipeline_class.from_pretrained.assert_called_once_with(self.args.model,
                                                                torch_dtype="BF16",
                                                                local_files_only=False,
                                                                vae=self.vae)

  def test_invalid_vae_entries_fail_before_loading_any_model(self):
    for entry in (None, ["third_party",
                         "AutoencoderKLWan"], ["diffusers"], ["diffusers",
                                                              None], ["diffusers", "MissingVAE"]):
      with self.subTest(entry=entry):
        self.pipeline_class.load_config.side_effect = None
        self.pipeline_class.load_config.return_value = {"vae": entry}
        with self.assertRaises(ValueError):
          bench.load_pipeline(self.args, self.diffusers, self.torch)
        self.vae_class.from_pretrained.assert_not_called()
        self.pipeline_class.from_pretrained.assert_not_called()

  def test_pipeline_cannot_silently_replace_explicit_vae_dtype(self):

    def recast_pipeline(*args, **kwargs):
      return types.SimpleNamespace(vae=types.SimpleNamespace(dtype="BF16"))

    self.pipeline_class.from_pretrained.side_effect = recast_pipeline
    with self.assertRaisesRegex(RuntimeError, "changed the requested VAE dtype"):
      bench.load_pipeline(self.args, self.diffusers, self.torch)


if __name__ == "__main__":
  unittest.main()
