"""CLI coverage for `--quantize-config` and `--svdq-config` (and their legacy aliases)."""

import argparse
import dataclasses

import pytest

from cache_dit.cli import utils as cli_utils
from cache_dit.cli.params import QUANTIZE_PARAM_SPECS, SVDQ_PARAM_SPECS, parse_param_pairs
from cache_dit import config_specs
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.config import (
  _SVDQ_KWARGS_DEFAULTS,
  _parse_svdq_quant_type,
  ONLINE_QUANT_TYPES,
  SVDQ_DQ_QUANT_TYPES,
)

parser = cli_utils.get_args(parse=False)

SVDQ = ("--quantize-params", "quant_type=svdq_int4_r32_dq", "--svdq-params")


def resolve(argv):
  return cli_utils.maybe_postprocess_args(parser.parse_args(argv))


def test_param_specs_match_quantize_config() -> None:
  moved_offload_keys = {
    "offload_quantized_layers_to_cpu",
    "layerwise_offload",
    "async_transfer",
    "transfer_buckets",
    "prefetch_limit",
    "max_copy_streams",
    "max_inflight_prefetch_bytes",
    "persistent_buckets",
    "persistent_bins",
    "defer_move_to_execution_device",
  }
  assert set(SVDQ_PARAM_SPECS) == set(_SVDQ_KWARGS_DEFAULTS) - moved_offload_keys
  assert set(QUANTIZE_PARAM_SPECS) - {"text_encoder"} <= {
    field.name
    for field in dataclasses.fields(QuantizeConfig)
  }


def test_quantize_config_precision_plan_and_observer_cli():
  from cache_dit.cli.quantize import build_quantize_config

  args = resolve([
    "--quantize-config",
    "float8_per_row,regional_quantize=false,"
    "precision_plan=attn.to_q:float8_wo+attn.to_k:float8_per_tensor,"
    "observer=json_path=/tmp/obs_cli.json+max_steps=2",
  ])
  qcfg = build_quantize_config(args)
  assert qcfg.precision_plan == {
    "attn.to_q": "float8_weight_only",
    "attn.to_k": "float8_per_tensor",
  }
  assert qcfg.observer.enabled is True
  assert qcfg.observer.json_path == "/tmp/obs_cli.json"
  assert qcfg.observer.max_steps == 2

  args2 = resolve(["--quantize-config", "float8_per_row,observer=false"])
  assert build_quantize_config(args2).observer.enabled is False
  args3 = resolve(["--quantize-config", "float8_per_row,observer=true"])
  assert build_quantize_config(args3).observer.enabled is True

  for bad in (
      "float8_per_row,precision_plan=attn.to_q:bf16",
      "float8_per_row,precision_plan=attn.to_q",
      "float8_per_row,precision_plan=:float8_per_row",
      "float8_per_row,precision_plan=attn.to_q:",
      "float8_per_row,precision_plan=to_q:float8_wo+to_q:float8_per_row",
      "float8_per_row,precision_plan=to_q:mxfp4_weight_only",
      "float8_per_row,observer=bogus_key=1",
      "float8_per_row,observer=max_steps=abc",
  ):
    with pytest.raises(ValueError):
      resolve(["--quantize-config", bad])

  with pytest.raises(ValueError, match="precision_plan"):
    QuantizeConfig(quant_type="float8_per_row", precision_plan="to_q:float8_per_row")


def test_quantize_config_auto_precision_cli(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
  from cache_dit.cli.quantize import build_quantize_config

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  args = resolve([
    "--quantize-config",
    "nvfp4,cache_dit,auto_precision=policy=fixed_role+high_quant_type=bf16+budget_ratio=0.25+"
    "budget_scope=total",
  ])
  qcfg = build_quantize_config(args)
  assert qcfg.get_auto_precision() == {
    "enabled": True,
    "high_quant_type": "bf16",
    "budget_ratio": 0.25,
    "policy": "fixed_role",
    "calibration_fn": None,
    "budget_scope": "total",
  }

  plan_path = str(tmp_path / "plan.json")
  replay_args = resolve(
    ["--quantize-config", f"float8_per_row,cache_dit,auto_precision=plan_path={plan_path}"])
  replay = build_quantize_config(replay_args)
  assert replay.get_auto_precision() == {
    "enabled": True,
    "policy": "replay",
    "plan_path": plan_path,
  }

  disabled = resolve(["--quantize-config", "auto_precision=enabled=false"])
  assert disabled.quantize is False
  assert disabled.quantize_type is None
  assert resolve(["--quantize-config", "auto_precision=false"]).quantize is False
  with pytest.raises(ValueError, match="live observer"):
    resolve(["--quantize-config", "auto_precision=true"])
  all_low = resolve(["--quantize-config", "nvfp4,cache_dit,auto_precision=enabled=false"])
  assert all_low.quantize is True
  assert build_quantize_config(all_low).get_auto_precision() == {}

  for bad in (
      "auto_precision=policy=fixed_role",
      "nvfp4,cache_dit,auto_precision=policy=observer",
      "nvfp4,cache_dit,auto_precision=calibration_fn=calibrate",
      "nvfp4,cache_dit,auto_precision=policy=replay",
      f"float8_per_row,cache_dit,auto_precision=plan_path={plan_path}+high_quant_type=bf16",
  ):
    with pytest.raises(ValueError):
      build_quantize_config(resolve(["--quantize-config", bad]))


def test_quantize_config_fp4_kwargs_cli(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.cli.quantize import build_quantize_config

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  args = resolve(["--quantize-config", "nvfp4,cache_dit,fp4_kwargs=weight_scale_search=4o6"])
  qcfg = build_quantize_config(args)
  assert qcfg.fp4_kwargs == {"weight_scale_search": "4o6"}
  assert qcfg.get_fp4_kwargs() == {"weight_scale_search": "4o6"}

  default_args = resolve(["--quantize-config", "nvfp4,cache_dit"])
  assert build_quantize_config(default_args).get_fp4_kwargs() == {"weight_scale_search": "rtn"}

  for bad in (
      "nvfp4,cache_dit,fp4_kwargs=weight_scale_search=mse",
      "nvfp4,cache_dit,fp4_kwargs=weight_scale_search=4o6+weight_scale_search=rtn",
      "nvfp4,cache_dit,fp4_kwargs=bogus=1",
      "float8_per_row,cache_dit,fp4_kwargs=weight_scale_search=4o6",
  ):
    with pytest.raises(ValueError):
      build_quantize_config(resolve(["--quantize-config", bad]))


def test_svdq_dq_quant_types_parse() -> None:
  for quant_type in SVDQ_DQ_QUANT_TYPES:
    assert _parse_svdq_quant_type(quant_type)[2] is True


@pytest.mark.parametrize("quant_type", [*ONLINE_QUANT_TYPES, *SVDQ_DQ_QUANT_TYPES])
def test_quantize_type_param_accepts_every_listed_type(quant_type) -> None:
  args = resolve(["--quantize-params", f"quant_type={quant_type.replace('_', '-')}"])
  assert args.quantize_type == quant_type


def test_parse_param_pairs_syntax() -> None:
  assert parse_param_pairs(None, "--f", "'a=1'") is None
  assert parse_param_pairs(" A = 1 , b=x,,", "--f", "'a=1'") == {"a": "1", "b": "x"}
  for bad in ("a", "=1", "a=1,b"):
    with pytest.raises(argparse.ArgumentTypeError, match="--f entry"):
      parse_param_pairs(bad, "--f", "'a=1'")


def test_no_quantize_params_disables_quantization() -> None:
  args = resolve([])
  assert args.quantize is False
  assert args.quantize_type is None
  assert args.quantize_fields == {}
  assert args.svdq_kwargs is None


def test_quantize_params_turn_on_transformer_quantization() -> None:
  args = resolve(["--quantize-params", "backend=cache_dit"])
  assert args.quantize is True
  assert args.quantize_type == "float8_per_row"
  assert args.quantize_fields == {"backend": "cache_dit"}
  args = resolve(["--quantize-params", "quant_type=float8_per_row"])
  assert args.quantize is True
  assert args.quantize_fields == {"quant_type": "float8_per_row"}
  args = resolve(["--quantize-params", "backend=cache_dit,nvfp4"])
  assert args.quantize_type == "nvfp4"
  assert args.quantize_fields == {"quant_type": "nvfp4", "backend": "cache_dit"}
  with pytest.raises(SystemExit):
    parser.parse_args(["--quantize"])
  with pytest.raises(SystemExit):
    parser.parse_args(["--q"])


def test_quantize_type_param() -> None:
  for text in ("svdq-nvfp4-r64-dq", "svdq_nvfp4_r64_dq"):
    args = resolve(["--quantize-params", f"quant_type={text}"])
    assert args.quantize_type == "svdq_nvfp4_r64_dq"
  with pytest.raises(ValueError, match="Invalid --quantize-config 'quant_type=nope'"):
    resolve(["--quantize-params", "quant_type=nope"])


@pytest.mark.parametrize(
  "text, expected",
  [
    ("float8", {
      "quant_type": "float8_per_row"
    }),
    ("float8,torchao", {
      "quant_type": "float8_per_row",
      "backend": "torchao"
    }),
    ("float8,cache_dit", {
      "quant_type": "float8_per_row",
      "backend": "cache_dit"
    }),
    ("nvfp4", {
      "quant_type": "nvfp4"
    }),
    ("nvfp4,cache_dit", {
      "quant_type": "nvfp4",
      "backend": "cache_dit"
    }),
    ("float8,text:float8_wo", {
      "quant_type": "float8_per_row",
      "text_encoder": "float8_weight_only"
    }),
    ("nvfp4_wo,backend=cache_dit", {
      "quant_type": "nvfp4_weight_only",
      "backend": "cache_dit"
    }),
  ],
)
def test_quantize_config_convenience_aliases(text, expected) -> None:
  args = resolve(["--quantize-config", text])
  assert args.quantize_type == expected["quant_type"]
  assert args.quantize_fields == expected


def test_svdq_alias_picks_precision_from_hardware(monkeypatch) -> None:
  monkeypatch.setattr(config_specs, "_native_nvfp4_available", lambda: True)
  assert resolve(["--quantize-config", "SVDQ,rank=64"]).quantize_type == "svdq_nvfp4_r64_dq"
  assert resolve(["--quantize-config", "SVDQ"]).quantize_type == "svdq_nvfp4_r32_dq"
  monkeypatch.setattr(config_specs, "_native_nvfp4_available", lambda: False)
  assert resolve(["--quantize-config", "SVDQ,rank=64"]).quantize_type == "svdq_int4_r64_dq"


def test_svdq_alias_combines_with_svdq_config(monkeypatch) -> None:
  monkeypatch.setattr(config_specs, "_native_nvfp4_available", lambda: True)
  args = resolve(["--quantize-config", "SVDQ,rank=64", "--svdq-config", "smooth_strategy=few_shot"])
  assert args.quantize_type == "svdq_nvfp4_r64_dq"
  assert args.svdq_kwargs["smooth_strategy"] == "few_shot"


def test_backend_plus_text_encoder_still_parses() -> None:
  args = resolve(["--quantize-config", "backend=cache_dit,text:float8_wo"])
  assert args.quantize is True
  assert args.quantize_type == "float8_per_row"
  assert args.quantize_fields == {"backend": "cache_dit", "text_encoder": "float8_weight_only"}
  args = resolve(["--quantize-config", "nvfp4,backend=CACHE_DIT"])
  assert args.quantize_fields == {"quant_type": "nvfp4", "backend": "cache_dit"}


@pytest.mark.parametrize("text", ["SVDQ,rank=48", "rank=32", "SVDQ,float8", "SVDQ,backend=torchao"])
def test_quantize_config_aliases_reject_bad_combinations(text) -> None:
  with pytest.raises(SystemExit):
    parser.parse_args(["--quantize-config", text])


def test_help_shows_config_as_the_primary_name() -> None:
  usage = parser.format_usage()
  assert "--quantize-config" in usage
  assert "--quantize-params" not in usage


@pytest.mark.parametrize(
  "text, key, expected",
  [
    ("backend=cache_dit", "backend", "cache_dit"),
    ("regional_quantize=false", "regional_quantize", False),
    ("per_tensor_fallback=off", "per_tensor_fallback", False),
    ("exclude_layers=adaln_proj+norm_out", "exclude_layers", ["adaln_proj", "norm_out"]),
    ("verbose=true", "verbose", True),
    ("fp8_fused_mlp=1", "fp8_fused_mlp", True),
    ("mxfp4_quantize_device=cpu", "mxfp4_quantize_device", "cpu"),
  ],
)
def test_quantize_params_are_resolved(text, key, expected) -> None:
  args = resolve(["--quantize-params", text])
  assert args.quantize_fields[key] == expected
  if key == "exclude_layers":
    assert args.quantize_exclude_layers == expected


def test_quantize_params_reject_unknown_keys_and_bad_values() -> None:
  with pytest.raises(ValueError, match="Unknown --quantize-config keys \\['nope'\\]"):
    resolve(["--quantize-params", "nope=1"])
  with pytest.raises(ValueError, match="Invalid --quantize-config 'regional_quantize=maybe'"):
    resolve(["--quantize-params", "regional_quantize=maybe"])
  with pytest.raises(ValueError, match="Invalid --quantize-config 'backend=nonsense'"):
    resolve(["--quantize-params", "backend=nonsense"])


def test_text_encoder_alone_only_quantizes_the_text_encoder() -> None:
  args = resolve(["--quantize-params", "text_encoder=bitsandbytes_4bit"])
  assert args.quantize is False
  assert args.quantize_type is None
  assert args.quantize_fields["text_encoder"] == "bitsandbytes_4bit"
  # The text encoder config is built with a `quant_type` override while `args.quantize_type`
  # is None.
  args = resolve(["--quantize-params", "text_encoder=int8_per_row"])
  config = cli_utils.build_quantize_config(args,
                                           quant_type="int8_per_row",
                                           svdq_kwargs=None,
                                           fp8_fused_mlp=False,
                                           fp4_fused_mlp=False)
  assert config.quant_type == "int8_per_row"
  assert config.svdq_kwargs is None


def test_text_encoder_exclusions_match_ray_and_local_paths() -> None:
  """The DiT-only `mod` pattern must not exclude every Qwen3-VL `model.*` layer."""
  from cache_dit.cli.optimize import _ray_text_encoder_quantize_config
  from cache_dit.cli.quantize import _text_encoder_exclude_layers

  args = resolve(["--quantize-params", "text_encoder=float8_weight_only"])
  config = _ray_text_encoder_quantize_config(args)
  assert config.exclude_layers == _text_encoder_exclude_layers()
  assert "mod" not in config.exclude_layers


def test_empty_quantize_params_is_rejected() -> None:
  # The flag is the switch now, so an empty shell variable must not silently skip quantization.
  for empty in ("", " "):
    with pytest.raises(SystemExit):
      parser.parse_args(["--quantize-params", empty])


def test_text_encoder_param() -> None:
  args = resolve(["--quantize-params", "quant_type=float8_per_row,text_encoder=true"])
  assert args.quantize is True
  assert args.quantize_fields["text_encoder"] == "float8_per_row"
  args = resolve(["--quantize-params", "text_encoder=int8_per_row"])
  assert args.quantize_fields["text_encoder"] == "int8_per_row"
  args = resolve(["--quantize-params", "text_encoder=nvfp4_weight_only"])
  assert args.quantize_fields["text_encoder"] == "nvfp4_weight_only"
  with pytest.raises(ValueError, match="'text_encoder=true' needs a transformer quant_type"):
    resolve(["--quantize-params", "text_encoder=true"])
  with pytest.raises(ValueError, match="Invalid --quantize-config 'text_encoder=nvfp4'"):
    resolve(["--quantize-params", "text_encoder=nvfp4"])


def test_svdq_params_require_an_svdq_type_and_known_keys() -> None:
  with pytest.raises(ValueError, match="--svdq-config requires an svdq_\\* quant_type"):
    resolve(["--svdq-params", "smooth_strategy=few_shot"])
  with pytest.raises(ValueError, match="Unknown --svdq-config keys \\['nope'\\]"):
    resolve([*SVDQ, "nope=1"])


def test_svdq_params_are_resolved() -> None:
  kwargs = resolve([
    *SVDQ,
    "runtime_kernel=auto,lora_layout=none,few_shot_steps=none,streaming=false,svd_refine_iters=2",
    "--offload-config",
    "svdq,max_inflight_prefetch_bytes=8GiB",
  ]).svdq_kwargs
  assert kwargs["runtime_kernel"] is None
  assert kwargs["lora_layout"] is None
  assert kwargs["max_inflight_prefetch_bytes"] == 8 * 1024 ** 3
  assert kwargs["few_shot_steps"] is None
  assert kwargs["streaming"] is False
  assert kwargs["svd_refine_iters"] == 2


def test_svdq_params_bad_values_fail_at_postprocess() -> None:
  with pytest.raises(ValueError, match="Invalid --svdq-config 'few_shot_steps=abc'"):
    resolve([*SVDQ, "few_shot_steps=abc"])
  with pytest.raises(ValueError, match="few_shot_relax_strategy"):
    resolve([*SVDQ, "few_shot_relax_strategy=nope"])


def test_svdq_layerwise_uses_unified_offload_defaults_and_overrides() -> None:
  kwargs = resolve(["--quantize-params", "quant_type=svdq_int4_r32_dq", "--offload-config",
                    "svdq"]).svdq_kwargs
  assert kwargs["layerwise_offload"] is True
  assert kwargs["async_transfer"] is True
  assert kwargs["transfer_buckets"] == 4
  kwargs = resolve([
    "--quantize-params", "quant_type=svdq_int4_r32_dq", "--offload-config",
    "svdq,async_transfer=false,transfer_buckets=2"
  ]).svdq_kwargs
  assert kwargs["async_transfer"] is False
  assert kwargs["transfer_buckets"] == 2


def test_svdq_cli_derivations_and_explicit_keys_win() -> None:

  def kwargs(extra, offload=None):
    argv = [*SVDQ, extra, "--compile"]
    if offload is not None:
      argv.extend(["--offload-config", offload])
    return resolve(argv).svdq_kwargs

  assert kwargs("smooth_strategy=few_shot")["few_shot_auto_compile"] is True
  assert kwargs(
    "smooth_strategy=few_shot,few_shot_auto_compile=false")["few_shot_auto_compile"] is False
  few_shot_offload = kwargs("smooth_strategy=few_shot", "svdq")
  assert few_shot_offload["offload_quantized_layers_to_cpu"] is True
  assert few_shot_offload["defer_move_to_execution_device"] is True
  assert kwargs(
    "smooth_strategy=few_shot",
    "svdq,defer_move_to_execution_device=false")["defer_move_to_execution_device"] is False


def test_build_quantize_config_uses_the_resolved_options() -> None:
  args = resolve([
    "--quantize-params",
    "quant_type=svdq_int4_r32_dq,exclude_layers=adaln_proj,regional_quantize=false,verbose=true",
    "--svdq-params",
    "smooth_strategy=few_shot,few_shot_relax_factor=2.0",
  ])
  config = cli_utils.build_quantize_config(args)
  assert config.quant_type == "svdq_int4_r32_dq"
  assert config.backend == QuantizeBackend.CACHE_DIT
  assert config.regional_quantize is False
  assert config.verbose is True
  assert config.exclude_layers[-1] == "adaln_proj"
  assert config.get_svdq_kwargs()["smooth_strategy"] == "few_shot"
  assert config.get_svdq_kwargs()["few_shot_relax_factor"] == 2.0


@pytest.mark.parametrize(
  "flag",
  [
    "--quantize",
    "--q",
    "--svdq-nvfp4-r32-dq",
    "--svdq-r32",
    "--float8",
    "--float8-per-tensor",
    "--nvfp4",
    "--mxfp4",
    "--quantize-type",
    "--q-type",
    "--quantize-backend",
    "--disable-regional-quantize",
    "--quantize-exclude-layers",
    "--disable-per-tensor-fallback",
    "--quantize-text-encoder",
    "--quantize-text-type",
    "--quantize-controlnet",
    "--quantize-verbose",
    "--svdq-smooth-strategy",
    "--svdq-runtime",
    "--svdq-lora-layout",
    "--svdq-few-shot-steps",
    "--svdq-layerwise-offload",
    "--svdq-layerwise-async-transfer",
    "--svdq-fused-mlp",
    "--fp8-fused-mlp",
    "--fp4-fused-mlp",
  ],
)
def test_removed_quantization_flags_are_rejected(flag) -> None:
  with pytest.raises(SystemExit):
    parser.parse_args([flag])


def test_quantize_config_precision_plan_rejects_bf16_and_empty_keys_in_python_api() -> None:
  from cache_dit import QuantizeConfig

  with pytest.raises(ValueError, match="bf16"):
    QuantizeConfig(quant_type="float8_per_row", precision_plan={"attn.to_q": "bf16"})
  with pytest.raises(ValueError, match="precision_plan"):
    QuantizeConfig(quant_type="float8_per_row", precision_plan={" ": "float8_per_row"})
  cfg = QuantizeConfig(quant_type="float8_per_row",
                       precision_plan={"attn.to_q": "float8_weight_only"})
  assert cfg.precision_plan == {"attn.to_q": "float8_weight_only"}


def test_quantize_config_auto_precision_gradient_cli_rejection(monkeypatch: pytest.MonkeyPatch,
                                                               tmp_path) -> None:
  from cache_dit.cli.quantize import build_quantize_config

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  for bad, match in (
    ("nvfp4,cache_dit,auto_precision=policy=gradient", "policy='gradient'"),
    ("nvfp4,cache_dit,auto_precision=gradient_steps=2", "Python-only"),
    ("nvfp4,cache_dit,auto_precision=gradient_consistency=error", "Python-only"),
    ("nvfp4,cache_dit,auto_precision=gradient_max_host_bytes=1024", "Python-only"),
    ("nvfp4,cache_dit,auto_precision=gradient_max_device_bytes=1024", "Python-only"),
    ("nvfp4,cache_dit,auto_precision=allocator=density+gradient_steps=2", "Python-only"),
    ({
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "policy": "gradient"
      },
    }, "policy='gradient'"),
    ({
      "quant_type": "nvfp4",
      "backend": "cache_dit",
      "auto_precision": {
        "gradient_steps": 2
      },
    }, "Python-only"),
  ):
    with pytest.raises(ValueError, match=match):
      if isinstance(bad, dict):
        from cache_dit.config_specs import _auto_precision

        _auto_precision(bad["auto_precision"])
      else:
        build_quantize_config(resolve(["--quantize-config", bad]))
  fixed = build_quantize_config(
    resolve([
      "--quantize-config",
      "nvfp4,cache_dit,auto_precision=policy=fixed_role+high_quant_type=bf16",
    ]))
  assert fixed.get_auto_precision()["policy"] == "fixed_role"
  assert "gradient_steps" not in fixed.get_auto_precision()
  with pytest.raises(ValueError, match="requires policy='observer'"):
    build_quantize_config(
      resolve([
        "--quantize-config",
        "nvfp4,cache_dit,auto_precision=policy=fixed_role+allocator=density",
      ]))


# On CPU-only runners the compiled extension / torchao are unavailable, so QuantizeConfig's
# construction-time platform gate rejects config-only test fixtures. Treat those backends as
# supported on CPU only; real GPU runs always take the passthrough branch.
def _mock_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch

  if torch.cuda.is_available():
    return
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


@pytest.fixture(autouse=True)
def _mock_quant_backend_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  _mock_platform_support(monkeypatch)


def _load_tp_fallback_helper():
  import cache_dit.quantization.torchao_tp_fallback as helper

  return helper


def test_tp_rowwise_additions_skips_layers_already_in_target() -> None:
  helper = _load_tp_fallback_helper()
  assert helper.compute_tp_rowwise_additions(["a", "b", "c"], ["b"]) == ("a", "c")
  assert helper.compute_tp_rowwise_additions(["a", "b", "a", "c"], []) == ("a", "b", "c")
  assert helper.compute_tp_rowwise_additions(["a", "b"], ["a", "b"]) == ()
  assert helper.compute_tp_rowwise_additions([], ["a"]) == ()


def test_tp_rowwise_fallback_report_extracts_only_new_layers() -> None:
  helper = _load_tp_fallback_helper()
  report = helper.build_tp_rowwise_guard_report(
    rowwise_layers=["r1", "r2", "r3"],
    fallback_layers_before=["user_fb"],
    exclude_layers_before=["user_ex"],
    per_tensor_fallback=True,
  )
  assert report.target_kind == "fallback"
  assert report.added_layers == ("r1", "r2", "r3")
  assert report.metadata_attr == "_torchao_tp_rowwise_fallback_layers"
  message = report.warning_message
  assert message is not None and "\n" not in message
  assert "3 rowwise layer(s)" in message
  assert "per_tensor_fallback=True" in message
  assert "r1, r2, r3" in message
  assert "per_tensor_fallback=False" in message
  assert "CACHE_DIT_DISABLE_EXCLUDE_FOR_QUANTIZE_AFTER_TP=1" in message
  assert "user_fb" not in message and "user_ex" not in message


def test_tp_rowwise_exclude_report_extracts_only_new_layers() -> None:
  helper = _load_tp_fallback_helper()
  report = helper.build_tp_rowwise_guard_report(
    rowwise_layers=["user_ex", "r1", "r2"],
    fallback_layers_before=[],
    exclude_layers_before=["user_ex"],
    per_tensor_fallback=False,
  )
  assert report.target_kind == "exclude"
  assert report.added_layers == ("r1", "r2")
  assert report.metadata_attr == "_torchao_tp_rowwise_extra_excluded_layers"
  message = report.warning_message
  assert message is not None
  assert "2 rowwise layer(s)" in message
  assert "exclude_layers" in message and "BF16" in message
  assert "per_tensor_fallback=False" in message
  assert "per_tensor_fallback=True" in message
  assert "CACHE_DIT_DISABLE_EXCLUDE_FOR_QUANTIZE_AFTER_TP=1" in message
  assert "user_ex" not in message


def test_tp_rowwise_report_warns_only_when_new_layers_added() -> None:
  helper = _load_tp_fallback_helper()
  no_new = helper.build_tp_rowwise_guard_report(
    rowwise_layers=["r1", "r2"],
    fallback_layers_before=["user_fb"],
    exclude_layers_before=["r1", "r2"],
    per_tensor_fallback=False,
  )
  assert no_new.target_kind == "exclude"
  assert no_new.added_layers == ()
  assert no_new.warning_message is None
  assert no_new.metadata_attr is None
  empty = helper.build_tp_rowwise_guard_report(rowwise_layers=[],
                                               fallback_layers_before=[],
                                               exclude_layers_before=[],
                                               per_tensor_fallback=True)
  assert empty.target_kind == ""
  assert empty.added_layers == ()
  assert empty.warning_message is None and empty.metadata_attr is None
  disabled = helper.build_tp_rowwise_guard_report(rowwise_layers=["r1"],
                                                  fallback_layers_before=[],
                                                  exclude_layers_before=[],
                                                  per_tensor_fallback=True,
                                                  guard_disabled=True)
  assert disabled.target_kind == ""
  assert disabled.added_layers == ()
  assert disabled.warning_message is None and disabled.metadata_attr is None


def test_tp_rowwise_warning_lists_first_five_examples_in_order() -> None:
  helper = _load_tp_fallback_helper()
  report = helper.build_tp_rowwise_guard_report(
    rowwise_layers=["r1", "r2", "r3", "r4", "r5", "r6", "r7"],
    fallback_layers_before=[],
    exclude_layers_before=[],
    per_tensor_fallback=True,
  )
  message = report.warning_message
  assert message is not None
  assert "7 rowwise layer(s)" in message
  assert "r1, r2, r3, r4, r5, ... (+2 more)" in message
  assert "r6" not in message and "r7" not in message


def test_tp_rowwise_warning_text_mentions_env_and_switch() -> None:
  helper = _load_tp_fallback_helper()
  fallback_msg = helper.format_tp_rowwise_guard_warning(["a"], per_tensor_fallback=True)
  exclude_msg = helper.format_tp_rowwise_guard_warning(["a"], per_tensor_fallback=False)
  for msg in (fallback_msg, exclude_msg):
    assert "\n" not in msg
    assert helper.TP_ROWWISE_GUARD_DISABLE_ENV in msg
    assert "CACHE_DIT_DISABLE_EXCLUDE_FOR_QUANTIZE_AFTER_TP=1" in msg
    assert "1 rowwise layer(s)" in msg
  assert "float8_per_tensor" in fallback_msg
  assert "fallback_layers" in fallback_msg
  assert "Set per_tensor_fallback=False" in fallback_msg
  assert "float8_per_tensor" in exclude_msg
  assert "exclude_layers" in exclude_msg
  assert "Set per_tensor_fallback=True" in exclude_msg


def test_tp_rowwise_report_preserves_append_target_selection() -> None:
  helper = _load_tp_fallback_helper()
  fallback = helper.build_tp_rowwise_guard_report(
    rowwise_layers=["shared", "new_row"],
    fallback_layers_before=["shared"],
    exclude_layers_before=["shared", "new_row"],
    per_tensor_fallback=True,
  )
  assert fallback.target_kind == "fallback"
  assert fallback.added_layers == ("new_row", )
  assert fallback.metadata_attr == helper.TP_ROWWISE_FALLBACK_ATTR
  exclude = helper.build_tp_rowwise_guard_report(
    rowwise_layers=["shared", "new_row"],
    fallback_layers_before=["shared", "new_row"],
    exclude_layers_before=["shared"],
    per_tensor_fallback=False,
  )
  assert exclude.target_kind == "exclude"
  assert exclude.added_layers == ("new_row", )
  assert exclude.metadata_attr == helper.TP_ROWWISE_EXTRA_EXCLUDED_ATTR


def test_tp_rowwise_metadata_attr_names() -> None:
  helper = _load_tp_fallback_helper()
  assert helper.TP_ROWWISE_FALLBACK_ATTR == "_torchao_tp_rowwise_fallback_layers"
  assert helper.TP_ROWWISE_EXTRA_EXCLUDED_ATTR == "_torchao_tp_rowwise_extra_excluded_layers"
  assert helper.TP_ROWWISE_GUARD_DISABLE_ENV == "CACHE_DIT_DISABLE_EXCLUDE_FOR_QUANTIZE_AFTER_TP"
  for attr in (helper.TP_ROWWISE_FALLBACK_ATTR, helper.TP_ROWWISE_EXTRA_EXCLUDED_ATTR):
    assert attr.startswith("_")
