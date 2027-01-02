"""CLI coverage for `--parallel-config`."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cache_dit.cli import optimize, parallel
from cache_dit.cli import utils as cli_utils

parser = cli_utils.get_args(parse=False)


def resolve(argv):
  return cli_utils.maybe_postprocess_args(parser.parse_args(argv))


@pytest.mark.parametrize("text, expected", [
  ("ulysses=2,ring=1,tp=1", ("ulysses", ("ulysses", ), {
    "ulysses": 2,
    "ring": 1,
    "tp": 1
  })),
  ("ulysses=2", ("ulysses", ("ulysses", ), {
    "ulysses": 2,
    "ring": 1,
    "tp": 1
  })),
  ("ulysses=1", ("ulysses", ("ulysses", ), {
    "ulysses": 1,
    "ring": 1,
    "tp": 1
  })),
  ("tp=1", ("tp", ("tp", ), {
    "ulysses": 1,
    "ring": 1,
    "tp": 1
  })),
  ("ring=4", ("ring", ("ring", ), {
    "ulysses": 1,
    "ring": 4,
    "tp": 1
  })),
  ("ulysses=2,ring=2", ("usp", ("ulysses", "ring"), {
    "ulysses": 2,
    "ring": 2,
    "tp": 1
  })),
  ("ulysses=2,tp=2", ("ulysses_tp", ("ulysses", "tp"), {
    "ulysses": 2,
    "ring": 1,
    "tp": 2
  })),
  ("ring=2,tp=2", ("ring_tp", ("ring", "tp"), {
    "ulysses": 1,
    "ring": 2,
    "tp": 2
  })),
  ("ulysses=2,ring=2,tp=2", ("usp_tp", ("ulysses", "ring", "tp"), {
    "ulysses": 2,
    "ring": 2,
    "tp": 2
  })),
])
def test_degrees_name_the_parallelism_type(text, expected) -> None:
  args = resolve(["--parallel-params", text])
  assert (args.parallel_type, args.parallel_axes, args.parallel_degrees) == expected


def test_default_is_no_parallelism() -> None:
  args = resolve([])
  assert args.parallel_type is None
  assert args.parallel_axes == ()
  assert (args.parallel_vae, args.parallel_text_encoder, args.parallel_controlnet) == (False, ) * 3
  assert args.local_weight_shards is False
  assert args.tp_overlap is False
  assert (args.ulysses_anything, args.ulysses_async) == (False, False)
  assert (args.ring_rotate_method, args.ring_no_convert_to_fp32) == ("p2p", False)


def test_components_and_options() -> None:
  args = resolve([
    "--parallel-params", "ulysses=4,vae=true,text=true,controlnet=true,uaa=true,uaqkv=true,"
    "rotate=allgather,ring_convert_to_fp32=false"
  ])
  assert args.parallel_type == "ulysses"
  assert (args.parallel_vae, args.parallel_text_encoder, args.parallel_controlnet) == (True, ) * 3
  assert (args.ulysses_anything, args.ulysses_async) == (True, True)
  assert (args.ring_rotate_method, args.ring_no_convert_to_fp32) == ("allgather", True)


def test_degrees_must_multiply_to_the_world_size(monkeypatch) -> None:
  monkeypatch.setenv("WORLD_SIZE", "4")
  assert resolve(["--parallel-params", "ulysses=2,ring=2"]).parallel_type == "usp"
  with pytest.raises(ValueError, match=r"multiply to 8, which must equal the world size 4"):
    resolve(["--parallel-params", "ulysses=2,tp=4"])
  # Without torchrun the check runs where the groups are built, not here.
  monkeypatch.delenv("WORLD_SIZE")
  assert resolve(["--parallel-params", "ulysses=2,tp=4"]).parallel_type == "ulysses_tp"


def test_components_without_degrees_do_not_enable_parallel_groups() -> None:
  args = resolve(["--parallel-params", "vae=true"])
  assert (args.parallel_type, args.parallel_vae) == (None, True)


def test_cfg_degree_lives_in_parallel_config(monkeypatch) -> None:
  # `cfg` is an orthogonal degree: it must not become a `parallel_type`
  # axis, but it must multiply the world-size check and reach the
  # internal `cfg_parallel_size` attribute.
  monkeypatch.setenv("WORLD_SIZE", "4")
  args = resolve(["--parallel-config", "cfg=2,tp=2"])
  assert args.parallel_type == "tp"
  assert args.parallel_degrees == {"ulysses": 1, "ring": 1, "tp": 2}
  assert args.cfg_parallel_size == 2
  monkeypatch.setenv("WORLD_SIZE", "2")
  args = resolve(["--parallel-config", "cfg_size=2"])
  assert args.parallel_type is None
  assert args.cfg_parallel_size == 2


def test_cfg_degree_rejects_invalid_values() -> None:
  for text in ("cfg=3", "cfg=0", "cfg=2,cfg_size=2"):
    with pytest.raises(ValueError):
      resolve(["--parallel-config", text])


def test_launch_config_parallel_section_supports_cfg() -> None:
  from cache_dit.launch_config import load_launch_config

  parallelism_config = load_launch_config({
    "parallel": {
      "cfg": 2
    }
  }).cache_kwargs()["parallelism_config"]
  assert parallelism_config.cfg_size == 2
  assert parallelism_config._get_world_size() == 2
  alias_config = load_launch_config({
    "parallel": {
      "cfg_size": 2,
      "tp": 2
    }
  }).cache_kwargs()["parallelism_config"]
  assert alias_config.cfg_size == 2 and alias_config.tp_size == 2
  assert alias_config._get_world_size() == 4


def test_cfg_cli_conflicts_with_config_cfg_size() -> None:
  from cache_dit import ParallelismConfig
  from cache_dit.cli.parallel import _validate_cfg_parallel_args

  with pytest.raises(ValueError, match="conflicts with the supplied"):
    _validate_cfg_parallel_args(SimpleNamespace(cfg_parallel_size=2), ParallelismConfig(tp_size=2))


def test_launch_yaml_cfg_flows_through_cli_resolution(tmp_path, monkeypatch) -> None:
  from cache_dit.cli.entrypoint import get_args, maybe_postprocess_args

  launch = tmp_path / "launch.yaml"
  launch.write_text("parallel:\n  cfg: 2\n")
  monkeypatch.setenv("WORLD_SIZE", "2")
  args = maybe_postprocess_args(get_args(parse=False).parse_args(["--launch-config", str(launch)]))
  assert args.cfg_parallel_size == 2
  assert args.parallel_type is None
  monkeypatch.setenv("WORLD_SIZE", "1")
  with pytest.raises(ValueError, match="world size"):
    maybe_postprocess_args(get_args(parse=False).parse_args(["--launch-config", str(launch)]))


def test_local_weight_shards_reaches_core_config(monkeypatch) -> None:
  import torch

  args = resolve(["--parallel-config", "ulysses=2,text=true,local_weight_shards=true"])
  monkeypatch.setattr(optimize.dist, "is_initialized", lambda: True)
  monkeypatch.setattr(optimize.dist, "get_world_size", lambda: 2)
  text_encoder = torch.nn.Module()
  text_encoder._cache_dit_text_encoder = True
  pipe = SimpleNamespace(text_encoder=text_encoder)
  enable_cache = Mock(side_effect=RuntimeError("stop at Core API"))
  monkeypatch.setattr(optimize, "enable_cache", enable_cache)
  with pytest.raises(RuntimeError, match="stop at Core API"):
    optimize.maybe_apply_optimization(args, pipe)

  config = enable_cache.call_args.kwargs["parallelism_config"]
  assert config.local_weight_shards is True
  assert (config.ulysses_size, config.tp_size) == (2, None)
  assert config.extra_parallel_modules == [pipe.text_encoder]


def test_launch_config_parallel_section_supports_local_weight_shards() -> None:
  from cache_dit.launch_config import load_launch_config

  config = load_launch_config({"parallel": {"tp": 2, "local_weight_shards": True}})
  parallelism_config = config.cache_kwargs()["parallelism_config"]
  assert parallelism_config.local_weight_shards is True
  assert parallelism_config.tp_size == 2

  ov_config = load_launch_config({
    "parallel": {
      "tp": 2,
      "tp_overlap": True
    }
  }).cache_kwargs()["parallelism_config"]
  assert ov_config.tp_overlap is True and ov_config.tp_size == 2
  with pytest.raises(ValueError, match="requires tensor parallelism with tp_size in"):
    load_launch_config({"parallel": {"tp_overlap": True}}).cache_kwargs()
  with pytest.raises(ValueError, match="requires tp_size=2, got tp_size=4"):
    load_launch_config({
      "parallel": {
        "tp": 4,
        "tp_overlap": True,
        "tp_sequence_parallel": True
      },
    })
  with pytest.raises(ValueError, match="offload type"):
    load_launch_config({
      "parallel": {
        "tp": 2,
        "tp_sequence_parallel": True
      },
      "offload": {
        "type": "layerwise"
      },
    })


def test_local_weight_shards_is_rejected_by_the_ray_executor() -> None:
  args = parser.parse_args(["--parallel-config", "tp=2,local_weight_shards=true"])
  args.executor = "ray"
  with pytest.raises(ValueError, match="Ray serve executor"):
    cli_utils.maybe_postprocess_args(args)


def test_local_weight_shards_is_rejected_before_ray_serve_starts() -> None:
  args = resolve(["--parallel-config", "tp=2,local_weight_shards=true"])
  args.executor = "ray"
  with pytest.raises(ValueError, match="parallel-config local_weight_shards=true"):
    optimize._validate_ray_flags(args, SimpleNamespace())


def test_tp_overlap_cli_native_and_ray_forwarding(monkeypatch) -> None:
  # Config-only CPU test: no kernel launches; the negative capability branch is covered by
  # tests/quantization/test_mxfp4.py.
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr("cache_dit.kernels.cuda_ext_is_available", lambda: True)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  for text, expected in (
    ("tp=2,tp_overlap=false", False),
    ("tp=2,tp_overlap=true", True),
    ("tp=4,tp_overlap=true", True),
    ("tp=8,tp_overlap=true", True),
    ("ulysses=2,tp=2,tp_overlap=true", True),
  ):
    assert resolve(["--parallel-config", text]).tp_overlap is expected

  for argv, pat in (
    (["--parallel-config", "tp=2,tp_overlap=true", "--quantize-config",
      "bitsandbytes_4bit"], "bitsandbytes 4-bit"),
    (["--parallel-config",
      "tp=4,tp_overlap=true,tp_sequence_parallel=true"], "requires tp_size=2, got tp_size=4"),
    ([
      "--parallel-config", "tp=2,tp_sequence_parallel=true", "--quantize-config",
      "bitsandbytes_4bit"
    ], "bitsandbytes 4-bit"),
    ([
      "--parallel-config", "tp=2,tp_sequence_parallel=true", "--quantize-config",
      "float8_per_tensor"
    ], "float8_per_tensor"),
    ([
      "--parallel-config", "tp=2,tp_sequence_parallel=true,tp_overlap=true", "--quantize-config",
      "svdq_nvfp4_r32_dq"
    ], "not yet supported"),
    ([
      "--parallel-config", "tp=2,tp_overlap=true", "--quantize-config", "svdq_nvfp4_r32_dq",
      "--svdq-config", "smooth_strategy=FEW_SHOT"
    ], "few_shot"),
    ([
      "--parallel-config", "tp=2,tp_overlap=true", "--quantize-config", "svdq_fp8_r32_dq",
      "--svdq-config", "smooth_strategy=few_shot", "--offload-config", "type=svdq"
    ], "offload type"),
    ([
      "--parallel-config", "ulysses=2,ulysses_head_chunk=true", "--compile-config",
      "transformer,cuda_graph=true"
    ], "cuda_graph=True"),
  ):
    with pytest.raises(ValueError, match=pat):
      resolve(argv)
  # SVDQ W8A8/FP8 supports TP-SP + tp_overlap and few_shot deferred tp_overlap binding.
  svdq_sp_ov = resolve([
    "--parallel-config",
    "tp=2,tp_sequence_parallel=true,tp_overlap=true",
    "--quantize-config",
    "svdq_fp8_r32_dq",
    "--svdq-config",
    "smooth_strategy=FEW_SHOT",
  ])
  assert svdq_sp_ov.tp_sequence_parallel is True and svdq_sp_ov.tp_overlap is True
  # Explicit G=1 delegates to standard Ulysses and remains compatible with cuda_graph=True.
  g1_cg = resolve([
    "--parallel-config",
    "ulysses=2,ulysses_head_chunk=true,ulysses_head_chunk_groups=1",
    "--compile-config",
    "transformer,cuda_graph=true",
  ])
  assert g1_cg.ulysses_head_chunk is True and g1_cg.cuda_graph is True

  from cache_dit.launch_config import load_launch_config
  for payload, pat in (
    ({
      "parallel": {
        "ulysses": 2,
        "ulysses_head_chunk": True
      },
      "compile": {
        "components": ["transformer"],
        "cuda_graph": True
      },
    }, "cuda_graph=True"),
    ({
      "parallel": {
        "tp": 2,
        "tp_overlap": True
      },
      "quantize": {
        "quant_type": "svdq_nvfp4_r32_dq"
      },
      "svdq": {
        "smooth_strategy": "few_shot"
      },
    }, "few_shot"),
    ({
      "parallel": {
        "tp": 2,
        "tp_overlap": True
      },
      "quantize": {
        "quant_type": "svdq_fp8_r32_dq"
      },
      "svdq": {
        "smooth_strategy": "few_shot"
      },
      "offload": {
        "type": "svdq"
      },
    }, "offload type"),
  ):
    with pytest.raises(ValueError, match=pat):
      load_launch_config(payload)
  assert load_launch_config({
    "parallel": {
      "tp": 2,
      "tp_sequence_parallel": True,
      "tp_overlap": True
    },
    "quantize": {
      "quant_type": "svdq_fp8_r32_dq"
    },
    "svdq": {
      "smooth_strategy": "few_shot"
    },
  }).parallel["tp_overlap"] is True

  sea_sp_args = resolve(
    ["--parallel-config", "tp=2,tp_sequence_parallel=true", "--cache-config", "seacache=true"])
  assert sea_sp_args.tp_sequence_parallel is True and sea_sp_args.seacache is True

  import torch
  from cache_dit import ParallelismConfig, QuantizeConfig, enable_cache as ec

  for kwargs, pat in (
    (dict(tp_size=4, tp_sequence_parallel=True, tp_overlap=True), "requires tp_size=2"),
    (dict(tp_size=2, ulysses_async=True), "ulysses_size > 1"),
    (dict(tp_size=2, tp_sequence_parallel=True, ulysses_size=2,
          ulysses_async=True), "ulysses_head_chunk"),
    (dict(tp_size=2, tp_overlap=True, ray_offload_type="layerwise"), "offload type"),
    (dict(tp_size=2, tp_sequence_parallel=True, ray_offload_type="layerwise"), "offload type"),
  ):
    with pytest.raises(ValueError, match=pat):
      ParallelismConfig(**kwargs)
  sp_cfg = ParallelismConfig(tp_size=2, tp_sequence_parallel=True)
  q_pt = QuantizeConfig(quant_type="float8_per_tensor")
  par_tr = torch.nn.Linear(4, 4)
  par_tr._parallelism_config = sp_cfg
  for target, kw in ((torch.nn.Linear(4, 4), dict(parallelism_config=sp_cfg)), (par_tr, {})):
    with pytest.raises(ValueError, match="float8_per_tensor"):
      ec(target, quantize_config=q_pt, **kw)
  ov_cfg = ParallelismConfig(tp_size=2, tp_overlap=True)
  sp_ov_cfg = ParallelismConfig(tp_size=2, tp_sequence_parallel=True, tp_overlap=True)
  q_fs_fp8 = QuantizeConfig(quant_type="svdq_fp8_r32_dq",
                            svdq_kwargs={"smooth_strategy": "few_shot"})
  q_fs_fp4 = QuantizeConfig(quant_type="svdq_nvfp4_r32_dq",
                            svdq_kwargs={"smooth_strategy": "few_shot"})
  q_fs_off = QuantizeConfig(quant_type="svdq_nvfp4_r32_dq", svdq_kwargs={"layerwise_offload": True})
  pending_tr = torch.nn.Linear(4, 4)
  pending_tr._svdq_pending_quantization = True
  for target, p_cfg, q_cfg, pat in (
    (torch.nn.Linear(4, 4), ov_cfg, q_fs_fp4, "few_shot"),
    (torch.nn.Linear(4, 4), sp_ov_cfg, q_fs_fp4, "not yet supported"),
    (torch.nn.Linear(4, 4), ov_cfg, q_fs_off, "offload type"),
    (pending_tr, ov_cfg, None, "few_shot"),
  ):
    with pytest.raises(ValueError, match=pat):
      ec(target, parallelism_config=p_cfg, quantize_config=q_cfg)
  from cache_dit.caching.cache_interface import _validate_tp_quantize_configs
  _validate_tp_quantize_configs(torch.nn.Linear(4, 4), sp_ov_cfg, q_fs_fp8)
  materialized_tr = torch.nn.Linear(4, 4)
  materialized_tr._quantize_config = q_fs_fp4
  _validate_tp_quantize_configs(materialized_tr, ov_cfg, None)

  # Native executor forwards tp_overlap=True and unifies quantize_config inside enable_cache.
  args = resolve(["--parallel-config", "tp=2,tp_overlap=true"])
  monkeypatch.setattr(optimize.dist, "is_initialized", lambda: True)
  monkeypatch.setattr(optimize.dist, "get_world_size", lambda: 2)
  enable_cache = Mock(side_effect=RuntimeError("stop at Core API"))
  monkeypatch.setattr(optimize, "enable_cache", enable_cache)
  with pytest.raises(RuntimeError, match="stop at Core API"):
    optimize.maybe_apply_optimization(args, SimpleNamespace())
  par_cfg = enable_cache.call_args.kwargs["parallelism_config"]
  assert par_cfg.tp_overlap is True and enable_cache.call_args.kwargs["quantize_config"] is None

  # Transformer quantization forwards quantize_config to enable_cache and skips duplicate quantize.
  q_args = resolve([
    "--parallel-config",
    "tp=2,tp_overlap=true",
    "--quantize-config",
    "float8_per_row,backend=cache_dit",
  ])
  enable_cache.reset_mock()
  enable_cache.side_effect = lambda pipe, **_kw: pipe
  tf_quant = Mock()
  te_quant = Mock(side_effect=RuntimeError("stop after quantize"))
  monkeypatch.setattr(optimize, "maybe_quantize_transformer", tf_quant)
  monkeypatch.setattr(optimize, "maybe_quantize_text_encoder", te_quant)
  with pytest.raises(RuntimeError, match="stop after quantize"):
    optimize.maybe_apply_optimization(q_args, SimpleNamespace())
  assert enable_cache.call_args.kwargs["quantize_config"].quant_type == "float8_per_row"
  tf_quant.assert_not_called()
  te_quant.assert_called_once()
  enable_cache.side_effect = RuntimeError("stop at Core API")

  # Ray serve executor accepts tp_overlap=true and forwards it into ParallelismConfig(use_ray=True).
  ray_args = parser.parse_args(["--parallel-config", "tp=2,tp_overlap=true"])
  ray_args.executor = "ray"
  ray_args.ray_address = None
  ray_args.ray_runtime_env = None
  ray_args.ray_transfer_backend = "auto"
  ray_args = cli_utils.maybe_postprocess_args(ray_args)
  enable_cache.reset_mock()
  with pytest.raises(RuntimeError, match="stop at Core API"):
    optimize.maybe_apply_optimization(ray_args, SimpleNamespace())
  ray_cfg = enable_cache.call_args.kwargs["parallelism_config"]
  assert ray_cfg.use_ray is True and ray_cfg.tp_overlap is True and ray_cfg.tp_size == 2


def test_all_degrees_of_one_do_not_enable_parallel_groups(caplog, monkeypatch) -> None:
  monkeypatch.setattr(parallel.logger, "handlers", [caplog.handler])
  args = resolve(["--parallel-params", "ulysses=1,ring=1,tp=1"])
  assert args.parallel_type is None
  assert "parallelism is not enabled" in caplog.text


@pytest.mark.parametrize("text, message", [
  ("", "needs at least one"),
  ("ulysses", "Expected 'key=value' pairs"),
])
def test_syntax_errors_are_rejected_by_argparse(text, message, capsys) -> None:
  with pytest.raises(SystemExit):
    parser.parse_args(["--parallel-params", text])
  assert message in capsys.readouterr().err


@pytest.mark.parametrize("text, message", [
  ("ulysses=0", "expects an integer >= 1"),
  ("ulysses=2,uaa=true,ulysses_anything=false", "is given twice"),
  ("nope=1", "Unknown --parallel-config keys"),
  ("rotate=diag", "Invalid --parallel-config 'ring_rotate_method=diag'"),
  ("vae=maybe", "Invalid --parallel-config 'vae=maybe'"),
  ("tp=1,local_weight_shards=true", "requires tp > 1 or text=true"),
  ("text=true,local_weight_shards=true", "requires tp > 1 or text=true"),
  ("ulysses=2,local_weight_shards=true", "requires tp > 1 or text=true"),
  ("tp=2,tp_overlap=auto", "Invalid --parallel-config 'tp_overlap=auto'"),
  ("tp_overlap=true", "requires tp in"),
  ("tp=3,tp_overlap=true", "requires tp in"),
])
def test_bad_values_are_rejected(text, message) -> None:
  with pytest.raises(ValueError, match=message):
    resolve(["--parallel-params", text])


@pytest.mark.parametrize("flag", [
  "--parallel",
  "--parallel-type",
  "--parallel-vae",
  "--parallel-text",
  "--parallel-controlnet",
  "--ulysses-anything",
  "--uaa",
  "--ulysses-async",
  "--uaqkv",
  "--ring-rotate-method",
  "--rotate",
  "--ring-no-convert-to-fp32",
  "--no-fp32",
])
def test_removed_parallel_flags_are_rejected(flag) -> None:
  with pytest.raises(SystemExit):
    parser.parse_args([flag, "ulysses"])


def test_removed_cfg_parallel_size_flag_is_rejected() -> None:
  with pytest.raises(SystemExit):
    parser.parse_args(["--cfg-parallel-size", "2"])


def test_strify_reflects_the_ring_and_component_options() -> None:
  base = cli_utils.strify(resolve([]), {})
  assert cli_utils.strify(resolve(["--parallel-params", "ulysses=2"]), {}) == base
  assert cli_utils.strify(resolve(["--parallel-params", "ring=2,rotate=allgather"]),
                          {}).endswith("_rotated_allgather")
  assert cli_utils.strify(resolve(["--parallel-params", "ulysses=2,tp=2,vae=true"]),
                          {}).endswith("_VAEP")


def test_unregistered_pipeline_and_bare_adapter_transformer_discovery(monkeypatch) -> None:
  import torch
  from cache_dit import BlockAdapter, QuantizeConfig
  from cache_dit.caching import cache_interface
  from cache_dit.cli.quantize import prepare_cli_transformer_quantize_config

  # Config-only CPU test: no kernel launches; the negative capability branch is covered by
  # tests/quantization/test_mxfp4.py.
  monkeypatch.setattr("cache_dit.kernels.cuda_ext_is_available", lambda: True)
  pipe = SimpleNamespace(transformer_ref=torch.nn.Linear(4, 4), transformer_2=torch.nn.Linear(4, 4))
  seen: list[torch.nn.Module] = []
  monkeypatch.setattr(cache_interface, "is_pipeline", lambda obj: obj is pipe)
  monkeypatch.setattr(cache_interface.BlockAdapterRegister, "get_adapter", lambda *a, **kw: None)
  monkeypatch.setattr(cache_interface,
                      "quantize",
                      lambda mod, quantize_config=None: seen.append(mod) or mod)
  cache_interface._enable_cache_impl(pipe,
                                     quantize_config=QuantizeConfig(quant_type="float8_per_row",
                                                                    backend="cache_dit"))
  assert seen == [pipe.transformer_ref, pipe.transformer_2]

  prx_cls = type("PRXTransformer2DModel", (torch.nn.Module, ), {})
  t1, t2 = prx_cls(), prx_cls()
  q_args = resolve(["--quantize-config", "float8_per_row,backend=cache_dit"])
  assert prepare_cli_transformer_quantize_config(q_args, BlockAdapter(transformer=[t1, t2]))
  assert t1._repeated_blocks == ["PRXBlock"] and t2._repeated_blocks == ["PRXBlock"]


def test_legacy_dtensor_tp_rejects_svdq_few_shot_all_precisions(monkeypatch):
  import torch
  from cache_dit import ParallelismConfig, QuantizeConfig
  from cache_dit.caching.cache_interface import _validate_tp_quantize_configs
  from cache_dit.distributed.config import validate_tp_compatibility
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))

  legacy_tp = ParallelismConfig(tp_size=2)
  for quant_type in ("svdq_fp8_r32_dq", "svdq_nvfp4_r32_dq", "svdq_int4_r32_dq"):
    cfg = QuantizeConfig(quant_type=quant_type, svdq_kwargs={"smooth_strategy": "few_shot"})
    with pytest.raises(ValueError, match="few_shot"):
      _validate_tp_quantize_configs(torch.nn.Linear(4, 4), legacy_tp, cfg)
    with pytest.raises(ValueError, match="few_shot"):
      validate_tp_compatibility(tp_size=2, svdq_few_shot=True, quant_type=quant_type)

  # Online non-few_shot on legacy TP and native W8A8 few_shot remain allowed by this gate.
  online_cfg = QuantizeConfig(quant_type="svdq_nvfp4_r32_dq",
                              svdq_kwargs={"smooth_strategy": "identity"})
  _validate_tp_quantize_configs(torch.nn.Linear(4, 4), legacy_tp, online_cfg)
  native_w8a8_tp = ParallelismConfig(tp_size=2, tp_overlap=True)
  w8a8_fs = QuantizeConfig(quant_type="svdq_fp8_r32_dq",
                           svdq_kwargs={"smooth_strategy": "few_shot"})
  _validate_tp_quantize_configs(torch.nn.Linear(4, 4), native_w8a8_tp, w8a8_fs)


def test_ray_quantize_config_cloudpickle_preflight(monkeypatch, tmp_path):
  # `tests/ray` on sys.path exposes a namespace package named `ray` when the real ray is
  # absent; probing `ray.cloudpickle` skips on that phantom module instead of failing later.
  pytest.importorskip("ray.cloudpickle")
  import threading
  import torch
  from types import SimpleNamespace
  import cache_dit.ray as ray_pkg
  from cache_dit.caching.cache_interface import _enable_cache_with_ray_impl

  calls = []

  def _fake_enable(*args, **kwargs):
    calls.append(kwargs)
    return "ray_ok"

  monkeypatch.setattr(ray_pkg, "enable_ray_parallelism", _fake_enable)

  def _make_bad():
    lock = threading.Lock()
    return SimpleNamespace(
      calibrate_fn=lambda m: lock.acquire(),
      filter_fn=None,
      get_auto_precision=lambda: {},
    )

  with pytest.raises(ValueError, match="cloudpickle"):
    _enable_cache_with_ray_impl(torch.nn.Module(), quantize_config=_make_bad())
  assert calls == []

  missing_plan = SimpleNamespace(
    calibrate_fn=lambda m: None,
    filter_fn=None,
    get_auto_precision=lambda: {"plan_path": str(tmp_path / "missing_plan.json")},
  )
  with pytest.raises(ValueError, match="plan_path is not readable"):
    _enable_cache_with_ray_impl(torch.nn.Module(), quantize_config=missing_plan)
  assert calls == []

  good = SimpleNamespace(
    calibrate_fn=lambda m: None,
    filter_fn=None,
    get_auto_precision=lambda: {},
  )
  out = _enable_cache_with_ray_impl(torch.nn.Module(), quantize_config=good)
  assert out == "ray_ok" and len(calls) == 1
