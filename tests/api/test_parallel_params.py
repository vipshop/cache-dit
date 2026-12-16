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
  assert parallelism_config.local_weight_shards is True and parallelism_config.tp_size == 2

  ov_config = load_launch_config({
    "parallel": {
      "tp": 2,
      "tp_overlap": True
    }
  }).cache_kwargs()["parallelism_config"]
  assert ov_config.tp_overlap is True and ov_config.tp_size == 2

  nat_cfg = load_launch_config({
    "parallel": {
      "tp": 2,
      "tp_backend": "native",
      "tp_sequence_parallel": True,
      "tp_overlap": True,
    },
    "quantize": {
      "quant_type": "float8_per_row",
      "backend": "cache_dit",
    },
  }).cache_kwargs()["parallelism_config"]
  assert nat_cfg.tp_backend == "native" and nat_cfg.tp_sequence_parallel is True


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


@pytest.mark.parametrize("argv, pat", [
  (["--parallel-config", "tp=2,tp_sequence_parallel=true"], "tp_backend='native'"),
  (["--parallel-config", "ulysses=2,tp_backend=native"], "tp_size > 1"),
  (["--parallel-config", "tp=4,tp_backend=native,tp_overlap=true,tp_sequence_parallel=true"],
   "requires tp_size=2, got tp_size=4"),
  (["--parallel-config", "tp=2,tp_overlap=true", "--quantize-config", "bitsandbytes_4bit"],
   "bitsandbytes 4-bit"),
  (["--parallel-config", "tp=2,tp_backend=native", "--quantize-config", "bitsandbytes_4bit"],
   "bitsandbytes 4-bit"),
  (["--parallel-config", "tp=2,tp_backend=native,tp_sequence_parallel=true", "--quantize-config",
    "float8_per_tensor"], "float8_per_tensor"),
  (["--parallel-config", "tp=2,tp_backend=native", "--quantize-config", "svdq_fp8_r32_dq"],
   "SVDQuant"),
  (["--parallel-config", "tp=2,tp_overlap=true", "--quantize-config", "svdq_fp8_r32_dq",
    "--svdq-config", "smooth_strategy=FEW_SHOT"], "few_shot"),
  (["--parallel-config", "tp=2,tp_overlap=true", "--quantize-config", "svdq_fp8_r32_dq",
    "--svdq-config", "smooth_strategy=identity", "--offload-config", "type=svdq"], "offload type"),
  (["--parallel-config", "tp=2,tp_backend=native", "--quantize-config", "nvfp4"], "FP4/MXFP4"),
  (["--parallel-config", "tp=2,tp_backend=native", "--quantize-config", "mxfp4_weight_only"],
   "FP4/MXFP4"),
  (["--parallel-config", "tp=2,tp_backend=native", "--cache-config", "seacache=true"],
   "SeaCache/SoftCache"),
  (["--parallel-config", "tp=2,tp_backend=native", "--cache-config", "type=SoftCache"],
   "SeaCache/SoftCache"),
  (["--parallel-config", "tp=2,tp_backend=native", "--offload-config", "type=cpu_offload"],
   "offload type"),
])
def test_cli_tp_compatibility_rejects_invalid_combinations(argv: list[str], pat: str) -> None:
  with pytest.raises(ValueError, match=pat):
    resolve(argv)


@pytest.mark.parametrize("payload, pat", [
  ({"parallel": {"tp_backend": "native"}}, "tp_size > 1"),
  ({"parallel": {"tp_overlap": True}}, "tp_size in"),
  ({"parallel": {"tp": 2, "tp_sequence_parallel": True}}, "tp_backend='native'"),
  ({
    "parallel": {
      "tp": 4,
      "tp_backend": "native",
      "tp_overlap": True,
      "tp_sequence_parallel": True
    }
  }, "requires tp_size=2, got tp_size=4"),
  ({"parallel": {"tp": 2, "tp_backend": "native"}, "quantize": {"quant_type": "nvfp4"}},
   "FP4/MXFP4"),
  ({"parallel": {"tp": 2, "tp_backend": "native"}, "quantize": {"quant_type": "svdq_fp8_r32_dq"}},
   "SVDQuant"),
  ({"parallel": {"tp": 2, "tp_overlap": True}, "quantize": {"quant_type": "svdq_fp8_r32_dq"},
    "svdq": {"smooth_strategy": "few_shot"}}, "few_shot"),
  ({"parallel": {"tp": 2, "tp_backend": "native"}, "cache": {"type": "SeaCache"}},
   "SeaCache/SoftCache"),
  ({"parallel": {"tp": 2, "tp_backend": "native"}, "offload": {"type": "layerwise"}},
   "offload type"),
  ({"parallel": {"tp": 2, "tp_overlap": True}, "quantize": {"quant_type": "svdq_fp8_r32_dq"},
    "offload": {"type": "svdq"}}, "offload type"),
])
def test_launch_config_tp_compatibility_rejects_invalid_combinations(
  payload: dict,
  pat: str,
) -> None:
  from cache_dit.launch_config import load_launch_config

  with pytest.raises(ValueError, match=pat):
    load_launch_config(payload)


def test_core_api_and_direct_quantize_tp_compatibility_guards() -> None:
  import torch
  from cache_dit import DBCacheConfig, ParallelismConfig, ParamsModifier, QuantizeConfig
  from cache_dit import enable_cache, quantize
  from cache_dit.caching.cache_interface import _validate_tp_quantize_configs

  for kwargs, pat in (
    (dict(tp_size=2, tp_sequence_parallel=True), "tp_backend='native'"),
    (dict(ulysses_size=2, tp_backend="native"), "tp_size > 1"),
    (dict(tp_size=4, tp_backend="native", tp_sequence_parallel=True,
          tp_overlap=True), "requires tp_size=2"),
    (dict(tp_size=2, tp_backend="native", tp_sequence_parallel=True, ulysses_size=2,
          ulysses_async=True), "ulysses_head_chunk"),
    (dict(tp_size=2, tp_overlap=True, ray_offload_type="layerwise"), "offload type"),
    (dict(tp_size=2, tp_backend="native", ray_offload_type="layerwise"), "offload type"),
    (dict(tp_size=2, tp_backend="native", ray_offload_type="cpu_offload"), "offload type"),
  ):
    with pytest.raises(ValueError, match=pat):
      ParallelismConfig(**kwargs)

  sp_cfg = ParallelismConfig(tp_size=2, tp_backend="native", tp_sequence_parallel=True)
  ov_cfg = ParallelismConfig(tp_size=2, tp_overlap=True)
  ov_adaln = ParallelismConfig(tp_size=2, tp_overlap=True, ray_offload_type="adaln_host")
  q_pt = QuantizeConfig(quant_type="float8_per_tensor")
  q_fs = QuantizeConfig(quant_type="svdq_nvfp4_r32_dq", svdq_kwargs={"smooth_strategy": "few_shot"})
  q_off = QuantizeConfig(quant_type="svdq_nvfp4_r32_dq", svdq_kwargs={"layerwise_offload": True})
  q_plan_fp4 = QuantizeConfig(quant_type="float8_per_row", precision_plan={"fc": "nvfp4"})

  par_tr = torch.nn.Linear(4, 4)
  par_tr._parallelism_config = sp_cfg
  pending_tr = torch.nn.Linear(4, 4)
  pending_tr._svdq_pending_quantization = True
  for target, p_cfg, q_cfg, c_cfg, pm, pat in (
    (torch.nn.Linear(4, 4), sp_cfg, q_pt, None, None, "float8_per_tensor"),
    (par_tr, None, q_pt, None, None, "float8_per_tensor"),
    (torch.nn.Linear(4, 4), ov_cfg, q_fs, None, None, "few_shot"),
    (torch.nn.Linear(4, 4), sp_cfg, q_fs, None, None, "SVDQuant"),
    (torch.nn.Linear(4, 4), sp_cfg, QuantizeConfig(quant_type="nvfp4"), None, None, "FP4/MXFP4"),
    (torch.nn.Linear(4, 4), sp_cfg, q_plan_fp4, None, None, "FP4/MXFP4"),
    (torch.nn.Linear(4, 4), sp_cfg, None, DBCacheConfig(enable_seacache=True), None, "SeaCache"),
    (torch.nn.Linear(4, 4), sp_cfg, None, None,
     ParamsModifier(cache_config=DBCacheConfig(enable_seacache=True)), "SeaCache"),
    (torch.nn.Linear(4, 4), ov_cfg, q_off, None, None, "offload type"),
    (torch.nn.Linear(4, 4), ov_adaln, q_off, None, None, "offload type"),
    (pending_tr, ov_cfg, None, None, None, "few_shot"),
  ):
    with pytest.raises(ValueError, match=pat):
      enable_cache(target,
                   cache_config=c_cfg,
                   params_modifiers=pm,
                   parallelism_config=p_cfg,
                   quantize_config=q_cfg)

  # An already-materialized few-shot SVDQ module (no `_svdq_pending_quantization`) allows overlap.
  materialized_tr = torch.nn.Linear(4, 4)
  materialized_tr._quantize_config = q_fs
  _validate_tp_quantize_configs(materialized_tr, None, ov_cfg, None)

  # Direct quantize() on a native TP module goes through the same compatibility gate.
  nat_mod = torch.nn.Linear(4, 4)
  nat_mod._cache_dit_tp_runtime = object()
  for bad_q, pat in (
    (QuantizeConfig(quant_type="nvfp4"), "FP4/MXFP4"),
    (QuantizeConfig(quant_type="svdq_fp8_r32_dq"), "SVDQuant"),
    (q_plan_fp4, "FP4/MXFP4"),
  ):
    with pytest.raises(ValueError, match=pat):
      quantize(nat_mod, bad_q)


def test_tp_overlap_cli_native_and_ray_forwarding(monkeypatch) -> None:
  for text, expected in (
    ("tp=2,tp_overlap=false", False),
    ("tp=2,tp_overlap=true", True),
    ("tp=4,tp_overlap=true", True),
    ("ulysses=2,tp=2,tp_overlap=true", True),
  ):
    assert resolve(["--parallel-config", text]).tp_overlap is expected

  nat_sp_ov = resolve([
    "--parallel-config",
    "tp=2,tp_backend=native,tp_sequence_parallel=true,tp_overlap=true",
    "--quantize-config",
    "float8_per_row,backend=cache_dit",
  ])
  assert nat_sp_ov.tp_backend == "native" and nat_sp_ov.tp_sequence_parallel is True

  # Native executor forwards tp_overlap=True and unifies quantize_config inside enable_cache for TP.
  args = resolve(["--parallel-config", "tp=2,tp_overlap=true"])
  monkeypatch.setattr(optimize.dist, "is_initialized", lambda: True)
  monkeypatch.setattr(optimize.dist, "get_world_size", lambda: 2)
  enable_cache = Mock(side_effect=RuntimeError("stop at Core API"))
  monkeypatch.setattr(optimize, "enable_cache", enable_cache)
  with pytest.raises(RuntimeError, match="stop at Core API"):
    optimize.maybe_apply_optimization(args, SimpleNamespace())
  par_cfg = enable_cache.call_args.kwargs["parallelism_config"]
  assert par_cfg.tp_overlap is True and enable_cache.call_args.kwargs["quantize_config"] is None

  # Under TP, transformer quantization runs inside enable_cache; single-GPU keeps the CLI fallback.
  q_tp_args = resolve([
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
    optimize.maybe_apply_optimization(q_tp_args, SimpleNamespace())
  assert enable_cache.call_args.kwargs["quantize_config"].quant_type == "float8_per_row"
  tf_quant.assert_not_called()
  te_quant.assert_called_once()

  q_single_args = resolve([
    "--cache-config",
    "type=DBCache",
    "--quantize-config",
    "float8_per_row,backend=cache_dit",
  ])
  enable_cache.reset_mock()
  tf_quant.reset_mock()
  te_quant.reset_mock()
  with pytest.raises(RuntimeError, match="stop after quantize"):
    optimize.maybe_apply_optimization(q_single_args, SimpleNamespace())
  assert enable_cache.call_args.kwargs["quantize_config"] is None
  tf_quant.assert_called_once()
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
  ("tp_overlap=true", "requires tp=2 or tp=4"),
  ("tp=8,tp_overlap=true", "requires tp=2 or tp=4"),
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
  t1, t2, t3 = prx_cls(), prx_cls(), prx_cls()
  q_args = resolve(["--quantize-config", "float8_per_row,backend=cache_dit"])
  assert prepare_cli_transformer_quantize_config(q_args, BlockAdapter(transformer=[t1, t2]))
  assert prepare_cli_transformer_quantize_config(q_args, BlockAdapter(transformer=t3))
  assert t1._repeated_blocks == ["PRXBlock"] and t2._repeated_blocks == ["PRXBlock"]
  assert t3._repeated_blocks == ["PRXBlock"]
