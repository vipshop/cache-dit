"""Coverage for `--cache-config` and the cache-config string it produces."""

import copy

import pytest

from cache_dit import DBCacheConfig, steps_mask
from cache_dit.cli import utils as cli_utils

parser = cli_utils.get_args(parse=False)


def resolve(argv):
  return cli_utils.maybe_postprocess_args(parser.parse_args(argv))


def test_defaults_are_written_back_without_the_flag():
  """The DBCache defaults stay readable even when no cache is requested."""

  args = resolve([])
  assert args.cache is False
  assert args.cache_type is None
  assert args.Fn_compute_blocks == 1
  assert args.Bn_compute_blocks == 0
  assert args.residual_diff_threshold == 0.12
  assert (args.max_warmup_steps, args.warmup_interval) == (8, 1)
  assert (args.max_cached_steps, args.max_continuous_cached_steps) == (-1, 3)
  assert (args.steps_mask, args.mask_policy) == (False, None)
  assert (args.seacache, args.seacache_mode, args.softcache) == (False, "flow", False)


def test_type_selects_the_cache():
  """One flag enables the cache; `type` seeds the SeaCache and SoftCache switches."""

  db = resolve(["--cache-params", "type=DBCache"])
  assert (db.cache, db.cache_type, db.seacache, db.softcache) == (True, "dbcache", False, False)

  sea = resolve(["--cache-params", "type=SeaCache"])
  assert (sea.cache, sea.cache_type, sea.seacache, sea.softcache) == (True, "seacache", True, False)

  soft = resolve(["--cache-params", "type=SoftCache"])
  assert (soft.cache, soft.cache_type, soft.seacache, soft.softcache) == (True, "softcache", True,
                                                                          True)


def test_short_and_long_knob_names_are_equivalent():
  """`Fn`/`rdt`/...

  and the DBCache field names reach the same attributes.
  """

  short = resolve(["--cache-params", "Fn=2,Bn=1,rdt=0.2,ws=4,wi=2,mc=5,mcc=1,scm=f"])
  long = resolve([
    "--cache-params",
    "Fn_compute_blocks=2,Bn_compute_blocks=1,residual_diff_threshold=0.2,max_warmup_steps=4,"
    "warmup_interval=2,max_cached_steps=5,max_continuous_cached_steps=1,mask_policy=fast"
  ])
  fields = (
    "Fn_compute_blocks",
    "Bn_compute_blocks",
    "residual_diff_threshold",
    "max_warmup_steps",
    "warmup_interval",
    "max_cached_steps",
    "max_continuous_cached_steps",
    "mask_policy",
  )
  assert {key: getattr(short, key) for key in fields} == {key: getattr(long, key) for key in fields}
  assert short.mask_policy == "fast"


@pytest.mark.parametrize("short,long", [
  ("s", "slow"),
  ("m", "medium"),
  ("f", "fast"),
  ("u", "ultra"),
])
def test_mask_policy_implies_the_steps_mask(short, long):
  """A policy used to imply the mask switch, and still does; aliases are expanded."""

  args = resolve(["--cache-params", f"scm={short}"])
  assert (args.steps_mask, args.mask_policy) == (True, long)


def test_sea_and_soft_extras():
  """SeaCache and SoftCache options land on their plain attributes."""

  args = resolve([
    "--cache-params",
    "type=SoftCache,seacache_mode=flow,seacache_feature_shape=8x8x2,seacache_power_exp=3,"
    "softcache_tau=0.4,softcache_jf_max=6"
  ])
  assert args.seacache_feature_shape == [8, 8, 2]
  assert (args.seacache_power_exp, args.softcache_tau, args.softcache_jf_max) == (3.0, 0.4, 6.0)


def test_config_path_flag_is_removed():
  with pytest.raises(SystemExit):
    parser.parse_args(["--cache-params", "rdt=0.2", "--config-path", "some.yaml"])


def test_postprocess_is_idempotent():
  """Resolving the params twice keeps the same attributes."""

  once = resolve(["--cache-params", "rdt=0.2,Fn=2"])
  twice = cli_utils.maybe_postprocess_args(once)
  assert (once.cache, once.residual_diff_threshold, once.Fn_compute_blocks) == (True, 0.2, 2)
  assert (twice.cache, twice.residual_diff_threshold, twice.Fn_compute_blocks) == (True, 0.2, 2)


@pytest.mark.parametrize("argv", [
  ["--cache-params", ""],
  ["--cache-params", "type=nope"],
])
def test_argparse_rejects_a_bad_selector(argv):
  """The flag is the switch, so an empty or unknown type fails while parsing."""

  with pytest.raises(SystemExit):
    parser.parse_args(argv)


@pytest.mark.parametrize("argv, match", [
  (["--cache-params", "bogus=1"], "Unknown --cache-config key 'bogus'"),
  (["--cache-params", "fn=1,Fn_compute_blocks=2"], "given twice"),
  (["--cache-params", "scm=bogus"], "mask_policy bogus is not valid"),
  (["--cache-params", "seacache_mode=vp,softcache=true"], "requires SeaCache"),
  (["--cache-params", "type=SoftCache,seacache_mode=vp"], "seacache_mode=flow"),
  (["--cache-params", "type=SoftCache,softcache_tau=0"], "must be positive"),
  (["--cache-params", "seacache_feature_shape=8x8"], "requires a SeaCache"),
  (["--cache-params", "type=SeaCache,seacache_feature_shape=0x8"], "positive"),
])
def test_invalid_options_are_rejected(argv, match):
  """Bad values fail before the model is loaded."""

  with pytest.raises(ValueError, match=match):
    resolve(argv)


@pytest.mark.parametrize("value,expected", [
  ("v1", "v1"),
  ("stacks", "v1"),
  ("v2", "v2"),
  ("block", "v2"),
])
def test_cache_mode_aliases(value, expected):
  args = resolve(["--cache-config", f"DBCache,rdt=0.12,mode={value}"])
  assert args.cache_mode == expected
  assert args.residual_diff_threshold == 0.12


def test_cache_mode_is_unspecified_without_an_explicit_value():
  assert resolve([]).cache_mode is None
  assert resolve(["--cache-config", "DBCache"]).cache_mode is None


def test_invalid_cache_mode_is_rejected_before_model_loading():
  with pytest.raises(ValueError, match="mode=v3"):
    resolve(["--cache-config", "DBCache,mode=v3"])


@pytest.mark.parametrize("argv, tagged", [
  (["--cache-config", "DBCache"], False),
  (["--cache-config", "DBCache,mode=v1"], False),
  (["--cache-config", "DBCache,mode=stacks"], False),
  (["--cache-config", "DBCache,mode=v2"], True),
  (["--cache-config", "DBCache,mode=block"], True),
])
def test_resolved_cache_mode_is_what_marks_the_config_string(argv, tagged):
  """`enable_cache(mode=args.cache_mode)` is the only thing that tags a run `_V2`."""

  args = resolve(argv)
  assert DBCacheConfig(mode=args.cache_mode).strify().endswith("_V2") == tagged


def test_only_v2_changes_the_default_config_string():
  """The mode=None config string is untouched; both v2 spellings add exactly `_V2`."""

  v1_string = DBCacheConfig().strify()
  assert "_V2" not in v1_string
  assert DBCacheConfig(mode="v1").strify() == v1_string
  assert DBCacheConfig(mode="stacks").strify() == v1_string
  assert DBCacheConfig(mode="v2").strify() == f"{v1_string}_V2"
  assert DBCacheConfig(mode="block").strify() == f"{v1_string}_V2"


@pytest.mark.parametrize("short,long", [
  ("s", "slow"),
  ("m", "medium"),
  ("f", "fast"),
  ("u", "ultra"),
])
@pytest.mark.parametrize("total_steps", [12, 28])
def test_steps_mask_accepts_short_policy_names(short, long, total_steps):
  assert steps_mask(mask_policy=short,
                    total_steps=total_steps) == steps_mask(mask_policy=long,
                                                           total_steps=total_steps)


def test_steps_mask_normalizes_policy_case_and_whitespace():
  assert steps_mask(mask_policy=" F ", total_steps=28) == steps_mask(mask_policy="fast",
                                                                     total_steps=28)


@pytest.mark.parametrize("policy", [None, "bogus"])
def test_steps_mask_rejects_invalid_policy_names(policy):
  with pytest.raises(ValueError, match="is not valid"):
    steps_mask(mask_policy=policy, total_steps=28)


def test_steps_mask_explicit_bins_ignore_mask_policy():
  """Explicit bins take precedence, so an unused policy name is never validated."""

  assert steps_mask(compute_bins=[4], cache_bins=[2], total_steps=6,
                    mask_policy="bogus") == [1, 1, 1, 1, 0, 0]


@pytest.mark.parametrize(
  "argv,expected_high,expected_low",
  [
    (["--cache-params", "type=DBCache"], (4, 8), (2, 20)),
    (["--cache-params", "type=DBCache,mc=0"], (4, 0), (2, 0)),
    (["--cache-params", "type=DBCache,ws=1"], (1, 8), (1, 20)),
    (["--cache-params", "type=DBCache,ws=1,mc=0"], None, None),
    (["--cache-params", "type=DBCache,ws=5,mc=7"], None, None),
  ],
)
def test_wan_2_2_preset_respects_explicit_ws_and_mc(argv, expected_high, expected_low):
  from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter
  from cache_dit.cli.models.wan import _wan_2_2_params_modifiers

  args = resolve(argv)
  assert args.cache is True
  modifiers = _wan_2_2_params_modifiers(args)
  if expected_high is None:
    assert modifiers is None
    return

  assert modifiers is not None and len(modifiers) == 2
  raw = args.cache_params or {}
  for m in modifiers:
    mc_cfg = m._context_kwargs["cache_config"]
    if "ws" in raw:
      assert mc_cfg.max_warmup_steps is None
    if "mc" in raw:
      assert mc_cfg.max_cached_steps is None

  # Merge through the real modifier path onto the base CLI cache config (built from args):
  # explicit ws/mc survive, omitted fields take preset values.
  base = DBCacheConfig(max_warmup_steps=args.max_warmup_steps,
                       max_cached_steps=args.max_cached_steps)
  merged = []
  for m in modifiers:
    merged.append(
      CachedAdapter._modify_context_params(m._context_kwargs,
                                           {"cache_config": copy.deepcopy(base)})["cache_config"])
  assert (merged[0].max_warmup_steps, merged[0].max_cached_steps) == expected_high
  assert (merged[1].max_warmup_steps, merged[1].max_cached_steps) == expected_low


def test_wan_2_2_preset_cache_disabled_returns_none():
  from cache_dit.cli.models.wan import _wan_2_2_params_modifiers

  assert _wan_2_2_params_modifiers(resolve([])) is None


@pytest.mark.parametrize(
  "cache_params",
  [
    "type=DBCache,mode=v2,auto=true,Fn=1,min_stack_blocks=6,stacks_policy=all",
    "type=DBCache,mode=v1,Fn=2,mc=0",
  ],
)
def test_ray_cli_optimization_forwards_v2_and_auto_options(cache_params):
  from types import SimpleNamespace
  from unittest.mock import Mock, patch
  from cache_dit.cli.optimize import _maybe_apply_ray_optimization

  args = resolve(["--cache-params", cache_params])
  args.ray_address = None
  args.ray_runtime_env = None
  args.ray_transfer_backend = "object_store"
  args.ray_transfer_fn = Mock()

  with patch("cache_dit.cli.optimize.enable_cache", return_value="enabled") as enable_cache:
    assert _maybe_apply_ray_optimization(args, SimpleNamespace(), cache_config=None) == "enabled"

  kwargs = enable_cache.call_args.kwargs
  assert kwargs["auto"] == bool(args.auto)
  if args.cache_params.get("mode") == "v2":
    assert kwargs["mode"] == "v2"
    assert kwargs["min_stack_blocks"] == 6
    assert kwargs["stacks_policy"] == "all"
  else:
    assert kwargs["mode"] == "v1"
  # `_build_dbcache_config` does not write `mode` onto `DBCacheConfig`; `mode=` kwarg carries it.
  assert kwargs["cache_config"].mode is None
