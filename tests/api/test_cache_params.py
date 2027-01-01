"""Coverage for `--cache-config` and the cache-config string it produces."""

import copy
import json
import os
import subprocess
import sys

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


_SMALL_SCHEDULE_MASKS = {
  1: [1],
  2: [1, 1],
  3: [1, 1, 1],
  5: [1, 1, 0, 1, 1],
  7: [1, 1, 0, 1, 1, 1, 1],
}

# Literal masks dumped from the pre-fix implementation at BASE `fc623fa0`. Every schedule the old
# code already accepted must keep emitting exactly these values for every policy.
_EXPECTED_PREDEFINED_MASKS = {
  "slow": [
    (4, "1101"),
    (6, "111001"),
    (8, "11111011"),
    (9, "111110111"),
    (10, "1111011111"),
    (11, "11110110111"),
    (12, "111101101111"),
    (13, "1111011011011"),
    (14, "11110110110111"),
    (15, "111101101101101"),
    (16, "1111111101110011"),
    (17, "11111111011100111"),
    (18, "111111110111001101"),
    (19, "1111111101110011101"),
    (20, "11111111011100111001"),
    (21, "111111110111001110011"),
    (22, "1111111101110011100101"),
    (23, "11111111011100111001101"),
    (24, "111111110111001110011001"),
    (25, "1111111101110011100110011"),
    (26, "11111111011100111001100101"),
    (27, "111111110111001110011001001"),
    (28, "1111111101110011100110010001"),
    (29, "11111111111101110011100110011"),
    (40, "111111111111100111110001111100011001"
     "0001"),
    (50, "111111111111111111111100111110001111"
     "10001110001101"),
    (100, "111111111111111111111111111111111111"
     "000111111111111100000000111111111111"
     "1000001111100000110000000011"),
  ],
  "medium": [
    (4, "1101"),
    (6, "111001"),
    (8, "11110101"),
    (9, "111110101"),
    (10, "1111011011"),
    (11, "11110110101"),
    (12, "111101101001"),
    (13, "1111011010011"),
    (14, "11110110100101"),
    (15, "111101101001001"),
    (16, "1111110110001001"),
    (17, "11111101100011001"),
    (18, "111111011000110001"),
    (19, "1111110110001100011"),
    (20, "11111101100011000101"),
    (21, "111111011000110001101"),
    (22, "1111110110001100011001"),
    (23, "11111101100011000110001"),
    (24, "111111011000110001100011"),
    (25, "1111110110001100011000111"),
    (26, "11111101100011000110001101"),
    (27, "111111011000110001100011001"),
    (28, "1111110110001100011000110001"),
    (29, "11111111101100011000110001101"),
    (40, "111111111100111000001110000011100011"
     "0001"),
    (50, "111111111111111100111000001110000011"
     "10000011100001"),
    (100, "111111111111111111111111110001111111"
     "100000000000001111111100000000000001"
     "1111111000000001111100000001"),
  ],
  "fast": [
    (4, "1101"),
    (6, "111001"),
    (8, "11101001"),
    (9, "111101001"),
    (10, "1110100101"),
    (11, "11101001001"),
    (12, "111010010011"),
    (13, "1110100100101"),
    (14, "11101001001001"),
    (15, "111010010010001"),
    (16, "1111100000000001"),
    (17, "11111100000000001"),
    (18, "111111000000000001"),
    (19, "1111110100000000001"),
    (20, "11111101000000000001"),
    (21, "111111010001000000001"),
    (22, "1111110100010000000001"),
    (23, "11111101000100001000001"),
    (24, "111111010001000010000001"),
    (25, "1111110100010000100000101"),
    (26, "11111101000100001000001001"),
    (27, "111111010001000010000010001"),
    (28, "1111110100010000100000100001"),
    (29, "11111111101000100001000001001"),
    (40, "111111111100110000011000000110000010"
     "0001"),
    (50, "111111111110011000001100000001100000"
     "00001100000001"),
    (100, "111111111111111111111111110001110000"
     "000000000111000000000000000000111000"
     "0000000000000000001100000001"),
  ],
  "ultra": [
    (4, "1101"),
    (6, "111001"),
    (8, "11001001"),
    (9, "111001001"),
    (10, "1101001001"),
    (11, "11010010001"),
    (12, "110100100011"),
    (13, "1101001000101"),
    (14, "11010010001001"),
    (15, "110100100010001"),
    (16, "1100000000000001"),
    (17, "11100000000000001"),
    (18, "111000000000000001"),
    (19, "1111000000000000001"),
    (20, "11110000000000000001"),
    (21, "111100100000000000001"),
    (22, "1111001000000000000001"),
    (23, "11110010000010000000001"),
    (24, "111100100000100000000001"),
    (25, "1111001000001000000100001"),
    (26, "11110010000010000001000001"),
    (27, "111100100000100000010000001"),
    (28, "1111001000001000000100000001"),
    (29, "11111100100000100000010000001"),
    (40, "111111000110000000011000000000010000"
     "0001"),
    (50, "111111100011000000000110000000000011"
     "00000000000001"),
    (100, "111111111111111111000000001110000000"
     "000000000000001110000000000000000000"
     "0000000110000000000000000001"),
  ],
}

_STEPS_MASK_PROBE = """
import json
from cache_dit import steps_mask

out = {}
for total_steps in [1, 2, 3, 4, 5, 6, 7, 8, 12, 28]:
  for policy in ["slow", "fast", "ultra"]:
    key = f"{total_steps}:{policy}"
    out[key] = steps_mask(total_steps=total_steps, mask_policy=policy)
for bad in [0, -1]:
  try:
    steps_mask(total_steps=bad, mask_policy="fast")
    out[f"bad:{bad}"] = "returned"
  except Exception as error:
    out[f"bad:{bad}"] = f"{type(error).__name__}: {error}"
try:
  steps_mask(compute_bins=[2], cache_bins=[1], total_steps=6)
  out["short_bins"] = "returned"
except Exception as error:
  out["short_bins"] = f"{type(error).__name__}: {error}"
print("RESULT=" + json.dumps(out, sort_keys=True))
"""


@pytest.mark.parametrize("policy", ["slow", "m", "medium", "fast", "f", "ultra", "u", "s"])
@pytest.mark.parametrize("total_steps", [1, 2, 3, 5, 7])
def test_steps_mask_small_schedules_are_conservative(policy, total_steps):
  """Short schedules emit a bounded mask instead of hitting a bare assert."""

  mask = steps_mask(total_steps=total_steps, mask_policy=policy)
  assert mask == _SMALL_SCHEDULE_MASKS[total_steps]
  assert len(mask) == total_steps
  assert set(mask) <= {0, 1}
  assert (mask[0], mask[-1]) == (1, 1)
  assert mask.count(0) <= (0 if total_steps <= 3 else 1)


@pytest.mark.parametrize("policy", ["slow", "medium", "fast", "ultra"])
def test_steps_mask_existing_tables_match_base(policy):
  """The 4/6-step constants and every 8+ schedule are pinned to the pre-fix output."""

  expected = _EXPECTED_PREDEFINED_MASKS[policy]
  for total_steps, bits in expected:
    mask = steps_mask(total_steps=total_steps, mask_policy=policy)
    assert mask == [int(bit) for bit in bits], (policy, total_steps)
    assert len(mask) == total_steps
    assert mask[-1] == 1


@pytest.mark.parametrize("total_steps", [0, -1])
def test_steps_mask_rejects_non_positive_total_steps(total_steps):
  with pytest.raises(ValueError, match="total_steps"):
    steps_mask(total_steps=total_steps, mask_policy="fast")


def test_steps_mask_requires_total_steps_for_predefined_policy():
  with pytest.raises(ValueError, match="total_steps must be provided"):
    steps_mask(mask_policy="fast")


def test_steps_mask_rejects_explicit_bins_shorter_than_total_steps():
  with pytest.raises(ValueError, match="sum of compute and cache intervals"):
    steps_mask(compute_bins=[2], cache_bins=[1], total_steps=6)


def test_steps_mask_is_identical_under_python_optimize():
  """`python -O` strips bare asserts, so the mask logic must not depend on them."""

  import cache_dit

  src_root = os.path.dirname(os.path.dirname(os.path.abspath(cache_dit.__file__)))
  env = dict(os.environ)
  env["PYTHONPATH"] = os.pathsep.join(
    [src_root] + [entry for entry in env.get("PYTHONPATH", "").split(os.pathsep) if entry])
  env["CUDA_VISIBLE_DEVICES"] = ""
  probe = subprocess.run(
    [sys.executable, "-B", "-O", "-c", _STEPS_MASK_PROBE],
    capture_output=True,
    text=True,
    timeout=300,
    env=env,
  )
  assert probe.returncode == 0, probe.stderr
  optimized = json.loads(
    next(line[len("RESULT="):] for line in probe.stdout.splitlines() if line.startswith("RESULT=")))
  normal = {}
  for total_steps in [1, 2, 3, 4, 5, 6, 7, 8, 12, 28]:
    for policy in ["slow", "fast", "ultra"]:
      normal[f"{total_steps}:{policy}"] = steps_mask(total_steps=total_steps, mask_policy=policy)
  for bad in [0, -1]:
    with pytest.raises(ValueError) as error:
      steps_mask(total_steps=bad, mask_policy="fast")
    normal[f"bad:{bad}"] = f"{type(error.value).__name__}: {error.value}"
  with pytest.raises(ValueError) as error:
    steps_mask(compute_bins=[2], cache_bins=[1], total_steps=6)
  normal["short_bins"] = f"{type(error.value).__name__}: {error.value}"
  assert optimized == normal


def test_db_cache_config_mask_policy_default_preserves_strify():
  """The new policy field defaults to None and keeps the config string byte-identical."""

  baseline = DBCacheConfig()
  assert baseline.steps_computation_mask_policy is None
  assert baseline.strify() == "DBCache_F8B0_W8I1M0MC0_R0.08"
  assert DBCacheConfig(steps_computation_mask_policy=None).strify() == baseline.strify()
  assert DBCacheConfig(
    steps_computation_mask=[1, 0, 1]).strify() == ("DBCache_F8B0_W8I1M0MC0_R0.08_SCM101_dynamic")
  derived = DBCacheConfig(num_inference_steps=3, steps_computation_mask_policy="fast")
  as_explicit = DBCacheConfig(num_inference_steps=3, steps_computation_mask=[1, 1, 1])
  assert derived.steps_computation_mask == [1, 1, 1]
  assert derived.strify() == as_explicit.strify()
  assert derived.strify() == "DBCache_F8B0_W8I1M0MC0_R0.08_SCM111_dynamic_N3"


@pytest.mark.parametrize("total_steps", [1, 2, 3, 5, 7, 12, 28])
@pytest.mark.parametrize("policy,canonical", [
  ("s", "slow"),
  ("m", "medium"),
  ("f", "fast"),
  ("u", "ultra"),
  (" FAST ", "fast"),
])
def test_db_cache_config_policy_generates_the_shared_mask(policy, canonical, total_steps):
  cfg = DBCacheConfig(num_inference_steps=total_steps, steps_computation_mask_policy=policy)
  assert cfg.steps_computation_mask_policy == canonical
  assert cfg.steps_computation_mask == steps_mask(total_steps=total_steps, mask_policy=canonical)


def test_db_cache_config_explicit_mask_wins_over_policy():
  cfg = DBCacheConfig(
    num_inference_steps=5,
    steps_computation_mask=[1, 1, 1, 1, 1],
    steps_computation_mask_policy="ultra",
  )
  assert cfg.steps_computation_mask_policy == "ultra"
  assert cfg.steps_computation_mask == [1, 1, 1, 1, 1]


@pytest.mark.parametrize("policy", ["slow", "fast"])
@pytest.mark.parametrize("total_steps", [5, 12])
def test_cli_mask_policy_matches_db_cache_config_policy(policy, total_steps):
  """`--cache-config 'mask_policy=...'` and the config field generate the same mask and tag."""

  from cache_dit.cli.optimize import _build_dbcache_config

  args = resolve(["--cache-config", f"DBCache,mask_policy={policy}"])
  assert (args.steps_mask, args.mask_policy) == (True, policy)
  cli_cfg = _build_dbcache_config(args, None, total_steps)
  py_cfg = DBCacheConfig(num_inference_steps=total_steps, steps_computation_mask_policy=policy)
  expected = steps_mask(total_steps=total_steps, mask_policy=policy)
  assert cli_cfg.steps_computation_mask == expected
  assert py_cfg.steps_computation_mask == expected
  scm_tag = "_SCM" + "".join(map(str, expected)) + "_dynamic"
  assert cli_cfg.strify().endswith(scm_tag)
  assert py_cfg.strify().endswith(f"{scm_tag}_N{total_steps}")
  # Same config as the CLI builds, but declaring the policy instead of the mask: identical tag.
  py_cli_defaults = DBCacheConfig(
    Fn_compute_blocks=cli_cfg.Fn_compute_blocks,
    Bn_compute_blocks=cli_cfg.Bn_compute_blocks,
    max_warmup_steps=cli_cfg.max_warmup_steps,
    warmup_interval=cli_cfg.warmup_interval,
    max_cached_steps=cli_cfg.max_cached_steps,
    max_continuous_cached_steps=cli_cfg.max_continuous_cached_steps,
    residual_diff_threshold=cli_cfg.residual_diff_threshold,
    steps_computation_mask_policy=policy,
    num_inference_steps=total_steps,
  )
  assert py_cli_defaults.strify() == f"{cli_cfg.strify()}_N{total_steps}"


def test_db_cache_config_policy_reset_is_a_partial_fragment():
  fragment = DBCacheConfig().reset(steps_computation_mask_policy="fast")
  assert fragment.steps_computation_mask_policy == "fast"
  assert fragment.num_inference_steps is None
  assert fragment.steps_computation_mask is None
  assert fragment.residual_diff_threshold is None


def test_db_cache_config_policy_merges_through_params_modifier():
  from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter

  base = DBCacheConfig(num_inference_steps=7, residual_diff_threshold=0.2)
  fragment = DBCacheConfig().reset(steps_computation_mask_policy="fast")
  merged = CachedAdapter._modify_context_params(
    {"cache_config": fragment},
    {"cache_config": base},
  )["cache_config"]
  assert merged.steps_computation_mask_policy == "fast"
  assert merged.steps_computation_mask == [1, 1, 0, 1, 1, 1, 1]
  assert merged.residual_diff_threshold == 0.2
  assert merged.num_inference_steps == 7


def test_db_cache_config_policy_update_skips_none_fields():
  cfg = DBCacheConfig(num_inference_steps=12)
  cfg.update(steps_computation_mask_policy="medium", residual_diff_threshold=None)
  expected = steps_mask(total_steps=12, mask_policy="medium")
  assert cfg.residual_diff_threshold == 0.08
  assert cfg.steps_computation_mask == expected
  cfg.update(Fn_compute_blocks=4)
  assert cfg.Fn_compute_blocks == 4
  assert cfg.steps_computation_mask == expected


def test_db_cache_config_policy_without_num_inference_steps_fails_when_used():
  from cache_dit.caching.cache_contexts.cache_context import CachedContext

  with pytest.raises(ValueError, match="mask_policy bogus is not valid"):
    DBCacheConfig(steps_computation_mask_policy="bogus")
  cfg = DBCacheConfig(steps_computation_mask_policy="fast")
  assert cfg.steps_computation_mask is None
  with pytest.raises(ValueError, match="num_inference_steps"):
    CachedContext(cache_config=cfg)


def test_load_configs_yaml_steps_computation_mask_policy(tmp_path):
  from cache_dit.caching.load_configs import load_cache_config

  yaml_path = tmp_path / "cache_mask_policy.yaml"
  yaml_path.write_text(
    "cache_config:\n"
    "  cache_type: DBCache\n"
    "  num_inference_steps: 7\n"
    "  steps_computation_mask_policy: f\n",
    encoding="utf-8",
  )
  cache_config, _ = load_cache_config(str(yaml_path))
  assert cache_config.steps_computation_mask_policy == "fast"
  assert cache_config.steps_computation_mask == [1, 1, 0, 1, 1, 1, 1]

  bad_path = tmp_path / "cache_mask_policy_bad.yaml"
  bad_path.write_text(
    "cache_config:\n"
    "  cache_type: DBCache\n"
    "  num_inference_steps: 7\n"
    "  steps_computation_mask_policy: bogus\n",
    encoding="utf-8",
  )
  with pytest.raises(ValueError, match="mask_policy bogus is not valid"):
    load_cache_config(str(bad_path))


def test_load_configs_flat_refresh_fragment_resolves_policy():
  from cache_dit.caching.load_configs import load_cache_config

  cache_config, _ = load_cache_config(
    {
      "num_inference_steps": 5,
      "steps_computation_mask_policy": "fast"
    },
    reset=True,
  )
  assert cache_config.steps_computation_mask == [1, 1, 0, 1, 1]
  assert cache_config.max_warmup_steps is None


def test_db_cache_config_policy_update_regenerates_mask():
  cfg = DBCacheConfig(num_inference_steps=12, steps_computation_mask_policy="fast")
  old_mask = steps_mask(total_steps=12, mask_policy="fast")
  assert cfg.steps_computation_mask == old_mask
  cfg.update(steps_computation_mask_policy="slow")
  new_mask = steps_mask(total_steps=12, mask_policy="slow")
  assert new_mask != old_mask
  assert cfg.steps_computation_mask == new_mask
  cleared = cfg.reset()
  assert cleared.steps_computation_mask is None
  assert getattr(cleared, "_steps_mask_derived_policy", None) is None


def test_db_cache_config_policy_merge_regenerates_mask():
  from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter

  base = DBCacheConfig(num_inference_steps=12, steps_computation_mask_policy="fast")
  fragment = DBCacheConfig().reset(steps_computation_mask_policy="slow")
  merged = CachedAdapter._modify_context_params({"cache_config": fragment},
                                                {"cache_config": base})["cache_config"]
  assert merged.steps_computation_mask_policy == "slow"
  assert merged.steps_computation_mask == steps_mask(total_steps=12, mask_policy="slow")


def test_db_cache_config_explicit_mask_not_overwritten_by_policy_or_update():
  from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter

  base = DBCacheConfig(num_inference_steps=12, steps_computation_mask_policy="fast")
  explicit = [1] * 12
  merged = CachedAdapter._modify_context_params(
    {"cache_config": DBCacheConfig().reset(steps_computation_mask=explicit)},
    {"cache_config": base})["cache_config"]
  assert merged.steps_computation_mask == explicit
  merged.update(steps_computation_mask_policy="slow")
  assert merged.steps_computation_mask == explicit
  merged.update(Fn_compute_blocks=4)
  assert merged.Fn_compute_blocks == 4
  assert merged.steps_computation_mask == explicit


def test_db_cache_config_policy_recomputes_on_new_num_inference_steps():
  from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter

  cfg = DBCacheConfig(num_inference_steps=28, steps_computation_mask_policy="fast")
  cfg.update(num_inference_steps=50)
  assert len(cfg.steps_computation_mask) == 50
  assert cfg.steps_computation_mask == steps_mask(total_steps=50, mask_policy="fast")
  base = DBCacheConfig(num_inference_steps=28, steps_computation_mask_policy="fast")
  merged = CachedAdapter._modify_context_params(
    {"cache_config": DBCacheConfig().reset(num_inference_steps=40)},
    {"cache_config": base})["cache_config"]
  assert len(merged.steps_computation_mask) == 40
  assert merged.steps_computation_mask == steps_mask(total_steps=40, mask_policy="fast")


def test_db_cache_config_explicit_mask_survives_num_inference_steps_change():
  explicit = [1, 1, 0, 1, 1]
  cfg = DBCacheConfig(num_inference_steps=12, steps_computation_mask_policy="fast")
  cfg.update(steps_computation_mask=explicit)
  cfg.update(num_inference_steps=50)
  assert cfg.steps_computation_mask == explicit


def test_db_cache_config_policy_merge_drops_fragment_derived_mask():
  from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter

  base = DBCacheConfig(num_inference_steps=12, steps_computation_mask_policy="fast")
  fragment = DBCacheConfig(num_inference_steps=50, steps_computation_mask_policy="slow")
  merged = CachedAdapter._modify_context_params({"cache_config": fragment},
                                                {"cache_config": base})["cache_config"]
  assert merged.steps_computation_mask_policy == "slow"
  assert merged.num_inference_steps == 50
  assert merged.steps_computation_mask == steps_mask(total_steps=50, mask_policy="slow")
  # The fragment object itself is left untouched.
  assert fragment.steps_computation_mask == steps_mask(total_steps=50, mask_policy="slow")
  assert getattr(fragment, "_steps_mask_derived_policy", None) == "slow"


def test_replace_preserving_mask_provenance_keeps_policy_lifecycle():
  import dataclasses
  from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter
  from cache_dit.caching.cache_interface import _replace_preserving_mask_provenance

  cfg = DBCacheConfig(num_inference_steps=12, steps_computation_mask_policy="fast")
  # The enable path uses this helper around its own `dataclasses.replace()` calls (copy for CFG
  # parallelism and `enable_separate_cfg=False` for a CFG rank).
  for replaced in (
      _replace_preserving_mask_provenance(cfg),
      _replace_preserving_mask_provenance(cfg, enable_separate_cfg=False),
  ):
    assert replaced is not cfg
    assert replaced.steps_computation_mask == steps_mask(total_steps=12, mask_policy="fast")
    assert getattr(replaced, "_steps_mask_derived_policy", None) == "fast"
    replaced.update(num_inference_steps=50)
    assert replaced.steps_computation_mask == steps_mask(total_steps=50, mask_policy="fast")
    merged = CachedAdapter._modify_context_params(
      {"cache_config": DBCacheConfig().reset(steps_computation_mask_policy="slow")},
      {"cache_config": replaced})["cache_config"]
    assert merged.steps_computation_mask == steps_mask(total_steps=50, mask_policy="slow")
  # A bare `dataclasses.replace()` outside the framework drops the non-field marker; that config
  # conservatively treats its mask as explicit and never recomputes it.
  bare = dataclasses.replace(cfg, enable_separate_cfg=False)
  assert getattr(bare, "_steps_mask_derived_policy", None) is None
  bare.update(num_inference_steps=50)
  assert bare.steps_computation_mask == steps_mask(total_steps=12, mask_policy="fast")
  # Explicit-mask configs carry no provenance marker and keep it that way through the helper.
  explicit = DBCacheConfig(num_inference_steps=12, steps_computation_mask=[1] * 12)
  assert getattr(_replace_preserving_mask_provenance(explicit), "_steps_mask_derived_policy",
                 None) is None


def test_db_cache_config_policy_merge_over_explicit_target_mask():
  from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter

  base = DBCacheConfig(num_inference_steps=12, steps_computation_mask=[1, 0] * 6)
  fragment = DBCacheConfig(num_inference_steps=28, steps_computation_mask_policy="fast")
  merged = CachedAdapter._modify_context_params({"cache_config": fragment},
                                                {"cache_config": base})["cache_config"]
  assert merged.num_inference_steps == 28
  assert merged.steps_computation_mask_policy == "fast"
  assert len(merged.steps_computation_mask) == 28
  assert merged.steps_computation_mask == steps_mask(total_steps=28, mask_policy="fast")
  assert getattr(merged, "_steps_mask_derived_policy", None) == "fast"
  merged.update(steps_computation_mask_policy="slow")
  assert merged.steps_computation_mask == steps_mask(total_steps=28, mask_policy="slow")


def test_check_context_kwargs_rejects_policy_without_num_inference_steps():
  from types import SimpleNamespace
  from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter

  cfg = DBCacheConfig(steps_computation_mask_policy="fast")
  assert cfg.steps_computation_mask is None
  with pytest.raises(ValueError, match="num_inference_steps"):
    CachedAdapter.check_context_kwargs(SimpleNamespace(), cache_config=cfg)


def test_enable_cache_rejects_policy_without_num_inference_steps():
  import torch
  import cache_dit
  from cache_dit import BlockAdapter, ForwardPattern

  class _Block(torch.nn.Module):

    def forward(self, hidden_states):
      return hidden_states + 1

  class _Transformer(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.transformer_blocks = torch.nn.ModuleList([_Block(), _Block()])

    def forward(self, hidden_states):
      for block in self.transformer_blocks:
        hidden_states = block(hidden_states)
      return hidden_states

  transformer = _Transformer()
  adapter = BlockAdapter(
    transformer=transformer,
    blocks=[transformer.transformer_blocks],
    forward_pattern=[ForwardPattern.Pattern_1],
    check_forward_pattern=False,
  )
  with pytest.raises(ValueError, match="num_inference_steps"):
    cache_dit.enable_cache(adapter,
                           cache_config=DBCacheConfig(steps_computation_mask_policy="fast"))
  assert not getattr(transformer, "_is_cached", False)


def _allow_all_quant_backends(monkeypatch):
  """Make `QuantizeConfig` construction independent of optional backend packages."""
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


_EXPECTED_COMPONENT_OVERRIDE_KEYS = frozenset({
  "auto_precision",
  "backend",
  "calibrate_fn",
  "exclude_layers",
  "filter_fn",
  "fp4_fused_mlp",
  "fp4_kwargs",
  "fp8_fused_mlp",
  "mxfp4_block_size",
  "mxfp4_quantize_device",
  "observer",
  "per_tensor_fallback",
  "precision_plan",
  "quant_type",
  "regional_quantize",
  "repeated_blocks",
  "serialize_to",
  "svdq_kwargs",
  "verbose",
})


def test_quantize_config_expand_isolates_mutable_fields(monkeypatch):
  from cache_dit import QuantizeConfig

  _allow_all_quant_backends(monkeypatch)
  config = QuantizeConfig(
    quant_type="float8_per_row",
    exclude_layers=["a"],
    repeated_blocks=["b"],
    precision_plan={"to_q": "float8_per_row"},
    observer={
      "enabled": False,
      "json_path": "obs.json",
      "layer_name_patterns": ["attn"]
    },
    components_to_quantize={
      "transformer": {
        "quant_type": "float8_per_block"
      },
      "text_encoder": {},
    },
  )
  first, second = QuantizeConfig.expand_configs(config)
  assert first.quant_type == "float8_per_block"
  assert second.quant_type == "float8_per_row"
  assert first.exclude_layers is not second.exclude_layers
  assert first.exclude_layers is not config.exclude_layers
  assert first.repeated_blocks is not second.repeated_blocks
  assert first.precision_plan is not second.precision_plan
  assert first.observer is not second.observer
  assert first.observer.layer_name_patterns is not config.observer.layer_name_patterns
  first.exclude_layers.append("mutated")
  first.repeated_blocks.append("mutated")
  first.precision_plan["to_k"] = "float8_per_block"
  first.observer.max_steps = 9
  assert second.exclude_layers == ["a"]
  assert config.exclude_layers == ["a"]
  assert second.repeated_blocks == ["b"]
  assert config.repeated_blocks == ["b"]
  assert second.precision_plan == {"to_q": "float8_per_row"}
  assert config.precision_plan == {"to_q": "float8_per_row"}
  assert second.observer.max_steps == 1
  assert config.observer.max_steps == 1

  caller_exclude = ["shared"]
  override_config = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={"transformer": {
      "exclude_layers": caller_exclude
    }},
  )
  override_first = QuantizeConfig.expand_configs(override_config)[0]
  assert override_first.exclude_layers is not caller_exclude
  override_first.exclude_layers.append("mutated")
  assert caller_exclude == ["shared"]

  list_config = QuantizeConfig(
    quant_type="float8_per_row",
    exclude_layers=["a"],
    components_to_quantize=["transformer", "text_encoder"],
  )
  list_first, list_second = QuantizeConfig.expand_configs(list_config)
  assert list_first.exclude_layers is not list_second.exclude_layers
  assert list_first.exclude_layers is not list_config.exclude_layers
  list_first.exclude_layers.append("mutated")
  assert list_second.exclude_layers == ["a"]
  assert list_config.exclude_layers == ["a"]


def test_quantize_config_expand_validates_component_overrides(monkeypatch):
  from cache_dit import QuantizeConfig
  from cache_dit.quantization.config import _COMPONENT_OVERRIDE_KEYS

  _allow_all_quant_backends(monkeypatch)
  config = QuantizeConfig(quant_type="float8_per_row")
  expanded = QuantizeConfig.expand_configs(config)
  assert len(expanded) == 1
  assert expanded[0] is config

  assert _COMPONENT_OVERRIDE_KEYS == _EXPECTED_COMPONENT_OVERRIDE_KEYS

  unknown = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={"transformer": {
      "unknown_subkey_xyz": 1
    }},
  )
  with pytest.raises(ValueError) as excinfo:
    QuantizeConfig.expand_configs(unknown)
  message = str(excinfo.value)
  assert "transformer" in message
  assert "unknown_subkey_xyz" in message
  assert "allowed keys" in message

  later_unknown = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={
      "transformer": {},
      "text_encoder": {
        "unknown_subkey_xyz": 1
      },
    },
  )
  with pytest.raises(ValueError, match="text_encoder"):
    QuantizeConfig.expand_configs(later_unknown)

  non_mapping = QuantizeConfig(
    quant_type="float8_per_row",
    components_to_quantize={"transformer": "float8_per_block"},
  )
  with pytest.raises(TypeError, match="transformer") as excinfo:
    QuantizeConfig.expand_configs(non_mapping)
  assert "str" in str(excinfo.value)


def test_quantize_config_expand_legal_overrides_keep_values(monkeypatch):
  from cache_dit import QuantizeConfig

  _allow_all_quant_backends(monkeypatch)
  filter_fn = lambda module, name: True
  calibrate_fn = lambda model: None
  config = QuantizeConfig(
    backend="cache_dit",
    quant_type="nvfp4",
    exclude_layers=["base"],
    repeated_blocks=["base_block"],
    fp4_kwargs={"weight_scale_search": "4o6"},
    components_to_quantize={
      "transformer": {
        "quant_type": "nvfp4",
        "backend": "cache_dit",
        "exclude_layers": ["t"],
        "regional_quantize": False,
        "repeated_blocks": ["tb"],
        "filter_fn": filter_fn,
        "per_tensor_fallback": False,
        "fp4_kwargs": {
          "weight_scale_search": "rtn"
        },
        "fp4_fused_mlp": True,
        "verbose": True,
        "observer": {
          "enabled": False,
          "json_path": "obs.json"
        },
      },
      "text_encoder": {
        "quant_type": "float8_per_row",
        "backend": "torchao",
        "precision_plan": {
          "to_q": "float8_per_row"
        },
        "calibrate_fn": calibrate_fn,
      },
    },
  )
  by_component = {
    cfg.components_to_quantize[0]: cfg
    for cfg in QuantizeConfig.expand_configs(config)
  }
  transformer = by_component["transformer"]
  assert transformer.exclude_layers == ["t"]
  assert transformer.regional_quantize is False
  assert transformer.repeated_blocks == ["tb"]
  assert transformer.filter_fn is filter_fn
  assert transformer.per_tensor_fallback is False
  assert transformer.fp4_kwargs == {"weight_scale_search": "rtn"}
  assert transformer.fp4_fused_mlp is True
  assert transformer.verbose is True
  assert transformer.observer.json_path == "obs.json"
  assert transformer.component_quant_types() == {"transformer": "nvfp4"}
  text_encoder = by_component["text_encoder"]
  assert text_encoder.quant_type == "float8_per_row"
  assert text_encoder.precision_plan == {"to_q": "float8_per_row"}
  assert text_encoder.calibrate_fn is calibrate_fn
  assert text_encoder.fp4_kwargs is None
  assert text_encoder.component_quant_types() == {"text_encoder": "float8_per_row"}


def test_qk07_sp_nvfp4_tp2_gate_and_spec():
  from cache_dit.kernels import gc_tp as gc_tp_mod
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp4.linear import NVFP4WeightOnlyLinear

  for collective in ("reduce_scatter", "all_gather"):
    assert gc_tp_mod._validate_gc_tp_spec(1024, 1024, "nvfp4", collective, 2,
                                          allow_unit=False) is None
    assert gc_tp_mod._validate_gc_tp_spec(1024, 1024, "nvfp4", collective, 4,
                                          allow_unit=False) is not None
    assert gc_tp_mod._validate_gc_tp_spec(1024, 1024, "nvfp4", collective, 8,
                                          allow_unit=False) is not None
    assert gc_tp_mod._validate_gc_tp_spec(1024, 384, "nvfp4", collective, 2,
                                          allow_unit=False) is not None
  nv = NVFP4Linear(128, 128, bias=False)
  for collective in ("all_reduce", "reduce_scatter", "all_gather"):
    spec = nv.tp_overlap_spec(collective)
    assert spec is not None and spec.mode == "nvfp4" and spec.collective == collective
    assert (spec.n_pad, spec.k_pad) == (128, 256)
  assert NVFP4WeightOnlyLinear(128, 128, bias=False).tp_overlap_spec("all_gather") is None


def test_qk07_sp_nvfp4_rs_row_plans():
  from cache_dit.kernels import gc_tp as gc_tp_mod

  cap = 12 << 20
  for m in (2, 129, 4273):
    for batch_size in (1, 2):
      local0, peer0 = gc_tp_mod._rs_row_plans("nvfp4",
                                              m,
                                              2048,
                                              1024,
                                              2,
                                              0,
                                              None,
                                              cap,
                                              batch_size=batch_size)
      local1, peer1 = gc_tp_mod._rs_row_plans("nvfp4",
                                              m,
                                              2048,
                                              1024,
                                              2,
                                              1,
                                              None,
                                              cap,
                                              batch_size=batch_size)
      assert local0 == peer1 and peer0 == local1
      m0, m1 = (m + 1) // 2, m // 2
      assert sum(local0) == batch_size * m0 and sum(peer0) == batch_size * m1
      assert all(r % 128 == 0 for r in local0[:-1]) and all(r % 128 == 0 for r in peer0[:-1])


def test_qk07_sp_nvfp4_rs_arena_rows_floor():
  from contextlib import ExitStack
  from types import SimpleNamespace
  from unittest import mock

  from cache_dit.kernels import gc_tp as gc_tp_mod

  class _FakePlan:

    def __init__(self, seen):
      self._seen = seen

    def max_workspace_capacity_bytes(self, tp_size):
      return 12 << 20

    def workspace_bytes(self, whole_bytes, tp_size, include_flashinfer):
      self._seen.append(whole_bytes)
      return max(16, whole_bytes)

    def __call__(self, *args):
      return object()

  class _FakeWorkspace:

    def ensure_rs_send_scratch(self):
      return None

  class _FakeIpc:

    def __init__(self):
      self.workspace = _FakeWorkspace()

    def close(self, plan_ids=None):
      return None

  class _FakeGroup:

    def size(self):
      return 2

    def rank(self):
      return 0

  def arena_whole_bytes(m, batch_size, collective="reduce_scatter"):
    seen = []
    fake_ops = SimpleNamespace(gc_tp_fp8_plan=_FakePlan(seen))
    request = ((m, 1024, 1024), "nvfp4", None, collective, batch_size)
    with ExitStack() as stack:
      stack.enter_context(
        mock.patch.object(gc_tp_mod, "_negotiate_group", return_value=(fake_ops, None)))
      stack.enter_context(
        mock.patch.object(gc_tp_mod,
                          "_negotiate_schedule_k",
                          side_effect=lambda group, size, pads: list(pads)))
      stack.enter_context(mock.patch.object(gc_tp_mod, "_first_group_error", return_value=None))
      stack.enter_context(
        mock.patch.object(gc_tp_mod, "_open_ipc_workspace", return_value=_FakeIpc()))
      with gc_tp_mod.gc_tp_plans(_FakeGroup(), [request]) as plan_ids:
        created = list(plan_ids)
    for plan_id in created:
      gc_tp_mod._plans.pop(plan_id, None)
      gc_tp_mod._plan_ranks.pop(plan_id, None)
    assert len(seen) == 1
    return seen[0]

  # ReduceScatter arena must cover at least one 128-row aligned slice for tiny M.
  assert arena_whole_bytes(3, 1) == 128 * 1024 * 2
  assert arena_whole_bytes(3, 2) == 128 * 1024 * 2
  assert arena_whole_bytes(129, 1) == 128 * 1024 * 2
  # M=500 (250 rows per rank) and M=257 (129 rows) sit above the floor and are not rounded up.
  assert arena_whole_bytes(500, 1) == 250 * 1024 * 2
  assert arena_whole_bytes(257, 1) == 129 * 1024 * 2
  # AllReduce arena rows stay M: the 128-row floor is scoped to ReduceScatter arenas.
  assert arena_whole_bytes(3, 1, collective="all_reduce") == 3 * 1024 * 2
