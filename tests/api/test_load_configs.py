from pathlib import Path

import pytest
import torch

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
