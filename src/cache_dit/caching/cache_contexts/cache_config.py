import copy
import dataclasses
import torch
from typing import Any, Optional, Union, List
from ..cache_types import CacheType
from ...logger import init_logger

logger = init_logger(__name__)

_CACHE_MODE_ALIASES = {
  "v1": "v1",
  "stacks": "v1",
  "v2": "v2",
  "block": "v2",
}


def normalize_cache_mode(mode: Optional[str]) -> Optional[str]:
  """Normalize a cache implementation selector while preserving an unspecified ``None``.

  :param mode: ``v1``/``stacks`` or ``v2``/``block``, case-insensitive.
  :returns: Canonical ``v1``/``v2``, or ``None`` when no mode was specified.
  """
  if mode is None:
    return None
  key = str(mode).strip().lower()
  if key not in _CACHE_MODE_ALIASES:
    raise ValueError(
      f"Unknown cache mode {mode!r}. Expected one of ['v1', 'stacks', 'v2', 'block'].")
  return _CACHE_MODE_ALIASES[key]


MASK_POLICIES = ("slow", "medium", "fast", "ultra")
MASK_POLICY_ALIASES = {
  "s": "slow",
  "m": "medium",
  "f": "fast",
  "u": "ultra",
}


def normalize_mask_policy(policy: str) -> str:
  """Normalize a steps-mask policy name or its short alias.

  :param policy: `slow`/`medium`/`fast`/`ultra` or `s`/`m`/`f`/`u`.
  :returns: The canonical long policy name.
  :raises ValueError: When the policy is not one of the supported names.
  """

  key = str(policy).strip().lower()
  normalized = MASK_POLICY_ALIASES.get(key, key)
  if normalized not in MASK_POLICIES:
    raise ValueError(f"mask_policy {policy} is not valid. Choose from {list(MASK_POLICIES)}.")
  return normalized


@dataclasses.dataclass
class BasicCacheConfig:
  """Base runtime configuration for cache-dit's Dual Block Cache workflows.

  This dataclass groups the knobs that control when cache-dit computes fresh transformer blocks,
  when it reuses cached results, how warmup is handled, and how CFG-aware step accounting is
  performed. `DBCacheConfig` reuses this schema directly.
  """

  # Default: Dual Block Cache with Flexible FnBn configuration.
  cache_type: CacheType = CacheType.DBCache  # DBCache, NONE

  # Fn_compute_blocks: (`int`, *required*, defaults to 8):
  #     Specifies that `DBCache` uses the **first n** Transformer blocks to fit the information
  #     at time step t, enabling the calculation of a more stable L1 diff and delivering more
  #     accurate information to subsequent blocks. Please check https://github.com/vipshop/cache-dit/blob/main/docs/DBCache.md
  #     for more details of DBCache.
  Fn_compute_blocks: int = 8
  # Bn_compute_blocks: (`int`, *required*, defaults to 0):
  #     Further fuses approximate information in the **last n** Transformer blocks to enhance
  #     prediction accuracy. These blocks act as an auto-scaler for approximate hidden states
  #     that use residual cache.
  Bn_compute_blocks: int = 0
  # residual_diff_threshold (`float`, *required*, defaults to 0.08):
  #     the value of residual diff threshold, a higher value leads to faster performance at the
  #     cost of lower precision.
  residual_diff_threshold: Union[torch.Tensor, float] = 0.08
  # max_accumulated_residual_diff_threshold (`float`, *optional*, defaults to None):
  #     The maximum accumulated relative l1 diff threshold for Cache. If set, when the
  #     accumulated relative l1 diff exceeds this threshold, the caching strategy will be
  #     disabled for current step. This is useful for some cases where the input condition
  #     changes significantly in a single step. Default None means this feature is disabled.
  max_accumulated_residual_diff_threshold: Optional[float] = None
  # max_warmup_steps (`int`, *required*, defaults to 8):
  #     DBCache does not apply the caching strategy when the number of running steps is less than
  #     or equal to this value, ensuring the model sufficiently learns basic features during warmup.
  max_warmup_steps: int = 8  # DON'T Cache in warmup steps
  # warmup_interval (`int`, *required*, defaults to 1):
  #     Skip interval in warmup steps, e.g., when warmup_interval is 2, only 0, 2, 4, ... steps
  #     in warmup steps will be computed, others will use dynamic cache.
  warmup_interval: int = 1  # skip interval in warmup steps
  # max_cached_steps (`int`, *required*, defaults to -1):
  #     DBCache disables the caching strategy when the previous cached steps exceed this value to
  #     prevent precision degradation.
  max_cached_steps: int = -1  # for both CFG and non-CFG
  # max_continuous_cached_steps (`int`, *required*, defaults to -1):
  #     DBCache disables the caching strategy when the previous continous cached steps exceed this value to
  #     prevent precision degradation.
  max_continuous_cached_steps: int = -1  # the max continuous cached steps
  # enable_separate_cfg (`bool`, *required*,  defaults to None):
  #     Whether to do separate cfg or not, such as Wan 2.1, Qwen-Image. For model that fused CFG
  #     and non-CFG into single forward step, should set enable_separate_cfg as False, for example:
  #     CogVideoX, HunyuanVideo, Mochi, etc.
  enable_separate_cfg: Optional[bool] = None
  # cfg_compute_first (`bool`, *required*,  defaults to False):
  #     Compute cfg forward first or not, default False, namely, 0, 2, 4, ..., -> non-CFG step;
  #     1, 3, 5, ... -> CFG step.
  cfg_compute_first: bool = False
  # cfg_diff_compute_separate (`bool`, *required*,  defaults to True):
  #     Compute separate diff values for CFG and non-CFG step, default True. If False, we will
  #     use the computed diff from current non-CFG transformer step for current CFG step.
  cfg_diff_compute_separate: bool = True
  # num_inference_steps (`int`, *optional*, defaults to None):
  #     num_inference_steps for DiffusionPipeline, used to adjust some internal settings
  #     for better caching performance. For example, we will refresh the cache once the
  #     executed steps exceed num_inference_steps if num_inference_steps is provided.
  num_inference_steps: Optional[int] = None
  # steps_computation_mask (`List[int]`, *optional*, defaults to None):
  #     This param introduce LeMiCa/EasyCache style compute mask for steps. It is a list
  #     of length num_inference_steps indicating whether to compute each step or not.
  #     1 means must compute, 0 means use dynamic/static cache. If provided, will override
  #     other settings to decide whether to compute each step.
  steps_computation_mask: Optional[List[int]] = None
  # steps_computation_policy (`str`, *optional*, defaults to "dynamic"):
  #     The computation policy for steps when using steps_computation_mask. It can be
  #     "dynamic" or "static". "dynamic" means using dynamic cache for steps marked as 0
  #     in steps_computation_mask, while "static" means using static cache for those steps.
  steps_computation_policy: str = "dynamic"  # "dynamic" or "static"
  # force_refresh_step_hint (`int`, *optional*, defaults to None):
  #     The step index hint to force refresh the cache. If provided, the cache will be
  #     refreshed at the beginning of this step. This is useful for some cases where the
  #     input condition changes significantly at a certain step. Default None means no
  #     force refresh. For example, in a 50-step inference, setting force_refresh_step_hint=25
  #     will refresh the cache before executing step 25 and view the remaining 25 steps as a
  #     new inference context.
  force_refresh_step_hint: Optional[int] = None
  # force_refresh_step_policy (`str`, *optional*, defaults to "once"):
  #     The policy to apply when force refreshing the cache at the step specified by
  #     force_refresh_step_hint. It can be "once" or "repeat". "once" means only refresh once
  #     at the step specified by force_refresh_step_hint, while "repeat" means refresh at the
  #     step specified by force_refresh_step_hint and then repeat refreshing every
  #     force_refresh_step_hint steps, e.g., if force_refresh_step_hint=25 and the inference
  #     has 100 steps, then the cache will be refreshed at:
  #     - 'once' policy: step 25, treat the remaining steps as a new inference context,
  #       no more refresh after step 25;
  #     - 'repeat' policy: step 25, 50, 75, treat the steps between each refresh as a new
  #       inference context.
  force_refresh_step_policy: str = "once"  # "once" or "repeat"

  # SeaCache is an optional probe metric inside DBCache, not a separate cache type.
  enable_seacache: bool = False
  seacache_mode: str = "flow"  # "flow" or "vp"
  seacache_feature_shape: Optional[tuple] = None  # Global (H,W) or (F,H,W) for packed tokens
  seacache_power_exp: float = 2.0
  seacache_ab_schedule: Optional[tuple] = None  # Explicit sequence of (a,b), bypasses scheduler

  # SoftCache (arXiv 2610.22369): the official SeaCache refresh rule (accumulate the step-to-step
  # change of the SEA-filtered, modulated first-block input; compute in full once it reaches
  # `softcache_tau`) plus headroom jumps: on a cached step the sampler step is enlarged by a factor
  # that grows with the unspent budget, and the rest of the FlowMatch Euler schedule is re-spaced in
  # place. Removed steps become dt=0 padding and run no compute. When enabled, SoftCache makes the
  # cache decision and `residual_diff_threshold` is not used; DBCache's warmup and cached-step caps
  # still apply.
  enable_softcache: bool = False
  softcache_tau: float = 0.5  # Staleness budget; ~0.3-0.5 for ~3-4x, ~1.1 for ~6.5x on FLUX.1-dev
  softcache_jf_max: float = 8.0  # Cap on the jump factor
  softcache_sigma_hi: float = 0.90  # No jump in the volatile early sigmas above this
  softcache_raw_rel_l1_max: float = 0.18  # No jump when the probe changed sharply since last step

  # Cache implementation: None/v1/stacks select stack collapsing; v2/block selects per-block dispatch.
  mode: Optional[str] = None

  # Optional torch.distributed.ProcessGroup scoping residual reductions in `similarity()`.
  # When None (default), `dist.all_reduce` uses the default global group (`WORLD`).
  # Passing a replica-local TP/SP process group isolates independent DP or CFG replicas.
  comm_group: Optional[Any] = dataclasses.field(default=None, repr=False, compare=False)
  # steps_computation_mask_policy (`str`, *optional*, defaults to None):
  #     A predefined steps-mask policy: "slow", "medium", "fast", "ultra" or their short aliases
  #     "s", "m", "f", "u". When set and `steps_computation_mask` is None, the mask is generated
  #     with `steps_mask(total_steps=num_inference_steps, mask_policy=...)`, the same generator the
  #     CLI `--cache-config 'mask_policy=...'` key uses, so users do not have to spell out the
  #     mask themselves. It requires `num_inference_steps`; an explicit `steps_computation_mask`
  #     always wins. Default None keeps the config string and runtime behavior unchanged.
  steps_computation_mask_policy: Optional[str] = None

  def __post_init__(self):
    self.mode = normalize_cache_mode(self.mode)
    # Non-field provenance marker (ignored by as_dict/strify/update key loop, preserved by
    # deepcopy via `vars(self)`): the policy that generated `steps_computation_mask`, or None when
    # the mask is user-supplied. The framework's enable path restores it around its own
    # `dataclasses.replace()`; a caller's own `dataclasses.replace()` drops it, so that config
    # conservatively treats its mask as explicit and never overwrites it.
    self._steps_mask_derived_policy = None
    self._resolve_steps_computation_mask()

  def _resolve_steps_computation_mask(self) -> "BasicCacheConfig":
    """Normalize the mask policy and generate the mask when `num_inference_steps` is known.

    A partial fragment from `reset()` may carry only `steps_computation_mask_policy`; resolution
    waits until a merge supplies `num_inference_steps` instead of failing on the fragment itself.
    A policy-derived mask follows later policy or `num_inference_steps` changes; an explicit
    `steps_computation_mask` is never overwritten.

    :returns: `self` after resolving the policy.
    """

    if self.steps_computation_mask_policy is None:
      return self
    policy = normalize_mask_policy(self.steps_computation_mask_policy)
    self.steps_computation_mask_policy = policy
    derived = getattr(self, "_steps_mask_derived_policy", None)
    if (self.steps_computation_mask is None
        or derived is not None) and self.num_inference_steps is not None:
      from ..cache_interface import steps_mask

      self.steps_computation_mask = steps_mask(
        total_steps=self.num_inference_steps,
        mask_policy=policy,
      )
      self._steps_mask_derived_policy = policy
    return self

  def _validate_steps_computation_mask_policy(self) -> None:
    """Reject a policy that cannot be expanded into a mask.

    :raises ValueError: When `steps_computation_mask_policy` is set without `num_inference_steps`
      and without an explicit `steps_computation_mask`.
    """

    if self.steps_computation_mask_policy is not None and self.steps_computation_mask is None:
      raise ValueError(
        "`steps_computation_mask_policy` requires `num_inference_steps` to generate the steps "
        "mask; set num_inference_steps=... or pass an explicit `steps_computation_mask`.")

  def update(self, **kwargs) -> "BasicCacheConfig":
    """Update non-`None` fields in place.

    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    :returns: `self` after applying the non-`None` overrides.
    """

    for key, value in kwargs.items():
      if hasattr(self, key):
        if value is not None:
          setattr(self, key, normalize_cache_mode(value) if key == "mode" else value)
          if key == "steps_computation_mask":
            # An explicit mask always wins and is never overwritten by a later policy update.
            self._steps_mask_derived_policy = None
    self._resolve_steps_computation_mask()
    return self

  def empty(self, **kwargs) -> "BasicCacheConfig":
    """Reset all fields to `None` before optionally applying overrides.

    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    :returns: `self` after clearing fields and applying optional overrides.
    """

    # Set all fields to None
    for field in dataclasses.fields(self):
      if hasattr(self, field.name):
        setattr(self, field.name, None)
    self._steps_mask_derived_policy = None
    if kwargs:
      self.update(**kwargs)
    return self

  def reset(self, **kwargs) -> "BasicCacheConfig":
    """Alias for `empty` kept for backward compatibility.

    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    :returns: `self` after resetting the config.
    """

    return self.empty(**kwargs)

  def __deepcopy__(self, memo):
    """Deep-copy all fields except `comm_group`, which is preserved by identity."""

    cls = type(self)
    result = cls.__new__(cls)
    memo[id(self)] = result
    for name, value in vars(self).items():
      setattr(result, name, value if name == "comm_group" else copy.deepcopy(value, memo))
    return result

  def as_dict(self) -> dict:
    """Return the configuration as a plain dictionary.

    :returns: A plain dictionary representation of the cache config.
    """

    # `comm_group` may hold a non-deepcopyable ProcessGroup handle; exclude it without mutating
    # `self` so concurrent readers never observe a transient `None`.
    return copy.deepcopy({
      field.name: getattr(self, field.name)
      for field in dataclasses.fields(self) if field.name != "comm_group"
    })

  def strify(self) -> str:
    """Build a compact cache configuration summary string for logs and filenames.

    :returns: A compact summary string describing the active cache settings.
    """

    base_str = (f"{self.cache_type}_"
                f"F{self.Fn_compute_blocks}"
                f"B{self.Bn_compute_blocks}_"
                f"W{self.max_warmup_steps}"
                f"I{self.warmup_interval}"
                f"M{max(0, self.max_cached_steps)}"
                f"MC{max(0, self.max_continuous_cached_steps)}_"
                f"R{self.residual_diff_threshold}")

    if self.steps_computation_mask is not None:
      base_str += f"_SCM{''.join(map(str, self.steps_computation_mask))}"
      base_str += f"_{self.steps_computation_policy}"

    if self.num_inference_steps is not None:
      base_str += f"_N{self.num_inference_steps}"

    if self.force_refresh_step_hint is not None:
      base_str += f"_FR{self.force_refresh_step_hint}"
      base_str += f"_{self.force_refresh_step_policy}"

    if self.enable_separate_cfg is not None:
      base_str += f"_CFG{int(self.enable_separate_cfg)}"

    if self.enable_seacache:
      base_str += f"_SEA{self.seacache_mode}_P{self.seacache_power_exp}"
      if self.seacache_feature_shape is not None:
        base_str += "_G" + "x".join(str(dim) for dim in self.seacache_feature_shape)
      if self.seacache_ab_schedule is not None:
        base_str += "_ABS"

    if self.enable_softcache:
      base_str += (f"_SOFT_T{self.softcache_tau:g}_J{self.softcache_jf_max:g}"
                   f"_S{self.softcache_sigma_hi:g}"
                   f"_R{self.softcache_raw_rel_l1_max:g}")

    if normalize_cache_mode(self.mode) == "v2":
      base_str += "_V2"

    return base_str


@dataclasses.dataclass
class ExtraCacheConfig:
  """Internal extra cache controls that are rarely needed in user code."""

  # Some other not very important settings for Dual Block Cache.
  # NOTE: These flags maybe deprecated in the future and users
  # should never use these extra configurations in their cases.

  # l1_hidden_states_diff_threshold (`float`, *optional*, defaults to None):
  #     The hidden states diff threshold for DBCache if use hidden_states as
  #     cache (not residual).
  l1_hidden_states_diff_threshold: float = None
  # important_condition_threshold (`float`, *optional*, defaults to 0.0):
  #     Only select the most important tokens while calculating the l1 diff.
  important_condition_threshold: float = 0.0
  # downsample_factor (`int`, *optional*, defaults to 1):
  #     Downsample factor for Fn buffer, in order the save GPU memory.
  downsample_factor: int = 1


@dataclasses.dataclass
class DBCacheConfig(BasicCacheConfig):
  """Named alias of `BasicCacheConfig` for the DBCache runtime."""

  pass
