"""Frozen configuration of the released 482B MAGI-2 transformer (``sand-ai/MAGI-2``).

Mirrors ``vllm-omni/vllm_omni/diffusion/models/magi2/configuration.py`` (Apache-2.0, Copyright
(c) 2026 SandAI) with explicit JSON-safe :meth:`to_dict` / :meth:`from_dict` so the runtime can be
rebuilt from a checkpoint or thin-artifact ``config.json`` without diffusers ``ConfigMixin``
magic. Defaults are the released architecture, not tunables: changing them makes the released
weights unloadable.

The formal network is not the 114B Preview network (``configuration.py`` in this package): it uses
64 query / 8 KV heads, a projected multi-head MoE with ``W_gate_up`` / ``W_down`` banks and a
single FP32 mHC projection per branch.
"""

import dataclasses
from typing import Any, Dict

__all__ = [
  "MAGI2_FORMAL_CONFIG",
  "Magi2FormalConfig",
  "Magi2FormalMoEConfig",
]


@dataclasses.dataclass(frozen=True)
class Magi2FormalMoEConfig:
  """Multi-head MoE settings of the formal MAGI-2 transformer.

  :param num_heads: MoE heads; ``hidden_size`` of one head is split across them (16 in the release,
    so TP8 gives the two unpadded local heads FlashInfer requires).
  :param num_experts: Experts per head.
  :param top_k: Experts activated per token and head.
  :param route_scale: Constant scale applied to the L1-normalized routing probabilities.
  :param layers: Layer indices whose MLP is an MoE layer (the rest are dense).
  :param expert_intermediate_size: Hidden width of one routed expert.
  :param shared_expert_intermediate_size: Hidden width of the always-on shared expert.
  :param modality_specific_expert_intermediate_size: Hidden width of the per-modality shared
    expert.
  :param split_merge_intermediate_size: Width the hidden is projected to before the routed
    experts; ``None`` keeps the model hidden width.
  :param norm_eps: Lower bound of the routing normalization denominator.
  :param swiglu_alpha: Sigmoid slope of the released SwiGLU7 activation.
  :param swiglu_limit: Gate upper clamp and linear two-sided clamp.
  """

  num_heads: int = 16
  num_experts: int = 256
  top_k: int = 8
  route_scale: float = 5.16
  layers: tuple = tuple(range(2, 38))
  expert_intermediate_size: int = 2048
  shared_expert_intermediate_size: int = 2048
  modality_specific_expert_intermediate_size: int = 2048
  split_merge_intermediate_size: int = 8192
  norm_eps: float = 1e-12
  swiglu_alpha: float = 1.702
  swiglu_limit: float = 7.0

  def __post_init__(self) -> None:
    if self.num_heads <= 0 or self.num_experts <= 0:
      raise ValueError("MAGI-2 MoE head and expert counts must be positive")
    if not 0 < self.top_k <= self.num_experts:
      raise ValueError("MAGI-2 MoE top_k must be in [1, num_experts]")
    if not (self.route_scale > 0.0) or self.route_scale == float("inf"):
      raise ValueError("MAGI-2 MoE route_scale must be positive and finite")
    if not (self.norm_eps > 0.0) or self.norm_eps == float("inf"):
      raise ValueError("MAGI-2 MoE norm_eps must be positive and finite")
    if self.swiglu_alpha != self.swiglu_alpha or self.swiglu_alpha in (float("inf"), float("-inf")):
      raise ValueError("MAGI-2 MoE swiglu_alpha must be finite")
    if not (self.swiglu_limit > 0.0):
      raise ValueError("MAGI-2 MoE swiglu_limit must be positive or +inf")
    if self.split_merge_intermediate_size is not None and self.split_merge_intermediate_size <= 0:
      raise ValueError("MAGI-2 MoE split_merge_intermediate_size must be positive")

  def to_dict(self) -> Dict[str, Any]:
    """Return a JSON-safe mapping of every field.

    :returns: Plain dict with list-valued fields converted from tuples.
    """

    payload = dataclasses.asdict(self)
    payload["layers"] = [int(index) for index in self.layers]
    return payload

  @classmethod
  def from_dict(cls, config: Dict[str, Any]) -> "Magi2FormalMoEConfig":
    """Build a validated MoE config from a plain mapping.

    :param config: Canonical field names or the released ``moe_config`` aliases.
    :returns: A validated instance.
    """

    config = dict(config or {})
    if "moe_layers" in config and "layers" not in config:
      config["layers"] = config.pop("moe_layers")
    if config.get("layers") is not None:
      config["layers"] = tuple(int(index) for index in config["layers"])
    known = {field.name for field in dataclasses.fields(cls)}
    config = {key: value for key, value in config.items() if key in known and value is not None}
    return cls(**config)


@dataclasses.dataclass(frozen=True)
class Magi2FormalConfig:
  """Architecture of the released 482B MAGI-2 transformer.

  :param num_layers: Transformer depth.
  :param hidden_size: Width of one residual stream; the model carries ``num_streams`` of them.
  :param head_dim: Attention head width.
  :param num_heads_q: Query head count.
  :param num_heads_kv: Key/value head count (grouped-query attention).
  :param video_in_channels: Video latent channels entering the pre-adapter.
  :param audio_in_channels: Audio latent channels entering the pre-adapter.
  :param text_in_channels: Text embedding width entering the pre-adapter.
  :param intermediate_size: Width of the dense SwiGLU MLPs (layers outside ``moe.layers``).
  :param multimodal_layers: Layers whose norms and projections keep one weight per modality.
  :param use_multimodal_rope: Add the raw text-order axis next to ``(t, h, w)``.
  :param num_streams: Number of residual streams carried through every layer.
  :param sinkhorn_iterations: Sinkhorn-Knopp iterations of the mHC residual matrix.
  :param sinkhorn_epsilon: Numerical epsilon of the Sinkhorn normalization.
  :param moe: MoE settings.
  :param packed_experts: Build routed experts as parameter-free packed FlashInfer shells.
  """

  num_layers: int = 40
  hidden_size: int = 6144
  head_dim: int = 128
  num_heads_q: int = 64
  num_heads_kv: int = 8
  video_in_channels: int = 48
  audio_in_channels: int = 64
  text_in_channels: int = 5120
  intermediate_size: int = 16384
  multimodal_layers: tuple = (0, 1, 38, 39)
  use_multimodal_rope: bool = True
  num_streams: int = 4
  sinkhorn_iterations: int = 20
  sinkhorn_epsilon: float = 1e-12
  moe: Magi2FormalMoEConfig = dataclasses.field(default_factory=Magi2FormalMoEConfig)
  packed_experts: bool = False

  @property
  def virtual_width(self) -> int:
    """Flattened width of the mHC stream stack."""

    return self.hidden_size * self.num_streams

  @property
  def rope_dim(self) -> int:
    """Rotary width per head: ``rope_dim // 8`` bands on each of the four (or three) axes."""

    return self.hidden_size // self.num_heads_q

  @property
  def moe_width(self) -> int:
    """Width of the routed-expert input (``split_merge_intermediate_size`` or hidden)."""

    return self.moe.split_merge_intermediate_size or self.hidden_size

  def validate(self) -> None:
    """Reject configurations the released checkpoint cannot run.

    :raises ValueError: When a head/width relation, layer index or RoPE width is invalid.
    """

    if not isinstance(self.packed_experts, bool):
      raise ValueError("MAGI-2 packed_experts must be a bool")
    if self.num_layers <= 0 or self.hidden_size <= 0 or self.head_dim <= 0:
      raise ValueError("MAGI-2 layer/hidden/head dimensions must be positive")
    if self.num_heads_q <= 0 or self.num_heads_kv <= 0:
      raise ValueError("MAGI-2 attention head counts must be positive")
    if self.num_heads_q % self.num_heads_kv:
      raise ValueError(f"num_heads_q ({self.num_heads_q}) must be a multiple of "
                       f"num_heads_kv ({self.num_heads_kv})")
    if self.hidden_size % self.num_heads_q:
      raise ValueError("hidden_size must be divisible by num_heads_q for the rotary width")
    if self.num_streams <= 0:
      raise ValueError("MAGI-2 mHC num_streams must be positive")
    if self.sinkhorn_iterations < 0:
      raise ValueError("MAGI-2 sinkhorn_iterations must be non-negative")
    if self.moe_width % self.moe.num_heads:
      raise ValueError(f"MoE width {self.moe_width} does not split into {self.moe.num_heads} heads")
    rope_dim = self.rope_dim
    if rope_dim <= 0 or rope_dim % 8:
      raise ValueError(f"rope_dim ({rope_dim}) must be positive and divisible by 8")
    axes = 4 if self.use_multimodal_rope else 3
    if 2 * axes * (rope_dim // 8) > self.head_dim:
      raise ValueError("RoPE features exceed the attention head dimension")
    layer_ids = set(range(self.num_layers))
    if not set(self.multimodal_layers).issubset(layer_ids):
      raise ValueError("multimodal layer index is outside the transformer")
    if not set(self.moe.layers).issubset(layer_ids):
      raise ValueError("MoE layer index is outside the transformer")

  def to_dict(self) -> Dict[str, Any]:
    """Return a JSON-safe mapping of the whole formal config.

    :returns: Plain dict (tuples become lists, nested MoE config becomes a dict).
    """

    return {
      "num_layers": int(self.num_layers),
      "hidden_size": int(self.hidden_size),
      "head_dim": int(self.head_dim),
      "num_heads_q": int(self.num_heads_q),
      "num_heads_kv": int(self.num_heads_kv),
      "video_in_channels": int(self.video_in_channels),
      "audio_in_channels": int(self.audio_in_channels),
      "text_in_channels": int(self.text_in_channels),
      "intermediate_size": int(self.intermediate_size),
      "multimodal_layers": [int(index) for index in self.multimodal_layers],
      "use_multimodal_rope": bool(self.use_multimodal_rope),
      "num_streams": int(self.num_streams),
      "sinkhorn_iterations": int(self.sinkhorn_iterations),
      "sinkhorn_epsilon": float(self.sinkhorn_epsilon),
      "moe": self.moe.to_dict(),
      "packed_experts": self.packed_experts,
    }

  @classmethod
  def from_dict(cls, config: Dict[str, Any]) -> "Magi2FormalConfig":
    """Build a validated config from a plain mapping.

    Accepts the canonical :meth:`to_dict` keys, the released ``config.json`` aliases
    (``mm_layers``, ``mhc_config.num_stream``, ``moe_config.moe_layers``) and ignores unknown
    extras such as diffusers ``_class_name`` keys or runtime-only MoE flags.

    :param config: Mapping with architecture fields; absent keys keep their defaults.
    :returns: A validated config instance.
    """

    config = dict(config or {})
    if "mm_layers" in config and "multimodal_layers" not in config:
      config["multimodal_layers"] = config.pop("mm_layers")
    mhc_config = config.pop("mhc_config", None)
    if isinstance(mhc_config, dict):
      if "num_stream" in mhc_config:
        config.setdefault("num_streams", mhc_config["num_stream"])
      for key in ("sinkhorn_iterations", "sinkhorn_epsilon"):
        if key in mhc_config:
          config.setdefault(key, mhc_config[key])
    moe_config = config.pop("moe_config", None)
    moe = config.get("moe")
    if moe is None and isinstance(moe_config, dict):
      moe = dict(moe_config)
    if isinstance(moe, dict):
      config["moe"] = Magi2FormalMoEConfig.from_dict(moe)
    elif isinstance(moe, Magi2FormalMoEConfig):
      pass
    else:
      config.pop("moe", None)
    if config.get("multimodal_layers") is not None:
      config["multimodal_layers"] = tuple(int(index) for index in config["multimodal_layers"])
    known = {field.name for field in dataclasses.fields(cls)}
    config = {key: value for key, value in config.items() if key in known and value is not None}
    instance = cls(**config)
    instance.validate()
    return instance


MAGI2_FORMAL_CONFIG = Magi2FormalConfig()
