import inspect
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
from diffusers import GlmImageTransformer2DModel
from diffusers.models.transformers.transformer_glm_image import GlmImageTransformerBlock
from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor.parallel import (
  ColwiseParallel,
  ParallelStyle,
  RowwiseParallel,
)

from ...logger import init_logger
from ..config import ParallelismConfig
from ..context_parallel import (
  _ContextParallelInput,
  _ContextParallelModelPlan,
  _ContextParallelOutput,
)
from ..tensor_parallel import parallelize_module
from ..utils import shard_div_attr
from .register import (
  ContextParallelismPlanner,
  ContextParallelismPlannerRegister,
  TensorParallelismPlanner,
  TensorParallelismPlannerRegister,
)

logger = init_logger(__name__)


def _glyph_token_slice(seq_len: int, world_size: int, rank: int,
                       ulysses_anything: bool) -> Tuple[int, int]:
  """Compute one CP rank's half-open token range for the glyph text stream.

  :param seq_len: Glyph sequence length (`encoder_hidden_states.size(1)`).
  :param world_size: Context-parallel world size.
  :param rank: Rank inside the flattened context-parallel mesh.
  :param ulysses_anything: Whether uneven UAA partitioning is enabled.
  :returns: Half-open `(start, end)` token range owned by `rank`.
  """

  if seq_len == 0:
    return 0, 0
  base, remainder = divmod(seq_len, world_size)
  if remainder and not ulysses_anything:
    raise ValueError(
      f"GLM-Image glyph token length {seq_len} is not divisible by the context-parallel size "
      f"{world_size}. Add `ulysses_anything=true` to `--parallel-config` (for example "
      f"'ulysses={world_size},ulysses_anything=true') so the text stream is sharded unevenly.")
  # Mirrors `torch.tensor_split`, the sharder used by the image tokens and RoPE table.
  start = rank * base + min(rank, remainder)
  return start, start + base + (1 if rank < remainder else 0)


def _apply_glyph_cp_patch(transformer: nn.Module) -> None:
  """Shard the glyph text stream of one GLM-Image transformer during CP.

  `GlmImageAttnProcessor` concatenates the text and image streams into one joint sequence, so a
  replicated glyph stream would appear once per CP rank after Ulysses all-to-all and silently
  corrupt the attention weights. The per-rank text slice is installed on this instance only
  (`transformer.glyph_projector.forward`); the `FeedForward` class is never touched because the
  same class also implements the image FFN and `prior_projector`.

  :param transformer: GLM-Image transformer receiving the CP patch.
  """

  projector = getattr(transformer, "glyph_projector", None)
  if projector is None or getattr(projector, "_cp_glyph_patch", False):
    return
  original_forward = projector.forward

  def _cp_glyph_forward(x: torch.Tensor) -> torch.Tensor:
    out = original_forward(x)
    cp_config = getattr(transformer, "_cp_config", None)
    if cp_config is None or int(getattr(cp_config, "_world_size", 1) or 1) <= 1:
      return out
    mesh = cp_config._flattened_mesh
    start, end = _glyph_token_slice(
      int(out.size(1)),
      int(mesh.size()),
      int(dist.get_rank(mesh.get_group())),
      bool(cp_config.ulysses_anything),
    )
    return out[:, start:end].contiguous()

  projector.forward = _cp_glyph_forward
  projector._cp_glyph_patch = True


def _kv_cache_modes(kv_caches) -> set:
  """Return the set of per-layer KV cache modes carried by one `GlmImageKVCache`.

  :param kv_caches: Optional `GlmImageKVCache` (or a single layer cache).
  :returns: Set of layer `mode` values; empty when no cache is attached.
  """

  if kv_caches is None:
    return set()
  layers = getattr(kv_caches, "caches", None)
  if layers is None:
    return {getattr(kv_caches, "mode", None)}
  return {getattr(layer, "mode", None) for layer in layers}


def _kv_cache_unsupported_modes(kv_caches) -> set:
  """Return the layer KV cache modes that the GLM-Image CP path refuses.

  Text-to-image runs pass a `GlmImageKVCache` whose layers keep `mode=None`, so the predicate keys
  on the layer modes rather than on the container being present.

  :param kv_caches: Optional `GlmImageKVCache` passed to `GlmImageTransformer2DModel.forward`.
  :returns: Non-`None` modes found in the cache.
  """

  return {mode for mode in _kv_cache_modes(kv_caches) if mode is not None}


def _kv_caches_arg_index(transformer_cls: type) -> int | None:
  """Return the positional index of `kv_caches` in the transformer forward signature.

  :param transformer_cls: Transformer class whose forward signature is inspected.
  :returns: Index inside `args` (excluding `self`), or `None` when absent.
  """

  parameters = list(inspect.signature(transformer_cls.forward).parameters.keys())[1:]
  return parameters.index("kv_caches") if "kv_caches" in parameters else None


def _install_kv_mode_guard(transformer: nn.Module) -> None:
  """Reject KV-cache edit passes on the GLM-Image CP path (fail-closed).

  :param transformer: GLM-Image transformer that receives the pre-hook.
  """

  if getattr(transformer, "_cp_kv_mode_guard", False):
    return
  kv_index = _kv_caches_arg_index(type(transformer))

  @torch.compiler.disable
  def _reject_cp_kv_modes(_module: nn.Module, args, kwargs):
    cp_config = getattr(transformer, "_cp_config", None)
    if cp_config is None or int(getattr(cp_config, "_world_size", 1) or 1) <= 1:
      return
    kv_caches = kwargs.get("kv_caches")
    if kv_caches is None and kv_index is not None and len(args) > kv_index:
      kv_caches = args[kv_index]
    unsupported = _kv_cache_unsupported_modes(kv_caches)
    if unsupported:
      raise ValueError(
        "GLM-Image context parallelism supports text-to-image only (layer KV cache `mode=None`), "
        f"but got KV cache mode(s) {sorted(unsupported)}. Run image editing (IE2I) without "
        "context parallelism, or disable the KV cache on the CP path.")

  transformer.register_forward_pre_hook(_reject_cp_kv_modes, with_kwargs=True)
  transformer._cp_kv_mode_guard = True


@ContextParallelismPlannerRegister.register("GlmImageTransformer2DModel")
class GlmImageContextParallelismPlanner(ContextParallelismPlanner):
  """Hook-based context parallelism for GLM-Image.

  The transformer entry receives a 4D latent, so the split sits at the first denoising block and
  everything before it stays replicated:

  * `transformer_blocks.0` splits the image tokens (`hidden_states`, dim=1, 3D).
  * `rope` output-splits its `(cos, sin)` tables along dim=0 with the same partition, so each
    rank rotates its local image tokens with the matching positions.
  * `proj_out` gathers the token axis back before unpatchify.
  * The glyph text stream is sharded at `glyph_projector` (instance patch) because
    `GlmImageAttnProcessor` concatenates text and image tokens into one joint sequence: a
    replicated text stream would appear once per rank after Ulysses all-to-all. Text lengths are
    dynamic (`1` token for prompts without quoted text), so `ulysses_anything=true` is required
    when the glyph length is not divisible by the CP size; without UAA the glyph patch raises a
    clear `ValueError` instead of silently producing a wrong image.
  * Ring attention is rejected (dense joint attention; Ring needs equally sized chunks).

  `attention_mask` and caller-provided `image_rotary_emb` are not sharded: the stock
  `GlmImagePipeline` passes neither value.
  """

  def _apply(
    self,
    transformer: torch.nn.Module | None = None,
    parallelism_config: ParallelismConfig | None = None,
    **kwargs,
  ) -> _ContextParallelModelPlan:
    assert transformer is not None, "Transformer must be provided."
    assert parallelism_config is not None, "ParallelismConfig must be provided."
    if parallelism_config.ring_size is not None and parallelism_config.ring_size > 1:
      raise NotImplementedError(
        "GLM-Image context parallelism does not support Ring attention: the joint text/image "
        "sequence length is rarely divisible by the CP size and `ulysses_anything=true` only "
        "covers Ulysses. Use `--parallel-config ulysses=N` instead.")

    _apply_glyph_cp_patch(transformer)
    _install_kv_mode_guard(transformer)
    _cp_plan: _ContextParallelModelPlan = {
      "transformer_blocks.0": {
        "hidden_states": _ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
      },
      "rope": {
        0: _ContextParallelInput(split_dim=0, expected_dims=2, split_output=True),
        1: _ContextParallelInput(split_dim=0, expected_dims=2, split_output=True),
      },
      "proj_out": _ContextParallelOutput(gather_dim=1, expected_dims=3),
    }
    logger.debug(f"Generated GLM-Image CP plan: {_cp_plan}")
    return _cp_plan


@TensorParallelismPlannerRegister.register("GlmImageTransformer2DModel")
class GlmImageTensorParallelismPlanner(TensorParallelismPlanner):

  def _apply(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    tp_mesh = self.mesh(parallelism_config=parallelism_config)
    transformer, layer_plans = self.parallelize_transformer(
      transformer=transformer,
      tp_mesh=tp_mesh,
    )

    return transformer, layer_plans

  def parallelize_transformer(
    self,
    transformer: GlmImageTransformer2DModel,
    tp_mesh: DeviceMesh,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    layer_plans = []
    for _, block in transformer.transformer_blocks.named_children():
      assert isinstance(block, GlmImageTransformerBlock)
      shard_div_attr(block.attn1, "heads", tp_mesh.size())
      layer_plan = {
        "attn1.to_q": ColwiseParallel(),
        "attn1.to_k": ColwiseParallel(),
        "attn1.to_v": ColwiseParallel(),
        "attn1.to_out.0": RowwiseParallel(),
        "ff.net.0.proj": ColwiseParallel(),
        "ff.net.2": RowwiseParallel(),
      }
      parallelize_module(
        module=block,
        device_mesh=tp_mesh,
        parallelize_plan=layer_plan,
      )
      layer_plans.append(layer_plan)
    return transformer, layer_plans
