"""Exact AdaLN plan memoization for the MiniMax-H3 family.

Every block of a MiniMax-H3 transformer keeps one `adaln_proj` projection of shape
`(6 * hidden * 3, time_embed_dim)`: 520 MiB per block, 24.2 GiB over 50 blocks, i.e. 40 % of the
62 GiB checkpoint. Its output -- the six `shift / scale / gate` tables the block indexes by
`(timestep, modality)` -- depends only on the timestep embedding, and the released checkpoints
sample on a **fixed** sigma grid. So the tables are a pure function of a handful of vectors:

* six sampling steps (one per output head), each with its own timestep;
* for reference-image editing, one extra level (`t = 0.999`) that the reference rows are pinned at,
  so those steps carry a two-row timestep vector instead of a one-row one.

This module computes those tables once with the weights in place, keeps the small results
(~19 MiB in total) on the device and leaves the 24.2 GiB of weights on the host. That removes the
per-step host-to-device streaming `--adaln-host-residency` performs, which is the dominant cost of a
bfloat16 run: 24.2 GiB per step at ~29 GB/s is about a second per step, and context parallelism
cannot divide it (every rank reads all 50 tables).

In eager and `compile_repeated_blocks` runs, memoization is **exact**: a table is reused only when
`temb` bytes match a precomputed entry for the same `linear` weights, and any unseen timestep misses
and streams the weight to the device to recompute and cache the table -- correct, just as slow as
the unprecomputed path. Under full-graph `torch.compile` and CUDA Graph capture, blocks match `temb`
directly on device against a shared non-persistent `_adaln_known_tembs_{num_rows}` buffer with
`torch.isclose(..., rtol=1e-5, atol=1e-5)` and select from the precomputed bank with a trailing
all-`NaN` sentinel so graph breaks or unseen timesteps never silently return stale entries.

Reference implementations: sglang's `minimax_h3_adaln_online` (config
`_configure_online_adaln`, "avoid keeping 24.2 GiB of constant AdaLN projections resident") and
vllm-omni's `MiniMaxH3RuntimeAdalnCache` ("exact AdaLN memoization ... reused only for identical
inputs and unchanged weights").
"""

from dataclasses import dataclass, field
from itertools import chain
import types
import weakref
from typing import Dict, List, Sequence, Tuple

import torch
from diffusers.models.modeling_utils import get_parameter_dtype

from ..distributed.context_parallel.hooks import unwrap_module
from ..logger import init_logger
from ..platforms import current_platform

logger = init_logger(__name__)

# Report the hit rate once the cache is clearly not being used as intended, and stop growing a table
# that a mistaken grid keeps missing on.
_MISS_REPORT_EVERY = 64
_MISS_CACHE_LIMIT = 128


@dataclass
class _AdalnPlanContext:
  """Per-transformer AdaLN plan lookup state shared by `time_embedder` and every block."""

  key_to_idx: Dict[bytes, Tuple[int, int]]
  sentinel_by_rows: Dict[int, int]
  active_idx_buf: torch.Tensor | None
  active_is_miss: bool = False
  compiled_lookup: bool = False
  last_eager_temb_ref: weakref.ReferenceType | None = None
  last_eager_key: bytes | None = None
  last_eager_hit: Tuple[int, int] | None = None
  stats: Dict[str, int] = field(default_factory=lambda: {"hits": 0, "misses": 0})


def _temb_key(temb: torch.Tensor) -> bytes:
  """Return a byte-exact identity of one timestep-embedding batch.

  The tables are keyed on the embedding rather than on the timestep values: two grids that produce
  the same embedding must share the table, and a value that differs in the last bit must not.

  :param temb: Timestep embedding of shape `(num_timesteps, time_embed_dim)`.
  :returns: The raw bytes of the embedding, in float32.
  """
  return temb.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()


def _make_time_embedder_hook(ctx: _AdalnPlanContext):

  def _post_forward(
    module: torch.nn.Module,
    _args: tuple,
    output: torch.Tensor,
  ) -> None:
    if not torch.compiler.is_compiling():
      key = _temb_key(output)
      hit = ctx.key_to_idx.get(key)
      ctx.compiled_lookup = False
      ctx.last_eager_temb_ref = weakref.ref(output)
      ctx.last_eager_key = key
      ctx.last_eager_hit = hit
      ctx.active_is_miss = hit is None
      next_idx = hit[1] if hit is not None else ctx.sentinel_by_rows.get(output.size(0), 0)
      ctx.active_idx_buf.fill_(next_idx)
      return
    ctx.compiled_lookup = True
    num_rows = output.size(0)
    known = getattr(module, f"_adaln_known_tembs_{num_rows}", None)
    if known is None:
      raise RuntimeError(
        f"AdaLN online plan has no precomputed tables for num_timesteps={num_rows}.")
    # Inductor Triton fusion on FP32 time_proj/time_embedder drifts ~1e-7 from eager ATen;
    # rtol=1e-5/atol=1e-5 absorbs 1-2 ULP fusion noise while rejecting unannounced timesteps.
    matches = torch.isclose(
      known,
      output.to(torch.float32).unsqueeze(0),
      rtol=1e-5,
      atol=1e-5,
    ).all(dim=(1, 2))
    idx = torch.where(matches.any(), matches.to(torch.int64).argmax(), known.size(0)).view(1)
    module._adaln_active_idx.copy_(idx)

  return _post_forward


def _adaln_eager_forward(
  self: torch.nn.Module,
  ctx: _AdalnPlanContext,
  temb: torch.Tensor,
):
  last_temb = None if ctx.last_eager_temb_ref is None else ctx.last_eager_temb_ref()
  if temb is not last_temb:
    key = _temb_key(temb)
    ctx.last_eager_temb_ref = weakref.ref(temb)
    ctx.last_eager_key = key
    ctx.last_eager_hit = ctx.key_to_idx.get(key)
  if ctx.last_eager_hit is None:
    packed = self._adaln_miss_recompute(temb)
  else:
    num_rows, plan_idx = ctx.last_eager_hit
    ctx.stats["hits"] += 1
    packed = getattr(self, f"_adaln_bank_{num_rows}")[plan_idx]
  return packed.unbind(0) if self._adaln_is_tuple else packed[0]


def _adaln_cached_forward(self: torch.nn.Module, temb: torch.Tensor):
  ctx: _AdalnPlanContext = self._adaln_plan_ctx
  if not torch.compiler.is_compiling():
    return _adaln_eager_forward(self, ctx, temb)
  if ctx.active_idx_buf is None:
    raise RuntimeError(
      "Compiled AdaLN plan cache requires a `time_embedder` submodule on the transformer.")
  if not ctx.compiled_lookup and ctx.active_is_miss:
    packed = self._adaln_miss_recompute(temb)
    return packed.unbind(0) if self._adaln_is_tuple else packed[0]
  num_rows = temb.size(0)
  bank = getattr(self, f"_adaln_bank_{num_rows}", None)
  if bank is None:
    raise RuntimeError(f"AdaLN online plan has no precomputed tables for num_timesteps={num_rows}.")
  packed = bank.index_select(0, self._adaln_active_idx).squeeze(0)
  return packed.unbind(0) if self._adaln_is_tuple else packed[0]


def _linear_weight_device(linear: torch.nn.Module) -> torch.device:
  return next(chain(linear.parameters(), linear.buffers())).device


def _modulation_modules(transformer: torch.nn.Module) -> List[Tuple[str, torch.nn.Module]]:
  """Collect every module that projects the timestep embedding into block modulation.

  :param transformer: MiniMax-H3(-Image) transformer.
  :returns: `(name, module)` pairs holding an `adaln_proj` projection.
  """
  return [(name, module) for name, module in transformer.named_modules()
          if name.endswith("adaln_proj") and hasattr(module, "linear")]


def adaln_plan_tembeddings(
  transformer: torch.nn.Module,
  timestep_sets: Sequence[Sequence[float]],
) -> List[torch.Tensor]:
  """Build the timestep embeddings a fixed sampling grid will produce.

  :param transformer: MiniMax-H3(-Image) transformer whose `time_proj` / `time_embedder` define the
    embedding.
  :param timestep_sets: One sequence of timestep values per distinct embedding, already in the order
    the pipeline's `torch.unique(..., sorted=True)` produces.
  :returns: One embedding per entry of `timestep_sets`, bit-identical to what `forward` builds.
  """
  root = unwrap_module(transformer)
  embedder_dtype = get_parameter_dtype(root.time_embedder)
  device = next(root.time_embedder.parameters()).device
  embeddings = []
  with torch.no_grad():
    for values in timestep_sets:
      timesteps = torch.tensor(list(values), dtype=torch.float32, device=device)
      embeddings.append(root.time_embedder(root.time_proj(timesteps).to(embedder_dtype)))
  return embeddings


def install_adaln_plan_cache(
  transformer: torch.nn.Module,
  tembeddings: Sequence[torch.Tensor],
  compute_device: str | torch.device,
  keep_weights_on: str | torch.device = "cpu",
) -> Tuple[int, int]:
  """Precompute the AdaLN tables of every block and move their weights off the device.

  The tables are built one block at a time: 520 MiB of projection is onloaded, used, and parked
  again, so the device never holds more than one of them. Building them all up front would need the
  full 62 GiB of checkpoint resident even though 24 GiB of it is dead weight afterwards.

  :param transformer: MiniMax-H3(-Image) transformer, already on its execution device and already
    parallelized (a tensor-parallel plan shards `adaln_proj.linear`, and the tables must be built
    from the sharded projection so that they carry the all-gathered result).
  :param tembeddings: Timestep embeddings from :func:`adaln_plan_tembeddings`.
  :param compute_device: Device the forward runs on.
  :param keep_weights_on: Device the `adaln_proj` weights are parked on afterwards.
  :returns: `(number of plans, number of modulation modules)`.
  """
  root = unwrap_module(transformer)
  modules = _modulation_modules(root)
  if not modules:
    raise ValueError("No `adaln_proj` modulation table was found on this transformer; "
                     "--adaln-online only applies to the MiniMax-H3 family.")
  if not tembeddings:
    raise ValueError("AdaLN plan cache requires at least one timestep embedding.")
  device = torch.device(compute_device)
  park_device = torch.device(keep_weights_on)

  key_to_idx: Dict[bytes, Tuple[int, int]] = {}
  grouped_tembs: Dict[int, List[torch.Tensor]] = {}
  for temb in tembeddings:
    key = _temb_key(temb)
    if key in key_to_idx:
      continue
    num_rows = temb.size(0)
    group = grouped_tembs.setdefault(num_rows, [])
    key_to_idx[key] = (num_rows, len(group))
    group.append(temb)

  # Restore original forwards and drop stale buffers so re-installing stays idempotent.
  time_embedder = getattr(root, "time_embedder", None)
  has_time_embedder = isinstance(time_embedder, torch.nn.Module)
  cleanup_targets = [module for _, module in modules]
  if has_time_embedder:
    cleanup_targets.append(time_embedder)
  for target in cleanup_targets:
    orig_forward = getattr(target, "_adaln_original_forward", None)
    if orig_forward is not None:
      target.forward = orig_forward
    for buf_name in [
        name for name in list(target._buffers)
        if name.startswith(("_adaln_bank_", "_adaln_known_tembs_")) or name == "_adaln_active_idx"
    ]:
      del target._buffers[buf_name]

  grouped_plans: Dict[int, Dict[int, List[torch.Tensor]]] = {
    id(module): {
      num_rows: []
      for num_rows in grouped_tembs
    }
    for _, module in modules
  }
  is_tuple_map: Dict[int, bool] = {}
  # Run without autograd: local CLI calls outside no_grad would otherwise retain saved CUDA
  # weights (~24.2 GiB) through the cached plan tensors even after parking on host.
  with torch.no_grad():
    for _, module in modules:
      if _linear_weight_device(module.linear) != device:
        module.to(device)
      for num_rows, group in grouped_tembs.items():
        for temb in group:
          out = module(temb)
          is_tuple = isinstance(out, tuple)
          is_tuple_map[id(module)] = is_tuple
          packed = (torch.stack(out, dim=0).contiguous()
                    if is_tuple else out.unsqueeze(0).contiguous())
          grouped_plans[id(module)][num_rows].append(packed)
      # Native .to() parks both plain and TP-sharded weights off CUDA.
      module.to(park_device)
  if (current_platform.is_accelerator_available() and device.type == current_platform.device_type
      and park_device.type != device.type):
    # Return freed accelerator allocator segments (e.g. parked TP shards) before later allocations.
    current_platform.empty_cache()

  active_idx_buf = (torch.zeros(1, dtype=torch.int64, device=device) if has_time_embedder else None)
  ctx = _AdalnPlanContext(
    key_to_idx=key_to_idx,
    sentinel_by_rows={
      num_rows: len(group)
      for num_rows, group in grouped_tembs.items()
    },
    active_idx_buf=active_idx_buf,
  )
  old_hook = getattr(root, "_adaln_time_embedder_hook", None)
  if has_time_embedder and old_hook is not None:
    old_hook.remove()
  if has_time_embedder:
    with torch.no_grad():
      for num_rows, group in grouped_tembs.items():
        known = torch.stack(
          [t.detach().to(device=device, dtype=torch.float32).contiguous() for t in group],
          dim=0).contiguous()
        time_embedder.register_buffer(f"_adaln_known_tembs_{num_rows}", known, persistent=False)
    time_embedder.register_buffer("_adaln_active_idx", active_idx_buf, persistent=False)
    root._adaln_time_embedder_hook = time_embedder.register_forward_hook(
      _make_time_embedder_hook(ctx))

  def _install(module: torch.nn.Module) -> None:
    is_tuple = is_tuple_map[id(module)]
    original_forward = module.forward
    module._adaln_original_forward = original_forward
    weight_device = _linear_weight_device(module.linear)
    miss_plans: Dict[bytes, torch.Tensor] = {}

    @torch.compiler.disable
    def _recompute_miss(temb: torch.Tensor) -> torch.Tensor:
      last_temb = None if ctx.last_eager_temb_ref is None else ctx.last_eager_temb_ref()
      key = ctx.last_eager_key if temb is last_temb else _temb_key(temb)
      cached = miss_plans.get(key)
      if cached is not None:
        ctx.stats["hits"] += 1
        return cached
      ctx.stats["misses"] += 1
      if ctx.stats["misses"] == 1:
        logger.warning(
          "AdaLN plan cache miss: a timestep outside the announced sampling grid reached %s. The "
          "table is recomputed with the weights on %s and cached.", module.__class__.__name__,
          weight_device)
      elif ctx.stats["misses"] == _MISS_REPORT_EVERY:
        logger.warning(
          "AdaLN plan cache: %d misses against %d hits; the announced sampling grid does not match "
          "the one the pipeline runs, so --adaln-online is not saving anything.",
          ctx.stats["misses"], ctx.stats["hits"])
      if _linear_weight_device(module.linear) != device:
        for child in module.children():
          child.to(device)
      with torch.no_grad():
        out = original_forward(temb)
        plan = torch.stack(out, dim=0).contiguous() if is_tuple else out.unsqueeze(0).contiguous()
      # Cap the table: a grid the caller did not announce would otherwise grow it without bound.
      if ctx.stats["misses"] <= _MISS_CACHE_LIMIT:
        miss_plans[key] = plan
      if _linear_weight_device(module.linear) != weight_device:
        for child in module.children():
          child.to(weight_device)
      return plan

    with torch.no_grad():
      for num_rows, plans_list in grouped_plans[id(module)].items():
        # Append a trailing NaN sentinel row so unannounced timesteps inside a compiled full graph
        # or CUDA Graph fail visibly instead of silently indexing plan 0.
        sentinel = torch.full_like(plans_list[0], float("nan"))
        bank = torch.stack([*plans_list, sentinel], dim=0).contiguous()
        module.register_buffer(f"_adaln_bank_{num_rows}", bank, persistent=False)
    if active_idx_buf is not None:
      module.register_buffer("_adaln_active_idx", active_idx_buf, persistent=False)
    module._adaln_plan_ctx = ctx
    module._adaln_is_tuple = is_tuple
    module._adaln_miss_recompute = _recompute_miss
    module.forward = types.MethodType(_adaln_cached_forward, module)

  for _, module in modules:
    _install(module)

  logger.info(
    f"Installed {len(key_to_idx)} AdaLN plans per block over {len(modules)} modulation tables; "
    f"parked on {park_device}.")
  return len(key_to_idx) * len(modules), len(modules)


def timestep_sets_from_pipeline(pipe) -> List[List[float]]:
  """Read the fixed sampling grid of a MiniMax-H3 pipeline.

  The noise level the conditioning rows are pinned at is named after the task that first needed it:
  MiniMax-H3's own pipelines expose `reference_noise_aug`, while P-Image-OSS calls the same constant
  `keyframe_noise_aug`. Reading only the first name silently drops the two-row timestep vectors the
  `image_conditioned` workflow visits, and every one of those steps then misses the memoized table
  and streams its 520 MiB projection again -- correct, but no faster than `--adaln-host-residency`.

  :param pipe: MiniMax-H3(-Image) modular pipeline.
  :returns: One sorted timestep vector per distinct embedding the grid produces.
  :raises ValueError: When the pipeline does not expose its `sample_sigmas`.
  """
  sigmas = getattr(getattr(pipe, "config", None), "sample_sigmas", None)
  if sigmas is None:
    raise ValueError("--adaln-online reads the checkpoint's fixed sampling grid from "
                     "`config.sample_sigmas`, which this pipeline does not expose.")
  reference_level = getattr(pipe, "reference_noise_aug", None)
  if reference_level is None:
    reference_level = getattr(pipe, "keyframe_noise_aug", None)
    if reference_level is not None:
      logger.info(
        "Reading the conditioning noise level from `keyframe_noise_aug` (%.6g): this pipeline names "
        "the constant after keyframes instead of references.", reference_level)
  return minimax_h3_adaln_timestep_sets(sigmas, reference_level)


def minimax_h3_adaln_timestep_sets(sigmas: Sequence[float],
                                   reference_level: float | None = None) -> List[List[float]]:
  """Turn a MiniMax-H3 sampling grid into the distinct timestep vectors it visits.

  The schedule is `timesteps = 1 - sigmas[:-1]`; the reference rows of an edit request are pinned at
  `reference_level`, so those steps carry a two-row vector sorted ascending, exactly as
  `torch.unique(..., sorted=True)` orders them.

  :param sigmas: The checkpoint's `sample_sigmas`, including the trailing `0.0`.
  :param reference_level: Conditioning level the reference rows are held at, or None for a
    text-to-image-only run.
  :returns: One sorted timestep vector per distinct embedding.
  """
  timesteps = [1.0 - float(sigma) for sigma in sigmas[:-1]]
  sets = [[step] for step in timesteps]
  if reference_level is not None:
    level = float(reference_level)
    for step in timesteps:
      if step != level:
        sets.append(sorted([step, level]))
  return sets
