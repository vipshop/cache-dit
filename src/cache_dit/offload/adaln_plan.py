"""Exact AdaLN plan memoization for the MiniMax-H3 family.

Every block of a MiniMax-H3 transformer keeps one `adaln_proj` projection of shape
`(6 * hidden * 3, time_embed_dim)`: 520 MiB per block, 24.2 GiB over 50 blocks, i.e. 40 % of the
62 GiB checkpoint. Its output — the six `shift / scale / gate` tables the block indexes by
`(timestep, modality)` — depends on nothing but the timestep embedding, and the released checkpoints
sample on a **fixed** sigma grid. So the tables are a pure function of a handful of vectors:

* six sampling steps (one per output head), each with its own timestep;
* for reference-image editing, one extra level (`t = 0.999`) that the reference rows are pinned at,
  so those steps carry a two-row timestep vector instead of a one-row one.

This module computes those tables once with the weights in place, keeps the small results
(~19 MiB in total) on the device and leaves the 24.2 GiB of weights on the host. That removes the
per-step host-to-device streaming `--adaln-host-residency` performs, which is the dominant cost of a
bfloat16 run: 24.2 GiB per step at ~29 GB/s is about a second per step, and context parallelism
cannot divide it (every rank reads all 50 tables).

The memoization is **exact**, not an approximation: a table is reused only for a `temb` whose bytes
match the one it was computed from, and the same `linear` weights. A timestep the grid did not
announce is a miss: the weight is moved to the device for that call, the table is recomputed and
stored, and the weight goes back to the host — correct, just as slow as the unprecomputed path.

Reference implementations: sglang's `minimax_h3_adaln_online` (config
`_configure_online_adaln`, "avoid keeping 24.2 GiB of constant AdaLN projections resident") and
vllm-omni's `MiniMaxH3RuntimeAdalnCache` ("exact AdaLN memoization ... reused only for identical
inputs and unchanged weights").
"""

from itertools import count
import types
import weakref
from typing import Dict, List, Sequence, Tuple

import torch
from diffusers.models.modeling_utils import get_parameter_dtype
from torch.distributed.tensor import DTensor

from ..logger import init_logger

logger = init_logger(__name__)

# Report the hit rate once the cache is clearly not being used as intended, and stop growing a table
# that a mistaken grid keeps missing on.
_MISS_REPORT_EVERY = 64
_MISS_CACHE_LIMIT = 128

# Slot registry for zero-graph-break torch.compile lookup of packed AdaLN modulation plans.
# Each block stores its slot id in a non-persistent CPU int64 scalar buffer so all repeated blocks
# share a single compiled FX graph without guarding on per-block Python integer constants.
_ADALN_PLAN_SLOTS: Dict[int, weakref.ReferenceType[torch.nn.Module]] = {}
_ADALN_SLOT_IDS = count(1)


@torch.library.custom_op("cache_dit_adaln_ops::lookup", mutates_args=())
def _adaln_lookup(
  temb: torch.Tensor,
  slot_id: torch.Tensor,
  num_chunks: int,
  rows_per_t: int,
  hidden_size: int,
  out_dtype: torch.dtype,
) -> torch.Tensor:
  slot = int(slot_id.item())
  module_ref = _ADALN_PLAN_SLOTS.get(slot)
  module = module_ref() if module_ref is not None else None
  if module is None:
    raise RuntimeError(f"AdaLN plan slot {slot} is no longer active.")
  return module._adaln_plan_lookup(temb)


@_adaln_lookup.register_fake
def _adaln_lookup_fake(
  temb: torch.Tensor,
  slot_id: torch.Tensor,
  num_chunks: int,
  rows_per_t: int,
  hidden_size: int,
  out_dtype: torch.dtype,
) -> torch.Tensor:
  return torch.empty((num_chunks, temb.size(0) * rows_per_t, hidden_size),
                     dtype=out_dtype,
                     device=temb.device)


def _adaln_cached_forward(self: torch.nn.Module, temb: torch.Tensor):
  packed = _adaln_lookup(
    temb,
    self._adaln_slot_id,
    self._adaln_num_chunks,
    self._adaln_rows_per_t,
    self._adaln_hidden_size,
    self._adaln_out_dtype,
  )
  return packed.unbind(0) if self._adaln_is_tuple else packed[0]


def _temb_key(temb: torch.Tensor) -> bytes:
  """Return a byte-exact identity of one timestep-embedding batch.

  The tables are keyed on the embedding rather than on the timestep values: two grids that produce
  the same embedding must share the table, and a value that differs in the last bit must not.

  :param temb: Timestep embedding of shape `(num_timesteps, time_embed_dim)`.
  :returns: The raw bytes of the embedding, in float32.
  """
  return temb.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()


class _TembKeyMemo:
  """Cache the byte key of the timestep embedding shared by every block of one step.

  `forward` builds one `temb` per sampling step and hands the same tensor object to all 50 blocks,
  so the identity check keeps the conversion (a device-to-host copy) at once per step instead of
  once per block.
  """

  def __init__(self):
    self._temb: torch.Tensor | None = None
    self._key: bytes | None = None

  def __call__(self, temb: torch.Tensor) -> bytes:
    if temb is not self._temb:
      self._temb = temb
      self._key = _temb_key(temb)
    return self._key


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
  embedder_dtype = get_parameter_dtype(transformer.time_embedder)
  device = next(transformer.time_embedder.parameters()).device
  embeddings = []
  with torch.no_grad():
    for values in timestep_sets:
      timesteps = torch.tensor(list(values), dtype=torch.float32, device=device)
      embeddings.append(
        transformer.time_embedder(transformer.time_proj(timesteps).to(embedder_dtype)))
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
  modules = _modulation_modules(transformer)
  if not modules:
    raise ValueError("No `adaln_proj` modulation table was found on this transformer; "
                     "--adaln-online only applies to the MiniMax-H3 family.")
  key_memo = _TembKeyMemo()
  plans: Dict[int, Dict[bytes, torch.Tensor]] = {id(module): {} for _, module in modules}
  is_tuple_map: Dict[int, bool] = {}
  stats = {"hits": 0, "misses": 0}
  parked = 0
  # Run without autograd: local CLI calls outside no_grad would otherwise retain saved CUDA
  # weights (~24.2 GiB) through the cached plan tensors even after parking on host.
  with torch.no_grad():
    for _, module in modules:
      if module.linear.weight.device != torch.device(compute_device):
        module.to(compute_device)
      for temb in tembeddings:
        out = module(temb)
        is_tuple = isinstance(out, tuple)
        is_tuple_map[id(module)] = is_tuple
        # Pack tuple outputs into one contiguous `(K, rows, hidden)` tensor so the custom op returns
        # a single non-aliasing tensor and `unbind(0)` stays a zero-copy view inside Inductor.
        plans[id(module)][key_memo(temb)] = (torch.stack(out, dim=0).contiguous()
                                             if is_tuple else out.unsqueeze(0).contiguous())
      # A tensor-parallel plan shards the table, and a DTensor cannot be moved to the host: under TP
      # the shard stays resident (it is already divided by the TP size) and only the plans are reused.
      if not isinstance(module.linear.weight, DTensor):
        module.to(keep_weights_on)
        parked += 1

  device = torch.device(compute_device)
  sample_temb = tembeddings[0]
  sample_key = key_memo(sample_temb)

  def _install(module: torch.nn.Module) -> None:
    module_plans = plans[id(module)]
    is_tuple = is_tuple_map[id(module)]
    original_forward = module.forward
    weight_device = module.linear.weight.device

    def _lookup(temb: torch.Tensor) -> torch.Tensor:
      key = key_memo(temb)
      plan = module_plans.get(key)
      if plan is not None:
        stats["hits"] += 1
        return plan
      stats["misses"] += 1
      if stats["misses"] == 1:
        logger.warning(
          "AdaLN plan cache miss: a timestep outside the announced sampling grid reached %s. The "
          "table is recomputed with the weights on %s and cached.", module.__class__.__name__,
          weight_device)
      elif stats["misses"] == _MISS_REPORT_EVERY:
        logger.warning(
          "AdaLN plan cache: %d misses against %d hits; the announced sampling grid does not match "
          "the one the pipeline runs, so --adaln-online is not saving anything.", stats["misses"],
          stats["hits"])
      if module.linear.weight.device != device:
        module.linear.to(device)
      with torch.no_grad():
        out = original_forward(temb)
        plan = torch.stack(out, dim=0).contiguous() if is_tuple else out.unsqueeze(0).contiguous()
      # Cap the table: a grid the caller did not announce would otherwise grow it without bound.
      if stats["misses"] <= _MISS_CACHE_LIMIT:
        module_plans[key] = plan
      if module.linear.weight.device != weight_device:
        module.linear.to(weight_device)
      return plan

    sample_plan = module_plans[sample_key]
    slot_id = next(_ADALN_SLOT_IDS)
    module._adaln_plan_lookup = _lookup
    _ADALN_PLAN_SLOTS[slot_id] = weakref.ref(
      module, lambda _ref, slot_id=slot_id: _ADALN_PLAN_SLOTS.pop(slot_id, None))
    module.register_buffer(
      "_adaln_slot_id",
      torch.tensor(slot_id, dtype=torch.int64, device="cpu"),
      persistent=False,
    )
    module._adaln_is_tuple = is_tuple
    module._adaln_num_chunks = sample_plan.size(0)
    module._adaln_rows_per_t = sample_plan.size(1) // sample_temb.size(0)
    module._adaln_hidden_size = sample_plan.size(2)
    module._adaln_out_dtype = sample_plan.dtype
    module.forward = types.MethodType(_adaln_cached_forward, module)

  for _, module in modules:
    _install(module)

  logger.info(
    "Installed %d AdaLN plans per block over %d modulation tables; %d tables parked on %s "
    "(the rest stay resident).", len(tembeddings), len(modules), parked, keep_weights_on)
  return len(tembeddings) * len(modules), len(modules)


def timestep_sets_from_pipeline(pipe) -> List[List[float]]:
  """Read the fixed sampling grid of a MiniMax-H3 pipeline.

  The noise level the conditioning rows are pinned at is named after the task that first needed it:
  MiniMax-H3's own pipelines expose `reference_noise_aug`, while P-H3-Image calls the same constant
  `keyframe_noise_aug`. Reading only the first name silently drops the two-row timestep vectors the
  `image_conditioned` workflow visits, and every one of those steps then misses the memoized table
  and streams its 520 MiB projection again — correct, but no faster than `--adaln-host-residency`.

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
