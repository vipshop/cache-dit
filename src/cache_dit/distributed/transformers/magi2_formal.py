"""Distributed planners for the formal 482B MAGI-2 transformer.

Registered on the exact ``Magi2FormalTransformerBlock`` class name (never a short ``Magi2``
prefix) so the preview ``Magi2TransformerBlock`` and the formal block never shadow each other.

* **Tensor parallelism**: the released checkpoint stores flattened grouped-linear weights and a
  flattened ``(head, expert)`` MoE layout, and the block shards itself (``shard_for_tp``). A
  DTensor ``parallelize_module`` plan cannot express either layout, so the planner validates the
  first-release topology (``tp=8`` with SP/Ulysses/Ring at 1), rejects a generic
  ``_cache_dit_tp_plan`` replay, installs the TP group and shards the block in place.
* **Context parallelism**: explicitly refused for the first release; formal MAGI-2 runs TP8/SP1
  only and the rejection happens before any model or group mutation.
"""

from ..config import ParallelismConfig
from .register import (
  ContextParallelismPlanner,
  ContextParallelismPlannerRegister,
  TensorParallelismPlanner,
  TensorParallelismPlannerRegister,
)

__all__ = [
  "Magi2FormalContextParallelismPlanner",
  "Magi2FormalTensorParallelismPlanner",
]


def _validate_formal_topology(parallelism_config: ParallelismConfig) -> int:
  """Validate that the requested parallelism is formal TP8 with SP1.

  :param parallelism_config: Requested parallelism configuration.
  :returns: The validated tensor-parallel degree (8).
  :raises NotImplementedError: For any other TP degree, Ulysses/Ring CP or TP+SP modes.
  :raises ValueError: When no parallelism configuration is provided.
  """

  if parallelism_config is None:
    raise ValueError("formal MAGI-2 tensor parallelism requires a ParallelismConfig")
  tp_size = int(getattr(parallelism_config, "tp_size", 1) or 1)
  if tp_size != 8:
    raise NotImplementedError(f"formal MAGI-2 tensor parallelism first release requires tp=8, "
                              f"got tp_size={tp_size}")
  ulysses_size = int(getattr(parallelism_config, "ulysses_size", 1) or 1)
  ring_size = int(getattr(parallelism_config, "ring_size", 1) or 1)
  if ulysses_size != 1 or ring_size != 1:
    raise NotImplementedError(
      f"formal MAGI-2 TP8 requires SP=1 (ulysses=1, ring=1); got ulysses_size={ulysses_size}, "
      f"ring_size={ring_size}")
  if getattr(parallelism_config, "tp_sequence_parallel", False):
    raise NotImplementedError("formal MAGI-2 TP8 does not support tp_sequence_parallel=True")
  if getattr(parallelism_config, "tp_overlap", False):
    raise NotImplementedError("formal MAGI-2 TP8 does not support tp_overlap=True")
  layout = getattr(parallelism_config, "sequence_layout", "replicated") or "replicated"
  if layout != "replicated":
    raise NotImplementedError(f"formal MAGI-2 TP8 requires sequence_layout='replicated', got "
                              f"{layout!r}")
  return tp_size


@ContextParallelismPlannerRegister.register("Magi2FormalTransformerBlock")
class Magi2FormalContextParallelismPlanner(ContextParallelismPlanner):
  """Context-parallel planner that explicitly refuses formal MAGI-2 CP."""

  def _apply(
    self,
    transformer=None,
    parallelism_config: ParallelismConfig = None,
    **kwargs,
  ) -> dict:
    """Refuse every context-parallel request before mutating the model or groups.

    :param transformer: Formal MAGI-2 block container.
    :param parallelism_config: Requested parallelism configuration.
    :param kwargs: Unused planner options.
    :raises NotImplementedError: Always; formal MAGI-2 first release is TP8/SP1 only.
    """

    name = type(transformer).__name__ if transformer is not None else "Magi2FormalTransformerBlock"
    raise NotImplementedError(
      f"Context parallelism for formal MAGI-2 ({name}) is not supported in the first TP8/SP1 "
      "release: the released packed attention/MoE runtime runs a replicated sequence with TP8 "
      "head/expert sharding only. Use --parallel-config tp=8 and keep ulysses/ring=1.")


@TensorParallelismPlannerRegister.register("Magi2FormalTransformerBlock")
class Magi2FormalTensorParallelismPlanner(TensorParallelismPlanner):
  """Tensor-parallel planner for formal MAGI-2 (model-owned TP8 sharding)."""

  def _apply(
    self,
    transformer=None,
    parallelism_config: ParallelismConfig = None,
    **kwargs,
  ):
    """Validate TP8/SP1, reject generic TP plans and shard the formal block in place.

    :param transformer: Formal MAGI-2 block container.
    :param parallelism_config: Requested parallelism configuration.
    :param kwargs: Unused planner options.
    :returns: ``(transformer, [])`` — no DTensor layer plans are recorded.
    :raises ValueError: When a generic ``_cache_dit_tp_plan`` is present.
    :raises NotImplementedError: For an unsupported topology or model class.
    """

    if getattr(transformer, "_cache_dit_tp_plan", None):
      raise ValueError(
        "formal MAGI-2 tensor parallelism is model-owned; a generic _cache_dit_tp_plan replay "
        "cannot express grouped-linear or MoE-head sharding and is rejected")
    from ...models.pipelines.magi2.formal_binding import validate_formal_tp_geometry
    from ...models.pipelines.magi2.formal_transformer import Magi2FormalTransformerBlock
    from ...models.pipelines.magi2.parallel import get_magi2_tp_group, set_magi2_groups

    if not isinstance(transformer, Magi2FormalTransformerBlock):
      raise NotImplementedError(
        f"formal MAGI-2 tensor parallelism needs the vendored `Magi2FormalTransformerBlock`, "
        f"got {type(transformer).__name__}. Its grouped-linear / MoE-head layout cannot be "
        "expressed as a DTensor `parallelize_module` plan.")
    tp_size = _validate_formal_topology(parallelism_config)
    validate_formal_tp_geometry(transformer.block_config,
                                tp_size,
                                require_formal_tp=True,
                                sp_size=1)
    tp_mesh = self.mesh(parallelism_config=parallelism_config)
    group = tp_mesh.get_group() if hasattr(tp_mesh, "get_group") else tp_mesh
    set_magi2_groups(tp_group=group)
    transformer.shard_for_tp(get_magi2_tp_group())
    return transformer, []
