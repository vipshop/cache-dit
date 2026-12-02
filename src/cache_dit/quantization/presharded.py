"""Runtime load path for TP-sharded quantized checkpoints.

``cache_dit.convert --parallel-config tp=N`` shards the transformer and quantizes each rank's local
shards. The checkpoint therefore already holds the exact weights this rank should run, and loading
must not densify, re-quantize or replay the planner: some planners rewrite weights (FLUX's fused
``proj_out`` permutation) or replace modules (distributed RMSNorm), and replaying those on top of
already-sharded weights would corrupt the result.

Instead the converter records the plan it applied -- per-layer placement, ``shard_div_attr`` calls
and the final module classes -- inside the component manifest. Loading applies that plan directly.
"""

import sys
import types
from typing import Any, Dict, List, Tuple

import torch

from ..logger import init_logger
from .shard import ShardSpec, install_sharded_linear

logger = init_logger(__name__)


class TpPlanCollector:
  """Record what the TP planner does while still letting it run.

  ``parallelize_module`` and ``shard_div_attr`` are intercepted in every loaded cache-dit module.
  Both are called through and their effects are kept; the records are what the per-rank checkpoint
  stores for a planner-free load.
  """

  def __init__(self, transformer: torch.nn.Module) -> None:
    self.paths = {id(module): name for name, module in transformer.named_modules()}
    self.layers: Dict[str, Dict[str, Any]] = {}
    self.attrs: List[List[Any]] = []
    self._patched: List[Tuple[types.ModuleType, str, object]] = []

  def __enter__(self) -> "TpPlanCollector":
    from ..distributed.transformers.dispatch import _activate_tp_planners

    _activate_tp_planners()
    self._patch("parallelize_module", self._wrap_parallelize)
    self._patch("shard_div_attr", self._wrap_shard_attr)
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    for module, attr, original in self._patched:
      setattr(module, attr, original)
    self._patched.clear()

  def _patch(self, attr: str, wrapper) -> None:
    for name, module in list(sys.modules.items()):
      if module is None or not name.startswith("cache_dit"):
        continue
      original = getattr(module, attr, None)
      if original is None:
        continue
      self._patched.append((module, attr, original))
      setattr(module, attr, wrapper(original))

  def _wrap_parallelize(self, original):
    collector = self

    def parallelize_module(module, device_mesh=None, parallelize_plan=None, **kwargs):
      entries = []
      if isinstance(parallelize_plan, dict):
        entries.append((module, parallelize_plan))
      elif isinstance(parallelize_plan, (list, tuple)):
        for item in parallelize_plan:
          if isinstance(item, dict):
            entries.append((module, item))
          else:
            entries.append(item)
      for target, plan in entries:
        prefix = collector.paths.get(id(target), "")
        for name, style in plan.items():
          path = f"{prefix}.{name}" if prefix and name else (name or prefix)
          collector.layers[path] = _describe_style(style)
      return original(module, device_mesh=device_mesh, parallelize_plan=parallelize_plan, **kwargs)

    return parallelize_module

  def _wrap_shard_attr(self, original):
    collector = self

    def shard_div_attr(obj, attr, tp_size, **kwargs):
      result = original(obj, attr, tp_size, **kwargs)
      path = collector.paths.get(id(obj))
      if path is not None:
        collector.attrs.append([path, attr, int(tp_size)])
      return result

    return shard_div_attr

  def plan(self, transformer: torch.nn.Module, tp_size: int) -> Dict[str, Any]:
    """Build the serializable plan for ``transformer``.

    :param transformer: Transformer the planner just finished with.
    :param tp_size: TP degree baked into the checkpoint.
    :returns: JSON-ready plan dictionary.
    """

    classes = {name: type(module).__name__ for name, module in transformer.named_modules()}
    return {
      "tp_size": tp_size,
      "layers": self.layers,
      "attrs": self.attrs,
      "classes": classes,
    }


def _describe_style(style: object) -> Dict[str, Any]:
  from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

  if isinstance(style, ColwiseParallel):
    mode = "col"
  elif isinstance(style, RowwiseParallel):
    mode = "row"
  else:
    mode = "replicate"
  input_layouts = getattr(style, "input_layouts", ()) or ()
  output_layouts = getattr(style, "output_layouts", ()) or ()
  return {
    "mode": mode,
    "input_replicate": any(placement.is_replicate() for placement in input_layouts),
    "output_replicate": any(placement.is_replicate() for placement in output_layouts),
  }


def apply_tp_plan(
  transformer: torch.nn.Module,
  plan: Dict[str, Any],
  mesh: "torch.distributed.device_mesh.DeviceMesh",
) -> int:
  """Apply a recorded plan to a checkpoint-loaded transformer.

  The config-built shell has global dimensions, so recorded ``shard_div_attr`` calls are replayed
  once. Module classes are validated first: a planner that replaces modules cannot be replayed from
  a checkpoint, and silently running the original class would change the numerics.

  :param transformer: Transformer loaded from a TP-sharded checkpoint.
  :param plan: Plan recorded by :class:`TpPlanCollector`.
  :param mesh: Runtime TP mesh.
  :returns: Number of layers that now run with explicit TP collectives.
  """

  if getattr(transformer, "_cache_dit_tp_plan_applied", False):
    if mesh.size() != int(plan.get("tp_size", 1)):
      raise ValueError(f"TP plan was applied with tp={plan.get('tp_size')}, but the new mesh is "
                       f"{mesh.size()}. Reload the checkpoint for the new TP degree.")
    logger.warning("The TP plan of this transformer is already applied; skipping the replay "
                   "instead of dividing the recorded attributes twice.")
    return 0
  recorded = plan.get("classes") or {}
  for name, module in transformer.named_modules():
    expected = recorded.get(name)
    if expected is not None and expected != type(module).__name__:
      raise ValueError(
        f"TP checkpoint was built with {expected} at {name!r}, but loading rebuilt "
        f"{type(module).__name__}. This planner replaces modules, which a baked TP checkpoint "
        "cannot replay; convert without --parallel-config and use runtime TP for it.")

  for path, attr, divisor in plan.get("attrs") or []:
    module = transformer.get_submodule(path) if path else transformer
    value = getattr(module, attr)
    if divisor <= 1 or value % divisor != 0:
      raise ValueError(f"Recorded TP plan divides {path}.{attr} by {divisor}, "
                       f"but the loaded value is {value}.")
    setattr(module, attr, value // divisor)

  tp_size = int(plan.get("tp_size", 1))
  if mesh.size() != tp_size:
    raise ValueError(f"TP plan was recorded for tp={tp_size}, runtime mesh is {mesh.size()}.")
  rank = mesh.get_local_rank()
  installed = 0
  for path, layer in (plan.get("layers") or {}).items():
    module = transformer.get_submodule(path) if path else transformer
    if not isinstance(module, torch.nn.Linear):
      raise ValueError(f"TP plan records a sharded layer at {path!r}, but the shell holds "
                       f"{type(module).__name__}. Re-convert the checkpoint.")
    mode = layer.get("mode", "replicate")
    if mode == "replicate":
      continue
    weight = module.weight
    spec = ShardSpec(
      mesh=mesh,
      tp_size=tp_size,
      tp_rank=rank,
      mode=mode,
      input_replicate=bool(layer.get("input_replicate")),
      output_replicate=bool(layer.get("output_replicate")),
      full_in_features=getattr(module, "in_features", weight.shape[1]),
      full_out_features=getattr(module, "out_features", weight.shape[0]),
    )
    install_sharded_linear(module, spec)
    installed += 1
  transformer._cache_dit_tp_plan_applied = True
  logger.info("Loaded TP-sharded weights: %d layers use local shards.", installed)
  return installed


def check_no_dtensor_shards(transformer: torch.nn.Module) -> None:
  """Fail when a transformer still holds DTensor weights after TP sharding.

  A per-rank checkpoint stores plain local tensors. DTensors left behind mean the TP planner
  sharded through a path :class:`TpPlanCollector` cannot record (for example a module the
  planner replaced, or a layer type the quantizer does not localize), so the checkpoint cannot
  be saved or reloaded faithfully.

  :param transformer: Transformer that was sharded and quantized for a per-rank checkpoint.
  """

  from torch.distributed.tensor import DTensor

  leftovers = [
    name
    for name, tensor in list(transformer.named_parameters()) + list(transformer.named_buffers())
    if isinstance(tensor, DTensor)
  ]
  if leftovers:
    raise ValueError(
      "TP sharding left DTensor weights behind, which a per-rank quantized checkpoint cannot "
      f"store: {sorted(leftovers)[:8]}. The planner of {type(transformer).__name__} shards "
      "through a path the TP plan cannot record; convert without --parallel-config and use "
      "runtime TP for it.")


__all__ = ["TpPlanCollector", "apply_tp_plan", "check_no_dtensor_shards"]
