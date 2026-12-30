"""Runtime load path for TP-sharded quantized checkpoints.

``cache_dit.convert --parallel-config tp=N`` shards the transformer and quantizes each rank's local
shards. The checkpoint therefore already holds the exact weights this rank should run, and loading
must not densify, re-quantize or replay the planner: some planners rewrite weights (FLUX's fused
``proj_out`` permutation) or replace modules (distributed RMSNorm), and replaying those on top of
already-sharded weights would corrupt the result.

Instead the converter records the single-source ``TPPlan`` -- per-layer specs, activation layouts,
fused projections, ``shard_div_attr`` calls and module classes -- inside the component manifest.
Loading applies that plan directly using pure-local ``TensorParallelLinear`` layers.
"""

from collections.abc import Mapping
from typing import Any, Dict

import torch

from ..distributed.tensor_parallel.layers import TensorParallelLinear
from ..distributed.tensor_parallel.plans import (
  ActivationLayout,
  AttrShardSpec,
  FusedProjectionSpec,
  LinearShardSpec,
  SequenceGatherSpec,
  SequenceLayout,
  SequenceSplitSpec,
  ShardMode,
  TPPlan,
  TPWeightPlan,
  default_activation_layout,
)
from ..distributed.tensor_parallel.sharding import (
  apply_tensor_parallel_plan,
  mesh_target_device,
  record_applied_tp_plans,
)
from ..logger import init_logger

logger = init_logger(__name__)

_SHORT_MODES: dict[ShardMode, str] = {"colwise": "col", "rowwise": "row"}
_EXPAND_MODES: dict[str, ShardMode] = {
  "col": "colwise",
  "colwise": "colwise",
  "row": "rowwise",
  "rowwise": "rowwise",
  "replicate": "replicate",
  "embedding_colwise": "embedding_colwise",
}
_TENSOR_LAYOUTS: frozenset[str] = frozenset(("replicate", "shard_last", "shard_seq"))


def _spec_to_dict(spec: LinearShardSpec, layout: ActivationLayout) -> dict[str, object]:
  return {
    "mode": _SHORT_MODES.get(spec.mode, spec.mode),
    "packed_blocks": list(spec.packed_blocks),
    "quant_block_size": spec.quant_block_size,
    "full_in_features": spec.full_in_features,
    "full_out_features": spec.full_out_features,
    "input_layout": layout.input_layout,
    "output_layout": layout.output_layout,
    "seq_dim": layout.seq_dim,
  }


def _spec_from_dict(
  raw: Mapping[str, object],
  *,
  default_mode: str,
) -> tuple[LinearShardSpec, ActivationLayout]:
  raw_mode = str(raw.get("mode", default_mode))
  mode = _EXPAND_MODES.get(raw_mode)
  if mode is None:
    raise ValueError(f"Unknown TP shard mode: {raw_mode!r}.")
  spec = LinearShardSpec(
    mode=mode,
    packed_blocks=tuple(int(v) for v in raw.get("packed_blocks", (1, ))),
    quant_block_size=int(raw.get("quant_block_size", 1)),
    full_in_features=int(raw.get("full_in_features", 0)),
    full_out_features=int(raw.get("full_out_features", 0)),
  )
  default = default_activation_layout(mode)
  if "input_layout" not in raw and "output_layout" not in raw:
    return spec, ActivationLayout(
      input_layout="replicate" if raw.get("input_replicate") else default.input_layout,
      output_layout="replicate" if raw.get("output_replicate") else default.output_layout,
    )
  in_lay = raw.get("input_layout", default.input_layout)
  out_lay = raw.get("output_layout", default.output_layout)
  if in_lay not in _TENSOR_LAYOUTS or out_lay not in _TENSOR_LAYOUTS:
    raise ValueError(f"Unknown TP tensor layout: ({in_lay!r}, {out_lay!r}).")
  return spec, ActivationLayout(
    input_layout=in_lay,
    output_layout=out_lay,
    seq_dim=int(raw.get("seq_dim", 1)),
  )


def _boundary_plan_to_dict(
  plan: Mapping[str, dict[str, SequenceSplitSpec] | SequenceGatherSpec], ) -> dict[str, object]:
  serialized: dict[str, object] = {}
  for pattern, entry in plan.items():
    if isinstance(entry, SequenceGatherSpec):
      serialized[pattern] = {
        "kind": "gather",
        "gather_dim": entry.gather_dim,
        "expected_dims": entry.expected_dims,
      }
      continue
    serialized[pattern] = {
      "kind": "split",
      "inputs": {
        name: {
          "split_dim": spec.split_dim,
          "expected_dims": spec.expected_dims,
          "is_primary": spec.is_primary,
        }
        for name, spec in entry.items()
      },
    }
  return serialized


def _boundary_plan_from_dict(
  raw: Mapping[str, object], ) -> dict[str, dict[str, SequenceSplitSpec] | SequenceGatherSpec]:
  result: dict[str, dict[str, SequenceSplitSpec] | SequenceGatherSpec] = {}
  for pattern, entry in raw.items():
    if not isinstance(entry, Mapping):
      raise ValueError(f"Invalid SP boundary entry for {pattern!r}: {entry!r}.")
    kind = entry.get("kind")
    if kind == "gather":
      result[str(pattern)] = SequenceGatherSpec(
        gather_dim=int(entry.get("gather_dim", 1)),
        expected_dims=int(entry.get("expected_dims", 3)),
      )
      continue
    if kind != "split":
      raise ValueError(f"Unknown SP boundary entry kind {kind!r} at {pattern!r}.")
    inputs = entry.get("inputs") or {}
    result[str(pattern)] = {
      str(name):
      SequenceSplitSpec(
        split_dim=int(spec.get("split_dim", 1)),
        expected_dims=int(spec.get("expected_dims", 3)),
        is_primary=bool(spec.get("is_primary", False)),
      )
      for name, spec in inputs.items()
    }
  return result


def tp_plan_to_dict(plan: TPPlan, tp_size: int) -> dict[str, object]:
  """Serialize a ``TPPlan`` into a JSON-compatible dictionary for presharded checkpoints."""

  layers = {
    path: _spec_to_dict(spec, plan.layout_for(path, spec.mode))
    for path, spec in plan.weight_plan.linear_specs.items()
  }
  fused = [{
    "target_path":
    spec.target_path,
    "source_paths":
    list(spec.source_paths),
    "flag_attr":
    spec.flag_attr,
    **({
      "source_out_features": list(spec.source_out_features)
    } if spec.source_out_features else {}),
    **_spec_to_dict(spec.shard_spec, plan.layout_for(spec.target_path, spec.shard_spec.mode)),
  } for spec in plan.weight_plan.fused_projections]
  attrs = [[a.module_path, a.attr_name, a.divisor] for a in plan.weight_plan.attr_shards]
  data: dict[str, object] = {
    "tp_size": int(tp_size),
    "sequence_layout": plan.sequence_layout,
    "layers": layers,
    "attrs": attrs,
  }
  if fused:
    data["fused_projections"] = fused
  if plan.exceptions:
    data["exceptions"] = sorted(plan.exceptions)
  if plan.sp_boundary_plan:
    data["sp_boundary_plan"] = _boundary_plan_to_dict(plan.sp_boundary_plan)
  return data


def tp_plan_from_dict(data: Mapping[str, object]) -> TPPlan:
  """Reconstruct a ``TPPlan`` from a serialized checkpoint manifest plan."""

  weight_plan = TPWeightPlan()
  activation_layouts: dict[str, ActivationLayout] = {}
  for path, raw in (data.get("layers") or {}).items():
    spec, layout = _spec_from_dict(raw, default_mode="replicate")
    weight_plan.linear_specs[path] = spec
    activation_layouts[path] = layout
  for raw in data.get("fused_projections") or ():
    spec, layout = _spec_from_dict(raw, default_mode="colwise")
    target_path = str(raw["target_path"])
    weight_plan.fused_projections.append(
      FusedProjectionSpec(
        target_path=target_path,
        source_paths=tuple(str(p) for p in raw["source_paths"]),
        shard_spec=spec,
        flag_attr=raw.get("flag_attr"),
        source_out_features=tuple(int(v) for v in (raw.get("source_out_features") or ())),
      ))
    activation_layouts[target_path] = layout
  for entry in data.get("attrs") or ():
    weight_plan.attr_shards.append(AttrShardSpec(str(entry[0]), str(entry[1]), int(entry[2])))
  raw_seq_layout = data.get("sequence_layout")
  sequence_layout: SequenceLayout = "replicated" if raw_seq_layout is None else raw_seq_layout
  if sequence_layout not in ("replicated", "token_sharded"):
    raise ValueError(f"Unknown TP sequence_layout: {raw_seq_layout!r}.")
  raw_exceptions = data.get("exceptions") or ()
  exceptions = {str(v) for v in raw_exceptions}
  raw_boundary = data.get("sp_boundary_plan")
  boundary_plan = (_boundary_plan_from_dict(raw_boundary)
                   if isinstance(raw_boundary, Mapping) else None)
  return TPPlan(
    weight_plan=weight_plan,
    sequence_layout=sequence_layout,
    activation_layouts=activation_layouts,
    exceptions=exceptions,
    sp_boundary_plan=boundary_plan,
  )


class TpPlanCollector:
  """Record applied ``TPPlan`` entries and ``shard_div_attr`` updates without monkey-patching."""

  def __init__(self, transformer: torch.nn.Module) -> None:
    self._transformer = transformer
    self._context = None
    self._plan: TPPlan | None = None

  def __enter__(self) -> "TpPlanCollector":
    self._context = record_applied_tp_plans(self._transformer)
    self._plan = self._context.__enter__()
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    if self._context is not None:
      self._context.__exit__(exc_type, exc, tb)
      self._context = None

  def plan(self, transformer: torch.nn.Module, tp_size: int) -> Dict[str, Any]:
    """Build the serializable plan for ``transformer``.

    :param transformer: Transformer the planner just finished with.
    :param tp_size: TP degree baked into the checkpoint.
    :returns: JSON-ready plan dictionary.
    """

    combined = self._plan if self._plan is not None else TPPlan(weight_plan=TPWeightPlan())
    data = tp_plan_to_dict(combined, tp_size)
    tp_inner_ids = {
      id(mod.linear)
      for mod in transformer.modules() if isinstance(mod, TensorParallelLinear)
    }
    classes: Dict[str, str] = {}
    for name, module in transformer.named_modules():
      if id(module) in tp_inner_ids:
        continue
      classes[name] = ("Linear"
                       if isinstance(module, TensorParallelLinear) else type(module).__name__)
    data["classes"] = classes
    return data


def apply_tp_plan(
  transformer: torch.nn.Module,
  plan: Dict[str, Any],
  mesh: "torch.distributed.device_mesh.DeviceMesh",
  *,
  tp_plan_override: TPPlan | None = None,
) -> int:
  """Apply a recorded ``TPPlan`` to a checkpoint-loaded transformer.

  The config-built shell has global dimensions, so recorded ``shard_div_attr`` calls are replayed
  once. Module classes are validated first: a planner that replaces modules cannot be replayed from
  a checkpoint, and silently running the original class would change the numerics.

  :param transformer: Transformer loaded from a TP-sharded checkpoint.
  :param plan: Plan recorded by :class:`TpPlanCollector`.
  :param mesh: Runtime TP mesh.
  :param tp_plan_override: Optional runtime ``TPPlan`` overriding activation layouts and SP hooks
    for a checkpoint converted with ``sequence_layout='replicated'``.
  :returns: Number of layers wrapped as pure-local ``TensorParallelLinear`` layers.
  """

  if getattr(transformer, "_cache_dit_tp_plan_applied", False):
    if mesh.size() != int(plan.get("tp_size", 1)):
      raise ValueError(f"TP plan was applied with tp={plan.get('tp_size')}, but the new mesh is "
                       f"{mesh.size()}. Reload the checkpoint for the new TP degree.")
    logger.warning("The TP plan of this transformer is already applied; skipping the replay "
                   "instead of dividing the recorded attributes twice.")
    return 0

  recorded = plan.get("classes") or {}
  from ..distributed.tensor_parallel.sharding import _is_native_quantized_layer

  for name, module in transformer.named_modules():
    expected = recorded.get(name)
    # TODO(tp-sp): support baked TP checkpoint replay for planners that replace module classes.
    class_matches = expected is None or expected == type(module).__name__ or (
      expected == "Linear" and _is_native_quantized_layer(module))
    if expected is not None and not class_matches:
      raise ValueError(
        f"TP checkpoint was built with {expected} at {name!r}, but loading rebuilt "
        f"{type(module).__name__}. This planner replaces modules, which a baked TP checkpoint "
        "cannot replay; convert without --parallel-config and use runtime TP for it.")

  tp_size = int(plan.get("tp_size", 1))
  if mesh.size() != tp_size:
    raise ValueError(f"TP plan was recorded for tp={tp_size}, runtime mesh is {mesh.size()}.")

  tp_plan = tp_plan_override if tp_plan_override is not None else tp_plan_from_dict(plan)
  sharded_paths = [
    path for path, spec in tp_plan.weight_plan.linear_specs.items() if spec.mode != "replicate"
  ]
  fused_paths = [spec.target_path for spec in tp_plan.weight_plan.fused_projections]
  for path in (*sharded_paths, *fused_paths):
    module = transformer.get_submodule(path) if path else transformer
    if not isinstance(
        module, (torch.nn.Linear, torch.nn.Embedding)) and not (_is_native_quantized_layer(module)):
      raise ValueError(f"TP plan records a sharded layer at {path!r}, but the shell holds "
                       f"{type(module).__name__}. Re-convert the checkpoint.")

  installed = len(sharded_paths) + len(fused_paths)
  if installed > 0:
    apply_tensor_parallel_plan(
      transformer,
      tp_plan,
      mesh.get_group(),
      already_sharded=True,
      device=mesh_target_device(mesh),
    )
  elif tp_plan.weight_plan.attr_shards:
    from ..distributed.utils import shard_div_attr

    for attr_spec in tp_plan.weight_plan.attr_shards:
      target = (transformer.get_submodule(attr_spec.module_path)
                if attr_spec.module_path else transformer)
      shard_div_attr(target, attr_spec.attr_name, attr_spec.divisor)
  transformer._cache_dit_tp_plan_applied = True
  logger.info("Loaded TP-sharded weights: %d layers use local shards.", installed)
  return installed


__all__ = ["TpPlanCollector", "apply_tp_plan", "tp_plan_from_dict", "tp_plan_to_dict"]
