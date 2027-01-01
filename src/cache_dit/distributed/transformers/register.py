import logging
from abc import abstractmethod
from typing import Dict, List, Optional, Tuple

import torch
from diffusers.models.modeling_utils import ModelMixin
from torch.distributed import DeviceMesh, init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, ParallelStyle, RowwiseParallel

from ...distributed.context_parallel import _ContextParallelModelPlan
from ...logger import init_logger
from ...platforms import current_platform
from ..config import ParallelismConfig, native_tp_enabled, validate_tp_compatibility

logger = init_logger(__name__)

__all__ = [
  "ContextParallelismPlanner",
  "ContextParallelismPlannerRegister",
  "TensorParallelismPlanner",
  "TensorParallelismPlannerRegister",
  "ParallelismConfig",
]


def _drop_stale_auto_precision_provenance(transformer: torch.nn.Module) -> None:
  """Drop exact auto-precision provenance invalidated by runtime TP re-sharding.

  The exact plan records the layer geometry, parallelism topology and sharding metadata captured
  when it was generated. Runtime TP re-sharding changes that topology, so keeping the snapshot would
  let a later checkpoint store an outdated plan that no longer describes the sharded module.
  Removing the provenance lets the checkpoint save cleanly without the stale plan.

  :param transformer: Module whose native FP8/NVFP4 layers were just re-sharded.
  """

  dropped = []
  for attr in ("_auto_precision_plan", "_auto_precision_result"):
    if getattr(transformer, attr, None) is not None:
      delattr(transformer, attr)
      dropped.append(attr)
  if dropped:
    logger.info(
      "Runtime TP re-sharding invalidated the exact auto-precision plan; dropped stale "
      "provenance %s from %s. Save the checkpoint without the outdated plan.", dropped,
      transformer.__class__.__name__)


class ContextParallelismPlanner:

  def apply(
    self,
    transformer: Optional[torch.nn.Module | ModelMixin] = None,
    parallelism_config: Optional[ParallelismConfig] = None,
    **kwargs,
  ) -> _ContextParallelModelPlan:
    """Apply a context-parallel planner to a transformer instance.

    :param transformer: Transformer model that should receive the generated CP plan.
    :param parallelism_config: Parallelism configuration used while generating the plan.
    :param kwargs: Extra planner-specific options.
    :returns: An internal `_ContextParallelModelPlan` describing split/gather hooks.
    """
    assert (transformer
            is not None), "Transformer model must be provided to apply context parallelism."
    assert (parallelism_config
            is not None), "ParallelismConfig must be provided to apply context parallelism."
    cp_plan = self._apply(
      transformer=transformer,
      parallelism_config=parallelism_config,
      **kwargs,
    )
    transformer._cp_plan = cp_plan
    cls_name = transformer.__class__.__name__
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(f"Generated CP plan: {cp_plan}")
    if getattr(parallelism_config, "ulysses_async", False):
      logger.info(f"Async Ulysses Attention is enabled for {cls_name}.")
    return cp_plan

  @abstractmethod
  def _apply(
    self,
    transformer: Optional[torch.nn.Module | ModelMixin] = None,
    parallelism_config: Optional[ParallelismConfig] = None,
    **kwargs,
  ) -> _ContextParallelModelPlan:
    raise NotImplementedError("apply method must be implemented by subclasses")


class ContextParallelismPlannerRegister:
  _cp_planner_registry: dict[str, type[ContextParallelismPlanner]] = {}

  @classmethod
  def register(cls, name: str):

    def decorator(planner_cls: type[ContextParallelismPlanner]):
      assert (name not in cls._cp_planner_registry
              ), f"ContextParallelismPlanner with name {name} is already registered."
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"Registering ContextParallelismPlanner: {name}")
      cls._cp_planner_registry[name] = planner_cls
      return planner_cls

    return decorator

  @classmethod
  def get_planner(
    cls,
    transformer: str | torch.nn.Module | ModelMixin,
  ) -> type[ContextParallelismPlanner]:
    if isinstance(transformer, (torch.nn.Module, ModelMixin)):
      name = transformer.__class__.__name__
    else:
      name = transformer
    planner_cls = None
    for planner_name in cls._cp_planner_registry:
      if name.startswith(planner_name):
        planner_cls = cls._cp_planner_registry.get(planner_name)
        break
    if planner_cls is None:
      raise ValueError(f"No planner registered under name: {name}")
    return planner_cls

  @classmethod
  def supported_planners(cls) -> tuple[int, list[str]]:
    val_planners = cls._cp_planner_registry.keys()
    return len(val_planners), [planner for planner in val_planners]


def validate_planner_tp_sp(
  planner_cls: type["TensorParallelismPlanner"],
  parallelism_config: ParallelismConfig,
) -> None:
  """Fail fast when ``tp_sequence_parallel`` is requested for a planner without SP support."""

  if parallelism_config.tp_sequence_parallel and not getattr(planner_cls, "_supports_tp_sp", False):
    # TODO(tp-sp): opt remaining transformer planners into supports_tp_sp=True after auditing SP layouts.
    raise ValueError(
      f"{planner_cls.__name__} does not support tp_sequence_parallel=True; only planners "
      "registered with supports_tp_sp=True support token-sharded sequence parallelism.")


class TensorParallelismPlanner:
  _supports_local_weight_shards = False
  _supports_tp_sp = False

  def __init__(self):
    self.layer_plan_records = {}

  @abstractmethod
  def _apply(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:
    raise NotImplementedError("_apply method must be implemented by subclasses")

  def _preflight_local_weight_shards(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
  ) -> DeviceMesh:
    """Validate local weight eligibility across the replica and return the TP mesh."""
    raise NotImplementedError(f"{type(self).__name__} must implement local weight preflight.")

  def _build_sp_runtime_plan(
    self,
    transformer: torch.nn.Module,
    recorded_plan,
  ):
    """Overlay token-sharded activation layouts and SP hooks onto a replicated presharded plan."""
    # TODO(tp-sp): add runtime token_sharded overlay for additional presharded TP planners.
    raise ValueError(
      f"Checkpoint was converted with sequence_layout={recorded_plan.sequence_layout!r}, and "
      f"{type(self).__name__} does not define a runtime 'token_sharded' overlay.")

  def apply(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> torch.nn.Module:
    validate_planner_tp_sp(type(self), parallelism_config)
    if not native_tp_enabled(parallelism_config):
      transformer = self._apply_legacy(
        transformer=transformer,
        parallelism_config=parallelism_config,
        **kwargs,
      )
      return self._sync_normalization_record(transformer)
    if parallelism_config.tp_overlap or parallelism_config.tp_sequence_parallel:
      quant_config = getattr(transformer, "_quantize_config", None)
      validate_tp_compatibility(
        tp_overlap=parallelism_config.tp_overlap,
        tp_sequence_parallel=parallelism_config.tp_sequence_parallel,
        tp_size=parallelism_config.tp_size,
        ulysses_async=bool(parallelism_config.ulysses_async),
        quant_type=getattr(quant_config, "quant_type", None),
        offload_type=parallelism_config.ray_offload_type,
        svdq_few_shot=bool(getattr(transformer, "_svdq_pending_quantization", False)),
      )
    tp_plan = getattr(transformer, "_cache_dit_tp_plan", None)
    if tp_plan:
      from ...quantization.presharded import apply_tp_plan, tp_plan_from_dict

      tp_size = parallelism_config.tp_size or 1
      recorded_tp = int(tp_plan.get("tp_size", 1))
      if tp_size != recorded_tp:
        raise ValueError(f"Checkpoint was converted for tp={recorded_tp}, but tp={tp_size} was "
                         "requested. Re-convert the checkpoint with the TP degree used at runtime.")
      recorded_layout = tp_plan.get("sequence_layout", "replicated")
      override_plan = None
      if (recorded_layout == "replicated"
          and parallelism_config.sequence_layout == "token_sharded"):
        override_plan = self._build_sp_runtime_plan(transformer, tp_plan_from_dict(tp_plan))
      elif recorded_layout != parallelism_config.sequence_layout:
        raise ValueError(f"Checkpoint was converted with sequence_layout={recorded_layout!r}, but "
                         f"{parallelism_config.sequence_layout!r} was requested.")
      apply_tp_plan(
        transformer,
        tp_plan,
        self.mesh(parallelism_config),
        tp_plan_override=override_plan,
      )
      return self._sync_normalization_record(transformer)

    pending_quantize = None
    pending_native = False
    if getattr(transformer, "_is_quantized", False):
      from ...quantization.backend import QuantizeBackend
      from ...quantization.shard import dequantize_native_weights, dequantize_torchao_weights

      config = getattr(transformer, "_quantize_config", None)
      if config is not None and getattr(config, "backend", None) == QuantizeBackend.TORCHAO:
        import copy

        pending_quantize = copy.deepcopy(config)
        dequantize_torchao_weights(transformer)
        transformer._is_quantized = False
      elif (config is not None and getattr(config, "backend", None) == QuantizeBackend.CACHE_DIT
            and getattr(config, "quant_type",
                        "") in ("float8_per_row", "float8_per_tensor", "float8_per_block",
                                "float8_weight_only", "nvfp4", "nvfp4_weight_only")):
        if dequantize_native_weights(transformer):
          pending_native = True
          transformer._is_quantized = False

    transformer, _ = self._apply(
      transformer=transformer,
      parallelism_config=parallelism_config,
      **kwargs,
    )
    self._backfill_tp_runtime(transformer)

    if pending_quantize is not None:
      from ...quantization import quantize

      quantize(transformer, pending_quantize)
    elif pending_native:
      from ...quantization.shard import requantize_native_shards

      requantize_native_shards(transformer)
      _drop_stale_auto_precision_provenance(transformer)

    return self._sync_normalization_record(transformer)

  @staticmethod
  def _sync_normalization_record(transformer: torch.nn.Module) -> torch.nn.Module:
    if getattr(transformer, "_cache_dit_normalization", None) is not None:
      from ...normalization.pipeline import sync_normalization_record

      sync_normalization_record(transformer, reason="tensor_parallel")
    return transformer

  def _apply_legacy(
    self,
    transformer: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> torch.nn.Module:
    """Preserve the legacy PyTorch DTensor planner path by default."""
    from ...quantization.presharded import apply_tp_plan

    tp_plan = getattr(transformer, "_cache_dit_tp_plan", None)
    if tp_plan:
      tp_size = parallelism_config.tp_size or 1
      recorded_tp = int(tp_plan.get("tp_size", 1))
      if tp_size != recorded_tp:
        raise ValueError(f"Checkpoint was converted for tp={recorded_tp}, but tp={tp_size} was "
                         "requested. Re-convert the checkpoint with the TP degree used at runtime.")
      recorded_layout = tp_plan.get("sequence_layout", "replicated")
      if recorded_layout != parallelism_config.sequence_layout:
        raise ValueError(
          f"Checkpoint was converted with sequence_layout={recorded_layout!r}, but "
          f"{parallelism_config.sequence_layout!r} was requested. Reload the checkpoint with "
          "the sequence layout it was converted for.")
      apply_tp_plan(transformer, tp_plan, self.mesh(parallelism_config))
      transformer._rowwise_layers = [
        path for path, layer in tp_plan.get("layers", {}).items() if layer.get("mode") == "row"
      ]
      transformer._colwise_layers = [
        path for path, layer in tp_plan.get("layers", {}).items() if layer.get("mode") == "col"
      ]
      return transformer

    pending_quantize = None
    pending_native = False
    if getattr(transformer, "_is_quantized", False):
      from ...quantization.backend import QuantizeBackend
      from ...quantization.shard import dequantize_torchao_weights

      config = getattr(transformer, "_quantize_config", None)
      if config is not None and getattr(config, "backend", None) == QuantizeBackend.TORCHAO:
        import copy

        pending_quantize = copy.deepcopy(config)
        dequantize_torchao_weights(transformer)
        transformer._cache_dit_requantize_shards = True
        transformer._is_quantized = False
      elif (config is not None and getattr(config, "backend", None) == QuantizeBackend.CACHE_DIT
            and getattr(config, "quant_type",
                        "") in ("float8_per_row", "float8_per_tensor", "float8_per_block",
                                "float8_weight_only", "nvfp4", "nvfp4_weight_only")):
        from ...quantization.native_shard import dequantize_native_weights

        if dequantize_native_weights(transformer):
          pending_native = True
          transformer._is_quantized = False

    if getattr(transformer, "_is_quantized", False) and (pending_quantize is None
                                                         and not pending_native):
      config = getattr(transformer, "_quantize_config", None)
      raise ValueError(
        f"Runtime tensor parallelism cannot re-shard a transformer quantized with "
        f"quant_type={getattr(config, 'quant_type', None)!r}. Re-quantize after applying TP "
        "(pass quantize_config to enable_cache with parallelism_config), or load an unquantized "
        "or pre-sharded checkpoint.")

    from ..tensor_parallel.sharding import use_legacy_dtensor_tp
    from ..teardown import record_parallel_teardown

    with use_legacy_dtensor_tp(), record_parallel_teardown(transformer):
      transformer, layer_plans = self._apply(
        transformer=transformer,
        parallelism_config=parallelism_config,
        **kwargs,
      )
    self.record_plans(transformer, layer_plans)
    self._backfill_tp_runtime(transformer)

    if pending_quantize is not None:
      from ...quantization import quantize

      quantize(transformer, pending_quantize)
      transformer._cache_dit_requantize_shards = False
    elif pending_native:
      from ...quantization.native_shard import requantize_native_shards

      requantize_native_shards(transformer)
      _drop_stale_auto_precision_provenance(transformer)
    return transformer

  @staticmethod
  def _backfill_tp_runtime(transformer: torch.nn.Module) -> None:
    if getattr(transformer, "_cache_dit_tp_runtime", None) is not None:
      return
    for submod in transformer.modules():
      runtime = getattr(submod, "_cache_dit_tp_runtime", None)
      if runtime is not None:
        transformer._cache_dit_tp_runtime = runtime
        return

  def record_plans(self, transformer: torch.nn.Module, layer_plans: List[Dict[str, ParallelStyle]]):
    unique_layer_plans = []
    unique_plan_ids = []
    seen_plans = set()
    for layer_plan in layer_plans:
      plan_id = hash(frozenset(layer_plan.keys()))
      if plan_id not in seen_plans:
        seen_plans.add(plan_id)
        unique_layer_plans.append(layer_plan)
        unique_plan_ids.append(plan_id)

    rowwise_layers = set()
    colwise_layers = set()
    style_flags = {}
    for plan_id, layer_plan in zip(unique_plan_ids, unique_layer_plans):
      self.layer_plan_records[plan_id] = layer_plan
      for layer, parallel_style in layer_plan.items():
        if isinstance(parallel_style, RowwiseParallel):
          rowwise_layers.add(layer)
        elif isinstance(parallel_style, ColwiseParallel):
          colwise_layers.add(layer)
        input_layouts = getattr(parallel_style, "input_layouts", ()) or ()
        output_layouts = getattr(parallel_style, "output_layouts", ()) or ()
        flags = (
          any(placement.is_replicate() for placement in input_layouts),
          any(placement.is_replicate() for placement in output_layouts),
        )
        previous = style_flags.setdefault(layer, flags)
        if previous != flags:
          raise ValueError(
            f"Layer plan {layer!r} is recorded with conflicting replicate layouts {previous} and "
            f"{flags} ({input_layouts} vs {output_layouts}). A quantized TP shard would gather or "
            "keep the wrong width, so every block must use one layout per layer name.")

    transformer._rowwise_layers = list(rowwise_layers)
    transformer._colwise_layers = list(colwise_layers)
    transformer._tp_layer_style_flags = style_flags

  def mesh(self, parallelism_config: ParallelismConfig, **kwargs):
    assert (parallelism_config.tp_enabled()
            ), "tp_size must be set and greater than 1 for tensor parallelism"
    if parallelism_config._tp_mesh is not None:
      return parallelism_config._tp_mesh

    device_type = ("cpu" if torch.distributed.is_initialized()
                   and torch.distributed.get_backend() == "gloo" else current_platform.device_type)
    return init_device_mesh(
      device_type=device_type,
      mesh_shape=[parallelism_config.tp_size],
    )


class TensorParallelismPlannerRegister:
  _tp_planner_registry: Dict[str, type[TensorParallelismPlanner]] = {}

  @classmethod
  def register(
    cls,
    name: str,
    *,
    local_weight_shards: bool = False,
    supports_tp_sp: bool = False,
  ):

    def decorator(planner_cls: type[TensorParallelismPlanner]):
      assert (name not in cls._tp_planner_registry
              ), f"TensorParallelismPlanner with name {name} is already registered."
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"Registering TensorParallelismPlanner: {name}")
      # Aliases share the class's opt-in. Subclasses opt in independently.
      already_enabled = vars(planner_cls).get("_supports_local_weight_shards", False)
      planner_cls._supports_local_weight_shards = already_enabled or local_weight_shards
      already_sp = vars(planner_cls).get("_supports_tp_sp", False)
      planner_cls._supports_tp_sp = already_sp or supports_tp_sp
      cls._tp_planner_registry[name] = planner_cls
      return planner_cls

    return decorator

  @classmethod
  def get_planner(cls, transformer: str | torch.nn.Module) -> type[TensorParallelismPlanner]:
    if isinstance(transformer, torch.nn.Module):
      name = transformer.__class__.__name__
    else:
      name = transformer
    planner_cls = None
    for planner_name in cls._tp_planner_registry:
      if name.startswith(planner_name):
        planner_cls = cls._tp_planner_registry.get(planner_name)
        break
    if planner_cls is None:
      raise ValueError(f"No planner registered under name: {name}")
    return planner_cls

  @classmethod
  def supported_planners(cls) -> tuple[int, list[str]]:
    val_planners = cls._tp_planner_registry.keys()
    return len(val_planners), [planner for planner in val_planners]
