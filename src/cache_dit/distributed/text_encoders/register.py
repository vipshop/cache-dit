import torch
import logging
from abc import abstractmethod
from typing import Dict, List, Tuple
from torch.distributed import DeviceMesh, init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, ParallelStyle, RowwiseParallel
from ..config import ParallelismConfig
from ...logger import init_logger
from ...platforms import current_platform

logger = init_logger(__name__)


class TextEncoderTensorParallelismPlanner:
  _supports_local_weight_shards = False

  def __init__(self):
    # Record the unique planned layer plans for later quantization/inspection.
    self.layer_plan_records = {}

  @abstractmethod
  def _apply(
    self,
    text_encoder: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> Tuple[torch.nn.Module, List[Dict[str, ParallelStyle]]]:  # text_encoder and layer plans
    raise NotImplementedError("apply method must be implemented by subclasses")

  def _preflight_local_weight_shards(
    self,
    text_encoder: torch.nn.Module,
    parallelism_config: ParallelismConfig,
  ) -> DeviceMesh:
    """Validate local weight eligibility across the replica and return the TP mesh."""
    raise NotImplementedError(f"{type(self).__name__} must implement local weight preflight.")

  def mesh(self, parallelism_config: ParallelismConfig, **kwargs):
    text_encoder_world_size = parallelism_config.text_encoder_world_size
    device_type = ("cpu" if torch.distributed.is_initialized()
                   and torch.distributed.get_backend() == "gloo" else current_platform.device_type)
    tp_mesh = init_device_mesh(
      device_type=device_type,
      mesh_shape=[text_encoder_world_size],
    )
    return tp_mesh

  def apply(
    self,
    text_encoder: torch.nn.Module,
    parallelism_config: ParallelismConfig,
    **kwargs,
  ) -> torch.nn.Module:
    from ..config import native_tp_enabled

    if not native_tp_enabled(parallelism_config):
      from ..tensor_parallel.sharding import use_legacy_dtensor_tp

      with use_legacy_dtensor_tp():
        text_encoder, layer_plans = self._apply(
          text_encoder=text_encoder,
          parallelism_config=parallelism_config,
          **kwargs,
        )
      self.record_plans(text_encoder, layer_plans)
      return text_encoder

    text_encoder, _ = self._apply(
      text_encoder=text_encoder,
      parallelism_config=parallelism_config,
      **kwargs,
    )

    return text_encoder

  def record_plans(self, text_encoder: torch.nn.Module, layer_plans: List[Dict[str,
                                                                               ParallelStyle]]):
    seen_plans = set()
    for layer_plan in layer_plans:
      plan_id = hash(frozenset(layer_plan.keys()))
      if plan_id not in seen_plans:
        seen_plans.add(plan_id)
        self.layer_plan_records[plan_id] = layer_plan
    rowwise_layers = set()
    colwise_layers = set()
    style_flags = {}
    for layer_plan in layer_plans:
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
    text_encoder._rowwise_layers = list(rowwise_layers)
    text_encoder._colwise_layers = list(colwise_layers)
    text_encoder._tp_layer_style_flags = style_flags


class TextEncoderTensorParallelismPlannerRegister:
  _text_encoder_tp_planner_registry: Dict[str, type[TextEncoderTensorParallelismPlanner]] = {}

  @classmethod
  def register(cls, name: str, *, local_weight_shards: bool = False):

    def decorator(planner_cls: type[TextEncoderTensorParallelismPlanner]):
      assert (name not in cls._text_encoder_tp_planner_registry
              ), f"TextEncoderTensorParallelismPlanner with name {name} is already registered."
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"Registering TextEncoderTensorParallelismPlanner: {name}")
      # Aliases share the class's opt-in. Subclasses opt in independently.
      already_enabled = vars(planner_cls).get("_supports_local_weight_shards", False)
      planner_cls._supports_local_weight_shards = already_enabled or local_weight_shards
      cls._text_encoder_tp_planner_registry[name] = planner_cls
      return planner_cls

    return decorator

  @classmethod
  def get_planner(cls,
                  text_encoder: str | torch.nn.Module) -> type[TextEncoderTensorParallelismPlanner]:
    if isinstance(text_encoder, torch.nn.Module):
      name = text_encoder.__class__.__name__
    else:
      name = text_encoder
    planner_cls = None
    for planner_name in cls._text_encoder_tp_planner_registry:
      if name.startswith(planner_name):
        planner_cls = cls._text_encoder_tp_planner_registry.get(planner_name)
        break
    if planner_cls is None:
      raise ValueError(f"No planner registered under name: {name}")
    return planner_cls

  @classmethod
  def supported_planners(cls, ) -> tuple[int, list[str]]:
    val_planners = cls._text_encoder_tp_planner_registry.keys()
    return len(val_planners), [p for p in val_planners]
