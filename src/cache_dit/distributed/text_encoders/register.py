import torch
import logging
from abc import abstractmethod
from typing import Dict, List, Tuple
from torch.distributed import DeviceMesh, init_device_mesh
from torch.distributed.tensor.parallel import ParallelStyle
from ..config import ParallelismConfig
from ...logger import init_logger
from ...platforms import current_platform

logger = init_logger(__name__)


class TextEncoderTensorParallelismPlanner:
  _supports_local_weight_shards = False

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
    text_encoder, _ = self._apply(
      text_encoder=text_encoder,
      parallelism_config=parallelism_config,
      **kwargs,
    )

    return text_encoder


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
