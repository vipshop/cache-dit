import inspect
import torch
from typing import List, Optional, Tuple, Union

from ....logger import init_logger

logger = init_logger(__name__)


def _relaxed_assert(
  transformer: torch.nn.Module,
  allow_classes: Optional[Union[
    torch.nn.Module,
    List[torch.nn.Module],
    Tuple[torch.nn.Module],
  ]] = None,
) -> None:
  if allow_classes is not None and not isinstance(allow_classes, (list, tuple)):
    allow_classes = (allow_classes, )
  if allow_classes is not None and isinstance(transformer, allow_classes):
    # The expected class (or a cache-dit subclass of it, which lives outside `diffusers`) matched,
    # so there is nothing to check and nothing worth logging.
    return
  _imported_module_ = transformer.__module__
  if _imported_module_.startswith("diffusers"):
    # Only apply strict check for Diffusers transformers
    if allow_classes is not None:
      assert isinstance(
        transformer, allow_classes), (f"Transformer class {transformer.__class__.__name__} not in "
                                      f"allowed classes: {[cls.__name__ for cls in allow_classes]}")
    else:
      logger.warning("No allowed classes provided for transformer strict type check "
                     "in BlockAdapter. Skipping strict type check.")
  else:
    # Otherwise, just log a warning and skip strict type check, e.g:
    # sglang/multimodal_gen/runtime/models/dits/flux.py#L411
    logger.warning(f"Transformer class {transformer.__class__.__name__} is from "
                   f"{_imported_module_.split('.')[0]} not diffusers, skipping strict type check "
                   "in BlockAdapter.")


def _default_call_float(pipe, name: str) -> Optional[float]:
  """Return a numeric default of the pipeline's `__call__`, if discoverable.

  :param pipe: Pipeline instance.
  :param name: Name of the `__call__` parameter to look up.
  :returns: The parameter default, or `None` when it is missing or not a plain number.
  """

  try:
    default = inspect.signature(pipe.__call__).parameters[name].default
    if isinstance(default, (int, float)):
      return float(default)
  except (AttributeError, KeyError, TypeError, ValueError):
    pass
  return None
