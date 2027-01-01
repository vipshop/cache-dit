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


# FLUX.2-Klein-KV replaces every block's attention processor with one of these two classes: they
# read `kv_cache_mode` / `kv_cache` / `num_ref_tokens` from the forward kwargs and keep per-layer
# reference-token K/V, so the model's loop contract differs from the plain FLUX.2 transformer.
_FLUX2_KV_PROCESSORS = frozenset({"Flux2KVAttnProcessor", "Flux2KVParallelSelfAttnProcessor"})


def _flux2_kv_processor_types() -> tuple:
  """Return the FLUX.2 KV attention processor classes when this diffusers build ships them.

  :returns: The processor classes, or an empty tuple on diffusers builds without KV processors.
  """

  try:
    from diffusers.models.transformers.transformer_flux2 import (
      Flux2KVAttnProcessor,
      Flux2KVParallelSelfAttnProcessor,
    )
  except (ImportError, AttributeError):
    return ()
  return (Flux2KVAttnProcessor, Flux2KVParallelSelfAttnProcessor)


def _flux2_uses_kv_cache(transformer) -> bool:
  """Whether a FLUX.2 transformer runs the FLUX.2-Klein-KV reference-KV attention processors.

  The check looks at the block attention processors themselves (instance type, with a class-name
  fallback for vendored processors), never at the pipeline class name: plain FLUX.2 and FLUX.2-Klein
  transformers share the same class and must keep their old contract.

  :param transformer: Candidate FLUX.2 transformer.
  :returns: True when the transformer carries the FLUX.2 KV-cache attention processors.
  """

  for blocks_attr in ("transformer_blocks", "single_transformer_blocks"):
    blocks = getattr(transformer, blocks_attr, None)
    if blocks is None:
      continue
    try:
      first = blocks[0]
    except (IndexError, KeyError, TypeError):
      continue
    processor = getattr(getattr(first, "attn", None), "processor", None)
    if processor is None:
      continue
    if type(processor).__name__ in _FLUX2_KV_PROCESSORS or isinstance(processor,
                                                                      _flux2_kv_processor_types()):
      return True
  return False
