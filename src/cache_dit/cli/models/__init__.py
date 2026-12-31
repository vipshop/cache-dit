"""Registered model adapters for the generate, serve and profile entry points.

The order below is the registration order. Keep additions at the position that matches the
intended `list` order; variants of one model family belong in the same module.

A family module may fail to import when an optional dependency is missing. That failure is isolated
to the family: registrations it already made are rolled back, the error is logged, and the remaining
families still load. A failure in every family raises, so the CLI never silently exposes an empty
registry.
"""

import importlib
from typing import Dict, Tuple

from ...logger import init_logger
from ..registers import ModelRegistry

logger = init_logger(__name__)

_MODEL_MODULES = (
  "flux",
  "flux2",
  "flux3",
  "qwen_image",
  "qwen_image_21",
  "skyreels_v2",
  "ltx",
  "ltx25",
  "wan",
  "ovis_image",
  "zimage",
  "longcat_image",
  "glm_image",
  "firered_image",
  "helios",
  "cosmos3",
  "ernie_image",
  "krea2",
  "joy_image",
  "bria_fibo",
  "echo",
  "motif_video",
  "anyflow",
  "minimax_h3",
  "fasth3",
  "prx_pixel",
  "anima",
  "ideogram4",
  "ideogram46",
  "moss_image",
  "ming_image",
  "hidream_o1",
  "nucleus_image",
  "kandinsky6",
  "kandinsky_s2v",
  "longcat_audio",
  "stable_audio_3",
  "sana_wm",
  "sana_video2",
  "lingbot_video",
  "causvid_wan",
  "longlive2",
  "wan_s2v",
  "sana_video",
  "longcat_avatar",
  "magi2",
  "mova",
  "hy_nomas",
  "pika_h3_flex",
  "minimax_h3_image",
  "ph3_image",
)


def _import_model_modules(modules: Tuple[str, ...]) -> Dict[str, Exception]:
  """Import model families without letting one optional failure hide the others.

  :param modules: Family module names, in registration order.
  :returns: Import failures keyed by family module name.
  """
  errors: Dict[str, Exception] = {}
  for name in modules:
    registered_before = set(ModelRegistry.list_models())
    try:
      importlib.import_module(f".{name}", __name__)
    except (ImportError, AttributeError) as error:
      for registered in set(ModelRegistry.list_models()) - registered_before:
        ModelRegistry.unregister(registered)
      errors[name] = error
      logger.warning("Skipping model family '%s': %s", name, error)
  if errors and not ModelRegistry.list_models():
    first_name, first_error = next(iter(errors.items()))
    raise ImportError(f"No model family could be imported; '{first_name}' failed first.") \
        from first_error
  return errors


_MODEL_IMPORT_ERRORS = _import_model_modules(_MODEL_MODULES)

__all__ = ["_MODEL_MODULES", "_MODEL_IMPORT_ERRORS"]
