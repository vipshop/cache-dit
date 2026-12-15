"""Shared compatibility helper for deprecated ``patch_functors`` submodules."""

import importlib
import sys
import warnings

_MESSAGE = (
  "cache_dit.caching.patch_functors submodules are deprecated and will be removed after "
  "cache-dit v2.0.0. Use cache_dit.normalization.passes or cache_dit.caching.v1.lowering instead.")

_TARGETS = {
  "functor_base": None,
  "functor_bria_fibo": "bria_fibo",
  "functor_bria_fibo2": "bria_fibo2",
  "functor_chroma": "chroma",
  "functor_cosmos3": "cosmos3",
  "functor_dit": "dit",
  "functor_ernie_image": "ernie_image",
  "functor_flux": "flux",
  "functor_glm_image": "glm_image",
  "functor_hidream": "hidream",
  "functor_hunyuan_dit": "hunyuan_dit",
  "functor_ltx2": "ltx2",
  "functor_motif_video": "motif_video",
  "functor_qwen_image_21": "qwen_image21",
  "functor_qwen_image_controlnet": "qwen_image_controlnet",
  "functor_sana_wm_refiner": "sana_wm_refiner",
  "functor_wan_animate_2": "wan_animate_2",
  "functor_wan_vace": "wan_vace",
  "functor_zimage_controlnet": "zimage_controlnet",
}


def expose(module_name: str, target: str) -> None:
  """Redirect one old submodule name to its new implementation location.

  :param module_name: Fully qualified legacy submodule name executing this helper.
  :param target: Legacy target name, e.g. ``functor_flux`` or ``functor_base``.
  """
  warnings.warn(_MESSAGE, DeprecationWarning, stacklevel=2)
  caller = sys.modules[module_name]
  model_name = _TARGETS.get(target, None)

  def __getattr__(attr):
    if attr in ("PatchFunctor", "ImportErrorPatchFunctor") or attr.endswith("PatchFunctor"):
      from ..v1 import lowering as legacy

      return getattr(legacy, attr)
    if model_name is None:
      from ..v1.lowering import functor_base

      return getattr(functor_base, attr)
    impl = importlib.import_module(f"...normalization.passes.{model_name}", package=__package__)
    return getattr(impl, attr)

  def __dir__():
    if model_name is None:
      return ["PatchFunctor", "ImportErrorPatchFunctor"]
    impl = importlib.import_module(f"...normalization.passes.{model_name}", package=__package__)
    names = [name for name in dir(impl) if not name.startswith("__")]
    return sorted(set(names + ["PatchFunctor"]))

  caller.__getattr__ = __getattr__
  caller.__dir__ = __dir__
