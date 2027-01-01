import importlib
from typing import Callable
from .block_adapters import BlockAdapter
from .block_adapters import FakeDiffusionPipeline
from .block_adapters import ParamsModifier
from .auto_block_adapters import AutoBlockAdapter
from .block_registers import BlockAdapterRegister
from cache_dit.logger import init_logger

logger = init_logger(__name__)


# Legacy generic placeholder kept for backward compatibility; new failures use
# `_make_import_error_adapter` to carry the specific failure reason.
def import_error_adapter(
  *args,
  **kwargs,
) -> BlockAdapter:
  raise ImportError("This BlockAdapter requires latest diffusers to be installed. "
                    "Please install diffusers from source.")


def _make_import_error_adapter(module_name: str, func_name: str,
                               reason: str) -> Callable[..., BlockAdapter]:
  """Build a placeholder factory that raises the specific import failure on call.

  :param module_name: Fully qualified module the factory belongs to.
  :param func_name: Public factory function name to preserve on the placeholder.
  :param reason: Original failure description (`ErrorType: message`).
  :returns: Callable placeholder raising `ImportError` with the recorded reason.
  """

  def _failing_adapter(*args, **kwargs) -> BlockAdapter:
    raise ImportError(f"BlockAdapter '{func_name}' from {module_name} failed to import and is "
                      f"unavailable: {reason}")

  _failing_adapter.__name__ = func_name
  _failing_adapter._cache_dit_import_error = True
  return _failing_adapter


def _safe_import(module_name: str, func_name: str) -> Callable[..., BlockAdapter]:
  package = __package__ if __package__ is not None else ""
  full_module = module_name if module_name.startswith("cache_dit.") else f"{package}{module_name}"
  recorded = BlockAdapterRegister._import_failures.get(full_module)
  if recorded is not None:
    return _make_import_error_adapter(full_module, func_name, recorded)

  # e.g., module_name = ".model_adapters.flux", func_name = "flux3_adapter"
  try:
    module = importlib.import_module(module_name, package=package)
  except ImportError as e:
    BlockAdapterRegister._record_import_failure(full_module, e, ())
    reason = f"{type(e).__name__}: {e}"
    logger.warning(f"Failed to import model adapter module {full_module}: {reason}")
    return _make_import_error_adapter(full_module, func_name, reason)

  try:
    return getattr(module, func_name)
  except AttributeError as e:
    reason = f"{type(e).__name__}: {e}"
    logger.warning(f"Model adapter factory {func_name} missing in {full_module}: {reason}")
    return _make_import_error_adapter(full_module, func_name, reason)


# NOTE: Each adapter lives in its model-series module under `.model_adapters/`. Importing any of
# them pulls in `.model_adapters`, whose `__init__` imports every series module in registration
# order (the registry dispatches by first matching class-name prefix, so that order is semantic).
flux3_adapter = _safe_import(".model_adapters.flux", "flux3_adapter")
flux_adapter = _safe_import(".model_adapters.flux", "flux_adapter")
mochi_adapter = _safe_import(".model_adapters.mochi", "mochi_adapter")
cogvideox_adapter = _safe_import(".model_adapters.cogvideox", "cogvideox_adapter")
wan_adapter = _safe_import(".model_adapters.wan", "wan_adapter")
causvid_wan_adapter = _safe_import(".model_adapters.wan", "causvid_wan_adapter")
longlive2_adapter = _safe_import(".model_adapters.wan", "longlive2_adapter")
hunyuanvideo_adapter = _safe_import(".model_adapters.hunyuan", "hunyuanvideo_adapter")
motif_video_adapter = _safe_import(".model_adapters.motif_video", "motif_video_adapter")
qwenimage_adapter = _safe_import(".model_adapters.qwen_image", "qwenimage_adapter")
ltxvideo_adapter = _safe_import(".model_adapters.ltx", "ltxvideo_adapter")
allegro_adapter = _safe_import(".model_adapters.allegro", "allegro_adapter")
cogview3plus_adapter = _safe_import(".model_adapters.cogview", "cogview3plus_adapter")
cogview4_adapter = _safe_import(".model_adapters.cogview", "cogview4_adapter")
cosmos_adapter = _safe_import(".model_adapters.cosmos", "cosmos_adapter")
anima_adapter = _safe_import(".model_adapters.cosmos", "anima_adapter")
easyanimate_adapter = _safe_import(".model_adapters.easyanimate", "easyanimate_adapter")
skyreelsv2_adapter = _safe_import(".model_adapters.skyreelsv2", "skyreelsv2_adapter")
sd3_adapter = _safe_import(".model_adapters.sd3", "sd3_adapter")
consisid_adapter = _safe_import(".model_adapters.consisid", "consisid_adapter")
dit_adapter = _safe_import(".model_adapters.dit", "dit_adapter")
amused_adapter = _safe_import(".model_adapters.amused", "amused_adapter")
bria_adapter = _safe_import(".model_adapters.bria", "bria_adapter")
lumina2_adapter = _safe_import(".model_adapters.lumina", "lumina2_adapter")
omnigen_adapter = _safe_import(".model_adapters.omnigen", "omnigen_adapter")
pixart_adapter = _safe_import(".model_adapters.pixart", "pixart_adapter")
sana_video_adapter = _safe_import(".model_adapters.sana", "sana_video_adapter")
sana_wm_adapter = _safe_import(".model_adapters.sana", "sana_wm_adapter")
sana_adapter = _safe_import(".model_adapters.sana", "sana_adapter")
stable_audio_3_adapter = _safe_import(".model_adapters.stable_audio", "stable_audio_3_adapter")
stabledudio_adapter = _safe_import(".model_adapters.stable_audio", "stabledudio_adapter")
visualcloze_adapter = _safe_import(".model_adapters.visualcloze", "visualcloze_adapter")
auraflow_adapter = _safe_import(".model_adapters.auraflow", "auraflow_adapter")
chroma_adapter = _safe_import(".model_adapters.chroma", "chroma_adapter")
shape_adapter = _safe_import(".model_adapters.shape_e", "shape_adapter")
hidream_adapter = _safe_import(".model_adapters.hidream", "hidream_adapter")
hunyuandit_adapter = _safe_import(".model_adapters.hunyuan", "hunyuandit_adapter")
hunyuanditpag_adapter = _safe_import(".model_adapters.hunyuan", "hunyuanditpag_adapter")
kandinsky5_adapter = _safe_import(".model_adapters.kandinsky", "kandinsky5_adapter")
prx_adapter = _safe_import(".model_adapters.prx", "prx_adapter")
hunyuan_image_adapter = _safe_import(".model_adapters.hunyuan", "hunyuan_image_adapter")
chronoedit_adapter = _safe_import(".model_adapters.chronoedit", "chronoedit_adapter")
zimage_adapter = _safe_import(".model_adapters.zimage", "zimage_adapter")
ovis_image_adapter = _safe_import(".model_adapters.ovis_image", "ovis_image_adapter")
longcat_video_avatar_adapter = _safe_import(".model_adapters.longcat",
                                            "longcat_video_avatar_adapter")
longcat_audio_dit_adapter = _safe_import(".model_adapters.longcat", "longcat_audio_dit_adapter")
longcat_image_adapter = _safe_import(".model_adapters.longcat", "longcat_image_adapter")
ernie_image_adapter = _safe_import(".model_adapters.ernie_image", "ernie_image_adapter")
boogu_image_adapter = _safe_import(".model_adapters.boogu_image", "boogu_image_adapter")
krea2_adapter = _safe_import(".model_adapters.krea2", "krea2_adapter")
bria_fibo_adapter = _safe_import(".model_adapters.bria", "bria_fibo_adapter")
bria_fibo2_adapter = _safe_import(".model_adapters.bria", "bria_fibo2_adapter")
echo_adapter = _safe_import(".model_adapters.echo", "echo_adapter")
joy_image_adapter = _safe_import(".model_adapters.joy_image", "joy_image_adapter")
anyflow_adapter = _safe_import(".model_adapters.anyflow", "anyflow_adapter")
ideogram46_adapter = _safe_import(".model_adapters.ideogram4", "ideogram46_adapter")
ideogram4_adapter = _safe_import(".model_adapters.ideogram4", "ideogram4_adapter")
moss_image_adapter = _safe_import(".model_adapters.moss_image", "moss_image_adapter")
hidream_o1_image_adapter = _safe_import(".model_adapters.hidream", "hidream_o1_image_adapter")
nucleus_moe_adapter = _safe_import(".model_adapters.nucleus_moe", "nucleus_moe_adapter")
kandinsky6_adapter = _safe_import(".model_adapters.kandinsky", "kandinsky6_adapter")
kandinsky_s2v_adapter = _safe_import(".model_adapters.kandinsky", "kandinsky_s2v_adapter")
lingbot_video_adapter = _safe_import(".model_adapters.lingbot_video", "lingbot_video_adapter")
hy_nomas_adapter = _safe_import(".model_adapters.nomas", "hy_nomas_adapter")
magi2_preview_adapter = _safe_import(".model_adapters.magi2", "magi2_preview_adapter")
mova_adapter = _safe_import(".model_adapters.mova", "mova_adapter")
