"""Per-model-series BlockAdapter implementations.

Importing this package registers every adapter, because adapter dispatch is a **first matching
class-name prefix** walk over `BlockAdapterRegister._adapters` (insertion order, see
`_match_adapter`), so registration order is part of the semantics.

Ordering constraints inside the registry (a longer prefix must be registered before the shorter
one it shadows):

* ``Flux3`` before ``Flux``
* ``Ideogram46`` before ``Ideogram4``
* ``MiniMaxH3Image`` before ``MiniMaxH3``
* ``WanSpeechToVideo`` / ``WanS2V`` / ``WanAnimate2`` before ``Wan``
* ``_QwenImage21`` / ``QwenImage21`` before ``QwenImage``
* ``BriaFibo2`` before ``BriaFibo`` before ``Bria``
* ``HiDreamO1Image`` before ``HiDream``
* ``SanaVideo2`` before ``SanaVideo``; ``SanaVideo`` / ``SanaImageToVideo`` / ``SanaWM`` before
  ``Sana``
* ``StableAudio3`` before ``StableAudio``
* ``HunyuanDiT`` before ``HunyuanDiTPAG`` (existing behavior: a ``HunyuanDiTPAG*`` class hits the
  ``HunyuanDiT`` prefix first; kept as-is)

There is no prefix shadowing across model series, so `_SERIES_MODULES` — first-appearance order of
the original monolithic ``adapters.py`` — only needs each series module's internal definition order
preserved. Do not reorder `_SERIES_MODULES` without re-checking the chains above. A series module
that fails to import (or raises `AttributeError` from dependency API drift) is skipped as a whole
without aborting or reordering the remaining series.
"""

import ast
import importlib
from pathlib import Path
from typing import List

from ..block_registers import BlockAdapterRegister
from ....logger import init_logger

logger = init_logger(__name__)

_SERIES_MODULES = (
  "flux",
  "mochi",
  "cogvideox",
  "minimax_h3",
  "wan",
  "hunyuan",
  "motif_video",
  "qwen_image",
  "echo",
  "ltx",
  "allegro",
  "cogview",
  "cosmos",
  "easyanimate",
  "skyreelsv2",
  "sd3",
  "consisid",
  "dit",
  "amused",
  "bria",
  "lumina",
  "omnigen",
  "pixart",
  "sana",
  "stable_audio",
  "visualcloze",
  "auraflow",
  "chroma",
  "shape_e",
  "hidream",
  "kandinsky",
  "prx",
  "chronoedit",
  "ming_image",
  "zimage",
  "ovis_image",
  "longcat",
  "glm_image",
  "helios",
  "ernie_image",
  "boogu_image",
  "krea2",
  "joy_image",
  "anyflow",
  "ideogram4",
  "moss_image",
  "nucleus_moe",
  "magi2",
  "lingbot_video",
  "mova",
  "nomas",
)


def _declared_register_prefixes(module_path: Path) -> List[str]:
  """Read literal `register(...)` prefix strings from a module file without importing it.

  :param module_path: Path to the model-series Python source file.
  :returns: Literal registered prefixes in source order, de-duplicated.
  """
  try:
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
  except (OSError, SyntaxError, UnicodeDecodeError):
    return []
  prefixes: List[str] = []
  for node in ast.walk(tree):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "BlockAdapterRegister"
        and node.func.attr == "register" and node.args and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)):
      value = node.args[0].value
      if value not in prefixes:
        prefixes.append(value)
  return prefixes


def _import_series_module(module_name: str) -> bool:
  """Import one series module, rolling back partial registrations on ImportError/AttributeError.

  :param module_name: Module stem under this package (an entry of `_SERIES_MODULES`).
  :returns: `True` when the module imported cleanly, `False` when isolated for `ImportError` or
    `AttributeError`. Other exceptions propagate unchanged.
  """
  full_name = f"{__name__}.{module_name}"
  before = set(BlockAdapterRegister._adapters)
  try:
    importlib.import_module(full_name)
  except (ImportError, AttributeError) as exc:
    added = [p for p in BlockAdapterRegister._adapters if p not in before]
    declared = [
      p for p in _declared_register_prefixes(Path(__file__).resolve().parent / f"{module_name}.py")
      if p not in before and p not in added
    ]
    BlockAdapterRegister._record_import_failure(full_name, exc, added + declared)
    return False
  return True


_failed_modules = [name for name in _SERIES_MODULES if not _import_series_module(name)]
if _failed_modules:
  logger.warning(
    f"{len(_failed_modules)} of {len(_SERIES_MODULES)} model adapter modules failed to "
    f"import and their prefixes were skipped (surviving prefixes keep their relative "
    f"order): {_failed_modules}; reasons are in BlockAdapterRegister.import_failures().")
