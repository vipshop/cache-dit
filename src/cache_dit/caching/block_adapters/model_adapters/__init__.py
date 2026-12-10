"""Per-model-series BlockAdapter implementations.

Importing this package registers every adapter, because adapter dispatch is a **first matching
class-name prefix** walk over `BlockAdapterRegister._adapters` (insertion order, see
`_match_adapter`), so registration order is part of the semantics.

Ordering constraints inside the registry (a longer prefix must be registered before the shorter
one it shadows):

* ``Flux3`` before ``Flux``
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

There is no prefix shadowing across model series, so the import order below — first-appearance
order of the original monolithic ``adapters.py`` — only needs each series module's internal
definition order preserved. Do not reorder this list without re-checking the chains above.
"""

from . import flux
from . import mochi
from . import cogvideox
from . import minimax_h3
from . import wan
from . import hunyuan
from . import motif_video
from . import qwen_image
from . import echo
from . import ltx
from . import allegro
from . import cogview
from . import cosmos
from . import easyanimate
from . import skyreelsv2
from . import sd3
from . import consisid
from . import dit
from . import amused
from . import bria
from . import lumina
from . import omnigen
from . import pixart
from . import sana
from . import stable_audio
from . import visualcloze
from . import auraflow
from . import chroma
from . import shape_e
from . import hidream
from . import kandinsky
from . import prx
from . import chronoedit
from . import ming_image
from . import zimage
from . import ovis_image
from . import longcat
from . import glm_image
from . import helios
from . import ernie_image
from . import boogu_image
from . import krea2
from . import joy_image
from . import anyflow
from . import ideogram4
from . import moss_image
from . import nucleus_moe
from . import magi2
from . import lingbot_video
from . import mova
from . import nomas
