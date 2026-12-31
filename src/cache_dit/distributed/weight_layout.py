"""In-place tensor-parallel weight layout records and their exact inverse restores."""

from collections.abc import Callable

WEIGHT_LAYOUT_ATTR = "_cache_dit_tp_weight_layout"


def check_weight_layout_available(module: object, layout: str) -> None:
  """Reject a second in-place TP weight layout pass while the record is still attached.

  :param module: Module whose weights are about to be rearranged.
  :param layout: Human-readable name of the requested layout transformation.
  :raises RuntimeError: If `module` already carries a recorded TP weight layout.
  """

  current = module.__dict__.get(WEIGHT_LAYOUT_ATTR)
  if current is None:
    return
  raise RuntimeError(
    f"{module.__class__.__name__} weights already carry the tensor-parallel layout "
    f"{current[0]!r}; call remove_parallelism_stats() to restore the original weight layout "
    f"before applying {layout!r} again.")


def record_weight_layout(
  module: object,
  layout: str,
  inverse: Callable[[], None],
) -> None:
  """Attach the inverse of one in-place TP weight layout to its owning module.

  The record only stores the layout name and a closure over shape metadata, so it never keeps an
  extra copy of the model weights alive.

  :param module: Module whose weight layout was changed in place.
  :param layout: Human-readable layout name.
  :param inverse: Callable that writes the original layout back into `module`.
  """

  module.__dict__[WEIGHT_LAYOUT_ATTR] = (layout, inverse)


def restore_weight_layouts(owner) -> list[str]:
  """Run every recorded layout inverse under `owner` and drop the records.

  :param owner: Parallelized module whose subtree holds the layout records.
  :returns: Layout names restored, in deterministic module order.
  """

  restored: list[str] = []
  for module in owner.modules():
    record = module.__dict__.pop(WEIGHT_LAYOUT_ATTR, None)
    if record is None:
      continue
    layout, inverse = record
    inverse()
    restored.append(layout)
  return restored
