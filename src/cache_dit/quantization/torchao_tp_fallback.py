"""Visibility helpers for the TorchAO legacy DTensor TP rowwise guard.

The legacy PyTorch DTensor tensor-parallel path cannot keep per-row FP8 scales on rowwise
(RowParallel) layers, so TorchAO ``float8_per_row`` quantization either falls back those
layers to ``float8_per_tensor`` (``per_tensor_fallback=True``, the default) or excludes
them from quantization (``per_tensor_fallback=False``). These helpers turn that automatic
guard into one aggregated warning plus structured module metadata.

This module is pure Python: it imports neither ``torch`` nor ``torchao`` so the CPU-only
test lanes can exercise the layer accounting and warning text directly.
"""

from dataclasses import dataclass
from typing import Iterable, Sequence

TP_ROWWISE_FALLBACK_ATTR = "_torchao_tp_rowwise_fallback_layers"
TP_ROWWISE_EXTRA_EXCLUDED_ATTR = "_torchao_tp_rowwise_extra_excluded_layers"
TP_ROWWISE_GUARD_DISABLE_ENV = "CACHE_DIT_DISABLE_EXCLUDE_FOR_QUANTIZE_AFTER_TP"
_WARNING_EXAMPLE_LIMIT = 5


@dataclass(frozen=True)
class TpRowwiseGuardReport:
  """Visibility summary of one legacy TP rowwise guard pass.

  :param target_kind: ``"fallback"`` or ``"exclude"`` when the guard ran for rowwise layers, else
      ``""``.
  :param added_layers: Ordered, de-duplicated rowwise layers newly added to the target list.
  :param metadata_attr: Private module attribute to record ``added_layers`` under, or None.
  :param warning_message: Single aggregated warning text, or None when nothing was added.
  """

  target_kind: str
  added_layers: tuple[str, ...]
  metadata_attr: str | None
  warning_message: str | None


def compute_tp_rowwise_additions(rowwise_layers: Iterable[str],
                                 target_layers: Iterable[str]) -> tuple[str, ...]:
  """Return rowwise layers that are not already present in the target list.

  The original rowwise order is preserved and duplicates are dropped so the reported count and
  examples match the layers the guard newly adds.

  :param rowwise_layers: Ordered rowwise layer names reported on the module.
  :param target_layers: Layers already present in the destination list before the guard runs.
  :returns: Newly added layer names in first-seen order.
  """

  existing = set(target_layers)
  added: list[str] = []
  seen: set[str] = set()
  for name in rowwise_layers:
    if name in existing or name in seen:
      continue
    seen.add(name)
    added.append(name)
  return tuple(added)


def format_tp_rowwise_guard_warning(added_layers: Sequence[str], *,
                                    per_tensor_fallback: bool) -> str:
  """Build the single aggregated warning for a non-empty rowwise guard addition.

  :param added_layers: Newly added layer names in deterministic order.
  :param per_tensor_fallback: Whether the guard routed layers to fallback (True) or exclude.
  :returns: One single-line warning naming the count, first examples, switch and env override.
  """

  count = len(added_layers)
  examples = ", ".join(added_layers[:_WARNING_EXAMPLE_LIMIT])
  if count > _WARNING_EXAMPLE_LIMIT:
    examples += f", ... (+{count - _WARNING_EXAMPLE_LIMIT} more)"
  if per_tensor_fallback:
    return (f"TorchAO legacy DTensor TP guard downgraded {count} rowwise layer(s) to "
            f"float8_per_tensor (added to fallback_layers; per_tensor_fallback=True): {examples}. "
            "Set per_tensor_fallback=False to exclude these layers from quantization (keep BF16) "
            f"instead, or set {TP_ROWWISE_GUARD_DISABLE_ENV}=1 to disable this automatic legacy "
            "TP guard.")
  return (f"TorchAO legacy DTensor TP guard excluded {count} rowwise layer(s) from quantization "
          f"(added to exclude_layers; kept in BF16; per_tensor_fallback=False): {examples}. "
          "Set per_tensor_fallback=True to quantize these layers with float8_per_tensor instead, "
          f"or set {TP_ROWWISE_GUARD_DISABLE_ENV}=1 to disable this automatic legacy TP guard.")


def build_tp_rowwise_guard_report(
  *,
  rowwise_layers: Sequence[str],
  fallback_layers_before: Sequence[str],
  exclude_layers_before: Sequence[str],
  per_tensor_fallback: bool,
  guard_disabled: bool = False,
) -> TpRowwiseGuardReport:
  """Summarize what the legacy TP rowwise guard newly adds for one quantization context.

  :param rowwise_layers: Rowwise layers currently active for the guard (empty when the guard did
      not run or the legacy TP trigger was absent).
  :param fallback_layers_before: ``fallback_layers`` before the guard appended to it.
  :param exclude_layers_before: ``exclude_layers`` before the guard appended to it.
  :param per_tensor_fallback: Whether the guard targets ``fallback_layers`` (True) or
      ``exclude_layers`` (False).
  :param guard_disabled: Whether the developer env disabled the automatic guard.
  :returns: Report whose ``added_layers`` only contains layers the guard actually adds.
  """

  if guard_disabled or not rowwise_layers:
    return TpRowwiseGuardReport("", (), None, None)
  if per_tensor_fallback:
    target_kind = "fallback"
    target_before = fallback_layers_before
    metadata_attr = TP_ROWWISE_FALLBACK_ATTR
  else:
    target_kind = "exclude"
    target_before = exclude_layers_before
    metadata_attr = TP_ROWWISE_EXTRA_EXCLUDED_ATTR
  added = compute_tp_rowwise_additions(rowwise_layers, target_before)
  if not added:
    return TpRowwiseGuardReport(target_kind, (), None, None)
  message = format_tp_rowwise_guard_warning(added, per_tensor_fallback=per_tensor_fallback)
  return TpRowwiseGuardReport(target_kind, added, metadata_attr, message)
