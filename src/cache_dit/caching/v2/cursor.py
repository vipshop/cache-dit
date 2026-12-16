"""Block cursors for the per-block cache scheduler."""

import dataclasses
from typing import Any, Optional

import torch


@dataclasses.dataclass
class BlockCursor:
  """Mutable state owned by one coordinator during one transformer pass."""

  active: bool = True
  phase: str = "prefix"
  calls: int = 0
  compute_calls: int = 0
  decision_calls: int = 0
  apply_cache_calls: int = 0
  last_index: int = -1
  seen_indices: list[int] = dataclasses.field(default_factory=list)
  force_compute_reason: Optional[str] = None
  record_step: bool = True
  preserve_history: bool = True
  cfg_branch: Optional[bool] = None
  cache_hit: bool = False
  bn_stored: bool = False
  original_hidden: Optional[torch.Tensor] = None
  original_encoder: Optional[torch.Tensor] = None
  fn_hidden: Optional[torch.Tensor] = None
  fn_encoder: Optional[torch.Tensor] = None
  last_hidden: Optional[torch.Tensor] = None
  last_encoder: Optional[torch.Tensor] = None
  skip_hidden: Optional[torch.Tensor] = None
  skip_encoder: Optional[torch.Tensor] = None
  metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
