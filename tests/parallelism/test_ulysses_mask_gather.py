"""Broadcast-mask gather in UlyssesAttention must not size-gather per layer.

Under equipartition every rank owns the same local length, so the helper
resolves sizes from the Ulysses group instead of `_gather_size` (a real
collective plus a host-syncing `.item()`). These tests use a fake
communicator; no process group is initialized.
"""

from types import SimpleNamespace

import pytest
import torch

from cache_dit.distributed.communicate import primitives
from cache_dit.distributed.context_parallel import ulysses


class _FakeComm:
  """Stand-in for `_FusedAll2AllComm` recording the requested sizes."""

  def __init__(self, group):
    self._group = group
    self.calls = []

  @property
  def group(self):
    return self._group

  fused_enabled = True

  def send_qkv(self, query, key, value, seq_split_sizes=None):
    return _Waitable((query, key, value))

  def send_o(self, out, seq_split_sizes=None):
    return _Waitable(out)

  def all_gather_tensor_dim(self, x, dim, dim_sizes=None):
    assert dim_sizes is not None, "helper must always pass explicit sizes"
    self.calls.append((dim, tuple(dim_sizes)))
    return torch.cat([x] * len(dim_sizes), dim=dim)


class _Waitable:

  def __init__(self, value):
    self.value = value

  def wait(self):
    return self.value


def test_mask_gather_uses_equipartition_sizes_from_ulysses_group(monkeypatch):
  group = object()
  comm = _FakeComm(group)
  mask = torch.ones(2, 1, 1, 7)

  def _no_size_gather(*args, **kwargs):
    raise AssertionError("_gather_size must not be called under equipartition")

  monkeypatch.setattr(primitives, "_gather_size", _no_size_gather)
  monkeypatch.setattr(ulysses.dist, "get_world_size", lambda group=None: 3)

  gathered = ulysses._gather_broadcast_attn_mask(comm, mask, None)

  assert comm.calls == [(-1, (7, 7, 7))]
  assert gathered.shape == (2, 1, 1, 21)
  torch.testing.assert_close(gathered, torch.ones(2, 1, 1, 21))


def test_mask_gather_reuses_uaa_k_splits(monkeypatch):
  group = object()
  comm = _FakeComm(group)
  mask = torch.ones(1, 1, 1, 5)
  monkeypatch.setattr(ulysses.dist, "get_world_size", lambda group=None: 3)

  gathered = ulysses._gather_broadcast_attn_mask(comm, mask, [5, 4, 6])

  assert comm.calls == [(-1, (5, 4, 6))]
  assert gathered.shape == (1, 1, 1, 15)


def test_mask_gather_is_identity_for_single_rank_group(monkeypatch):
  group = object()
  comm = _FakeComm(group)
  mask = torch.ones(1, 1, 1, 5)
  monkeypatch.setattr(ulysses.dist, "get_world_size", lambda group=None: 1)

  assert ulysses._gather_broadcast_attn_mask(comm, mask, None) is mask
  assert comm.calls == []


def test_ulysses_forward_gathers_local_mask_through_helper(monkeypatch):
  group = object()
  comm = _FakeComm(group)
  monkeypatch.setattr(ulysses, "_FusedAll2AllComm", lambda _cp_config: comm)
  monkeypatch.setattr(ulysses.dist, "get_world_size", lambda group=None: 3)
  seen = {}

  def forward_op(ctx, query, key, value, attn_mask, *args, **kwargs):
    seen["mask"] = attn_mask
    return query

  query = torch.randn(1, 5, 2, 4)
  key = torch.randn(1, 5, 2, 4)
  value = torch.randn(1, 5, 2, 4)
  mask = torch.zeros(1, 1, 1, 5)
  out = ulysses.UlyssesAttention.forward(
    SimpleNamespace(),
    query,
    key,
    value,
    mask,
    0.0,
    False,
    None,
    False,
    False,
    None,
    forward_op,
    None,
    _cp_config=SimpleNamespace(ulysses_anything=False),
  )
  torch.testing.assert_close(out, query)
  assert comm.calls == [(-1, (5, 5, 5))]
  assert seen["mask"].shape == (1, 1, 1, 15)


def test_qwen_planner_rejects_ring_for_text_masks():
  from cache_dit.distributed.transformers.qwen_image import (QwenImageContextParallelismPlanner)

  with pytest.raises(NotImplementedError, match="Ring/USP"):
    QwenImageContextParallelismPlanner()._apply(
      parallelism_config=SimpleNamespace(ring_size=2, ulysses_async=False))
