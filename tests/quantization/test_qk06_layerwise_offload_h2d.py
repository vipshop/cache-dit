"""CPU guards for layerwise offload pending-only transfer reaping."""

from types import SimpleNamespace

import torch

from cache_dit.offload.layerwise import LayerwiseOffloadHandle
from cache_dit.offload.layerwise import _LayerwiseTarget


def _handle_with_targets(count: int) -> LayerwiseOffloadHandle:
  handle = object.__new__(LayerwiseOffloadHandle)
  handle.targets = [
    _LayerwiseTarget(name=f"t{index}", module=torch.nn.Identity(), index=index)
    for index in range(count)
  ]
  handle._init_runtime_bookkeeping()
  handle.onload_device = torch.device("cuda", 0)
  handle.offload_device = torch.device("cpu")
  released: list[int] = []
  handle._onload_pool = SimpleNamespace(release=released.append)
  handle._offload_pool = SimpleNamespace(release=released.append)
  handle.released_stream_slots = released
  return handle


class _Event:

  def __init__(self, done: bool = False) -> None:
    self.done = done
    self.queries = 0

  def query(self) -> bool:
    self.queries += 1
    return self.done


def test_reap_completed_transfers_only_visits_pending_targets() -> None:
  handle = _handle_with_targets(32)
  onload_seen: list[int] = []
  offload_seen: list[int] = []
  handle._reap_completed_onload = lambda target: onload_seen.append(target.index)
  handle._reap_completed_offload = lambda target: offload_seen.append(target.index)
  handle._pending_onload_targets.update({3, 19})
  handle._pending_offload_targets.add(27)
  handle._reap_completed_transfers()
  assert sorted(onload_seen) == [3, 19]
  assert offload_seen == [27]


def test_reap_promotes_completed_pending_onload_to_ready() -> None:
  handle = _handle_with_targets(4)
  target = handle.targets[0]
  target.resident_device = handle.onload_device
  target.prefetch_residency_bytes = 4096
  event = _Event(done=True)
  target.pending_onload_event = event
  target.pending_onload_stream_index = 0
  handle._pending_onload_targets.add(0)
  handle._pending_onload_residency_bytes = 4096
  handle._reap_completed_transfers()
  assert event.queries == 1
  assert target.pending_onload_event is None
  assert target.pending_onload_stream_index is None
  assert handle._pending_onload_targets == set()
  assert handle._pending_onload_residency_bytes == 0
  assert handle._ready_onload_targets == {0}
  assert handle._ready_onload_residency_bytes == 4096
  assert handle.released_stream_slots == [0]


def test_reap_skips_consumed_prefetched_pending_event() -> None:
  handle = _handle_with_targets(2)
  target = handle.targets[0]
  event = _Event(done=True)
  target.pending_onload_event = event
  target.pending_onload_stream_index = 0
  # Consumed prefetched targets leave the pending set before `_await_target_onload`.
  assert handle._pending_onload_targets == set()
  handle._reap_completed_transfers()
  assert event.queries == 0
  assert target.pending_onload_event is event
  assert handle.released_stream_slots == []


def test_reap_clears_completed_pending_offload() -> None:
  handle = _handle_with_targets(2)
  target = handle.targets[1]
  event = _Event(done=True)
  target.pending_offload_event = event
  target.pending_offload_stream_index = 0
  handle._pending_offload_targets.add(1)
  handle._reap_completed_transfers()
  assert event.queries == 1
  assert target.pending_offload_event is None
  assert target.pending_offload_stream_index is None
  assert handle._pending_offload_targets == set()
  assert handle.released_stream_slots == [0]
