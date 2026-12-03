"""Layout and protocol tests for backend-agnostic head-chunk communication."""

from types import SimpleNamespace

import pytest
import torch

from cache_dit.distributed.communicate import head_chunk


def _receive_reference(plane: torch.Tensor) -> torch.Tensor:
  world_size, batch, seq_local, num_heads, head_dim = plane.shape
  return torch.stack([
    plane[w, b, s, h, d] for b in range(batch) for w in range(world_size) for s in range(seq_local)
    for h in range(num_heads) for d in range(head_dim)
  ]).reshape(batch, world_size * seq_local, num_heads, head_dim)


@pytest.mark.parametrize("batch,world_size,seq_local", [(1, 2, 5), (1, 4, 100), (2, 2, 7),
                                                        (2, 4, 300)])
def test_receive_plane_to_nhd_matches_independent_reference(batch, world_size, seq_local):
  packed = torch.arange(world_size * batch * seq_local * 3 * 3 * 2).reshape(
    world_size, batch, seq_local, 3, 3, 2)
  for plane in packed.unbind(dim=3):
    actual = head_chunk._receive_plane_to_nhd(plane)
    expected = _receive_reference(plane)
    assert torch.equal(actual, expected)
    if batch == 1:
      assert actual.data_ptr() == plane.data_ptr()
      assert actual.stride(1) == plane.stride(2)
      assert actual.stride(2) == 2
      assert actual.stride(3) == 1


@pytest.mark.parametrize("batch,world_size,seq_local", [(1, 2, 5), (2, 2, 7), (2, 4, 100)])
def test_attention_output_to_send_major_round_trip(batch, world_size, seq_local):
  out = torch.arange(batch * world_size * seq_local * 3 * 2).reshape(batch, world_size * seq_local,
                                                                     3, 2)
  send = head_chunk._attention_output_to_send_major(out, world_size, seq_local)
  assert send.is_contiguous()
  restored = send.permute(1, 0, 2, 3, 4).reshape_as(out)
  assert torch.equal(restored, out)
  if batch == 1:
    assert send.data_ptr() == out.data_ptr()


def test_noncontiguous_attention_output_is_materialized():
  base = torch.arange(1 * 3 * 8 * 2).reshape(1, 3, 8, 2)
  out = base.permute(0, 2, 1, 3)
  assert not out.is_contiguous()
  send = head_chunk._attention_output_to_send_major(out, 2, 4)
  assert send.data_ptr() != out.data_ptr()
  assert send.is_contiguous()
  assert torch.equal(send.permute(1, 0, 2, 3, 4).reshape_as(out), out)


@pytest.mark.parametrize("batch,world_size,groups,num_heads", [(1, 2, 2, 16), (2, 2, 2, 16),
                                                               (1, 4, 3, 24), (2, 4, 2, 16)])
def test_head_mapping_and_final_merge_are_inverse(batch, world_size, groups, num_heads):
  seq_local, head_dim = 5, 2
  head_chunk_size = num_heads // (world_size * groups)
  local = []
  for src in range(world_size):
    query = torch.arange(batch * seq_local * num_heads * head_dim).reshape(
      batch, seq_local, num_heads, head_dim) + src * 100000
    local.append(query)
  returned = [[[None for _ in range(groups)] for _ in range(world_size)] for _ in range(world_size)]

  for dst in range(world_size):
    for chunk_id in range(groups):
      received = []
      for src in range(world_size):
        head_begin = (dst * groups + chunk_id) * head_chunk_size
        head_end = head_begin + head_chunk_size
        received.append(local[src][:, :, head_begin:head_end])
      received = torch.stack(received, dim=0)
      logical = received.permute(1, 0, 2, 3, 4).reshape(batch, world_size * seq_local,
                                                        head_chunk_size, head_dim)
      group_out = head_chunk._attention_output_to_send_major(logical, world_size, seq_local)
      for target in range(world_size):
        returned[target][dst][chunk_id] = group_out[target]

  for target in range(world_size):
    per_target = [torch.stack(rank_groups, dim=0) for rank_groups in returned[target]]
    out_recv = torch.stack(per_target, dim=1)
    merged = out_recv.permute(2, 3, 1, 0, 4, 5).reshape(batch, seq_local, num_heads, head_dim)
    assert torch.equal(merged, local[target])


class _FakeWork:

  def __init__(self, events, label):
    self._events = events
    self._label = label
    self.wait_count = 0

  def wait(self):
    self.wait_count += 1
    self._events.append(("wait", self._label))


class _FakeDist:
  """Single-process collective fake that records protocol order."""

  def __init__(self, monkeypatch, world_size=2):
    self.world_size = world_size
    self.events = []
    self.works = []
    monkeypatch.setattr(
      head_chunk, "dist",
      SimpleNamespace(get_world_size=lambda group: world_size,
                      all_to_all_single=self.all_to_all_single))

  def all_to_all_single(self, recv, send, group, async_op):
    assert async_op
    assert recv.is_contiguous()
    assert send.is_contiguous()
    label = len(self.works)
    self.events.append(("post", label))
    recv.copy_(send)
    work = _FakeWork(self.events, label)
    self.works.append(work)
    return work


def _fake_config():
  group = SimpleNamespace(group_name="fake")
  mesh = SimpleNamespace(get_group=lambda: group)
  return SimpleNamespace(_ulysses_mesh=mesh)


def _make_qkv(batch=1, seq_local=5, num_heads=8, head_dim=2):
  query = torch.randn(batch, seq_local, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
  return query, torch.randn_like(query), torch.randn_like(query)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tensors are required")
def test_communicator_posts_every_qkv_before_any_wait(monkeypatch):
  fake = _FakeDist(monkeypatch)
  comm = head_chunk._All2AllHeadChunkComm(_fake_config(), head_groups=2)
  handles = comm.send_qkv(*_make_qkv())
  assert [event for event in fake.events if event[0] == "post"] == [("post", 0), ("post", 1)]
  assert not any(event[0] == "wait" for event in fake.events)

  query, key, value = handles[0].wait()
  assert query.shape == key.shape == value.shape == (1, 10, 2, 2)
  assert query.data_ptr() == handles[0]._packed_recv.data_ptr()
  assert query.stride() == (10 * 12, 12, 2, 1)
  assert handles[0].wait()[0] is query
  assert fake.events[-1] == ("wait", 0)

  out = torch.randn_like(query)
  comm.send_o(0, out)
  assert comm._out_sends[0].data_ptr() == out.data_ptr()
  handles[1].wait()
  comm.send_o(1, torch.randn_like(query))
  with pytest.raises(RuntimeError, match="state done"):
    comm.wait_o().cpu()
    comm.wait_o()
  assert len(fake.works) == 4
  assert all(work.wait_count == 1 for work in fake.works)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tensors are required")
def test_communicator_supports_b2_and_noncontiguous_output(monkeypatch):
  fake = _FakeDist(monkeypatch, world_size=4)
  comm = head_chunk._All2AllHeadChunkComm(_fake_config(), head_groups=2)
  handles = comm.send_qkv(*_make_qkv(batch=2, seq_local=7, num_heads=16))
  for chunk_id, handle in enumerate(handles):
    query, _, _ = handle.wait()
    assert query.shape == (2, 28, 2, 2)
    assert query.data_ptr() != handle._packed_recv.data_ptr()
    base = torch.randn(2, 2, 28, 2, device="cuda", dtype=torch.bfloat16)
    comm.send_o(chunk_id, base.permute(0, 2, 1, 3))
  result = comm.wait_o()
  assert result.shape == (2, 7, 16, 2)
  assert len(fake.works) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tensors are required")
def test_communicator_rejects_protocol_misuse(monkeypatch):
  _FakeDist(monkeypatch)
  comm = head_chunk._All2AllHeadChunkComm(_fake_config(), head_groups=2)
  with pytest.raises(RuntimeError, match="wait_o"):
    comm.wait_o()
  handles = comm.send_qkv(*_make_qkv())
  with pytest.raises(RuntimeError, match="send_qkv requires a new"):
    comm.send_qkv(*_make_qkv())
  out = torch.empty(1, 10, 2, 2, device="cuda", dtype=torch.bfloat16)
  with pytest.raises(RuntimeError, match="must be waited"):
    comm.send_o(0, out)
  handles[0].wait()
  with pytest.raises(RuntimeError, match="chunk_id=0"):
    comm.send_o(1, out)
  comm.send_o(0, out)
  with pytest.raises(RuntimeError, match="requires 2 output chunks"):
    comm.wait_o()
  handles[1].wait()
  comm.send_o(1, out)
  with pytest.raises(RuntimeError, match="already posted"):
    comm.send_o(2, out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tensors are required")
def test_communicator_rejects_invalid_qkv_and_output(monkeypatch):
  _FakeDist(monkeypatch)
  comm = head_chunk._All2AllHeadChunkComm(_fake_config(), head_groups=2)
  query, key, value = _make_qkv()
  with pytest.raises(ValueError, match="identical Q/K/V shapes"):
    comm.send_qkv(query, key[:, :, :2], value)

  comm = head_chunk._All2AllHeadChunkComm(_fake_config(), head_groups=2)
  handles = comm.send_qkv(query, key, value)
  handles[0].wait()
  with pytest.raises(ValueError, match="expects output shape"):
    comm.send_o(0, torch.empty(1, 10, 2, device="cuda", dtype=torch.bfloat16))
