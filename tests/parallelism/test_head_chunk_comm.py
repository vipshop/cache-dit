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
        head_begin = chunk_id * world_size * head_chunk_size + dst * head_chunk_size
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
    merged = out_recv.permute(2, 3, 0, 1, 4, 5).reshape(batch, seq_local, num_heads, head_dim)
    assert torch.equal(merged, local[target])


@pytest.mark.parametrize("world_size,groups,num_heads", [(2, 1, 16), (2, 2, 24), (4, 3, 24),
                                                         (4, 4, 32)])
def test_head_blocks_tile_every_global_head_exactly_once(world_size, groups, num_heads):
  head_chunk_size = num_heads // (world_size * groups)
  owned = {}
  for chunk_id in range(groups):
    for rank in range(world_size):
      head_begin = chunk_id * world_size * head_chunk_size + rank * head_chunk_size
      for head in range(head_begin, head_begin + head_chunk_size):
        assert head not in owned, f"head {head} assigned twice"
        owned[head] = (chunk_id, rank)
  assert sorted(owned) == list(range(num_heads))


@pytest.mark.parametrize("batch,sizes,num_heads", [(1, [5, 8], 2), (2, [5, 8], 2),
                                                   (1, [5, 8, 5, 9], 3), (2, [5, 8, 5, 9], 2)])
def test_ragged_planes_match_independent_reference(batch, sizes, num_heads):
  head_dim = 2
  total = sum(sizes)
  flat = torch.arange(batch * total * 3 * num_heads * head_dim)
  planes = head_chunk._ragged_planes_to_nhd(flat, sizes, batch, num_heads, head_dim)
  assert len(planes) == 3

  expected = [torch.empty(batch, total, num_heads, head_dim, dtype=flat.dtype) for _ in range(3)]
  index = 0
  base = 0
  for size in sizes:
    for b in range(batch):
      for step in range(size):
        for plane in range(3):
          for head in range(num_heads):
            for dim in range(head_dim):
              expected[plane][b, base + step, head, dim] = index
              index += 1
    base += size
  for plane in range(3):
    assert torch.equal(planes[plane], expected[plane])


@pytest.mark.parametrize("batch,sizes,num_heads", [(1, [5, 8], 2), (2, [5, 8], 2),
                                                   (1, [5, 8, 5, 9], 3)])
def test_ragged_output_to_send_flat_slices_in_destination_order(batch, sizes, num_heads):
  head_dim = 2
  total = sum(sizes)
  out = torch.arange(batch * total * num_heads * head_dim).reshape(batch, total, num_heads,
                                                                   head_dim)
  send = head_chunk._ragged_output_to_send_flat(out, sizes)
  assert send.numel() == out.numel()

  offset = 0
  element = 0
  for size in sizes:
    count = batch * size * num_heads * head_dim
    block = send[element:element + count].reshape(batch, size, num_heads, head_dim)
    assert torch.equal(block, out[:, offset:offset + size])
    element += count
    offset += size


class _FakeWork:

  def __init__(self, events, label, recv, send):
    self._events = events
    self._label = label
    self._recv = recv
    self._send = send
    self.wait_count = 0

  def wait(self):
    self.wait_count += 1
    self._events.append(("wait", self._label))
    if self._recv.numel() == self._send.numel():
      self._recv.copy_(self._send)
    else:
      # One process cannot emulate rank-varying splits; keep the shape contract and the values of
      # the first source so the caller still observes a well-formed payload.
      repeats = (self._recv.numel() + self._send.numel() - 1) // self._send.numel()
      self._recv.copy_(self._send.repeat(repeats)[:self._recv.numel()])
    return self._recv


class _FakeDist:
  """Single-process collective fake that records protocol order."""

  def __init__(self, monkeypatch, world_size=2):
    self.world_size = world_size
    self.events = []
    self.works = []
    self.split_pairs = []
    monkeypatch.setattr(
      head_chunk, "dist",
      SimpleNamespace(get_world_size=lambda group: world_size, get_rank=lambda group: 0))
    monkeypatch.setattr(head_chunk, "_a2a_async", self.all_to_all_single)
    # The real helper only unwraps `fc.AsyncCollectiveTensor`; the fake returns its own handle.
    monkeypatch.setattr(head_chunk, "_wait_a2a", lambda tensor: tensor.wait()
                        if isinstance(tensor, _FakeWork) else tensor)

  def all_to_all_single(self, send, output_split_sizes=None, input_split_sizes=None, group=None):
    assert send.is_contiguous()
    if output_split_sizes is None:
      assert input_split_sizes is None
      recv = torch.empty_like(send)
    else:
      assert sum(input_split_sizes) == send.numel()
      recv = torch.empty(sum(output_split_sizes), dtype=send.dtype, device=send.device)
      self.split_pairs.append((tuple(input_split_sizes), tuple(output_split_sizes)))
    label = len(self.works)
    self.events.append(("post", label))
    work = _FakeWork(self.events, label, recv, send)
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
  assert query.data_ptr() == fake.works[0]._recv.data_ptr()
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
    assert query.data_ptr() != fake.works[chunk_id]._recv.data_ptr()
    base = torch.randn(2, 2, 28, 2, device="cuda", dtype=torch.bfloat16)
    comm.send_o(chunk_id, base.permute(0, 2, 1, 3))
  result = comm.wait_o()
  assert result.shape == (2, 7, 16, 2)
  assert len(fake.works) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tensors are required")
def test_communicator_supports_uneven_local_sequences(monkeypatch):
  fake = _FakeDist(monkeypatch)
  monkeypatch.setattr(head_chunk, "_gather_size", lambda size, group: [size, size + 3])
  config = _fake_config()
  config.ulysses_anything = True
  comm = head_chunk._All2AllHeadChunkComm(config, head_groups=2)
  handles = comm.send_qkv(*_make_qkv(batch=1, seq_local=5, num_heads=8))
  assert len(fake.split_pairs) == 2
  for input_split, output_split in fake.split_pairs:
    assert input_split == (1 * 5 * 3 * 2 * 2, ) * 2
    assert output_split == (1 * 5 * 3 * 2 * 2, 1 * 8 * 3 * 2 * 2)

  query, key, value = handles[0].wait()
  assert query.shape == key.shape == value.shape == (1, 13, 2, 2)

  comm.send_o(0, torch.randn(1, 13, 2, 2, device="cuda", dtype=torch.bfloat16))
  handles[1].wait()
  comm.send_o(1, torch.randn(1, 13, 2, 2, device="cuda", dtype=torch.bfloat16))
  result = comm.wait_o()
  assert result.shape == (1, 5, 8, 2)
  o_input, o_output = fake.split_pairs[2]
  assert o_input == (1 * 5 * 2 * 2, 1 * 8 * 2 * 2)
  assert o_output == (1 * 5 * 2 * 2, ) * 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tensors are required")
def test_quantized_path_slices_contiguous_global_head_blocks(monkeypatch):
  _FakeDist(monkeypatch)
  recorded = []

  def fake_qkv(query, key, value, group, **kwargs):
    recorded.append(
      ("qkv", query.shape[2], kwargs["bits"], kwargs["group_size"], kwargs["quantize_k"]))
    world_size, heads = 2, query.shape[2]
    local_heads = heads // world_size

    def wait():
      return tuple(
        torch.empty((query.shape[0], query.shape[1] * world_size, local_heads, query.shape[3]),
                    dtype=query.dtype,
                    device=query.device) for _ in range(3))

    return wait

  def fake_o(x, group, **kwargs):
    recorded.append(("o", kwargs["NUM_QO_HEAD"], kwargs["Q_S_LOCAL"], kwargs["bits"]))

    def wait():
      return torch.empty((x.shape[0], kwargs["Q_S_LOCAL"], kwargs["NUM_QO_HEAD"], x.shape[3]),
                         dtype=x.dtype,
                         device=x.device)

    return wait

  monkeypatch.setattr(head_chunk, "_all_to_all_fused_qkv_fN_async", fake_qkv)
  monkeypatch.setattr(head_chunk, "_all_to_all_single_o_fN_async", fake_o)
  config = _fake_config()
  config.quant_communicate_kwargs = {"bits": 8, "quant_type": "per_group_16", "quantize_k": True}
  comm = head_chunk._All2AllHeadChunkComm(config, head_groups=2)
  handles = comm.send_qkv(*_make_qkv(num_heads=8))
  assert recorded[:2] == [("qkv", 4, 8, 16, True)] * 2

  out = handles[0].wait()[0]
  comm.send_o(0, out)
  handles[1].wait()
  comm.send_o(1, torch.randn_like(out))
  result = comm.wait_o()
  assert result.shape == (1, 5, 8, 2)
  assert recorded[2:] == [("o", 4, 5, 8), ("o", 4, 5, 8)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tensors are required")
def test_quantized_path_rejects_fp16_qkv(monkeypatch):
  _FakeDist(monkeypatch)
  config = _fake_config()
  config.quant_communicate_kwargs = {"bits": 8, "quant_type": "per_group_16", "quantize_k": True}
  comm = head_chunk._All2AllHeadChunkComm(config, head_groups=2)
  query = torch.randn(1, 5, 8, 2, device="cuda", dtype=torch.float16)
  with pytest.raises(ValueError, match="requires bf16 Q/K/V"):
    comm.send_qkv(query, torch.randn_like(query), torch.randn_like(query))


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
