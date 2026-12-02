"""CPU coverage for the local TP weight slicing helpers."""

from types import SimpleNamespace

import pytest
import torch
from torch.distributed.tensor import Shard

from cache_dit.distributed import linear_sharding


def _mesh(size: int, rank: int):
  return SimpleNamespace(size=lambda: size, get_local_rank=lambda: rank)


@pytest.mark.parametrize("size", [1, 2, 3, 5, 6, 7, 9])
@pytest.mark.parametrize("chunks", [1, 2, 3, 4, 8])
def test_local_shard_matches_dtensor_chunking(size: int, chunks: int):
  """Uneven and trailing-empty shards must match DTensor's own chunk sizes."""
  tensor = torch.arange(size * 2).reshape(size, 2)
  expected, _ = Shard(0)._split_tensor_helper(
    tensor,
    chunks,
    with_padding=False,
    contiguous=False,
    dim=0,
  )
  for rank in range(chunks):
    actual = linear_sharding.local_shard(tensor, _mesh(chunks, rank), 0)
    assert actual.shape == expected[rank].shape
    torch.testing.assert_close(actual, expected[rank], rtol=0, atol=0)
