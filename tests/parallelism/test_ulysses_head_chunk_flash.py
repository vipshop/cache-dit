"""Real FlashAttention-2 coverage for the generic Ulysses head-chunk pipeline."""

import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cache_dit.attention.backends import flash as flash_backend
from cache_dit.distributed.context_parallel.config import _ContextParallelConfig
from cache_dit.distributed.context_parallel.ulysses import _resolve_head_chunk_groups


def _free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return sock.getsockname()[1]


def _worker(rank: int, world_size: int, port: int) -> None:
  torch.cuda.set_device(rank)
  dist.init_process_group("nccl",
                          init_method=f"tcp://127.0.0.1:{port}",
                          rank=rank,
                          world_size=world_size)
  original_vendor_forward = flash_backend._wrapped_flash_attn_forward
  vendor_calls = []

  def recording_vendor_forward(*args, **kwargs):
    query = args[0]
    vendor_calls.append((tuple(query.shape), query.stride(), query.is_contiguous()))
    return original_vendor_forward(*args, **kwargs)

  flash_backend._wrapped_flash_attn_forward = recording_vendor_forward
  try:
    mesh = dist.device_mesh.init_device_mesh("cuda", (1, world_size),
                                             mesh_dim_names=("ring", "ulysses"))
    standard = _ContextParallelConfig(ulysses_degree=world_size)
    standard.setup(rank, world_size, torch.device("cuda", rank), mesh)
    cases = [(dtype, batch, head_dim, 256) for dtype in (torch.bfloat16, torch.float16)
             for batch in (1, 2) for head_dim in (64, 128)]
    cases += [(torch.bfloat16, 1, 64, 200), (torch.bfloat16, 2, 128, 300)]
    for case_id, (dtype, batch, head_dim, seq_local) in enumerate(cases):
      torch.manual_seed(400 + case_id + rank)
      query = torch.randn((batch, seq_local, 16, head_dim), device="cuda", dtype=dtype)
      key, value = torch.randn_like(query), torch.randn_like(query)
      expected = flash_backend._flash_attention(query, key, value, _cp_config=standard)
      expected_repeat = flash_backend._flash_attention(query, key, value, _cp_config=standard)
      assert torch.equal(expected, expected_repeat), "FA2 standard A/A floor must be deterministic"
      for head_groups in (2, 4):
        config = _ContextParallelConfig(ulysses_degree=world_size,
                                        ulysses_head_chunk=True,
                                        ulysses_head_chunk_groups=head_groups)
        config.setup(rank, world_size, torch.device("cuda", rank), mesh)
        vendor_calls.clear()
        actual = flash_backend._flash_attention(query, key, value, _cp_config=config)
        resolved_head_groups = _resolve_head_chunk_groups(
          head_groups,
          num_local_heads=16 // world_size,
          seq_local=seq_local,
          world_size=world_size,
          device=query.device,
          batch=batch,
          forward_op_name="_flash_attention_forward_op",
        )
        assert len(vendor_calls) == resolved_head_groups
        expected_shape = (batch, world_size * seq_local, 16 // (world_size * resolved_head_groups),
                          head_dim)
        assert all(call[0] == expected_shape for call in vendor_calls)
        if batch == 1:
          assert all(not call[2] for call in vendor_calls), "B1 FA2 must consume strided NHD views"
        max_abs = (actual.float() - expected.float()).abs().max().item()
        assert torch.allclose(
          actual, expected, rtol=0.02,
          atol=0.002), (f"FA2 dtype={dtype} B={batch} S={seq_local} D={head_dim} G={head_groups} "
                        f"max_abs={max_abs}")
      single = _ContextParallelConfig(ulysses_degree=world_size,
                                      ulysses_head_chunk=True,
                                      ulysses_head_chunk_groups=1)
      single.setup(rank, world_size, torch.device("cuda", rank), mesh)
      vendor_calls.clear()
      delegated = flash_backend._flash_attention(query, key, value, _cp_config=single)
      assert len(vendor_calls) == 1 and all(call[2] for call in vendor_calls), (
        "G1 must delegate to standard Ulysses and consume contiguous NHD views")
      assert torch.equal(delegated, expected)
  finally:
    flash_backend._wrapped_flash_attn_forward = original_vendor_forward
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="two CUDA devices are required")
def test_flash_attention_regular_backend_with_head_chunks_cp2():
  if flash_backend._flash_attention is None:
    pytest.skip("flash-attn is not installed")
  mp.spawn(_worker, args=(2, _free_port()), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4,
                    reason="four CUDA devices are required")
def test_flash_attention_regular_backend_with_head_chunks_cp4():
  if flash_backend._flash_attention is None:
    pytest.skip("flash-attn is not installed")
  mp.spawn(_worker, args=(4, _free_port()), nprocs=4, join=True)
