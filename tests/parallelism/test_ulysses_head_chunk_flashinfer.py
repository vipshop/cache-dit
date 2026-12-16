"""Real FlashInfer FA2 coverage for standard and head-chunk Ulysses."""

import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cache_dit.attention.backends import flashinfer as flashinfer_backend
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
  original_loader = flashinfer_backend._load_flashinfer
  original_flashinfer = original_loader()
  vendor_calls = []

  def recording_prefill(query, key, value, **kwargs):
    vendor_calls.append((tuple(query.shape), query.is_contiguous(), kwargs))
    return original_flashinfer.single_prefill_with_kv_cache(query, key, value, **kwargs)

  flashinfer_backend._load_flashinfer = lambda: SimpleNamespace(single_prefill_with_kv_cache=
                                                                recording_prefill)
  try:
    mesh = dist.device_mesh.init_device_mesh("cuda", (1, world_size),
                                             mesh_dim_names=("ring", "ulysses"))
    standard = _ContextParallelConfig(ulysses_degree=world_size)
    standard.setup(rank, world_size, torch.device("cuda", rank), mesh)
    cases = [(dtype, head_dim, 256) for dtype in (torch.bfloat16, torch.float16)
             for head_dim in (64, 128)]
    cases += [(torch.bfloat16, 64, 200), (torch.float16, 128, 300)]
    for case_id, (dtype, head_dim, seq_local) in enumerate(cases):
      torch.manual_seed(600 + case_id + rank)
      query = torch.randn((1, seq_local, 16, head_dim), device="cuda", dtype=dtype)
      key, value = torch.randn_like(query), torch.randn_like(query)
      expected = flashinfer_backend._flashinfer_attention(query, key, value, _cp_config=standard)
      expected_repeat = flashinfer_backend._flashinfer_attention(query,
                                                                 key,
                                                                 value,
                                                                 _cp_config=standard)
      assert torch.equal(expected, expected_repeat), "FlashInfer standard A/A floor must be stable"
      for head_groups in (2, 4):
        config = _ContextParallelConfig(ulysses_degree=world_size,
                                        ulysses_head_chunk=True,
                                        ulysses_head_chunk_groups=head_groups)
        config.setup(rank, world_size, torch.device("cuda", rank), mesh)
        vendor_calls.clear()
        actual = flashinfer_backend._flashinfer_attention(query, key, value, _cp_config=config)
        resolved_head_groups = _resolve_head_chunk_groups(
          head_groups,
          num_local_heads=16 // world_size,
          seq_local=seq_local,
          world_size=world_size,
          device=query.device,
          batch=1,
          forward_op_name="_flashinfer_attention_forward_op",
        )
        assert len(vendor_calls) == resolved_head_groups
        expected_shape = (world_size * seq_local, 16 // (world_size * resolved_head_groups),
                          head_dim)
        assert all(call[0] == expected_shape for call in vendor_calls)
        assert all(not call[1] for call in vendor_calls), "B1 FlashInfer must receive strided NHD"
        assert all(call[2]["backend"] == "fa2" for call in vendor_calls)
        max_abs = (actual.float() - expected.float()).abs().max().item()
        assert torch.allclose(
          actual, expected, rtol=0.02,
          atol=0.002), (f"FlashInfer dtype={dtype} S={seq_local} D={head_dim} G={head_groups} "
                        f"max_abs={max_abs}")
      single = _ContextParallelConfig(ulysses_degree=world_size,
                                      ulysses_head_chunk=True,
                                      ulysses_head_chunk_groups=1)
      single.setup(rank, world_size, torch.device("cuda", rank), mesh)
      vendor_calls.clear()
      delegated = flashinfer_backend._flashinfer_attention(query, key, value, _cp_config=single)
      assert len(vendor_calls) == 1 and all(call[2] for call in vendor_calls), (
        "G1 must delegate to standard Ulysses and consume contiguous NHD views")
      assert torch.equal(delegated, expected)
  finally:
    flashinfer_backend._load_flashinfer = original_loader
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="two CUDA devices are required")
def test_flashinfer_regular_backend_with_head_chunks_cp2():
  pytest.importorskip("flashinfer")
  mp.spawn(_worker, args=(2, _free_port()), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4,
                    reason="four CUDA devices are required")
def test_flashinfer_regular_backend_with_head_chunks_cp4():
  pytest.importorskip("flashinfer")
  mp.spawn(_worker, args=(4, _free_port()), nprocs=4, join=True)
