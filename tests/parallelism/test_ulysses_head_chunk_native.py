"""PyTorch SDPA coverage for the generic Ulysses head-chunk pipeline."""

import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cache_dit.attention.backends import native as native_backend
from cache_dit.distributed.communicate import head_chunk
from cache_dit.distributed.context_parallel.config import _ContextParallelConfig
from cache_dit.distributed.context_parallel.ulysses import _resolve_head_chunk_groups


def _free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return sock.getsockname()[1]


def test_native_head_chunk_uses_cudnn_only_inside_three_or_four_head_chunks(monkeypatch):
  selected = []
  original_sdpa_kernel = torch.nn.attention.sdpa_kernel

  def recording_sdpa_kernel(backends, set_priority=False):
    selected.append((backends, set_priority))
    return original_sdpa_kernel(backends, set_priority=set_priority)

  monkeypatch.setattr(torch.nn.attention, "sdpa_kernel", recording_sdpa_kernel)
  monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention",
                      lambda **kwargs: kwargs["query"])
  config = SimpleNamespace(ulysses_head_chunk=True)
  ctx = SimpleNamespace(_ulysses_head_chunk_active=True)
  for local_heads in (2, 3, 4, 6):
    query = torch.empty(1, 8, local_heads, 64)
    actual = native_backend._native_attention_forward_op(ctx,
                                                         query,
                                                         query,
                                                         query,
                                                         _save_ctx=False,
                                                         _cp_config=config)
    assert actual.shape == query.shape
  expected_backends = [
    torch.nn.attention.SDPBackend.CUDNN_ATTENTION,
    torch.nn.attention.SDPBackend.FLASH_ATTENTION,
    torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
    torch.nn.attention.SDPBackend.MATH,
  ]
  assert selected == [(expected_backends, True)] * 2

  selected.clear()
  query = torch.empty(1, 8, 4, 64)
  forward_op = native_backend._native_attention_forward_op
  standard = SimpleNamespace(_ulysses_head_chunk_active=False)
  forward_op(standard, query, query, query, _save_ctx=False, _cp_config=config)
  forward_op(None, query, query, query, _save_ctx=False)
  assert not selected


def _worker(rank: int, world_size: int, port: int) -> None:
  torch.cuda.set_device(rank)
  dist.init_process_group("nccl",
                          init_method=f"tcp://127.0.0.1:{port}",
                          rank=rank,
                          world_size=world_size)
  original_sdpa = torch.nn.functional.scaled_dot_product_attention
  original_output_convert = head_chunk._attention_output_to_send_major
  sdpa_calls = []
  output_contiguity = []

  def recording_sdpa(*args, **kwargs):
    query = kwargs["query"]
    sdpa_calls.append(tuple(query.shape))
    return original_sdpa(*args, **kwargs)

  def recording_output_convert(out, world, seq_local):
    output_contiguity.append(out.is_contiguous())
    return original_output_convert(out, world, seq_local)

  torch.nn.functional.scaled_dot_product_attention = recording_sdpa
  head_chunk._attention_output_to_send_major = recording_output_convert
  try:
    mesh = dist.device_mesh.init_device_mesh("cuda", (1, world_size),
                                             mesh_dim_names=("ring", "ulysses"))
    standard = _ContextParallelConfig(ulysses_degree=world_size)
    standard.setup(rank, world_size, torch.device("cuda", rank), mesh)
    cases = [(dtype, batch, head_dim, 256) for dtype in (torch.bfloat16, torch.float16)
             for batch in (1, 2) for head_dim in (64, 128)]
    cases += [(torch.bfloat16, 1, 64, 200), (torch.bfloat16, 2, 128, 300)]
    for case_id, (dtype, batch, head_dim, seq_local) in enumerate(cases):
      torch.manual_seed(500 + case_id + rank)
      query = torch.randn((batch, seq_local, 16, head_dim), device="cuda", dtype=dtype)
      key, value = torch.randn_like(query), torch.randn_like(query)
      expected = native_backend._native_attention(query, key, value, _cp_config=standard)
      expected_repeat = native_backend._native_attention(query, key, value, _cp_config=standard)
      assert torch.equal(expected,
                         expected_repeat), "native standard A/A floor must be deterministic"
      for head_groups in (2, 4):
        config = _ContextParallelConfig(ulysses_degree=world_size,
                                        ulysses_head_chunk=True,
                                        ulysses_head_chunk_groups=head_groups)
        config.setup(rank, world_size, torch.device("cuda", rank), mesh)
        sdpa_calls.clear()
        output_contiguity.clear()
        actual = native_backend._native_attention(query, key, value, _cp_config=config)
        resolved_head_groups = _resolve_head_chunk_groups(
          head_groups,
          num_local_heads=16 // world_size,
          seq_local=seq_local,
          world_size=world_size,
          device=query.device,
          batch=batch,
          forward_op_name="_native_attention_forward_op",
        )
        assert len(sdpa_calls) == resolved_head_groups
        expected_shape = (batch, 16 // (world_size * resolved_head_groups), world_size * seq_local,
                          head_dim)
        assert all(shape == expected_shape for shape in sdpa_calls)
        assert len(output_contiguity) == resolved_head_groups
        max_abs = (actual.float() - expected.float()).abs().max().item()
        assert torch.allclose(actual, expected, rtol=0.02, atol=0.002), (
          f"native dtype={dtype} B={batch} S={seq_local} D={head_dim} G={head_groups} "
          f"max_abs={max_abs}")
      # A single head group is standard Ulysses, so it must not enter the chunked protocol.
      single = _ContextParallelConfig(ulysses_degree=world_size,
                                      ulysses_head_chunk=True,
                                      ulysses_head_chunk_groups=1)
      single.setup(rank, world_size, torch.device("cuda", rank), mesh)
      sdpa_calls.clear()
      output_contiguity.clear()
      delegated = native_backend._native_attention(query, key, value, _cp_config=single)
      assert len(sdpa_calls) == 1 and not output_contiguity
      assert torch.equal(delegated, expected)
  finally:
    torch.nn.functional.scaled_dot_product_attention = original_sdpa
    head_chunk._attention_output_to_send_major = original_output_convert
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="two CUDA devices are required")
def test_native_sdpa_regular_backend_with_head_chunks_cp2():
  mp.spawn(_worker, args=(2, _free_port()), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4,
                    reason="four CUDA devices are required")
def test_native_sdpa_regular_backend_with_head_chunks_cp4():
  mp.spawn(_worker, args=(4, _free_port()), nprocs=4, join=True)
