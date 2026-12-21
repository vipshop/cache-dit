"""CPU/Gloo functional parity for the default FLUX.1-dev parallel paths.

Builds a tiny random-weight ``FluxTransformer2DModel`` (the FLUX.1-dev transformer definition) and
runs one forward for each default path: TP2, Ulysses2 and hybrid TP2+Ulysses2. Every rank compares
its output with the same tiny model's single-rank baseline, and each mode asserts the default
backend / DTensor / context-parallel contracts so a deleted or silently rerouted default path fails.
"""

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers import FluxTransformer2DModel
from torch.distributed.tensor import DTensor

from cache_dit import ParallelismConfig, enable_cache
from cache_dit.distributed.backend import ParallelismBackend

_HEADS = 4
_HEAD_DIM = 8
_IN_CHANNELS = 4
_JOINT_ATTENTION_DIM = 8
_POOLED_PROJECTION_DIM = 8
_SEQ = 8
_TEXT = 8
_TP_SIZE = 2
_ULYSSES_SIZE = 2
_RTOL = 1e-4
_ATOL = 1e-4
_TIMEOUT = timedelta(seconds=90)

# mode -> (world_size, ParallelismConfig kwargs, expected default backend)
_MODES = {
  "tp": (2, {
    "tp_size": _TP_SIZE
  }, ParallelismBackend.NATIVE_PYTORCH),
  "ulysses": (2, {
    "ulysses_size": _ULYSSES_SIZE
  }, ParallelismBackend.CACHE_DIT),
  "tp_ulysses": (4, {
    "tp_size": _TP_SIZE,
    "ulysses_size": _ULYSSES_SIZE,
  }, ParallelismBackend.NATIVE_HYBRID),
}


def _build_tiny_flux() -> FluxTransformer2DModel:
  torch.manual_seed(0)
  return FluxTransformer2DModel(
    patch_size=1,
    in_channels=_IN_CHANNELS,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=_HEAD_DIM,
    num_attention_heads=_HEADS,
    joint_attention_dim=_JOINT_ATTENTION_DIM,
    pooled_projection_dim=_POOLED_PROJECTION_DIM,
    axes_dims_rope=[2, 2, 4],
  ).eval()


def _inputs() -> dict:
  generator = torch.Generator().manual_seed(3)
  return {
    "hidden_states": torch.randn(1, _SEQ, _IN_CHANNELS, generator=generator),
    "encoder_hidden_states": torch.randn(1, _TEXT, _JOINT_ATTENTION_DIM, generator=generator),
    "pooled_projections": torch.randn(1, _POOLED_PROJECTION_DIM, generator=generator),
    "timestep": torch.tensor([1.0]),
    "img_ids": torch.zeros(_SEQ, 3),
    "txt_ids": torch.zeros(_TEXT, 3),
    "return_dict": False,
  }


def _assert_dtensor_sharded(name: str, module: torch.nn.Module, tp_size: int,
                            rowwise: bool) -> None:
  weight = module.weight
  assert isinstance(weight, DTensor), f"{name}.weight must stay a DTensor on the default TP path"
  local = weight.to_local()
  if rowwise:
    assert local.shape[1] * tp_size == weight.shape[1], (name, local.shape, weight.shape)
  else:
    assert local.shape[0] * tp_size == weight.shape[0], (name, local.shape, weight.shape)


def _assert_default_path_contract(transformer: FluxTransformer2DModel, mode: str,
                                  expected_backend: ParallelismBackend) -> None:
  assert getattr(transformer, "_is_parallelized", False) is True
  assert transformer._parallelism_config.backend is expected_backend

  block = transformer.transformer_blocks[0]
  single_block = transformer.single_transformer_blocks[0]
  expected_heads = _HEADS // _TP_SIZE if mode in ("tp", "tp_ulysses") else _HEADS

  if mode in ("tp", "tp_ulysses"):
    for name, module, rowwise in (
      ("attn.to_q", block.attn.to_q, False),
      ("attn.to_out.0", block.attn.to_out[0], True),
      ("ff.net.0.proj", block.ff.net[0].proj, False),
      ("ff.net.2", block.ff.net[2], True),
      ("proj_mlp", single_block.proj_mlp, False),
      ("proj_out", single_block.proj_out, True),
    ):
      _assert_dtensor_sharded(name, module, _TP_SIZE, rowwise)
  else:
    assert not isinstance(block.attn.to_q.weight, DTensor)
    assert not isinstance(single_block.proj_mlp.weight, DTensor)

  if mode == "tp":
    assert getattr(transformer, "_cp_config", None) is None
  else:
    cp_config = getattr(transformer, "_cp_config", None)
    assert cp_config is not None, "context-parallel config was not installed"
    assert cp_config.ring_degree == 1
    assert cp_config.ulysses_degree == _ULYSSES_SIZE
    assert cp_config.convert_to_fp32 is True
    assert cp_config.rotate_method == "p2p"
    assert cp_config.ulysses_anything is False
    assert cp_config.ulysses_async is False
    assert cp_config.ulysses_head_chunk is False
    assert cp_config.ulysses_head_chunk_groups == 0

  assert block.attn.heads == expected_heads
  assert single_block.attn.heads == expected_heads


def _run_rank(rank: int, world_size: int, rendezvous: str, mode: str) -> None:
  torch.set_num_threads(1)
  dist.init_process_group(
    "gloo",
    init_method=f"file://{rendezvous}",
    rank=rank,
    world_size=world_size,
    timeout=_TIMEOUT,
  )
  try:
    _, kwargs, expected_backend = _MODES[mode]
    transformer = _build_tiny_flux()
    inputs = _inputs()
    with torch.no_grad():
      reference = transformer(**inputs)[0].clone()

    cpu = torch.device("cpu")
    with (
        patch.object(torch.accelerator, "current_accelerator", return_value=cpu),
        patch.object(torch._C, "_get_accelerator", return_value=cpu),
    ):
      enable_cache(transformer, parallelism_config=ParallelismConfig(**kwargs))
      _assert_default_path_contract(transformer, mode, expected_backend)
      with torch.no_grad():
        output = transformer(**inputs)[0]

    assert output.shape == reference.shape, (mode, output.shape, reference.shape)
    torch.testing.assert_close(output, reference, rtol=_RTOL, atol=_ATOL)
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="needs Gloo")
@pytest.mark.parametrize("mode", list(_MODES))
def test_flux1_default_parallel_paths_cpu(tmp_path: Path, mode: str) -> None:
  """Tiny FLUX.1-dev parity for the default TP2 / Ulysses2 / TP2+Ulysses2 paths on Gloo."""

  world_size = _MODES[mode][0]
  mp.spawn(
    _run_rank,
    args=(world_size, str(tmp_path / f"{mode}-rendezvous"), mode),
    nprocs=world_size,
    join=True,
  )
