"""Two-rank Qwen-Image 2.1 head-chunk CP parity tests (tiny model, no weights).

Usage:
  CUDA_VISIBLE_DEVICES=4,5 python -m pytest tests/parallelism/test_qwenimage21_head_chunk_tiny.py -q
"""
import os

import pytest
import torch
import torch.multiprocessing as mp

_TEXT_LEN = 5
_GRID_H = _GRID_W = 4
_TARGET_H = _TARGET_W = 8
_CONDITION_TOKENS = _GRID_H * _GRID_W
_TARGET_TOKENS = _TARGET_H * _TARGET_W
_PORT = 29660
_REL_TOL = 2e-3


def _build(device, world):
  from diffusers import QwenImage21Transformer2DModel

  torch.manual_seed(0)
  return QwenImage21Transformer2DModel(
    in_channels=4,
    context_in_dim=16,
    num_layers=2,
    num_attention_heads=4 * world,
    attention_head_dim=8,
    axes_dims_rope=(2, 2, 4),
    mlp_ratio=2,
  ).to(device=device, dtype=torch.bfloat16).eval()


def _inputs(use_mask):
  generator = torch.Generator().manual_seed(3)
  image_tokens = 2 * _CONDITION_TOKENS + _TARGET_TOKENS
  img_mask = torch.zeros(1, _TEXT_LEN + image_tokens // 4, dtype=torch.bool)
  img_mask[:, _TEXT_LEN:] = True
  encoder_len = _TEXT_LEN + 2 * _CONDITION_TOKENS // 4
  encoder_mask = None
  if use_mask:
    encoder_mask = torch.ones(1, encoder_len, dtype=torch.bool)
    encoder_mask[:, _TEXT_LEN - 1] = False
  return dict(
    hidden_states=torch.randn(1, image_tokens, 4, generator=generator),
    encoder_hidden_states=torch.randn(1, encoder_len, 16, generator=generator),
    img_shapes=[[(1, _GRID_H, _GRID_W), (1, _GRID_H, _GRID_W), (1, _TARGET_H, _TARGET_W)]],
    img_mask=img_mask,
    encoder_hidden_states_mask=encoder_mask,
  )


def _run_steps(model, inputs, device, use_kv_cache):
  from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

  kv_cache = QwenImage21KVCache(len(model.transformer_blocks)) if use_kv_cache else None
  outputs = []
  with torch.no_grad():
    for step in range(3):
      mode = None
      if kv_cache is not None:
        mode = "extract" if step == 0 else "cached"
      model_inputs = {
        key: (value.to(device=device, dtype=torch.bfloat16) if torch.is_floating_point(value) else
              value.to(device)) if torch.is_tensor(value) else value
        for key, value in inputs.items()
      }
      outputs.append(
        model(
          **model_inputs,
          timestep=torch.tensor([1.0 - step / 3], device=device, dtype=torch.bfloat16),
          kv_cache=kv_cache,
          kv_cache_mode=mode,
          return_dict=False,
        )[0].float().cpu())
  return outputs, kv_cache


def _relative(actual, expected):
  return ((actual - expected).abs().mean() / expected.abs().mean().clamp_min(1e-6)).item()


def _run_rank(rank, world):
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(_PORT)
  torch.cuda.set_device(rank)
  torch.distributed.init_process_group("nccl", rank=rank, world_size=world)
  device = f"cuda:{rank}"
  try:
    import cache_dit
    from cache_dit.caching.block_adapters import BlockAdapterRegister
    from cache_dit.distributed.config import ParallelismConfig
    from cache_dit.distributed.transformers import qwen_image21 as qwen_module

    calls = {"head_chunk": 0}
    original_head_chunk = qwen_module._qwen21_head_chunk_attention

    def counted(*args, **kwargs):
      calls["head_chunk"] += 1
      return original_head_chunk(*args, **kwargs)

    qwen_module._qwen21_head_chunk_attention = counted

    for groups, use_kv_cache, use_mask in ((2, True, True), (2, True, False), (2, False, True),
                                           (2, False, False), (1, True, True)):
      transformer = _build(device, world)
      inputs = _inputs(use_mask)
      reference, reference_cache = _run_steps(transformer, inputs, device, use_kv_cache)
      torch.distributed.barrier()
      cache_dit.enable_cache(
        BlockAdapterRegister.get_adapter(transformer),
        parallelism_config=ParallelismConfig(
          ulysses_size=world,
          ulysses_head_chunk=True,
          ulysses_head_chunk_groups=groups,
        ),
      )
      calls["head_chunk"] = 0
      actual, actual_cache = _run_steps(transformer, inputs, device, use_kv_cache)
      expected_calls = len(transformer.transformer_blocks) * 3 if groups > 1 else 0
      assert calls["head_chunk"] == expected_calls, (
        f"rank={rank} G={groups} cache={use_kv_cache} mask={use_mask}: "
        f"head-chunk calls={calls['head_chunk']}, expected={expected_calls}")
      for step, (got, expected) in enumerate(zip(actual, reference)):
        assert got.shape == expected.shape, (got.shape, expected.shape)
        relative = _relative(got, expected)
        assert relative < _REL_TOL, (f"rank={rank} G={groups} cache={use_kv_cache} mask={use_mask} "
                                     f"step={step} rel={relative:.6f}")
        torch.testing.assert_close(got, expected, atol=1e-2, rtol=_REL_TOL)
      if use_kv_cache and groups > 1:
        local_heads = transformer.transformer_blocks[0].attn.heads // world
        head_chunk = local_heads // groups
        for layer in range(len(transformer.transformer_blocks)):
          got_k, got_v = actual_cache.get_layer(layer).get()
          expected_k, expected_v = reference_cache.get_layer(layer).get()
          slices = [
            slice(chunk * world * head_chunk + rank * head_chunk,
                  chunk * world * head_chunk + rank * head_chunk + head_chunk)
            for chunk in range(groups)
          ]
          expected_local_k = torch.cat([expected_k[:, :, item] for item in slices], dim=2)
          expected_local_v = torch.cat([expected_v[:, :, item] for item in slices], dim=2)
          assert got_k.shape == expected_local_k.shape, (got_k.shape, expected_local_k.shape)
          assert _relative(got_k.float().cpu(), expected_local_k.float().cpu()) < _REL_TOL
          assert _relative(got_v.float().cpu(), expected_local_v.float().cpu()) < _REL_TOL
      if rank == 0:
        print(f"qwen21-head-chunk G={groups} cache={use_kv_cache} mask={use_mask}: PASS")
  finally:
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_qwenimage21_head_chunk_cp2_matches_single_rank():
  mp.spawn(_run_rank, args=(2, ), nprocs=2, join=True)
