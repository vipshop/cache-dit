"""Multi-rank parity test for the Kandinsky S2V CP and TP plumbing (tiny model, no weights).

Context parallelism shards the packed visual sequence `[memory | ref | noisy]` and gathers it back on
the last block's output. The frame-aligned speech attention has to rebuild whole latent frames
from a shard that may start or end inside a frame and inside the clean prefix: with the shapes below
the 2-rank split puts 148 clean and 54 noisy tokens on rank 0 and starts rank 1 inside the first
latent frame (64 tokens per frame). Every visual block carries the speech attention.

`cp` and `tp` disable caching (the warmup covers the whole run) to isolate the parallel paths.
`cp_cached` runs two steps with a threshold that accepts the second one, so the cached path (Fn
residual replay through the block-0 split, Bn tail, gather on the last block) runs under CP and is
compared against the same cached run on one rank.

Usage:
  CUDA_VISIBLE_DEVICES=6,7 python -m pytest tests/parallelism/test_kandinsky_s2v_cp_tp_tiny.py -q
"""

import os
import sys

import pytest
import torch
import torch.multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))

# fp32 keeps the model's fp32 norms and modulations consistent without a checkpoint load; what is
# left is reduction-order noise of the all-to-all / all-reduce.
_REL_TOL = 1e-4
_PORT = 29583


def _to_device(value, device):
  if torch.is_tensor(value):
    return value.to(device)
  if isinstance(value, (list, tuple)):
    return type(value)(_to_device(item, device) for item in value)
  return value


def _run_rank(rank: int, world: int, mode: str) -> None:
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(_PORT)
  torch.cuda.set_device(rank)
  torch.distributed.init_process_group("nccl", rank=rank, world_size=world)
  device = f"cuda:{rank}"

  try:
    import cache_dit
    from cache_dit import DBCacheConfig
    from cache_dit.caching.block_adapters import BlockAdapterRegister
    from cache_dit.distributed.config import ParallelismConfig
    from test_kandinsky_s2v_adapter import _inputs, _tiny_transformer

    inputs = {key: _to_device(value, device) for key, value in _inputs().items()}
    cached = mode == "cp_cached"

    def cache_config():
      return DBCacheConfig(
        Fn_compute_blocks=1,
        # The CP gather lives on the last block's output: keep a tail block in every path.
        Bn_compute_blocks=1,
        max_warmup_steps=1 if cached else 100,
        max_cached_steps=-1 if cached else 0,
        num_inference_steps=8,
        enable_separate_cfg=False,
        residual_diff_threshold=100.0 if cached else 0.0,
      )

    def make_model():
      model = _tiny_transformer(num_visual_blocks=3).to(device)
      calls = []
      if cached:
        model.visual_transformer_blocks[1].register_forward_pre_hook(lambda *_: calls.append(True))
      return model, calls

    def run(model, calls):
      # Two steps of one chunk when caching: the second one is served from the cache.
      timesteps = (500.0, 400.0) if cached else (500.0, )
      with torch.no_grad():
        for timestep in timesteps:
          inputs["timestep"] = torch.tensor([timestep], device=device)
          out = model(**inputs, return_dict=False)[0]
          if cached:
            assert len(calls) == 1, "the middle block must run only on the first step"
      if cached:
        assert 1 in model._context_manager.get_context().get_cached_steps(), "step 1 not cached"
      return out.float().cpu()

    reference = None
    if rank == 0:
      reference_model, reference_calls = make_model()
      if cached:
        cache_dit.enable_cache(BlockAdapterRegister.get_adapter(reference_model),
                               cache_config=cache_config())
      reference = run(reference_model, reference_calls)
    torch.distributed.barrier()

    transformer, calls = make_model()
    if mode == "tp":
      parallelism_config = ParallelismConfig(tp_size=world)
    else:
      parallelism_config = ParallelismConfig(ulysses_size=world)
    cache_dit.enable_cache(
      BlockAdapterRegister.get_adapter(transformer),
      cache_config=cache_config(),
      parallelism_config=parallelism_config,
    )
    assert getattr(transformer, "_is_parallelized", False), f"{mode} left the transformer unsharded"

    out = run(transformer, calls)

    if rank == 0:
      relative = (out - reference).abs().mean() / reference.abs().mean().clamp_min(1e-6)
      print(f"[kandinsky-s2v-{mode}] rel={relative.item():.6f} shape={tuple(out.shape)}")
      assert out.shape == reference.shape, f"{mode} shape changed: {out.shape}"
      assert relative.item() < _REL_TOL, f"{mode} diverged (rel={relative.item():.6f})"
  finally:
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("mode", ["cp", "tp", "cp_cached"])
def test_kandinsky_s2v_parallel_matches_single_rank(mode):
  if not hasattr(pytest.importorskip("diffusers"), "KandinskyS2VTransformer3DModel"):
    pytest.skip("Kandinsky S2V requires a newer diffusers")
  mp.spawn(_run_rank, args=(2, mode), nprocs=2, join=True)
