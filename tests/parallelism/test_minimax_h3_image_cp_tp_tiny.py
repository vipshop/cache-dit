"""Multi-rank parity test for the MiniMax-H3-Image CP / TP planners (tiny model, no weights).

MiniMax-H3-Image is MiniMax-H3 without its audio stream, and one structural difference decides the
plans: the checkpoint is distilled with **one output head per sampling step** (`pdd_proj_out`, a
`ModuleList` of six `Linear`), applied after the block stack. A plan that keeps the video model's
`proj_out` gather therefore gathers nothing and hands every rank a partial sequence, with no shape
error anywhere — the failure this test exists for.

The test pins, on a two-layer fp32 transformer compared against the unsharded output on rank 0:

* the block stack is really sharded into pure-local `TensorParallelLinear` layers, because a
  planner that silently skips sharding would also match bit for bit;
* the fused SwiGLU projection keeps its documented `(up_i, gate_i)` layout, since a missed
  interleave keeps every shape valid while each rank multiplies a gate half with itself;
* the CP plan gathers at the per-step head and returns the full image-row output.

Usage:
  CUDA_VISIBLE_DEVICES=0,1 python -m pytest tests/parallelism/test_minimax_h3_image_cp_tp_tiny.py -q
"""

import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

from cache_dit import DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.distributed.config import ParallelismConfig
from diffusers import MiniMaxH3ImageTransformer2DModel

_PORT = 29596
_HEADS = 4
_HEAD_DIM = 12
_HIDDEN = 16
_FFN = 32
_PATCH = (1, 2, 2)
_IN_CHANNELS = 4
_TEXT_DIM = 32
_TEXT_TOKENS = 5
_IMAGE_ROWS = 6
_REL_TOL = 1e-6


def _build(
  device,
  dtype=torch.float32,
  num_refiner_layers: int = 1,
  num_heads: int = _HEADS,
  head_dim: int = _HEAD_DIM,
  hidden_size: int = _HIDDEN,
  ffn_dim: int = _FFN,
) -> MiniMaxH3ImageTransformer2DModel:
  torch.manual_seed(0)
  transformer = MiniMaxH3ImageTransformer2DModel(
    num_attention_heads=num_heads,
    attention_head_dim=head_dim,
    hidden_size=hidden_size,
    num_layers=2,
    num_refiner_layers=num_refiner_layers,
    ffn_dim=ffn_dim,
    in_channels=_IN_CHANNELS,
    patch_size=_PATCH,
    text_dim=_TEXT_DIM,
    freq_dim=16,
    time_embed_hidden_dim=32,
    time_embed_dim=16,
    rope_freq_dim=2,
  )
  return transformer.to(device=device, dtype=dtype).eval()


def _inputs(
  device,
  dtype=torch.float32,
  image_rows: int = _IMAGE_ROWS,
  text_tokens: int = _TEXT_TOKENS,
) -> dict:
  """One packed sequence: `[text | image rows]`, with two distinct timesteps."""
  generator = torch.Generator().manual_seed(3)
  sequence_length = text_tokens + image_rows
  text_indices = torch.arange(0, text_tokens)
  image_indices = torch.arange(text_tokens, sequence_length)
  token_tags = torch.zeros(sequence_length, dtype=torch.long)
  token_tags[text_indices] = 1
  # The generated rows share one noise level; the text rows sit at a second one.
  timestep_indices = torch.zeros(sequence_length, dtype=torch.long)
  timestep_indices[text_indices] = 1
  position_ids = torch.stack(
    [
      torch.arange(sequence_length, dtype=torch.float32),
      torch.arange(sequence_length, dtype=torch.float32) * 0.5,
      torch.arange(sequence_length, dtype=torch.float32) * 0.25,
    ],
    dim=-1,
  )
  return {
    "hidden_states":
    torch.randn(1,
                image_rows,
                _IN_CHANNELS * _PATCH[0] * _PATCH[1] * _PATCH[2],
                generator=generator).to(device=device, dtype=dtype),
    "encoder_hidden_states":
    torch.randn(1, text_tokens, _TEXT_DIM, generator=generator).to(device=device, dtype=dtype),
    "timestep":
    torch.tensor([0.7, 0.3], device=device, dtype=dtype),
    "timestep_indices":
    timestep_indices.to(device),
    "token_tags":
    token_tags.to(device),
    "position_ids":
    position_ids.to(device=device, dtype=dtype),
    "image_indices":
    image_indices.to(device),
    "text_indices":
    text_indices.to(device),
    "pdd_step_index":
    0,
    "return_dict":
    False,
  }


def _relative(out, reference) -> float:
  return ((out - reference).abs().mean() / reference.abs().mean().clamp_min(1e-6)).item()


def _assert_sharded(transformer: MiniMaxH3ImageTransformer2DModel, tp_size: int) -> None:
  """Fail when the planner did not shard the block stack into pure-local TP layers."""
  from cache_dit.distributed.tp import RowParallelLinear, TensorParallelLinear

  block = transformer.transformer_blocks[0]
  assert not getattr(block.attn, "fused_projections", False)
  for name, module in (("attn.to_q", block.attn.to_q), ("attn.to_k", block.attn.to_k),
                       ("attn.to_v", block.attn.to_v), ("attn.to_out.0", block.attn.to_out[0]),
                       ("ff.net.0.proj", block.ff.net[0].proj), ("ff.net.2", block.ff.net[2]),
                       ("adaln_proj.linear", block.adaln_proj.linear)):
    assert isinstance(module, TensorParallelLinear), f"{name} is not a TensorParallelLinear"
    local = module.linear.weight
    assert type(local) is torch.nn.Parameter, name
    if isinstance(module, RowParallelLinear):
      assert local.shape[1] * tp_size == module.in_features, (name, local.shape, module.in_features)
    else:
      assert local.shape[0] * tp_size == module.out_features, (name, local.shape,
                                                               module.out_features)
  # Replicated on purpose: `forward` scatters the packed rows with global indices, and the residual
  # stream stays full-width, so `norm_out` and the per-step heads read a complete tensor.
  for name, module in (("proj_in", transformer.proj_in), ("context_embedder",
                                                          transformer.context_embedder),
                       ("pdd_proj_out.0", transformer.pdd_proj_out[0])):
    assert not isinstance(module, TensorParallelLinear), f"{name} must stay replicated"
    assert type(module.weight) is torch.nn.Parameter, f"{name} must stay replicated"


def _run_rank(rank: int, world: int, mode: str) -> None:
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(_PORT + {"tp": 0, "cp": 1, "cp_tp": 2}[mode])
  torch.cuda.set_device(rank)
  torch.distributed.init_process_group("nccl", rank=rank, world_size=world)
  device = f"cuda:{rank}"

  try:
    import cache_dit

    inputs = _inputs(device)
    transformer = _build(device)

    # Every sampling step runs its own output head, and the CP gather is registered on the whole
    # `pdd_proj_out` ModuleList: one head would still pass if the wildcard only hooked the first one.
    steps = list(range(transformer.config.num_pdd_heads))
    reference = None
    if rank == 0:
      with torch.no_grad():
        reference = [
          transformer(**{
            **inputs, "pdd_step_index": step
          })[0].float().cpu() for step in steps
        ]
    torch.distributed.barrier()

    if mode == "tp":
      parallel_config = ParallelismConfig(tp_size=world)
    elif mode == "cp_tp":
      # 2x2 mesh: the sequence split and the weight split have to be independent.
      parallel_config = ParallelismConfig(ulysses_size=2, tp_size=2, ulysses_anything=True)
    else:
      parallel_config = ParallelismConfig(ulysses_size=world, ulysses_anything=True)
    cache_dit.enable_cache(
      BlockAdapterRegister.get_adapter(transformer),
      cache_config=DBCacheConfig(
        Fn_compute_blocks=1,
        Bn_compute_blocks=0,
        max_warmup_steps=100,
        max_cached_steps=0,
        num_inference_steps=2,
        enable_separate_cfg=False,
        residual_diff_threshold=0.0,
      ),
      parallelism_config=parallel_config,
    )
    if mode in ("tp", "cp_tp"):
      _assert_sharded(transformer, 2 if mode == "cp_tp" else world)

    with torch.no_grad():
      outputs = [
        transformer(**{
          **inputs, "pdd_step_index": step
        })[0].float().cpu() for step in steps
      ]

    if rank == 0:
      for step, (output, expected) in enumerate(zip(outputs, reference)):
        assert output.shape == expected.shape, (step, output.shape, expected.shape)
        relative = _relative(output, expected)
        print(f"[minimax-h3-image-{mode}] head {step} rel={relative:.3e}")
        assert relative < _REL_TOL, f"head {step} diverged under {mode} ({relative:.3e})"
  finally:
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_minimax_h3_image_tp_matches_single_rank_in_fp32():
  mp.spawn(_run_rank, args=(2, "tp"), nprocs=2, join=True)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_minimax_h3_image_cp_matches_single_rank_in_fp32():
  mp.spawn(_run_rank, args=(2, "cp"), nprocs=2, join=True)


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs four GPUs")
def test_minimax_h3_image_tp2_cp2_hybrid_matches_single_rank_in_fp32():
  mp.spawn(_run_rank, args=(4, "cp_tp"), nprocs=4, join=True)


def _run_uaa_lockstep_rank(rank: int, world: int, compiled: bool) -> None:
  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(_PORT + (4 if compiled else 3))
  torch.cuda.set_device(rank)
  torch.distributed.init_process_group("cpu:gloo,cuda:nccl", rank=rank, world_size=world)
  device = f"cuda:{rank}"

  try:
    import cache_dit.distributed as distributed
    import cache_dit.distributed.communicate.primitives as primitives
    from cache_dit.compile import set_compile_configs

    transformer = _build(device, num_refiner_layers=2)
    distributed.enable_parallelism(
      transformer,
      ParallelismConfig(ulysses_size=world, ulysses_anything=True),
    )

    orig_gather_sizes = primitives._gather_sizes
    gather_count = [0]

    def _counting_gather_sizes(sizes, group):
      gather_count[0] += 1
      return orig_gather_sizes(sizes, group)

    primitives._gather_sizes = _counting_gather_sizes
    try:
      # Alternating odd/even total sequence lengths: 11 -> 12 -> 11 -> 13.
      schedule = [
        (5, 6, 0, 3),
        (5, 6, 1, 0),
        (6, 6, 0, 3),
        (6, 6, 1, 0),
        (5, 6, 2, 3),
        (7, 6, 0, 3),
        (7, 6, 1, 0),
      ]
      inputs_by_shape = {
        (text_tokens, image_rows): _inputs(device, image_rows=image_rows, text_tokens=text_tokens)
        for text_tokens, image_rows, _, _ in schedule
      }

      dynamo_utils = None
      if compiled:
        import torch._dynamo as dynamo
        import torch._dynamo.utils as dynamo_utils

        dynamo.reset()
        dynamo_utils.counters.clear()
        set_compile_configs(cuda_graphs=False, ulysses_anything=True, descent_tuning=False)
        transformer.compile_repeated_blocks(fullgraph=False, dynamic=False)

      cached_outputs = []
      frames_history = []
      with torch.no_grad():
        for text_tokens, image_rows, step, expected_gathers in schedule:
          before = gather_count[0]
          out = transformer(**{
            **inputs_by_shape[(text_tokens, image_rows)],
            "pdd_step_index": step,
          })[0]
          assert out.shape == (1, image_rows, _IN_CHANNELS * _PATCH[0] * _PATCH[1] * _PATCH[2])
          assert gather_count[0] - before == expected_gathers, (
            text_tokens + image_rows,
            step,
            gather_count[0] - before,
          )
          cached_outputs.append(out.cpu())
          if dynamo_utils is not None:
            frames_history.append(dynamo_utils.counters["frames"]["total"])

      if compiled:
        # Repeated steps and returning to a previously compiled shape must not recompile.
        assert frames_history[1] == frames_history[0]
        assert frames_history[3] == frames_history[2]
        assert frames_history[4] == frames_history[3]
        assert frames_history[6] == frames_history[5]
        return

      # remove_parallelism_stats must disarm `_uaa_cache` so subsequent forwards run uncached
      # and stay bit-exact with the cached outputs above.
      distributed.remove_parallelism_stats(transformer)
      with torch.no_grad():
        for idx, (text_tokens, image_rows, step, _) in enumerate(schedule):
          before = gather_count[0]
          uncached_out = transformer(
            **{
              **inputs_by_shape[(text_tokens, image_rows)],
              "pdd_step_index": step,
            })[0].cpu()
          # Uncached: 4 attn modules (2 refiner + 2 blocks) + 1 gather = 5 packed gathers/step.
          assert gather_count[0] - before == 5
          if rank == 0:
            assert torch.equal(cached_outputs[idx], uncached_out)
    finally:
      primitives._gather_sizes = orig_gather_sizes
  finally:
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_minimax_h3_image_uaa_lockstep_cache_alternating_sequences_and_bitwise_parity():
  mp.spawn(_run_uaa_lockstep_rank, args=(2, False), nprocs=2, join=True)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_minimax_h3_image_uaa_compile_repeated_blocks_alternating_shapes():
  mp.spawn(_run_uaa_lockstep_rank, args=(2, True), nprocs=2, join=True)


def _check_hybrid_cp2_tp2_sp_dbcache(_rank: int, device: torch.device) -> None:
  import cache_dit

  ref_dit, hybrid_dit = _build(device), _build(device)
  # 5 text + 9 image = 14 tokens: equal S_cp=7 across CP=2 (Gloo), odd 7 -> (4, 3) across TP2 SP.
  inputs = _inputs(device, image_rows=9)
  ref_out = ref_dit(**inputs)[0]
  cache_dit.enable_cache(
    BlockAdapterRegister.get_adapter(hybrid_dit),
    cache_config=DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=1,
      residual_diff_threshold=1.0,
      num_inference_steps=2,
      enable_separate_cfg=False,
    ),
    parallelism_config=ParallelismConfig(
      ulysses_size=2,
      ulysses_anything=True,
      tp_size=2,
      tp_sequence_parallel=True,
    ),
  )
  # Step 0 verifies outer-CP + inner-TP-SP hook order; step 1 exercises cached split-hook replay.
  for step in range(2):
    out = hybrid_dit(**inputs)[0]
    ok = out.shape == ref_out.shape and _relative(out, ref_out) < 1e-5
    flag = torch.tensor([int(ok)], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    assert int(flag.item()) == 1, f"Hybrid CP2xTP2-SP step {step} mismatch"


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="needs Gloo")
def test_minimax_h3_image_hybrid_cp2_tp2_sp_dbcache_gloo(tmp_path):
  from test_minimax_h3_tp_tiny import _run_gloo

  mp.spawn(
    _run_gloo,
    args=(4, f"file://{tmp_path}/hybrid-cp2-tp2-sp", _check_hybrid_cp2_tp2_sp_dbcache),
    nprocs=4,
  )


def _run_hybrid_tp_sp_ulysses_cuda(rank: int, port: int) -> None:
  import cache_dit
  import torch._dynamo as dynamo
  from cache_dit import QuantizeConfig
  from cache_dit.compile import set_compile_configs
  import cache_dit.distributed.communicate.primitives as primitives
  from cache_dit.distributed.tp_overlap import release_tp_overlap

  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(port)
  torch.cuda.set_device(rank)
  torch.distributed.init_process_group("cpu:gloo,cuda:nccl", rank=rank, world_size=4)
  device = torch.device(f"cuda:{rank}")
  try:
    base_pc = ParallelismConfig(ulysses_size=2, tp_size=2, tp_sequence_parallel=True)

    def _clone_pc(**kwargs) -> ParallelismConfig:
      pc = ParallelismConfig(ulysses_size=2,
                             tp_size=2,
                             tp_sequence_parallel=True,
                             use_ray=True,
                             **kwargs)
      pc.use_ray = False
      for attr in ("_mesh", "_cp_mesh", "_tp_mesh", "_flat_mesh", "_flat_cp_mesh", "_flat_tp_mesh",
                   "_rank", "_cp_rank", "_tp_rank", "_world_size", "_cp_world_size",
                   "_tp_world_size", "_device", "_device_type", "_device_module"):
        setattr(pc, attr, getattr(base_pc, attr))
      return pc

    def _assert_all(cond: bool, msg: str) -> None:
      flag = torch.tensor([int(cond)], device=device, dtype=torch.int32)
      torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
      assert int(flag.item()) == 1, msg

    # 1. Head-chunk + UAA + FP8 quant comm + TP-SP + tp_overlap + FP8 fused MLP + lockstep cache.
    inputs = _inputs(device, dtype=torch.bfloat16, image_rows=8, text_tokens=5)
    ref = _build(device,
                 dtype=torch.bfloat16,
                 num_heads=8,
                 head_dim=32,
                 hidden_size=64,
                 ffn_dim=128)
    with torch.no_grad():
      ref_out = ref(**inputs)[0]
    dit = _build(device,
                 dtype=torch.bfloat16,
                 num_heads=8,
                 head_dim=32,
                 hidden_size=64,
                 ffn_dim=128)
    cache_dit.enable_cache(
      dit,
      parallelism_config=_clone_pc(
        tp_overlap=True,
        ulysses_anything=True,
        ulysses_head_chunk=True,
        ulysses_head_chunk_groups=2,
        quant_communicate_kwargs={
          "bits": 8,
          "quant_type": "per_group_16"
        },
      ),
      quantize_config=QuantizeConfig(quant_type="float8_per_row",
                                     backend="cache_dit",
                                     fp8_fused_mlp=True),
    )
    orig_gather = primitives._gather_sizes
    gathers = [0]

    def _count(sizes, group):
      gathers[0] += 1
      return orig_gather(sizes, group)

    primitives._gather_sizes = _count
    try:
      with torch.no_grad():
        out0 = dit(**inputs)[0]
        g0 = gathers[0]
        out1 = dit(**inputs)[0]
        g1 = gathers[0] - g0
      _assert_all(g0 == 3 and g1 == 0, f"expected lockstep gathers (3, 0), got ({g0}, {g1})")
      _assert_all(
        _relative(out0, ref_out) < 0.05 and torch.equal(out0, out1),
        f"head_chunk+UAA+FP8+overlap parity failed: rel={_relative(out0, ref_out):.3e}")
    finally:
      primitives._gather_sizes = orig_gather
      release_tp_overlap(dit)

    # 2. Auto head-chunk + UAA with uneven post-TP heads (6 / tp2 = 3, indivisible by ulysses=2).
    ref_uh = _build(device,
                    dtype=torch.bfloat16,
                    num_heads=6,
                    head_dim=32,
                    hidden_size=64,
                    ffn_dim=128)
    with torch.no_grad():
      ref_uh_out = ref_uh(**inputs)[0]
    dit_uh = _build(device,
                    dtype=torch.bfloat16,
                    num_heads=6,
                    head_dim=32,
                    hidden_size=64,
                    ffn_dim=128)
    cache_dit.enable_cache(
      dit_uh,
      parallelism_config=_clone_pc(ulysses_anything=True, ulysses_head_chunk=True),
    )
    with torch.no_grad():
      out_uh = dit_uh(**inputs)[0]
    _assert_all(
      _relative(out_uh, ref_uh_out) < 0.02,
      f"uneven post-TP head fallback failed: rel={_relative(out_uh, ref_uh_out):.3e}")

    # 3. Eager forward before compile_repeated_blocks(triton.cudagraphs=True) must still fail fast.
    dynamo.reset()
    dit_cg = _build(device,
                    dtype=torch.bfloat16,
                    num_heads=8,
                    head_dim=32,
                    hidden_size=64,
                    ffn_dim=128)
    cache_dit.enable_cache(
      dit_cg,
      parallelism_config=_clone_pc(ulysses_head_chunk=True, ulysses_head_chunk_groups=2),
    )
    even_inputs = _inputs(device, dtype=torch.bfloat16, image_rows=8, text_tokens=8)
    with torch.no_grad():
      dit_cg(**even_inputs)
    set_compile_configs(cuda_graphs=False, descent_tuning=False)
    prev_cg = torch._inductor.config.triton.cudagraphs
    torch._inductor.config.triton.cudagraphs = True
    try:
      dit_cg.compile_repeated_blocks(fullgraph=False, dynamic=False)
      caught = False
      try:
        with torch.no_grad():
          dit_cg(**even_inputs)
      except RuntimeError as exc:
        caught = "CUDA Graph capture" in str(exc)
      _assert_all(caught, "expected CUDA Graph guard to fire after eager warmup")
    finally:
      torch._inductor.config.triton.cudagraphs = prev_cg
  finally:
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs four GPUs")
def test_minimax_h3_image_hybrid_tp_sp_ulysses_strategies_cuda():
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
  mp.spawn(_run_hybrid_tp_sp_ulysses_cuda, args=(port, ), nprocs=4, join=True)
