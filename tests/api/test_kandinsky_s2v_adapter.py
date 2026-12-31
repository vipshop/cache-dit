"""Regression tests for the Kandinsky S2V 1.0 cache and CP integration (CPU, tiny model).

Kandinsky S2V denoises one packed visual sequence `[memory | ref | noisy]` through
`visual_transformer_blocks`, whose blocks return the visual stream only (`Pattern_3`). These tests
pin down:

1. Both modular pipelines dispatch to the `"KandinskyS2V"` adapter, and `has_separate_cfg` follows
   the guider (base checkpoints) or its absence (distilled checkpoints).
2. A cached run is bit-exact against the unpatched transformer when no step is cached, and keeps the
   `forward` signature the modular denoise step introspects.
3. The CP planner splits the packed sequence once, its rope and modulation index on every block, and
   gathers on the last block; the class-level processor patch is inert when not armed.
"""
import inspect
import types

import pytest
import torch

import cache_dit
from cache_dit import DBCacheConfig
from cache_dit.caching.block_adapters import BlockAdapterRegister
from cache_dit.caching.forward_pattern import ForwardPattern

diffusers = pytest.importorskip("diffusers")

if not hasattr(diffusers, "KandinskyS2VTransformer3DModel"):
  pytest.skip("Kandinsky S2V requires a newer diffusers", allow_module_level=True)

_CHANNELS = 4
_FRAMES = 4
_HEIGHT = 16
_WIDTH = 16
_BUCKETS = (1, 2, 4)
_TEXT_DIM = 8
_POOLED_DIM = 6
_AUDIO_DIM = 10
_TEXT_LEN = 7
_AUDIO_LEN = 1 + (_FRAMES - 1) * 4
_REF_INDEX = 40


def _tiny_transformer(num_visual_blocks: int = 2):
  from diffusers import KandinskyS2VTransformer3DModel

  torch.manual_seed(0)
  return KandinskyS2VTransformer3DModel(
    in_visual_dim=_CHANNELS,
    out_visual_dim=_CHANNELS,
    in_text_dim=_TEXT_DIM,
    in_text_dim2=_POOLED_DIM,
    in_audio_dim=_AUDIO_DIM,
    time_dim=16,
    patch_size=(1, 2, 2),
    frame_buckets=_BUCKETS,
    index_rope_ref_image=_REF_INDEX,
    model_dim=32,
    ff_dim=64,
    num_text_blocks=1,
    num_audio_blocks=1,
    num_visual_blocks=num_visual_blocks,
    # head dim 16 -> 2 heads
    axes_dims=(4, 6, 6),
    audio_inject_layers=tuple(range(num_visual_blocks)),
    text_rope_max_pos=128,
  ).eval()


def _rope_pos(duration, height, width, start=0):
  return [torch.arange(start, start + duration), torch.arange(height), torch.arange(width)]


def _inputs(seed: int = 1):
  generator = torch.Generator().manual_seed(seed)

  def randn(*shape):
    return torch.randn(*shape, generator=generator)

  return {
    "hidden_states":
    randn(1, _FRAMES, _HEIGHT, _WIDTH, _CHANNELS),
    "encoder_hidden_states":
    randn(1, _TEXT_LEN, _TEXT_DIM),
    "audio_hidden_states":
    randn(1, _AUDIO_LEN, _AUDIO_DIM),
    "reference_hidden_states":
    randn(1, 1, _HEIGHT, _WIDTH, _CHANNELS),
    "memory_hidden_states": (
      randn(1, _BUCKETS[2], _HEIGHT, _WIDTH, _CHANNELS),
      randn(1, _BUCKETS[1], _HEIGHT, _WIDTH, _CHANNELS),
      randn(1, _BUCKETS[0], _HEIGHT, _WIDTH, _CHANNELS),
    ),
    "timestep":
    torch.tensor([500.0]),
    "pooled_projections":
    randn(1, _POOLED_DIM),
    "visual_rope_pos":
    _rope_pos(_FRAMES, _HEIGHT // 2, _WIDTH // 2),
    "reference_rope_pos":
    _rope_pos(1, _HEIGHT // 2, _WIDTH // 2, start=_REF_INDEX),
    "memory_rope_pos": (
      _rope_pos(1, _HEIGHT // 8, _WIDTH // 8, start=-_BUCKETS[2]),
      _rope_pos(1, _HEIGHT // 4, _WIDTH // 4, start=-_BUCKETS[1]),
      _rope_pos(_BUCKETS[0], _HEIGHT // 2, _WIDTH // 2, start=-_BUCKETS[0]),
    ),
    "text_rope_pos":
    torch.arange(_TEXT_LEN),
    "audio_rope_pos":
    torch.tensor([0] + [i for i in range(1, _FRAMES) for _ in range(4)]),
    "scale_factor": (1.0, 2.0, 2.0),
  }


class _S2VLikePipe:
  """Minimal stand-in for a Kandinsky S2V modular pipeline: a transformer and an optional guider."""

  def __init__(self, transformer, guider=None):
    self.transformer = transformer
    self.guider = guider

  def __call__(self):
    return None


def _pipe(transformer, guider=None):
  return _S2VLikePipe(transformer, guider)


@pytest.mark.parametrize("pipe_name",
                         ["KandinskyS2VModularPipeline", "KandinskyS2VDistilledModularPipeline"])
def test_modular_pipelines_dispatch_to_the_s2v_adapter(pipe_name):
  prefixes = BlockAdapterRegister.supported_pipelines()[1]
  matches = [name for name in prefixes if pipe_name.startswith(name)]
  assert matches and matches[0] == "KandinskyS2V", f"wrong adapter for {pipe_name}: {matches}"


def test_supported_matrix_shows_s2v_cache_cp_and_tp():
  from cache_dit.summary import supported_matrix

  rows = [line for line in supported_matrix().splitlines() if "[KandinskyS2V]" in line]
  assert len(rows) == 1, rows
  assert "| ✅ | ✅ | ✅ |" in rows[0], rows[0]


@pytest.mark.parametrize(("num_conditions", "expected"), [(2, True), (1, False), (None, False)])
def test_has_separate_cfg_follows_the_guider(num_conditions, expected):
  from cache_dit.caching.block_adapters import kandinsky_s2v_adapter

  guider = None if num_conditions is None else types.SimpleNamespace(num_conditions=num_conditions)
  pipe = _pipe(_tiny_transformer(), guider)
  adapter = kandinsky_s2v_adapter(pipe)
  assert adapter.has_separate_cfg is expected
  assert adapter.blocks is pipe.transformer.visual_transformer_blocks
  assert adapter.forward_pattern is ForwardPattern.Pattern_3


def test_cache_run_is_bit_exact_when_no_step_is_cached():
  from cache_dit.caching.block_adapters import kandinsky_s2v_adapter

  inputs = _inputs()
  with torch.no_grad():
    reference = _tiny_transformer()(**inputs, return_dict=False)[0]

  transformer = _tiny_transformer()
  signature = str(inspect.signature(transformer.forward))
  cache_dit.enable_cache(
    kandinsky_s2v_adapter(_pipe(transformer)),
    cache_config=DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=1,
      max_warmup_steps=0,
      max_cached_steps=0,
      num_inference_steps=4,
      residual_diff_threshold=0.0,
    ),
  )
  with torch.no_grad():
    cached = transformer(**inputs, return_dict=False)[0]

  # The modular denoise step builds the transformer kwargs from this signature.
  assert str(inspect.signature(transformer.forward)) == signature
  assert torch.equal(cached, reference), "the cached run must reproduce the velocity"


def test_cp_planner_splits_once_and_gathers_on_the_last_block():
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.transformers.kandinsky_s2v import (
    KandinskyS2VContextParallelismPlanner, )

  transformer = _tiny_transformer(num_visual_blocks=3)
  plan = KandinskyS2VContextParallelismPlanner()._apply(
    transformer=transformer,
    parallelism_config=ParallelismConfig(ulysses_size=2),
  )

  assert set(plan["visual_transformer_blocks.0"]) == {"visual_embed"}
  assert set(plan["visual_transformer_blocks.*"]) == {"rope", "time_embed_idx"}
  assert plan["visual_transformer_blocks.2"].gather_dim == 0
  assert transformer._cp_requires_min_bn_blocks == 1

  for block in transformer.visual_transformer_blocks:
    assert block.self_attention._cp_self_distributed is True
    assert not hasattr(block.cross_attention, "_cp_self_distributed")
    assert not hasattr(block.cross_attention_v2a, "_cp_self_distributed")

  for unsupported in (ParallelismConfig(ring_size=2),
                      ParallelismConfig(ulysses_size=2, ulysses_anything=True)):
    with pytest.raises(NotImplementedError):
      KandinskyS2VContextParallelismPlanner()._apply(transformer=_tiny_transformer(),
                                                     parallelism_config=unsupported)


def test_unarmed_patched_processor_matches_upstream():
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.distributed.transformers.kandinsky_s2v import (
    KandinskyS2VContextParallelismPlanner, )

  inputs = _inputs()
  with torch.no_grad():
    reference = _tiny_transformer()(**inputs, return_dict=False)[0]

  # Installs the class-level patch and the block pre-hooks, but arms no processor.
  transformer = _tiny_transformer()
  KandinskyS2VContextParallelismPlanner()._apply(
    transformer=transformer,
    parallelism_config=ParallelismConfig(ulysses_size=2),
  )
  with torch.no_grad():
    patched = transformer(**inputs, return_dict=False)[0]
  assert torch.equal(patched, reference), "an unarmed processor must stay upstream"


class _ChunkedS2VPipe(_S2VLikePipe):
  """Runs the chunked denoise loop of the S2V pipelines: every chunk restarts the timestep schedule
  from the top, and the base checkpoints make a conditional and an unconditional forward per step.
  """

  def __init__(self, transformer, guider, num_chunks, num_steps):
    super().__init__(transformer, guider)
    self.num_chunks = num_chunks
    self.num_steps = num_steps
    self.trace = []
    self.template = None

  def __call__(self):
    # The config every per-call context reset copies from.
    self.template = self.transformer._context_manager.get_context()._init_kwargs["cache_config"]
    inputs = _inputs()
    branches = 2 if self.guider is not None and self.guider.num_conditions > 1 else 1
    for chunk in range(self.num_chunks):
      for timestep in torch.linspace(1000, 0, self.num_steps + 1)[:-1]:
        for branch in range(branches):
          inputs["timestep"] = timestep.expand(1)
          with torch.no_grad():
            self.transformer(**inputs, return_dict=False)
          context = self.transformer._context_manager.get_context()
          cached = context.get_cfg_cached_steps() if branch else context.get_cached_steps()
          step = context.get_current_step()
          self.trace.append((chunk, branch, step, step in cached))


def _run_chunks(num_conditions, keep_hook=True, num_calls=1):
  from cache_dit.caching.block_adapters import kandinsky_s2v_adapter

  steps, chunks = 6, 3
  guider = types.SimpleNamespace(num_conditions=num_conditions)
  pipe = _ChunkedS2VPipe(_tiny_transformer(3), guider, chunks, steps)
  adapter = kandinsky_s2v_adapter(pipe)
  if not keep_hook:
    pipe.transformer._kandinsky_s2v_chunk_hook.remove()
  config = DBCacheConfig(
    Fn_compute_blocks=1,
    Bn_compute_blocks=1,
    max_warmup_steps=2,
    max_cached_steps=-1,
    max_continuous_cached_steps=-1,
    num_inference_steps=steps,
    # Accept every step after the warmup, so the cached pattern only depends on the step counter.
    residual_diff_threshold=10.0,
  )
  cache_dit.enable_cache(adapter, cache_config=config)
  names = []
  for _ in range(num_calls):
    pipe()
    names.append(pipe.template.strify())
  patterns = [[(step, cached) for c, branch, step, cached in pipe.trace
               if c == chunk and branch == 0] for chunk in range(chunks)]
  return pipe, patterns, names


@pytest.mark.parametrize("num_conditions", [1, 2])
def test_every_chunk_restarts_the_cache_context(num_conditions):
  pipe, patterns, _ = _run_chunks(num_conditions)
  # Two warmup steps, then cached steps, identically in every chunk.
  expected = [(0, False), (1, False)] + [(step, True) for step in range(2, 6)]
  assert patterns == [expected] * 3, patterns
  if num_conditions == 2:
    # The unconditional pass follows the conditional one step for step.
    uncond = [(step, cached) for c, branch, step, cached in pipe.trace if branch == 1]
    cond = [(step, cached) for c, branch, step, cached in pipe.trace if branch == 0]
    assert uncond == cond


def test_without_the_chunk_hook_phase_fix_restarts_every_chunk():
  # Pass-boundary `num_inference_steps` refresh now runs before a chunk's first forward, so chunk
  # starts restart their cache phase even without the chunk hint hook.
  _, patterns, _ = _run_chunks(1, keep_hook=False)
  expected = [(0, False), (1, False)] + [(step, True) for step in range(2, 6)]
  assert patterns == [expected] * 3, patterns


def test_chunk_hook_leaves_the_template_config_untouched():
  _, _, names = _run_chunks(1, num_calls=3)
  # A refresh hint left on the shared config would show up as `_FR<step>` and fire on later calls.
  assert all("_FR" not in name for name in names), names


@pytest.mark.parametrize("world_size", [2, 3, 4, 8])
def test_frame_aligned_audio_attention_matches_upstream_on_every_shard(world_size, monkeypatch):
  import itertools

  from diffusers.models.transformers.transformer_kandinsky_s2v import (
    KandinskyS2VAttention,
    KandinskyS2VAttnProcessor,
    audio_group_index,
  )

  import cache_dit.distributed.transformers.kandinsky_s2v as s2v_cp

  torch.manual_seed(0)
  attn = KandinskyS2VAttention(32, 16).double()
  upstream = s2v_cp._CP_PATCH_ORIGINALS.get(KandinskyS2VAttnProcessor,
                                            KandinskyS2VAttnProcessor.__call__)
  rank = {"value": 0}
  monkeypatch.setattr(
    s2v_cp, "dist",
    types.SimpleNamespace(get_rank=lambda group: rank["value"],
                          get_world_size=lambda group: world_size))
  processor = types.SimpleNamespace(
    _cp_config=types.SimpleNamespace(_flattened_mesh=types.SimpleNamespace(get_group=lambda: None)),
    _attention_backend=None,
  )
  checked = 0
  # Shards that split a frame at either end, ranks holding only clean or only noisy tokens.
  for tokens_per_frame, frames, num_clean in itertools.product([1, 5, 16, 64], [2, 3, 7],
                                                               [0, 1, 37, 148, 300]):
    num_noisy = frames * tokens_per_frame
    length = num_noisy + num_clean
    if length % world_size or length // world_size > num_noisy:
      continue
    local = length // world_size
    num_audio = frames * 3 + 1
    audio = torch.randn(num_audio, 32, dtype=torch.float64)
    kv_index, kv_mask = audio_group_index(num_audio, frames, torch.device("cpu"))
    visual = torch.randn(length, 32, dtype=torch.float64)
    setattr(attn, s2v_cp._NUM_VISUAL_TOKENS_ATTR, num_noisy)
    with torch.no_grad():
      expected = torch.zeros_like(visual)
      expected[-num_noisy:] = upstream(attn.processor, attn, visual[-num_noisy:], audio, None,
                                       kv_index, kv_mask)
      shards = []
      for rank["value"] in range(world_size):
        shard = visual[rank["value"] * local:(rank["value"] + 1) * local]
        shards.append(
          s2v_cp._frame_aligned_audio_attention(processor, attn, shard, audio, kv_index, kv_mask))
    torch.testing.assert_close(torch.cat(shards), expected, rtol=0, atol=1e-10)
    checked += 1
  assert checked >= 5


def test_cp_rejects_a_packed_length_the_ranks_cannot_split():
  from cache_dit.distributed.transformers.kandinsky_s2v import _check_packed_length

  hook = _check_packed_length(2)
  hook(None, (torch.zeros(404, 8), ), {})
  with pytest.raises(ValueError, match="cannot split evenly"):
    hook(None, (torch.zeros(405, 8), ), {})


@pytest.mark.parametrize("distilled, steps", [(True, 16), (False, 49)])
def test_s2v_cli_cache_overrides(distilled, steps):
  from cache_dit.caching import steps_mask
  from cache_dit.cli.cache import _resolve_cli_cache_params
  from cache_dit.cli.models.kandinsky_s2v import _kandinsky_s2v_cache_config

  args = types.SimpleNamespace(cache_params={"type": "DBCache"})
  _resolve_cli_cache_params(args)
  default = _kandinsky_s2v_cache_config(args, steps, distilled)
  assert default.max_warmup_steps == (4 if distilled else 8)
  assert default.residual_diff_threshold == (0.08 if distilled else 0.12)
  assert default.Bn_compute_blocks == 1

  args.cache_params.update(residual_diff_threshold="0.12",
                           max_warmup_steps="7",
                           wi="2",
                           Bn="0",
                           scm="fast")
  _resolve_cli_cache_params(args)
  config = _kandinsky_s2v_cache_config(args, steps, distilled)
  assert config.max_warmup_steps == 7
  assert config.residual_diff_threshold == 0.12
  assert config.warmup_interval == 2
  assert config.Bn_compute_blocks == 0
  assert config.steps_computation_mask == steps_mask(total_steps=steps, mask_policy="fast")


def _tiny_omni_thinker_config():
  """A tiny real Qwen2.5-Omni thinker config (2 text layers, TP2-divisible heads)."""
  pytest.importorskip("transformers")
  from transformers import Qwen2_5OmniThinkerConfig

  text_cfg = dict(hidden_size=32,
                  num_hidden_layers=2,
                  num_attention_heads=4,
                  num_key_value_heads=2,
                  head_dim=8,
                  intermediate_size=64,
                  vocab_size=64,
                  rms_norm_eps=1e-6,
                  hidden_act="silu",
                  rope_parameters={
                    "mrope_section": [1, 1, 2],
                    "rope_theta": 10000.0
                  },
                  layer_types=["full_attention", "full_attention"])
  audio_cfg = dict(hidden_size=16,
                   encoder_layers=1,
                   num_attention_heads=2,
                   num_mel_bins=100,
                   dropout=0.0,
                   attention_dropout=0.0,
                   activation_dropout=0.0,
                   squeeze_factor=1)
  vision_cfg = dict(hidden_size=16,
                    depth=1,
                    num_heads=2,
                    intermediate_size=32,
                    in_chans=3,
                    out_hidden_size=16,
                    patch_size=14,
                    spatial_merge_size=2,
                    temporal_patch_size=2,
                    hidden_act="silu",
                    fullatt_block_indexes=[0],
                    window_size=28)
  return Qwen2_5OmniThinkerConfig(text_config=text_cfg,
                                  audio_config=audio_cfg,
                                  vision_config=vision_cfg)


def test_te_planner_registry_matches_the_omni_thinker_and_not_the_vl_family():
  """`text=true` dispatch resolves the Qwen2.5-Omni thinker to its own planner.

  The planner registry matches by class-name prefix, so the Omni thinker needs its own exact key;
  the `Qwen2_5_VL*` planners must keep resolving exactly as before.
  """
  pytest.importorskip("transformers")
  from transformers import Qwen2_5OmniThinkerForConditionalGeneration

  from cache_dit.distributed.text_encoders.planners import _activate_text_encoder_tp_planners
  from cache_dit.distributed.text_encoders.register import (
    TextEncoderTensorParallelismPlannerRegister, )

  _activate_text_encoder_tp_planners()
  get_planner = TextEncoderTensorParallelismPlannerRegister.get_planner

  omni = get_planner(Qwen2_5OmniThinkerForConditionalGeneration.__name__)
  assert omni.__name__ == "Qwen2_5OmniTensorParallelismPlanner"

  vl = get_planner("Qwen2_5_VLForConditionalGeneration")
  assert vl.__name__ == "Qwen2_5_VLTensorParallelismPlanner"
  assert vl is not omni
  assert get_planner("Qwen2_5_VLTextModel") is vl


def test_omni_decoder_layer_plan_matches_the_real_layer_attributes():
  """The shared Qwen decoder-layer TP plan only references attributes the Omni layer has."""
  pytest.importorskip("transformers")
  from transformers import Qwen2_5OmniThinkerForConditionalGeneration

  from cache_dit.distributed.text_encoders.qwen2_5 import _qwen_decoder_layer_plan

  thinker = Qwen2_5OmniThinkerForConditionalGeneration(_tiny_omni_thinker_config()).eval()
  layer = thinker.model.language_model.layers[0]
  assert type(layer).__name__ == "Qwen2_5OmniDecoderLayer"

  plan = _qwen_decoder_layer_plan()
  for key in plan:
    module = layer
    for attr in key.split("."):
      assert hasattr(module, attr), f"plan key {key!r} does not resolve on {type(layer).__name__}"
      module = getattr(module, attr)
    assert isinstance(module, torch.nn.Linear), f"plan key {key!r} is not a Linear"

  colwise = {k for k, v in plan.items() if type(v).__name__ == "ColwiseParallel"}
  rowwise = {k for k, v in plan.items() if type(v).__name__ == "RowwiseParallel"}
  assert colwise == {
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"
  }
  assert rowwise == {"self_attn.o_proj", "mlp.down_proj"}


def _free_localhost_port() -> int:
  import socket

  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return sock.getsockname()[1]


def _omni_thinker_tp_worker(rank: int, world: int, port: int) -> None:
  import os
  import sys

  os.environ["MASTER_ADDR"] = "127.0.0.1"
  os.environ["MASTER_PORT"] = str(port)
  try:
    torch.distributed.init_process_group("gloo", rank=rank, world_size=world)
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration

    from cache_dit.distributed.config import ParallelismConfig
    from cache_dit.distributed.text_encoders import parallelize_text_encoder

    torch.manual_seed(0)
    thinker = Qwen2_5OmniThinkerForConditionalGeneration(_tiny_omni_thinker_config()).eval()
    inputs = {"input_ids": torch.arange(1, 9).unsqueeze(0)}
    with torch.no_grad():
      reference = thinker(**inputs, output_hidden_states=True, return_dict=True).hidden_states[-1]

    parallelized = parallelize_text_encoder(thinker, ParallelismConfig(tp_size=world))
    assert type(parallelized).__name__ == "Qwen2_5OmniThinkerForConditionalGeneration", (
      "the wrapper module must be preserved")
    assert parallelized._is_parallelized is True
    from torch.distributed.tensor import DTensor, Shard

    layer = parallelized.model.language_model.layers[0]
    # q_proj: [num_heads * head_dim, hidden] column-sharded; k_proj: [num_kv_heads * head_dim,
    # hidden] column-sharded (GQA stays consistent: heads and kv heads halve together);
    # down_proj: [hidden, intermediate] row-sharded.
    q_weight = layer.self_attn.q_proj.weight
    assert isinstance(q_weight, DTensor) and q_weight.placements == (Shard(0), )
    assert q_weight.to_local().shape == (32 // world, 32)
    k_weight = layer.self_attn.k_proj.weight
    assert isinstance(k_weight, DTensor) and k_weight.placements == (Shard(0), )
    assert k_weight.to_local().shape == (16 // world, 32)
    down_weight = layer.mlp.down_proj.weight
    assert isinstance(down_weight, DTensor) and down_weight.placements == (Shard(1), )
    assert down_weight.to_local().shape == (32, 64 // world)
    assert getattr(parallelized, "_colwise_layers", None), "layer plans must be recorded"

    with torch.no_grad():
      sharded = parallelized(**inputs, output_hidden_states=True,
                             return_dict=True).hidden_states[-1]
    if rank == 0:
      torch.testing.assert_close(sharded,
                                 reference,
                                 rtol=1e-5,
                                 atol=1e-6,
                                 msg="TP2 output must match the replicated forward")
    torch.distributed.barrier()
  finally:
    torch.distributed.destroy_process_group()
    sys.stdout.flush()
    sys.stderr.flush()
  os._exit(0)


def test_omni_thinker_tp2_matches_replicated_forward_on_two_cpu_ranks():
  """A tiny real thinker stays numerically equivalent after the TP2 text-encoder plan."""
  pytest.importorskip("einops")
  pytest.importorskip("transformers")
  import torch.multiprocessing as mp

  mp.spawn(_omni_thinker_tp_worker, args=(2, _free_localhost_port()), nprocs=2, join=True)
