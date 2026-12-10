"""Guards for the exact AdaLN plan memoization (`--adaln-online`).

The property that matters is that memoization changes nothing: a hit must return the same tensors the
projection would have produced, and a timestep the announced grid did not contain must be recomputed
rather than answered with the wrong table. Both are silent failures in a benchmark (a miss looks like
"same image, no speedup"), so they are checked numerically here.
"""

import gc
import weakref

import pytest
import torch
import torch.nn as nn
from torch._dynamo.utils import counters

from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.transformers.transformer_minimax_h3_image import (
  MINIMAX_H3_MODALITY_NUM,
  MiniMaxH3ImageAdaLayerNormModulation,
)

from cache_dit.distributed.parallel.hooks import HookRegistry, ModelHook
from cache_dit.offload.adaln_plan import (
  adaln_plan_tembeddings,
  install_adaln_plan_cache,
  minimax_h3_adaln_timestep_sets,
)


class _TinyBlock(nn.Module):
  """Minimal repeated block with an `adaln_proj` modulation table."""

  def __init__(self):
    super().__init__()
    self.adaln_proj = MiniMaxH3ImageAdaLayerNormModulation(time_embed_dim=12, hidden_size=4)
    self.proj = nn.Linear(4, 4, bias=False)

  def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
    shift, scale = self.adaln_proj(temb)[:2]
    return self.proj(x * (1.0 + scale[:1]) + shift[:1])


class _TinyTransformer(nn.Module):
  """Stand-in for the real transformer: repeated `adaln_proj` blocks plus timestep embedding."""

  def __init__(self, num_blocks: int = 2):
    super().__init__()
    self.time_proj = Timesteps(num_channels=8, flip_sin_to_cos=True, downscale_freq_shift=0)
    self.time_embedder = TimestepEmbedding(in_channels=8, time_embed_dim=16, out_dim=12)
    self.blocks = nn.ModuleList([_TinyBlock() for _ in range(num_blocks)])


def _tables(transformer: _TinyTransformer) -> list[MiniMaxH3ImageAdaLayerNormModulation]:
  return [block.adaln_proj for block in transformer.blocks]


def test_plan_sets_cover_a_six_step_grid_and_its_edit_pairs():
  sigmas = [1.0, 0.968, 0.888, 0.75, 0.533, 0.232, 0.0]
  t2i = minimax_h3_adaln_timestep_sets(sigmas)
  edit = minimax_h3_adaln_timestep_sets(sigmas, reference_level=0.999)

  assert t2i == [[1.0 - sigma] for sigma in sigmas[:-1]]
  assert len(edit) == 2 * len(t2i)
  # The reference level sits above every sampling timestep, so the pairs are sorted ascending, which
  # is the order `torch.unique(..., sorted=True)` hands to the transformer.
  for pair, step in zip(edit[len(t2i):], [1.0 - sigma for sigma in sigmas[:-1]]):
    assert pair == sorted([step, 0.999])


def test_hits_are_bit_identical_and_pairs_do_not_collide():
  torch.manual_seed(0)
  transformer = _TinyTransformer()
  tables = _tables(transformer)
  embeddings = adaln_plan_tembeddings(
    transformer,
    minimax_h3_adaln_timestep_sets([1.0, 0.968, 0.888, 0.75, 0.533, 0.232, 0.0],
                                   reference_level=0.999))
  assert all(not temb.requires_grad and temb.grad_fn is None for temb in embeddings)

  expected = [[table(temb) for temb in embeddings] for table in tables]
  plans, count = install_adaln_plan_cache(transformer,
                                          embeddings,
                                          compute_device="cpu",
                                          keep_weights_on="cpu")

  assert count == len(tables)
  assert plans == len(embeddings) * len(tables)
  for table, expected_per_vector in zip(tables, expected):
    for temb, want in zip(embeddings, expected_per_vector):
      got = table(temb)
      assert len(got) == 6
      for chunk, reference in zip(got, want):
        assert chunk.shape == reference.shape
        assert not chunk.requires_grad and chunk.grad_fn is None
        assert torch.equal(chunk, reference), "a memoized table must be bit-identical"
  # A single-row embedding and a two-row one sharing the first value must not share a plan.
  single = embeddings[0]
  pair = torch.cat([single, embeddings[0][:1] * 2.0], dim=0)
  assert tables[0](pair)[0].shape[0] == pair.shape[0] * MINIMAX_H3_MODALITY_NUM


def test_plan_slot_registry_does_not_retain_modulation_modules():
  from cache_dit.offload import adaln_plan as adaln_plan_mod

  transformer = _TinyTransformer(num_blocks=1)
  embeddings = adaln_plan_tembeddings(transformer, [[0.5]])
  install_adaln_plan_cache(transformer, embeddings, compute_device="cpu", keep_weights_on="cpu")
  slot_ids = [int(block.adaln_proj._adaln_slot_id) for block in transformer.blocks]
  module_ref = weakref.ref(transformer.blocks[0].adaln_proj)
  assert all(slot_id in adaln_plan_mod._ADALN_PLAN_SLOTS for slot_id in slot_ids)

  del transformer
  gc.collect()
  assert module_ref() is None
  assert all(slot_id not in adaln_plan_mod._ADALN_PLAN_SLOTS for slot_id in slot_ids)


def test_unannounced_timestep_is_recomputed_not_answered_stale():
  torch.manual_seed(0)
  transformer = _TinyTransformer()
  table = _tables(transformer)[0]
  embeddings = adaln_plan_tembeddings(transformer, [[0.5]])
  install_adaln_plan_cache(transformer, embeddings, compute_device="cpu", keep_weights_on="cpu")

  unseen = adaln_plan_tembeddings(transformer, [[0.25]])[0]
  # The reference has to come from a table that was never patched, i.e. the plain projection.
  reference = MiniMaxH3ImageAdaLayerNormModulation(time_embed_dim=12, hidden_size=4)
  reference.load_state_dict(table.state_dict())
  with torch.no_grad():
    want = reference(unseen)
  got = table(unseen)
  for chunk, expected in zip(got, want):
    assert not chunk.requires_grad and chunk.grad_fn is None
    assert torch.equal(chunk, expected), "a miss must recompute the table, not reuse another one"


def test_grid_matches_the_timesteps_the_scheduler_hands_to_the_transformer():
  """The plan keys are only useful if they equal what `forward` actually receives.

  `before_denoise.MiniMaxH3ImageSetTimestepsStep` rounds every sigma through `t = 1 - sigma` in
  float32 and back through `scheduler.set_timesteps`; a bit of drift there would make every lookup a
  miss, which looks like "the switch does nothing" rather than an error.
  """
  from diffusers import MiniMaxH3Scheduler

  sigmas = [
    1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0
  ]
  scheduler = MiniMaxH3Scheduler(shift_provided_sigmas=False)
  timesteps = torch.tensor([1.0 - sigma for sigma in sigmas[:-1]], dtype=torch.float32)
  scheduler.set_timesteps(sigmas=torch.cat([1.0 - timesteps, torch.zeros(1)]), device="cpu")

  planned = [vector[0] for vector in minimax_h3_adaln_timestep_sets(sigmas)]
  assert len(planned) == len(scheduler.timesteps)
  for handed_to_the_transformer, planned_timestep in zip(scheduler.timesteps.tolist(), planned):
    assert float(handed_to_the_transformer) == planned_timestep


class _SplitFirstBlockHook(ModelHook):
  """Halve the sequence on block 0 so blocks 1..N compile against a smaller shape."""

  def pre_forward(self, module, *args, **kwargs):
    x, temb = args
    return (x[:, :4], temb), kwargs


def test_adaln_plan_cache_does_not_recompile_under_torch_compile(monkeypatch):
  """Compiled repeated blocks with HookRegistry must not recompile on AdaLN cache hits.

  Without `@torch.compiler.disable` on the patched `adaln_proj.forward`, block 0 graph-breaks on
  `tobytes()` and populates `_TembKeyMemo`, then blocks 1..N inline the cache lookup and guard on
  the shared `stats["hits"]` counter, recompiling every block on every step.
  """
  # Raise above the default 8 so an unpatched run keeps recompiling into round 1 instead of
  # saturating during warmup and false-passing the steady-state check.
  monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 64)
  torch._dynamo.reset()
  counters.clear()
  try:
    torch.manual_seed(0)
    transformer = _TinyTransformer(num_blocks=4).eval()
    HookRegistry.check_if_exists_or_initialize(transformer.blocks[0]).register_hook(
      _SplitFirstBlockHook(), "cp0")
    for block in transformer.blocks[1:]:
      HookRegistry.check_if_exists_or_initialize(block).register_hook(ModelHook(), "cp")

    timestep_sets = [[0.0], [0.25]]
    x0 = torch.randn(1, 8, 4)

    def _run(temb: torch.Tensor) -> torch.Tensor:
      hidden = x0
      for block in transformer.blocks:
        hidden = block(hidden, temb)
      return hidden

    with torch.no_grad():
      tembs = adaln_plan_tembeddings(transformer, timestep_sets)
      expected = [_run(temb) for temb in tembs]

      # Match CLI/Ray order: compile repeated blocks first, then patch adaln_proj.forward.
      for block in transformer.blocks:
        block.compile(backend="eager", dynamic=False)
      install_adaln_plan_cache(transformer, tembs, compute_device="cpu", keep_weights_on="cpu")

      # Warmup round compiles the block graphs; the steady-state round must not recompile.
      for values, want in zip(timestep_sets, expected):
        assert torch.equal(_run(adaln_plan_tembeddings(transformer, [values])[0]), want)
      frames_after_warmup = counters["frames"]["total"]
      graphs_after_warmup = counters["stats"]["unique_graphs"]

      for values, want in zip(timestep_sets, expected):
        assert torch.equal(_run(adaln_plan_tembeddings(transformer, [values])[0]), want)
      assert counters["frames"]["total"] == frames_after_warmup
      assert counters["stats"]["unique_graphs"] == graphs_after_warmup
      assert sum(counters["graph_break"].values()) == 0
      assert "_adaln_slot_id" not in transformer.blocks[0].adaln_proj.state_dict()
  finally:
    torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TP DTensor parking requires CUDA")
def test_tp_dtensor_adaln_weights_park_on_cpu_and_recompute_on_miss(tmp_path):
  """TP-sharded `adaln_proj` DTensor weights park on CPU and survive cache hits and misses."""
  import torch.distributed as dist
  from torch.distributed.device_mesh import DeviceMesh
  from torch.distributed.tensor import DTensor, Replicate
  from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module

  store = dist.FileStore(str(tmp_path / "store"), 1)
  dist.init_process_group("nccl", store=store, rank=0, world_size=1)
  try:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    transformer = _TinyTransformer(num_blocks=1).to(device=device, dtype=torch.bfloat16).eval()
    table = transformer.blocks[0].adaln_proj
    parallelize_module(
      transformer.blocks[0],
      DeviceMesh("cuda", [0]),
      {"adaln_proj.linear": ColwiseParallel(output_layouts=Replicate())},
    )
    announced = adaln_plan_tembeddings(transformer, [[0.0]])
    unseen = adaln_plan_tembeddings(transformer, [[0.25]])[0]
    with torch.no_grad():
      refs = [(announced[0], table(announced[0])), (unseen, table(unseen))]

    install_adaln_plan_cache(transformer, announced, compute_device=device, keep_weights_on="cpu")

    assert isinstance(table.linear.weight, DTensor)
    assert table.linear.weight.device.type == table.linear.weight._local_tensor.device.type == "cpu"
    assert table.linear.bias.device.type == table._adaln_slot_id.device.type == "cpu"
    for temb, want in refs:
      for chunk, ref in zip(table(temb), want):
        assert not chunk.requires_grad and chunk.grad_fn is None and torch.equal(chunk, ref)
    assert table.linear.weight.device.type == table._adaln_slot_id.device.type == "cpu"
  finally:
    dist.destroy_process_group()
