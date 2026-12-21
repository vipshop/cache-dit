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

from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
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

  def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
    temb = self.time_embedder(
      self.time_proj(timesteps).to(self.time_embedder.linear_1.weight.dtype))
    for block in self.blocks:
      x = block(x, temb)
    return x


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


def test_plan_cache_does_not_retain_modulation_modules():
  from cache_dit.offload import adaln_plan as adaln_plan_mod

  transformer = _TinyTransformer(num_blocks=1)
  embeddings = adaln_plan_tembeddings(transformer, [[0.5]])
  install_adaln_plan_cache(transformer, embeddings, compute_device="cpu", keep_weights_on="cpu")
  table = transformer.blocks[0].adaln_proj
  module_ref = weakref.ref(table)
  ctx_ref = weakref.ref(table._adaln_plan_ctx)
  assert not hasattr(adaln_plan_mod, "_ADALN_PLAN_SLOTS")
  assert "_adaln_bank_1" not in table.state_dict()
  assert "_adaln_active_idx" not in table.state_dict()
  assert "_adaln_known_tembs_1" not in transformer.time_embedder.state_dict()

  del table, transformer
  gc.collect()
  assert module_ref() is None and ctx_ref() is None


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


def test_adaln_plan_cache_does_not_recompile_under_torch_compile():
  """Compiled repeated blocks with HookRegistry must not recompile on AdaLN cache hits.

  Without `@torch.compiler.disable` on the patched `adaln_proj.forward`, block 0 graph-breaks on
  `tobytes()` and populates `_TembKeyMemo`, then blocks 1..N inline the cache lookup and guard on
  the shared `stats["hits"]` counter, recompiling every block on every step.
  """
  # Raise above the default 8 so an unpatched run keeps recompiling into round 1 instead of
  # saturating during warmup and false-passing the steady-state check.
  config_patch = torch._dynamo.config.patch(recompile_limit=64)
  config_patch.__enter__()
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
      state_keys = set(transformer.state_dict())
      assert not any("_adaln_" in key for key in state_keys)
  finally:
    config_patch.__exit__(None, None, None)
    torch._dynamo.reset()


def test_adaln_plan_compile_fullgraph_graph_break_nan_and_reinstall():
  """Verify fullgraph=True NaN sentinel, fullgraph=False breaks, and idempotent reinstall."""

  class _BreakTr(_TinyTransformer):

    @torch.compiler.disable
    def _break(self, x: torch.Tensor) -> torch.Tensor:
      return x

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
      temb = self.time_embedder(
        self.time_proj(timesteps).to(self.time_embedder.linear_1.weight.dtype))
      x = self._break(self.blocks[0](x, temb))
      for block in self.blocks[1:]:
        x = block(x, temb)
      return x

  t_steps = [[0.0], [0.25], [0.75]]
  x0 = torch.randn(1, 4, 4)
  for cls, fullgraph in ((_TinyTransformer, True), (_BreakTr, False)):
    torch._dynamo.reset()
    counters.clear()
    try:
      torch.manual_seed(0)
      tr = cls(num_blocks=3).eval()
      with torch.no_grad():
        expected = [tr(x0, torch.tensor(step)) for step in t_steps]
        tembs = adaln_plan_tembeddings(tr, t_steps)
        compiled = (torch.compile(tr, fullgraph=True, backend="eager", dynamic=False)
                    if fullgraph else tr)
        if not fullgraph:
          tr.compile(fullgraph=False, backend="eager", dynamic=False)
        install_adaln_plan_cache(compiled, tembs, compute_device="cpu", keep_weights_on="cpu")
        for step, want in zip(t_steps, expected):
          assert torch.equal(compiled(x0, torch.tensor(step)), want)
        if fullgraph:
          assert tr.blocks[0].adaln_proj._adaln_plan_ctx.compiled_lookup is True
          assert sum(counters["graph_break"].values()) == 0
          assert counters["stats"]["unique_graphs"] == 1
          assert torch.isnan(compiled(x0, torch.tensor([0.33]))).all()
          # Only time_embedder owns _adaln_known_tembs_*; full-graph compile emits 1 isclose.
          assert hasattr(tr.time_embedder, "_adaln_known_tembs_1")
          assert not any(hasattr(b.adaln_proj, "_adaln_known_tembs_1") for b in tr.blocks)
          isclose_counts = []

          def _count_isclose(gm, _example_inputs):
            isclose_counts.append(
              sum("isclose" in str(n.target) for n in gm.graph.nodes if n.op == "call_function"))
            return gm.forward

          torch._dynamo.reset()
          spy_compiled = torch.compile(tr, fullgraph=True, backend=_count_isclose, dynamic=False)
          assert torch.equal(spy_compiled(x0, torch.tensor(t_steps[0])), expected[0])
          assert isclose_counts == [1]
        else:
          frames = counters["frames"]["total"]
          for step, want in zip(t_steps, expected):
            assert torch.equal(compiled(x0, torch.tensor(step)), want)
          assert counters["frames"]["total"] == frames
          assert not torch.equal(expected[0], expected[-1])
    finally:
      torch._dynamo.reset()

  # Second install drops stale num_rows and active_idx buffers and does not leak eager temb.
  torch.manual_seed(1)
  reinstall_tr = _TinyTransformer(num_blocks=2).eval()
  with torch.no_grad():
    unseen = adaln_plan_tembeddings(reinstall_tr, [[0.25]])[0]
    want_miss = reinstall_tr.blocks[0].adaln_proj(unseen)
    for steps in ([[0.0], [0.0, 0.999]], [[0.5]]):
      install_adaln_plan_cache(reinstall_tr,
                               adaln_plan_tembeddings(reinstall_tr, steps),
                               compute_device="cpu",
                               keep_weights_on="cpu")
    table = reinstall_tr.blocks[0].adaln_proj
    assert not hasattr(table, "_adaln_bank_2")
    assert not hasattr(reinstall_tr.time_embedder, "_adaln_known_tembs_2")
    assert all(torch.equal(g, w) for g, w in zip(table(unseen), want_miss))
    ephemeral_temb = adaln_plan_tembeddings(reinstall_tr, [[0.5]])[0]
    temb_ref = weakref.ref(ephemeral_temb)
    _ = table(ephemeral_temb)
    del ephemeral_temb
    gc.collect()
    assert temb_ref() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="AdaLN CUDA Graph replay requires CUDA")
def test_adaln_plan_single_cuda_graph_multistep_replay():
  """Single shared CUDA Graph selects per-step GPU bank rows with 0 cudagraph skips."""
  torch._dynamo.reset()
  counters.clear()
  try:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    tr = _TinyTransformer(num_blocks=4).to(device=device, dtype=torch.bfloat16).eval()
    tr.time_embedder.float()
    t_steps = [[0.0], [0.25], [0.5], [0.9]]
    x0 = torch.randn(1, 4, 4, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
      eager_ref = [tr(x0, torch.tensor(s, device=device)).clone() for s in t_steps]
      tembs = adaln_plan_tembeddings(tr, t_steps)
      compiled = torch.compile(tr,
                               fullgraph=True,
                               dynamic=False,
                               options={
                                 "triton.cudagraphs": True,
                                 "deterministic": True
                               })
      install_adaln_plan_cache(compiled, tembs, compute_device=device, keep_weights_on="cpu")
      first_outs = [compiled(x0, torch.tensor(s, device=device)).clone() for s in t_steps]
      second_outs = [compiled(x0, torch.tensor(s, device=device)).clone() for s in t_steps]
      for g1, g2, ref in zip(first_outs, second_outs, eager_ref):
        assert torch.equal(g1, g2)
        torch.testing.assert_close(g2, ref, rtol=2e-2, atol=2e-3)
      assert not torch.equal(second_outs[0], second_outs[-1])
      assert sum(counters["graph_break"].values()) == 0
      assert counters["inductor"]["cudagraph_skips"] == 0
      assert all(b.adaln_proj.linear.weight.device.type == "cpu" for b in tr.blocks)
      assert torch.isnan(compiled(x0, torch.tensor([0.33], device=device))).all()
  finally:
    torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TP AdaLN parking requires CUDA")
def test_tp_adaln_weights_park_on_cpu_and_recompute_on_miss(tmp_path):
  """TP-sharded `adaln_proj` weights park on CPU and survive cache hits and misses."""
  import torch.distributed as dist
  from torch.distributed.device_mesh import DeviceMesh
  from torch.distributed.tensor import Replicate
  from torch.distributed.tensor.parallel import ColwiseParallel

  from cache_dit.distributed.tensor_parallel import ColumnParallelLinear, parallelize_module

  dist.init_process_group("nccl",
                          store=dist.FileStore(str(tmp_path / "store"), 1),
                          rank=0,
                          world_size=1)
  try:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    tr = _TinyTransformer(num_blocks=1).to(device=device, dtype=torch.bfloat16).eval()
    table = tr.blocks[0].adaln_proj
    parallelize_module(tr.blocks[0], DeviceMesh("cuda", [0]),
                       {"adaln_proj.linear": ColwiseParallel(output_layouts=Replicate())})
    announced = adaln_plan_tembeddings(tr, [[0.0]])
    unseen = adaln_plan_tembeddings(tr, [[0.25]])[0]
    with torch.no_grad():
      refs = [(announced[0], table(announced[0])), (unseen, table(unseen))]
    install_adaln_plan_cache(tr, announced, compute_device=device, keep_weights_on="cpu")

    assert isinstance(table.linear, ColumnParallelLinear)
    assert type(table.linear.linear.weight) is nn.Parameter
    assert table.linear.linear.weight.device.type == table.linear.linear.bias.device.type == "cpu"
    assert table._adaln_bank_1.device.type == table._adaln_active_idx.device.type == "cuda"
    for temb, want in refs:
      assert all(not c.requires_grad and c.grad_fn is None and torch.equal(c, r)
                 for c, r in zip(table(temb), want))
    assert table.linear.linear.weight.device.type == "cpu"
  finally:
    dist.destroy_process_group()


def test_adaln_plan_empty_cache_uses_current_platform(monkeypatch):
  """Parking off an accelerator clears cache via current_platform (supports NPU and CUDA)."""
  from types import SimpleNamespace

  from cache_dit.offload import adaln_plan as adaln_plan_mod

  table = MiniMaxH3ImageAdaLayerNormModulation(time_embed_dim=12, hidden_size=4)
  table.to = lambda *_a, **_kw: table
  root = nn.Module()
  root.adaln_proj = table
  cleared: list[str] = []
  monkeypatch.setattr(
    adaln_plan_mod,
    "current_platform",
    SimpleNamespace(
      device_type="privateuseone",
      is_accelerator_available=lambda: True,
      empty_cache=lambda: cleared.append("npu"),
    ),
  )
  monkeypatch.setattr(
    torch.cuda,
    "empty_cache",
    lambda: (_ for _ in ()).throw(AssertionError("must not call torch.cuda.empty_cache on NPU")),
  )
  install_adaln_plan_cache(root, [torch.zeros(1, 12)],
                           compute_device="privateuseone:0",
                           keep_weights_on="cpu")
  assert cleared == ["npu"]
