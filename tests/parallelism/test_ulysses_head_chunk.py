"""Coverage for `ulysses_head_chunk`: config gates, dispatch, and the head-group QKVO pipeline.

The multi-rank cases compare the head-chunk path against the standard Ulysses path with a reference
attention op, so the packing/merge contract is verified bitwise without depending on a specific
attention kernel. Real FA2 and FFPA regular APIs have their own vendor-path coverage.
"""

import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc
import torch.multiprocessing as mp

from cache_dit.attention.backends import ffpa as ffpa_backend
from cache_dit.attention.backends import register as attn_register
from cache_dit.config_specs import resolve_parallel_params
from cache_dit.distributed.communicate import head_chunk
from cache_dit.distributed.communicate import primitives
from cache_dit.distributed.config import ParallelismConfig
from cache_dit.distributed.context_parallel import ulysses as ulysses_module
from cache_dit.distributed.context_parallel.config import _ContextParallelConfig
from cache_dit.distributed.context_parallel.diffusers_bridge import _normalize_parallel_config
from cache_dit.distributed.context_parallel.ulysses import (
  _FFPA_FORWARD_OP_NAME,
  _auto_head_chunk_groups,
  _resolve_head_chunk_groups,
)
from cache_dit.launch_config import LaunchConfig, load_launch_config

_QUERY_TILE = 128


def _free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return sock.getsockname()[1]


@pytest.mark.parametrize("kwargs, message", [
  ({
    "ulysses_size": 2,
    "ring_size": 2,
    "ulysses_head_chunk": True
  }, "pure Ulysses"),
  ({
    "ulysses_size": 2,
    "ulysses_head_chunk": True,
    "ulysses_async": True
  }, "mutually exclusive"),
  ({
    "ulysses_size": 8,
    "ulysses_head_chunk": True
  }, "CP2 and CP4"),
  ({
    "ulysses_size": 3,
    "ulysses_head_chunk": True
  }, "CP2 and CP4"),
  ({
    "ulysses_size": 1,
    "ring_size": 2,
    "ulysses_head_chunk_groups": 2
  }, "requires ulysses_head_chunk=True"),
  ({
    "ulysses_size": 2,
    "ulysses_head_chunk": True,
    "ulysses_head_chunk_groups": -1
  }, "must be >= 0"),
])
def test_parallelism_config_rejects_incompatible_ulysses_head_chunk(kwargs, message):
  with pytest.raises(ValueError, match=message):
    ParallelismConfig(**kwargs)


def test_parallelism_config_allows_head_chunk_with_hybrid_tensor_parallelism():
  # Building a hybrid config needs an initialized process group for the 3D mesh, so validate the
  # gate itself: a CP degree plus TP must not be rejected for head chunks.
  config = ParallelismConfig(ulysses_size=2, ulysses_head_chunk=True)
  config.tp_size = 2
  config._validate_ulysses_head_chunk()
  assert config.hybrid_enabled()


def test_parallelism_config_rejects_head_chunk_with_pure_tensor_parallelism():
  with pytest.raises(ValueError, match="requires ulysses_size > 1"):
    ParallelismConfig(tp_size=2, ulysses_head_chunk=True)


@pytest.mark.parametrize("kwargs", [
  {
    "ulysses_size": 2,
    "ulysses_head_chunk": True,
    "ulysses_anything": True
  },
  {
    "ulysses_size": 4,
    "ulysses_head_chunk": True,
    "quant_communicate_kwargs": {
      "bits": 8
    }
  },
  {
    "ulysses_size": 2,
    "ulysses_head_chunk": True,
    "ulysses_head_chunk_groups": 2,
    "ulysses_anything": True,
    "quant_communicate_kwargs": {
      "bits": 4,
      "quant_type": "per_group_16",
      "quantize_k": False
    }
  },
])
def test_parallelism_config_accepts_uaa_and_quantized_communication(kwargs):
  config = ParallelismConfig(**kwargs)
  assert config.ulysses_head_chunk
  assert config.ulysses_anything == bool(kwargs.get("ulysses_anything", False))
  assert "UHC" in config.strify()


@pytest.mark.parametrize(
  "kwargs, message",
  [
    ({
      "ulysses_degree": 2,
      "ring_degree": 2,
      "ulysses_head_chunk": True
    }, "pure Ulysses"),
    ({
      "ulysses_degree": 2,
      "ulysses_head_chunk": True,
      "ulysses_async": True
    }, "mutually exclusive"),
    ({
      "ulysses_degree": 8,
      "ulysses_head_chunk": True
    }, "CP2 and CP4"),
    ({
      "ulysses_degree": 3,
      "ulysses_head_chunk": True
    }, "CP2 and CP4"),
    ({
      "ulysses_degree": 2,
      "ulysses_head_chunk_groups": 4
    }, "requires ulysses_head_chunk=True"),
  ],
)
def test_context_parallel_config_rejects_incompatible_ulysses_head_chunk(kwargs, message):
  with pytest.raises(ValueError, match=message):
    _ContextParallelConfig(**kwargs)


def test_context_parallel_config_keeps_ulysses_head_chunk_defaults_off():
  config = _ContextParallelConfig(ulysses_degree=2)
  assert (config.ulysses_head_chunk, config.ulysses_head_chunk_groups) == (False, 0)


@pytest.mark.parametrize("kwargs", [
  {
    "ulysses_degree": 2,
    "ulysses_head_chunk": True,
    "ulysses_anything": True
  },
  {
    "ulysses_degree": 4,
    "ulysses_head_chunk": True,
    "quant_communicate_kwargs": {
      "bits": 6
    }
  },
  {
    "ulysses_degree": 2,
    "ulysses_head_chunk": True,
    "ulysses_head_chunk_groups": 3,
    "ulysses_anything": True,
    "quant_communicate_kwargs": {
      "bits": 8,
      "quant_type": "per_group_32",
      "quantize_k": True
    }
  },
])
def test_context_parallel_config_accepts_uaa_and_quantized_communication(kwargs):
  config = _ContextParallelConfig(**kwargs)
  assert config.ulysses_head_chunk
  assert config.ulysses_anything == bool(kwargs.get("ulysses_anything", False))


@pytest.mark.parametrize(
  "num_local_heads, seq_local, world_size, sm_count, expected",
  [
    # CP2 / S_LOCAL=4096: 64 query blocks per head, so two concurrent heads -> four groups.
    (12, 4096, 2, 188, 4),
    # CP4 / S_LOCAL=4096: one CTA wave per head -> the smallest head count per group wins.
    (6, 4096, 4, 188, 3),
    # PRO 5000, 4096 global tokens: G4 and G2 respectively preserve the measured optima.
    (12, 2048, 2, 110, 4),
    (6, 1024, 4, 110, 2),
    # At 4608 global tokens, near-full launches leave NCCL fewer than 13 of 110 SMs. The final
    # partial waves of G3 provide enough communication headroom on both CP2 and CP4.
    (12, 2304, 2, 110, 3),
    (6, 1152, 4, 110, 3),
    # The 4-group cap applies even when a larger group count would match the target exactly.
    (24, 2944, 2, 188, 4),
    # A short local sequence targets many heads at once, so grouping cannot help.
    (12, 256, 2, 188, 1),
    # A single local head has no divisor other than one.
    (1, 256, 2, 188, 1),
    # Two candidates tie: the larger group count shortens the pipeline.
    (8, 1920, 2, 188, 2),
  ])
def test_auto_head_groups(num_local_heads, seq_local, world_size, sm_count, expected):
  assert _auto_head_chunk_groups(num_local_heads, seq_local, world_size, sm_count) == expected


def test_resolve_head_groups_honors_manual_value_and_rejects_bad_values():
  resolved = _resolve_head_chunk_groups(2,
                                        num_local_heads=8,
                                        seq_local=256,
                                        world_size=2,
                                        device=torch.device("cpu"))
  assert resolved == 2
  with pytest.raises(ValueError, match=r"must be in \[1, 4\]"):
    _resolve_head_chunk_groups(9,
                               num_local_heads=8,
                               seq_local=256,
                               world_size=2,
                               device=torch.device("cpu"))
  with pytest.raises(ValueError, match="must divide the 8 local heads"):
    _resolve_head_chunk_groups(3,
                               num_local_heads=8,
                               seq_local=256,
                               world_size=2,
                               device=torch.device("cpu"))


def test_auto_grouping_only_chunks_the_measured_paying_back_shapes(monkeypatch):
  properties = SimpleNamespace(multi_processor_count=110, name="NVIDIA RTX PRO 5000")
  monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
  common = dict(num_local_heads=6, seq_local=1152, world_size=4, device=torch.device("cpu"))
  ffpa_name = ffpa_backend._make_ffpa_forward_op(True).__name__
  native_name = "_native_attention_forward_op"
  assert ffpa_name == _FFPA_FORWARD_OP_NAME

  # FFPA CP4 and native CP2 are the measured PRO 5000 B1 cases that pay back above 4096 tokens.
  for name in (native_name, "_flash_attention_forward_op", "_flashinfer_attention_forward_op"):
    assert _resolve_head_chunk_groups(0, forward_op_name=name, **common) == 1
    assert _resolve_head_chunk_groups(0, forward_op_name=name, **common, batch=2) == 1
    assert _resolve_head_chunk_groups(3, forward_op_name=name, **common) == 3

  assert _resolve_head_chunk_groups(0, forward_op_name=ffpa_name, **common) == 3
  assert _resolve_head_chunk_groups(0, **common) == 1
  assert _resolve_head_chunk_groups(0, forward_op_name=ffpa_name, **common, batch=2) == 1

  boundary = dict(common, seq_local=1024)
  assert _resolve_head_chunk_groups(0, forward_op_name=ffpa_name, **boundary) == 1
  boundary["seq_local"] = 1025
  assert _resolve_head_chunk_groups(0, forward_op_name=ffpa_name, **boundary) == 3

  cp2 = dict(common, num_local_heads=12, seq_local=2304, world_size=2)
  assert _resolve_head_chunk_groups(0, forward_op_name=native_name, **cp2) == 3
  assert _resolve_head_chunk_groups(0, forward_op_name=native_name, **cp2, batch=2) == 1
  for name in (ffpa_name, "_flash_attention_forward_op", "_flashinfer_attention_forward_op"):
    assert _resolve_head_chunk_groups(0, forward_op_name=name, **cp2) == 1

  properties.name = "Other CUDA GPU"
  assert _resolve_head_chunk_groups(0, forward_op_name=ffpa_name, **common) == 1
  assert _resolve_head_chunk_groups(0, forward_op_name=native_name, **cp2) == 1


class _FakeUlyssesAttentionHeadChunk:

  calls = []

  @classmethod
  def apply(cls, *args):
    cls.calls.append(args)
    return "ulysses_head_chunk"


class _FakeUlyssesAttention:

  calls = []

  @classmethod
  def apply(cls, *args):
    cls.calls.append(args)
    return "ulysses"


def _dispatch(monkeypatch, cp_config):
  monkeypatch.setattr(attn_register, "UlyssesAttentionHeadChunk", _FakeUlyssesAttentionHeadChunk)
  monkeypatch.setattr(attn_register, "UlyssesAttention", _FakeUlyssesAttention)
  _FakeUlyssesAttentionHeadChunk.calls = []
  _FakeUlyssesAttention.calls = []
  query = torch.empty(1, 4, 8, 32)
  return attn_register._context_parallel_attention(
    query,
    query,
    query,
    None,
    0.0,
    False,
    None,
    False,
    False,
    None,
    forward_op=lambda **kwargs: None,
    backward_op=lambda *args: None,
    _cp_config=cp_config,
  )


def test_register_dispatches_pure_ulysses_to_the_a2a_path(monkeypatch):
  result = _dispatch(monkeypatch, _ContextParallelConfig(ulysses_degree=2, ulysses_head_chunk=True))
  assert result == "ulysses_head_chunk"
  assert len(_FakeUlyssesAttentionHeadChunk.calls) == 1
  assert _FakeUlyssesAttention.calls == []


def test_register_keeps_the_standard_ulysses_path_by_default(monkeypatch):
  result = _dispatch(monkeypatch, _ContextParallelConfig(ulysses_degree=2))
  assert result == "ulysses"
  assert len(_FakeUlyssesAttention.calls) == 1
  assert _FakeUlyssesAttentionHeadChunk.calls == []


def _cpu_a2a_config(head_groups: int = 0) -> _ContextParallelConfig:
  return _ContextParallelConfig(
    ulysses_degree=2,
    ulysses_head_chunk=True,
    ulysses_head_chunk_groups=head_groups,
  )


@pytest.mark.parametrize("kwargs, message", [
  ({
    "attn_mask": torch.zeros(1, 1, 1, 4)
  }, "attn_mask"),
  ({
    "is_causal": True
  }, "causal"),
  ({
    "dropout_p": 0.5
  }, "dropout"),
  ({
    "return_lse": True
  }, "return_lse"),
  ({
    "enable_gqa": True
  }, "dense MHA"),
  ({
    "cp_gqa_strategy": "replicate_kv_sequence"
  }, "CP GQA strategies"),
])
def test_ulysses_head_chunk_rejects_unsupported_attention_options(kwargs, message):
  options = {
    "attn_mask": None,
    "dropout_p": 0.0,
    "is_causal": False,
    "enable_gqa": False,
    "return_lse": False,
    "cp_gqa_strategy": None,
  }
  options.update(kwargs)
  tensor = torch.empty(1, _QUERY_TILE, 8, 32, dtype=torch.bfloat16)
  with pytest.raises(ValueError, match=message):
    attn_register.UlyssesAttentionHeadChunk.apply(
      tensor,
      tensor,
      tensor,
      options["attn_mask"],
      options["dropout_p"],
      options["is_causal"],
      None,
      options["enable_gqa"],
      options["return_lse"],
      options["cp_gqa_strategy"],
      lambda *args, **kwargs: tensor,
      lambda *args: None,
      _cpu_a2a_config(),
    )


def test_ulysses_head_chunk_rejects_cuda_graph_capture(monkeypatch):
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
  tensor = torch.empty(1, _QUERY_TILE, 8, 32, dtype=torch.bfloat16)
  with pytest.raises(RuntimeError, match="CUDA Graph capture"):
    attn_register.UlyssesAttentionHeadChunk.apply(
      tensor,
      tensor,
      tensor,
      None,
      0.0,
      False,
      None,
      False,
      False,
      None,
      lambda *args, **kwargs: tensor,
      lambda *args: None,
      _cpu_a2a_config(),
    )


def test_ffpa_forward_op_has_no_special_head_group_capability():
  forward_op = ffpa_backend._make_ffpa_forward_op(True)
  assert not hasattr(forward_op, "_a2a_head_group_op")


def test_cli_resolves_the_ulysses_head_chunk_keys():
  _, _, fields = resolve_parallel_params({
    "ulysses": "2",
    "ulysses_head_chunk": "true",
    "ulysses_head_chunk_groups": "4",
  })
  assert fields["ulysses_head_chunk"] is True
  assert fields["ulysses_head_chunk_groups"] == 4
  _, _, defaults = resolve_parallel_params({"ulysses": "2"})
  assert defaults.get("ulysses_head_chunk", False) is False
  assert defaults.get("ulysses_head_chunk_groups", 0) == 0


def test_cli_rejects_a_negative_head_group_count():
  with pytest.raises(ValueError, match="expects an integer >= 0"):
    resolve_parallel_params({"ulysses": "2", "ulysses_head_chunk_groups": "-2"})


def test_launch_config_forwards_the_ulysses_head_chunk_fields():
  launch = load_launch_config({
    "parallel": {
      "ulysses": 2,
      "ulysses_head_chunk": True,
      "ulysses_head_chunk_groups": 2,
    },
  })
  assert isinstance(launch, LaunchConfig)
  config = launch._parallelism_config()
  assert (config.ulysses_head_chunk, config.ulysses_head_chunk_groups) == (True, 2)
  assert "UHC_G2" in config.strify()


def test_diffusers_bridge_carries_the_ulysses_head_chunk_fields():
  source = SimpleNamespace(ring_degree=1,
                           ulysses_degree=2,
                           ulysses_head_chunk=True,
                           ulysses_head_chunk_groups=2)
  config = _normalize_parallel_config(source)
  assert (config.ulysses_head_chunk, config.ulysses_head_chunk_groups) == (True, 2)


def test_diffusers_bridge_defaults_ulysses_head_chunk_off():
  config = _normalize_parallel_config(SimpleNamespace(ring_degree=1, ulysses_degree=2))
  assert (config.ulysses_head_chunk, config.ulysses_head_chunk_groups) == (False, 0)


def test_strify_marks_the_a2a_path():
  assert ParallelismConfig(ulysses_size=2, ulysses_head_chunk=True).strify() == "Ulysses2_UHC"
  details = ParallelismConfig(ulysses_size=4, ulysses_head_chunk=True,
                              ulysses_head_chunk_groups=3).strify(True)
  assert "ulysses_head_chunk=True" in details
  assert "ulysses_head_chunk_groups=3" in details


def _reference_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                         scale) -> torch.Tensor:
  """Per-head fp32 attention, independent of how the heads are grouped.

  A grouped kernel sees a different head count per call than the standard path, and cuBLAS /
  SDPA may pick a different reduction order for it. Doing one head at a time keeps every matrix
  product identically shaped, so the two paths can be compared bitwise.

  :param query: Queries shaped ``(B, Nq, H, D)``.
  :param key: Keys shaped ``(B, Nkv, H, D)``.
  :param value: Values shaped ``(B, Nkv, H, D)``.
  :param scale: Pre-softmax scaling; ``None`` selects ``1/sqrt(D)``.
  :returns: Attention output shaped like ``query``.
  """
  if scale is None:
    scale = query.shape[-1] ** -0.5
  out = torch.empty_like(query)
  for batch in range(query.shape[0]):
    for head in range(query.shape[2]):
      scores = torch.matmul(query[batch, :, head, :].float(),
                            key[batch, :, head, :].float().transpose(0, 1)) * scale
      probs = torch.softmax(scores, dim=-1)
      out[batch, :, head, :] = torch.matmul(probs, value[batch, :, head, :].float())
  return out


def _standard_forward_op(
  ctx,
  query,
  key,
  value,
  attn_mask=None,
  dropout_p=0.0,
  is_causal=False,
  scale=None,
  enable_gqa=False,
  return_lse=False,
  _save_ctx=True,
  _cp_config=None,
):
  return _reference_attention(query, key, value, scale)


def _make_recording_forward_op(recorded_shapes: list, recorded_scales: list):
  """Build a regular forward op that records each ordinary NHD head-chunk call."""

  def forward_op(
    ctx,
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
    return_lse=False,
    _save_ctx=True,
    _cp_config=None,
  ):
    recorded_shapes.append(tuple(query.shape))
    recorded_scales.append(scale)
    assert attn_mask is None
    assert dropout_p == 0.0
    assert not is_causal and not enable_gqa and not return_lse
    assert not _save_ctx
    assert _cp_config is not None
    return _reference_attention(query, key, value, scale)

  return forward_op


class _AllToAllCounter:
  """Count every all-to-all issued inside the wrapped block.

  Head chunks use functional collectives so `torch.compile` keeps them in the graph, while the
  legacy primitives call `dist.all_to_all_single`; both are counted here. A traced run takes the
  `_a2a_async` compile branch, which calls `torch.ops._c10d_functional.all_to_all_single`
  directly and would otherwise bypass both counters. That op cannot be monkeypatched: Dynamo
  resolves it through the ``default`` overload, so a plain function breaks fake-tensor tracing.
  The raw branch is therefore counted by wrapping the ``_a2a_async`` name that
  ``communicate.head_chunk`` imported and recording whether it observed a compiling frame.
  """

  def __init__(self):
    self.count = 0
    self.compiling_calls = 0

  def __enter__(self):
    self._real_dist = dist.all_to_all_single
    self._real_fc = fc.all_to_all_single
    self._real_a2a_async = head_chunk._a2a_async

    def _counting_dist(*args, **kwargs):
      self.count += 1
      return self._real_dist(*args, **kwargs)

    def _counting_fc(*args, **kwargs):
      self.count += 1
      return self._real_fc(*args, **kwargs)

    def _counting_a2a_async(*args, **kwargs):
      # `_a2a_async` dispatches to `fc.all_to_all_single` in eager, which `_counting_fc` already
      # counts. While tracing it calls the raw functional op instead, so count it here to keep one
      # tally per collective in both modes.
      if torch.compiler.is_compiling():
        self.count += 1
        self.compiling_calls += 1
      return self._real_a2a_async(*args, **kwargs)

    dist.all_to_all_single = _counting_dist
    fc.all_to_all_single = _counting_fc
    head_chunk._a2a_async = _counting_a2a_async
    return self

  def __exit__(self, *exc_info):
    dist.all_to_all_single = self._real_dist
    fc.all_to_all_single = self._real_fc
    head_chunk._a2a_async = self._real_a2a_async


def _worker(rank: int, world_size: int, port: int) -> None:
  torch.cuda.set_device(rank)
  dist.init_process_group("nccl",
                          init_method=f"tcp://127.0.0.1:{port}",
                          rank=rank,
                          world_size=world_size)
  try:
    mesh = dist.device_mesh.init_device_mesh("cuda", (1, world_size),
                                             mesh_dim_names=("ring", "ulysses"))
    standard_config = _ContextParallelConfig(ulysses_degree=world_size)
    standard_config.setup(rank, world_size, torch.device("cuda", rank), mesh)

    torch.manual_seed(100 + rank)
    cases = [(16, 256, groups, batch, 32) for batch in (1, 2) for groups in (1, 2, 4)]
    cases += [(24, 200, 3, batch, 64) for batch in (1, 2)]
    cases += [(8 if world_size == 2 else 16, 100, 4, 1, 32), (16, 300, 2, 1, 128),
              (16, 256, 0, 1, 64)]
    if world_size == 4:
      cases.append((16, 1152, 0, 1, 64))
    for global_heads, seq_local, head_groups, batch, head_dim in cases:
      a2a_config = _ContextParallelConfig(
        ulysses_degree=world_size,
        ulysses_head_chunk=True,
        ulysses_head_chunk_groups=head_groups,
      )
      a2a_config.setup(rank, world_size, torch.device("cuda", rank), mesh)
      query = torch.randn((batch, seq_local, global_heads, head_dim),
                          device="cuda",
                          dtype=torch.bfloat16)
      key = torch.randn_like(query)
      value = torch.randn_like(query)
      scale = head_dim ** -0.5

      expected = attn_register._context_parallel_attention(
        query,
        key,
        value,
        None,
        0.0,
        False,
        scale,
        False,
        False,
        None,
        forward_op=_standard_forward_op,
        backward_op=None,
        _cp_config=standard_config,
      )
      recorded_shapes = []
      recorded_scales = []
      forward_op = _make_recording_forward_op(recorded_shapes, recorded_scales)
      with _AllToAllCounter() as counter:
        actual = attn_register._context_parallel_attention(
          query,
          key,
          value,
          None,
          0.0,
          False,
          scale,
          False,
          False,
          None,
          forward_op=forward_op,
          backward_op=None,
          _cp_config=a2a_config,
        )
      resolved_head_groups = _resolve_head_chunk_groups(
        head_groups,
        num_local_heads=global_heads // world_size,
        seq_local=seq_local,
        world_size=world_size,
        device=query.device,
        batch=batch,
        forward_op_name=forward_op.__name__,
      )
      expected_calls = 4 if resolved_head_groups == 1 else 2 * resolved_head_groups
      assert counter.count == expected_calls, (
        f"expected {expected_calls} all-to-all calls for G={resolved_head_groups} (G1 runs the "
        f"standard Q/K/V plus O exchange), got {counter.count}")
      assert len(recorded_shapes) == resolved_head_groups
      expected_shape = (batch, world_size * seq_local,
                        global_heads // (world_size * resolved_head_groups), head_dim)
      assert all(shape == expected_shape for shape in recorded_shapes), recorded_shapes
      assert all(value == scale for value in recorded_scales)
      assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16)), (
        f"B={batch} S={seq_local} H={global_heads} D={head_dim} G={head_groups} max_abs="
        f"{(actual.float() - expected.float()).abs().max().item()}")

    query = torch.randn((1, 100, 16, 64), device="cuda", dtype=torch.bfloat16)
    key, value = torch.randn_like(query), torch.randn_like(query)
    expected = attn_register._context_parallel_attention(
      query,
      key,
      value,
      None,
      0.0,
      False,
      None,
      False,
      False,
      None,
      forward_op=_standard_forward_op,
      backward_op=None,
      _cp_config=standard_config,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
      stream_config = _ContextParallelConfig(ulysses_degree=world_size,
                                             ulysses_head_chunk=True,
                                             ulysses_head_chunk_groups=2)
      stream_config.setup(rank, world_size, torch.device("cuda", rank), mesh)
      actual = attn_register._context_parallel_attention(
        query,
        key,
        value,
        None,
        0.0,
        False,
        None,
        False,
        False,
        None,
        forward_op=_standard_forward_op,
        backward_op=None,
        _cp_config=stream_config,
      )
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(actual, expected), "non-default stream result must match standard Ulysses"
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="two CUDA devices are required")
def test_ulysses_head_chunk_matches_standard_ulysses_bitwise():
  mp.spawn(_worker, args=(2, _free_port()), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4,
                    reason="four CUDA devices are required")
def test_ulysses_head_chunk_matches_standard_ulysses_bitwise_cp4():
  mp.spawn(_worker, args=(4, _free_port()), nprocs=4, join=True)


def _ffpa_worker(rank: int, world_size: int, port: int, backend_name: str) -> None:
  torch.cuda.set_device(rank)
  dist.init_process_group("nccl",
                          init_method=f"tcp://127.0.0.1:{port}",
                          rank=rank,
                          world_size=world_size)
  try:
    mesh = dist.device_mesh.init_device_mesh("cuda", (1, world_size),
                                             mesh_dim_names=("ring", "ulysses"))
    backend_fn = getattr(
      ffpa_backend, {
        "ffpa": "_ffpa_attention",
        "ffpa_fp8": "_ffpa_fp8_attention",
        "ffpa_fp8_per_block": "_ffpa_fp8_per_block_attention",
        "ffpa_fp4": "_ffpa_fp4_attention",
      }[backend_name])
    batches = (1, 2) if backend_name in ("ffpa", "ffpa_fp8") else (1, )
    dtypes = (torch.bfloat16, torch.float16) if backend_name == "ffpa" else (torch.bfloat16, )
    quant_sets = [{}]
    if backend_name in ("ffpa", "ffpa_fp8"):
      quant_sets.append({"bits": 8, "quant_type": "per_group_16", "quantize_k": True})
    for quant_kwargs in quant_sets:
      standard = _ContextParallelConfig(ulysses_degree=world_size,
                                        quant_communicate_kwargs=dict(quant_kwargs))
      standard.setup(rank, world_size, torch.device("cuda", rank), mesh)
      for dtype in dtypes:
        if quant_kwargs and dtype is not torch.bfloat16:
          continue
        for batch in batches:
          for head_dim in (64, 128):
            torch.manual_seed(200 + rank)
            query = torch.randn((batch, 256, 16, head_dim), device="cuda", dtype=dtype)
            key = torch.randn_like(query)
            value = torch.randn_like(query)
            expected = backend_fn(query, key, value, _cp_config=standard)
            for head_groups in (0, 2, 4):
              config = _ContextParallelConfig(
                ulysses_degree=world_size,
                ulysses_head_chunk=True,
                ulysses_head_chunk_groups=head_groups,
                quant_communicate_kwargs=dict(quant_kwargs),
              )
              config.setup(rank, world_size, torch.device("cuda", rank), mesh)
              actual = backend_fn(query, key, value, _cp_config=config)
              assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16)), (
                f"backend={backend_name} quant={quant_kwargs} dtype={dtype} B={batch} "
                f"D={head_dim} G={head_groups} "
                f"max_abs={(actual.float() - expected.float()).abs().max().item()}")
    standard = _ContextParallelConfig(ulysses_degree=world_size)
    standard.setup(rank, world_size, torch.device("cuda", rank), mesh)
    if backend_name == "ffpa_fp4":
      torch.manual_seed(300 + rank)
      query = torch.randn((1, 256, 24, 128), device="cuda", dtype=torch.bfloat16)
      key, value = torch.randn_like(query), torch.randn_like(query)
      expected = backend_fn(query, key, value, _cp_config=standard)
      config = _ContextParallelConfig(ulysses_degree=world_size,
                                      ulysses_head_chunk=True,
                                      ulysses_head_chunk_groups=3)
      config.setup(rank, world_size, torch.device("cuda", rank), mesh)
      actual = backend_fn(query, key, value, _cp_config=config)
      assert torch.equal(actual, expected)
  finally:
    dist.destroy_process_group()


def _check_ffpa_device(backend_name: str) -> None:
  pytest.importorskip("ffpa_attn")
  major, minor = torch.cuda.get_device_capability(0)
  if major != 12 and not (major == 8 and minor >= 9):
    pytest.skip("FFPA requires sm_120 or sm_89+")
  if backend_name == "ffpa_fp4" and major != 12:
    pytest.skip("FFPA FP4 requires sm_120")


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="two CUDA devices are required")
@pytest.mark.parametrize("backend_name", ["ffpa", "ffpa_fp8", "ffpa_fp8_per_block", "ffpa_fp4"])
def test_ffpa_regular_backend_matches_standard_ulysses_bitwise_cp2(backend_name):
  _check_ffpa_device(backend_name)
  mp.spawn(_ffpa_worker, args=(2, _free_port(), backend_name), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4,
                    reason="four CUDA devices are required")
@pytest.mark.parametrize("backend_name", ["ffpa", "ffpa_fp8", "ffpa_fp4"])
def test_ffpa_regular_backend_matches_standard_ulysses_bitwise_cp4(backend_name):
  _check_ffpa_device(backend_name)
  mp.spawn(_ffpa_worker, args=(4, _free_port(), backend_name), nprocs=4, join=True)


def _combination_cases(world_size: int):
  """Build the head-chunk x UAA x communication-quantization case matrix."""
  head_dim, batch, base_seq = 64, 1, 96
  global_heads = 16
  local_heads = global_heads // world_size
  quant_sets = [(0, True), (8, True), (8, False), (6, True), (4, True)]
  if torch.cuda.get_device_capability(0)[0] < 10:
    quant_sets = [entry for entry in quant_sets if entry[0] in (0, 8)]
  cases = []
  for head_groups in (0, 1, 2, 4):
    if head_groups and local_heads % head_groups != 0:
      continue
    for bits, quantize_k in quant_sets:
      for uneven in (False, True):
        cases.append(
          (global_heads, base_seq, head_groups, batch, head_dim, bits, quantize_k, uneven))
  return cases


def _combination_worker(rank: int, world_size: int, port: int) -> None:
  torch.cuda.set_device(rank)
  dist.init_process_group("nccl",
                          init_method=f"tcp://127.0.0.1:{port}",
                          rank=rank,
                          world_size=world_size)
  try:
    mesh = dist.device_mesh.init_device_mesh("cuda", (1, world_size),
                                             mesh_dim_names=("ring", "ulysses"))
    bf16_results = {}
    for global_heads, base_seq, head_groups, batch, head_dim, bits, quantize_k, uneven in (
        _combination_cases(world_size)):
      quant_kwargs = ({
        "bits": bits,
        "quant_type": "per_group_16",
        "quantize_k": quantize_k,
      } if bits else {})
      standard_config = _ContextParallelConfig(ulysses_degree=world_size,
                                               ulysses_anything=uneven,
                                               quant_communicate_kwargs=dict(quant_kwargs))
      standard_config.setup(rank, world_size, torch.device("cuda", rank), mesh)
      a2a_config = _ContextParallelConfig(
        ulysses_degree=world_size,
        ulysses_head_chunk=True,
        ulysses_head_chunk_groups=head_groups,
        ulysses_anything=uneven,
        quant_communicate_kwargs=dict(quant_kwargs),
      )
      a2a_config.setup(rank, world_size, torch.device("cuda", rank), mesh)

      torch.manual_seed(400 + rank)
      sizes = [base_seq + (r if uneven else 0) for r in range(world_size)]
      seq_local = sizes[rank]
      query = torch.randn((batch, seq_local, global_heads, head_dim),
                          device="cuda",
                          dtype=torch.bfloat16)
      key = torch.randn_like(query)
      value = torch.randn_like(query)
      scale = head_dim ** -0.5

      expected = attn_register._context_parallel_attention(
        query,
        key,
        value,
        None,
        0.0,
        False,
        scale,
        False,
        False,
        None,
        forward_op=_standard_forward_op,
        backward_op=None,
        _cp_config=standard_config,
      )
      recorded_shapes = []
      actual = attn_register._context_parallel_attention(
        query,
        key,
        value,
        None,
        0.0,
        False,
        scale,
        False,
        False,
        None,
        forward_op=_make_recording_forward_op(recorded_shapes, []),
        backward_op=None,
        _cp_config=a2a_config,
      )
      resolved = head_groups or _resolve_head_chunk_groups(
        0,
        num_local_heads=global_heads // world_size,
        seq_local=sum(sizes) // world_size,
        world_size=world_size,
        device=query.device,
        batch=batch,
        forward_op_name="forward_op",
      )
      label = (f"bits={bits} quantize_k={quantize_k} uneven={uneven} G={head_groups} "
               f"H={global_heads} B={batch} S={seq_local} D={head_dim}")
      assert len(recorded_shapes) == resolved, (label, recorded_shapes)
      expected_shape = (batch, sum(sizes), global_heads // (world_size * resolved), head_dim)
      assert all(shape == expected_shape for shape in recorded_shapes), (label, recorded_shapes)
      assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16)), (
        f"{label} max_abs={(actual.float() - expected.float()).abs().max().item()}")

      key_id = (global_heads, base_seq, head_groups, batch, head_dim, uneven)
      if bits == 0:
        bf16_results[key_id] = actual.clone()
      elif bits == 8 and key_id in bf16_results:
        # Guard against a silent fallback to the bf16 path in both arms: FP8 communication error is
        # deterministic and must change the output.
        assert not torch.equal(actual, bf16_results[key_id]), (
          f"{label}: FP8 communication produced bit-identical output to bf16, so quantization did "
          "not take effect.")

    quant_only = _ContextParallelConfig(ulysses_degree=world_size,
                                        ulysses_head_chunk=True,
                                        quant_communicate_kwargs={
                                          "bits": 8,
                                          "quant_type": "per_group_16"
                                        })
    quant_only.setup(rank, world_size, torch.device("cuda", rank), mesh)
    torch.manual_seed(500 + rank)
    fp16 = torch.randn((1, 64, 16, 64), device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="requires bf16 Q/K/V"):
      attn_register._context_parallel_attention(
        fp16,
        torch.randn_like(fp16),
        torch.randn_like(fp16),
        None,
        0.0,
        False,
        None,
        False,
        False,
        None,
        forward_op=_standard_forward_op,
        backward_op=None,
        _cp_config=quant_only,
      )
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="two CUDA devices are required")
def test_ulysses_head_chunk_combinations_match_standard_ulysses_cp2():
  mp.spawn(_combination_worker, args=(2, _free_port()), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4,
                    reason="four CUDA devices are required")
def test_ulysses_head_chunk_combinations_match_standard_ulysses_cp4():
  mp.spawn(_combination_worker, args=(4, _free_port()), nprocs=4, join=True)


def test_auto_uaa_stays_on_chunked_entry_for_rank_invariant_resolution(monkeypatch):
  config = _ContextParallelConfig(ulysses_degree=2, ulysses_head_chunk=True, ulysses_anything=True)
  query = torch.empty(1, 4, 8, 32)
  assert attn_register._head_chunk_groups_are_chunked(config, lambda: None, query)

  # Uneven post-TP heads (7 % 2 != 0) fall back to standard UAA Ulysses even with attn_mask/GQA,
  # identically on both dispatched and direct UlyssesAttentionHeadChunk.forward entries.
  import types
  from cache_dit.distributed.context_parallel import ulysses as ulysses_mod

  uneven_q = torch.empty(1, 4, 7, 32)
  assert not attn_register._head_chunk_groups_are_chunked(config, lambda: None, uneven_q)
  sentinel = object()
  monkeypatch.setattr(ulysses_mod.UlyssesAttention, "forward",
                      staticmethod(lambda *a, **k: sentinel))
  ctx = types.SimpleNamespace()
  out = ulysses_mod.UlyssesAttentionHeadChunk.forward(ctx, uneven_q, uneven_q, uneven_q,
                                                      torch.ones(1, 1, 4,
                                                                 4), 0.0, False, None, True, False,
                                                      None, lambda *a, **k: None, None, config)
  assert out is sentinel


def test_auto_dispatch_uses_only_rank_invariant_inputs():
  query = torch.empty(1, 2304, 24, 64)

  def native():
    pass

  def ffpa():
    pass

  def flash():
    pass

  native.__name__ = "_native_attention_forward_op"
  ffpa.__name__ = "_ffpa_attention_forward_op"
  flash.__name__ = "_flash_attention_forward_op"
  cp2 = _ContextParallelConfig(ulysses_degree=2, ulysses_head_chunk=True)
  cp4 = _ContextParallelConfig(ulysses_degree=4, ulysses_head_chunk=True)
  assert attn_register._head_chunk_groups_are_chunked(cp2, native, query)
  assert not attn_register._head_chunk_groups_are_chunked(cp4, native, query)
  assert attn_register._head_chunk_groups_are_chunked(cp4, ffpa, query)
  assert not attn_register._head_chunk_groups_are_chunked(cp2, ffpa, query)
  assert not attn_register._head_chunk_groups_are_chunked(cp2, flash, query)


def test_head_chunk_collectives_use_ordered_effects():
  from torch._higher_order_ops.effects import _get_effect
  from torch._library.effects import EffectType

  primitives._ensure_ordered_collective_effects()
  primitives._ensure_ordered_collective_effects()
  assert _get_effect(torch.ops._c10d_functional.all_to_all_single.default) == EffectType.ORDERED
  assert _get_effect(torch.ops._c10d_functional.wait_tensor.default) == EffectType.ORDERED


def test_ordered_collective_effects_support_the_legacy_torch_api(monkeypatch):
  import builtins
  import torch._higher_order_ops.effects as legacy_effects

  registrations = []
  monkeypatch.setattr(primitives, "_ordered_collective_effects_registered", False)
  monkeypatch.delattr(torch.library, "_register_effectful_op", raising=False)
  monkeypatch.setattr(legacy_effects, "_register_effectful_op",
                      lambda op, effect: registrations.append((op, effect)))
  real_import = builtins.__import__

  def legacy_import(name, *args, **kwargs):
    if name == "torch._library.effects":
      raise ImportError("simulated torch<2.10")
    return real_import(name, *args, **kwargs)

  monkeypatch.setattr(builtins, "__import__", legacy_import)
  primitives._ensure_ordered_collective_effects()
  assert [op for op, _ in registrations] == [
    torch.ops._c10d_functional.all_to_all_single.default,
    torch.ops._c10d_functional.wait_tensor.default,
  ]
  assert all(effect == legacy_effects._EffectType.ORDERED for _, effect in registrations)


def test_uaa_explicit_groups_gather_sizes_before_schedule_validation(monkeypatch):
  config = SimpleNamespace(ulysses_head_chunk=True,
                           ulysses_head_chunk_groups=2,
                           ulysses_anything=True,
                           quant_communicate_kwargs={})
  query = torch.empty(1, 3, 4, 8, dtype=torch.bfloat16)
  group = SimpleNamespace(group_name="fake")
  observed = {}
  monkeypatch.setattr(ulysses_module, "_ulysses_process_group", lambda config: group)
  monkeypatch.setattr(ulysses_module, "_validate_head_chunk_qkv", lambda q, k, v, world:
                      (q.shape[0], q.shape[1], q.shape[2], q.shape[3]))
  monkeypatch.setattr(ulysses_module.dist, "get_world_size", lambda group: 2)
  monkeypatch.setattr(ulysses_module, "_gather_size_for_head_chunk", lambda seq, group: [3, 5])
  monkeypatch.setattr(ulysses_module, "_needs_head_chunk_schedule_validation", lambda group: True)

  def resolve(*args, **kwargs):
    observed["schedule_seq"] = kwargs["seq_local"]
    return 2

  def validate(*args):
    observed["local_seq"] = args[3]
    observed["reject_cudagraphs"] = args[-1]

  class FakeComm:

    def __init__(self, config, head_groups, sizes):
      observed["sizes"] = sizes
      observed["head_groups"] = head_groups

    def send_qkv(self, query, key, value):
      return []

    def wait_o(self):
      return "completed"

  monkeypatch.setattr(ulysses_module, "_resolve_head_chunk_groups", resolve)
  monkeypatch.setattr(ulysses_module, "_validate_head_chunk_schedule", validate)
  monkeypatch.setattr(ulysses_module, "_All2AllHeadChunkComm", FakeComm)
  result = ulysses_module.UlyssesAttentionHeadChunk.forward(SimpleNamespace(), query, query, query,
                                                            None, 0.0, False, None, False, False,
                                                            None, lambda: None, None, config)
  assert result == "completed"
  assert observed == {
    "schedule_seq": 4,
    "local_seq": (3, 5),
    "reject_cudagraphs": False,
    "sizes": [3, 5],
    "head_groups": 2,
  }


def test_uaa_head_chunk_reuses_lockstep_cache(monkeypatch):
  calls = [0]

  def fake_gather(seq_local, group):
    calls[0] += 1
    return [seq_local, seq_local + 1]

  monkeypatch.setattr(ulysses_module, "_gather_size_for_head_chunk", fake_gather)
  uaa_cache = [("shape_a", ), {}]
  config = SimpleNamespace(_uaa_cache=uaa_cache, _uaa_slot="transformer_blocks.*.attn")
  group = SimpleNamespace(group_name="fake")

  assert ulysses_module._resolve_head_chunk_uaa_sizes(config, 3, group) == [3, 4]
  assert ulysses_module._resolve_head_chunk_uaa_sizes(config, 3, group) == [3, 4]
  assert calls[0] == 1
  assert uaa_cache[1]["transformer_blocks.*.attn"] == ([3, 4], [3, 4], [3, 4])

  # Disarming the lockstep cache (e.g. remove_parallelism_stats) must resume fresh gathers.
  uaa_cache[0] = None
  assert ulysses_module._resolve_head_chunk_uaa_sizes(config, 3, group) == [3, 4]
  assert calls[0] == 2


def test_uaa_head_chunk_uneven_post_tp_heads_fallback(monkeypatch):
  uneven_q = SimpleNamespace(dim=lambda: 4,
                             shape=(1, 3, 3, 8),
                             dtype=torch.bfloat16,
                             device=SimpleNamespace(type="cuda"))
  even_q = SimpleNamespace(dim=lambda: 4,
                           shape=(1, 3, 4, 8),
                           dtype=torch.bfloat16,
                           device=SimpleNamespace(type="cuda"))
  auto_cfg = _ContextParallelConfig(ulysses_degree=2,
                                    ulysses_anything=True,
                                    ulysses_head_chunk=True)
  explicit_cfg = _ContextParallelConfig(ulysses_degree=2,
                                        ulysses_anything=True,
                                        ulysses_head_chunk=True,
                                        ulysses_head_chunk_groups=2)
  assert attn_register._head_chunk_groups_are_chunked(auto_cfg, lambda: None, uneven_q) is False
  assert attn_register._head_chunk_groups_are_chunked(auto_cfg, lambda: None, even_q) is True
  assert attn_register._head_chunk_groups_are_chunked(explicit_cfg, lambda: None, uneven_q) is True

  group = SimpleNamespace(group_name="fake")
  monkeypatch.setattr(ulysses_module, "_ulysses_process_group", lambda cfg: group)
  monkeypatch.setattr(ulysses_module.dist, "get_world_size", lambda grp: 2)
  delegated = []
  monkeypatch.setattr(ulysses_module.UlyssesAttention, "forward",
                      staticmethod(lambda *args: delegated.append(args[1].shape) or "delegated"))
  res = ulysses_module.UlyssesAttentionHeadChunk.forward(SimpleNamespace(), uneven_q, uneven_q,
                                                         uneven_q, None, 0.0, False, None, False,
                                                         False, None, lambda: None, None, auto_cfg)
  assert res == "delegated" and delegated == [(1, 3, 3, 8)]

  with pytest.raises(ValueError, match="divisible by the Ulysses degree"):
    ulysses_module.UlyssesAttentionHeadChunk.forward(SimpleNamespace(), uneven_q, uneven_q,
                                                     uneven_q, None, 0.0, False, None, False, False,
                                                     None, lambda: None, None, explicit_cfg)


def test_head_chunk_rejects_compiled_cudagraphs_after_eager_validation(monkeypatch, request):
  config = SimpleNamespace(ulysses_head_chunk=True,
                           ulysses_head_chunk_groups=2,
                           ulysses_anything=False,
                           quant_communicate_kwargs={})
  query = torch.empty(1, 4, 4, 8, dtype=torch.bfloat16)
  group = SimpleNamespace(group_name="already_validated_group")
  monkeypatch.setattr(ulysses_module, "_ulysses_process_group", lambda cfg: group)
  monkeypatch.setattr(ulysses_module, "_validate_head_chunk_qkv", lambda q, k, v, world:
                      (q.shape[0], q.shape[1], q.shape[2], q.shape[3]))
  monkeypatch.setattr(ulysses_module.dist, "get_world_size", lambda grp: 2)
  monkeypatch.setattr(ulysses_module, "_resolve_head_chunk_groups", lambda *args, **kwargs: 2)
  monkeypatch.setattr(ulysses_module, "_ensure_ordered_collective_effects", lambda: None)
  monkeypatch.setattr(ulysses_module, "_validated_groups", {group.group_name})
  monkeypatch.setattr(ulysses_module, "_head_chunk_schedule_validated", True)
  monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
  config_patch = torch._inductor.config.patch({"triton.cudagraphs": True})
  config_patch.__enter__()
  request.addfinalizer(lambda: config_patch.__exit__(None, None, None))

  with pytest.raises(RuntimeError, match="CUDA Graph capture"):
    ulysses_module.UlyssesAttentionHeadChunk.forward(SimpleNamespace(), query, query, query, None,
                                                     0.0, False, None, False, False, None,
                                                     lambda: None, None, config)


def _compiled_head_chunk_worker(rank: int, world_size: int, port: int) -> None:
  """Check that a compiled head-chunk forward takes the raw-op branch and matches eager.

  ``_a2a_async`` switches to ``torch.ops._c10d_functional.all_to_all_single`` while tracing, which
  no eager test exercises. Counting the calls that observed a compiling frame proves the branch
  ran, and the comparison proves the deferred ``wait_tensor`` lands where the payload is consumed.
  """
  torch.cuda.set_device(rank)
  dist.init_process_group("nccl",
                          init_method=f"tcp://127.0.0.1:{port}",
                          rank=rank,
                          world_size=world_size)
  try:
    mesh = dist.device_mesh.init_device_mesh("cuda", (1, world_size),
                                             mesh_dim_names=("ring", "ulysses"))
    chunk_config = _ContextParallelConfig(ulysses_degree=world_size,
                                          ulysses_head_chunk=True,
                                          ulysses_head_chunk_groups=2)
    chunk_config.setup(rank, world_size, torch.device("cuda", rank), mesh)

    torch.manual_seed(700 + rank)
    global_heads, seq_local, batch, head_dim = 16, 128, 1, 64
    query = torch.randn((batch, seq_local, global_heads, head_dim),
                        device="cuda",
                        dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    scale = head_dim ** -0.5

    def run(_cp_config):
      return attn_register._context_parallel_attention(
        query,
        key,
        value,
        None,
        0.0,
        False,
        scale,
        False,
        False,
        None,
        forward_op=_standard_forward_op,
        backward_op=None,
        _cp_config=_cp_config,
      )

    eager = run(chunk_config)

    # Not fullgraph: the one-shot schedule check is a `torch.compiler.disable`d call, which
    # fullgraph rejects. Production compiles without fullgraph, so this matches the real path.
    compiled = torch.compile(run)
    with _AllToAllCounter() as counter:
      actual = compiled(chunk_config)

    assert counter.compiling_calls > 0, (
      "no _a2a_async call observed a compiling frame, so the raw _c10d_functional branch never ran")
    assert counter.count == 2 * 2, (f"expected 2G=4 chunked collectives, got {counter.count}")
    # Inductor fuses the reference attention's matmul/softmax chain and reorders its fp32
    # reductions, so a compiled run lands within a bf16 ulp of eager rather than bit-identical. The
    # collectives themselves carry bf16 payloads unchanged, which the eager comparison covers.
    max_abs = (actual.float() - eager.float()).abs().max().item()
    assert max_abs <= 2 * torch.finfo(torch.bfloat16).eps, (
      f"compiled head chunk drifts from eager beyond bf16 rounding, max_abs={max_abs}")
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="two CUDA devices are required")
def test_compiled_head_chunk_matches_eager_and_standard_cp2():
  mp.spawn(_compiled_head_chunk_worker, args=(2, _free_port()), nprocs=2, join=True)
