"""Coverage for `ulysses_a2a`: config gates, dispatch, and the head-group QKVO pipeline.

The multi-rank cases compare the pipelined path against the standard Ulysses path with a reference
attention op, so the packing/merge contract is verified bitwise without depending on a specific
attention kernel. The FFPA capability gate is covered by its own sm_120 test.
"""

import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cache_dit.attention.backends import ffpa as ffpa_backend
from cache_dit.attention.backends import register as attn_register
from cache_dit.config_specs import resolve_parallel_params
from cache_dit.distributed.config import ParallelismConfig
from cache_dit.distributed.parallel.config import _ContextParallelConfig
from cache_dit.distributed.parallel.diffusers_bridge import _normalize_parallel_config
from cache_dit.distributed.parallel.ulysses_a2a import (
  _auto_a2a_head_groups,
  _resolve_a2a_head_groups,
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
    "ulysses_a2a": True
  }, "pure Ulysses"),
  ({
    "ulysses_size": 2,
    "ulysses_a2a": True,
    "ulysses_async": True
  }, "mutually exclusive"),
  ({
    "ulysses_size": 2,
    "ulysses_a2a": True,
    "ulysses_anything": True
  }, "ulysses_anything"),
  ({
    "ulysses_size": 2,
    "ulysses_a2a": True,
    "quant_communicate_kwargs": {
      "bits": 8
    }
  }, "quantized communication"),
  ({
    "ulysses_size": 8,
    "ulysses_a2a": True
  }, "CP2 and CP4"),
  ({
    "ulysses_size": 3,
    "ulysses_a2a": True
  }, "CP2 and CP4"),
  ({
    "ulysses_size": 1,
    "ring_size": 2,
    "ulysses_a2a_head_groups": 2
  }, "requires ulysses_a2a=True"),
  ({
    "ulysses_size": 2,
    "ulysses_a2a": True,
    "ulysses_a2a_head_groups": -1
  }, "must be >= 0"),
])
def test_parallelism_config_rejects_incompatible_ulysses_a2a(kwargs, message):
  with pytest.raises(ValueError, match=message):
    ParallelismConfig(**kwargs)


def test_parallelism_config_rejects_ulysses_a2a_with_tensor_parallelism():
  with pytest.raises(ValueError, match="tensor parallelism"):
    ParallelismConfig(ulysses_size=2, tp_size=2, ulysses_a2a=True)


@pytest.mark.parametrize(
  "kwargs, message",
  [
    ({
      "ulysses_degree": 2,
      "ring_degree": 2,
      "ulysses_a2a": True
    }, "pure Ulysses"),
    ({
      "ulysses_degree": 2,
      "ulysses_a2a": True,
      "ulysses_async": True
    }, "mutually exclusive"),
    ({
      "ulysses_degree": 2,
      "ulysses_a2a": True,
      "ulysses_anything": True
    }, "ulysses_anything"),
    ({
      "ulysses_degree": 2,
      "ulysses_a2a": True,
      "quant_communicate_kwargs": {
        "bits": 6
      }
    }, "quantized communication"),
    ({
      "ulysses_degree": 8,
      "ulysses_a2a": True
    }, "CP2 and CP4"),
    ({
      "ulysses_degree": 3,
      "ulysses_a2a": True
    }, "CP2 and CP4"),
    ({
      "ulysses_degree": 2,
      "ulysses_a2a_head_groups": 4
    }, "requires ulysses_a2a=True"),
  ],
)
def test_context_parallel_config_rejects_incompatible_ulysses_a2a(kwargs, message):
  with pytest.raises(ValueError, match=message):
    _ContextParallelConfig(**kwargs)


def test_context_parallel_config_keeps_ulysses_a2a_defaults_off():
  config = _ContextParallelConfig(ulysses_degree=2)
  assert (config.ulysses_a2a, config.ulysses_a2a_head_groups) == (False, 0)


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
  assert _auto_a2a_head_groups(num_local_heads, seq_local, world_size, sm_count) == expected


def test_resolve_head_groups_honors_manual_value_and_rejects_bad_values():
  resolved = _resolve_a2a_head_groups(2,
                                      num_local_heads=8,
                                      seq_local=256,
                                      world_size=2,
                                      device=torch.device("cpu"))
  assert resolved == 2
  with pytest.raises(ValueError, match=r"must be in \[1, 4\]"):
    _resolve_a2a_head_groups(9,
                             num_local_heads=8,
                             seq_local=256,
                             world_size=2,
                             device=torch.device("cpu"))
  with pytest.raises(ValueError, match="must divide the 8 local heads"):
    _resolve_a2a_head_groups(3,
                             num_local_heads=8,
                             seq_local=256,
                             world_size=2,
                             device=torch.device("cpu"))


class _FakeUlyssesAttentionA2A:

  calls = []

  @classmethod
  def apply(cls, *args):
    cls.calls.append(args)
    return "ulysses_a2a"


class _FakeUlyssesAttention:

  calls = []

  @classmethod
  def apply(cls, *args):
    cls.calls.append(args)
    return "ulysses"


def _dispatch(monkeypatch, cp_config):
  monkeypatch.setattr(attn_register, "UlyssesAttentionA2A", _FakeUlyssesAttentionA2A)
  monkeypatch.setattr(attn_register, "UlyssesAttention", _FakeUlyssesAttention)
  _FakeUlyssesAttentionA2A.calls = []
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
  result = _dispatch(monkeypatch, _ContextParallelConfig(ulysses_degree=2, ulysses_a2a=True))
  assert result == "ulysses_a2a"
  assert len(_FakeUlyssesAttentionA2A.calls) == 1
  assert _FakeUlyssesAttention.calls == []


def test_register_keeps_the_standard_ulysses_path_by_default(monkeypatch):
  result = _dispatch(monkeypatch, _ContextParallelConfig(ulysses_degree=2))
  assert result == "ulysses"
  assert len(_FakeUlyssesAttention.calls) == 1
  assert _FakeUlyssesAttentionA2A.calls == []


def _cpu_a2a_config(head_groups: int = 0) -> _ContextParallelConfig:
  return _ContextParallelConfig(
    ulysses_degree=2,
    ulysses_a2a=True,
    ulysses_a2a_head_groups=head_groups,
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
def test_ulysses_a2a_rejects_unsupported_attention_options(kwargs, message):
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
    attn_register.UlyssesAttentionA2A.apply(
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


def test_ulysses_a2a_requires_the_backend_head_group_capability():
  tensor = torch.empty(1, _QUERY_TILE, 8, 32, dtype=torch.bfloat16)
  without_capability = lambda *args, **kwargs: tensor
  with pytest.raises(RuntimeError, match="_a2a_head_group_op"):
    attn_register.UlyssesAttentionA2A.apply(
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
      without_capability,
      lambda *args: None,
      _cpu_a2a_config(),
    )


def test_ffpa_a2a_capability_raises_without_the_kernel(monkeypatch):
  monkeypatch.setattr(ffpa_backend, "ffpa_attn_a2a_func", None)
  tensor = torch.empty(2, 1, _QUERY_TILE, 1, 32, dtype=torch.bfloat16)
  with pytest.raises(RuntimeError, match="ffpa_attn_a2a_func"):
    ffpa_backend._ffpa_a2a_head_group_op(tensor, tensor, tensor, out=None, scale=None)


def test_ffpa_a2a_capability_forwards_to_the_kernel(monkeypatch):
  recorded = {}

  def _kernel(query, key, value, out=None, scale=None):
    recorded.update(shape=tuple(query.shape), out=out, scale=scale)
    return out

  monkeypatch.setattr(ffpa_backend, "ffpa_attn_a2a_func", _kernel)
  plane = torch.empty(2, 1, _QUERY_TILE, 1, 32, dtype=torch.bfloat16)
  out = torch.empty_like(plane)
  result = ffpa_backend._ffpa_a2a_head_group_op(plane, plane, plane, out=out, scale=0.5)
  assert result is out
  assert recorded == {"shape": (2, 1, _QUERY_TILE, 1, 32), "out": out, "scale": 0.5}


def test_ffpa_forward_op_only_publishes_the_capability_when_asked(monkeypatch):
  backend = SimpleNamespace()
  without_capability = ffpa_backend._make_ffpa_forward_op(backend, True)
  assert not hasattr(without_capability, "_a2a_head_group_op")
  with_capability = ffpa_backend._make_ffpa_forward_op(backend, True, a2a_head_group=True)
  assert with_capability._a2a_head_group_op is ffpa_backend._ffpa_a2a_head_group_op


def test_cli_resolves_the_ulysses_a2a_keys():
  _, _, fields = resolve_parallel_params({
    "ulysses": "2",
    "ulysses_a2a": "true",
    "ulysses_a2a_head_groups": "4",
  })
  assert fields["ulysses_a2a"] is True
  assert fields["ulysses_a2a_head_groups"] == 4
  _, _, defaults = resolve_parallel_params({"ulysses": "2"})
  assert defaults.get("ulysses_a2a", False) is False
  assert defaults.get("ulysses_a2a_head_groups", 0) == 0


def test_cli_rejects_a_negative_head_group_count():
  with pytest.raises(ValueError, match="expects an integer >= 0"):
    resolve_parallel_params({"ulysses": "2", "ulysses_a2a_head_groups": "-2"})


def test_launch_config_forwards_the_ulysses_a2a_fields():
  launch = load_launch_config({
    "parallel": {
      "ulysses": 2,
      "ulysses_a2a": True,
      "ulysses_a2a_head_groups": 2,
    },
  })
  assert isinstance(launch, LaunchConfig)
  config = launch._parallelism_config()
  assert (config.ulysses_a2a, config.ulysses_a2a_head_groups) == (True, 2)
  assert "UA2A_G2" in config.strify()


def test_diffusers_bridge_carries_the_ulysses_a2a_fields():
  source = SimpleNamespace(ring_degree=1,
                           ulysses_degree=2,
                           ulysses_a2a=True,
                           ulysses_a2a_head_groups=2)
  config = _normalize_parallel_config(source)
  assert (config.ulysses_a2a, config.ulysses_a2a_head_groups) == (True, 2)


def test_diffusers_bridge_defaults_ulysses_a2a_off():
  config = _normalize_parallel_config(SimpleNamespace(ring_degree=1, ulysses_degree=2))
  assert (config.ulysses_a2a, config.ulysses_a2a_head_groups) == (False, 0)


def test_strify_marks_the_a2a_path():
  assert ParallelismConfig(ulysses_size=2, ulysses_a2a=True).strify() == "Ulysses2_UA2A"
  details = ParallelismConfig(ulysses_size=4, ulysses_a2a=True,
                              ulysses_a2a_head_groups=3).strify(True)
  assert "ulysses_a2a=True" in details
  assert "ulysses_a2a_head_groups=3" in details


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


def _make_a2a_forward_op(recorded_shapes: list, recorded_scales: list):
  """Build a forward op that publishes the reference head-group kernel as a capability."""

  def _a2a_head_group_op(query, key, value, out=None, scale=None):
    recorded_shapes.append(tuple(query.shape))
    recorded_scales.append(scale)
    world_size, batch, seq_local, num_heads, head_dim = query.shape

    def _logical(plane):
      return plane.permute(1, 0, 2, 3, 4).reshape(batch, world_size * seq_local, num_heads,
                                                  head_dim)

    physical = _reference_attention(_logical(query), _logical(key), _logical(value),
                                    scale).reshape(batch, world_size, seq_local, num_heads,
                                                   head_dim).permute(1, 0, 2, 3, 4)
    if out is None:
      return physical.contiguous()
    out.copy_(physical)
    return out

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
    return _reference_attention(query, key, value, scale)

  forward_op._a2a_head_group_op = _a2a_head_group_op
  return forward_op


class _AllToAllCounter:
  """Count every `dist.all_to_all_single` issued inside the wrapped block."""

  def __init__(self):
    self.count = 0

  def __enter__(self):
    self._real = dist.all_to_all_single

    def _counting(*args, **kwargs):
      self.count += 1
      return self._real(*args, **kwargs)

    dist.all_to_all_single = _counting
    return self

  def __exit__(self, *exc_info):
    dist.all_to_all_single = self._real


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
    global_heads = 16
    head_dim = 32
    seq_local = 2 * _QUERY_TILE
    for batch in (1, 2):
      for head_groups in (1, 2, 4):
        a2a_config = _ContextParallelConfig(
          ulysses_degree=world_size,
          ulysses_a2a=True,
          ulysses_a2a_head_groups=head_groups,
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
        a2a_op = _make_a2a_forward_op(recorded_shapes, recorded_scales)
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
            forward_op=a2a_op,
            backward_op=None,
            _cp_config=a2a_config,
          )
        assert counter.count == 2 * head_groups, (
          f"expected {head_groups} QKV and {head_groups} O all-to-all calls, got "
          f"{counter.count}")
        assert len(recorded_shapes) == head_groups
        expected_plane = (world_size, batch, seq_local, global_heads // (world_size * head_groups),
                          head_dim)
        assert all(shape == expected_plane for shape in recorded_shapes), recorded_shapes
        assert all(value == scale for value in recorded_scales)
        assert torch.equal(actual.view(torch.uint16), expected.view(
          torch.uint16)), (f"B={batch} G={head_groups} max_abs="
                           f"{(actual.float() - expected.float()).abs().max().item()}")
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="two CUDA devices are required")
def test_ulysses_a2a_matches_standard_ulysses_bitwise():
  mp.spawn(_worker, args=(2, _free_port()), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4,
                    reason="four CUDA devices are required")
def test_ulysses_a2a_matches_standard_ulysses_bitwise_cp4():
  mp.spawn(_worker, args=(4, _free_port()), nprocs=4, join=True)


def _ffpa_worker(rank: int, world_size: int, port: int) -> None:
  torch.cuda.set_device(rank)
  dist.init_process_group("nccl",
                          init_method=f"tcp://127.0.0.1:{port}",
                          rank=rank,
                          world_size=world_size)
  try:
    mesh = dist.device_mesh.init_device_mesh("cuda", (1, world_size),
                                             mesh_dim_names=("ring", "ulysses"))
    standard = _ContextParallelConfig(ulysses_degree=world_size)
    standard.setup(rank, world_size, torch.device("cuda", rank), mesh)
    for head_dim in (64, 128):
      torch.manual_seed(200 + rank)
      query = torch.randn((2, 256, 16, head_dim), device="cuda", dtype=torch.bfloat16)
      key = torch.randn_like(query)
      value = torch.randn_like(query)
      expected = ffpa_backend._ffpa_attention(query, key, value, _cp_config=standard)
      for head_groups in (2, 4):
        config = _ContextParallelConfig(
          ulysses_degree=world_size,
          ulysses_a2a=True,
          ulysses_a2a_head_groups=head_groups,
        )
        config.setup(rank, world_size, torch.device("cuda", rank), mesh)
        actual = ffpa_backend._ffpa_attention(query, key, value, _cp_config=config)
        assert torch.equal(actual.view(torch.uint16), expected.view(
          torch.uint16)), (f"real FFPA mismatch: D={head_dim} G={head_groups} max_abs="
                           f"{(actual.float() - expected.float()).abs().max().item()}")
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                    reason="two CUDA devices are required")
def test_ffpa_a2a_matches_standard_ulysses_bitwise():
  if torch.cuda.get_device_capability(0)[0] != 12:
    pytest.skip("the FFPA head-group kernel is sm_120 only")
  ffpa_cuda = pytest.importorskip("ffpa_attn.cuda")
  if not ffpa_cuda.CUDA_A2A_AVAILABLE or not {64, 128}.issubset(ffpa_cuda.CUDA_A2A_HEADDIMS):
    pytest.skip("the installed FFPA build lacks the D64/D128 A2A kernels")
  mp.spawn(_ffpa_worker, args=(2, _free_port()), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="CUDA is required to inspect device properties")
def test_ffpa_publishes_the_a2a_capability_on_sm120():
  if ffpa_backend.CUDABackend is None:
    pytest.skip("ffpa-attn is not installed")
  if torch.cuda.get_device_capability(0)[0] != ffpa_backend._SM120_MAJOR:
    pytest.skip("the FFPA head-group kernel is sm_120 only")
  backend = ffpa_backend._build_ffpa_cuda_backend(torch.device("cuda", 0))
  forward_op = ffpa_backend._make_ffpa_forward_op(backend, True, a2a_head_group=True)
  assert callable(forward_op._a2a_head_group_op)
  quantized_op = ffpa_backend._make_ffpa_forward_op(backend, True, a2a_head_group=False)
  assert not hasattr(quantized_op, "_a2a_head_group_op")
