import pytest
import torch

from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization import QuantizationObserverConfig
from cache_dit.quantization.observers import QuantizeObserver


def test_observer_dump_multi_rank_names_and_atomic_write(tmp_path, monkeypatch):
  import json
  import os

  json_path = str(tmp_path / "obs.json")
  obs = QuantizeObserver(QuantizationObserverConfig(enabled=True, json_path=json_path))
  monkeypatch.setattr(obs, "rows", lambda: [{"layer_name": "to_q", "rel_err": 0.25}])

  monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
  monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
  monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)

  for rank in (0, 1):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None, r=rank: r)
    obs2 = QuantizeObserver(QuantizationObserverConfig(enabled=True, json_path=json_path))
    monkeypatch.setattr(obs2, "rows", lambda r=rank: [{"layer_name": f"rank{r}", "rel_err": 0.1}])
    written = obs2.dump()
    expected = str(tmp_path / f"obs.rank{rank}.json")
    assert written == expected
    assert os.path.isfile(expected)
    with open(expected, encoding="utf-8") as f:
      assert json.load(f)[0]["layer_name"] == f"rank{rank}"
    leftovers = [p for p in os.listdir(tmp_path) if p.endswith(".tmp")]
    assert not leftovers

  # Single-rank / non-distributed writes the original path verbatim.
  monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
  single_path = str(tmp_path / "single.json")
  written = obs.dump(single_path)
  assert written == single_path and os.path.isfile(single_path)


class _Block(torch.nn.Module):

  def __init__(self, dim: int = 16):
    super().__init__()
    self.norm1 = torch.nn.Linear(dim, 4 * dim, bias=True)
    self.feed_forward = torch.nn.Sequential(
      torch.nn.Linear(dim, 2 * dim, bias=True),
      torch.nn.GELU(),
      torch.nn.Linear(2 * dim, dim, bias=True),
    )


class _TinyDiT(torch.nn.Module):

  def __init__(self, layers: int = 2, dim: int = 16):
    super().__init__()
    self.single_stream_layers = torch.nn.ModuleList([_Block(dim) for _ in range(layers)])

  def forward(self, x):
    for block in self.single_stream_layers:
      x = block.feed_forward(x) + block.norm1(x)
    return x


class _FakeSVDQLinear(torch.nn.Module):
  """Stand-in for the SVDQuant runtime layer (packed weights, no `weight`)."""

  def __init__(self, dim: int = 16, out_features: int = 64):
    super().__init__()
    self.qweight = torch.nn.Parameter(torch.zeros(dim, dim, dtype=torch.int8), requires_grad=False)
    self.dense = torch.nn.Parameter(torch.zeros(out_features, dim, dtype=torch.bfloat16),
                                    requires_grad=False)
    self.bias = torch.nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16),
                                   requires_grad=False)

  def forward(self, x):
    return torch.nn.functional.linear(x, self.dense, self.bias)


def test_observer_is_off_by_default() -> None:
  config = QuantizeConfig(quant_type="float8_per_row")

  assert config.observer is None
  assert QuantizeObserver(config.observer).enabled is False


def test_observer_requires_explicit_enable() -> None:
  assert QuantizeObserver(QuantizationObserverConfig()).enabled is False
  assert QuantizeObserver(QuantizationObserverConfig(enabled=True)).enabled is True


def test_observer_accepts_dict_from_cli_callers() -> None:
  config = QuantizeConfig(
    quant_type="float8_per_row",
    observer={
      "enabled": True,
      "json_path": ".tmp/tests/observers.json",
      "layer_name_patterns": [r"feed_forward"],
    },
  )

  assert isinstance(config.observer, QuantizationObserverConfig)
  assert config.observer.enabled is True
  assert config.observer.matches("single_stream_layers.0.feed_forward.linear_1")
  assert not config.observer.matches("single_stream_layers.0.norm1.linear")


def test_observer_single_string_pattern_is_normalized() -> None:
  config = QuantizationObserverConfig(enabled=True, layer_name_patterns=r"norm1\.linear$")

  assert config.layer_name_patterns == [r"norm1\.linear$"]
  assert config.matches("single_stream_layers.3.norm1.linear")
  assert not config.matches("single_stream_layers.3.feed_forward.linear_1")


@pytest.mark.parametrize("pattern,expected", [
  (r"feed_forward", True),
  (r"feed_forward\.linear_1$", True),
  (r"^single_stream_layers\.1\.", True),
  (r"linear_[23]$", False),
  (r"double_stream", False),
  (r"feed_forward\.linear_3$", False),
])
def test_observer_regex_matching(pattern: str, expected: bool) -> None:
  config = QuantizationObserverConfig(enabled=True, layer_name_patterns=[pattern])

  assert config.matches("single_stream_layers.1.feed_forward.linear_1") is expected


def test_observer_matches_everything_without_patterns() -> None:
  config = QuantizationObserverConfig(enabled=True)

  assert config.matches("anything.at.all") is True
  assert QuantizationObserverConfig(enabled=True,
                                    layer_name_patterns=[]).matches("anything.at.all") is True


def test_observer_rejects_invalid_regex() -> None:
  with pytest.raises(ValueError, match="invalid layer_name_patterns regex"):
    QuantizationObserverConfig(enabled=True, layer_name_patterns=["[unclosed"])


def test_capture_references_skips_everything_when_disabled() -> None:
  model = _TinyDiT().to(torch.bfloat16)
  observer = QuantizeObserver(QuantizationObserverConfig())

  assert observer.capture_references(model) == {}
  assert QuantizeObserver(None).capture_references(model) == {}


def test_capture_references_honors_regex_filter() -> None:
  model = _TinyDiT().to(torch.bfloat16)
  observer = QuantizeObserver(
    QuantizationObserverConfig(enabled=True, layer_name_patterns=[r"feed_forward"]))

  refs = observer.capture_references(model)

  assert refs
  assert all("feed_forward" in name for name in refs)
  assert not any("norm1" in name for name in refs)
  weight, bias = refs["single_stream_layers.0.feed_forward.0"]
  assert weight.dtype == torch.bfloat16
  assert bias is not None


def test_capture_references_keeps_all_layers_without_filter() -> None:
  model = _TinyDiT().to(torch.bfloat16)
  observer = QuantizeObserver(QuantizationObserverConfig(enabled=True))

  refs = observer.capture_references(model)

  assert len(refs) == 2 * 3


def test_observer_attaches_to_svdq_runtime_layers(tmp_path) -> None:
  out_path = str(tmp_path / "observers_svdq.json")
  observer = QuantizeObserver(
    QuantizationObserverConfig(enabled=True, max_steps=0, json_path=out_path))
  model = _TinyDiT().to(torch.bfloat16)
  refs = observer.capture_references(model)

  # SVDQuant replaces the nn.Linear with a packed runtime layer in place.
  model.single_stream_layers[0].norm1 = _FakeSVDQLinear(16, 64)

  installed = observer.attach(model, refs)

  # Only the replaced (quantized) layer is observed; the remaining float
  # linears are skipped.
  assert installed == 1
  model.single_stream_layers[0].norm1(torch.randn(4, 16, dtype=torch.bfloat16))
  # Dump explicitly so the atexit hook is a no-op and nothing is written into the cwd.
  assert observer.dump() == out_path
  assert (tmp_path / "observers_svdq.json").is_file()


def test_observer_skips_plain_float_linears() -> None:
  observer = QuantizeObserver(QuantizationObserverConfig(enabled=True, max_steps=0))
  model = _TinyDiT().to(torch.bfloat16)
  refs = observer.capture_references(model)

  # Nothing is quantized yet, so no hook must be installed.
  assert observer.attach(model, refs) == 0


def test_observer_rejects_tp_layers(monkeypatch: pytest.MonkeyPatch) -> None:
  from types import SimpleNamespace
  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    ColumnParallelLinear,
    LinearShardSpec,
    TPGroupRuntime,
  )

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  holder = torch.nn.Sequential(
    ColumnParallelLinear(
      torch.nn.Linear(8, 4, dtype=torch.bfloat16),
      TPGroupRuntime(SimpleNamespace(group_name="tp")),
      LinearShardSpec(mode="colwise"),
      ActivationLayout(),
    ))
  with pytest.raises(NotImplementedError, match="QuantizeObserver"):
    QuantizeObserver(QuantizationObserverConfig(enabled=True)).capture_references(holder)


# On CPU-only runners the compiled extension / torchao are unavailable, so QuantizeConfig's
# construction-time platform gate rejects config-only test fixtures. Treat those backends as
# supported on CPU only; real GPU runs always take the passthrough branch.
def _mock_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch

  if torch.cuda.is_available():
    return
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


@pytest.fixture(autouse=True)
def _mock_quant_backend_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  _mock_platform_support(monkeypatch)


# Group-16 Hadamard rotation invariants for low-precision Q/K communication payloads. The probe
# measured no error reduction on post-RoPE DiT Q/K, so no runtime rotation is enabled; these
# pure-math contracts remain the correctness baseline if a group-16 rotation option is added.
def _hadamard16_regular() -> torch.Tensor:
  h4 = torch.tensor(
    [[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]],
    dtype=torch.float64,
  )
  return torch.kron(h4, h4) / 4.0


def _hadamard16_sylvester() -> torch.Tensor:
  h = torch.tensor([[1.0]], dtype=torch.float64)
  while h.shape[0] < 16:
    h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
  return h / 4.0


def _rotate_last_dim_groups(x: torch.Tensor, h16: torch.Tensor) -> torch.Tensor:
  assert x.shape[-1] % 16 == 0
  lead = x.shape[:-1]
  groups = x.shape[-1] // 16
  return torch.matmul(x.reshape(*lead, groups, 16), h16).reshape(*lead, x.shape[-1])


def test_hadamard16_regular_and_sylvester_are_orthonormal() -> None:
  eye = torch.eye(16, dtype=torch.float64)
  ones = torch.ones(16, dtype=torch.float64)
  for h in (_hadamard16_regular(), _hadamard16_sylvester()):
    assert torch.allclose(h @ h.T, eye, atol=1e-6)
    assert torch.allclose(h.T @ h, eye, atol=1e-6)
    assert torch.allclose(h.pow(2).sum(dim=1).sqrt(),
                          torch.ones(16, dtype=torch.float64),
                          atol=1e-12)
    assert torch.allclose(h.pow(2).sum(dim=0).sqrt(),
                          torch.ones(16, dtype=torch.float64),
                          atol=1e-12)
    assert torch.allclose(h.abs(), torch.full_like(h, 0.25), atol=1e-12)
  # The regular Kronecker matrix preserves the mean direction; Sylvester concentrates it.
  assert torch.allclose(_hadamard16_regular() @ ones, ones, atol=1e-12)
  expected_dc = torch.zeros(16, dtype=torch.float64)
  expected_dc[0] = 4.0
  assert torch.allclose(_hadamard16_sylvester() @ ones, expected_dc, atol=1e-12)


def test_hadamard16_group_rotation_preserves_qk_scores() -> None:
  torch.manual_seed(0)
  h_reg = _hadamard16_regular()
  h_syl = _hadamard16_sylvester()
  for shape in ((2, 3, 32), (1, 4, 128)):
    q = torch.randn(*shape, dtype=torch.float64)
    k = torch.randn(*shape, dtype=torch.float64)
    ref = q @ k.transpose(-1, -2)
    for h in (h_reg, h_syl):
      q_rot = _rotate_last_dim_groups(q, h)
      k_rot = _rotate_last_dim_groups(k, h)
      rot = q_rot @ k_rot.transpose(-1, -2)
      assert (rot - ref).norm() / ref.norm() < 1e-5
  # Negative controls: one-sided rotation and a non-unitary scale must break invariance.
  q = torch.randn(2, 3, 128, dtype=torch.float64)
  k = torch.randn(2, 3, 128, dtype=torch.float64)
  ref = q @ k.transpose(-1, -2)
  q_rot = _rotate_last_dim_groups(q, h_reg)
  k_rot = _rotate_last_dim_groups(k, h_reg)
  one_sided = q_rot @ k.transpose(-1, -2)
  scaled = (_rotate_last_dim_groups(q, h_reg / 2.0) @ _rotate_last_dim_groups(
    k, h_reg / 2.0).transpose(-1, -2))
  assert (one_sided - ref).norm() / ref.norm() > 0.1
  assert (scaled - ref).norm() / ref.norm() > 0.1


def test_hadamard16_head_dim_128_group_tiling_is_complete() -> None:
  torch.manual_seed(1)
  h_reg = _hadamard16_regular()
  d = 128
  groups = d // 16
  block_diag = torch.zeros(d, d, dtype=torch.float64)
  for g in range(groups):
    block_diag[g * 16:(g + 1) * 16, g * 16:(g + 1) * 16] = h_reg
  x = torch.randn(3, d, dtype=torch.float64)
  grouped = _rotate_last_dim_groups(x, h_reg)
  assert torch.allclose(grouped, x @ block_diag, atol=1e-10)
  assert torch.allclose(grouped.norm(dim=-1), x.norm(dim=-1), atol=1e-10)
  # Each 16-value group mixes only its own lanes; nothing leaks into neighbouring groups.
  spread = _rotate_last_dim_groups(torch.eye(d, dtype=torch.float64), h_reg)
  for g in range(groups):
    rows = spread[g * 16:(g + 1) * 16]
    if g > 0:
      assert rows[:, :g * 16].abs().max() < 1e-12
    if g < groups - 1:
      assert rows[:, (g + 1) * 16:].abs().max() < 1e-12
    assert torch.allclose(rows[:, g * 16:(g + 1) * 16].abs(),
                          torch.full((16, 16), 0.25, dtype=torch.float64),
                          atol=1e-12)


def test_hadamard16_group_rotation_spreads_outlier_energy() -> None:
  h_reg = _hadamard16_regular()
  torch.manual_seed(2)
  group = torch.randn(16, dtype=torch.float64) * 0.25
  group[0] = 8.0
  rotated = group @ h_reg
  assert torch.allclose(rotated.norm(), group.norm(), atol=1e-10)
  # A spike-dominated group spreads across all 16 lanes and its absmax drops well over 2x.
  assert float(rotated.abs().max()) < 0.5 * float(group.abs().max())
  upper = 8.0 / 4.0 + float(group[1:].abs().sum()) / 4.0
  assert float(rotated.abs().max()) <= upper + 1e-10
  # For a pure single-lane spike: all 16 lanes carry 2.0 and the scale drops exactly 4x.
  spike_only = torch.zeros(16, dtype=torch.float64)
  spike_only[0] = 8.0
  rotated_spike = spike_only @ h_reg
  assert int((rotated_spike.abs() > 1.0).sum()) == 16
  assert torch.allclose(rotated_spike.abs(),
                        torch.full((16, ), 2.0, dtype=torch.float64),
                        atol=1e-10)
  scale_before = spike_only.abs().max() / 6.0
  scale_after = rotated_spike.abs().max() / 6.0
  assert torch.allclose(scale_after * 4.0, scale_before, atol=1e-10)
  # Tiling across D=128 applies the spike spreading to the spike's own group only.
  full = torch.zeros(128, dtype=torch.float64)
  full[3 * 16] = 8.0
  rotated_full = _rotate_last_dim_groups(full, h_reg)
  assert torch.allclose(rotated_full[:3 * 16].abs().max(),
                        torch.tensor(0.0, dtype=torch.float64),
                        atol=1e-12)
  assert torch.allclose(rotated_full[4 * 16:].abs().max(),
                        torch.tensor(0.0, dtype=torch.float64),
                        atol=1e-12)
  assert torch.allclose(rotated_full[3 * 16:4 * 16].abs(),
                        torch.full((16, ), 2.0, dtype=torch.float64),
                        atol=1e-10)


def test_hadamard16_rotating_qk_only_preserves_attention_semantics() -> None:
  torch.manual_seed(3)
  h_reg = _hadamard16_regular()
  q = torch.randn(2, 4, 128, dtype=torch.float64)
  k = torch.randn(2, 4, 128, dtype=torch.float64)
  v = torch.randn(2, 4, 128, dtype=torch.float64)
  scores = q @ k.transpose(-1, -2)
  base_out = scores @ v
  q_rot = _rotate_last_dim_groups(q, h_reg)
  k_rot = _rotate_last_dim_groups(k, h_reg)
  rot_out = (q_rot @ k_rot.transpose(-1, -2)) @ v
  assert torch.allclose(rot_out, base_out, atol=1e-9)
  # Rotating V changes the attention output, so V must stay unrotated.
  v_rot_out = scores @ _rotate_last_dim_groups(v, h_reg)
  assert (v_rot_out - base_out).norm() / base_out.norm() > 1e-2
