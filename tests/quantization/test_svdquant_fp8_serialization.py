from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

import cache_dit
from cache_dit import QuantizeConfig
from cache_dit.kernels import cuda_ext_is_available
from cache_dit.quantization.svdquant.wNa8 import SVDQW8A8Linear

requires_fp8_cuda = pytest.mark.skipif(
  not torch.cuda.is_available() or not cuda_ext_is_available()
  or torch.cuda.get_device_capability(0)[0] < 12,
  reason="SVDQ-FP8 execution requires the CUDA extension on sm120+",
)


def _make_model() -> nn.Module:
  torch.manual_seed(17)
  return nn.Sequential(nn.Linear(128, 256, dtype=torch.bfloat16, device="cuda"),
                       nn.Linear(256, 128, dtype=torch.bfloat16, device="cuda"))


def _dq_config(path: Path, rank: int = 32) -> QuantizeConfig:
  return QuantizeConfig(quant_type=f"svdq_fp8_r{rank}_dq",
                        serialize_to=str(path),
                        svdq_kwargs={"smooth_strategy": "weight"})


def _assert_same_weights(quantized: nn.Module, loaded: nn.Module) -> None:
  for quantized_layer, loaded_layer in zip(quantized, loaded, strict=True):
    assert isinstance(loaded_layer, SVDQW8A8Linear)
    quantized_state = quantized_layer.state_dict()
    loaded_state = loaded_layer.state_dict()
    assert quantized_state.keys() == loaded_state.keys()
    for key, value in quantized_state.items():
      assert torch.equal(value.cpu(), loaded_state[key].cpu()), key


@pytest.mark.parametrize("rank", [0, 32, 128])
def test_fp8_state_dict_safetensors_roundtrip(tmp_path: Path, rank: int) -> None:
  torch.manual_seed(0)
  module = SVDQW8A8Linear(130, 192, rank=rank, bias=True)
  with torch.no_grad():
    module.qweight.copy_(torch.randn(module.qweight.shape).to(torch.float8_e4m3fn))
    module.wscales.copy_(torch.rand(module.wscales.shape) + 0.25)
    module.smooth_factor.copy_(torch.rand(module.smooth_factor.shape).bfloat16() + 0.5)
    if rank:
      module.proj_down.copy_(torch.randn(module.proj_down.shape).bfloat16())
      module.proj_up.copy_(torch.randn(module.proj_up.shape).bfloat16())
    module.bias.copy_(torch.randn(module.bias.shape).bfloat16())

  path = tmp_path / "module.safetensors"
  save_file(module.state_dict(), str(path))
  with safe_open(str(path), framework="pt", device="cpu") as handle:
    state = {key: handle.get_tensor(key) for key in handle.keys()}
  restored = SVDQW8A8Linear(130, 192, rank=rank, bias=True)
  restored.load_state_dict(state, strict=True)
  for key, value in module.state_dict().items():
    assert torch.equal(value, restored.state_dict()[key]), key


@pytest.mark.parametrize("tp_gathered", [False, True])
@pytest.mark.parametrize("full_in,full_out", [(256, 512), (5, 4)])
def test_fp8_rowwise_sharding_slices_smooth_factor_by_input(full_in: int, full_out: int,
                                                            tp_gathered: bool) -> None:
  from cache_dit.distributed.tensor_parallel.layers import local_chunk_bounds
  from cache_dit.quantization.svdquant.ptq import _shard_svdq_w8a8_state_dict

  tp_size = 2
  rank = 32
  kp = (full_in + 127) // 128 * 128
  np_ = (full_out + 127) // 128 * 128
  if tp_gathered:
    state = {
      "qweight": torch.zeros(full_out, full_in),
      "wscales": torch.zeros(tp_size, full_out),
      "proj_up": torch.zeros(tp_size, full_out, rank),
      "proj_down": torch.zeros(rank, full_in),
      "smooth_factor": torch.arange(full_in, dtype=torch.float32),
    }
  else:
    state = {
      "qweight": torch.zeros(np_, kp),
      "wscales": torch.zeros(np_),
      "proj_up": torch.zeros(np_, rank),
      "proj_down": torch.zeros(rank, kp),
      "smooth_factor": torch.arange(kp, dtype=torch.float32),
    }

  for tp_rank in range(tp_size):
    start, local_in = local_chunk_bounds(full_in, tp_size, tp_rank)
    local, _ = _shard_svdq_w8a8_state_dict(
      state,
      mode="rowwise",
      tp_size=tp_size,
      tp_rank=tp_rank,
      local_in=local_in,
      local_out=full_out,
      full_in=full_in,
      full_out=full_out,
      tp_gathered=tp_gathered,
      rowwise_outer_bias=False,
    )
    expected = torch.arange(full_in, dtype=torch.float32)[start:start + local_in]
    assert torch.equal(local["smooth_factor"][:local_in], expected)
    assert torch.all(local["smooth_factor"][local_in:] == 1)


def test_fp8_identity_checkpoint_restores_dispatch_metadata(tmp_path: Path) -> None:
  model = nn.Sequential(nn.Linear(64, 64, dtype=torch.bfloat16),
                        nn.Linear(64, 64, dtype=torch.bfloat16))
  fresh_model = copy.deepcopy(model)
  config = QuantizeConfig(quant_type="svdq_fp8_r32_dq",
                          serialize_to=str(tmp_path / "identity"),
                          svdq_kwargs={
                            "smooth_strategy": "identity",
                            "quantize_device": "cpu"
                          })
  quantized = cache_dit.quantize(model, config)
  assert all(layer._identity_smooth for layer in quantized)
  loaded = cache_dit.load(fresh_model, str(tmp_path / "identity"))
  assert all(layer._identity_smooth for layer in loaded)


def test_fp8_cpu_public_api_checkpoint_roundtrip(tmp_path: Path) -> None:
  model = nn.Sequential(nn.Linear(130, 192, bias=False, dtype=torch.bfloat16),
                        nn.Linear(192, 130, dtype=torch.bfloat16))
  fresh_model = copy.deepcopy(model)
  config = QuantizeConfig(quant_type="svdq_fp8_r32_dq",
                          serialize_to=str(tmp_path / "cpu"),
                          svdq_kwargs={
                            "smooth_strategy": "weight",
                            "quantize_device": "cpu"
                          })
  quantized = cache_dit.quantize(model, config)
  loaded = cache_dit.load(fresh_model, str(tmp_path / "cpu"))
  _assert_same_weights(quantized, loaded)
  assert loaded[0].bias is None
  assert loaded[1].bias is not None
  assert loaded[0].in_features == 130 and loaded[0].out_features == 192
  assert cache_dit.quantize(loaded, config) is loaded


def test_fp8_ptq_skips_unobserved_layers_in_checkpoint(tmp_path: Path) -> None:
  model = nn.Sequential(nn.Linear(64, 128, dtype=torch.bfloat16),
                        nn.Linear(128, 64, dtype=torch.bfloat16))
  fresh_model = copy.deepcopy(model)

  def calibrate_fn(module: nn.Module) -> None:
    module[0](torch.randn(2, 64, dtype=torch.bfloat16))

  config = QuantizeConfig(quant_type="svdq_fp8_r32",
                          calibrate_fn=calibrate_fn,
                          serialize_to=str(tmp_path / "partial"),
                          svdq_kwargs={"quantize_device": "cpu"})
  quantized = cache_dit.quantize(model, config)
  assert isinstance(quantized[0], SVDQW8A8Linear)
  assert isinstance(quantized[1], nn.Linear)
  assert quantized._svdq_quantized_layers == ("0", )

  loaded = cache_dit.load(fresh_model, str(tmp_path / "partial"))
  assert isinstance(loaded[0], SVDQW8A8Linear)
  assert isinstance(loaded[1], nn.Linear)
  assert loaded._svdq_quantized_layers == ("0", )
  for key, value in quantized[0].state_dict().items():
    assert torch.equal(value, loaded[0].state_dict()[key]), key


def test_fp8_quantize_rejects_non_fp8_svdq_config() -> None:
  from cache_dit.quantization.svdquant.wNa8 import _quantize_svdq_w8a8
  from cache_dit.quantization.svdquant.wNaN import _quantize_svdq_wNaN

  with pytest.raises(ValueError, match="requires an svdq_fp8"):
    _quantize_svdq_wNaN(
      nn.Linear(64, 64, dtype=torch.bfloat16),
      QuantizeConfig(quant_type="svdq_int4_r32_dq"),
      _quantize_svdq_w8a8,
      "fp8",
    )


def test_w8a8_rejects_int8_source_weights() -> None:
  from cache_dit.quantization.svdquant.wNa8 import _quantize_svdq_w8a8

  linear = nn.Linear(8, 8, dtype=torch.bfloat16)
  linear.weight = nn.Parameter(torch.ones((8, 8), dtype=torch.int8), requires_grad=False)
  with pytest.raises(ValueError, match="W8A8 does not support INT8"):
    _quantize_svdq_w8a8(linear)


def test_fp8_converter_rejects_non_bf16_before_loading(tmp_path: Path) -> None:
  from cache_dit.quantization.converter import entrypoint

  with pytest.raises(SystemExit):
    entrypoint([
      "--model-path", "unused", "--save-dir",
      str(tmp_path), "--quant-type", "svdq-fp8-r32-dq", "--torch-dtype", "float16"
    ])


def test_svdq_fp8_tp_layer_quantize_and_serialize_all_families(tmp_path: Path, monkeypatch) -> None:
  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import (
    ActivationLayout,
    LinearShardSpec,
    RowParallelLinear,
    TPGroupRuntime,
  )
  from cache_dit.quantization.svdquant.wNa8 import SVDQW8A8Linear

  from types import SimpleNamespace

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  rt = TPGroupRuntime(SimpleNamespace(group_name="tp"))
  orig_inner = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
  model = nn.Sequential(
    RowParallelLinear(orig_inner, rt, LinearShardSpec(mode="rowwise"),
                      ActivationLayout("shard_last", "replicate")))

  # Non-FP8 A8 families now quantize native TP layers in place as well.
  from unittest.mock import patch

  from cache_dit.distributed.context_parallel.hooks import HookRegistry, ModelHook
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.svdquant.wNaN import _quantize_svdq_wNaN
  from cache_dit.quantization.svdquant.wNa8 import SVDQW4A8Linear

  with patch.object(QuantizeBackend, "is_supported", return_value=True):
    w4a8_model = cache_dit.quantize(
      copy.deepcopy(model),
      QuantizeConfig(quant_type="svdq_w4a8_r32_dq",
                     backend="cache_dit",
                     serialize_to=str(tmp_path / "tp_w4a8"),
                     svdq_kwargs={"quantize_device": "cpu"}),
    )
  assert (tmp_path / "tp_w4a8" / "svdq_w4a8_r32_dq.safetensors").is_file()
  w4a8_layer = w4a8_model[0]
  assert isinstance(w4a8_layer, RowParallelLinear)
  assert isinstance(w4a8_layer.linear, SVDQW4A8Linear)
  assert w4a8_layer.linear.in_features == 64 and w4a8_layer.linear.out_features == 64

  # SVDQ-FP8 accepts TP layers and serializes a TP checkpoint.
  quantized = cache_dit.quantize(
    model,
    QuantizeConfig(
      quant_type="svdq_fp8_r32_dq",
      serialize_to=str(tmp_path / "tp"),
      svdq_kwargs={"quantize_device": "cpu"},
    ),
  )
  assert (tmp_path / "tp" / "svdq_fp8_r32_dq.safetensors").is_file()
  assert (tmp_path / "tp" / "quant_config.json").is_file()
  tp_layer = quantized[0]
  assert isinstance(tp_layer, RowParallelLinear) and isinstance(tp_layer.linear, SVDQW8A8Linear)
  assert tp_layer.linear.in_features == 64 and tp_layer.linear.out_features == 64
  assert not tp_layer.is_overlap_active()
  with patch.object(torch.Tensor, "is_cuda", property(lambda _self: True)):
    spec = tp_layer.linear.tp_overlap_spec("all_reduce")
    assert spec is not None and (spec.n_pad, spec.k_pad, spec.mode) == (128, 128, "svdq_w8a8")

  # Non-TP leaf quantization preserves HookRegistry entries.
  hook_mod = nn.Module()
  hook_mod.proj_out = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
  HookRegistry.check_if_exists_or_initialize(hook_mod.proj_out).register_hook(
    ModelHook(), "cp_keep")
  _quantize_svdq_wNaN(
    hook_mod,
    QuantizeConfig(quant_type="svdq_fp8_r32_dq", backend="cache_dit", regional_quantize=False),
    lambda lin, *_a, **_kw: nn.Linear(lin.in_features, lin.out_features, bias=False),
    precision="fp8",
  )
  assert HookRegistry.check_if_exists_or_initialize(
    hook_mod.proj_out).get_hook("cp_keep") is not None


def _make_fake_rowwise_dtensor_cls():
  from types import SimpleNamespace

  mesh = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 0, get_group=lambda: None)
  placement = SimpleNamespace(
    is_shard=lambda dim=None: True if dim is None else dim == 1,
    is_replicate=lambda: False,
  )

  class _FakeDTensor:

    def __init__(self, tensor: torch.Tensor) -> None:
      self._tensor = tensor
      self.device_mesh = mesh
      self.placements = (placement, )
      self.dtype = tensor.dtype
      self.device = tensor.device

    def to_local(self) -> torch.Tensor:
      return self._tensor

  return _FakeDTensor


def test_svdq_fp8_dtensor_tp_shard_and_serialize_rejection(tmp_path: Path, monkeypatch) -> None:
  import torch.distributed.tensor as dtensor_mod

  from cache_dit.quantization.shard import TpShardLinearMixin
  from cache_dit.quantization.svdquant.dtensor import SVDQW8A8ShardLinear

  fake_dtensor_cls = _make_fake_rowwise_dtensor_cls()
  monkeypatch.setattr(dtensor_mod, "DTensor", fake_dtensor_cls)

  model = nn.Sequential(nn.Linear(128, 64, bias=False, dtype=torch.bfloat16))
  orig_linear = model[0]
  orig_linear._parameters["weight"] = fake_dtensor_cls(  # type: ignore[assignment]
    torch.randn(64, 64, dtype=torch.bfloat16))

  quantized = cache_dit.quantize(
    model,
    QuantizeConfig(
      quant_type="svdq_fp8_r32_dq",
      serialize_to=str(tmp_path / "tp"),
      svdq_kwargs={"quantize_device": "cpu"},
    ),
  )
  assert (tmp_path / "tp" / "svdq_fp8_r32_dq.safetensors").is_file()
  layer = quantized[0]
  assert isinstance(layer, SVDQW8A8ShardLinear) and isinstance(layer, TpShardLinearMixin)
  assert layer.in_features == 64 and layer.out_features == 64
  assert layer._cache_dit_tp_spec.is_rowwise and not layer.is_tp_overlap_active()
  overlap_spec = layer.tp_overlap_spec("all_reduce")
  assert (overlap_spec.n_pad, overlap_spec.k_pad, overlap_spec.mode,
          overlap_spec.collective) == (128, 128, "svdq_w8a8", "all_reduce")


@requires_fp8_cuda
@pytest.mark.parametrize("rank", [32, 64, 128])
@pytest.mark.parametrize("load_kind", ["checkpoint", "directory", "config"])
def test_fp8_dq_checkpoint_roundtrip(tmp_path: Path, rank: int, load_kind: str) -> None:
  model = _make_model()
  fresh_model = copy.deepcopy(model)
  config = _dq_config(tmp_path / f"r{rank}", rank)
  quantized = cache_dit.quantize(model, config)
  checkpoint_path = Path(config.serialize_to)
  assert checkpoint_path.name == f"svdq_fp8_r{rank}_dq.safetensors"
  assert checkpoint_path.is_file()
  assert (checkpoint_path.parent / "quant_config.json").is_file()

  with safe_open(str(checkpoint_path), framework="pt", device="cpu") as handle:
    payload = json.loads(handle.metadata()["cache_dit_svdq_ptq"])
  assert payload["precision"] == "fp8"
  assert payload["quant_type"] == config.quant_type
  assert payload["rank"] == rank
  assert payload["quantized_layer_names"] == ["0", "1"]

  load_arg = config if load_kind == "config" else str(checkpoint_path if load_kind ==
                                                      "checkpoint" else checkpoint_path.parent)
  loaded = cache_dit.load(fresh_model, load_arg)
  _assert_same_weights(quantized, loaded)
  assert loaded._is_quantized
  assert loaded._quantize_type == config.quant_type
  assert loaded._svdq_checkpoint_path == str(checkpoint_path)

  x = torch.randn(3, 19, 128, device="cuda", dtype=torch.bfloat16)
  with torch.inference_mode():
    expected = quantized(x)
    actual = loaded(x)
  torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


@requires_fp8_cuda
def test_fp8_ptq_checkpoint_roundtrip(tmp_path: Path) -> None:
  model = _make_model()
  fresh_model = copy.deepcopy(model)
  samples = [torch.randn(2, 8, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)]

  def calibrate_fn(module: nn.Module) -> None:
    with torch.inference_mode():
      for sample in samples:
        module(sample)

  config = QuantizeConfig(quant_type="svdq_fp8_r64",
                          calibrate_fn=calibrate_fn,
                          serialize_to=str(tmp_path / "ptq"))
  quantized = cache_dit.quantize(model, config)
  loaded = cache_dit.load(fresh_model, str(tmp_path / "ptq"))
  _assert_same_weights(quantized, loaded)
  assert not torch.all(quantized[0].smooth_factor[:128] == 1)

  with torch.inference_mode():
    expected = quantized(samples[0])
    actual = loaded(samples[0])
  torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


@requires_fp8_cuda
def test_fp8_root_linear_checkpoint_roundtrip(tmp_path: Path) -> None:
  model = nn.Linear(128, 128, dtype=torch.bfloat16, device="cuda")
  fresh_model = copy.deepcopy(model)
  config = _dq_config(tmp_path / "root")
  quantized = cache_dit.quantize(model, config)
  loaded = cache_dit.load(fresh_model, config.serialize_to)
  assert isinstance(loaded, SVDQW8A8Linear)
  assert loaded._is_quantized
  for key, value in quantized.state_dict().items():
    assert torch.equal(value.cpu(), loaded.state_dict()[key].cpu()), key


@requires_fp8_cuda
def test_fp8_checkpoint_rejects_mismatched_precision(tmp_path: Path) -> None:
  config = _dq_config(tmp_path / "source")
  cache_dit.quantize(_make_model(), config)
  with safe_open(config.serialize_to, framework="pt", device="cpu") as handle:
    tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    metadata = handle.metadata()
  payload = json.loads(metadata["cache_dit_svdq_ptq"])
  payload["precision"] = "int4"
  metadata["cache_dit_svdq_ptq"] = json.dumps(payload)
  bad_path = tmp_path / "bad" / Path(config.serialize_to).name
  bad_path.parent.mkdir()
  save_file(tensors, str(bad_path), metadata=metadata)

  with pytest.raises(ValueError, match="expected 'fp8'"):
    cache_dit.load(_make_model(), str(bad_path))


@requires_fp8_cuda
def test_fp8_loaded_model_compiles_fullgraph(tmp_path: Path) -> None:
  config = _dq_config(tmp_path / "compile")
  cache_dit.quantize(_make_model(), config)
  loaded = cache_dit.load(_make_model(), str(tmp_path / "compile"))
  compiled = torch.compile(loaded, fullgraph=True)
  x = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
  with torch.inference_mode():
    expected = loaded(x)
    actual = compiled(x)
  torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2
                    or torch.cuda.get_device_capability()[0] < 12 or not cuda_ext_is_available(),
                    reason="SVDQ-FP8 TP save/load roundtrip requires two sm120 GPUs")
@pytest.mark.parametrize("mode", ["colwise", "rowwise"])
def test_svdq_fp8_tp_save_load_roundtrip_two_ranks(tmp_path: Path, mode: str) -> None:
  repo_root = Path(__file__).resolve().parents[2]
  torchrun = Path(sys.executable).with_name("torchrun")
  if not torchrun.is_file():
    pytest.skip("The current interpreter's torchrun binary is unavailable.")
  visible = os.getenv("CACHE_DIT_SVDQ_TP_TEST_CUDA_VISIBLE_DEVICES", "0,1")
  if len([device for device in visible.split(",") if device.strip()]) < 2:
    pytest.skip("SVDQ-FP8 TP save/load roundtrip requires two visible devices.")
  checkpoint = tmp_path / "svdq_fp8_r32_dq.safetensors"
  env = os.environ.copy()
  env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root}"
  env["CUDA_VISIBLE_DEVICES"] = visible
  env["CACHE_DIT_SVDQ_TP_SAVE_LOAD_PATH"] = str(checkpoint)
  env["CACHE_DIT_SVDQ_TP_TEST_QUANT_TYPE"] = "svdq_fp8_r32_dq"
  env["CACHE_DIT_SVDQ_TP_TEST_MODE"] = mode
  env["CACHE_DIT_SVDQ_TP_TEST_SHAPE"] = "300,300"
  completed = subprocess.run(
    [
      str(torchrun),
      "--nproc_per_node=2",
      str(repo_root / "tests" / "quantization" / "_svdq_tp_save_load_worker.py"),
    ],
    cwd=repo_root,
    env=env,
    capture_output=True,
    text=True,
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert checkpoint.is_file()
  assert (tmp_path / "quant_config.json").is_file()
