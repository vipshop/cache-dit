"""Repro/regression coverage for stale auto-precision plan provenance after TP re-sharding."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_config():
  from cache_dit.quantization import QuantizeConfig

  return QuantizeConfig(quant_type="nvfp4",
                        backend="cache_dit",
                        regional_quantize=False,
                        exclude_layers=[],
                        auto_precision={
                          "policy": "fixed_role",
                          "high_quant_type": "float8_per_row",
                          "budget_ratio": 0.3,
                        })


def _tiny_flux2(device: str = "cuda") -> nn.Module:
  from diffusers import Flux2Transformer2DModel

  torch.manual_seed(0)
  return Flux2Transformer2DModel(
    patch_size=1,
    in_channels=32,
    out_channels=32,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=8,
    num_attention_heads=4,
    joint_attention_dim=32,
    axes_dims_rope=(2, 2, 2, 2),
  ).to(device=device, dtype=torch.bfloat16).eval()


def _flux2_inputs(device: str) -> dict:
  generator = torch.Generator().manual_seed(3)
  return {
    "hidden_states":
    torch.randn(1, 8, 32, generator=generator, dtype=torch.bfloat16).to(device),
    "encoder_hidden_states":
    torch.randn(1, 8, 32, generator=generator, dtype=torch.bfloat16).to(device),
    "timestep":
    torch.tensor([1.0], dtype=torch.bfloat16, device=device),
    "img_ids":
    torch.zeros(8, 4, dtype=torch.bfloat16, device=device),
    "txt_ids":
    torch.zeros(8, 4, dtype=torch.bfloat16, device=device),
    "guidance":
    torch.tensor([1.0], dtype=torch.bfloat16, device=device),
    "return_dict":
    False,
  }


def _state_hash(module: nn.Module) -> str:
  digest = hashlib.sha256()
  for name, tensor in sorted(module.state_dict().items()):
    value = tensor.detach().cpu().contiguous()
    digest.update(name.encode("utf-8"))
    digest.update(str(value.dtype).encode("utf-8"))
    digest.update(str(tuple(value.shape)).encode("utf-8"))
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
  return digest.hexdigest()


def _free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return int(sock.getsockname()[1])


@pytest.fixture(autouse=True)
def _native_backend_supported(monkeypatch: pytest.MonkeyPatch) -> None:
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


def _identity_planner():
  from cache_dit.distributed.transformers.register import TensorParallelismPlanner

  class _IdentityPlanner(TensorParallelismPlanner):

    def _apply(self, transformer, parallelism_config, **kwargs):
      del parallelism_config, kwargs
      return transformer, []

  return _IdentityPlanner()


def _make_quantized_transformer(*, with_plan: bool = True, with_result: bool = True) -> nn.Module:
  from cache_dit.quantization import QuantizeConfig

  transformer = nn.Module()
  transformer.proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
  transformer._is_quantized = True
  transformer._quantize_config = QuantizeConfig(backend="cache_dit",
                                                quant_type="nvfp4",
                                                regional_quantize=False,
                                                exclude_layers=[])
  transformer._fp8_quantized_layers = ("proj", )
  if with_plan:
    transformer._auto_precision_plan = {"format_version": 1, "topology": {"world_size": 1}}
  if with_result:
    transformer._auto_precision_result = {"policy": "fixed_role"}
  return transformer


def _spy_register_info(monkeypatch: pytest.MonkeyPatch) -> list[str]:
  import cache_dit.distributed.transformers.register as register_mod

  messages: list[str] = []

  def _spy(msg, *args, **kwargs):
    del kwargs
    messages.append(msg % args if args else str(msg))

  monkeypatch.setattr(register_mod.logger, "info", _spy)
  return messages


def test_native_runtime_tp_reshard_drops_stale_auto_precision_provenance(
    monkeypatch: pytest.MonkeyPatch) -> None:
  import cache_dit.quantization.shard as shard_mod
  from cache_dit.distributed import ParallelismConfig
  from cache_dit.distributed.config import force_native_tp_runtime

  calls: list[str] = []

  def _dequantize(module):
    del module
    calls.append("dequantize")
    return 1

  def _requantize(module):
    calls.append("requantize")
    module._is_quantized = True
    return 1

  monkeypatch.setattr(shard_mod, "dequantize_native_weights", _dequantize)
  monkeypatch.setattr(shard_mod, "requantize_native_shards", _requantize)
  messages = _spy_register_info(monkeypatch)
  transformer = _make_quantized_transformer()
  config = transformer._quantize_config
  with force_native_tp_runtime():
    _identity_planner().apply(transformer, ParallelismConfig(tp_size=2))
  assert calls == ["dequantize", "requantize"]
  assert not hasattr(transformer, "_auto_precision_plan")
  assert not hasattr(transformer, "_auto_precision_result")
  assert transformer._is_quantized is True
  assert transformer._quantize_config is config
  assert transformer._fp8_quantized_layers == ("proj", )
  assert isinstance(transformer.proj, nn.Linear)
  assert len(messages) == 1
  assert "_auto_precision_plan" in messages[0] and "_auto_precision_result" in messages[0]
  assert "Flux" not in messages[0] and "Module" in messages[0]


def test_legacy_runtime_tp_reshard_drops_stale_auto_precision_provenance(
    monkeypatch: pytest.MonkeyPatch) -> None:
  import cache_dit.quantization.native_shard as native_shard_mod
  from cache_dit.distributed import ParallelismConfig

  calls: list[str] = []

  def _dequantize(module):
    del module
    calls.append("dequantize")
    return 1

  def _requantize(module):
    calls.append("requantize")
    module._is_quantized = True
    return 1

  monkeypatch.setattr(native_shard_mod, "dequantize_native_weights", _dequantize)
  monkeypatch.setattr(native_shard_mod, "requantize_native_shards", _requantize)
  messages = _spy_register_info(monkeypatch)
  transformer = _make_quantized_transformer()
  _identity_planner().apply(transformer, ParallelismConfig(tp_size=2))
  assert calls == ["dequantize", "requantize"]
  assert not hasattr(transformer, "_auto_precision_plan")
  assert not hasattr(transformer, "_auto_precision_result")
  assert transformer._is_quantized is True
  assert transformer._quantize_config.quant_type == "nvfp4"
  assert len(messages) == 1


def test_tp_reshard_cleanup_is_noop_without_auto_plan_and_skips_empty_reshard(
    monkeypatch: pytest.MonkeyPatch) -> None:
  import cache_dit.quantization.shard as shard_mod
  from cache_dit.distributed import ParallelismConfig
  from cache_dit.distributed.config import force_native_tp_runtime

  calls: list[str] = []
  replayed = 0

  def _dequantize(module):
    del module
    calls.append("dequantize")
    return replayed

  def _requantize(module):
    calls.append("requantize")
    module._is_quantized = True
    return 1

  monkeypatch.setattr(shard_mod, "dequantize_native_weights", _dequantize)
  monkeypatch.setattr(shard_mod, "requantize_native_shards", _requantize)
  messages = _spy_register_info(monkeypatch)
  plain = _make_quantized_transformer(with_plan=False, with_result=False)
  replayed = 1
  with force_native_tp_runtime():
    _identity_planner().apply(plain, ParallelismConfig(tp_size=2))
  assert not hasattr(plain, "_auto_precision_plan")
  assert not hasattr(plain, "_auto_precision_result")
  assert messages == []

  result_only = _make_quantized_transformer(with_plan=False, with_result=True)
  with force_native_tp_runtime():
    _identity_planner().apply(result_only, ParallelismConfig(tp_size=2))
  assert not hasattr(result_only, "_auto_precision_result")
  assert len(messages) == 1
  assert "_auto_precision_result" in messages[0]
  assert "_auto_precision_plan" not in messages[0]

  messages.clear()
  calls.clear()
  replayed = 0
  unsharded = _make_quantized_transformer()
  with force_native_tp_runtime():
    _identity_planner().apply(unsharded, ParallelismConfig(tp_size=2))
  assert calls == ["dequantize"]
  assert unsharded._auto_precision_plan is not None
  assert unsharded._auto_precision_result is not None
  assert messages == []


def _worker_run(root: Path) -> None:
  import torch.distributed as dist
  from cache_dit.caching import enable_cache
  from cache_dit.distributed import ParallelismConfig
  from cache_dit.distributed.config import force_native_tp_runtime
  from cache_dit.distributed.tensor_parallel import ColumnParallelLinear, RowParallelLinear
  from cache_dit.quantization import quantize
  from cache_dit.quantization.presharded import TpPlanCollector
  from cache_dit.quantization.serialization import load_quantized_component
  from cache_dit.quantization.serialization import save_quantized_component

  local_rank = int(os.environ["LOCAL_RANK"])
  torch.cuda.set_device(local_rank)
  device = f"cuda:{local_rank}"
  dist.init_process_group("nccl")
  rank = dist.get_rank()
  config = _make_config()
  model = _tiny_flux2(device)
  quantize(model, config)
  plan = model._auto_precision_plan
  assert plan["topology"] == {"world_size": 2}
  unsharded = root / "ckpt_world2_unsharded"
  if rank == 0:
    if unsharded.exists():
      shutil.rmtree(unsharded)
    save_quantized_component(model, unsharded, "transformer", config)
  dist.barrier()
  shell = _tiny_flux2(device)
  loaded = load_quantized_component(shell, unsharded)
  assert getattr(loaded, "_auto_precision_plan", None) is not None
  with force_native_tp_runtime(), TpPlanCollector(loaded) as collector:
    enable_cache(loaded, parallelism_config=ParallelismConfig(tp_size=2))
  tp_plan = collector.plan(loaded, 2)
  assert not hasattr(loaded, "_auto_precision_plan")
  assert not hasattr(loaded, "_auto_precision_result")
  assert getattr(loaded, "_is_quantized", False) is True
  assert any(
    isinstance(module, (ColumnParallelLinear, RowParallelLinear)) for module in loaded.modules())
  assert len(tp_plan.get("layers", {})) > 0
  inputs = _flux2_inputs(device)
  with torch.no_grad():
    reference = loaded(**inputs)[0].detach().clone()
  rank_dir = root / f"ckpt_tp2_rank{rank}"
  if rank_dir.exists():
    shutil.rmtree(rank_dir)
  manifest_path = save_quantized_component(
    loaded,
    rank_dir,
    "transformer",
    config,
    tp_plan=tp_plan,
    allow_tp_shards=True,
  )
  manifest = json.loads(Path(manifest_path).read_text())
  assert "auto_precision" not in manifest
  assert manifest["tp_plan"]["tp_size"] == 2
  torch.save(reference.cpu(), root / f"ref_out_{rank}.pt")
  (root / f"ref_state_{rank}.json").write_text(json.dumps({
    "hash": _state_hash(loaded),
    "tp_plan": tp_plan,
  }),
                                               encoding="utf-8")
  if rank == 0:
    (root / "manifest_rank0.json").write_text(json.dumps({"keys": sorted(manifest.keys())}),
                                              encoding="utf-8")
  dist.barrier()
  dist.destroy_process_group()


def _worker_reload(root: Path) -> None:
  import torch.distributed as dist
  from torch.distributed.device_mesh import init_device_mesh
  from cache_dit.quantization.presharded import apply_tp_plan
  from cache_dit.quantization.serialization import load_quantized_component

  local_rank = int(os.environ["LOCAL_RANK"])
  torch.cuda.set_device(local_rank)
  device = f"cuda:{local_rank}"
  dist.init_process_group("nccl")
  rank = dist.get_rank()
  metadata = json.loads((root / "ref_state_0.json").read_text())
  tp_plan = metadata["tp_plan"]
  shell = _tiny_flux2(device)
  loaded = load_quantized_component(shell,
                                    root / f"ckpt_tp2_rank{rank}",
                                    assign_local=True,
                                    tp_rank=rank)
  assert not hasattr(loaded, "_auto_precision_plan")
  assert not hasattr(loaded, "_auto_precision_result")
  mesh = init_device_mesh("cuda", (2, ))
  apply_tp_plan(loaded, tp_plan, mesh)
  loaded = loaded.to(device).eval()
  inputs = _flux2_inputs(device)
  with torch.no_grad():
    output = loaded(**inputs)[0].detach().cpu()
  reference = torch.load(root / f"ref_out_{rank}.pt", map_location="cpu", weights_only=True)
  max_abs_diff = float((output.float() - reference.float()).abs().max())
  denom = max(float(reference.float().norm()), 1e-12)
  rel_l2 = float((output.float() - reference.float()).norm()) / denom
  assert torch.isfinite(output).all()
  loaded_hash = _state_hash(loaded)
  saved_hash = json.loads((root / f"ref_state_{rank}.json").read_text())["hash"]
  (root / f"reload_metrics_{rank}.json").write_text(json.dumps({
    "max_abs_diff":
    max_abs_diff,
    "rel_l2":
    rel_l2,
    "exact_output":
    bool(torch.equal(output, reference)),
    "state_hash_equal":
    loaded_hash == saved_hash,
  }),
                                                    encoding="utf-8")
  torch.testing.assert_close(output, reference, rtol=1e-2, atol=1e-2)
  dist.barrier()
  dist.destroy_process_group()


def _worker_main() -> None:
  stage = os.environ["Q15_STAGE"]
  root = Path(os.environ["Q15_ROOT"])
  if stage == "run":
    _worker_run(root)
  elif stage == "reload":
    _worker_reload(root)
  else:
    raise ValueError(f"Unknown Q15_STAGE {stage!r}")


_TWO_SM120 = (torch.cuda.is_available() and torch.cuda.device_count() >= 2
              and all(torch.cuda.get_device_capability(index)[0] == 12 for index in range(2)))


@pytest.mark.skipif(not _TWO_SM120, reason="TP2 repro needs two sm120 CUDA devices")
def test_tp2_reshard_drops_stale_plan_and_reloads(tmp_path: Path) -> None:
  torchrun = Path(sys.executable).with_name("torchrun")
  assert torchrun.is_file(), torchrun
  env = os.environ.copy()
  env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
  env["Q15_ROOT"] = str(tmp_path)
  script = str(Path(__file__).resolve())
  for stage in ("run", "reload"):
    env["Q15_STAGE"] = stage
    completed = subprocess.run(
      [
        str(torchrun),
        "--nproc_per_node=2",
        f"--master_port={_free_port()}",
        script,
      ],
      cwd=str(REPO_ROOT),
      env=env,
      capture_output=True,
      text=True,
      timeout=300,
    )
    assert completed.returncode == 0, completed.stdout[-4000:] + "\n" + completed.stderr[-4000:]
  manifest = json.loads((tmp_path / "manifest_rank0.json").read_text())
  assert "auto_precision" not in manifest["keys"]
  for rank in (0, 1):
    metrics = json.loads((tmp_path / f"reload_metrics_{rank}.json").read_text())
    assert metrics["max_abs_diff"] <= 1e-2 and metrics["rel_l2"] <= 1e-2


if __name__ == "__main__":
  _worker_main()
