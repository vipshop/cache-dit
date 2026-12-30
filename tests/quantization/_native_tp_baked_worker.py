from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

import cache_dit
from cache_dit.distributed.config import force_native_tp_runtime
from cache_dit.distributed.tensor_parallel import parallelize_module
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.presharded import TpPlanCollector
from cache_dit.quantization.presharded import apply_tp_plan
from cache_dit.quantization.serialization import component_checkpoint_dir
from cache_dit.quantization.serialization import load_quantized_component
from cache_dit.quantization.serialization import save_quantized_component


class Toy(nn.Module):

  def __init__(self, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    super().__init__()
    self.proj_c = nn.Linear(256, 256, bias=True, device=device, dtype=dtype)
    self.proj_r = nn.Linear(256, 256, bias=True, device=device, dtype=dtype)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.proj_c(x) + self.proj_r(x)


def main() -> None:
  local_rank = int(os.environ["LOCAL_RANK"])
  world_size = int(os.environ["WORLD_SIZE"])
  root = Path(os.environ["TEST_ROOT"])
  quant_type = os.environ.get("QUANT_TYPE", "float8_per_row")
  device = torch.device(f"cuda:{local_rank}")
  torch.cuda.set_device(device)
  dist.init_process_group("nccl")
  mesh = init_device_mesh("cuda", (world_size, ))
  torch.manual_seed(123)
  model = Toy(device).eval()
  with force_native_tp_runtime():
    collector = TpPlanCollector(model)
    with collector:
      parallelize_module(
        model,
        mesh,
        {
          "proj_c": ColwiseParallel(output_layouts=Replicate()),
          "proj_r": RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate()),
        },
      )
    plan = collector.plan(model, world_size)
  rank_dir = component_checkpoint_dir(root, "transformer", world_size, local_rank)
  exclude = [entry for entry in os.environ.get("EXCLUDE", "").split(",") if entry]
  if quant_type.startswith("svdq"):
    config = QuantizeConfig(
      quant_type=quant_type,
      regional_quantize=False,
      exclude_layers=exclude or None,
      serialize_to=str(rank_dir / f"{quant_type}.safetensors"),
      svdq_kwargs={"quantize_device": "cuda"},
    )
    config._tp_baked_local_shards = True
  else:
    config = QuantizeConfig(backend="cache_dit",
                            quant_type=quant_type,
                            regional_quantize=False,
                            exclude_layers=exclude or None)
  model = cache_dit.quantize(model, config)
  save_quantized_component(model,
                           rank_dir,
                           "transformer",
                           config,
                           tp_plan=plan,
                           allow_tp_shards=True)
  dist.barrier()

  shell = Toy(device).eval()
  from cache_dit.quantization import dispatch as quant_dispatch

  original_quantize = quant_dispatch.quantize

  def _forbid(*_args, **_kwargs):
    raise AssertionError("quantize() must not be called during baked TP load")

  quant_dispatch.quantize = _forbid
  try:
    loaded = load_quantized_component(shell, rank_dir, assign_local=True, tp_rank=local_rank)
    apply_tp_plan(loaded, plan, mesh)
  finally:
    quant_dispatch.quantize = original_quantize
  loaded = loaded.to(device)
  torch.manual_seed(999)
  inputs = torch.randn(2, 5, 256, dtype=torch.bfloat16, device=device) * 0.25
  with torch.no_grad():
    expected = model(inputs)
    actual = loaded(inputs)
  torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
  dist.barrier()
  dist.destroy_process_group()


if __name__ == "__main__":
  main()
