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
from cache_dit.distributed.tensor_parallel import ColumnParallelLinear, parallelize_module
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.svdquant.linear import SVDQW4A4Linear
from cache_dit.quantization.svdquant.ptq import _save_quantized_module
from cache_dit.quantization.svdquant.ptq import load_svdq
from cache_dit.quantization.svdquant.quantizer import _quantize_from_smooth_scale


class ToyModule(nn.Module):

  def __init__(self,
               device: torch.device,
               dtype: torch.dtype,
               in_features: int = 256,
               out_features: int = 256) -> None:
    super().__init__()
    self.proj = nn.Linear(in_features, out_features, bias=True, device=device, dtype=dtype)


def main() -> None:
  local_rank = int(os.environ["LOCAL_RANK"])
  world_size = int(os.environ["WORLD_SIZE"])
  checkpoint_path = Path(os.environ["CACHE_DIT_SVDQ_TP_SAVE_LOAD_PATH"])
  quant_type = os.environ.get("CACHE_DIT_SVDQ_TP_TEST_QUANT_TYPE", "svdq_int4_r32")
  tp_mode = os.environ.get("CACHE_DIT_SVDQ_TP_TEST_MODE", "colwise")
  shape = os.environ.get("CACHE_DIT_SVDQ_TP_TEST_SHAPE", "256,256")
  in_features, out_features = (int(value) for value in shape.split(","))

  torch.cuda.set_device(local_rank)
  device = torch.device(f"cuda:{local_rank}")
  dtype = torch.bfloat16

  dist.init_process_group("nccl")
  mesh = init_device_mesh("cuda", (world_size, ))
  style = (ColwiseParallel() if tp_mode == "colwise" else RowwiseParallel(
    input_layouts=Replicate(), output_layouts=Replicate()))

  torch.manual_seed(123)

  model = ToyModule(device, dtype, in_features, out_features).eval()
  parallelize_module(model, mesh, {"proj": style})

  if quant_type.startswith("svdq_fp8"):
    quantized = cache_dit.quantize(
      model,
      QuantizeConfig(
        quant_type=quant_type,
        regional_quantize=False,
        serialize_to=str(checkpoint_path),
        svdq_kwargs={"quantize_device": "cuda"},
      ),
    )
    assert quantized is model
  else:
    assert isinstance(model.proj, ColumnParallelLinear)
    smooth = torch.ones(in_features, device=device, dtype=dtype)
    quantized_layer = _quantize_from_smooth_scale(
      model.proj.linear,
      smooth,
      smooth_scale_orig=smooth,
      rank=32,
      precision="int4",
      torch_dtype=dtype,
      device=device,
    )
    assert isinstance(quantized_layer, SVDQW4A4Linear)
    model.proj.replace_local_linear(quantized_layer)
    writer_rank = _save_quantized_module(
      model,
      serialize_to=str(checkpoint_path),
      quant_type="svdq_int4_r32",
      rank=32,
      precision="int4",
      quantized_layer_names=["proj"],
      svdq_kwargs={"runtime_kernel": "native"},
    )
    if local_rank == 0:
      assert writer_rank
      assert checkpoint_path.is_file()
    else:
      assert not writer_rank

  if local_rank == 0:
    assert checkpoint_path.is_file()
  dist.barrier()

  loaded_model = ToyModule(device, dtype, in_features, out_features).eval()
  parallelize_module(loaded_model, mesh, {"proj": style})
  loaded_model = load_svdq(loaded_model, str(checkpoint_path))
  original_state = model.proj.state_dict()
  loaded_state = loaded_model.proj.state_dict()
  assert set(original_state) == set(loaded_state)
  for key in original_state:
    torch.testing.assert_close(loaded_state[key], original_state[key], rtol=0, atol=0)

  torch.manual_seed(17)
  inputs = torch.randn(2, 5, in_features, dtype=dtype, device=device) * 0.25
  with torch.no_grad():
    expected = model.proj(inputs)
    actual = loaded_model.proj(inputs)
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)

  dist.barrier()
  dist.destroy_process_group()


if __name__ == "__main__":
  main()
