import pytest
import torch

from cache_dit.kernels import cuda_ext_is_available
from cache_dit.kernels.ulysses import ulysses_fN_o_permute_dequant
from cache_dit.kernels.ulysses import ulysses_fN_o_permute_quant
from cache_dit.kernels.ulysses import ulysses_fN_per_token_dequant
from cache_dit.kernels.ulysses import ulysses_fN_per_token_quant


@pytest.mark.parametrize("bits,quant_max", [(6, 7.5), (8, 448.0)], ids=["fp6", "fp8"])
@pytest.mark.parametrize("group_size", [0, 16, 32])
@pytest.mark.parametrize("permute", [False, True], ids=["per-token", "o-permute"])
def test_ulysses_o_scale_matches_bf16_reference(bits: int, quant_max: float, group_size: int,
                                                permute: bool) -> None:
  if not torch.cuda.is_available() or not cuda_ext_is_available():
    pytest.skip("CUDA and the cache-dit CUDA extension are required.")
  if bits == 6 and torch.cuda.get_device_capability(0)[0] < 10:
    pytest.skip("FP6 E2M3 communication requires native sm100+ conversion support.")

  partitions, sequence, heads, head_size = 2, 256, 8, 128
  group_width = group_size or head_size
  groups = head_size // group_width
  # Vary the BF16 scale bytes across rows and groups. Every input maps to a signed max code.
  amax = 1 + torch.arange(sequence * heads * groups, device="cuda").remainder(23).float() / 8
  amax = amax.reshape(1, sequence, heads, groups)
  x = amax.to(torch.bfloat16).repeat_interleave(group_width, dim=-1)
  x[..., 1::2].neg_()

  scale = (amax / quant_max).to(torch.bfloat16)
  scale_bytes = scale.view(torch.uint8)
  expected = (scale.float() * quant_max).to(torch.bfloat16).repeat_interleave(group_width, dim=-1)
  expected[..., 1::2].neg_()

  payload_bytes = head_size * bits // 8
  scale_end = payload_bytes + groups * 2
  packed_width = (scale_end + 3) // 4 * 4
  if permute:
    packet = ulysses_fN_o_permute_quant(x, partitions, packed_width, group_size, bits=bits)
    actual = ulysses_fN_o_permute_dequant(packet.flatten(0, 1), head_size, group_size, bits=bits)
    scale_bytes = scale_bytes.unflatten(1, (partitions, -1)).permute(1, 3, 0, 2, 4)
    expected = expected.unflatten(1, (partitions, -1)).permute(0, 2, 1, 3, 4).flatten(2, 3)
  else:
    packet = ulysses_fN_per_token_quant(x, packed_width, group_size, bits=bits)
    actual = ulysses_fN_per_token_dequant(packet, head_size, group_size, bits=bits)

  torch.testing.assert_close(packet.view(torch.uint8)[..., payload_bytes:scale_end],
                             scale_bytes,
                             rtol=0,
                             atol=0)
  torch.testing.assert_close(actual.view(torch.uint16), expected.view(torch.uint16), rtol=0, atol=0)
