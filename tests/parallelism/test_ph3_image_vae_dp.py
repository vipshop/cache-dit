"""CPU-only guards for the P-Image-OSS VAE data-parallel planner (`vae=true` in `--parallel-
params`).

The planner is a tile distributor: `AutoencoderKLPImageOSS` (or its deprecated `AutoencoderKLPH3Image`
alias) lays 256-pixel tiles with a 64-pixel overlap and stitches them back, so a tile is the only
independent unit of work. Three things can go wrong without any shape error, and each one is covered
here:

1. **Registration.** The auto-encoder registry matches the **full** class name, so a missing or
   misspelled `_safe_import` falls back to the generic `AutoencoderKL` planner, which patches
   `tiled_decode` / `blend_v` — neither exists on this VAE.
2. **The patch point.** This VAE tiles inside `_encode_clip` / `_decode_clip` (the MiniMax-H3-Image
   VAE, which the sibling planner targets, tiles inside `_encode` / `_decode`). Patching the wrong
   pair leaves the serial path running while every log line still says VAE-P is on.
3. **The single-rank pass-through.** `world_size == 1` must return the original result unchanged:
   that is what makes the plan bit-exact rather than "close enough".
"""

import torch
import torch.distributed as dist
import pytest

from cache_dit.distributed.autoencoders.autoencoder_kl_p_h3_image import (
  AutoencoderKLPH3ImageDataParallelismPlanner, )
from cache_dit.distributed.autoencoders.planners import _activate_auto_encoder_dp_planners
from cache_dit.distributed.autoencoders.register import AutoEncoderDataParallelismPlannerRegister


def _vae_cls():
  import diffusers

  cls = getattr(diffusers, "AutoencoderKLPImageOSS", None)
  if cls is not None:
    return cls
  return diffusers.AutoencoderKLPH3Image


@pytest.fixture
def single_rank_group(tmp_path):
  """A one-process `gloo` group: `TileSafeP2PComm` reads the default backend at construction.

  :param tmp_path: Per-test directory for the file-store rendezvous.
  :yields: None once the group is up; torn down after the test.
  """
  if not dist.is_initialized():
    dist.init_process_group(
      backend="gloo",
      init_method=f"file://{tmp_path}/pg",
      rank=0,
      world_size=1,
    )
  yield
  if dist.is_initialized():
    dist.destroy_process_group()


def _tiny_vae(cls=None):
  if cls is None:
    cls = _vae_cls()

  torch.manual_seed(0)
  return cls(
    in_channels=3,
    out_channels=3,
    latent_channels=4,
    block_out_channels=(8, ),
    layers_per_block=1,
    spatial_downsample_factors=(2, ),
    temporal_downsample_factors=(1, ),
    norm_num_groups=4,
    decoder_num_layers=1,
    decoder_num_attention_heads=2,
    decoder_attention_head_dim=8,
    decoder_num_register_tokens=2,
  )


class _SingleRankMesh:
  """The one thing `parallelize_tiling` needs from the device mesh."""

  def get_group(self):
    return None


def test_planner_is_reachable_through_the_activation_path():
  _activate_auto_encoder_dp_planners()

  supported = AutoEncoderDataParallelismPlannerRegister.supported_planners()[1]
  assert "AutoencoderKLPImageOSS" in supported
  assert "AutoencoderKLPH3Image" in supported
  assert (AutoEncoderDataParallelismPlannerRegister.get_planner("AutoencoderKLPImageOSS")
          is AutoencoderKLPH3ImageDataParallelismPlanner)
  assert (AutoEncoderDataParallelismPlannerRegister.get_planner("AutoencoderKLPH3Image")
          is AutoencoderKLPH3ImageDataParallelismPlanner)


def test_apply_accepts_canonical_and_legacy_aliases(monkeypatch):
  planner = AutoencoderKLPH3ImageDataParallelismPlanner()
  monkeypatch.setattr(planner, "mesh", lambda parallelism_config: "mesh")
  monkeypatch.setattr(planner, "parallelize_tiling", lambda auto_encoder, dp_mesh:
                      (auto_encoder, dp_mesh)[0])
  vae = _tiny_vae()
  assert planner._apply(vae, parallelism_config=None) is vae

  diffusers = pytest.importorskip("diffusers")
  legacy = getattr(diffusers, "AutoencoderKLPH3Image", None)
  if legacy is not None:
    legacy_vae = _tiny_vae(legacy)
    assert planner._apply(legacy_vae, parallelism_config=None) is legacy_vae


def test_apply_falls_back_to_the_legacy_vae_class(monkeypatch):
  import sys
  import types

  planner = AutoencoderKLPH3ImageDataParallelismPlanner()
  monkeypatch.setattr(planner, "mesh", lambda parallelism_config: "mesh")
  monkeypatch.setattr(planner, "parallelize_tiling", lambda auto_encoder, dp_mesh: auto_encoder)
  legacy = type("AutoencoderKLPH3Image", (), {})
  vae = legacy()
  fake = types.ModuleType("diffusers")
  fake.AutoencoderKLPH3Image = legacy
  monkeypatch.setitem(sys.modules, "diffusers", fake)
  assert planner._apply(vae, parallelism_config=None) is vae


def test_planner_patches_the_tiled_clip_methods(single_rank_group):
  vae = _tiny_vae()
  latent = torch.randn(1, 4, 1, 8, 8)
  expected = vae._decode_clip(latent)
  pixels = torch.rand(1, 3, 1, 16, 16)
  expected_encode = vae._encode_clip(pixels)

  planner = AutoencoderKLPH3ImageDataParallelismPlanner()
  planner.parallelize_tiling(auto_encoder=vae, dp_mesh=_SingleRankMesh())

  assert vae._decode_clip.__name__ == "_decode_clip", "the patch must keep the method's identity"
  assert vae._decode_clip.__wrapped__ is not None, "the original has to stay reachable"
  # the serial path of a single rank is the untouched implementation
  torch.testing.assert_close(vae._decode_clip(latent), expected)
  torch.testing.assert_close(vae._encode_clip(pixels), expected_encode)


def test_decode_still_works_through_the_public_entry_point(single_rank_group):
  vae = _tiny_vae()
  latent = torch.randn(1, 4, 1, 8, 8)

  AutoencoderKLPH3ImageDataParallelismPlanner().parallelize_tiling(auto_encoder=vae,
                                                                   dp_mesh=_SingleRankMesh())

  decoded = vae.decode(latent, return_dict=False)[0]
  assert decoded.shape == (1, 3, 1, 16, 16)
