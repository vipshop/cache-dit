"""CPU FP32 regression for splitting Z-Image's ragged CFG batch.

No checkpoint, pipeline, process group, text encoder or CUDA allocation is needed.
The two prompts deliberately cross a padding boundary (41 and 16 tokens). The
structural check separates inner learned padding from outer masked batch padding;
the forward check compares one B=2 call with two native B=1 calls at the same x,t.

This checks mathematical branch independence in a small FP32 model. It does not
promise bitwise parity for BF16 kernels or quality parity after a full denoising
rollout: batch shape and mask presence may change the numerical execution path.
"""

import unittest

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel


class TestZImageCFGNumerics(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    cls.previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    cls.addClassCleanup(torch.set_num_threads, cls.previous_threads)
    # Preserve the test runner's RNG state and force construction onto CPU even
    # when the surrounding suite has selected a different default device.
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
      torch.manual_seed(1701)
      cls.model = ZImageTransformer2DModel(
        in_channels=4,
        dim=128,
        n_layers=2,
        n_refiner_layers=1,
        n_heads=1,
        n_kv_heads=1,
        cap_feat_dim=16,
      ).float().eval()
      cls.image = torch.randn(4, 1, 16, 16, dtype=torch.float32)
      cls.captions = [
        torch.randn(41, 16, dtype=torch.float32),
        torch.randn(16, 16, dtype=torch.float32)
      ]
      cls.timesteps = torch.tensor([0.5, 0.5], dtype=torch.float32)
      # Pretrained pad tokens need not be zero. Avoid relying on the tiny
      # constructor's zero initialization when reasoning about padded attention.
      with torch.no_grad():
        cls.model.cap_pad_token.normal_(mean=0.2, std=0.3)
        cls.model.x_pad_token.normal_(mean=-0.1, std=0.3)

  @torch.inference_mode()
  def test_ragged_padding_preserves_each_branch_features_and_rope(self):
    model = self.model
    prepared = model.patchify_and_embed([self.image, self.image.clone()],
                                        self.captions,
                                        patch_size=2,
                                        f_patch_size=1)
    _, padded_captions, _, image_ids, caption_ids, _, caption_pad_masks = prepared
    lengths = [len(value) for value in padded_captions]
    self.assertEqual(lengths, [64, 32])

    # Share the already-projected inputs between B2/B1 preparations. This
    # isolates padding/RoPE semantics from shape-dependent projection rounding.
    projected = model.cap_embedder(torch.cat(padded_captions, dim=0))
    features = list(projected.split(lengths, dim=0))
    batched = model._prepare_sequence(features, caption_ids, caption_pad_masks, model.cap_pad_token,
                                      None, self.image.device)
    batch_features, batch_rope, batch_mask = batched[:3]
    self.assertEqual(tuple(batch_features.shape), (2, 64, model.dim))
    self.assertEqual(tuple(batch_mask.shape), (2, 64))
    self.assertEqual(batch_mask.dtype, torch.bool)
    self.assertTrue(batch_mask[0].all().item())
    self.assertTrue(batch_mask[1, :32].all().item())
    self.assertFalse(batch_mask[1, 32:].any().item())

    for branch, length in enumerate(lengths):
      with self.subTest(branch=branch):
        single = model._prepare_sequence([features[branch]], [caption_ids[branch]],
                                         [caption_pad_masks[branch]], model.cap_pad_token, None,
                                         self.image.device)
        self.assertIsNone(single[2])
        torch.testing.assert_close(batch_features[branch, :length], single[0][0], rtol=0, atol=0)
        torch.testing.assert_close(batch_rope[branch, :length], single[1][0], rtol=0, atol=0)

        raw_length = len(self.captions[branch])
        expected_pad = model.cap_pad_token.expand(length - raw_length, -1)
        torch.testing.assert_close(batch_features[branch, raw_length:length],
                                   expected_pad,
                                   rtol=0,
                                   atol=0)
        # The image's time-axis coordinate starts after this branch's own
        # padded caption, rather than after the longest caption in the batch.
        self.assertEqual(image_ids[branch][0, 0].item(), length + 1)
        separate = model.patchify_and_embed([self.image], [self.captions[branch]],
                                            patch_size=2,
                                            f_patch_size=1)
        torch.testing.assert_close(image_ids[branch], separate[3][0], rtol=0, atol=0)
        torch.testing.assert_close(caption_ids[branch], separate[4][0], rtol=0, atol=0)

  @torch.inference_mode()
  def test_fp32_batch_matches_two_native_single_branch_forwards(self):
    # Pin attention to the math backend for the CPU regression. FP32 dense
    # projections can still accumulate in a different order for different B.
    with sdpa_kernel(SDPBackend.MATH):
      batched = self.model([self.image, self.image.clone()],
                           self.timesteps,
                           self.captions,
                           return_dict=False)[0]
      singles = [
        self.model([self.image],
                   self.timesteps[branch:branch + 1], [self.captions[branch]],
                   return_dict=False)[0][0] for branch in range(2)
      ]

    self.assertEqual(len(batched), 2)
    for branch in range(2):
      with self.subTest(branch=branch):
        self.assertEqual(batched[branch].device.type, "cpu")
        self.assertEqual(batched[branch].dtype, torch.float32)
        self.assertEqual(tuple(batched[branch].shape), tuple(self.image.shape))
        torch.testing.assert_close(batched[branch], singles[branch], rtol=2e-5, atol=2e-5)
        relative_l2 = (batched[branch] - singles[branch]).norm() / batched[branch].norm()
        self.assertLess(relative_l2.item(), 1e-5)

    # ZImage's native pipeline uses P + g * (P - N), with positive first.
    # Guidance amplifies branch error, so check that composition as well.
    guidance = 5.0
    batched_guided = batched[0] + guidance * (batched[0] - batched[1])
    single_guided = singles[0] + guidance * (singles[0] - singles[1])
    torch.testing.assert_close(batched_guided, single_guided, rtol=3e-5, atol=2e-4)
    relative_l2 = (batched_guided - single_guided).norm() / batched_guided.norm()
    self.assertLess(relative_l2.item(), 1e-5)


if __name__ == "__main__":
  unittest.main()
