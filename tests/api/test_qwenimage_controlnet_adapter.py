"""CPU coverage for ControlNet residuals through cached Qwen-Image blocks."""

import copy
import inspect

import pytest
import torch
from diffusers import QwenImageControlNetInpaintPipeline, QwenImageTransformer2DModel

import cache_dit
from cache_dit import DBCacheConfig
from cache_dit.caching.patch_functors import QwenImageControlNetPatchFunctor


def _tiny_transformer():
  torch.manual_seed(3)
  return QwenImageTransformer2DModel(
    num_layers=3,
    attention_head_dim=16,
    num_attention_heads=2,
    joint_attention_dim=32,
    axes_dims_rope=(4, 6, 6),
  ).eval()


def _inputs(model):
  generator = torch.Generator().manual_seed(42)
  inputs = dict(
    hidden_states=torch.randn(1, 4, 64, generator=generator),
    encoder_hidden_states=torch.randn(1, 3, 32, generator=generator),
    encoder_hidden_states_mask=torch.tensor([[True, True, False]]),
    timestep=torch.tensor([0.7]),
    img_shapes=[[(1, 2, 2)]],
    controlnet_block_samples=[torch.randn(1, 4, 32, generator=generator) for _ in range(2)],
    return_dict=False,
  )
  parameters = inspect.signature(model.forward).parameters
  if "additional_t_cond" not in parameters:
    inputs["txt_seq_lens"] = [3]
  return inputs


@torch.inference_mode()
def test_controlnet_patch_matches_diffusers():
  model = _tiny_transformer()
  inputs = _inputs(model)
  patched = QwenImageControlNetPatchFunctor().apply(copy.deepcopy(model))

  expected = model(**inputs)[0]
  no_control = model(**{**inputs, "controlnet_block_samples": None})[0]
  assert not torch.equal(no_control, expected)
  torch.testing.assert_close(patched(**inputs)[0], expected, atol=0, rtol=0)

  bound = inspect.signature(model.forward).bind(**inputs)
  bound.apply_defaults()
  torch.testing.assert_close(patched(*bound.args, **bound.kwargs)[0], expected, atol=0, rtol=0)


@pytest.mark.parametrize("allow_hits,preinstalled_hooks", [
  (False, False),
  (True, False),
  (False, True),
  (True, True),
])
@torch.inference_mode()
def test_controlnet_residuals_survive_cache_adapter(allow_hits, preinstalled_hooks):

  class QwenImageControlNetFixture(QwenImageControlNetInpaintPipeline):

    def __call__(self, step_inputs):
      return [self.transformer(**inputs)[0] for inputs in step_inputs]

  reference = _tiny_transformer()
  inputs = _inputs(reference)
  pipe = QwenImageControlNetFixture(
    scheduler=None,
    vae=None,
    text_encoder=None,
    tokenizer=None,
    transformer=copy.deepcopy(reference),
    controlnet=None,
  )
  hook_calls = []
  if preinstalled_hooks:
    hooks = pytest.importorskip("accelerate.hooks")

    class RecordingHook(hooks.ModelHook):

      def pre_forward(self, module, *args, **kwargs):
        hook_calls.append(module)
        return args, kwargs

    hooks.add_hook_to_module(pipe.transformer, RecordingHook())
    hooks.add_hook_to_module(pipe.transformer.transformer_blocks[0], RecordingHook())

  cache_dit.enable_cache(
    pipe,
    cache_config=DBCacheConfig(
      Fn_compute_blocks=1,
      Bn_compute_blocks=0,
      max_warmup_steps=1,
      num_inference_steps=4,
      residual_diff_threshold=0.08,
      enable_separate_cfg=False,
    ),
  )

  step_inputs = [inputs] * 4
  if not allow_hits:
    residuals = inputs["controlnet_block_samples"]
    step_inputs = [
      dict(inputs, controlnet_block_samples=[sample * step for sample in residuals])
      for step in range(4)
    ]
  expected = [reference(**options)[0] for options in step_inputs]
  for got, want in zip(pipe(step_inputs), expected):
    torch.testing.assert_close(got, want)
  stats = cache_dit.summary(pipe.transformer, logging=False)[0]
  assert bool(stats.cached_steps) is allow_hits
  if preinstalled_hooks:
    assert hook_calls.count(pipe.transformer) == 4
    assert hook_calls.count(pipe.transformer.transformer_blocks[0]) == 4
