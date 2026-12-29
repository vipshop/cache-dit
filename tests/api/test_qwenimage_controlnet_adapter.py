"""CPU coverage for ControlNet residuals through cached Qwen-Image blocks."""

import copy
import inspect

import pytest
import torch
from diffusers import QwenImageControlNetInpaintPipeline, QwenImageTransformer2DModel

import cache_dit
from cache_dit import BlockAdapterRegister, DBCacheConfig
from cache_dit.caching.block_adapters.model_adapters.qwen_image import qwenimage_adapter
from cache_dit.caching.v1.lowering import QwenImageControlNetPatchFunctor
from cache_dit.caching.v2.contracts import V2Contract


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


def _controlnet_pipe():

  class QwenImageControlNetKwargsFixture(QwenImageControlNetInpaintPipeline):

    def __call__(self, step_inputs):
      return [self.transformer(**inputs)[0] for inputs in step_inputs]

  return QwenImageControlNetKwargsFixture(
    scheduler=None,
    vae=None,
    text_encoder=None,
    tokenizer=None,
    transformer=_tiny_transformer(),
    controlnet=None,
  )


def test_controlnet_factory_forwards_kwargs_and_v2_contract():
  """The ControlNet factory must forward `kwargs` and let callers override `v2_contract`."""
  pipe = _controlnet_pipe()
  adapter = qwenimage_adapter(pipe, skip_post_init=True)
  assert adapter.skip_post_init is True
  assert adapter.blocks_name is None
  assert isinstance(adapter.patch_functor, QwenImageControlNetPatchFunctor)
  default_inputs = frozenset({"controlnet_block_samples", "controlnet_single_block_samples"})
  assert adapter.v2_contract.force_compute_inputs == default_inputs

  custom_contract = V2Contract(force_compute_inputs=frozenset({"custom_hint"}))
  custom_adapter = qwenimage_adapter(pipe, skip_post_init=True, v2_contract=custom_contract)
  assert custom_adapter.skip_post_init is True
  assert custom_adapter.v2_contract is custom_contract


def test_controlnet_get_adapter_skip_post_init_and_default_contract():
  """`get_adapter` forwards `skip_post_init` while preserving default ControlNet v2 policy."""
  pipe = _controlnet_pipe()
  default_inputs = frozenset({"controlnet_block_samples", "controlnet_single_block_samples"})

  adapter = BlockAdapterRegister.get_adapter(pipe, skip_post_init=True)
  assert adapter is not None
  assert adapter.skip_post_init is True
  assert adapter.v2_contract.force_compute_inputs == default_inputs
  adapter.apply_patch_functor(mode="v1")
  assert not getattr(pipe.transformer, "_is_patched", False)

  normal = BlockAdapterRegister.get_adapter(pipe)
  assert normal is not None
  assert normal.skip_post_init is False
  assert normal.blocks_name is not None
  assert normal.v2_contract.force_compute_inputs == default_inputs
  assert normal.has_separate_cfg is True
  assert BlockAdapterRegister.has_separate_cfg(pipe) is True
