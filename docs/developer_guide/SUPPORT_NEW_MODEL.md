# Support New Model  

Please make sure you have install and initialize pre-commit before adding any new commit. Refer [PRE_COMMIT](PRE_COMMIT.md) for more details.

## Cache Acceleration

In order to support <span style="color:#c77dff;">cache acceleration</span> for new model, we have to register it's BlockAdapter in the model-series module under [caching/block_adapters/model_adapters/](https://github.com/vipshop/cache-dit/tree/main/src/cache_dit/caching/block_adapters/model_adapters) and import the series module at [caching/block_adapters/model_adapters/\_\_init\_\_.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/caching/block_adapters/model_adapters/__init__.py) so its registration side effect runs. For example:

- step 1: Implement the `qwenimage_adapter` at [caching/block_adapters/model_adapters/qwen_image.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/caching/block_adapters/model_adapters/qwen_image.py)

```python
@BlockAdapterRegister.register("QwenImage")
def qwenimage_adapter(pipe, **kwargs) -> BlockAdapter:
  try:
    from diffusers import QwenImageTransformer2DModel
  except ImportError:
    QwenImageTransformer2DModel = None  # requires diffusers>=0.35.2

  _relaxed_assert(pipe.transformer, QwenImageTransformer2DModel)
  
  return BlockAdapter(
    pipe=pipe,
    transformer=pipe.transformer,
    blocks=pipe.transformer.transformer_blocks,
    forward_pattern=ForwardPattern.Pattern_1,
    check_forward_pattern=True,
    has_separate_cfg=True,
    **kwargs,
  )
```

- step 2: import the series module at [caching/block_adapters/model_adapters/\_\_init\_\_.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/caching/block_adapters/model_adapters/__init__.py) (`from . import qwen_image`) — this is what triggers the `@BlockAdapterRegister.register(...)` side effect. Keep the list order: the registry dispatches by the **first** matching class-name prefix, and the file header lists the ordering constraints. Optionally expose a package-level name at [caching/block_adapters/\_\_init\_\_.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/caching/block_adapters/__init__.py):

```python
qwenimage_adapter = _safe_import(".model_adapters.qwen_image", "qwenimage_adapter")
```


## Modular Pipelines (e.g. FLUX.3)

Some new models only ship as a diffusers <span style="color:#c77dff;">modular pipeline</span>
(`ModularPipeline` + `ModularPipelineBlocks`, e.g. `Flux3DistilledModularPipeline`). There, `pipe`
is neither a `DiffusionPipeline` nor a `torch.nn.Module`, so the pipeline-level paths need a small
amount of extra care:

- All pipeline dispatch resolves the pipe through `cache_dit.utils.is_pipeline()` /
  `_resolve_pipe()`, so no per-model change is needed for `enable_cache`, `summary` and
  `parse_extra_modules`.
- A modular denoise step builds the transformer kwargs by inspecting
  `transformer.forward`; cache-dit therefore keeps the original `__signature__` when it patches
  `forward` (`CachedAdapter.mock_transformer`). Do not remove it: required inputs such as `img_ids`
  would be silently dropped.
- Register the BlockAdapter under the transformer class name prefix, and remember that the registry
  returns the **first** matching prefix (`"Flux3"` must be registered before `"Flux"`).
- In `ModelConfig`, `pipeline_class=Flux3DistilledModularPipeline` is loaded with
  `from_pretrained` + `load_components(dtype=...)`, and the model is called with
  `output="images"`.

Reference implementation: `flux3_adapter` in
[caching/block_adapters/model_adapters/flux.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/caching/block_adapters/model_adapters/flux.py),
the `flux3` / `flux3_edit` registrations in
[cli/models/flux3.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/cli/models/flux3.py),
and the TP planner in
[distributed/transformers/flux3.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/transformers/flux3.py).

## Context Parallelism

In order to support <span style="color:#c77dff;">context parallelism</span> for new model, we have to register it's ContextParallelismPlanner at [context_parallelism](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/transformers) and use `_safe_import` func to import it at [cp_planners.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/transformers/planners.py). For example:

- step 1: Implement the `FluxContextParallelismPlanner`
 at FLUX.1 CP planner at [flux.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/transformers/flux.py)
- step 2: use `_safe_import` func to import it at [planners.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/transformers/planners.py).

## Tensor Parallelism

In order to support <span style="color:#c77dff;">tensor parallelism</span> for new model, we have to register it's TensorParallelismPlanner at [tensor_parallelism](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/transformers) and use `_safe_import` func to import it at [planners.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/transformers/planners.py). For example:

- step 1: Implement the `FluxTensorParallelismPlanner`
 at FLUX.1 TP planner at [flux.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/transformers/flux.py)
- step 2: use `_safe_import` func to import it at [planners.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/transformers/planners.py).

## Text Encoder Parallelism

In order to support <span style="color:#c77dff;">text encoder tensor parallelism</span> for new model, we have to register it's TextEncoderTensorParallelismPlanner at [text_encoders](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/text_encoders) and use `_safe_import` func to import it at [planners.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/text_encoders/planners.py). For example:

- step 1: Implement the `T5EncoderTensorParallelismPlanner`
 at T5 TP planner at [t5_encoder.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/text_encoders/t5_encoder.py)
- step 2: use `_safe_import` func to import it at [text_encoders/planners.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/text_encoders/planners.py).


## Auto Encoder (VAE) Parallelism

In order to support <span style="color:#c77dff;">auto encoder (VAE) data parallelism</span> for new model, we have to register it's AutoEncoderDateParallelismPlanner at [autoencoders](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/autoencoders) and use `_safe_import` func to import it at [planners.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/autoencoders/planners.py). For example:

- step 1: Implement the `AutoencoderKLDataParallelismPlanner`
 at AutoencoderKL DP planner at [autoencoder_kl.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/autoencoders/autoencoder_kl.py)
- step 2: use `_safe_import` func to import it at [autoencoders/planners.py](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/distributed/autoencoders/planners.py).


## Models and Tests

Once the acceleration support for the new model is completed, add a family module or a registration to
[`cli/models/`](https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/cli/models/), declare its
`task` and path metadata in `ModelRegistry.register`, add the module to `_MODEL_MODULES`, and perform
the necessary tests.
