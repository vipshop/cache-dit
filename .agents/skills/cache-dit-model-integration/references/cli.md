# Generate CLI Integration Reference

When to read this: read this file when registering a model for `python3 -m cache_dit.generate`, adding `ModelRegistry` entries, or wiring local model path environment variables. Return to `../SKILL.md` for the workflow.

## 6. generate CLI Integration

### 6.1 Concept

Cache-dit's `python3 -m cache_dit.generate` CLI discovers models through `ModelRegistry`. Each model registers a factory function that returns a `ModelAdapter` specifying the pipeline class, default parameters, task and model path.

### 6.2 Implementation

In a family module under `src/cache_dit/cli/models/`:

```python
@ModelRegistry.register(
    "my_model",
    default="org/my-model-on-huggingface",
    task=TaskType.T2I,  # T2I, IE2I, T2V, I2V, etc.
)
def my_model_model(args: argparse.Namespace, **kwargs) -> ModelAdapter:
    # Keep optional imports here, not at module scope: a missing package then fails only this
    # factory instead of skipping the whole family during import.
    from diffusers import MyModelPipeline

    return ModelAdapter(
        args=args,
        init_config=ModelConfig(
            task_type=TaskType.T2I,
            model_name_or_path=_path("org/my-model-on-huggingface"),
            pipeline_class=MyModelPipeline,
            # Optional: hints for BitsAndBytes quantization
            bnb_4bit_components=["text_encoder_2"],
        ),
        input_data=ModelInput(
            prompt="A cat holding a sign that says hello world",
            height=1024,
            width=1024,
            num_inference_steps=28,
        ),
    )
```

**`TaskType` options:**

- `TaskType.T2I` — Text to Image
- `TaskType.IE2I` — Image Editing to Image
- `TaskType.T2V` — Text to Video
- `TaskType.I2V` — Image to Video
- `TaskType.FLF2V` — First/Last Frames to Video
- `TaskType.VACE` — Video All-in-one Creation and Editing

**`ModelInput` key fields:**

- `prompt`, `negative_prompt`: text prompts
- `height`, `width`: output resolution
- `num_inference_steps`: diffusion steps (default 28)
- `num_frames`: for video models
- `guidance_scale`: CFG scale
- `seed`: for reproducibility
- `image`, `mask_image`: for image-editing models
- `extra_input_kwargs`: dict of model-specific kwargs

### 6.3 Registration

Add the family module name to `_MODEL_MODULES` in `src/cache_dit/cli/models/__init__.py`. The package
imports families in that order. Each import is isolated: `ImportError` / `AttributeError` rolls back
registrations made by that family, logs the failure, and continues with the remaining families. The
errors are available in `_MODEL_IMPORT_ERRORS`; if every family fails, the package raises instead of
starting with an empty registry. Do not add a model-specific `_safe_import` table elsewhere.

### 6.4 Environment Variable Mapping

In `src/cache_dit/cli/models/_paths.py`, the `_env_path_mapping` dict maps environment variables to default HuggingFace model IDs. Add your model:

```python
_env_path_mapping = {
    # ... existing entries ...
    "MY_MODEL_DIR": "org/my-model-on-huggingface",
}
```

Users then set `export MY_MODEL_DIR=/path/to/local/model` to avoid downloading from HuggingFace Hub.

---

## More references 

We recommend reading the following files for additional context:

- generate CLI source code: `src/cache_dit/cli`
