"""Explicit Diffusers pipeline contracts for two-way CFG execution.

Adapters describe calls; communication and wrapper lifetime belong to
``cfg_parallel``. A family prefix is deliberately insufficient: ControlNet,
layered and modular pipelines may use different branch inputs or call orders.
"""

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class CFGAdapter:
  family: str
  mode: str
  batch_fields: tuple[str, ...] = ()
  branch_order: tuple[str, str] = ("cond", "uncond")
  model_names: tuple[str, ...] = ("transformer", )

  def models(self, pipe: Any) -> dict[str, torch.nn.Module]:
    models = {}
    for name in self.model_names:
      model = getattr(pipe, name, None)
      if model is not None:
        if not isinstance(model, torch.nn.Module):
          raise ValueError(f"CFG {name} must be a torch.nn.Module.")
        models[name] = model
    if "transformer" not in models:
      raise ValueError("CFG parallelism requires a pipeline transformer.")
    return models

  def cfg_active(self, values: dict[str, Any]) -> bool | None:
    if self.mode == "batch":
      # Batched adapters determine activation from the actual transformer batch.
      return None
    if self.family == "flux":
      # Flux is guidance-distilled: it only runs its second, negative branch
      # when true classifier-free guidance is requested with a negative prompt
      # (diffusers `do_true_cfg`).
      has_neg_prompt = (values.get("negative_prompt") is not None
                        or (values.get("negative_prompt_embeds") is not None
                            and values.get("negative_pooled_prompt_embeds") is not None))
      return bool(values.get("true_cfg_scale", 1.0) > 1.0 and has_neg_prompt)
    if self.family == "qwen":
      return bool(
        values.get("true_cfg_scale", 1.0) > 1.0
        and (values.get("negative_prompt") is not None
             or values.get("negative_prompt_embeds") is not None))
    # Wan's do_classifier_free_guidance property uses guidance_scale, including
    # during transformer_2 execution. guidance_scale_2 only changes the formula.
    return bool(values.get("guidance_scale", 1.0) > 1.0)

  def batch_size(self, values: dict[str, Any]) -> int:
    prompt = values.get("prompt")
    embeds = values.get("prompt_embeds")
    if isinstance(prompt, str):
      batch = 1
    elif isinstance(prompt, list):
      batch = len(prompt)
    elif self.family == "zimage" and isinstance(embeds, (list, tuple)):
      batch = len(embeds)
      negative = values.get("negative_prompt_embeds")
      if negative is not None and (type(negative) is not type(embeds) or len(negative) != batch):
        raise ValueError(
          "Z-Image negative_prompt_embeds must match the positive batch size and container.")
      conditions = embeds if negative is None else embeds + negative
      if any(not isinstance(item, torch.Tensor) or item.ndim != 2 or not item.is_floating_point()
             for item in conditions):
        raise ValueError(
          "Z-Image prompt embeddings must contain one 2D floating Tensor per sample.")
      if conditions:
        first = conditions[0]
        if any(item.shape[1] != first.shape[1] or item.dtype != first.dtype
               or item.device != first.device for item in conditions):
          raise ValueError("Z-Image prompt embeddings must share feature width, dtype and device.")
    elif isinstance(embeds, torch.Tensor) and embeds.ndim > 0:
      batch = embeds.shape[0]
    else:
      raise ValueError("Provide prompt or prompt_embeds for CFG parallelism.")
    count_key = "num_videos_per_prompt" if self.family in ("wan",
                                                           "cogvideo") else "num_images_per_prompt"
    count = values.get(count_key, 1)
    if not isinstance(count, int) or count < 1 or batch < 1:
      raise ValueError("CFG parallelism requires a positive request batch size.")
    return batch * count

  def validate_request(self, values: dict[str, Any]) -> None:
    if self.mode == "sequential" and values.get("callback_on_step_end") is not None:
      raise ValueError(
        "Sequential CFG parallelism does not support callback_on_step_end: "
        "a callback can replace captured positive/negative conditions between steps.")

  def capture_prompt(self, request: Any, output: Any) -> None:
    if self.family == "flux":
      # Flux encode_prompt returns (embeds, pooled_projections, ids) and is
      # called once per branch: positive first, then negative under true CFG.
      if not isinstance(output, tuple) or len(output) != 3:
        raise ValueError("Flux encode_prompt must return exactly three values.")
      if any(not isinstance(item, torch.Tensor) for item in output):
        raise ValueError("Flux encode_prompt must return three Tensors.")
      expected = 2 if request.cfg_active else 1
      if len(request.conditions) >= expected:
        raise ValueError("Unexpected extra Flux encode_prompt call in one CFG request.")
      request.conditions.append((output, None))
      return
    if not isinstance(output, tuple) or len(output) != 2:
      raise ValueError("Sequential CFG encode_prompt must return exactly two values.")
    if self.family == "qwen":
      # Qwen calls encode_prompt once for positive, then once for negative.
      embeds, mask = output
      if not isinstance(embeds, torch.Tensor) or (mask is not None
                                                  and not isinstance(mask, torch.Tensor)):
        raise ValueError("Qwen encode_prompt must return (Tensor, Tensor | None).")
      expected = 2 if request.cfg_active else 1
      if len(request.conditions) >= expected:
        raise ValueError("Unexpected extra Qwen encode_prompt call in one CFG request.")
      request.conditions.append((embeds, mask))
    else:
      # Wan returns both branches from a single encode_prompt call.
      positive, negative = output
      if request.conditions or not isinstance(positive, torch.Tensor):
        raise ValueError("Wan requires one encode_prompt call returning both branches.")
      if request.cfg_active and not isinstance(negative, torch.Tensor):
        raise ValueError("Wan CFG requires a negative prompt embedding Tensor.")
      request.conditions.extend(((positive, None), (negative, None)))

  def ready(self, request: Any) -> None:
    expected = (2 if request.cfg_active else 1) if self.family in ("qwen", "flux") else 2
    if len(request.conditions) != expected:
      raise ValueError("Missing sequential CFG conditions: call the pipeline, not its transformer.")

  def negative_arguments(self, request: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    """Replace only proven branch-dependent fields, preserving all shared inputs."""
    self.ready(request)
    result = dict(arguments)
    if self.family == "flux":
      # Flux's uncond call replaces all three text conditions of its cond call;
      # the positional order matches the captured encode_prompt output.
      conditions, _ = request.conditions[1]
      for key, negative in zip(("encoder_hidden_states", "pooled_projections", "txt_ids"),
                               conditions):
        positive = arguments.get(key)
        if not isinstance(positive, torch.Tensor):
          raise ValueError(f"Flux sequential CFG requires Tensor {key}.")
        result[key] = negative.to(device=positive.device, dtype=positive.dtype)
      return result
    positive = arguments.get("encoder_hidden_states")
    negative, negative_mask = request.conditions[1]
    if not isinstance(positive, torch.Tensor) or not isinstance(negative, torch.Tensor):
      raise ValueError("Sequential CFG requires Tensor encoder_hidden_states.")
    # Some pipelines cast the returned embeddings after encode_prompt. Match
    # their actual positive call, without changing the negative token length.
    result["encoder_hidden_states"] = negative.to(device=positive.device, dtype=positive.dtype)
    if self.family == "qwen":
      # Qwen forwards each captured mask unchanged. Its negative mask may
      # have a different dtype from the positive one, including on replay.
      result["encoder_hidden_states_mask"] = negative_mask
    return result


_ADAPTERS = {
  "ZImagePipeline":
  CFGAdapter("zimage", "batch", ("x", "t", "cap_feats")),
  "StableDiffusion3Pipeline":
  CFGAdapter("sd3", "batch",
             ("hidden_states", "encoder_hidden_states", "pooled_projections", "timestep"),
             ("uncond", "cond")),
  "CogVideoXPipeline":
  CFGAdapter("cogvideo", "batch", ("hidden_states", "encoder_hidden_states", "timestep"),
             ("uncond", "cond")),
  "QwenImagePipeline":
  CFGAdapter("qwen", "sequential"),
  "QwenImageEditPipeline":
  CFGAdapter("qwen", "sequential"),
  "QwenImageEditPlusPipeline":
  CFGAdapter("qwen", "sequential"),
  "WanPipeline":
  CFGAdapter("wan", "sequential", model_names=("transformer", "transformer_2")),
  "WanImageToVideoPipeline":
  CFGAdapter("wan", "sequential", model_names=("transformer", "transformer_2")),
  "FluxPipeline":
  CFGAdapter("flux", "sequential"),
}


def get_cfg_adapter(pipe: Any) -> CFGAdapter:
  name = type(pipe).__name__
  if name not in _ADAPTERS:
    raise ValueError("Unsupported CFG pipeline " + name + ". Explicit adapters support: " +
                     ", ".join(_ADAPTERS) +
                     ". Sequential branches require an audited cond -> uncond contract.")
  return _ADAPTERS[name]
