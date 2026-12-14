"""torch.compile application for the transformer, text encoder, ControlNet and VAE."""

from typing import Any, Dict, Optional

import torch
from diffusers import DiffusionPipeline
from torch._inductor import config as inductor_config, list_mode_options

from ..caching import BlockAdapter
from ..config_specs import resolve_compile_params
from ..compile.components import compile_controlnet, compile_text_encoder, compile_vae
from ..compile.utils import (
  set_compile_configs,
  mindiesd_compile_available,
  mindiesd_compile,
)
from ..logger import init_logger
from ..platforms import current_platform
from ..patches import maybe_patch_nucleus_moe_grouped_mm_offsets
from ..quantization.svdquant.deferred import (
  register_deferred_few_shot_compile_callback as _register_shared_compile_callback,
  should_defer_few_shot_compile as _should_defer_shared_compile,
)
from ..utils import declare_repeated_blocks
from ..utils import iter_transformer_modules

logger = init_logger(__name__)


def _compile_mode(args):
  if args.max_autotune:
    if args.cuda_graph:
      return "max-autotune"
    return "max-autotune-no-cudagraphs"
  return None


def _compile_options(args) -> Optional[Dict[str, Any]]:
  if args.cuda_graph and not args.max_autotune:
    return {"triton.cudagraphs": True}
  return None


def _transformer_compile_options(args) -> Optional[Dict[str, Any]]:
  # PyTorch Inductor's graph_partition misclassifies EffectType.ORDERED custom ops (tp_overlap) as
  # cross-device due to their synthetic CPU effect token, shattering 50 blocks into 401 fragments.
  # Disabling graph_partition captures the full transformer including overlap ops into one graph.
  disable_graph_partition = (args.cuda_graph and getattr(args, "tp_overlap", False)
                             and hasattr(inductor_config, "graph_partition"))
  if args.max_autotune and not disable_graph_partition:
    return None
  options = (dict(list_mode_options("max-autotune")) if args.max_autotune else dict(
    _compile_options(args) or {}))
  if disable_graph_partition:
    options["graph_partition"] = False
  # Keep Triton reduction tiling deterministic across repeated-block compiles so
  # live GPU autotune jitter does not perturb FP32 reduction order across denoising
  # steps. Passing it via options re-applies it on every frame compile even when
  # Dynamo resets global inductor_config.deterministic after tracing a frame.
  if current_platform.device_type != "npu" and hasattr(inductor_config, "deterministic"):
    options["deterministic"] = True
  return options


def _resolve_compile_dynamic(args, pipe) -> bool:
  explicit_dynamic = getattr(args, "compile_dynamic", None)
  if explicit_dynamic is not None:
    return explicit_dynamic
  _class_maybe_compile_dynamic = [
    "QwenImage",
    # `_QwenImage21Pipeline` is the cache-dit optimisation pass over `QwenImage21Pipeline`
    # and must compile with the same `dynamic` decision as the stock pipeline.
    "_QwenImage21",
    # Same rule for `_Flux2KleinPipeline` against `Flux2KleinPipeline`.
    "_Flux2Klein",
    "Flux2KleinKV",
  ]
  if pipe.__class__.__name__.startswith("CausVid"):
    # A causal autoregressive block is called with a chunk-varying `current_start` token offset, so
    # a dynamic graph is what lets one compiled graph cover all 7 chunks (28 forwards) instead of
    # specialising one per chunk.
    if (getattr(args, "module_layerwise_cpu_offload", False)
        or getattr(args, "sequential_cpu_offload", False)):
      # Offload swaps parameter storages between forwards; a dynamic block graph keeps references
      # that the swap invalidates (measured: `cudaErrorIllegalAddress`). Stay static and accept the
      # per-chunk specialisation, which is still faster than eager here.
      return False
    return True
  if args.parallel_type is None or "tp" not in args.parallel_type.lower():
    return False
  # For some specific pipelines with PyTorch native TP.
  # Auto check if the pipeline class name starts with any
  # of the specified prefixes to decide whether to force
  # compile dynamic.
  return any(
    [pipe.__class__.__name__.startswith(prefix) for prefix in _class_maybe_compile_dynamic])


def _compile_transformer_module(args, pipe, transformer, name):
  # Before any early return: a model that is already compiled cannot take the patch anymore, and the
  # warning is the only hint a user gets for why the compile failed.
  maybe_patch_nucleus_moe_grouped_mm_offsets(transformer)

  if (transformer is None or isinstance(transformer, torch._dynamo.OptimizedModule)
      or getattr(transformer, "_compiled_call_impl", None) is not None):
    logger.warning(f"{name} module is already compiled or None, skipping compilation.")
    return transformer

  from diffusers import ModelMixin

  transformer_cls_name = transformer.__class__.__name__
  if not isinstance(transformer, (torch.nn.Module, ModelMixin)):
    logger.warning(f"Cannot compile {name} module: {transformer_cls_name} Not a torch.nn.Module.")
    return transformer

  # Auto-enable MindieSDBackend on NPU
  if mindiesd_compile_available():
    compiled = mindiesd_compile(transformer, name, transformer_cls_name)
    if compiled is not None:
      setattr(pipe, name, compiled)
      return compiled

  # `compile_repeated_blocks()` raises when `_repeated_blocks` is empty, which is the default
  # for diffusers transformers that never declare their denoising stack (e.g. PRX).
  use_regional_compile = (not args.disable_compile_repeated_blocks
                          and hasattr(transformer, "compile_repeated_blocks")
                          and bool(getattr(transformer, "_repeated_blocks", None)))

  if args.cuda_graph and use_regional_compile:
    use_regional_compile = False

  compile_options = _transformer_compile_options(args)
  compile_mode = None if compile_options is not None else _compile_mode(args)
  if use_regional_compile:
    logger.info(f"Compiling repeated blocks in {name}: {transformer_cls_name} ...")
    transformer.compile_repeated_blocks(
      fullgraph=args.compile_full_graph,
      mode=compile_mode,
      dynamic=_resolve_compile_dynamic(args, pipe),
      options=compile_options,
    )
    setattr(pipe, name, transformer)
    return transformer

  if args.cuda_graph:
    logger.info(f"Compiling full {name}: {transformer_cls_name} with CUDA Graph enabled ...")
  else:
    logger.info(f"Compiling full {name}: {transformer_cls_name} ...")
  # Compile in place so `inspect.signature(transformer.forward)`, modular pipeline component
  # identity, and `_compiled_call_impl` (used by `--layerwise-nvtx`) stay intact.
  transformer.compile(
    fullgraph=args.compile_full_graph,
    mode=compile_mode,
    dynamic=_resolve_compile_dynamic(args, pipe),
    options=compile_options,
  )
  setattr(pipe, name, transformer)
  return transformer


def _register_deferred_few_shot_compile_callback(args, pipe, transformer, name) -> None:

  def _compile_after_quantize(pipe, name, current_transformer):
    set_compile_configs(
      cuda_graphs=args.cuda_graph,
      ulysses_anything=args.ulysses_anything,
      tp_overlap=getattr(args, "tp_overlap", False),
    )
    torch.set_float32_matmul_precision("high")
    _compile_transformer_module(args, pipe, current_transformer, name)

  _register_shared_compile_callback(pipe, transformer, name, _compile_after_quantize)


def _should_defer_few_shot_compile(args, transformer) -> bool:
  return _should_defer_shared_compile(transformer)


def maybe_compile_transformer(
  args,
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
) -> DiffusionPipeline | BlockAdapter:
  few_shot_auto_compile = bool((getattr(args, "svdq_kwargs", None)
                                or {}).get("few_shot_auto_compile"))
  if args.compile or few_shot_auto_compile:
    set_compile_configs(
      cuda_graphs=args.cuda_graph,
      ulysses_anything=args.ulysses_anything,
      tp_overlap=getattr(args, "tp_overlap", False),
    )
    torch.set_float32_matmul_precision("high")

    if isinstance(pipe_or_adapter, BlockAdapter):
      pipe = pipe_or_adapter.pipe
      assert pipe is not None, "Please compile transformer manually if pipe is None."
    else:
      pipe = pipe_or_adapter

    transformers = iter_transformer_modules(pipe)
    if not transformers:
      logger.warning("compile is set but no transformer found in the pipeline.")
    for transformer_name, transformer in transformers:
      declare_repeated_blocks(transformer)
      if _should_defer_few_shot_compile(args, transformer):
        _register_deferred_few_shot_compile_callback(args, pipe, transformer, transformer_name)
      else:
        _compile_transformer_module(args, pipe, transformer, transformer_name)

  return pipe_or_adapter


def maybe_compile_text_encoder(
  args,
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
) -> DiffusionPipeline | BlockAdapter:
  if args.compile_text_encoder:
    return compile_text_encoder(
      pipe_or_adapter,
      mode=_compile_mode(args),
      options=_compile_options(args),
    )
  return pipe_or_adapter


def maybe_compile_controlnet(
  args,
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
) -> DiffusionPipeline | BlockAdapter:
  if args.compile_controlnet:
    return compile_controlnet(
      pipe_or_adapter,
      mode=_compile_mode(args),
      options=_compile_options(args),
    )
  return pipe_or_adapter


def _vae_compile_kwargs(args) -> Dict[str, Any]:
  options = {
    "coordinate_descent_tuning": False,
    "coordinate_descent_check_all_directions": False,
  }
  options.update(_compile_options(args) or {})
  return {
    "mode": _compile_mode(args),
    "dynamic": getattr(args, "compile_dynamic", None) is True,
    "options": options,
  }


def maybe_compile_vae(
  args,
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
) -> DiffusionPipeline | BlockAdapter:
  if args.compile_vae:
    kwargs = getattr(args, "vae_compile_kwargs", None) or _vae_compile_kwargs(args)
    return compile_vae(pipe_or_adapter, **kwargs)
  return pipe_or_adapter


def _resolve_cli_compile(args) -> None:
  """Resolve component compilation into the fields used by optimization code.

  :param args: Parsed CLI namespace updated in place.
  """
  fields = resolve_compile_params(args.compile_params)
  components = set(fields.get("components", []))
  args.compile = bool(args.compile or "transformer" in components)
  args.compile_text_encoder = bool({"text", "text_encoder"} & components)
  args.compile_controlnet = "controlnet" in components
  args.compile_vae = "vae" in components
  args.disable_compile_repeated_blocks = not fields.get("repeated_blocks", True)
  args.compile_dynamic = fields.get("dynamic")
  args.cuda_graph = bool(fields.get("cuda_graph", False))
  args.compile_full_graph = bool(fields.get("full_graph", False))
  args.max_autotune = bool(fields.get("max_autotune", False))
  args.compile_fields = fields
  args.vae_compile_kwargs = _vae_compile_kwargs(args)
