import torch
import copy
from pathlib import Path
from typing import Optional
from .backend import QuantizeBackend
from .config import QuantizeConfig
from ..logger import init_logger

logger = init_logger(__name__)


def quantize(
  module: torch.nn.Module,
  quantize_config: Optional[QuantizeConfig] = None,
  **kwargs,
) -> torch.nn.Module:
  """Quantize a module with the backend resolved from `QuantizeConfig`.

  :param module: The module to quantize in place or replace with a quantized variant.
  :param quantize_config: Structured quantization configuration. When omitted,
    legacy keyword arguments are converted into a `QuantizeConfig` for
    backward compatibility.
  :param kwargs: Additional keyword arguments forwarded to the underlying implementation.

  :returns: The quantized module produced by the selected quantization backend.
  """

  # For backward compatibility, we still accept the old style of quantization arguments,
  # but they will be ignored if quantize_config is specified.
  if quantize_config is None:
    if kwargs:
      logger.warning("The quantization arguments in kwargs will be deprecated, "
                     "please use QuantizeConfig to specify quantization configurations.")
      quantize_config = QuantizeConfig.from_kwargs(**kwargs)
    else:
      raise ValueError("quantize_config should be specified for quantization.")
  else:
    if kwargs:
      logger.warning("The quantization arguments in kwargs will be ignored since "
                     "quantize_config is specified, please use QuantizeConfig to "
                     "specify quantization configurations.")

  # Reject components diffusers already quantized before any module or TP state is touched.
  from .diffusers_guard import assert_not_diffusers_quantized

  assert_not_diffusers_quantized(module)

  # Detach active TP overlap before quantization replaces layers, then rebind every original owner.
  # Every TP rank has to call quantize() in the same order once a session is attached, because
  # detaching and rebinding are group collectives.
  original_module = module
  was_training = bool(module.training) if isinstance(module, torch.nn.Module) else True
  from ..distributed.context_parallel.hooks import unwrap_module

  rebind_tp_overlap = bool(getattr(unwrap_module(module), "_cache_dit_tp_overlap_sessions", None))
  auto_precision = (quantize_config.get_auto_precision()
                    if hasattr(quantize_config, "get_auto_precision") else {})
  if (rebind_tp_overlap and auto_precision
      and quantize_config.backend == QuantizeBackend.CACHE_DIT):
    from .auto_precision import preflight_tp_overlap_sessions

    preflight_tp_overlap_sessions(module)
  rebind_roots = [module]
  if rebind_tp_overlap:
    from ..distributed.tp_overlap import _tp_overlap_rebind_roots, release_tp_overlap

    rebind_roots = _tp_overlap_rebind_roots(module)
    release_tp_overlap(module)

  # Dispatch according to the resolved backend and quant_type.
  if quantize_config.backend == QuantizeBackend.TORCHAO:
    from .torchao import quantize_ao

    module = quantize_ao(module, quantize_config, **kwargs)
  elif quantize_config.backend == QuantizeBackend.MINDIESD:
    from .mindiesd import quantize_mindiesd

    module = quantize_mindiesd(module, quantize_config)
  elif quantize_config.backend == QuantizeBackend.CACHE_DIT:
    from .precision_plan import needs_unified_router, quantize_mixed_native

    if needs_unified_router(quantize_config):
      module = quantize_mixed_native(module, quantize_config)
    elif quantize_config.is_svdq():
      from .svdquant.wNaN import quantize_svdq_wNaN

      module = quantize_svdq_wNaN(module, quantize_config)
    elif quantize_config.is_mxfp4():
      from .mxfp4 import quantize_mxfp4

      module = quantize_mxfp4(module, quantize_config)
    elif quantize_config.quant_type in ("nvfp4", "nvfp4_weight_only"):
      from .fp4 import quantize_fp4

      module = quantize_fp4(module, quantize_config)
    elif quantize_config.is_fp6():
      from .fp6 import quantize_fp6

      module = quantize_fp6(module, quantize_config)
    else:
      from .fp8 import quantize_fp8

      module = quantize_fp8(module, quantize_config)
  else:
    raise ValueError(f"backend: {quantize_config.backend} is not supported now!")

  if isinstance(module, torch.nn.Module) and not was_training:
    module.eval()

  if rebind_tp_overlap:
    roots = [module if root is original_module else root for root in rebind_roots]
    if any(getattr(root, "_svdq_pending_quantization", False) for root in roots):
      # Few-shot SVDQ replaces the linear layers only after the first forwards, so overlap must
      # wait for materialization instead of binding layers that are about to be swapped out.
      from .svdquant.deferred import register_deferred_few_shot_tp_overlap_callbacks

      register_deferred_few_shot_tp_overlap_callbacks(roots)
    else:
      from ..distributed.tp_overlap import enable_tp_overlap

      enable_tp_overlap(roots)

  from ..caching.v2.installer import verify_dispatch_wrappers

  verify_dispatch_wrappers(module)

  # Quantizers that replace linear layers and add packed buffers change state_dict keys; keep a
  # normalized model's v2 key digest valid against the quantized surface without disabling later
  # drift detection. Sanctioned SVDQ fused-MLP top-level block rewrites are attributed by the
  # normalization baseline digest; other signature changes still fail closed.
  if getattr(module, "_cache_dit_normalization", None) is not None:
    from ..normalization.pipeline import sync_normalization_record

    sync_normalization_record(module, reason="quantize")

  return module


def load(
  module: torch.nn.Module,
  quantize_config_or_path: QuantizeConfig | str,
  *,
  device: torch.device | str | None = None,
  svdq_overrides: dict | None = None,
  assign_local: bool = False,
  tp_rank: int = 0,
) -> torch.nn.Module:
  """Load a serialized quantized module according to the inferred backend.

  :param module: The float module shell that should receive the quantized weights.
  :param quantize_config_or_path: Either a `QuantizeConfig` or a serialized checkpoint
    path. String paths currently imply cache-dit's native quantized format.
  :param device: Optional target device for loaded tensors.
  :param svdq_overrides: Optional runtime-only SVDQ keyword overrides.
  :param assign_local: Assign per-rank TP shard shapes from the component manifest.
  :param tp_rank: Per-rank shard index used with ``assign_local``.

  :returns: The module with quantized weights or quantized submodules loaded.
  """

  if isinstance(quantize_config_or_path, str):
    component_dir = Path(quantize_config_or_path)
    if component_dir.is_dir() and (component_dir / "component_manifest.json").is_file():
      from .serialization import load_quantized_component

      return load_quantized_component(module,
                                      component_dir,
                                      svdq_overrides=svdq_overrides,
                                      assign_local=assign_local,
                                      tp_rank=tp_rank,
                                      device=device)

  if isinstance(quantize_config_or_path, QuantizeConfig):
    backend = quantize_config_or_path.backend
  elif isinstance(quantize_config_or_path, str):
    backend = QuantizeBackend.CACHE_DIT
  else:
    raise TypeError(
      "quantize_config_or_path must be a QuantizeConfig or a serialized checkpoint path, "
      f"got {type(quantize_config_or_path)}.")

  if backend == QuantizeBackend.CACHE_DIT:
    if isinstance(quantize_config_or_path,
                  QuantizeConfig) and not (quantize_config_or_path.is_svdq()):
      raise ValueError("Pass a component checkpoint directory containing component_manifest.json "
                       "to load native FP8/NVFP4 weights; QuantizeConfig loading only supports "
                       "SVDQuant.")
    if svdq_overrides:
      if not isinstance(quantize_config_or_path, QuantizeConfig):
        raise ValueError("svdq_overrides requires a QuantizeConfig or a component checkpoint "
                         "directory; direct SVDQ checkpoint paths have no config to override.")
      import dataclasses

      quantize_config_or_path = dataclasses.replace(quantize_config_or_path,
                                                    svdq_kwargs={
                                                      **quantize_config_or_path.get_svdq_kwargs(),
                                                      **dict(svdq_overrides),
                                                    })
    from .svdquant.ptq import load_svdq

    return load_svdq(module,
                     quantize_config_or_path,
                     device=device,
                     assign_local=assign_local,
                     tp_rank=tp_rank)

  raise ValueError(f"backend: {backend} does not support module loading now.")


def remove_quantization_stats(module: torch.nn.Module) -> torch.nn.Module:
  """Remove cache-dit quantization bookkeeping attributes from a module.

  SVDQ-FP8 fused-MLP forward patches installed by this quantization flow are reverted and their
  merged weight buffers/hooks are released; other fused forward patches are left untouched. Re-
  quantize a float module to rebuild its pass state.

  :param module: Module that may carry cache-dit quantization metadata.
  :returns: The same module with the quantization-related bookkeeping fields removed from the root
    module and any configured extra quantized modules.
  """

  components_to_quantize = None
  if hasattr(module, "_quantize_config"):
    components_to_quantize = copy.deepcopy(module._quantize_config.components_to_quantize, )

  if isinstance(module, torch.nn.Module):
    from .svdquant.fused_w8a8 import clear_fused_mlp_patches

    clear_fused_mlp_patches(module)

  def _remove_quantization_stats(module: torch.nn.Module) -> None:
    if hasattr(module, "_svdq_cleanup_pending_quantization"):
      module._svdq_cleanup_pending_quantization()
    if hasattr(module, "_quantize_config"):
      del module._quantize_config
    if hasattr(module, "_is_quantized"):
      del module._is_quantized
    if hasattr(module, "_quantize_type"):
      del module._quantize_type
    if hasattr(module, "_exclude_layers"):
      del module._exclude_layers
    if hasattr(module, "_svdq_quantized_layers"):
      del module._svdq_quantized_layers
    if hasattr(module, "_svdq_kwargs"):
      del module._svdq_kwargs
    if hasattr(module, "_svdq_checkpoint_path"):
      del module._svdq_checkpoint_path
    if hasattr(module, "_svdq_runtime_quantize_time_s"):
      del module._svdq_runtime_quantize_time_s
    if hasattr(module, "_svdq_runtime_quantized_after_forwards"):
      del module._svdq_runtime_quantized_after_forwards
    if hasattr(module, "_svdq_fused_mlp_targets"):
      del module._svdq_fused_mlp_targets
    if hasattr(module, "_svdq_fused_mlp_passes"):
      del module._svdq_fused_mlp_passes
    if hasattr(module, "_svdq_fused_mlp_skipped"):
      del module._svdq_fused_mlp_skipped
    if hasattr(module, "_fp8_quantized_layers"):
      del module._fp8_quantized_layers
    if hasattr(module, "_fp8_skipped_layers"):
      del module._fp8_skipped_layers
    if hasattr(module, "_fp8_fused_mlp_targets"):
      del module._fp8_fused_mlp_targets
    if hasattr(module, "_fp8_fused_mlp_skipped"):
      del module._fp8_fused_mlp_skipped
    if hasattr(module, "_fp4_quantized_layers"):
      del module._fp4_quantized_layers
    if hasattr(module, "_fp4_skipped_layers"):
      del module._fp4_skipped_layers
    if hasattr(module, "_fp4_fused_mlp_targets"):
      del module._fp4_fused_mlp_targets
    if hasattr(module, "_fp4_fused_mlp_skipped"):
      del module._fp4_fused_mlp_skipped
    if hasattr(module, "_mxfp4_quantized_layers"):
      del module._mxfp4_quantized_layers
    if hasattr(module, "_mxfp4_skipped_layers"):
      del module._mxfp4_skipped_layers
    if hasattr(module, "_fp6_quantized_layers"):
      del module._fp6_quantized_layers
    if hasattr(module, "_fp6_skipped_layers"):
      del module._fp6_skipped_layers
    if hasattr(module, "_auto_precision_result"):
      del module._auto_precision_result
    if hasattr(module, "_auto_precision_plan"):
      del module._auto_precision_plan

  _remove_quantization_stats(module)

  # Only use 1 depth for the recursion of removing stats in sub modules.
  if components_to_quantize is not None:
    from ..utils import parse_extra_modules

    extra_modules = parse_extra_modules(module, components_to_quantize)
    for extra_module in extra_modules:
      _remove_quantization_stats(extra_module)
  if getattr(module, "_cache_dit_normalization", None) is not None:
    from ..normalization.pipeline import sync_normalization_record

    sync_normalization_record(module, reason="remove_quantization_stats")
  return module
