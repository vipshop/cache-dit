from __future__ import annotations

import dataclasses
import math
import typing as tp
import warnings

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F

from ..config import _SVDQ_NVFP4_RESIDUAL_SCALE_SEARCHES
from ..config import _SVDQ_RUNTIME_KERNELS
from .lowrank import decompose_lowrank_residual
from .packing import adapt_svdq_module_state_dict
from .packing import export_raw_svdq_w4a4_state_dict
from .packing import fp_quantize

CalibrationInputs = torch.Tensor | tp.Iterable[torch.Tensor]

__all__ = [
  "CalibrationInputs",
  "compute_local_weight_span",
  "compute_smooth_scale",
  "standardize_calibration_activations",
  "svdq_layer_candidate_reason",
  "validate_linear_geometry",
]

_CALIBRATE_PRECISIONS = ("low", "medium", "high")
_SVDQ_SMOOTH_STRATEGIES = ("activation", "identity", "weight", "weight_inv", "few_shot")
_WEIGHT_ONLY_SMOOTH_CLAMP_RANGE = (0.25, 4.0)
_FEW_SHOT_RELAX_STRATEGIES = ("fixed", "top", "auto", "stable_auto", "power", "log", "rank")
_FEW_SHOT_LOG_CURVE_STRENGTH = 9.0
_FEW_SHOT_POWER_GAMMA = 2.0
_FEW_SHOT_STABLE_AUTO_BUCKETS = 8
_FEW_SHOT_RELAX_WARN_THRESHOLD = 3.0


def _normalize_svdq_precision(precision: str) -> str:
  if not isinstance(precision, str):
    raise TypeError(f"precision must be a str, got {type(precision)}.")
  normalized = precision.lower()
  if normalized == "w8a8":
    return "fp8"
  if normalized not in {"int4", "nvfp4", "fp8", "w4a8", "w6a6", "fp6", "w1a4", "w2a4", "w3a4"}:
    raise ValueError("precision must be 'int4', 'nvfp4', 'fp8', 'w8a8', 'w4a8', 'w6a6', 'fp6', "
                     f"'w1a4', 'w2a4' or 'w3a4', got {precision!r}.")
  return normalized


def _resolve_svdq_group_size(precision: str) -> int:
  normalized = _normalize_svdq_precision(precision)
  if normalized == "nvfp4":
    return 16
  if normalized in ("fp8", "w4a8"):
    # FP8-activation SVDQ formats keep one scale per output channel, not group scales.
    return 1
  if normalized in ("w6a6", "fp6"):
    # MXFP6 keeps one UE8M0 factor per 32-element block on both sides.
    return 32
  if normalized in ("w1a4", "w2a4", "w3a4"):
    return 16
  return 64


def _validate_svdq_runtime_kernel(precision: str, runtime_kernel: str | None) -> None:
  precision = _normalize_svdq_precision(precision)
  if runtime_kernel is not None and runtime_kernel not in _SVDQ_RUNTIME_KERNELS:
    raise ValueError(f"runtime_kernel must be one of {_SVDQ_RUNTIME_KERNELS} or None; "
                     f"got {runtime_kernel!r}. The deprecated per-implementation selectors are "
                     "rejected; the native runtime now has a single W4A4 GEMM.")
  if precision == "int4" and (runtime_kernel == "cute" or
                              (runtime_kernel or "").startswith("flashinfer")):
    raise ValueError(f"runtime_kernel={runtime_kernel!r} is only supported for SVDQ NVFP4.")


def _validate_svdq_lora_layout(runtime_kernel: str | None, lora_layout: str | None) -> None:
  if lora_layout is not None and lora_layout not in {"native", "row_major"}:
    raise ValueError("lora_layout must be 'native', 'row_major', or None; "
                     f"got {lora_layout!r}.")
  if lora_layout == "row_major" and runtime_kernel != "cute":
    raise ValueError("lora_layout='row_major' is only supported with runtime_kernel='cute'; "
                     "it selects the CuTe producer's row-major BF16 D.")


def _resolve_svdq_quant_mode(quant_type: str | None) -> str:
  if quant_type is None:
    return "ptq"
  if not isinstance(quant_type, str):
    raise TypeError(f"quant_type must be a str or None, got {type(quant_type)}.")
  return "dq" if quant_type.lower().endswith("_dq") else "ptq"


def validate_linear_geometry(
  in_features: int,
  out_features: int,
  *,
  rank: int,
  precision: str = "int4",
) -> None:
  """Validate that a linear layer carries a rank legal for its SVDQ family.

  The allowed ranks come from the single `config.SVDQ_FAMILY_RANKS` authority, so
  configuration validation and per-layer selection never disagree. Weight group alignment
  of `in_features` is not a rank constraint and is absorbed by the runtime K padding in
  `_quantize_from_smooth_scale`.

  :param in_features: Logical input width of the candidate linear layer.
  :param out_features: Logical output width of the candidate linear layer.
  :param rank: Requested low-rank residual rank.
  :param precision: Weight format requested by the quantizer.

  :raises NotImplementedError: If `precision` is not a supported SVDQ precision.
  :raises ValueError: If `rank` is not listed for the resolved family.
  """

  precision = _normalize_svdq_precision(precision)
  from ..config import SVDQ_FAMILY_RANKS

  allowed_ranks = SVDQ_FAMILY_RANKS[precision]
  if rank not in allowed_ranks:
    raise ValueError(f"The SVDQ-{precision.upper()} runtime requires rank {allowed_ranks}, "
                     f"got {rank}.")


def svdq_layer_candidate_reason(
  layer_name: str,
  linear: nn.Module,
  *,
  rank: int,
  precision: str,
  exclude_layers: tp.Sequence[str] = (),
  filter_fn: tp.Any = None,
  candidate_names: tp.Sequence[str] | None = None,
) -> str | None:
  """Return why one linear layer is not an SVDQ candidate, or ``None`` when it is one.

  Online SVDQ quantization and offline streaming conversion must select exactly the same layers,
  so both call this single predicate instead of keeping two copies of the rules. The rules are
  ordered: an explicit ``filter_fn`` replaces the exclude list, and geometry is checked last so
  an excluded layer never raises a rank error.

  :param layer_name: Full module path of the candidate linear layer.
  :param linear: Local floating-point ``nn.Linear`` holding the layer's weight.
  :param rank: Requested low-rank residual rank.
  :param precision: SVDQ precision spelling of the run, such as `int4` or `w2a4`.
  :param exclude_layers: Substrings that exclude a candidate.
  :param filter_fn: Optional callable replacing the exclude list.
  :param candidate_names: Names the layer is known by when matching ``exclude_layers``; defaults
    to ``[layer_name]``.
  :returns: A human-readable skip reason, or ``None`` for a quantizable candidate.
  """

  names = tuple(candidate_names) if candidate_names is not None else (layer_name, )
  if filter_fn is not None:
    from .ptq import _call_with_supported_kwargs

    if not bool(_call_with_supported_kwargs(filter_fn, m=linear, module=linear, name=layer_name)):
      return "filtered by filter_fn"
  elif any(pattern in name for pattern in exclude_layers for name in names):
    return "excluded by exclude_layers"
  try:
    validate_linear_geometry(
      linear.in_features,
      linear.out_features,
      rank=rank,
      precision=precision,
    )
  except (NotImplementedError, ValueError) as exc:
    return str(exc)
  return None


def _pad_to_multiple_128(x: int) -> int:
  """Round up to the nearest multiple of 128 for the SVDQ W4A4 packer/runtime tile."""
  return ((x + 127) // 128) * 128


def _normalize_dtype(torch_dtype: torch.dtype | None, device: torch.device | str) -> torch.dtype:
  if torch_dtype is not None:
    if torch_dtype not in (torch.float16, torch.bfloat16):
      raise ValueError(f"torch_dtype must be torch.float16 or torch.bfloat16, got {torch_dtype}.")
    return torch_dtype
  if isinstance(device, str):
    device = torch.device(device)
  if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
    return torch.bfloat16
  return torch.float16


@torch.inference_mode()
def _iter_standardized_calibration_activations(
  representative_activations: CalibrationInputs,
  *,
  in_features: int,
) -> tp.Iterator[torch.Tensor]:
  tensors = ((representative_activations, ) if isinstance(representative_activations, torch.Tensor)
             else representative_activations)
  found_tensor = False
  for tensor in tensors:
    found_tensor = True
    if not isinstance(tensor, torch.Tensor):
      raise TypeError("representative_activations must be a tensor or a sequence of tensors.")
    if tensor.shape[-1] != in_features:
      raise ValueError(
        f"Expected representative activations with last dim {in_features}, got {tensor.shape[-1]}.")
    yield tensor.reshape(-1, in_features)
  if not found_tensor:
    raise ValueError("At least one representative activation tensor is required.")


@torch.inference_mode()
def standardize_calibration_activations(
  representative_activations: CalibrationInputs,
  *,
  in_features: int,
) -> list[torch.Tensor]:
  """Normalize representative activations into `[tokens, in_features]` tensors.

  :param representative_activations: A tensor or iterable of tensors whose last
    dimension matches `in_features`.
  :param in_features: Expected activation channel dimension.

  :returns: A list of 2D tensors reshaped to `[tokens, in_features]` for calibration.
  """

  return list(
    _iter_standardized_calibration_activations(
      representative_activations,
      in_features=in_features,
    ))


def _repair_invalid_scale(scale: torch.Tensor) -> torch.Tensor:
  scale = scale.clone()
  scale[scale == 0] = 1
  scale[~torch.isfinite(scale)] = 1
  return scale


# The 16 representable FP4 (E2M1) values, ordered so that the index of each value is the nibble
# `fp_quantize` emits for it. Kept in sync with `fp_quantize`'s built-in default codebook, which is
# asserted by `test_svdquant_refine_iters_codebook_matches_packing`.
_NVFP4_CODEBOOK = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
                   -6.0)


@torch.inference_mode()
def _fake_quantize_dequantize_residual(
  residual: torch.Tensor,
  *,
  precision: str,
  math_dtype: torch.dtype,
  torch_dtype: torch.dtype,
  scale_search: str = "default",
) -> torch.Tensor:
  """Simulate a residual quantize/dequantize round-trip entirely in float.

  Used by the SVD alternating-refinement loop to estimate the error pattern that residual
  quantization will leave behind, without touching the bit-packing path. The scales are rounded the
  way `pack_svdq_w4a4_linear_tensors` rounds them, so the simulated error matches what the runtime
  will actually see. Note the asymmetry for NVFP4: the packer divides the weight by the
  `torch_dtype` group scales, but `SVDQWeightPacker.pack_micro_scale` *stores* those group scales as
  FP8 E4M3, so the kernel dequantizes with a slightly different value than the one used to
  normalize. NVFP4 channel scales and INT4 group scales are not micro-scales and stay at
  `torch_dtype` on both sides.

  :param residual: Residual weight matrix with shape `[out_features, in_features]`.
  :param precision: Target weight format, `"int4"` or `"nvfp4"`.
  :param math_dtype: Intermediate dtype used for scale computation and rounding.
  :param torch_dtype: Storage dtype the packer casts scales to before packing.
  :param scale_search: NVFP4 residual block-scale search, forwarded to
    `_compute_nvfp4_channel_and_group_scales`; ignored for INT4.
  :returns: The float dequantized reconstruction of `residual`, same shape and dtype.
  """

  out_features, in_features = residual.shape
  residual_math = residual.to(dtype=math_dtype)
  if _normalize_svdq_precision(precision) == "nvfp4":
    group_size = _resolve_svdq_group_size("nvfp4")
    channel_scales, group_scales = _compute_nvfp4_channel_and_group_scales(
      residual,
      math_dtype=math_dtype,
      output_dtype=torch_dtype,
      scale_search=scale_search,
    )
    channel_scales = channel_scales.to(dtype=math_dtype)
    group_scales = group_scales.to(dtype=math_dtype)
    stored_group_scales = group_scales.to(dtype=torch.float8_e4m3fn).to(dtype=math_dtype)
    codebook = torch.tensor(_NVFP4_CODEBOOK, dtype=math_dtype, device=residual.device)
    grouped = residual_math.view(out_features, 1, in_features // group_size, group_size)
    codes = fp_quantize(grouped / channel_scales / group_scales, codebook=codebook)
    dequantized = codebook[codes] * stored_group_scales * channel_scales
    dequantized = dequantized.view(out_features, in_features)
  else:
    group_size = _resolve_svdq_group_size("int4")
    group_scales = _compute_group_scales(
      residual,
      group_size=group_size,
      math_dtype=math_dtype,
      output_dtype=torch_dtype,
    ).to(dtype=math_dtype)
    grouped = residual_math.view(out_features, 1, in_features // group_size, group_size)
    codes = (grouped / group_scales).round_().clamp_(-8, 7)
    dequantized = (codes * group_scales).view(out_features, in_features)

  return dequantized.to(dtype=residual.dtype)


@torch.inference_mode()
def _refine_lowrank_split(
  smoothed_weight: torch.Tensor,
  rank: int,
  *,
  refine_iters: int,
  precision: str,
  calibrate_precision: str,
  math_dtype: torch.dtype,
  torch_dtype: torch.dtype,
  scale_search: str = "default",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Split a smoothed weight into low-rank factors and residual, optionally refining the split.

  With `refine_iters=0` this is exactly `decompose_lowrank_residual`. Each additional round refits
  the factors against `smoothed_weight - dequant(quantize(residual))`, so the low-rank branch can
  absorb the error pattern residual quantization leaves behind instead of only the smoothed
  weight's static singular directions.

  The residual is always re-anchored on `smoothed_weight` rather than on the refit target: it is
  quantized and packed independently of the factors, so the runtime evaluates
  `up @ down + quantize(residual)`. A residual left relative to the refit target would make that
  sum subtract the previous round's correction a second time.

  :param smoothed_weight: Smoothed weight matrix with shape `[out_features, in_features]`.
  :param rank: Target rank for the low-rank branch. Refinement is skipped when `rank == 0`, where
    the factors are empty and there is nothing to refit.
  :param refine_iters: Number of alternating refinement rounds. `0` keeps the one-shot split.
  :param precision: Target weight format for the residual branch, `"int4"` or `"nvfp4"`.
  :param calibrate_precision: SVD precision route, forwarded as `svd_precision`.
  :param math_dtype: Intermediate dtype for the residual quantization simulation.
  :param torch_dtype: Output dtype for the returned tensors.
  :param scale_search: NVFP4 residual block-scale search used by the simulated
    quantize/dequantize round of each refinement iteration.
  :returns: A tuple `(down, up, residual)` matching `decompose_lowrank_residual`'s contract.
  """

  lowrank_down, lowrank_up, residual = decompose_lowrank_residual(
    smoothed_weight,
    rank,
    output_dtype=torch_dtype,
    svd_precision=calibrate_precision,
  )
  # Re-anchor in the dtype `decompose_lowrank_residual` uses internally for this subtraction:
  # float64 on the "high" route, float32 otherwise, since bf16/fp16 SVD is unsupported and falls
  # back to float32 there. `math_dtype` is the raw `torch_dtype` when `calibrate_precision="low"`,
  # and reconstructing in bf16/fp16 loses enough precision to drift the next round's refit target.
  refine_dtype = (torch.float64 if _normalize_calibrate_precision(calibrate_precision) == "high"
                  else torch.promote_types(math_dtype, torch.float32))
  for _ in range(refine_iters if rank > 0 else 0):
    refit_target = smoothed_weight - _fake_quantize_dequantize_residual(
      residual,
      precision=precision,
      math_dtype=math_dtype,
      torch_dtype=torch_dtype,
      scale_search=scale_search,
    )
    lowrank_down, lowrank_up, _ = decompose_lowrank_residual(
      refit_target,
      rank,
      output_dtype=torch_dtype,
      svd_precision=calibrate_precision,
    )
    reconstructed = lowrank_up.to(dtype=refine_dtype) @ lowrank_down.to(dtype=refine_dtype)
    residual = (smoothed_weight.to(dtype=refine_dtype) - reconstructed).to(dtype=torch_dtype)

  return lowrank_down, lowrank_up, residual


def _normalize_calibrate_precision(calibrate_precision: str) -> str:
  if not isinstance(calibrate_precision, str):
    raise TypeError(f"calibrate_precision must be a str, got {type(calibrate_precision)}.")
  normalized = calibrate_precision.lower()
  if normalized not in _CALIBRATE_PRECISIONS:
    raise ValueError(
      f"calibrate_precision must be one of {_CALIBRATE_PRECISIONS}, got {calibrate_precision!r}.")
  return normalized


def _resolve_math_dtype(torch_dtype: torch.dtype, calibrate_precision: str) -> torch.dtype:
  calibrate_precision = _normalize_calibrate_precision(calibrate_precision)
  return torch_dtype if calibrate_precision == "low" else torch.float32


def _normalize_svdq_smooth_strategy(smooth_strategy: str) -> str:
  if not isinstance(smooth_strategy, str):
    raise TypeError(f"smooth_strategy must be a str, got {type(smooth_strategy)}.")
  normalized = smooth_strategy.lower()
  if normalized not in _SVDQ_SMOOTH_STRATEGIES:
    raise ValueError(
      f"smooth_strategy must be one of {_SVDQ_SMOOTH_STRATEGIES}, got {smooth_strategy!r}.")
  return normalized


def _validate_few_shot_relax_factor(relax_factor: float) -> float:
  if isinstance(relax_factor, bool) or not isinstance(relax_factor, (int, float)):
    raise TypeError(f"relax_factor must be a float, got {type(relax_factor)}.")
  resolved = float(relax_factor)
  if resolved < 1.0:
    raise ValueError(f"relax_factor must be >= 1.0, got {relax_factor}.")
  return resolved


def _validate_few_shot_relax_top_ratio(relax_top_ratio: float) -> float:
  if isinstance(relax_top_ratio, bool) or not isinstance(relax_top_ratio, (int, float)):
    raise TypeError(f"relax_top_ratio must be a float, got {type(relax_top_ratio)}.")
  resolved = float(relax_top_ratio)
  if not 0.0 < resolved <= 1.0:
    raise ValueError(f"relax_top_ratio must be in the range (0, 1], got {relax_top_ratio}.")
  return resolved


def _normalize_few_shot_relax_strategy(relax_strategy: str) -> str:
  if not isinstance(relax_strategy, str):
    raise TypeError(f"relax_strategy must be a str, got {type(relax_strategy)}.")
  normalized = relax_strategy.lower()
  if normalized == "top_q4":
    normalized = "top"
  if normalized not in _FEW_SHOT_RELAX_STRATEGIES:
    raise ValueError(
      f"relax_strategy must be one of {_FEW_SHOT_RELAX_STRATEGIES} or the alias 'top_q4', got "
      f"{relax_strategy!r}.")
  return normalized


def _warn_about_aggressive_few_shot_relax_factor(relax_factor: float) -> None:
  if relax_factor <= _FEW_SHOT_RELAX_WARN_THRESHOLD:
    return
  warnings.warn(
    f"relax_factor={relax_factor} is aggressive for SVDQ few-shot relaxation and may oversmooth "
    "or blur outputs. Prefer values around 1.5-2.5 first, then tune relax_strategy or "
    "relax_top_ratio if more headroom is needed.",
    RuntimeWarning,
    stacklevel=3,
  )


@torch.inference_mode()
def _map_few_shot_response_to_multipliers(
  response: torch.Tensor,
  *,
  relax_factor: float,
) -> torch.Tensor:
  """Map a normalized relax response to the per-channel activation-span multiplier.

  The input `response` is interpreted as a dimensionless score in `[0, 1]`:

  - `response = 0` means "keep the original activation span unchanged"
  - `response = 1` means "apply the configured maximum relax factor to activation span"

  We intentionally clamp the response to `[0, 1]` before the affine map

  `multiplier = 1 + response * (relax_factor - 1)`

  so the final multiplier is guaranteed to stay inside `[1, relax_factor]`. This bound matters for
  two reasons:

  - it prevents numerical overshoot caused by floating-point noise or future response builders that
    might otherwise emit values outside the normalized range;
  - combined with the invariant `relax_factor >= 1`, it guarantees `multiplier >= 1`, so the final
    relaxed activation span `a_relaxed = a_orig * multiplier` never shrinks the original observed
    activation maxima.

  The important detail is that we do not multiply the whole activation-span vector by a single global
  `relax_factor`. A uniform rescale would preserve every channel-to-channel ratio exactly, so it
  would only shift the whole vector upward without changing its shape. That does not mimic the
  effect of observing more calibration samples, because longer observation windows usually increase
  the maxima of "outlier-prone" channels more than stable channels. The response vector therefore
  acts as a per-channel gate that lets high-risk channels expand more aggressively than low-risk
  ones.

  :param response: Per-channel normalized relax response.
  :param relax_factor: Maximum multiplicative activation-span relax factor. Must be >= 1.
  :returns: Per-channel activation-span multipliers in `[1, relax_factor]`.
  """

  if response.ndim != 1:
    raise ValueError(f"response must be a 1D tensor, got shape {tuple(response.shape)}.")
  response = response.clamp_(0.0, 1.0)
  # After clamping, the affine map sends 0 -> 1 and 1 -> relax_factor. Because relax_factor is
  # constrained to be >= 1, every channel either keeps its original activation span or is
  # amplified. No channel can be attenuated by this step.
  return response.mul_(relax_factor - 1.0).add_(1.0)


@torch.inference_mode()
def _build_few_shot_relax_response(
  activation_span: torch.Tensor,
  *,
  relax_top_ratio: float,
  relax_strategy: str,
) -> torch.Tensor:
  """Build a normalized `[0, 1]` relax response from a per-channel activation-span vector.

  The output of this function is not the final multiplier yet. Instead, it builds a monotonic
  response variable `r_i` that is later converted to the final multiplier by
  `_map_few_shot_response_to_multipliers()`.

  The modeling intuition is: few-shot mode only sees a small number of runtime samples, so the
  observed activation span is a lower-confidence estimate of what the layer would look like after a
  longer run. If we had seen more samples, channels that already exhibit larger activation maxima are
  also the channels most likely to encounter even larger future activation maxima. In other words,
  a large current activation span is treated as a proxy for higher outlier probability under a longer
  observation horizon.

  Because of that, the relaxation must be channel-wise and monotonic rather than a single uniform
  multiplication. Directly applying `activation_span *= relax_factor` would enlarge every channel by
  the same proportion, preserve the original vector shape, and therefore fail to create any extra
  smoothing preference between stable channels and outlier-prone channels. The role of this
  function is precisely to reshape that vector: channels with stronger outlier evidence receive a
  larger response, while conservative channels stay closer to 0.

  Let `a_i` be the original activation span for channel `i`, `tau` the quantile threshold determined
  by `few_shot_relax_top_ratio`, and `a_min` the minimum activation span in the current layer. The
  strategy-specific response definitions are:

  - `fixed`:
      `r_i = 0`
    This disables the relax step entirely. After the final affine map every multiplier stays at 1,
    so the runtime activation span is exactly the original few-shot observed activation span. It is
    useful as a control/baseline when we want few-shot activation collection without any extra
    channel-wise amplification before recomputing smooth scale.

  - `top`:
      `r_i = 1[a_i >= tau]`
    Only channels at or above the threshold receive the maximum relax factor; all other channels are
    left unchanged after the affine map. The corresponding smooth scale is then recomputed from the
    relaxed activation span and the unchanged weight span.

  - `auto`:
      `r_i = clip((a_i - a_min) / (tau - a_min), 0, 1)`
    This is a linear ramp. Small activation spans stay near 0, larger activation spans move toward
    1, and all channels at or above the threshold saturate to the same maximum relax factor.

  - `stable_auto`:
      `r_i = round(B * auto_i) / B`, with a small fixed bucket count `B`
    This keeps the same magnitude-aware linear ramp as `auto`, but snaps nearby channels to a
    shared response bucket before the final affine map. The goal is not to make the whole runtime
    path bitwise deterministic; rather, it makes the relax policy less sensitive to small
    first-forward activation-span fluctuations, so repeated few-shot runs are more likely to land
    on the same per-channel relax multipliers.

  - `power`:
      `r_i = auto_i ** gamma`, with `gamma > 1`
    This convex transform suppresses the low/mid channels relative to `auto`, so the amplification
    budget is concentrated more aggressively on the largest activation spans.

  - `log`:
      `r_i = log(1 + k * auto_i) / log(1 + k)`
    This concave transform raises the low/mid channels earlier than `auto`, while still saturating
    to 1 at the threshold.

  - `rank`:
      `r_i = clip(rank_percentile_i / threshold_q, 0, 1)`
    This uses the channel order statistics instead of raw activation-span gaps. It is useful when the
    layer contains extreme outliers and we want the relax policy to depend more on relative rank than
    on the exact numeric spacing between channels.

  :param activation_span: Original per-channel activation-span vector.
  :param relax_top_ratio: Fraction of top channels used to determine the saturation threshold.
  :param relax_strategy: Strategy name.
  :returns: A normalized per-channel response vector in `[0, 1]`.
  """

  relax_strategy = _normalize_few_shot_relax_strategy(relax_strategy)
  activation_float = activation_span.float()
  if relax_strategy == "fixed":
    # `fixed` is the explicit no-op baseline: every response stays at 0, so the later affine map
    # produces multiplier = 1 for every channel and the original activation span is preserved.
    return torch.zeros_like(activation_float)
  threshold_q = max(0.0, 1.0 - relax_top_ratio)
  threshold = torch.quantile(activation_float, threshold_q)

  if relax_strategy == "top":
    # Hard indicator response: channels above the threshold map to 1, others to 0. After the final
    # affine map this becomes multiplier = relax_factor for the top set and multiplier = 1 for the
    # rest, i.e. non-top channels keep their original activation span.
    #
    # Interpretation: if we only trust the most extreme channels to be genuinely outlier-prone,
    # we relax only that top subset and leave the rest untouched. This is the most conservative way
    # to approximate "seeing more samples" without globally inflating the whole layer.
    response = torch.zeros_like(activation_float)
    response[activation_float >= threshold] = 1.0
    return response

  lower = activation_float.amin()
  if not torch.isfinite(lower) or not torch.isfinite(threshold):
    return torch.zeros_like(activation_float)
  if threshold <= lower:
    # Degenerate case: all channels collapse to the same activation span (or the threshold is numerically
    # indistinguishable from the minimum). In that situation there is no meaningful ordering, so all
    # channels receive the saturated response.
    return torch.ones_like(activation_float)

  # Normalize the observed activation spans into a response coordinate where 0 corresponds to the
  # smallest/most stable channel in the layer and 1 corresponds to the saturation threshold for the
  # selected top ratio. This is the key step that turns absolute activation magnitude into a per-channel
  # "future outlier likelihood" score. We use this normalized score instead of a single scalar so
  # that different channels can grow by different amounts.
  normalized = activation_float.sub(lower).div_(threshold - lower).clamp_(0.0, 1.0)
  if relax_strategy == "auto":
    # Linear ramp from the layer minimum to the threshold. Larger activation spans imply larger
    # normalized response, so after the affine map the final relax multiplier increases linearly
    # with the observed few-shot activation span until it saturates at the threshold.
    #
    # Interpretation: this is the default "more samples -> larger current outliers grow more"
    # heuristic. Every channel can expand, but the expansion is proportional to how extreme its
    # current activation span already looks.
    return normalized
  if relax_strategy == "stable_auto":
    # Bucketized linear ramp: preserve the same magnitude-aware ordering as `auto`, but snap the
    # response to a small number of evenly spaced levels. This damps run-to-run jitter when the
    # first observed activation spans move slightly yet should still imply the same coarse relax
    # decision.
    return normalized.mul(_FEW_SHOT_STABLE_AUTO_BUCKETS).add_(0.5).floor_().div_(
      _FEW_SHOT_STABLE_AUTO_BUCKETS)
  if relax_strategy == "power":
    # Convex curve: relative to `auto`, this keeps low/mid channels closer to 0 and allocates more
    # of the amplification budget to the largest channels near the threshold.
    #
    # Interpretation: use this when you believe future extra samples will mostly strengthen the
    # already-extreme channels, not the moderate ones. It is a sharper outlier-prior than `auto`.
    return normalized.pow(_FEW_SHOT_POWER_GAMMA)
  if relax_strategy == "log":
    # Concave curve: relative to `auto`, this lifts low/mid channels earlier, but still saturates at
    # 1 near the threshold. It is useful when we want a broader, softer amplification profile.
    #
    # Interpretation: use this when you expect additional samples to reveal somewhat broader tail
    # behavior, so mid-ranked channels should also receive noticeable relaxation instead of focusing
    # almost entirely on the very largest channels.
    return torch.log1p(_FEW_SHOT_LOG_CURVE_STRENGTH * normalized).div_(
      math.log1p(_FEW_SHOT_LOG_CURVE_STRENGTH))
  if relax_strategy == "rank":
    if activation_float.numel() <= 1:
      return torch.ones_like(activation_float)
    # Rank-based response: ignore the exact magnitude gaps and convert the sorted channel order to a
    # percentile in [0, 1]. This makes the relax policy depend on relative ordering rather than raw
    # scale distance, which is often more robust when a few channels are extreme outliers.
    #
    # Interpretation: this says "I trust the ordering more than the absolute spacing". Even if one
    # channel is numerically much larger than the others, we do not let that single gap dominate the
    # entire response curve; we only use the fact that it ranks near the top.
    order = torch.argsort(activation_float, stable=True)
    rank_fraction = torch.empty_like(activation_float)
    rank_fraction[order] = torch.linspace(
      0.0,
      1.0,
      steps=activation_float.numel(),
      dtype=activation_float.dtype,
      device=activation_float.device,
    )
    if threshold_q <= 0.0:
      return torch.ones_like(rank_fraction)
    return rank_fraction.div_(threshold_q).clamp_(0.0, 1.0)
  raise AssertionError(f"Unhandled few-shot relax strategy: {relax_strategy}.")


@torch.inference_mode()
def compute_smooth_scale(
  activation_span: torch.Tensor,
  weight_span: torch.Tensor,
  *,
  alpha: float = 0.5,
  math_dtype: torch.dtype = torch.float32,
  output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
  """Compute the per-input-channel smoothing factor used by SVDQ.

  :param activation_span: Per-channel activation maxima for the representative data.
  :param weight_span: Per-channel weight maxima for the source linear layer.
  :param alpha: SmoothQuant interpolation factor in `[0, 1]`.
  :param math_dtype: Intermediate dtype used for the scale computation.
  :param output_dtype: Optional dtype for the returned scale tensor.
  :returns: A 1D tensor of per-input-channel smoothing factors.
  """

  if not 0.0 <= alpha <= 1.0:
    raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
  beta = 1.0 - alpha
  smooth_scale = activation_span.to(dtype=math_dtype).pow(alpha)
  if beta > 0:
    smooth_scale = smooth_scale.div_(weight_span.to(dtype=math_dtype).pow(beta))
  smooth_scale = _repair_invalid_scale(smooth_scale)
  if output_dtype is not None:
    smooth_scale = smooth_scale.to(dtype=output_dtype)
  return smooth_scale


@torch.inference_mode()
def _apply_few_shot_relaxation(
  activation_span: torch.Tensor,
  weight_span: torch.Tensor,
  *,
  alpha: float = 0.5,
  relax_factor: float = 1.5,
  relax_top_ratio: float = 0.25,
  relax_strategy: str = "auto",
  math_dtype: torch.dtype = torch.float32,
  output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Relax few-shot activation spans, then recompute smooth scales.

  The few-shot policy is applied to `activation_span`, because the uncertainty being compensated is
  the limited number of observed runtime activations, not the already-mixed smooth scale. After the
  activation span is relaxed, the function recomputes both the original and relaxed smooth scales
  with the same `weight_span` and SmoothQuant exponent `alpha`.

  :param activation_span: The base few-shot activation-span vector.
  :param weight_span: The per-channel weight-span vector used to derive smooth scale.
  :param alpha: SmoothQuant interpolation factor used during the smooth-scale recomputation.
  :param relax_factor: Maximum multiplicative factor applied to activation-span relaxation. Because
    it is constrained to be >= 1, the relaxed activation span is guaranteed not to be smaller than
    the original one. The `fixed` strategy ignores this value because it performs no relaxation.
  :param relax_top_ratio: Fraction of channels used to define the relax threshold. The `fixed`
    strategy ignores this value because it performs no relaxation.
  :param relax_strategy: Relax strategy. `fixed` preserves the original few-shot activation span,
    `top` keeps channels below the threshold unchanged, and the other strategies build a monotonic
    response from activation span and then map that response into the multiplicative interval
    `[1, relax_factor]`.
  :param math_dtype: Intermediate dtype used for activation-span relaxation and smooth-scale
    recomputation.
  :param output_dtype: Optional dtype for the returned smooth-scale tensors.
  :returns: A tuple `(relaxed_smooth_scale, original_smooth_scale)`.
  """

  if activation_span.ndim != 1:
    raise ValueError(
      f"activation_span must be a 1D tensor, got shape {tuple(activation_span.shape)}.")
  if weight_span.ndim != 1:
    raise ValueError(f"weight_span must be a 1D tensor, got shape {tuple(weight_span.shape)}.")
  if activation_span.shape != weight_span.shape:
    raise ValueError("activation_span and weight_span must have the same shape, got "
                     f"{tuple(activation_span.shape)} and {tuple(weight_span.shape)}.")
  if not 0.0 <= alpha <= 1.0:
    raise ValueError(f"alpha must be in [0, 1], got {alpha}.")

  relax_strategy = _normalize_few_shot_relax_strategy(relax_strategy)
  activation_span = activation_span.to(device=weight_span.device, dtype=math_dtype)
  weight_span = weight_span.to(device=weight_span.device, dtype=math_dtype)
  original = compute_smooth_scale(
    activation_span,
    weight_span,
    alpha=alpha,
    math_dtype=math_dtype,
    output_dtype=output_dtype,
  )
  if relax_strategy == "fixed":
    preserved = original if output_dtype is None else original.to(dtype=output_dtype)
    return preserved.clone(), preserved

  relax_factor = _validate_few_shot_relax_factor(relax_factor)
  _warn_about_aggressive_few_shot_relax_factor(relax_factor)
  relax_top_ratio = _validate_few_shot_relax_top_ratio(relax_top_ratio)
  relax_response = _build_few_shot_relax_response(
    activation_span,
    relax_top_ratio=relax_top_ratio,
    relax_strategy=relax_strategy,
  )
  multipliers = _map_few_shot_response_to_multipliers(
    relax_response,
    relax_factor=relax_factor,
  )
  # Relax the activation statistics first, then recompute the mixed smooth scale with the same
  # weight span. Because the activation multiplier is >= 1 and alpha >= 0, the recomputed smooth
  # scale is also guaranteed not to shrink.
  relaxed_activation_span = activation_span.mul(multipliers)
  relaxed = compute_smooth_scale(
    relaxed_activation_span,
    weight_span,
    alpha=alpha,
    math_dtype=math_dtype,
    output_dtype=output_dtype,
  )
  return relaxed, original


@torch.inference_mode()
def _compute_weight_only_smooth_scale(
  weight_span: torch.Tensor,
  *,
  alpha: float = 0.5,
  inverse: bool = False,
  math_dtype: torch.dtype = torch.float32,
  output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
  """Compute a purely weight-derived smooth factor for experimental DQ.

  This heuristic treats the activation proxy as a constant one-vector, which reduces SVDQ smoothing
  to a weight-only power law. The default direction (`inverse=False`) equalizes weight spans via
  inverse scaling; the inverse direction (`inverse=True`) intentionally pushes more quantization
  difficulty toward the weight tensor so activation channels may become easier to quantize. The
  resulting scale is then normalized to unit geometric mean and clamped to a conservative range so
  it remains numerically stable for the existing W4A4 runtime.

  :param weight_span: Per-channel weight maxima for the source linear layer.
  :param alpha: SmoothQuant interpolation factor in `[0, 1]`.
  :param inverse: Whether to flip the exponent sign and bias the heuristic toward easier activation
    quantization instead of easier weight quantization.
  :param math_dtype: Intermediate dtype used for the scale computation.
  :param output_dtype: Optional dtype for the returned scale tensor.
  :returns: A 1D tensor of per-input-channel smoothing factors.
  """

  if not 0.0 <= alpha <= 1.0:
    raise ValueError(f"alpha must be in [0, 1], got {alpha}.")

  beta = 1.0 - alpha
  if beta == 0.0:
    smooth_scale = torch.ones_like(weight_span, dtype=math_dtype)
  else:
    exponent = beta if inverse else -beta
    smooth_scale = weight_span.to(dtype=math_dtype).pow(exponent)
  smooth_scale = _repair_invalid_scale(smooth_scale)

  log_scale = smooth_scale.log()
  geometric_mean = log_scale.mean().exp()
  if torch.isfinite(geometric_mean) and geometric_mean > 0:
    smooth_scale = smooth_scale.div_(geometric_mean)

  clamp_min, clamp_max = _WEIGHT_ONLY_SMOOTH_CLAMP_RANGE
  smooth_scale = smooth_scale.clamp_(min=clamp_min, max=clamp_max)
  smooth_scale = _repair_invalid_scale(smooth_scale)
  if output_dtype is not None:
    smooth_scale = smooth_scale.to(dtype=output_dtype)
  return smooth_scale


@torch.inference_mode()
def _compute_group_scales(
  weight: torch.Tensor,
  group_size: int = 64,
  *,
  math_dtype: torch.dtype = torch.float32,
  output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
  """Compute per-group weight scales from the residual weight matrix.

  :param weight: Residual weight matrix with shape `[out_features, in_features]`.
  :param group_size: Number of input channels covered by each scale value.
  :param math_dtype: Intermediate dtype used during the reduction.
  :param output_dtype: Optional dtype for the returned scale tensor.
  :returns: A scale tensor with shape `[out_features, 1, num_groups, 1]` compatible with the
    packing/export path.
  """

  out_features, in_features = weight.shape
  if in_features % group_size != 0:
    raise ValueError(f"Expected in_features divisible by {group_size}, got {in_features}.")
  weight = weight.to(dtype=math_dtype).view(out_features, 1, in_features // group_size, group_size)
  scales = weight.abs().amax(dim=-1, keepdim=True).div_(7.0)
  scales = _repair_invalid_scale(scales)
  if output_dtype is not None:
    scales = scales.to(dtype=output_dtype)
  return scales


def _resolve_nvfp4_residual_scale_search(scale_search: str) -> str:
  if not isinstance(scale_search, str):
    raise TypeError(f"nvfp4_residual_scale_search must be a str, got {type(scale_search)}.")
  normalized = scale_search.lower()
  if normalized not in _SVDQ_NVFP4_RESIDUAL_SCALE_SEARCHES:
    raise ValueError(f"nvfp4_residual_scale_search must be one of "
                     f"{_SVDQ_NVFP4_RESIDUAL_SCALE_SEARCHES}, got {scale_search!r}.")
  return normalized


def _nvfp4_four_over_six_residual_scales(
  weight: torch.Tensor,
  *,
  output_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Select per-16 residual block scales from M=6 and M=4 candidates by local MSE.

  Mirrors the native NVFP4 Four Over Six weight-scale search: the per-row channel scale uses a
  ``6 * 256`` denominator so the ``M=4`` E4M3 block scale peaks at 384, below the 448 E4M3
  maximum, and each 16-value block picks whichever candidate minimizes its quantized block MSE.
  Selection normalizes with the stored channel scale, so the chosen block scales are the exact
  E4M3 values the packer later writes into ``wcscales``.

  :param weight: Residual weight matrix with shape `[out_features, in_features]`.
  :param output_dtype: Dtype the packer stores the channel and block scales in, or `None` to keep
    float32 scales.
  :returns: `(channel_scales, group_scales)` with shapes `[out_features, 1, 1, 1]` and
    `[out_features, 1, in_features // 16, 1]`.
  """
  out_features, in_features = weight.shape
  group_size = _resolve_svdq_group_size("nvfp4")
  if in_features % group_size != 0:
    raise ValueError(f"Expected in_features divisible by {group_size}, got {in_features}.")
  num_groups = in_features // group_size
  weight_f32 = weight.to(dtype=torch.float32).view(out_features, 1, num_groups, group_size)
  block_absmax = weight_f32.abs().amax(dim=-1, keepdim=True)
  channel_scales = _repair_invalid_scale(block_absmax.amax(dim=2, keepdim=True).div(256.0 * 6.0))
  if output_dtype is not None:
    channel_scales = channel_scales.to(dtype=output_dtype)
  channel_f32 = channel_scales.to(dtype=torch.float32)
  normalized = weight_f32.div(channel_f32)
  block_absmax_norm = normalized.abs().amax(dim=-1, keepdim=True)
  scale6 = _repair_invalid_scale(block_absmax_norm.div(6.0)).to(torch.float8_e4m3fn)
  scale4 = _repair_invalid_scale(block_absmax_norm.div(4.0)).to(torch.float8_e4m3fn)
  scale6_f32 = scale6.to(dtype=torch.float32)
  scale4_f32 = scale4.to(dtype=torch.float32)
  codebook = torch.tensor(_NVFP4_CODEBOOK, dtype=torch.float32, device=weight.device)
  tiny = torch.finfo(torch.float32).tiny
  codes6 = fp_quantize(normalized.div(scale6_f32.clamp_min(tiny)), codebook=codebook)
  codes4 = fp_quantize(normalized.div(scale4_f32.clamp_min(tiny)), codebook=codebook)
  mse6 = (codebook[codes6] * scale6_f32 - normalized).pow(2).mean(dim=-1, keepdim=True)
  mse4 = (codebook[codes4] * scale4_f32 - normalized).pow(2).mean(dim=-1, keepdim=True)
  group_scales = torch.where(mse4 < mse6, scale4_f32, scale6_f32)
  # An E4M3 subnormal underflow would make the packer divide by a zero block scale; floor the
  # selected scale at the smallest positive E4M3 value instead.
  min_scale = torch.tensor(2.0 ** -9, dtype=torch.float32, device=weight.device)
  group_scales = torch.where(group_scales > 0, group_scales, min_scale)
  if output_dtype is not None:
    group_scales = group_scales.to(dtype=output_dtype)
  return channel_scales, group_scales


@torch.inference_mode()
def _compute_nvfp4_channel_and_group_scales(
  weight: torch.Tensor,
  *,
  math_dtype: torch.dtype = torch.float32,
  output_dtype: torch.dtype | None = None,
  scale_search: str = "default",
) -> tuple[torch.Tensor, torch.Tensor]:
  """Compute NVFP4 channel and per-16 block scales for a residual weight matrix.

  :param weight: Residual weight matrix with shape `[out_features, in_features]`.
  :param math_dtype: Intermediate dtype used by the default rounding path.
  :param output_dtype: Optional dtype for the returned scale tensors.
  :param scale_search: NVFP4 residual block-scale packing search. `"default"` keeps the original
    per-row `448 * 6` round-to-nearest scales; `"4o6"` selects per-16 M=6/M=4 E4M3 block scales by
    local MSE under a `6 * 256` channel denominator.
  :returns: A tuple `(channel_scales, group_scales)` with shapes `[out_features, 1, 1, 1]` and
    `[out_features, 1, in_features // 16, 1]`.
  """
  search = _resolve_nvfp4_residual_scale_search(scale_search)
  if search == "4o6":
    return _nvfp4_four_over_six_residual_scales(weight, output_dtype=output_dtype)

  out_features, in_features = weight.shape
  group_size = _resolve_svdq_group_size("nvfp4")
  if in_features % group_size != 0:
    raise ValueError(f"Expected in_features divisible by {group_size}, got {in_features}.")

  weight = weight.to(dtype=math_dtype).view(out_features, 1, in_features // group_size, group_size)
  group_absmax = weight.abs().amax(dim=-1, keepdim=True)
  channel_scales = group_absmax.amax(dim=2, keepdim=True).div_(448.0 * 6.0)
  channel_scales = _repair_invalid_scale(channel_scales)
  group_scales = group_absmax.div(channel_scales).div_(6.0)
  group_scales = _repair_invalid_scale(group_scales)
  if output_dtype is not None:
    group_scales = group_scales.to(dtype=output_dtype)
    channel_scales = channel_scales.to(dtype=output_dtype)
  return channel_scales, group_scales


@torch.inference_mode()
def _compute_batch_activation_span(
  tensor: torch.Tensor,
  *,
  device: torch.device,
  torch_dtype: torch.dtype,
  math_dtype: torch.dtype,
) -> torch.Tensor:
  device_tensor = tensor.to(device=device, dtype=torch_dtype)
  batch_span = device_tensor.to(dtype=math_dtype).abs().amax(dim=0).to(device="cpu")
  del device_tensor
  return batch_span


def compute_svdq_activation_span(
  x_local: torch.Tensor,
  *,
  math_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
  """Return the per-input-channel activation span of one local activation batch.

  The span is the absolute maximum per input channel, accumulated in ``math_dtype``. This is a
  small public/testable helper for the abs-max reduction: production collection uses
  ``SVDQPTQCalibrator``/``_compute_batch_activation_span`` (W4A4, casting to ``torch_dtype`` first)
  and ``wNaN`` hook collectors (non-W4A4, native activation dtype) directly.

  :param x_local: Local activation tensor whose last dimension indexes the layer input channels.
    A ``DTensor`` must be unwrapped by the caller (`x_local.to_local()`) so the span arithmetic
    never triggers a redistribution.
  :param math_dtype: Accumulation dtype; only upcasts (`torch.float32` or `torch.float64`) are
    accepted so a span can never be rounded below the precision of the observation.
  :returns: 1-D non-negative span vector with one entry per input channel.
  :raises ValueError: If `math_dtype` is not an upcast target or `x_local` carries no channel
    dimension.
  """

  if math_dtype not in (torch.float32, torch.float64):
    raise ValueError("compute_svdq_activation_span never rounds the observation: math_dtype must "
                     f"be torch.float32 or torch.float64, got {math_dtype}.")
  if x_local.ndim == 0:
    raise ValueError("compute_svdq_activation_span needs a channel dimension, got a scalar "
                     "activation.")
  detached = x_local.detach()
  return detached.abs().to(dtype=math_dtype).reshape(-1, detached.shape[-1]).amax(dim=0)


@dataclasses.dataclass
class _ActivationSpanAccumulator:
  """Streaming accumulator for per-channel activation spans.

  The accumulator keeps calibration memory bounded by reducing each observed batch to a single
  `[in_features]` span vector and periodically merging buffered spans on CPU.
  """

  device: torch.device
  torch_dtype: torch.dtype
  math_dtype: torch.dtype
  flush_sample_count: int | None = 1
  flush_cpu_bytes: int | None = None
  buffered_spans: list[torch.Tensor] = dataclasses.field(default_factory=list)
  activation_span: torch.Tensor | None = None
  buffered_cpu_bytes: int = 0
  observed_samples: int = 0

  def add_tensor(self, tensor: torch.Tensor) -> None:
    self.add_span(
      _compute_batch_activation_span(
        tensor,
        device=self.device,
        torch_dtype=self.torch_dtype,
        math_dtype=self.math_dtype,
      ))

  def add_span(self, span: torch.Tensor) -> None:
    cpu_span = span.to(device="cpu", dtype=self.math_dtype)
    self.buffered_spans.append(cpu_span)
    self.buffered_cpu_bytes += cpu_span.numel() * cpu_span.element_size()
    self.observed_samples += 1
    if self._should_flush():
      self.flush()

  def _should_flush(self) -> bool:
    sample_limit_reached = (self.flush_sample_count is not None
                            and len(self.buffered_spans) >= self.flush_sample_count)
    cpu_bytes_limit_reached = (self.flush_cpu_bytes is not None
                               and self.buffered_cpu_bytes >= self.flush_cpu_bytes)
    return sample_limit_reached or cpu_bytes_limit_reached

  def flush(self) -> None:
    if not self.buffered_spans:
      return

    if len(self.buffered_spans) == 1:
      chunk_span = self.buffered_spans[0]
    else:
      chunk_span = torch.stack(self.buffered_spans, dim=0).amax(dim=0)

    if self.activation_span is None:
      self.activation_span = chunk_span
    else:
      self.activation_span = torch.maximum(self.activation_span, chunk_span)

    self.buffered_spans.clear()
    self.buffered_cpu_bytes = 0

  def finalize(self) -> torch.Tensor:
    self.flush()
    if self.activation_span is None:
      raise ValueError("At least one representative activation tensor is required.")
    return self.activation_span

  def release(self) -> None:
    self.buffered_spans.clear()
    self.activation_span = None
    self.buffered_cpu_bytes = 0

  @property
  def has_observations(self) -> bool:
    return self.observed_samples > 0


@torch.inference_mode()
def _compute_activation_span(
  standardized_acts: list[torch.Tensor],
  *,
  device: torch.device,
  torch_dtype: torch.dtype,
  math_dtype: torch.dtype,
  streaming: bool,
) -> torch.Tensor:
  if streaming:
    activation_span: torch.Tensor | None = None
    for tensor in standardized_acts:
      device_tensor = tensor.to(device=device, dtype=torch_dtype)
      tensor_span = device_tensor.to(dtype=math_dtype).abs().amax(dim=0)
      if activation_span is None:
        activation_span = tensor_span
      else:
        activation_span = torch.maximum(activation_span, tensor_span)
      del device_tensor, tensor_span
    if activation_span is None:
      raise ValueError("At least one representative activation tensor is required.")
    return activation_span

  eager_acts = [tensor.to(device=device, dtype=torch_dtype) for tensor in standardized_acts]
  activation_span = torch.stack(
    [tensor.to(dtype=math_dtype).abs().amax(dim=0) for tensor in eager_acts],
    dim=0,
  ).amax(dim=0)
  del eager_acts
  return activation_span


def compute_local_weight_span(
  weight: torch.Tensor,
  *,
  precision: str,
  math_dtype: torch.dtype = torch.float32,
  colwise_tp_group: dist.ProcessGroup | None = None,
  device: torch.device | str | None = None,
) -> torch.Tensor:
  """Return the per-input-channel weight maxima of one local weight slab.

  The dtype of the reduction follows each family's shipped measurement rule: W4A4
  (`int4`/`nvfp4`) reduces in the calibration `math_dtype`, while every A8 and packed-A4
  format always reduces in `float32`. A colwise TP layer owns a folded output shard whose
  input channels are replicated across the group, so the span is MAX-reduced over the
  group; that keeps the derived `smooth_factor` shared by every rank instead of leaving
  each rank with a rank-local factor beside replicated activations.

  :param weight: Local floating-point weight slab with shape `[out, in]`.
  :param precision: Required SVDQ precision spelling; it selects the span reduction dtype.
  :param math_dtype: Calibration math dtype used by the W4A4 family rule.
  :param colwise_tp_group: Optional process group whose ranks hold folded output shards. A
    non-``None`` group on an initialized process group makes this function perform the
    `all_reduce(MAX)` itself, so callers must not reduce the returned span again.
  :param device: Optional device for the reduction; defaults to `weight.device`.
  :returns: A 1-D span tensor with one entry per local input channel.
  :raises ValueError: If `weight` is not a non-empty 2-D matrix.
  """

  normalized = _normalize_svdq_precision(precision)
  span_dtype = math_dtype if normalized in ("int4", "nvfp4") else torch.float32
  if weight.ndim != 2 or weight.numel() == 0:
    raise ValueError("compute_local_weight_span requires a non-empty 2-D weight slab, got shape "
                     f"{tuple(weight.shape)}.")
  resolved_device = weight.device if device is None else device
  span = weight.detach().to(device=resolved_device, dtype=span_dtype).abs().amax(dim=0)
  if colwise_tp_group is not None and dist.is_initialized():
    dist.all_reduce(span, op=dist.ReduceOp.MAX, group=colwise_tp_group)
  return span


def _compute_weight_span(
  weight: torch.Tensor,
  math_dtype: torch.dtype,
  colwise_tp_group: dist.ProcessGroup | None = None,
  *,
  precision: str,
) -> torch.Tensor:
  return compute_local_weight_span(
    weight,
    precision=precision,
    math_dtype=math_dtype,
    colwise_tp_group=colwise_tp_group,
  )


@torch.inference_mode()
def _resolve_svdq_smooth_scale(
  weight: torch.Tensor,
  activation_span: torch.Tensor | None,
  *,
  precision: str,
  quant_mode: str,
  smooth_strategy: str,
  in_features: int,
  alpha: float,
  device: torch.device,
  torch_dtype: torch.dtype,
  math_dtype: torch.dtype,
  colwise_tp_group: dist.ProcessGroup | None = None,
  precomputed_weight_span: torch.Tensor | None = None,
) -> torch.Tensor:
  """Resolve the per-input-channel smoothing factor for PTQ or DQ.

  DQ defaults to an identity-smooth workflow, but can also opt into experimental weight-only
  heuristics. PTQ continues to derive a data-dependent smooth factor from activation and weight
  spans.

  :param weight: Floating-point weight matrix on the target device.
  :param activation_span: Optional per-input-channel activation maxima.
  :param precision: Required SVDQ precision spelling; it selects the weight-span reduction dtype.
  :param quant_mode: Either `"ptq"` or `"dq"`.
  :param smooth_strategy: Smoothing strategy used to derive the returned scale.
  :param in_features: Logical input width of the source linear layer.
  :param alpha: SmoothQuant interpolation factor.
  :param device: Target device for the returned smooth factor.
  :param torch_dtype: Output dtype for the returned smooth factor.
  :param math_dtype: Intermediate dtype for span reductions and PTQ smoothing.
  :param colwise_tp_group: Optional colwise TP group used to MAX-reduce the weight span.
  :param precomputed_weight_span: Optional already-reduced weight span that replaces the local
    computation and any collective.
  :returns: A per-input-channel smoothing factor with shape `[in_features]`.
  """

  smooth_strategy = _normalize_svdq_smooth_strategy(smooth_strategy)
  if quant_mode == "dq" and smooth_strategy not in {"identity", "weight", "weight_inv", "few_shot"}:
    raise ValueError(
      "SVDQ DQ currently only supports smooth_strategy in {'identity', 'weight', 'weight_inv', 'few_shot'}."
    )

  if smooth_strategy == "few_shot":
    raise ValueError("The 'few_shot' smooth strategy requires runtime activation collection.")

  if smooth_strategy == "identity":
    return torch.ones(in_features, device=device, dtype=torch_dtype)

  def resolve_weight_span() -> torch.Tensor:
    if precomputed_weight_span is not None:
      return precomputed_weight_span.to(device=device, dtype=math_dtype)
    return _compute_weight_span(weight, math_dtype, colwise_tp_group, precision=precision)

  if smooth_strategy == "weight":
    if quant_mode != "dq":
      raise ValueError("Weight-only SVDQ smoothing is currently only supported for DQ workflows.")
    weight_span = resolve_weight_span()
    return _compute_weight_only_smooth_scale(
      weight_span,
      alpha=alpha,
      math_dtype=math_dtype,
      output_dtype=torch_dtype,
    )

  if smooth_strategy == "weight_inv":
    if quant_mode != "dq":
      raise ValueError(
        "Weight-inverse SVDQ smoothing is currently only supported for DQ workflows.")
    weight_span = resolve_weight_span()
    return _compute_weight_only_smooth_scale(
      weight_span,
      alpha=alpha,
      inverse=True,
      math_dtype=math_dtype,
      output_dtype=torch_dtype,
    )

  if quant_mode != "ptq":
    raise ValueError(
      "Activation-derived SVDQ smoothing is only valid for PTQ calibration workflows.")

  if activation_span is None:
    raise ValueError("activation_span must be provided for SVDQ PTQ.")
  if activation_span.ndim != 1 or activation_span.shape[0] != in_features:
    raise ValueError("activation_span must be a 1D tensor with length equal to linear.in_features, "
                     f"got shape {tuple(activation_span.shape)} for in_features={in_features}.")

  activation_span = activation_span.to(device=device, dtype=math_dtype)
  weight_span = resolve_weight_span()
  return compute_smooth_scale(
    activation_span,
    weight_span,
    alpha=alpha,
    math_dtype=math_dtype,
    output_dtype=torch_dtype,
  )


@torch.inference_mode()
def _resolve_activation_smooth_scale(
  weight: torch.Tensor,
  activation_span: torch.Tensor,
  *,
  in_features: int,
  alpha: float,
  math_dtype: torch.dtype,
  torch_dtype: torch.dtype,
  device: torch.device,
) -> torch.Tensor:
  """Resolve activation-derived SVDQ smooth scales from a finalized span vector."""

  if activation_span.ndim != 1 or activation_span.shape[0] != in_features:
    raise ValueError("activation_span must be a 1D tensor with length equal to linear.in_features, "
                     f"got shape {tuple(activation_span.shape)} for in_features={in_features}.")
  activation_span = activation_span.to(device=device, dtype=math_dtype)
  weight_span = weight.to(dtype=math_dtype).abs().amax(dim=0)
  return compute_smooth_scale(
    activation_span,
    weight_span,
    alpha=alpha,
    math_dtype=math_dtype,
    output_dtype=torch_dtype,
  )


@torch.inference_mode()
def _quantize_from_smooth_scale(
  linear: nn.Linear,
  smooth_scale: torch.Tensor,
  *,
  smooth_scale_orig: torch.Tensor | None = None,
  tp_info=None,
  quant_type: str | None = None,
  rank: int = 32,
  precision: str = "int4",
  act_unsigned: bool = False,
  torch_dtype: torch.dtype | None = None,
  device: torch.device | str | None = None,
  return_state_dict: bool = False,
  calibrate_precision: str = "low",
  runtime_kernel: str | None = None,
  lora_layout: str | None = None,
  svd_refine_iters: int = 0,
  smooth_pre_sliced: bool = False,
  nvfp4_residual_scale_search: str = "default",
) -> SVDQW4A4Linear | dict[str, torch.Tensor]:
  """Quantize a linear layer from an explicitly resolved runtime smooth vector.

  An input width that is not a multiple of the family's weight group size is aligned up to a whole
  number of groups before smoothing, low-rank decomposition and group scale computation (zeros for
  the weight, ones for the smooth vectors), matching the runtime K padding; it produces the same
  packed tensors as an explicitly zero-padded group-aligned weight.

  `nvfp4_residual_scale_search` selects the offline NVFP4 residual block-scale search (`"default"`
  keeps the original round-to-nearest scales; `"4o6"` searches per-16 M=6/M=4 E4M3 scales by
  local MSE) and is ignored for INT4 residuals.
  """

  if _normalize_svdq_precision(precision) in ("w1a4", "w2a4", "w3a4"):
    raise ValueError("Packed W1/W2/W3 must use quantize_svdq_wNaN, not the W4A4 quantizer.")
  if not isinstance(linear, nn.Linear):
    raise TypeError(f"Expected nn.Linear, got {type(linear)}.")
  scale_search = _resolve_nvfp4_residual_scale_search(nvfp4_residual_scale_search)

  device = torch.device(device or linear.weight.device)
  torch_dtype = _normalize_dtype(torch_dtype, device)
  calibrate_precision = _normalize_calibrate_precision(calibrate_precision)
  math_dtype = _resolve_math_dtype(torch_dtype, calibrate_precision)
  _validate_svdq_runtime_kernel(precision, runtime_kernel)
  _validate_svdq_lora_layout(runtime_kernel, lora_layout)
  from .dtensor import SVDQW4A4ShardLinear

  local_weight, resolved_tp_info = SVDQW4A4ShardLinear.resolve_local(linear.weight)
  if tp_info is None:
    tp_info = resolved_tp_info
  weight = local_weight.detach().to(device=device, dtype=torch_dtype)
  local_in_features = int(weight.shape[1])
  local_out_features = int(weight.shape[0])
  validate_linear_geometry(
    local_in_features,
    local_out_features,
    rank=rank,
    precision=precision,
  )

  if smooth_scale.ndim != 1 or smooth_scale.shape[0] != (local_in_features if smooth_pre_sliced else
                                                         linear.in_features):
    expected_length = local_in_features if smooth_pre_sliced else linear.in_features
    raise ValueError("smooth_scale must be a 1D tensor with length equal to the source linear's "
                     f"in_features ({expected_length}), got shape {tuple(smooth_scale.shape)}.")

  if smooth_scale_orig is None:
    smooth_scale_orig = smooth_scale
  if smooth_scale_orig.ndim != 1 or smooth_scale_orig.shape[0] != (
      local_in_features if smooth_pre_sliced else linear.in_features):
    expected_length = local_in_features if smooth_pre_sliced else linear.in_features
    raise ValueError(
      "smooth_scale_orig must be a 1D tensor with length equal to the source linear's "
      f"in_features ({expected_length}), got shape {tuple(smooth_scale_orig.shape)}.")

  if not smooth_pre_sliced:
    smooth_scale = SVDQW4A4ShardLinear.slice_input(smooth_scale, tp_info)
    smooth_scale_orig = SVDQW4A4ShardLinear.slice_input(smooth_scale_orig, tp_info)
  smooth_scale = _repair_invalid_scale(smooth_scale.to(device=device, dtype=torch_dtype))
  smooth_scale_orig = _repair_invalid_scale(smooth_scale_orig.to(device=device, dtype=torch_dtype))

  # One weight scale covers a whole group of input channels, and the runtime pads the input axis up
  # to a multiple of 128 - always a whole number of groups - so a rank-local input width that ends
  # inside a group is quantizable as soon as the weight axis is padded to a group boundary. Padding
  # the weight with zeros and the smooth vector with ones is exactly what the runtime applies to
  # the activations and the stored smooth vector, so the padded groups quantize like empty ones.
  group_size = _resolve_svdq_group_size(precision)
  quant_in_features = ((local_in_features + group_size - 1) // group_size) * group_size
  if quant_in_features != local_in_features:
    group_pad = quant_in_features - local_in_features
    weight = F.pad(weight, (0, group_pad))
    smooth_scale = F.pad(smooth_scale, (0, group_pad), value=1.0)
    smooth_scale_orig = F.pad(smooth_scale_orig, (0, group_pad), value=1.0)

  smoothed_weight = weight.to(dtype=math_dtype) * smooth_scale.to(dtype=math_dtype).unsqueeze(0)
  # NOTE: The SVD decomposition runs after group alignment (which leaves the Gram matrix
  # unchanged) and before the 128-multiple runtime padding, so the low-rank factors match
  # the unpadded math precision. Padding to 128 is applied afterwards for hardware kernels.
  lowrank_down, lowrank_up, residual = _refine_lowrank_split(
    smoothed_weight,
    rank,
    refine_iters=svd_refine_iters,
    precision=precision,
    calibrate_precision=calibrate_precision,
    math_dtype=math_dtype,
    torch_dtype=torch_dtype,
    scale_search=scale_search,
  )
  scale_kwargs = {
    "math_dtype": math_dtype,
    "output_dtype": torch_dtype,
  }
  group_scales: torch.Tensor
  channel_scales: torch.Tensor | None = None
  if _normalize_svdq_precision(precision) == "nvfp4":
    channel_scales, group_scales = _compute_nvfp4_channel_and_group_scales(
      residual,
      scale_search=scale_search,
      **scale_kwargs,
    )
  else:
    group_scales = _compute_group_scales(
      residual,
      group_size=group_size,
      **scale_kwargs,
    )

  local_bias, _ = SVDQW4A4ShardLinear.resolve_local(linear.bias)
  bias = None if local_bias is None else local_bias.detach().to(device=device, dtype=torch_dtype)

  padded_in = _pad_to_multiple_128(quant_in_features)
  padded_out = _pad_to_multiple_128(local_out_features)
  needs_pad = padded_in != quant_in_features or padded_out != local_out_features

  if needs_pad:
    residual = F.pad(residual,
                     (0, padded_in - quant_in_features, 0, padded_out - local_out_features))
    smooth_scale = F.pad(smooth_scale, (0, padded_in - quant_in_features), value=1.0)
    smooth_scale_orig = F.pad(smooth_scale_orig, (0, padded_in - quant_in_features), value=1.0)
    if bias is not None:
      bias = F.pad(bias, (0, padded_out - local_out_features))
    if rank > 0:
      lowrank_down = F.pad(lowrank_down, (0, padded_in - quant_in_features))
      lowrank_up = F.pad(lowrank_up, (0, 0, 0, padded_out - local_out_features))
    if channel_scales is not None:
      channel_scales = F.pad(
        channel_scales,
        (0, 0, 0, 0, 0, 0, 0, padded_out - local_out_features),
        value=1.0,
      )
    group_scales_pad_out = padded_out - local_out_features
    group_scales_pad_in = (padded_in - quant_in_features) // group_size
    if group_scales_pad_out > 0 or group_scales_pad_in > 0:
      group_scales = F.pad(
        group_scales,
        (0, 0, 0, group_scales_pad_in, 0, 0, 0, group_scales_pad_out),
        value=1.0,
      )

  raw_state_dict = export_raw_svdq_w4a4_state_dict(
    residual,
    scale=channel_scales if channel_scales is not None else group_scales,
    bias=bias,
    smooth=smooth_scale,
    smooth_orig=smooth_scale_orig,
    lora=None if rank == 0 else (lowrank_down, lowrank_up),
    float_point=_normalize_svdq_precision(precision) == "nvfp4",
    subscale=group_scales if channel_scales is not None else None,
  )
  module_state_dict = adapt_svdq_module_state_dict(
    raw_state_dict,
    in_features=padded_in,
    out_features=padded_out,
    rank=rank,
    precision=_normalize_svdq_precision(precision),
    torch_dtype=torch_dtype,
    device=device,
    has_bias=bias is not None,
  )
  has_bias = bias is not None

  del raw_state_dict
  del weight, smooth_scale, smooth_scale_orig, smoothed_weight
  del lowrank_down, lowrank_up, residual, group_scales, channel_scales, bias

  if return_state_dict:
    return module_state_dict

  quantized_kwargs = {
    "in_features": local_in_features,
    "out_features": local_out_features,
    "rank": rank,
    "bias": has_bias,
    "precision": precision,
    "act_unsigned": act_unsigned,
    "runtime_kernel": runtime_kernel,
    "lora_layout": lora_layout,
    "torch_dtype": torch_dtype,
    "device": device,
  }
  from .wNa4 import SVDQW4A4Linear

  if tp_info is None:
    quantized = SVDQW4A4Linear(**quantized_kwargs)
  else:
    quantized = SVDQW4A4ShardLinear(tp_spec=tp_info, **quantized_kwargs)
  incompatible = quantized.load_state_dict(module_state_dict, strict=True)
  del module_state_dict
  if incompatible.missing_keys or incompatible.unexpected_keys:
    raise RuntimeError(
      f"Unexpected SVDQuant state_dict mismatch: missing={incompatible.missing_keys}, "
      f"unexpected={incompatible.unexpected_keys}.")

  return quantized


@torch.inference_mode()
def _quantize_from_activation_span(
  linear: nn.Linear,
  activation_span: torch.Tensor | None,
  *,
  quant_type: str | None = None,
  rank: int = 32,
  alpha: float = 0.5,
  smooth_strategy: str = "activation",
  precision: str = "int4",
  act_unsigned: bool = False,
  torch_dtype: torch.dtype | None = None,
  device: torch.device | str | None = None,
  return_state_dict: bool = False,
  calibrate_precision: str = "low",
  runtime_kernel: str | None = None,
  lora_layout: str | None = None,
  svd_refine_iters: int = 0,
  colwise_tp_group: dist.ProcessGroup | None = None,
  precomputed_weight_span: torch.Tensor | None = None,
  nvfp4_residual_scale_search: str = "default",
) -> SVDQW4A4Linear | dict[str, torch.Tensor]:
  """Quantize a linear layer from either PTQ activation spans or DQ mode.

  This is the lower-level worker behind `_quantize_svdq_w4a4_layer`. It
  supports two internal modes controlled by `quant_type`:

  - PTQ: calibration has already been reduced to a single per-channel
    activation span, then smoothing, low-rank decomposition, residual scale
    computation, packing, and optional module instantiation are applied.
  - DQ: smoothing defaults to `smooth_scale = 1`, but may opt into
    experimental `weight` or `weight_inv` heuristics while still avoiding
    activation calibration.

  :param linear: Source floating-point linear layer.
  :param activation_span: Optional per-input-channel calibration maxima with
    length `linear.in_features`. Required for PTQ and ignored for DQ.
  :param quant_type: Optional SVDQ quant type. When it ends with `_dq`, the
    worker uses the dynamic quantization path without activation calibration.
  :param rank: Rank of the low-rank residual correction.
  :param alpha: SmoothQuant interpolation factor.
  :param smooth_strategy: Smoothing strategy used for this quantization pass.
  :param precision: Target weight format.
  :param act_unsigned: Whether the runtime activation path should use unsigned INT4.
  :param torch_dtype: Floating-point dtype for scales and residual tensors.
  :param device: Device where quantization intermediates and outputs are placed.
  :param return_state_dict: Whether to return the module `state_dict` instead
    of an instantiated `SVDQW4A4Linear`.
  :param calibrate_precision: Shared precision policy for calibration math and
    low-rank decomposition. For activation and weightsmoothing, `"low"` keeps
    calibration math in `torch_dtype`, while `"medium"` and `"high"` use float32
    calibration math. For the SVD low-rank decomposition, `"low"` uses `torch.svd_lowrank`
    in `torch_dtype`, `"medium"` uses the default full SVD route in float32, and `"high"`
    uses float64 SVD with CUDA `gesvd` for maximum precision.
  :param runtime_kernel: Packed runtime GEMM implementation to bind into the
    instantiated `SVDQW4A4Linear` module.
  :param lora_layout: LoRA-down layout to bind into the instantiated
    `SVDQW4A4Linear` module; `row_major` requires `runtime_kernel="cute"`.
  :param colwise_tp_group: Optional colwise TP process group whose ranks hold folded output
    shards; the weight span is MAX-reduced over it so every rank derives the same smooth factor.
  :param precomputed_weight_span: Optional already-reduced weight span that replaces the local
    span computation and its collective.
  :param nvfp4_residual_scale_search: NVFP4 residual block-scale packing search; `"default"` keeps
    the original round-to-nearest scales and `"4o6"` searches per-16 M=6/M=4 E4M3 scales by local
    MSE. Ignored for other weight formats.
  :returns: Either a ready-to-load SVDQ module state dict or an instantiated
    `SVDQW4A4Linear`.
  """

  if not isinstance(linear, nn.Linear):
    raise TypeError(f"Expected nn.Linear, got {type(linear)}.")

  device = torch.device(device or linear.weight.device)
  torch_dtype = _normalize_dtype(torch_dtype, device)
  quant_mode = _resolve_svdq_quant_mode(quant_type)
  calibrate_precision = _normalize_calibrate_precision(calibrate_precision)
  math_dtype = _resolve_math_dtype(torch_dtype, calibrate_precision)
  from .dtensor import SVDQW4A4ShardLinear

  local_weight, tp_info = SVDQW4A4ShardLinear.resolve_local(linear.weight)
  if colwise_tp_group is None and tp_info is not None and tp_info.is_colwise:
    # Legacy DTensor colwise layers own a folded output shard with replicated input channels.
    colwise_tp_group = tp_info.group
  weight = local_weight.detach().to(device=device, dtype=torch_dtype)
  local_in_features = int(weight.shape[1])
  validate_linear_geometry(
    int(weight.shape[1]),
    int(weight.shape[0]),
    rank=rank,
    precision=precision,
  )
  if activation_span is not None:
    activation_span = SVDQW4A4ShardLinear.slice_input(
      activation_span,
      tp_info,
      full_in_features=linear.in_features,
    )
  smooth_scale = _resolve_svdq_smooth_scale(
    weight,
    activation_span,
    precision=precision,
    quant_mode=quant_mode,
    smooth_strategy=smooth_strategy,
    in_features=local_in_features,
    alpha=alpha,
    device=device,
    torch_dtype=torch_dtype,
    math_dtype=math_dtype,
    colwise_tp_group=colwise_tp_group,
    precomputed_weight_span=precomputed_weight_span,
  )
  return _quantize_from_smooth_scale(
    linear,
    smooth_scale,
    smooth_scale_orig=smooth_scale,
    quant_type=quant_type,
    rank=rank,
    precision=precision,
    act_unsigned=act_unsigned,
    torch_dtype=torch_dtype,
    device=device,
    return_state_dict=return_state_dict,
    calibrate_precision=calibrate_precision,
    runtime_kernel=runtime_kernel,
    lora_layout=lora_layout,
    svd_refine_iters=svd_refine_iters,
    tp_info=tp_info,
    smooth_pre_sliced=tp_info is not None and tp_info.is_rowwise,
    nvfp4_residual_scale_search=nvfp4_residual_scale_search,
  )


@torch.inference_mode()
def _quantize_svdq_w4a4_layer(
  linear: nn.Linear,
  representative_activations: CalibrationInputs,
  *,
  rank: int = 32,
  alpha: float = 0.5,
  precision: str = "int4",
  act_unsigned: bool = False,
  torch_dtype: torch.dtype | None = None,
  device: torch.device | str | None = None,
  return_state_dict: bool = False,
  calibrate_precision: str = "low",
  streaming: bool = True,
  activation_buffer_flush_sample_count: int | None = 1,
  activation_buffer_flush_cpu_bytes: int | None = None,
  svd_refine_iters: int = 0,
  nvfp4_residual_scale_search: str = "default",
) -> SVDQW4A4Linear | dict[str, torch.Tensor]:
  """Quantize a float `nn.Linear` into the cache-dit SVDQ W4A4 format.

  :param linear: Source floating-point linear layer.
  :param representative_activations: Tensor or iterable of tensors whose last
    dimension matches `linear.in_features`.
  :param rank: Rank of the low-rank residual correction.
  :param alpha: SmoothQuant interpolation factor used to derive `smooth_factor`.
  :param precision: Weight format requested by the quantizer. Supported values are
    `int4` and `nvfp4`.
  :param act_unsigned: Whether the runtime activation quantizer should emit unsigned
    4-bit activations.
  :param torch_dtype: Floating-point dtype used for the packed runtime tensors.
  :param device: Device on which quantization intermediates and the returned module
    should be materialized.
  :param return_state_dict: When `True`, return the packed module `state_dict`
    instead of instantiating `SVDQW4A4Linear`.
  :param calibrate_precision: Shared precision policy for calibration math and
    low-rank decomposition.
  :param streaming: Whether to accumulate activation spans incrementally instead of
    materializing all standardized activations at once.
  :param activation_buffer_flush_sample_count: Number of buffered span samples to keep
    before merging them when `streaming=True`.
  :param activation_buffer_flush_cpu_bytes: CPU buffer limit that also triggers a
    merge when `streaming=True`.
  :param svd_refine_iters: Number of alternating SVD refinement rounds applied to the
    low-rank/residual split. `0` (the default) keeps the original one-shot SVD.
  :param nvfp4_residual_scale_search: NVFP4 residual block-scale packing search; `"default"` keeps
    the original round-to-nearest scales and `"4o6"` searches per-16 M=6/M=4 E4M3 scales by local
    MSE. Ignored for other weight formats.

  :returns: Either a quantized `SVDQW4A4Linear` module or the corresponding module
  `state_dict`, depending on `return_state_dict`.
  """

  if not isinstance(linear, nn.Linear):
    raise TypeError(f"Expected nn.Linear, got {type(linear)}.")

  device = torch.device(device or linear.weight.device)
  torch_dtype = _normalize_dtype(torch_dtype, device)
  calibrate_precision = _normalize_calibrate_precision(calibrate_precision)
  math_dtype = _resolve_math_dtype(torch_dtype, calibrate_precision)
  validate_linear_geometry(
    linear.in_features,
    linear.out_features,
    rank=rank,
    precision=precision,
  )

  if streaming:
    activation_span_accumulator = _ActivationSpanAccumulator(
      device=device,
      torch_dtype=torch_dtype,
      math_dtype=math_dtype,
      flush_sample_count=activation_buffer_flush_sample_count,
      flush_cpu_bytes=activation_buffer_flush_cpu_bytes,
    )
    for tensor in _iter_standardized_calibration_activations(
        representative_activations,
        in_features=linear.in_features,
    ):
      activation_span_accumulator.add_tensor(tensor)
    activation_span = activation_span_accumulator.finalize()
  else:
    standardized_acts = standardize_calibration_activations(
      representative_activations,
      in_features=linear.in_features,
    )
    activation_span = _compute_activation_span(
      standardized_acts,
      device=device,
      torch_dtype=torch_dtype,
      math_dtype=math_dtype,
      streaming=False,
    )
  return _quantize_from_activation_span(
    linear,
    activation_span,
    rank=rank,
    alpha=alpha,
    precision=precision,
    act_unsigned=act_unsigned,
    torch_dtype=torch_dtype,
    device=device,
    return_state_dict=return_state_dict,
    calibrate_precision=calibrate_precision,
    svd_refine_iters=svd_refine_iters,
    nvfp4_residual_scale_search=nvfp4_residual_scale_search,
  )
