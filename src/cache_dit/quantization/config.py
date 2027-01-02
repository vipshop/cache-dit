import copy
import os
import dataclasses
import re
import warnings
from collections.abc import Mapping
from typing import Optional, Dict, Any, List, Union, Callable
from .backend import QuantizeBackend
from .observers import QuantizationObserverConfig
from ..logger import init_logger

logger = init_logger(__name__)


class QuantizeBackendUnsupportedError(ValueError, AssertionError):
  """Raised when a quantization backend cannot serve a quant_type on this host.

  It subclasses both ``ValueError`` and ``AssertionError`` so historical
  ``except AssertionError`` handlers keep working while new code can rely on
  the explicit, optimization-proof exception.
  """


def _unsupported_backend_reason(backend: QuantizeBackend, quant_type: Optional[str],
                                svdq_kwargs: Optional[dict]) -> str:
  """Describe why the platform support check rejected a config without re-probing it.

  :param backend: Resolved quantization backend.
  :param quant_type: Requested quantization type.
  :param svdq_kwargs: Raw SVDQuant kwargs used by the support probe.
  :returns: A short human-readable reason for the rejected configuration.
  """

  quant_lower = str(quant_type or "").lower()
  if backend == QuantizeBackend.TORCHAO:
    try:
      import torchao  # noqa: F401
    except ImportError:
      return "the torchao package is not installed"
  elif backend == QuantizeBackend.CACHE_DIT:
    if quant_lower.startswith("mxfp4"):
      from .mxfp4 import mxfp4_is_available

      if not mxfp4_is_available():
        return ("MXFP4 requires torch.float4_e2m1fn_x2 and torch.float8_e8m0fnu "
                "(PyTorch >= 2.6)")
    else:
      runtime = ""
      if isinstance(svdq_kwargs, dict):
        runtime = str(svdq_kwargs.get("runtime_kernel") or "").lower()
      if not (runtime.startswith("flashinfer") or runtime == "cute"):
        from ..kernels import cuda_ext_is_available

        if not cuda_ext_is_available():
          return ("the compiled cache-dit CUDA extension (_C_ops) is not available; build with "
                  "CACHE_DIT_BUILD_CUDA=1 or install a CUDA-enabled wheel")
  return "the backend reported this quant_type as unsupported"


_SVDQ_QUANT_TYPE_PATTERN = re.compile(
  r"^(svdq_(?:int4|nvfp4|fp8|w8a8|w4a8|w6a6|fp6|w1a4|w2a4|w3a4))_r(\d+)(_dq)?$")
# Authoritative per-family rank table for every SVDQ runtime format. W1/W2 spend less on the
# residual code, so they accept rank512 to recover accuracy. W3 does not. The alias spellings
# `w8a8` and `fp6` are listed explicitly so raw-precision lookups never miss a key.
SVDQ_FAMILY_RANKS: dict[str, tuple[int, ...]] = {
  "int4": (0, 16, 32, 48, 64, 80, 96, 112, 128, 256),
  "nvfp4": (0, 16, 32, 48, 64, 80, 96, 112, 128, 256),
  "fp8": (0, 32, 64, 128),
  "w8a8": (0, 32, 64, 128),
  "w4a8": (0, 32, 64, 128),
  "w6a6": (0, 32, 64, 128),
  "fp6": (0, 32, 64, 128),
  "w1a4": (0, 32, 64, 128, 256, 512),
  "w2a4": (0, 32, 64, 128, 256, 512),
  "w3a4": (0, 32, 64, 128),
}
# Derived view kept for the packed A4 call sites and their imports.
_SVDQ_PACKED_A4_RANKS = {name: SVDQ_FAMILY_RANKS[name] for name in ("w1a4", "w2a4", "w3a4")}
# Runtime precision lookup only maps the `w8a8` semantic alias onto its canonical runtime
# spelling; `fp6` keeps its own spelling because the W6A6 runtime accepts both.
_SVDQ_RUNTIME_PRECISION_ALIASES = {"w8a8": "fp8"}
# Spelling aliases used only for manifest provenance and cross-spelling checkpoint comparison.
_SVDQ_MANIFEST_PRECISION_ALIASES = {"w8a8": "fp8", "fp6": "w6a6"}
# Non-streaming offline `cache-dit-convert --parallel-config tp=N` DQ whitelist. Every entry has
# an offline baked per-rank conversion plus direct-load test; anything else stays rejected.
_SVDQ_OFFLINE_TP_DQ_PRECISIONS = ("int4", "nvfp4", "fp8", "w4a8", "w6a6", "w1a4", "w2a4", "w3a4")
# Ranks exposed by the example CLI for each SVDQ DQ family; PTQ types are not offered on the CLI.
_SVDQ_DQ_RANKS = {
  "int4": (32, 64, 128, 256),
  "nvfp4": (32, 64, 128, 256),
  "fp8": (32, 64, 128),
  "w8a8": (32, 64, 128),
  "w4a8": (32, 64, 128),
  "w6a6": (32, 64, 128),
  "fp6": (32, 64, 128),
}
SVDQ_DQ_QUANT_TYPES = tuple(
  [f"svdq_{precision}_r{rank}_dq" for precision, ranks in _SVDQ_DQ_RANKS.items()
   for rank in ranks] + [
     f"svdq_{precision}_r{rank}_dq" for precision, ranks in _SVDQ_PACKED_A4_RANKS.items()
     for rank in ranks if rank
   ])
# Online (TorchAO or cache-dit native) types that need no SVDQuant extension.
ONLINE_QUANT_TYPES = (
  "float8_per_row",
  "float8_per_tensor",
  "float8_per_block",
  "float8_weight_only",
  "nvfp4",
  "nvfp4_weight_only",
  "mxfp4_weight_only",
  "fp6_weight_only",
  "fp6_w6a6",
  "int8_per_row",
  "int8_per_tensor",
  "int8_weight_only",
  "int4_weight_only",
)
_FP6_QUANT_TYPE_ALIASES = {
  "mxfp6_weight_only": "fp6_weight_only",
  "mxfp6_w6a6": "fp6_w6a6",
  "w6a6": "fp6_w6a6",
}
# Offline conversion whitelist of SVDQ post-training quant types: every family and every rank
# `QuantizeConfig` accepts. The names are listed in `TRANSFORMER_QUANT_TYPES` so the CLI parameter
# table can route them to the dedicated PTQ gates, which reject them unless a calibration sidecar
# makes them convertible; without the names a PTQ request would fail as an unknown quant type
# before any gate could explain the calibration-sidecar contract.
SVDQ_PTQ_QUANT_TYPES = tuple(f"svdq_{precision}_r{rank}"
                             for precision, ranks in SVDQ_FAMILY_RANKS.items() for rank in ranks)
TRANSFORMER_QUANT_TYPES = ONLINE_QUANT_TYPES + SVDQ_DQ_QUANT_TYPES + SVDQ_PTQ_QUANT_TYPES + (
  "bitsandbytes_4bit",
  "w8a8_npu",
  *_FP6_QUANT_TYPE_ALIASES,
)
# Text encoders are quantized online after loading (or by bitsandbytes at load time); low-bit and
# SVDQ runtimes are transformer-only. Native NVFP4 weight-only is allowed for BF16 text encoders
# when backend='cache_dit' is explicit (AUTO keeps TorchAO); fp6_weight_only stays transformer-only
# because it has no native weight-only collective.
TEXT_ENCODER_QUANT_TYPES = (
  "float8_per_row",
  "float8_per_tensor",
  "float8_per_block",
  "float8_weight_only",
  "int8_per_row",
  "int8_per_tensor",
  "int8_weight_only",
  "int4_weight_only",
  "nvfp4_weight_only",
  "bitsandbytes_4bit",
)
_SVDQ_CALIBRATE_PRECISIONS = ("low", "medium", "high")
_SVDQ_RUNTIME_KERNELS = ("native", "cute", "flashinfer", "flashinfer+cute-dsl",
                         "flashinfer+cutlass-sm120")
_SVDQ_QUANTIZE_DEVICES = ("auto", "cpu", "cuda")
_SVDQ_SMOOTH_STRATEGIES = ("activation", "identity", "weight", "weight_inv", "few_shot")
_SVDQ_NVFP4_RESIDUAL_SCALE_SEARCHES = ("default", "4o6")
_SVDQ_FEW_SHOT_RELAX_STRATEGIES = ("fixed", "top", "auto", "stable_auto", "power", "log", "rank")
_SVDQ_FEW_SHOT_RELAX_WARN_THRESHOLD = 3.0
_FP4_WEIGHT_SCALE_SEARCHES = ("rtn", "4o6")
_GRADIENT_ONLY_KEYS = (
  "gradient_steps",
  "gradient_consistency",
  "gradient_max_host_bytes",
  "gradient_max_device_bytes",
)
_AUTO_PRECISION_KEYS = ("enabled", "high_quant_type", "budget_ratio", "policy", "calibration_fn",
                        "plan_path", "budget_scope", "score_aggregation", "allocator",
                        *_GRADIENT_ONLY_KEYS)
_AUTO_PRECISION_POLICIES = ("observer", "fixed_role", "replay", "gradient")
_GRADIENT_CONSISTENCY_ACTIONS = ("warn", "error")
_FP4_KWARGS_DEFAULTS: dict[str, Any] = {
  # Offline weight block-scale packing for native NVFP4 layers. It only changes the
  # packed ``wscales`` / ``wglobal_scales`` bytes; inference uses the same NVFP4Linear
  # path. "rtn" runs the CUDA kernel's round-to-nearest scale, "4o6" selects per-16
  # block M=6 (block_amax/6) vs M=4 (block_amax/4) by local MSE with a 6*256 global
  # denominator, which measured -6.0% single-step velocity error on FLUX at ~2.7s
  # one-time packing cost.
  "weight_scale_search": "rtn",
}
# FlashInfer's fused SVDQuant GEMM infers the LoRA rank from the residual operands and requires a
# positive multiple of this granularity.
_FLASHINFER_LORA_RANK_GRANULARITY = 32
_SVDQ_KWARGS_DEFAULTS: dict[str, Any] = {
  # If streaming is set to True, Cache-DiT will quantize the model in a streaming manner,
  # which means it will quantize the model using the calibration samples one by one, and
  # update the quantization parameters after each sample. This can reduce the memory usage
  # during quantization, but it may cause longer quantization time. If set to False, we
  # will collect the quantization statistics for all calibration samples first, and then
  # compute the quantization parameters and quantize the model. The default value is True.
  "streaming": True,
  # Precision plan shared by calibration math and the low-rank decomposition path:
  # - low: keep calibration math in torch_dtype and use randomized svd_lowrank.
  # - medium: use float32 calibration math and full torch.linalg.svd.
  # - high: use float32 calibration math and float64 SVD.
  "calibrate_precision": "low",
  # Packed runtime GEMM family used by SVDQW4A4Linear.
  # - None: automatic selection; INT4 and NVFP4 both use the native runtime.
  # - native: native INT4 or NVFP4 implementation.
  # - cute: SM120 CuTe NVFP4 path with fused BF16 LoRA-up; invalid for INT4.
  # - flashinfer: FlashInfer's own NVFP4 SVDQuant chain on a pack derived from this
  #   checkpoint. Comparison runtime only: folding the per-channel subscale into one
  #   FP8 block scale costs an extra e4m3 re-encode, so it is not bit-equivalent to
  #   native/cute, and it requires rank > 0 with rank % 32 == 0. A bare `flashinfer`
  #   resolves to `flashinfer+cutlass-sm120`.
  # - flashinfer+cute-dsl: one FlashInfer implementation per shape.
  # - flashinfer+cutlass-sm120: FlashInfer's fused quantize + LoRA-down prefix; ranks
  #   32/64 only, SM120 only, and it JIT-builds a CUTLASS module on first use.
  # The old v1/v2 selectors are deprecated and intentionally not accepted here.
  "runtime_kernel": None,
  # Layout of the LoRA-down term D produced by the activation quantizer and
  # consumed by the packed GEMM.
  # - None: row-major BF16 D for ordinary CuTe, packed FP32 fragment D otherwise;
  #   fused_mlp preserves packed FP32 fragment D because its passes require that layout.
  # - native: packed FP32 MMA-fragment D (works with both runtimes).
  # - row_major: row-major BF16 D with per-rank scales folded in; emitted by
  #   the CuTe producer only, so it requires runtime_kernel="cute".
  "lora_layout": None,
  # Device used for the SVDQ decomposition and packing math.
  # - auto: preserve the module's current execution device.
  # - cpu: force CPU-side decomposition and packing.
  # - cuda: force CUDA-side decomposition and packing even when the float module
  #   is still resident on CPU.
  "quantize_device": "auto",
  # When enabled, each newly materialized SVDQ linear layer is moved back to CPU
  # immediately after per-layer quantization. This reduces CUDA peak memory and
  # lets callers do a single final move once all target layers are quantized.
  "offload_quantized_layers_to_cpu": False,
  # When enabled, SVDQ PTQ calibration and DQ few-shot collection may attach
  # cache-dit layerwise CPU offload hooks for candidate linear layers.
  "layerwise_offload": False,
  # When enabled and layerwise collection offload is active, cache-dit uses a
  # dedicated CUDA copy stream to overlap CPU<->CUDA transfers with compute.
  "async_transfer": False,
  # Number of future targets to prefetch when async_transfer is enabled for
  # layerwise collection offload.
  "transfer_buckets": 1,
  # Whether to enable the conservative target-count limit for async future prefetch.
  "prefetch_limit": False,
  # Maximum number of async CUDA copy streams used by layerwise collection offload.
  "max_copy_streams": None,
  # Maximum total CUDA residency budget, in bytes, for in-flight async layerwise prefetch.
  "max_inflight_prefetch_bytes": None,
  # Number of leading layerwise-offload targets that should remain resident on
  # the execution device for the full handle lifetime.
  "persistent_buckets": 0,
  # Number of uniformly distributed bins used to place persistent layerwise-offload
  # targets across the selected target list.
  "persistent_bins": 1,
  # When enabled for few-shot DQ, helper flows may skip the eager final
  # `pipe.to(cuda)` and move the pipeline only after runtime quantization has
  # completed.
  "defer_move_to_execution_device": False,
  # Only valid when streaming is set to True. It specifies the number of samples after
  # which the activation buffers will be flushed and the quantization parameters will
  # be updated. This can help to reduce the memory usage during quantization, especially
  # for large models, by not keeping the activation buffers for all samples in memory at
  # the same time. The default value is 1, which means the activation buffers will be
  # flushed and the quantization parameters will be updated after each sample.
  "activation_buffer_flush_sample_count": 1,
  # Only valid when streaming is set to True. It specifies the total size in bytes of the
  # activation buffers that will trigger a flush and update of the quantization parameters.
  # This can help to reduce the memory usage during quantization by flushing the activation
  # buffers and updating the quantization parameters when the total size of the activation
  # buffers exceeds the specified limit. The default value is None, which means there is no
  # limit on the total size of the activation buffers, and they will only be flushed based
  # on the number of samples specified by activation_buffer_flush_sample_count.
  "activation_buffer_flush_cpu_bytes": None,
  # Smooth-factor strategy used by SVDQ quantization. PTQ currently supports
  # activation-derived smoothing only, while DQ intentionally fixes this to the
  # identity vector to preserve the zero-calibration contract.
  "smooth_strategy": "activation",
  # Only valid for the DQ few-shot smooth strategy. It specifies how many root-module
  # (that is, transformer/module) forward calls should be observed before runtime
  # quantization is materialized. The counter is cumulative on the armed module: reusing
  # the same pipeline/module instance continues counting from the previous forwards instead
  # of resetting to zero for each new pipeline invocation.
  "few_shot_steps": 1,
  # Only valid for the DQ few-shot smooth strategy. It specifies the maximum
  # multiplicative relax factor applied to activation spans before smooth-scale
  # recomputation for strategies other than `fixed`.
  "few_shot_relax_factor": 1.5,
  # Only valid for the DQ few-shot smooth strategy. It specifies the fraction of channels
  # with the largest activation spans used to define the relax threshold. The `fixed`
  # strategy ignores this value because it keeps the original activation statistics unchanged.
  "few_shot_relax_top_ratio": 0.25,
  # Only valid for the DQ few-shot smooth strategy. It controls how relax factors are
  # assigned across the activation-span vector before smooth-scale recomputation.
  # - fixed: keep the observed activation span unchanged.
  # - top: apply the configured relax factor only to channels above the top-ratio threshold.
  # - auto: assign larger relax factors to larger activation spans with a linear ramp.
  # - stable_auto: bucketize the auto ramp to reduce run-to-run sensitivity to small jitters.
  # - power: use a more selective convex ramp that emphasizes the largest channels.
  # - log: use a concave ramp that boosts mid/high channels earlier.
  # - rank: assign relax factors from channel rank percentiles instead of raw magnitudes.
  "few_shot_relax_strategy": "auto",
  # Only valid for the DQ few-shot smooth strategy. When enabled, helper flows may defer
  # transformer compilation until runtime quantization completes.
  # WARNING:
  # `few_shot_auto_compile` currently REQUIRES ``quantize_device: "cuda"``.
  # Using ``"auto"`` or ``"cpu"`` together with this flag is not supported:
  # CPU-side SVD leaves W4A4 weights on CPU, and while cache-dit moves them
  # to CUDA before compiling, the forward-pass inputs may still be on CPU,
  # causing the SVDQ W4A4 CUDA kernel to assert.  If low-memory CPU-side SVD
  # is needed, set this to ``False`` and compile manually after moving the
  # pipeline to CUDA.
  "few_shot_auto_compile": False,
  # When enabled, SVDQ fuses the first quantized linear layer, GELU activation,
  # and second quantized linear layer in standard diffusers ``FeedForward`` GELU
  # MLP blocks into a single kernel chain via the native GEMM qout path.  The
  # intermediate fp16 activation is never written to HBM — the first GEMM
  # directly produces 4-bit quantized output consumed by the second GEMM.
  # Requires the ``fused_gelu_mlp`` and ``fused_gelu_proj`` passes to be
  # active; has no effect on models that use GEGLU, SwiGLU, or custom
  # FeedForward structures.
  "fused_mlp": False,
  # Number of alternating SVD refinement rounds applied to the low-rank/residual
  # split. After the initial SVD pass, each round simulates quantizing the
  # current residual, re-decomposes `weight - dequant(quantize(residual))` into
  # a new low-rank/residual split, and repeats. This lets the low-rank branch
  # absorb the specific error pattern left behind by residual quantization
  # instead of only the static singular directions of the smoothed weight.
  # The default value is 0, which disables refinement and keeps the original
  # one-shot SVD behavior.
  "svd_refine_iters": 0,
  # Offline NVFP4 residual block-scale packing search. "default" keeps the original
  # per-16 round-to-nearest residual scales (channel = row_amax / (448 * 6)). "4o6"
  # selects per-16 M=6 (block_amax/6) vs M=4 (block_amax/4) E4M3 block scales by local
  # MSE under a 6 * 256 channel denominator, mirroring the native NVFP4 weight-scale
  # search. It only changes the packed residual scales; the runtime GEMM and LoRA paths
  # are unchanged. Supported for NVFP4 only.
  "nvfp4_residual_scale_search": "default",
  # Number of weight scale stages for packed W1/W2/W3. W1/W2 resolve an omitted
  # value to 3 because their 2/4-level codebooks require the extra local
  # exponent to reach usable precision; stage 3 is a precision requirement, not
  # an optional tuning knob. W3's 3-bit codebook already has eight signed levels
  # and is accurate enough, so its default remains 2 to save memory. Passing 3
  # for W3 opts into a per-8 one-bit table selector (+0.125 bit/weight).
  "packed_a4_stages": 2,
  # Number of consecutive K elements that share one three-stage exponent.
  # 4 is the original layout; 2 doubles the exponent bytes for finer local
  # range and is available for W1/W2 only when packed_a4_stages == 3.
  "packed_a4_inner_group": 4,
  # Directory of a calibration-span sidecar built by
  # `cache_dit.quantization.svdquant.calibration_spans.build_svdq_calibration_spans`.
  # It is the alternative calibration source for SVDQ PTQ: a sidecar carries the per-layer
  # activation spans of an earlier calibration run, so quantization never runs a calibration
  # forward pass and can be executed layer by layer from a bounded weight stream. It is mutually
  # exclusive with `calibrate_fn` and is never serialized into a checkpoint (inference load reads
  # the packed tensors only).
  "calibration_spans_path": None,
}


def _parse_svdq_quant_type(quant_type: str) -> tuple[str, int, bool]:
  match = _SVDQ_QUANT_TYPE_PATTERN.fullmatch(quant_type)
  if match is None:
    raise ValueError("SVDQ currently supports quant_type in the form `svdq_int4_r{rank}`, "
                     "`svdq_int4_r{rank}_dq`, `svdq_nvfp4_r{rank}`, `svdq_nvfp4_r{rank}_dq`, "
                     "`svdq_fp8_r{rank}`, `svdq_fp8_r{rank}_dq`, `svdq_w8a8_r{rank}`, "
                     "`svdq_w4a8_r{rank}`, `svdq_fp6_r{rank}`, `svdq_w6a6_r{rank}`, "
                     "`svdq_w1a4_r{rank}`, `svdq_w2a4_r{rank}`, `svdq_w3a4_r{rank}`, "
                     "or their `_dq` forms, "
                     f"got {quant_type!r}.")
  return match.group(1), int(match.group(2)), match.group(3) == "_dq"


def _get_svdq_precision(quant_type: str) -> str:
  base_name, _, _ = _parse_svdq_quant_type(quant_type)
  precision = base_name.removeprefix("svdq_")
  return _SVDQ_RUNTIME_PRECISION_ALIASES.get(precision, precision)


def canonical_svdq_manifest_precision(precision: str) -> str:
  """Return the canonical family spelling recorded in manifests and provenance.

  Only manifest metadata and cross-spelling checkpoint comparison use this mapping; runtime
  quantizers keep `fp6` and `w6a6` as distinct accepted spellings.

  :param precision: Raw SVDQ precision spelling such as `w8a8`, `fp6` or `fp8`.
  :returns: `w8a8` -> `fp8`, `fp6` -> `w6a6`, and every other spelling unchanged.
  :raises TypeError: If `precision` is not a string.
  """

  if not isinstance(precision, str):
    raise TypeError(f"precision must be a str, got {type(precision)}.")
  normalized = precision.strip().lower()
  return _SVDQ_MANIFEST_PRECISION_ALIASES.get(normalized, normalized)


def canonical_svdq_quant_type(quant_type: str) -> str:
  """Return the canonical manifest spelling of an SVDQ ``quant_type``.

  Used only for manifest provenance and cross-spelling checkpoint comparison, so
  `svdq_fp6_r32` and `svdq_w6a6_r32` compare equal while the runtime spellings stay
  untouched.

  :param quant_type: SVDQ quantization type such as `svdq_w8a8_r32_dq`.
  :returns: The same type rewritten with the canonical family precision.
  """

  base_name, rank, is_dq = _parse_svdq_quant_type(quant_type)
  precision = canonical_svdq_manifest_precision(base_name.removeprefix("svdq_"))
  return f"svdq_{precision}_r{rank}{'_dq' if is_dq else ''}"


def is_offline_svdq_dq_tp_supported(quant_type: str) -> bool:
  """Return whether offline TP conversion supports this SVDQ DQ `quant_type`.

  `cache-dit-convert --parallel-config tp=N` bakes per-rank local SVDQ checkpoints through the
  native zero-DTensor TP runtime. This predicate is the single definition of the families that
  have that offline path verified, shared by the non-streaming converter whitelist and later
  streaming gates.

  :param quant_type: Quantization type string such as `svdq_fp8_r32_dq` or `svdq_w2a4_r64_dq`.
  :returns: ``True`` for dynamic-quantization SVDQ types whose family has a verified offline
    TP conversion and direct-load path.
  """

  if not isinstance(quant_type, str) or not quant_type.startswith("svdq_"):
    return False
  try:
    _, rank, is_dq = _parse_svdq_quant_type(quant_type)
  except ValueError:
    return False
  if not is_dq:
    return False
  precision = canonical_svdq_manifest_precision(_get_svdq_precision(quant_type))
  return (precision in _SVDQ_OFFLINE_TP_DQ_PRECISIONS
          and rank in SVDQ_FAMILY_RANKS.get(precision, ()))


def _resolve_svdq_bool_kwarg(key: str, value: Any) -> bool:
  if not isinstance(value, bool):
    raise TypeError(f"svdq_kwargs[{key!r}] must be a bool, got {type(value)}.")
  return value


def _resolve_svdq_calibrate_precision(key: str, value: Any) -> str:
  if not isinstance(value, str):
    raise TypeError(f"svdq_kwargs[{key!r}] must be a str, got {type(value)}.")
  normalized = value.lower()
  if normalized not in _SVDQ_CALIBRATE_PRECISIONS:
    raise ValueError(
      f"svdq_kwargs[{key!r}] must be one of {_SVDQ_CALIBRATE_PRECISIONS}, got {value!r}.")
  return normalized


def _resolve_svdq_runtime_kernel(key: str, value: Any) -> str | None:
  if value is None:
    return None
  if not isinstance(value, str):
    raise TypeError(f"svdq_kwargs[{key!r}] must be one of {_SVDQ_RUNTIME_KERNELS} or None, "
                    f"got {type(value)}.")
  normalized = value.lower()
  if normalized not in _SVDQ_RUNTIME_KERNELS:
    raise ValueError(f"svdq_kwargs[{key!r}] must be one of {_SVDQ_RUNTIME_KERNELS} or None; "
                     f"got {value!r}. The deprecated per-implementation selectors are rejected; "
                     "the native runtime now has a single W4A4 GEMM.")
  from ..kernels.flashinfer import DEFAULT_FLASHINFER_RUNTIME, FLASHINFER_RUNTIME

  if normalized == FLASHINFER_RUNTIME:
    # Bare `flashinfer` names the fused-prefix chain; the CuTe chain is always explicit.
    normalized = DEFAULT_FLASHINFER_RUNTIME
  return normalized


def _resolve_svdq_lora_layout(key: str, value: Any) -> str | None:
  if value is None:
    return None
  if not isinstance(value, str):
    raise TypeError(f"svdq_kwargs[{key!r}] must be 'native', 'row_major', or None, "
                    f"got {type(value)}.")
  normalized = value.lower()
  if normalized not in ("native", "row_major"):
    raise ValueError(f"svdq_kwargs[{key!r}] must be 'native', 'row_major', or None; "
                     f"got {value!r}.")
  return normalized


def _resolve_svdq_quantize_device(key: str, value: Any) -> str:
  if not isinstance(value, str):
    raise TypeError(f"svdq_kwargs[{key!r}] must be a str, got {type(value)}.")
  normalized = value.lower()
  if normalized not in _SVDQ_QUANTIZE_DEVICES:
    raise ValueError(
      f"svdq_kwargs[{key!r}] must be one of {_SVDQ_QUANTIZE_DEVICES}, got {value!r}.")
  return normalized


def _resolve_svdq_smooth_strategy(key: str, value: Any) -> str:
  if not isinstance(value, str):
    raise TypeError(f"svdq_kwargs[{key!r}] must be a str, got {type(value)}.")
  normalized = value.lower()
  if normalized not in _SVDQ_SMOOTH_STRATEGIES:
    raise ValueError(
      f"svdq_kwargs[{key!r}] must be one of {_SVDQ_SMOOTH_STRATEGIES}, got {value!r}.")
  return normalized


def _resolve_svdq_nvfp4_residual_scale_search(key: str, value: Any) -> str:
  if not isinstance(value, str):
    raise TypeError(f"svdq_kwargs[{key!r}] must be a str, got {type(value)}.")
  normalized = value.lower()
  if normalized not in _SVDQ_NVFP4_RESIDUAL_SCALE_SEARCHES:
    raise ValueError(f"svdq_kwargs[{key!r}] must be one of "
                     f"{_SVDQ_NVFP4_RESIDUAL_SCALE_SEARCHES}, got {value!r}.")
  return normalized


def _resolve_svdq_positive_int_or_none(key: str, value: Any) -> int | None:
  if value is None:
    return None
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(f"svdq_kwargs[{key!r}] must be an int or None, got {type(value)}.")
  if value <= 0:
    raise ValueError(f"svdq_kwargs[{key!r}] must be a positive integer, got {value}.")
  return value


def _resolve_svdq_positive_int(key: str, value: Any) -> int:
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(f"svdq_kwargs[{key!r}] must be an int, got {type(value)}.")
  if value <= 0:
    raise ValueError(f"svdq_kwargs[{key!r}] must be a positive integer, got {value}.")
  return value


def _resolve_svdq_non_negative_int(key: str, value: Any) -> int:
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(f"svdq_kwargs[{key!r}] must be an int, got {type(value)}.")
  if value < 0:
    raise ValueError(f"svdq_kwargs[{key!r}] must be a non-negative integer, got {value}.")
  return value


def _resolve_svdq_packed_a4_stages(key: str, value: Any) -> int:
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(f"svdq_kwargs[{key!r}] must be an int, got {type(value)}.")
  if value not in (2, 3):
    raise ValueError(f"svdq_kwargs[{key!r}] must be 2 or 3, got {value}.")
  return value


def _resolve_svdq_packed_a4_inner_group(key: str, value: Any) -> int:
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(f"svdq_kwargs[{key!r}] must be an int, got {type(value)}.")
  if value not in (2, 4):
    raise ValueError(f"svdq_kwargs[{key!r}] must be 2 or 4, got {value}.")
  return value


def _resolve_svdq_positive_float(key: str, value: Any) -> float:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise TypeError(f"svdq_kwargs[{key!r}] must be a float, got {type(value)}.")
  resolved = float(value)
  if resolved <= 0.0:
    raise ValueError(f"svdq_kwargs[{key!r}] must be positive, got {value}.")
  return resolved


def _resolve_svdq_few_shot_relax_factor(key: str, value: Any) -> float:
  resolved = _resolve_svdq_positive_float(key, value)
  if resolved < 1.0:
    raise ValueError(f"svdq_kwargs[{key!r}] must be >= 1.0, got {value}.")
  return resolved


def _resolve_svdq_ratio(key: str, value: Any) -> float:
  resolved = _resolve_svdq_positive_float(key, value)
  if resolved > 1.0:
    raise ValueError(f"svdq_kwargs[{key!r}] must be in the range (0, 1], got {value}.")
  return resolved


def _resolve_svdq_few_shot_relax_strategy(key: str, value: Any) -> str:
  if not isinstance(value, str):
    raise TypeError(f"svdq_kwargs[{key!r}] must be a str, got {type(value)}.")
  normalized = value.lower()
  if normalized == "top_q4":
    normalized = "top"
  if normalized not in _SVDQ_FEW_SHOT_RELAX_STRATEGIES:
    raise ValueError(
      f"svdq_kwargs[{key!r}] must be one of {_SVDQ_FEW_SHOT_RELAX_STRATEGIES} or the alias "
      f"'top_q4', got {value!r}.")
  return normalized


def _resolve_svdq_calibration_spans_path(key: str, value: Any) -> str | None:
  if value is None:
    return None
  if not isinstance(value, str):
    raise TypeError(f"svdq_kwargs[{key!r}] must be a str or None, got {type(value)}.")
  stripped = value.strip()
  if not stripped:
    raise ValueError(f"svdq_kwargs[{key!r}] must be a non-empty sidecar directory path.")
  return stripped


def _resolve_fp4_kwargs(fp4_kwargs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
  if fp4_kwargs is None:
    return dict(_FP4_KWARGS_DEFAULTS)
  if not isinstance(fp4_kwargs, dict):
    raise TypeError(f"fp4_kwargs must be a dict, got {type(fp4_kwargs)}.")
  unknown_keys = set(fp4_kwargs) - set(_FP4_KWARGS_DEFAULTS)
  if unknown_keys:
    raise ValueError("Unsupported native NVFP4 kwargs: "
                     f"{sorted(unknown_keys)}. Allowed keys: {sorted(_FP4_KWARGS_DEFAULTS)}.")
  resolved = dict(_FP4_KWARGS_DEFAULTS)
  if "weight_scale_search" in fp4_kwargs:
    value = fp4_kwargs["weight_scale_search"]
    if not isinstance(value, str):
      raise TypeError(f"fp4_kwargs['weight_scale_search'] must be a str, got {type(value)}.")
    normalized = value.lower()
    if normalized not in _FP4_WEIGHT_SCALE_SEARCHES:
      raise ValueError(f"fp4_kwargs['weight_scale_search'] must be one of "
                       f"{_FP4_WEIGHT_SCALE_SEARCHES}, got {value!r}.")
    resolved["weight_scale_search"] = normalized
  return resolved


def _resolve_auto_precision(auto_precision: Optional[Dict[str, Any]],
                            base_quant_type: str) -> Optional[Dict[str, Any]]:
  if auto_precision is None:
    return None
  if not isinstance(auto_precision, dict):
    raise TypeError(f"auto_precision must be a dict, got {type(auto_precision)}.")
  provided = set(auto_precision)
  unknown = sorted(provided - set(_AUTO_PRECISION_KEYS))
  if unknown:
    raise ValueError(f"Unsupported auto_precision keys: {unknown}. Allowed keys: "
                     f"{list(_AUTO_PRECISION_KEYS)}.")
  enabled = auto_precision.get("enabled", True)
  if not isinstance(enabled, bool):
    raise TypeError(f"auto_precision['enabled'] must be a bool, got {type(enabled)}.")
  if not enabled:
    return None

  policy = auto_precision.get("policy")
  if policy is not None:
    if not isinstance(policy, str):
      raise TypeError(f"auto_precision['policy'] must be a str, got {type(policy)}.")
    policy = policy.strip().lower()
    if policy not in _AUTO_PRECISION_POLICIES:
      raise ValueError(f"auto_precision['policy'] must be one of {_AUTO_PRECISION_POLICIES}, "
                       f"got {auto_precision['policy']!r}.")
  plan_path = auto_precision.get("plan_path")
  if plan_path is not None and (not isinstance(plan_path, str) or not plan_path.strip()):
    raise ValueError("auto_precision['plan_path'] must be a non-empty path string.")
  if plan_path is not None:
    plan_path = plan_path.strip()
  if policy is None:
    policy = "replay" if plan_path is not None else "observer"
  if policy == "replay":
    if plan_path is None:
      raise ValueError("auto_precision policy='replay' requires plan_path.")
    conflicts = sorted(
      provided & {
        "calibration_fn", "high_quant_type", "budget_ratio", "budget_scope", "score_aggregation",
        "allocator", *_GRADIENT_ONLY_KEYS
      })
    if conflicts:
      raise ValueError("auto_precision replay takes all plan-generation options from plan_path; "
                       f"do not also provide {conflicts}.")
    return {"enabled": True, "policy": "replay", "plan_path": plan_path}
  if plan_path is not None:
    raise ValueError("auto_precision plan_path requires policy='replay'.")

  resolved: Dict[str, Any] = {
    "enabled": True,
    "high_quant_type": "float8_per_row",
    "budget_ratio": 0.2,
    "policy": policy,
    "calibration_fn": None,
  }
  if "budget_scope" in auto_precision:
    value = auto_precision["budget_scope"]
    if not isinstance(value, str):
      raise TypeError(f"auto_precision['budget_scope'] must be a str, got {type(value)}.")
    normalized = value.strip().lower()
    if normalized not in ("eligible", "total"):
      raise ValueError("auto_precision['budget_scope'] must be 'eligible' or 'total', "
                       f"got {value!r}.")
    resolved["budget_scope"] = normalized
  for key, allowed in (("score_aggregation", ("weighted", "mean", "median", "max")),
                       ("allocator", ("score", "density"))):
    if key not in auto_precision:
      continue
    if key == "score_aggregation":
      if policy != "observer":
        raise ValueError(f"auto_precision[{key!r}] requires policy='observer'; gradient scores "
                         "are already aggregated per observation step.")
    elif policy not in ("observer", "gradient"):
      raise ValueError(f"auto_precision[{key!r}] requires policy='observer' or policy='gradient'.")
    value = auto_precision[key]
    if not isinstance(value, str):
      raise TypeError(f"auto_precision[{key!r}] must be a str, got {type(value)}.")
    normalized = value.strip().lower()
    if normalized not in allowed:
      raise ValueError(f"auto_precision[{key!r}] must be one of {allowed}, got {value!r}.")
    resolved[key] = normalized
  if "high_quant_type" in auto_precision:
    value = auto_precision["high_quant_type"]
    if not isinstance(value, str):
      raise TypeError(f"auto_precision['high_quant_type'] must be a str, got {type(value)}.")
    normalized = value.strip().lower()
    high_types = ("bf16", "float8_per_row", "float8_per_tensor", "float8_per_block",
                  "float8_weight_only", "nvfp4", "nvfp4_weight_only")
    if normalized not in high_types:
      raise ValueError(f"auto_precision['high_quant_type'] must be one of {high_types}, "
                       f"got {value!r}.")
    resolved["high_quant_type"] = normalized
  if "budget_ratio" in auto_precision:
    value = auto_precision["budget_ratio"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
      raise TypeError(f"auto_precision['budget_ratio'] must be a float, got {type(value)}.")
    if not 0.0 <= float(value) <= 1.0:
      raise ValueError(f"auto_precision['budget_ratio'] must be in [0, 1], got {value!r}.")
    resolved["budget_ratio"] = float(value)
  if "calibration_fn" in auto_precision:
    value = auto_precision["calibration_fn"]
    if value is not None and not callable(value):
      raise TypeError("auto_precision['calibration_fn'] must be callable or None.")
    resolved["calibration_fn"] = value
  if policy != "gradient":
    gradient_keys = sorted(provided & set(_GRADIENT_ONLY_KEYS))
    if gradient_keys:
      raise ValueError(f"auto_precision {gradient_keys} require policy='gradient'.")
  else:
    steps = auto_precision.get("gradient_steps", 1)
    if type(steps) is not int or steps < 1:
      raise ValueError(f"auto_precision['gradient_steps'] must be an integer >= 1, got {steps!r}.")
    resolved["gradient_steps"] = steps
    action = auto_precision.get("gradient_consistency", "warn")
    if not isinstance(action, str):
      raise TypeError("auto_precision['gradient_consistency'] must be a str, got "
                      f"{type(action)}.")
    normalized_action = action.strip().lower()
    if normalized_action not in _GRADIENT_CONSISTENCY_ACTIONS:
      raise ValueError("auto_precision['gradient_consistency'] must be one of "
                       f"{_GRADIENT_CONSISTENCY_ACTIONS}, got {action!r}.")
    resolved["gradient_consistency"] = normalized_action
    for key in ("gradient_max_host_bytes", "gradient_max_device_bytes"):
      value = auto_precision.get(key)
      if value is None:
        resolved[key] = None
        continue
      if type(value) is not int:
        raise TypeError(f"auto_precision[{key!r}] must be a positive integer or None, got "
                        f"{type(value)}.")
      if value <= 0:
        raise ValueError(f"auto_precision[{key!r}] must be a positive integer, got {value!r}.")
      resolved[key] = value
  if resolved["policy"] in ("observer", "gradient") and resolved["calibration_fn"] is None:
    raise ValueError(f"auto_precision policy={resolved['policy']!r} requires a callable "
                     "calibration_fn.")
  if resolved["high_quant_type"] == base_quant_type:
    raise ValueError("auto_precision['high_quant_type'] must differ from the base quant_type "
                     f"{base_quant_type!r}.")
  return resolved


def _warn_about_aggressive_svdq_few_shot_relax_factor(svdq_kwargs: Dict[str, Any]) -> None:
  if svdq_kwargs.get("smooth_strategy") != "few_shot":
    return
  if svdq_kwargs.get("few_shot_relax_strategy") == "fixed":
    return

  relax_factor = float(svdq_kwargs["few_shot_relax_factor"])
  if relax_factor <= _SVDQ_FEW_SHOT_RELAX_WARN_THRESHOLD:
    return

  warnings.warn(
    f"svdq_kwargs['few_shot_relax_factor']={relax_factor} is aggressive for SVDQ few-shot DQ "
    "activation-span relaxation and may oversmooth or blur outputs. Prefer values around 1.5-2.5 "
    "first, then tune relax_strategy or few_shot_relax_top_ratio if more headroom is needed.",
    RuntimeWarning,
    stacklevel=3,
  )


def _resolve_svdq_kwargs(svdq_kwargs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
  if svdq_kwargs is None:
    return dict(_SVDQ_KWARGS_DEFAULTS)
  if not isinstance(svdq_kwargs, dict):
    raise TypeError(f"svdq_kwargs must be a dict, got {type(svdq_kwargs)}.")

  unknown_keys = set(svdq_kwargs) - set(_SVDQ_KWARGS_DEFAULTS)
  if unknown_keys:
    raise ValueError("Unsupported SVDQ PTQ kwargs: "
                     f"{sorted(unknown_keys)}. Allowed keys: {sorted(_SVDQ_KWARGS_DEFAULTS)}.")

  resolved = dict(_SVDQ_KWARGS_DEFAULTS)
  validators = {
    "streaming": _resolve_svdq_bool_kwarg,
    "calibrate_precision": _resolve_svdq_calibrate_precision,
    "runtime_kernel": _resolve_svdq_runtime_kernel,
    "lora_layout": _resolve_svdq_lora_layout,
    "quantize_device": _resolve_svdq_quantize_device,
    "offload_quantized_layers_to_cpu": _resolve_svdq_bool_kwarg,
    "layerwise_offload": _resolve_svdq_bool_kwarg,
    "async_transfer": _resolve_svdq_bool_kwarg,
    "transfer_buckets": _resolve_svdq_positive_int,
    "prefetch_limit": _resolve_svdq_bool_kwarg,
    "max_copy_streams": _resolve_svdq_positive_int_or_none,
    "max_inflight_prefetch_bytes": _resolve_svdq_positive_int_or_none,
    "persistent_buckets": _resolve_svdq_non_negative_int,
    "persistent_bins": _resolve_svdq_positive_int,
    "defer_move_to_execution_device": _resolve_svdq_bool_kwarg,
    "activation_buffer_flush_sample_count": _resolve_svdq_positive_int_or_none,
    "activation_buffer_flush_cpu_bytes": _resolve_svdq_positive_int_or_none,
    "smooth_strategy": _resolve_svdq_smooth_strategy,
    "few_shot_steps": _resolve_svdq_positive_int_or_none,
    "few_shot_relax_factor": _resolve_svdq_few_shot_relax_factor,
    "few_shot_relax_top_ratio": _resolve_svdq_ratio,
    "few_shot_relax_strategy": _resolve_svdq_few_shot_relax_strategy,
    "few_shot_auto_compile": _resolve_svdq_bool_kwarg,
    "fused_mlp": _resolve_svdq_bool_kwarg,
    "svd_refine_iters": _resolve_svdq_non_negative_int,
    "nvfp4_residual_scale_search": _resolve_svdq_nvfp4_residual_scale_search,
    "packed_a4_stages": _resolve_svdq_packed_a4_stages,
    "packed_a4_inner_group": _resolve_svdq_packed_a4_inner_group,
    "calibration_spans_path": _resolve_svdq_calibration_spans_path,
  }
  for key, value in svdq_kwargs.items():
    resolved[key] = validators[key](key, value)
  # The fused epilogue is layout agnostic: it writes the native FP32 fragment D in place or reduces
  # into an FP32 scratch and rounds it to the row-major BF16 D, so `fused_mlp` no longer forces a
  # layout and the CuTe default (row_major) stays in effect.
  _warn_about_aggressive_svdq_few_shot_relax_factor(resolved)
  return resolved


# Layers skipped by default: embeddings and modulation tables are tiny, and quantizing them costs
# far more accuracy than it saves memory.
DEFAULT_EXCLUDE_LAYERS = (
  "embedder",
  "embed",
  "modulation",
  "mod",
)

_CACHE_DIT_FP8_TYPES = frozenset({
  "float8_per_row",
  "float8_per_tensor",
  "float8_per_block",
})
_CACHE_DIT_FP8_WEIGHT_ONLY_TYPES = frozenset({"float8_weight_only"})
_CACHE_DIT_FP4_WEIGHT_ONLY_TYPES = frozenset({"nvfp4_weight_only"})
_CACHE_DIT_NVFP4_TYPES = frozenset({"nvfp4", "nvfp4_weight_only"})
_CACHE_DIT_NATIVE_TYPES = (_CACHE_DIT_FP8_TYPES | _CACHE_DIT_FP8_WEIGHT_ONLY_TYPES
                           | _CACHE_DIT_NVFP4_TYPES)
_CACHE_DIT_ONLINE_TYPES = (_CACHE_DIT_FP8_TYPES | _CACHE_DIT_FP8_WEIGHT_ONLY_TYPES
                           | {"nvfp4", "mxfp4_weight_only", "fp6_weight_only", "fp6_w6a6"}
                           | _CACHE_DIT_FP4_WEIGHT_ONLY_TYPES)
# Keys read from each `components_to_quantize[component]` override mapping by
# `QuantizeConfig.expand_configs`; any other key is rejected instead of being silently dropped.
_COMPONENT_OVERRIDE_KEYS = frozenset({
  "auto_precision",
  "backend",
  "calibrate_fn",
  "exclude_layers",
  "filter_fn",
  "fp4_fused_mlp",
  "fp4_kwargs",
  "fp8_fused_mlp",
  "mxfp4_block_size",
  "mxfp4_quantize_device",
  "observer",
  "per_tensor_fallback",
  "precision_plan",
  "quant_type",
  "regional_quantize",
  "repeated_blocks",
  "serialize_to",
  "svdq_kwargs",
  "verbose",
})


@dataclasses.dataclass
class QuantizeConfig:
  """Unified quantization configuration for cache-dit workflows.

  `QuantizeConfig` is the user-facing control surface for both TorchAO-backed online quantization
  flows and cache-dit's native SVDQ workflows. The top-level fields describe what to quantize,
  which backend to use, and how to scope quantization across components or repeated transformer
  blocks, while `svdq_kwargs` contains backend-specific controls for the SVDQ path.
  """

  # Quantization backend. AUTO uses MINDIESD for W8A8 on NPU, CACHE_DIT for SVDQ/MXFP4,
  # and TORCHAO otherwise. An explicit CACHE_DIT with one of
  # the three float8 types or float8_weight_only selects cache-dit's own FP8 path;
  # quant_type="nvfp4" or "nvfp4_weight_only" selects cache-dit's native NVFP4 path.
  backend: str | QuantizeBackend | None = QuantizeBackend.AUTO
  # Quantization type, currently support "float8_weight_only" and "float8_per_row",
  # "float8_per_tensor", "float8_per_block", "int8_per_row", "int8_per_tensor",
  # "int8_weight_only", "int4_weight_only", "nvfp4", "nvfp4_weight_only", etc.
  quant_type: str = "float8_per_row"
  # The layers specified in this variable will be excluded from quantization,
  # even if they are in the repeated blocks or not filtered out by filter_fn.
  # The format of the layer name should be the same as the name in the model's
  # state_dict, e.g, "transformer.blocks.0.attn.to_k.weight". This is useful
  # for cases when some specific layers cannot be quantized for some reasons,
  # e.g, they are already very small and quantization may cause significant
  # accuracy drop, or they are not supported to be quantized due to some
  # technical reasons, etc.
  exclude_layers: Optional[list] = dataclasses.field(
    default_factory=lambda: list(DEFAULT_EXCLUDE_LAYERS))
  # Quantize the _repeated_ blocks in the transformer (Diffusers).
  regional_quantize: bool = True  # name 'regional', vs regional compile.
  # For models outside of diffusers, users can specify the repeated blocks
  # by setting this variable to a list of block names.
  repeated_blocks: List[str] = dataclasses.field(default_factory=list)
  # A filter function to determine whether to quantize a specific module or not,
  # it will be called in the format of filter_fn(m: nn.Module, name: str) -> bool.
  # It should return True if the module needs to be quantized, otherwise False.
  # If filter_fn is specified, the exclude_layers will be ignored.
  filter_fn: Optional[Any] = None  # Usually not use.
  # components_to_quantize: (list[str] or dict[str, str], optional)
  # specify the components to quantize, if None, only the transformer
  # module will be quantized. e.g:
  # - List[str]: ['transformer', 'text_encoder'] quantize to 'quant_type'
  # - Dict[str, Dict[str, str]]: {
  #     'transformer': {'quant_type': 'float8_per_row'},
  #     'text_encoder': {'quant_type': 'float8_weight_only'}
  #   }.
  # The 'quant_type' will be ignored in this case, each module will quantized to
  # it's specified quantization type.
  components_to_quantize: Optional[Union[List[str], Dict[str, Dict[str, str]]]] = None
  # Compatibility switch for TorchAO FP8 on the default PyTorch DTensor TP path: when
  # enabled, TP rowwise layers that cannot run float8 per-row fall back to
  # float8 per-tensor; when disabled those layers are skipped. The explicit native
  # zero-DTensor TP path (tp_overlap / tp_sequence_parallel) quantizes plain local
  # layers directly and ignores this flag.
  per_tensor_fallback: bool = True
  # Precision plan is a dict specifying the quantization type for each layer, it will
  # override the quant_type and components_to_quantize. The layers not contained in
  # the precision plan will be quantized according to the basic quant_type and
  # components_to_quantize. The format of the dict is
  # {
  #     'attn.to_q': 'float8_per_tensor',   # better performance
  #     'attn.to_k': 'float8_per_row',      # better accuracy
  #     'attn.to_v': 'float8_per_row',      # better accuracy
  #     'attn.to_out': 'float8_per_tensor', # better performance
  #     ...
  # }
  # The keys are the layer names, which should be the same as the name in the model's
  # state_dict, e.g, the layers that contain "to_q", "to_k", "to_v" in their names will
  # be quantized to different types according to the precision_plan. This is useful for
  # cases when users want to have more control over the quantization type of each layer,
  # and want to achieve better accuracy by using different quantization types for different
  # layers based on their sensitivity to quantization. Applies whether regional_quantize is
  # True (within repeated blocks) or False (across the whole module).
  precision_plan: Optional[Dict[str, str]] = None
  # Calibrate function for SVDQuant PTQ workflow, it will be called in the format of:
  # calibrate_fn(model) -> Any, users can run their calibration data through the model
  # in this function, and the calibration data will be collected by the observers
  # registered in the model (outsied the calibration function), this is useful for
  # SVDQuant PTQ workflow, where we need to collect the activation statistics to
  # compute the smooth scale for quantization. Currently this is only used for
  # SVDQuant PTQ workflow, and it will be ignored for other quantization workflows.
  # For example, in SVDQuant PTQ workflow, users can specify the calibrate_fn to run
  # the calibration dataset through the model:
  #   calibration_dataloader = DataLoader(calibration_dataset, batch_size=1)
  #   def calibrate_fn(**kwargs):
  #       pipe.eval()
  #       with torch.inference_mode():
  #           for batch in calibration_dataloader:
  #               pipe(batch)
  calibrate_fn: Optional[Callable[..., Any]] = None
  # The directory to serialize the quantization model, if needed, e.g, for SVDQuant PTQ workflow,
  # after the quantization parameters are computed, we can serialize the quantized model to
  # the specified path for later loading and inference. This is useful for scenarios when users
  # want to separate the quantization process and the inference process, or when the quantization
  # process is time-consuming and they want to save the quantized model for later use.
  # e.g, serialize_to="./FLUX.1-dev-svdq/", quant_type="svdq_int4_r32", after the quantization is
  # done, the quantized model will be serialized to:
  # "./FLUX.1-dev-svdq/svdq_int4_r32.safetensors".
  serialize_to: Optional[str] = None
  # Backend-specific kwargs for SVDQ PTQ. These settings affect not only the
  # calibration callback but also quantization math, serialization metadata,
  # and load compatibility, so they are grouped under a validated backend-
  # specific dict instead of being exposed as many top-level config fields.
  #
  # .. note::
  #    `few_shot_auto_compile` currently requires ``quantize_device: "cuda"``
  #    inside ``svdq_kwargs``.  See the comment on that key for details.
  svdq_kwargs: Optional[Dict[str, Any]] = None
  # Enable structural GELU/SwiGLU fusion after native FP8 module replacement.
  # This top-level switch is intentionally invalid for TorchAO, SVDQ and native NVFP4;
  # SVDQ-FP8 enables the same structural fusion through ``svdq_kwargs['fused_mlp']``.
  fp8_fused_mlp: bool = False
  # Enable the same structural fusion after native NVFP4 module replacement.
  fp4_fused_mlp: bool = False
  # MXFP4 (native CACHE_DIT backend) group size along K. The OCP Microscaling
  # spec defines MX formats with a group size of 32 and an E8M0 shared scale;
  # the field is exposed for future variants but 32 is the only spec-compliant
  # value today (validated in `QuantizeConfig.__post_init__`).
  mxfp4_block_size: int = 32
  # Device used for the one-time MXFP4 weight packing. ``auto`` packs on the
  # accelerator when CUDA is available (250-300x faster than CPU) and falls
  # back to the weight device otherwise; the packed buffers always return to
  # the weight's original device. Use ``cpu`` to force the slow reference path.
  mxfp4_quantize_device: str = "auto"
  # Whether to print detailed quantization information, such as the quantization
  # type of each layer, the reason for skipping quantization, etc. This is useful
  # for debugging and analysis.
  verbose: bool = False
  # Per-layer accuracy observers for quantization analysis. **Disabled by
  # default** (`None`): when unset the quantize path skips the observer logic
  # entirely -- no module walk, no bf16 weight snapshot, no forward hooks -- so
  # `quantize()` and inference run exactly as before with zero overhead.
  # Opt in explicitly for a diagnostic run only, e.g.
  #   QuantizeConfig(
  #     quant_type="float8_per_row",
  #     observer=QuantizationObserverConfig(enabled=True,
  #                                         json_path="./fp8_observers.json"),
  #   )
  # Cost when enabled: one bf16 GEMM per observed layer per forward
  # (~1.5-2x transformer forward time) plus a bf16 weight snapshot on host RAM
  # (or on device with keep_refs_on_gpu=True). Never enable it while measuring
  # latency or throughput.
  observer: Optional[QuantizationObserverConfig] = None
  # Native NVFP4 offline packing options. Only valid with backend='cache_dit' and
  # quant_type in ('nvfp4', 'nvfp4_weight_only'). ``weight_scale_search`` selects
  # "rtn" (default, CUDA kernel scale) or "4o6" (Four Over Six per-block scale
  # search). It only changes packed weight bytes; loading and inference reuse the
  # original NVFP4Linear path without re-running the search.
  fp4_kwargs: Optional[Dict[str, Any]] = None
  # Automatic mixed-precision planner (single GPU, native FP8/NVFP4 only). When
  # enabled, role groups (QKV, MLP, fused MLP pairs) are ordered by the selected
  # policy under a parameter budget:
  #   auto_precision={
  #     "high_quant_type": "float8_per_row",  # or "bf16" to exclude
  #     "budget_ratio": 0.2,
  #     "policy": "observer",                  # or "fixed_role"
  #     "calibration_fn": lambda model: ...,   # required for policy="observer"
  #   }
  # The observer policy uses QuantizeObserver's group-level sqrt(sum(sse)/sum(sref))
  # after low-precision quantization; fixed_role needs no calibration. The plan is
  # resolved before any layer is replaced, and the resolved plan/exclude_layers
  # become the effective config metadata. Mutually exclusive with precision_plan
  # and config.observer; single-GPU only.
  auto_precision: Optional[Dict[str, Any]] = None
  # Internal provenance for an exact auto-precision result whose base type is not NVFP4.
  # This keeps its validated NVFP4 recipe serializable after the transient planner is removed.
  _auto_precision_has_nvfp4: bool = dataclasses.field(default=False, repr=False)
  # Internal provenance for a config restored from a serialized checkpoint manifest. A checkpoint
  # snapshot never carries the calibration source of an SVDQ PTQ run (`calibrate_fn` cannot be
  # serialized and the sidecar path is stripped), so inference load has to rebuild the config
  # without re-running the PTQ calibration-source requirements. Only explicit loader calls set it,
  # it is never accepted from an untrusted snapshot, and it is cleared at the end of
  # `__post_init__` so a restored config can never hand the bypass to a later quantization call.
  _svdq_inference_load: bool = dataclasses.field(default=False, repr=False)

  def __post_init__(self):
    if type(self._auto_precision_has_nvfp4) is not bool:
      raise TypeError("_auto_precision_has_nvfp4 is internal and must be a bool.")
    if type(self._svdq_inference_load) is not bool:
      raise TypeError("_svdq_inference_load is internal and must be a bool.")
    # Accept a plain dict from CLI/JSON callers; `None` keeps the feature off.
    if isinstance(self.observer, dict):
      self.observer = QuantizationObserverConfig(**self.observer)
    if self.precision_plan is not None:
      from collections.abc import Mapping

      if (not isinstance(self.precision_plan, Mapping)
          or any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
                 for k, v in self.precision_plan.items())):
        raise ValueError("precision_plan must be a mapping of layer name patterns to non-empty "
                         f"quant_type strings, got {self.precision_plan!r}.")
      if any(v.strip().lower() == "bf16" for v in self.precision_plan.values()):
        raise ValueError("precision_plan values must be quant_type strings, not 'bf16'; "
                         "use exclude_layers to keep layers in BF16.")
      self.precision_plan = {k: v.strip().lower() for k, v in self.precision_plan.items()}
    if self.observer is not None and self.observer.enabled:
      logger.warning("[observer] per-layer quantization observers are ENABLED: the "
                     "transformer forward gets ~1.5-2x slower. Use it for analysis only, "
                     "never for benchmarks or production.")
    # A caller that always forwards the field (a CLI does) passes `None` for "use the defaults";
    # every consumer iterates this list, so normalize it here instead of at each call site.
    if self.exclude_layers is None:
      self.exclude_layers = list(DEFAULT_EXCLUDE_LAYERS)
    raw_svdq_kwargs = dict(self.svdq_kwargs) if isinstance(self.svdq_kwargs,
                                                           dict) else self.svdq_kwargs
    if isinstance(self.quant_type, str):
      self.quant_type = self.quant_type.lower()
      self.quant_type = _FP6_QUANT_TYPE_ALIASES.get(self.quant_type, self.quant_type)
    # Resolve backend if it's in string format, and validate the backend.
    if self.backend is None:
      self.backend = QuantizeBackend.AUTO
    if isinstance(self.backend, str):
      self.backend = QuantizeBackend.from_str(self.backend)
    if self.backend == QuantizeBackend.AUTO:
      if self.quant_type == "w8a8_npu":
        self.backend = QuantizeBackend.MINDIESD
      elif self.quant_type.startswith(("svdq", "mxfp4", "fp6")):
        self.backend = QuantizeBackend.CACHE_DIT
      else:
        self.backend = QuantizeBackend.TORCHAO
    if self.quant_type == "w8a8_npu" and self.backend != QuantizeBackend.MINDIESD:
      raise ValueError("w8a8_npu requires backend='auto' or backend='mindiesd'.")
    if self.backend == QuantizeBackend.MINDIESD:
      if self.quant_type != "w8a8_npu":
        raise ValueError("The MindIE-SD backend requires quant_type='w8a8_npu'.")
      if self.calibrate_fn is not None or self.serialize_to is not None:
        raise ValueError("MindIE-SD W8A8 is online-only; calibration and serialization are "
                         "unsupported.")
      if self.components_to_quantize is not None or self.precision_plan is not None:
        raise ValueError("MindIE-SD W8A8 supports one Transformer without a precision plan.")
    if (self.fp8_fused_mlp and
        (self.backend != QuantizeBackend.CACHE_DIT or self.quant_type not in _CACHE_DIT_FP8_TYPES)):
      raise ValueError("fp8_fused_mlp=True requires backend='cache_dit' and one of "
                       f"{sorted(_CACHE_DIT_FP8_TYPES)}; got backend={self.backend}, "
                       f"quant_type={self.quant_type!r}.")
    if (self.fp4_fused_mlp
        and (self.backend != QuantizeBackend.CACHE_DIT or self.quant_type != "nvfp4")):
      raise ValueError("fp4_fused_mlp=True requires backend='cache_dit' and quant_type='nvfp4'; "
                       f"got backend={self.backend}, quant_type={self.quant_type!r}.")
    if self.auto_precision is not None:
      if self.precision_plan is not None:
        raise ValueError("auto_precision and precision_plan are mutually exclusive.")
      if not (self.backend == QuantizeBackend.CACHE_DIT
              and self.quant_type in _CACHE_DIT_NATIVE_TYPES):
        raise ValueError(
          "auto_precision requires backend='cache_dit' and a native FP8/NVFP4 quant_type "
          f"in {sorted(_CACHE_DIT_NATIVE_TYPES)}; got backend={self.backend}, "
          f"quant_type={self.quant_type!r}.")
      if self.observer is not None:
        raise ValueError("auto_precision manages its own calibration observer; leave "
                         "observer unset.")
      self.auto_precision = _resolve_auto_precision(self.auto_precision, self.quant_type)
    uses_nvfp4 = self._auto_precision_has_nvfp4 or self.quant_type in _CACHE_DIT_NVFP4_TYPES or (
      isinstance(self.precision_plan, dict) and any(value in _CACHE_DIT_NVFP4_TYPES
                                                    for value in self.precision_plan.values())
    ) or (isinstance(self.auto_precision, dict) and
          (self.auto_precision.get("high_quant_type") in _CACHE_DIT_NVFP4_TYPES or
           (self.auto_precision.get("policy") == "replay" and self.fp4_kwargs is not None)))
    if self.fp4_kwargs is not None:
      if not (self.backend == QuantizeBackend.CACHE_DIT and uses_nvfp4):
        raise ValueError("fp4_kwargs is only valid for native NVFP4 quantization "
                         "(backend='cache_dit' with a native NVFP4 quant_type); "
                         f"got backend={self.backend}, quant_type={self.quant_type!r}.")
      self.fp4_kwargs = _resolve_fp4_kwargs(self.fp4_kwargs)
    elif self.backend == QuantizeBackend.CACHE_DIT and self.quant_type in _CACHE_DIT_NVFP4_TYPES:
      self.fp4_kwargs = _resolve_fp4_kwargs(None)
    # MindIE-SD checks its optional runtime before loading or modifying the model.
    backend_supported = (self.backend == QuantizeBackend.MINDIESD or QuantizeBackend.is_supported(
      self.backend, self.quant_type, raw_svdq_kwargs))
    if not backend_supported:
      raise QuantizeBackendUnsupportedError(
        f"Quantization backend {self.backend} is not supported for quant_type "
        f"{self.quant_type!r} in this environment: "
        f"{_unsupported_backend_reason(self.backend, self.quant_type, raw_svdq_kwargs)}.")
    if self.backend == QuantizeBackend.TORCHAO and self.is_svdq():
      raise ValueError("SVDQuant quant_type requires backend='cache_dit' or backend='auto'.")
    if self.backend == QuantizeBackend.CACHE_DIT and not self.is_svdq():
      if self.quant_type not in _CACHE_DIT_ONLINE_TYPES:
        raise ValueError(
          "The cache-dit quantization backend supports SVDQuant, three FP8 types and NVFP4, "
          "plus native FP8/NVFP4 weight-only, MXFP4 and FP6; supported types are "
          f"{sorted(_CACHE_DIT_ONLINE_TYPES)} (MXFP4 is weight-only). "
          f"Got {self.quant_type!r}. Use --quantize-config backend=torchao for other quantization "
          "types.")
      if self.calibrate_fn is not None or self.serialize_to is not None:
        raise ValueError("cache-dit native FP8/NVFP4/FP6 is online-only; calibrate_fn and "
                         "serialize_to are not supported.")

    # Validate MXFP4 (native CACHE_DIT backend) configuration
    if self.is_mxfp4():
      if int(self.mxfp4_block_size) != 32:
        raise ValueError("MXFP4 currently only supports mxfp4_block_size=32 "
                         "(OCP Microscaling spec).")
      if str(self.mxfp4_quantize_device).lower() not in ("auto", "cpu", "cuda"):
        raise ValueError("mxfp4_quantize_device must be one of 'auto', 'cpu' or 'cuda'; "
                         f"got {self.mxfp4_quantize_device!r}.")
      if self.precision_plan is not None:
        raise ValueError("precision_plan is not supported for MXFP4 quantization yet.")
    if self.is_fp6() and self.precision_plan is not None:
      raise ValueError("precision_plan is not supported for FP6 quantization yet.")

    # Validate SVDQuant PTQ workflow configuration
    if self.is_svdq():
      _, svdq_rank, _ = _parse_svdq_quant_type(self.quant_type)
      precision = _get_svdq_precision(self.quant_type)
      allowed_ranks = SVDQ_FAMILY_RANKS[precision]
      if svdq_rank not in allowed_ranks:
        raise ValueError(f"SVDQ-{precision.upper()} supports rank {allowed_ranks}, "
                         f"got {svdq_rank}.")
      if self.components_to_quantize is not None:
        raise ValueError("components_to_quantize is not supported for SVDQuant PTQ yet.")
      if self.precision_plan is not None:
        raise ValueError("precision_plan is not supported for SVDQuant PTQ yet.")
      self.svdq_kwargs = _resolve_svdq_kwargs(self.svdq_kwargs)
      stages_unspecified = raw_svdq_kwargs is None or "packed_a4_stages" not in raw_svdq_kwargs
      if precision in ("w1a4", "w2a4") and stages_unspecified:
        self.svdq_kwargs["packed_a4_stages"] = 3
      if self.svdq_kwargs["packed_a4_stages"] == 3 and precision not in ("w1a4", "w2a4", "w3a4"):
        raise ValueError("svdq_kwargs['packed_a4_stages'] = 3 is only supported for "
                         "W1A4/W2A4/W3A4.")
      if self.svdq_kwargs["packed_a4_inner_group"] == 2 and precision not in ("w1a4", "w2a4"):
        raise ValueError("svdq_kwargs['packed_a4_inner_group'] = 2 is only supported for "
                         "W1A4/W2A4.")
      if self.svdq_kwargs["packed_a4_inner_group"] == 2 and self.svdq_kwargs[
          "packed_a4_stages"] != 3:
        raise ValueError("svdq_kwargs['packed_a4_inner_group'] = 2 requires "
                         "svdq_kwargs['packed_a4_stages'] = 3.")
      if (self.svdq_kwargs["nvfp4_residual_scale_search"] != "default" and precision != "nvfp4"):
        raise ValueError("svdq_kwargs['nvfp4_residual_scale_search'] is only supported for SVDQ "
                         f"NVFP4; got quant_type={self.quant_type!r}.")
      if precision in ("fp8", "w4a8", "w6a6", "fp6", "w1a4", "w2a4", "w3a4"):
        unsupported = {
          "runtime_kernel": None,
          "lora_layout": None,
          "fused_mlp": False,
          "layerwise_offload": False,
          "offload_quantized_layers_to_cpu": False,
          "defer_move_to_execution_device": False,
          "few_shot_auto_compile": False,
          "svd_refine_iters": 0,
          "streaming": True,
          "activation_buffer_flush_sample_count": 1,
          "activation_buffer_flush_cpu_bytes": None,
        }
        if precision == "fp8":
          # SVDQ-FP8 supports the structural fused-MLP passes; other A8 formats stay rejected.
          unsupported.pop("fused_mlp")
        for key, default in unsupported.items():
          if precision in ("fp8", "w1a4") and key == "few_shot_auto_compile":
            # Few-shot runtime path: defer compile until the controller materializes the layers.
            continue
          if self.svdq_kwargs[key] != default:
            raise ValueError(f"svdq_kwargs[{key!r}]={self.svdq_kwargs[key]!r} is not supported "
                             f"for SVDQ-{precision.upper()}; leave it at its default value.")
      runtime_kernel = self.svdq_kwargs["runtime_kernel"] or ""
      is_flashinfer = runtime_kernel.startswith("flashinfer")
      if runtime_kernel == "cute" and _get_svdq_precision(self.quant_type) == "int4":
        raise ValueError("svdq_kwargs['runtime_kernel'] = 'cute' is only supported for NVFP4.")
      if is_flashinfer:
        from ..kernels.flashinfer import CUTLASS_SM120_LORA_RANKS, CUTLASS_SM120_RUNTIME

        if _get_svdq_precision(self.quant_type) != "nvfp4":
          raise ValueError(f"svdq_kwargs['runtime_kernel'] = {runtime_kernel!r} is only supported "
                           "for NVFP4.")
        _, svdq_rank, _ = _parse_svdq_quant_type(self.quant_type)
        if svdq_rank == 0 or svdq_rank % _FLASHINFER_LORA_RANK_GRANULARITY != 0:
          raise ValueError(
            f"svdq_kwargs['runtime_kernel'] = {runtime_kernel!r} requires rank > 0 and a multiple "
            f"of {_FLASHINFER_LORA_RANK_GRANULARITY}; got rank={svdq_rank}.")
        if (runtime_kernel == CUTLASS_SM120_RUNTIME and svdq_rank not in CUTLASS_SM120_LORA_RANKS):
          raise ValueError(
            f"svdq_kwargs['runtime_kernel'] = {CUTLASS_SM120_RUNTIME!r} only supports ranks "
            f"{CUTLASS_SM120_LORA_RANKS}; got rank={svdq_rank}. Use "
            "'flashinfer+cute-dsl' for this rank.")
        if self.svdq_kwargs["fused_mlp"]:
          raise ValueError(
            f"svdq_kwargs['runtime_kernel'] = {runtime_kernel!r} is not supported with "
            "svdq_kwargs['fused_mlp'] = True; the fused MLP passes consume the native packs.")
        if self.svdq_kwargs["layerwise_offload"]:
          raise ValueError(
            f"svdq_kwargs['runtime_kernel'] = {runtime_kernel!r} is not supported with "
            "svdq_kwargs['layerwise_offload'] = True; the derived FlashInfer pack cannot follow "
            "the offload mirror.")
      if (self.svdq_kwargs["lora_layout"] == "row_major"
          and self.svdq_kwargs["runtime_kernel"] != "cute"):
        raise ValueError(
          "svdq_kwargs['lora_layout'] = 'row_major' requires "
          "svdq_kwargs['runtime_kernel'] = 'cute'; it selects the CuTe producer's row-major "
          "BF16 D.")
      # `row_major` is accepted with `fused_mlp`: the GELU passes run on either layout. Only the
      # SwiGLU pass needs the native activation producer, and it skips (with a warning) instead of
      # failing the whole quantization when the layout is row-major.
      if self.is_svdq_dq():
        if self.calibrate_fn is not None:
          raise ValueError("calibrate_fn is not supported for SVDQuant dynamic quantization.")
        if self.svdq_kwargs["calibration_spans_path"] is not None:
          raise ValueError("svdq_kwargs['calibration_spans_path'] is only supported for SVDQuant "
                           "PTQ (non-_dq) quant types; dynamic quantization needs no calibration "
                           "data.")
        if isinstance(raw_svdq_kwargs, dict) and "smooth_strategy" in raw_svdq_kwargs:
          requested_smooth_strategy = str(raw_svdq_kwargs["smooth_strategy"]).lower()
          if requested_smooth_strategy not in {"identity", "weight", "weight_inv", "few_shot"}:
            raise ValueError(
              "SVDQuant dynamic quantization currently only supports "
              "svdq_kwargs['smooth_strategy'] in {'identity', 'weight', 'weight_inv', 'few_shot'}.")
          self.svdq_kwargs["smooth_strategy"] = requested_smooth_strategy
        else:
          self.svdq_kwargs["smooth_strategy"] = "identity"
      else:
        if self.svdq_kwargs["smooth_strategy"] != "activation":
          raise ValueError(
            "SVDQuant PTQ currently only supports svdq_kwargs['smooth_strategy'] = 'activation'.")
        if not self._svdq_inference_load:
          spans_path = self.svdq_kwargs["calibration_spans_path"]
          if self.calibrate_fn is not None and spans_path is not None:
            raise ValueError("calibrate_fn and svdq_kwargs['calibration_spans_path'] are mutually "
                             "exclusive for SVDQuant PTQ; pick one calibration source.")
          if self.calibrate_fn is None and spans_path is None:
            raise ValueError("SVDQuant PTQ requires either calibrate_fn or "
                             "svdq_kwargs['calibration_spans_path']; build a sidecar with "
                             "build_svdq_calibration_spans and pass its directory.")
          if spans_path is not None:
            from .svdquant.calibration_spans import validate_svdq_calibration_spans_dir

            validate_svdq_calibration_spans_dir(spans_path)
          if (self.serialize_to is None and spans_path is None
              and _get_svdq_precision(self.quant_type) not in ("fp8", "w1a4", "w2a4", "w3a4")):
            raise ValueError("serialize_to must be set for SVDQuant PTQ workflow.")
      if self.serialize_to is not None:
        normalized_filename = f"{self.quant_type}.safetensors"
        if self.serialize_to.endswith(".safetensors"):
          if os.path.basename(self.serialize_to) != normalized_filename:
            raise ValueError("serialize_to must be a directory path for SVDQuant, or an already "
                             f"normalized file path ending with {normalized_filename!r}.")
          serialize_dir = os.path.dirname(self.serialize_to)
          if not serialize_dir:
            raise ValueError("serialize_to must include a parent directory.")
          os.makedirs(serialize_dir, exist_ok=True)
        else:
          os.makedirs(self.serialize_to, exist_ok=True)
          if not os.path.isdir(self.serialize_to):
            raise ValueError(f"serialize_to should be a directory path, got {self.serialize_to}.")
          self.serialize_to = os.path.join(self.serialize_to, normalized_filename)
    elif self.svdq_kwargs is not None:
      raise ValueError("svdq_kwargs is only valid when quant_type starts with 'svdq'.")

    self._svdq_inference_load = False

  def as_dict(self) -> Dict[str, Any]:
    """Return the configuration as a plain dictionary.

    :returns: A plain dictionary representation of this quantization config.
    """

    return dataclasses.asdict(self)

  def is_svdq(self) -> bool:
    """Return whether this config targets cache-dit's SVDQ workflow.

    :returns: `True` when `quant_type` selects an `svdq_*` workflow.
    """

    return isinstance(self.quant_type, str) and self.quant_type.startswith("svdq")

  def is_mxfp4(self) -> bool:
    """Return whether this config targets cache-dit's native MXFP4 backend.

    :returns: `True` when `quant_type` selects the `mxfp4_weight_only` workflow.
    """

    return isinstance(self.quant_type, str) and self.quant_type.startswith("mxfp4")

  def is_fp6(self) -> bool:
    """Return whether this config targets cache-dit's native FP6 backend.

    :returns: `True` for `fp6_weight_only` or `fp6_w6a6`.
    """

    return self.quant_type in ("fp6_weight_only", "fp6_w6a6")

  def is_fp6_weight_only(self) -> bool:
    """Return whether this config selects native FP6 weight-only quantization.

    :returns: `True` for `fp6_weight_only`.
    """

    return self.quant_type == "fp6_weight_only"

  def is_fp6_w6a6(self) -> bool:
    """Return whether this config selects native block-scaled FP6 W6A6 quantization.

    :returns: `True` for `fp6_w6a6`.
    """

    return self.quant_type == "fp6_w6a6"

  def is_svdq_dq(self) -> bool:
    """Return whether this config targets SVDQ dynamic quantization.

    :returns: `True` when `quant_type` selects an `svdq_*_dq` workflow.
    """

    if not self.is_svdq():
      return False
    _, _, is_dynamic = _parse_svdq_quant_type(self.quant_type)
    return is_dynamic

  def is_svdq_ptq(self) -> bool:
    """Return whether this config targets SVDQ PTQ.

    :returns: `True` when `quant_type` selects an SVDQ PTQ workflow.
    """

    return self.is_svdq() and not self.is_svdq_dq()

  def is_svdq_dq_few_shot(self) -> bool:
    """Return whether this config targets SVDQ DQ with deferred few-shot quantization.

    :returns: `True` when the config uses SVDQ DQ and the `few_shot` smooth strategy.
    """

    return self.is_svdq_dq() and self.get_svdq_kwargs().get("smooth_strategy") == "few_shot"

  def get_svdq_rank(self) -> int:
    """Extract the low-rank value encoded in an SVDQ quant type.

    :returns: The low-rank value encoded in `quant_type`.
    """

    _, rank, _ = _parse_svdq_quant_type(self.quant_type)
    return rank

  def get_svdq_precision(self) -> str:
    """Extract the precision encoded in an SVDQ quant type.

    :returns: The packed weight precision encoded in `quant_type`.
    """

    return _get_svdq_precision(self.quant_type)

  def get_svdq_kwargs(self) -> Dict[str, Any]:
    """Return validated SVDQ-specific kwargs or an empty dict for non-SVDQ configs.

    :returns: The validated SVDQ kwargs for this config, or `{}` for non-SVDQ modes.
    """

    if not self.is_svdq():
      return {}
    return dict(self.svdq_kwargs or _SVDQ_KWARGS_DEFAULTS)

  def get_fp4_kwargs(self) -> Dict[str, Any]:
    """Return validated native NVFP4 kwargs or an empty dict for other configs.

    :returns: The validated native NVFP4 kwargs, or `{}` when unset.
    """

    if self.backend != QuantizeBackend.CACHE_DIT or self.fp4_kwargs is None:
      return {}
    return dict(self.fp4_kwargs)

  def get_auto_precision(self) -> Dict[str, Any]:
    """Return the validated auto mixed-precision options, or an empty dict when unset.

    :returns: Validated auto precision kwargs (including ``calibration_fn``), or `{}`.
    """

    return dict(self.auto_precision or {})

  def update(self, **kwargs) -> "QuantizeConfig":
    """Update non-`None` fields in place and re-run configuration validation.

    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    :returns: `self` after applying the updates.
    """

    for key, value in kwargs.items():
      if hasattr(self, key) and not key.startswith("_") and value is not None:
        setattr(self, key, value)
    self.__post_init__()
    return self

  def strify(self) -> str:
    """Build a compact human-readable summary of the quantization selection.

    :returns: A compact summary string suitable for logs and artifact names.
    """

    def _stringify_quant_type(quant_type: str,
                              backend=None,
                              fp8_fused_mlp: bool | None = None,
                              fp4_fused_mlp: bool | None = None) -> str:
      quant_type = quant_type.lower()
      resolved_backend = self.backend if backend is None else backend
      fused_mlp = self.fp8_fused_mlp if fp8_fused_mlp is None else fp8_fused_mlp
      fused_fp4 = self.fp4_fused_mlp if fp4_fused_mlp is None else fp4_fused_mlp
      if not isinstance(resolved_backend, QuantizeBackend):
        resolved_backend = QuantizeBackend.from_str(resolved_backend)
      if quant_type.startswith("svdq"):
        svdq_kwargs = self.get_svdq_kwargs()
        if quant_type.endswith("_dq"):
          smooth_strategy = svdq_kwargs.get("smooth_strategy", "identity")
          if smooth_strategy != "identity":
            quant_type = f"{quant_type}_{smooth_strategy}"
            if smooth_strategy == "few_shot":
              relax_strategy = svdq_kwargs.get("few_shot_relax_strategy", "auto")
              quant_type = f"{quant_type}_{relax_strategy}"
        if svdq_kwargs.get("fused_mlp", False):
          quant_type = f"{quant_type}_fused_mlp"
      elif (quant_type in _CACHE_DIT_ONLINE_TYPES
            and resolved_backend == QuantizeBackend.CACHE_DIT):
        quant_type = f"{quant_type}_cache_dit"
        if fused_mlp and quant_type.startswith("float8_"):
          quant_type = f"{quant_type}_fused_mlp"
        if fused_fp4 and quant_type.startswith("nvfp4"):
          quant_type = f"{quant_type}_fused_mlp"
      return quant_type

    if self.components_to_quantize is None or isinstance(self.components_to_quantize, list):
      return _stringify_quant_type(self.quant_type)
    else:
      quant_str = ""
      if isinstance(self.components_to_quantize, dict):
        for component, d in self.components_to_quantize.items():
          quant_str += (
            f"<{component}:"
            f"{_stringify_quant_type(d.get('quant_type', self.quant_type), d.get('backend', self.backend), d.get('fp8_fused_mlp', self.fp8_fused_mlp), d.get('fp4_fused_mlp', self.fp4_fused_mlp))}>"
          )
      return quant_str

  def component_quant_types(self) -> Dict[str, str]:
    """Resolve the effective quantization type for each target component.

    :returns: A mapping from component names to their effective quantization type.
    """

    if self.components_to_quantize is None:
      return {"transformer": self.quant_type}
    elif isinstance(self.components_to_quantize, list):
      return {component: self.quant_type for component in self.components_to_quantize}
    elif isinstance(self.components_to_quantize, dict):
      return {
        component: d.get("quant_type", self.quant_type)
        for component, d in self.components_to_quantize.items()
      }
    else:
      raise ValueError("components_to_quantize should be either a list or a dict.")

  @classmethod
  def expand_configs(cls, config: "QuantizeConfig") -> List["QuantizeConfig"]:
    """Expand a multi-component config into one config per target component.

    Mutable fields (``exclude_layers``, ``repeated_blocks``, ``precision_plan``, ``svdq_kwargs``,
    ``fp4_kwargs``, ``auto_precision``, ``observer``) are copied per expanded config, so sibling
    components, the source config and caller-provided override containers never share mutable
    state. Callables (``filter_fn``, ``calibrate_fn``, ``auto_precision["calibration_fn"]``) keep
    their original reference.

    Per-component override mappings accept only the keys read by this method
    (``_COMPONENT_OVERRIDE_KEYS``): unknown keys raise ``ValueError`` and non-mapping overrides
    raise ``TypeError``, validated for every component before any expanded config is built.

    :param config: Source config that may target multiple components.
    :returns: One derived config per component-specific quantization target.
    """

    def clone(value: Any) -> Any:
      if callable(value):
        return value
      if isinstance(value, dict):
        return {key: clone(item) for key, item in value.items()}
      if isinstance(value, list):
        return [clone(item) for item in value]
      return copy.deepcopy(value)

    def clone_fields() -> Dict[str, Any]:
      return {
        field.name: clone(getattr(config, field.name))
        for field in dataclasses.fields(config)
      }

    # Transfer components_to_quantize to mutiple simple configs, each
    # with only 1 component to quantize, and the same quantization type.
    if config.components_to_quantize is None:
      return [config]

    if isinstance(config.components_to_quantize, list):
      expanded = []
      for component in config.components_to_quantize:
        fields = clone_fields()
        fields["components_to_quantize"] = [component]
        expanded.append(dataclasses.replace(config, **fields))
      return expanded

    if isinstance(config.components_to_quantize, dict):
      for component, cfg in config.components_to_quantize.items():
        if not isinstance(cfg, Mapping):
          raise TypeError(f"components_to_quantize[{component!r}] must be a mapping of "
                          f"per-component overrides, got {type(cfg).__name__}.")
        unknown = sorted((key for key in cfg if key not in _COMPONENT_OVERRIDE_KEYS), key=repr)
        if unknown:
          raise ValueError(f"Unknown override key(s) {unknown} in "
                           f"components_to_quantize[{component!r}]; allowed keys are "
                           f"{sorted(_COMPONENT_OVERRIDE_KEYS)}.")
      expanded = []
      for component, cfg in config.components_to_quantize.items():
        component_quant_type = cfg.get("quant_type", config.quant_type)
        component_backend = cfg.get("backend", config.backend)
        normalized_backend = (component_backend.value
                              if hasattr(component_backend, "value") else str(component_backend))
        component_fp4_kwargs = cfg.get(
          "fp4_kwargs",
          config.fp4_kwargs if component_quant_type in ("nvfp4", "nvfp4_weight_only")
          and str(normalized_backend).upper() == "CACHE_DIT" else None,
        )
        overrides = {
          "backend": component_backend,
          "components_to_quantize": [component],
          "quant_type": component_quant_type,
          "exclude_layers": cfg.get("exclude_layers", config.exclude_layers),
          "regional_quantize": cfg.get("regional_quantize", config.regional_quantize),
          "repeated_blocks": cfg.get("repeated_blocks", config.repeated_blocks),
          "filter_fn": cfg.get("filter_fn", config.filter_fn),
          "per_tensor_fallback": cfg.get("per_tensor_fallback", config.per_tensor_fallback),
          "precision_plan": cfg.get("precision_plan", config.precision_plan),
          "calibrate_fn": cfg.get("calibrate_fn", config.calibrate_fn),
          "serialize_to": cfg.get("serialize_to", config.serialize_to),
          "svdq_kwargs": cfg.get("svdq_kwargs", config.svdq_kwargs),
          "fp8_fused_mlp": cfg.get("fp8_fused_mlp", config.fp8_fused_mlp),
          "fp4_fused_mlp": cfg.get("fp4_fused_mlp", config.fp4_fused_mlp),
          "mxfp4_block_size": cfg.get("mxfp4_block_size", config.mxfp4_block_size),
          "mxfp4_quantize_device": cfg.get("mxfp4_quantize_device", config.mxfp4_quantize_device),
          "verbose": cfg.get("verbose", config.verbose),
          "observer": cfg.get("observer", config.observer),
          "fp4_kwargs": component_fp4_kwargs,
          "auto_precision": cfg.get("auto_precision", config.auto_precision),
        }
        fields = clone_fields()
        fields.update({key: clone(value) for key, value in overrides.items()})
        expanded.append(dataclasses.replace(config, **fields))
      return expanded

    raise ValueError("components_to_quantize should be either a list or a dict.")

  @classmethod
  def from_kwargs(cls, **kwargs) -> "QuantizeConfig":
    """Build a config from legacy keyword arguments by dropping unknown keys.

    :param kwargs: Additional keyword arguments forwarded to the underlying implementation.
    :returns: A validated `QuantizeConfig` built from the supported keyword subset.
    """

    valid_kwargs = {}
    for key, value in kwargs.items():
      if key in cls.__dataclass_fields__ and not key.startswith("_"):
        valid_kwargs[key] = value
    return cls(**valid_kwargs)
