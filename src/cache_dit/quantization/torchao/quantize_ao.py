import torch
import copy
import logging
import dataclasses
from functools import partial
from typing import Optional, List
from torchao.core.config import AOBaseConfig
from ..config import QuantizeConfig
from ..observers import QuantizeObserver
from ...utils import maybe_empty_cache
from ...platforms import current_platform
from ...envs import ENV
from ...logger import init_logger

logger = init_logger(__name__)

_ALLOWED_QUANTIZE_TYPES = [
  "float8_per_row",
  "float8_per_tensor",
  "float8_per_block",
  "float8_weight_only",
  "nvfp4",
  "nvfp4_weight_only",
  "int8_per_row",
  "int8_per_tensor",
  "int8_weight_only",
  "int4_weight_only",
]

# Quantization types whose TorchAO inference tensor subclasses cannot be sharded by DTensor
# and must be quantized as contiguous per-rank shards under tensor parallelism.
_LOCAL_SHARD_QUANT_TYPES = frozenset({
  "float8_per_row",
  "nvfp4",
  "nvfp4_weight_only",
})

# NVFP4 has no per-tensor fallback to rescue modules without recorded TP style flags, so it
# keeps auto-localizing unconditionally; float8_per_row relies on that fallback instead.
_NVFP4_TYPES = frozenset({
  "nvfp4",
  "nvfp4_weight_only",
})

_PREFERRED_PRECISION_PLAN_ORDER = [
  "float8_per_tensor",  # prefer per_tensor for better compatibility (included fallback layers)
  "float8_per_row",
  "float8_per_block",
  "float8_weight_only",
  "nvfp4",
  "nvfp4_weight_only",
  "int8_per_tensor",
  "int8_per_row",
  "int8_weight_only",
  "int4_weight_only",
]


def _patch_torchao_zero_row_scale() -> None:
  """Clamp torchao float8 scales to avoid NaN on all-zero rows.

  torchao's ``_choose_scale_float8`` yields scale=0 for all-zero rows/columns
  (e.g. padded tokens or zero-initialized modulation weights). The inference
  matmul then computes ``0 / 0 = NaN`` (emulated) or ``1 / 0 = inf``
  (``torch._scaled_mm``). Clamping zero scales to 1 keeps zero rows exactly zero
  without affecting other rows.
  """
  import importlib

  import torchao.quantization.quant_primitives as qp

  if getattr(qp, "_cache_dit_zero_scale_patched", False):
    return

  # torchao's ``quantize_`` package is lazily bound, so import the inference
  # workflow module (which imported ``_choose_scale_float8`` by name) directly.
  wf = importlib.import_module("torchao.quantization.quantize_.workflows.float8.float8_tensor")

  orig_choose_scale_float8 = qp._choose_scale_float8

  def safe_choose_scale_float8(*args, **kwargs):
    scale = orig_choose_scale_float8(*args, **kwargs)
    return torch.where(scale == 0, torch.ones_like(scale), scale)

  qp._choose_scale_float8 = safe_choose_scale_float8
  wf._choose_scale_float8 = safe_choose_scale_float8
  qp._cache_dit_zero_scale_patched = True


def _has_legacy_dtensor_linear(module: torch.nn.Module) -> bool:
  from torch.distributed.tensor import DTensor

  return any(
    isinstance(submodule, torch.nn.Linear)
    and isinstance(getattr(submodule, "weight", None), DTensor) for submodule in module.modules())


def _localize_dtensor_linears(module: torch.nn.Module):
  """Replace DTensor bf16 weights with their local shards before quantization."""
  from ..shard import resolve_local_weight, resolve_style_flags

  style_flags = getattr(module, "_tp_layer_style_flags", {})
  localized = []
  for name, submodule in module.named_modules():
    if not isinstance(submodule, torch.nn.Linear):
      continue
    resolved = resolve_local_weight(submodule)
    if resolved is None:
      continue
    local_weight, local_bias, spec = resolved
    spec.input_replicate, spec.output_replicate = resolve_style_flags(style_flags, name)
    submodule.weight = torch.nn.Parameter(local_weight, requires_grad=False)
    if local_bias is not None:
      submodule.bias = torch.nn.Parameter(local_bias, requires_grad=False)
    submodule.in_features = local_weight.shape[1]
    submodule.out_features = local_weight.shape[0]
    localized.append((name, submodule, spec))
  return localized


def _finalize_local_shards(localized) -> None:
  """Run every localized layer as a local shard with explicit TP collectives."""
  from ..shard import install_sharded_linear, is_torchao_quantized_weight

  for name, submodule, spec in localized:
    if not is_torchao_quantized_weight(submodule.weight):
      logger.debug("Layer %s is not quantized; running its bf16 TP shard.", name)
    submodule.in_features = spec.full_in_features
    submodule.out_features = spec.full_out_features
    install_sharded_linear(submodule, spec)


def _check_tp_sp_per_tensor_guard(
  module: torch.nn.Module,
  quantize_config: QuantizeConfig,
) -> None:
  from ...distributed.config import module_tp_flags, tp_linear_class

  tp_linear_cls = tp_linear_class()
  # `precision_plan` patterns may name the wrapper, a pre-fusion source layer, or the wrapped
  # local `nn.Linear`, so all three spellings have to reach the TP-SP compatibility check.
  inner_names = {id(submod): name for name, submod in module.named_modules()}
  sp_layers = ([
    (name, inner_names.get(id(submod.linear), f"{name}.linear"), *submod._source_layer_names)
    for name, submod in module.named_modules() if isinstance(submod, tp_linear_cls) and (
      submod.layout.input_layout == "shard_seq" or submod.layout.output_layout == "shard_seq")
  ] if tp_linear_cls is not None else [])
  if not sp_layers and not module_tp_flags(module)[2]:
    return
  from ...distributed.config import validate_tp_compatibility

  validate_tp_compatibility(tp_sequence_parallel=True, quant_type=quantize_config.quant_type)
  for pattern, qtype in (quantize_config.precision_plan or {}).items():
    if any(pattern in alias for aliases in sp_layers for alias in aliases):
      validate_tp_compatibility(tp_sequence_parallel=True, quant_type=qtype)


_TP_COLWISE_MODES = frozenset({"col", "colwise", "embedding_colwise"})
_TP_ROWWISE_MODES = frozenset({"row", "rowwise"})


def _all_rank_local_weight_shapes(
    full_out: int,
    full_in: int,
    tp_size: int,
    mode: str,
    packed_blocks: tuple[int, ...] = (1, ),
) -> tuple[tuple[int, int], ...]:
  """Compute every TP rank's local ``(out_features, in_features)`` from global geometry.

  :param full_out: Full output width before TP sharding.
  :param full_in: Full input width before TP sharding.
  :param tp_size: Tensor-parallel world size.
  :param mode: Shard mode in legacy (``col``/``row``/``replicate``) or native
    (``colwise``/``rowwise``/``replicate``/``embedding_colwise``) vocabulary.
  :param packed_blocks: Optional packed QKV block multiplicities along the sharded dim.
  :returns: Tuple of per-rank local ``(out, in)`` shapes in rank order.
  """
  from ...distributed.tensor_parallel.layers import local_chunk_bounds

  if tp_size <= 1:
    return ((full_out, full_in), )
  if mode == "replicate":
    return tuple((full_out, full_in) for _ in range(tp_size))
  if mode in _TP_COLWISE_MODES:
    sharded_size, fixed_other = full_out, full_in
    sharded_dim = 0
  elif mode in _TP_ROWWISE_MODES:
    sharded_size, fixed_other = full_in, full_out
    sharded_dim = 1
  else:
    raise ValueError(f"Unsupported TP shard mode for local weight shapes: {mode!r}.")

  blocks = tuple(packed_blocks) if packed_blocks else (1, )
  total_blocks = sum(blocks)
  if total_blocks > 0 and sharded_size % total_blocks == 0:
    unit = sharded_size // total_blocks
    widths = [
      sum(local_chunk_bounds(block * unit, tp_size, r)[1] for block in blocks)
      for r in range(tp_size)
    ]
  else:
    widths = [local_chunk_bounds(sharded_size, tp_size, r)[1] for r in range(tp_size)]

  if sharded_dim == 0:
    return tuple((width, fixed_other) for width in widths)
  return tuple((fixed_other, width) for width in widths)


def quantize_ao(
  module: torch.nn.Module,
  quantize_config: QuantizeConfig,
  **kwargs,
) -> torch.nn.Module:
  # Check if already quantized by checking the _is_quantized attribute.
  # This is to avoid redundant quantization which may cause performance
  # regression and other issues. If you want to quantize an already quantized.
  _check_tp_sp_per_tensor_guard(module, quantize_config)
  _patch_torchao_zero_row_scale()
  if not _check_if_module_can_quantized(module):
    return module

  # Per-layer accuracy observers (diagnostics). Completely skipped unless the
  # caller opted in via QuantizeConfig(observer=QuantizationObserverConfig(
  # enabled=True, ...)): no module walk, no bf16 snapshot, no hooks.
  observer = QuantizeObserver(getattr(quantize_config, "observer", None))
  observer_refs = observer.capture_references(module)

  localized_shards = []
  if not getattr(module, "_cache_dit_requantize_shards", False):
    quant_types = {quantize_config.quant_type.lower()}
    quant_types.update(t.lower() for t in (quantize_config.precision_plan or {}).values())
    local_shard_types = quant_types & _LOCAL_SHARD_QUANT_TYPES
    if local_shard_types and _has_legacy_dtensor_linear(module) and (
      (local_shard_types & _NVFP4_TYPES) or getattr(module, "_tp_layer_style_flags", None)):
      module._cache_dit_requantize_shards = True
  if getattr(module, "_cache_dit_requantize_shards", False):
    localized_shards = _localize_dtensor_linears(module)

  quant_ctx = QuantizeAOContext.from_config(quantize_config, module, **kwargs)
  for _, submodule, spec in localized_shards:
    quant_ctx.tp_local_weight_shapes[id(submodule)] = _all_rank_local_weight_shapes(
      spec.full_out_features,
      spec.full_in_features,
      spec.tp_size,
      spec.mode,
    )
  if getattr(module, "_cache_dit_requantize_shards", False):
    module._cache_dit_requantize_shards = False
  # Regional quantization for transformer modules in Diffusers, users can
  # set regional_quantize to False to disable this behavior and quantize
  # the whole module directly. For models outside of diffusers, users can specify
  # the repeated blocks by setting repeated_blocks to a list of block names.
  basic_ao_config = _get_torchao_config(quant_ctx.quant_type, **quant_ctx.kwargs)
  basic_filter_fn = partial(_basic_filter_fn, quant_ctx=quant_ctx, override_quant_type=None)
  # TorchAO's legacy NVFP4 weight packer is a CPU pointwise path. Moving each
  # regional block to the accelerator first keeps the one-time pack on GPU.
  quantize_device = None
  if quant_ctx.quant_type in ("nvfp4", "nvfp4_weight_only") and torch.cuda.is_available():
    quantize_device = torch.device("cuda", torch.cuda.current_device())

  # Reference: https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/modeling_utils.py#L1475
  if quant_ctx.regional_quantize:
    assert (quant_ctx.repeated_blocks
            is not None), "repeated_blocks must be specified when regional_quantize is True."
    regions = [
      submod for submod in module.modules()
      if submod.__class__.__name__ in quant_ctx.repeated_blocks
    ]
    if not regions:
      raise ValueError(f"Regional quantization failed because {quant_ctx.repeated_blocks} "
                       "classes are not found in the module.")
  else:
    # precision_plan also applies when regional quantization is off by matching layer names
    # across the whole module; unmatched layers still fall back to the base quant_type pass.
    regions = [module]

  if quant_ctx.precision_plan is not None:
    logger.debug(f"Precision plan is enabled with the following plan: {quant_ctx.precision_plan}")
    # If precision_plan is specified, we will quantize the layers according to the precision_plan.
    for quant_type in _PREFERRED_PRECISION_PLAN_ORDER:
      layer_names = quant_ctx.reverse_precision_plan.get(quant_type, [])
      if not layer_names:  # no layers for this quant_type, skip directly.
        continue
      # Update layers allowed to quantize for better summary and analysis.
      quant_ctx.layers_allowed_to_quantize = layer_names
      submod_ao_config = _get_torchao_config(quant_type, **quant_ctx.kwargs)
      submod_filter_fn = partial(
        _basic_filter_fn,
        quant_ctx=quant_ctx,
        override_quant_type=quant_type,
      )
      for submod in regions:
        _quantize_module(submod, submod_ao_config, submod_filter_fn, device=quantize_device)
      quant_ctx.first_quantize_pass_applied = True

    # The default pass for layers that are not specified in the precision_plan, we will quantize
    # them with the basic config. DON'T forget to reset the layers_allowed_to_quantize to None
    # for the default pass.
    quant_ctx.precision_plan_pass_applied = True  # IMPORTANT!
    quant_ctx.layers_allowed_to_quantize = None
    for submod in regions:
      _quantize_module(submod, basic_ao_config, basic_filter_fn, device=quantize_device)
  else:
    for submod in regions:
      _quantize_module(submod, basic_ao_config, basic_filter_fn, device=quantize_device)
    if quant_ctx.regional_quantize:
      quant_ctx.first_quantize_pass_applied = True
      if quant_ctx.required_fallback():
        fallback_ao_config = _get_torchao_config("float8_per_tensor", **quant_ctx.kwargs)
        fallback_filter_fn = partial(_fallback_filter_fn, quant_ctx=quant_ctx)
        for submod in regions:
          _quantize_module(submod, fallback_ao_config, fallback_filter_fn, device=quantize_device)

  if localized_shards:
    _finalize_local_shards(localized_shards)
  quant_ctx.tp_local_weight_shapes.clear()

  maybe_empty_cache()
  quant_ctx.summary()
  if observer_refs:
    observer.attach(module, observer_refs)

  module._is_quantized = True
  module._quantize_config = quantize_config
  module._quantize_type = quant_ctx.quant_type
  module._exclude_layers = quant_ctx.exclude_layers

  return module


def _quantize_module(
  m: torch.nn.Module,
  ao_config: AOBaseConfig,
  filter_fn: callable,
  **kwargs,
):
  from torchao.quantization import quantize_

  quantize_(
    m,
    ao_config,
    filter_fn=filter_fn,
    device=kwargs.get("device", None),
  )


@dataclasses.dataclass
class QuantizeAOContext:
  module_ref: torch.nn.Module = None  # ref only
  # quantization config
  quant_type: str = "float8_per_row"
  regional_quantize: bool = True
  repeated_blocks: Optional[List[str]] = None
  exclude_layers: List[str] = dataclasses.field(default_factory=list)
  per_tensor_fallback: bool = True
  # e.g., {"block1": "float8_per_row", "block2": "float8_per_tensor"}
  precision_plan: Optional[dict] = None
  verbose: bool = False
  # stats for summary
  num_linear_layers: int = 0
  fallback_layers: List[str] = dataclasses.field(default_factory=list)
  rowwise_layers: List[str] = dataclasses.field(default_factory=list)
  # Extra kwargs for trival usage, e.g, weight_dtype and activation_dtype
  # for float8 quantization, etc.
  kwargs: dict = dataclasses.field(default_factory=dict)
  # A dict that record quantized info: precision -> quantized layers.
  quantized_map: dict = dataclasses.field(
    default_factory=lambda: {quant_type: 0
                             for quant_type in _ALLOWED_QUANTIZE_TYPES}, )
  # A dict that record skipped layers info: precision -> skipped layers.
  skipped_map: dict[str, list[str]] = dataclasses.field(
    default_factory=lambda: {k: []
                             for k in _ALLOWED_QUANTIZE_TYPES})
  # Reverse precision plan to make it easier to use, the format is
  # {quant_type: [layer_name1, layer_name2, ...], ...}
  reverse_precision_plan: dict = dataclasses.field(default_factory=dict)
  # Layers allowed to be quantized during the current precision_plan pass.
  layers_allowed_to_quantize: List[str] = dataclasses.field(default_factory=list)
  # whether the precision plan is applied, used for better summary and analysis.
  precision_plan_pass_applied: bool = False
  # Count linear layers once across multi-pass precision_plan quantization.
  first_quantize_pass_applied: bool = False
  # Maps id(tp_layer.linear) -> (parent_logical_name, *source_layer_names) for zero-DTensor TP.
  tp_linear_names: dict[int, tuple[str, ...]] = dataclasses.field(default_factory=dict)
  # Maps id(local_linear) -> every TP rank's local (out, in) shape for rank-uniform skip checks.
  tp_local_weight_shapes: dict[int, tuple[tuple[int, int],
                                          ...]] = dataclasses.field(default_factory=dict)
  # Module ids under PEFT LoRA wrapper adapter-factor containers (never quantized).
  lora_factor_ids: set[int] = dataclasses.field(default_factory=set)

  def __post_init__(self):
    self.quant_type = self.quant_type.lower()
    assert self.quant_type in _ALLOWED_QUANTIZE_TYPES, (
      f"quant_type {self.quant_type} is not supported, allowed quantization "
      f"types: {_ALLOWED_QUANTIZE_TYPES}.")
    if self.is_float8():
      assert current_platform.get_device_capability() >= (
        8,
        9,
      ), "FP8 requires Ada or newer GPUs (>=sm89), but got " + str(
        current_platform.get_device_capability())
    if self.is_nvfp4():
      assert current_platform.get_device_capability() >= (
        10,
        0,
      ), "NVFP4 requires Blackwell or newer GPUs (>=sm100), but got " + str(
        current_platform.get_device_capability())

  @property
  def quantized_region(self) -> str:
    # NOTE: This field is used for logging purpose only.
    if self.regional_quantize and self.repeated_blocks is not None:
      # chunk repeated blocks for better logging format (max 2)
      chunk_repeated_blocks = self.repeated_blocks[:2]
      if len(self.repeated_blocks) > 2:
        # show: [block_0, block_1, ...]
        chunk_repeated_blocks.append("...")
      return str(chunk_repeated_blocks)
    return self.module_ref.__class__.__name__ if self.module_ref else "Module"

  @staticmethod
  def from_config(
    quantize_config: QuantizeConfig,
    module: torch.nn.Module,
    **kwargs,
  ) -> "QuantizeAOContext":
    return QuantizeAOContext(
      module_ref=module,  # ref
      quant_type=quantize_config.quant_type,
      regional_quantize=quantize_config.regional_quantize,
      repeated_blocks=quantize_config.repeated_blocks,
      exclude_layers=quantize_config.exclude_layers,
      per_tensor_fallback=quantize_config.per_tensor_fallback,
      precision_plan=quantize_config.precision_plan,
      verbose=quantize_config.verbose,
      kwargs=copy.deepcopy(kwargs),
    ).normalize(**kwargs)

  def summary(self):
    # Basic summary info.
    all_quant = sum(self.quantized_map.values())
    all_skip = sum(len(v) for v in self.skipped_map.values())
    all_linear = self.num_linear_layers
    summary_strs = []
    mk = max(len(k) for k in self.quantized_map.keys())
    mc = max(len(str(v)) for v in self.quantized_map.values()) + 3
    quantized_map = {k: v for k, v in self.quantized_map.items() if v > 0}
    summary_strs.append(f"Quantized        Region: {self.quantized_region}")
    for q_type, c in quantized_map.items():
      sk = len(self.skipped_map.get(q_type, []))
      summary_strs.append(f"Quantized Linear Layers: {c:<{mc}} {q_type:<{mk}} {sk} (skipped)")
    summary_strs.append(f"Quantized Linear Layers: {all_quant:<{mc}} (total)")
    summary_strs.append(f"Skipped   Linear Layers: {all_skip:<{mc}} (total)")
    summary_strs.append(f"Linear           Layers: {all_linear:<{mc}} (total)")
    summary_strs.append(f"Skipped        Patterns: {self.exclude_layers}")

    if not self.verbose or not logger.isEnabledFor(logging.DEBUG):
      summary_strs.pop()  # remove skipped patterns in non-verbose mode
    ml = max(max(len(s) for s in summary_strs), 0) + 2
    logger.info("-" * ml)
    # extend strs with spaces for better formatting, the last char is '|'
    summary_strs = [s.ljust(ml) + "|" for s in summary_strs]
    summary_str = "\n".join(summary_strs)
    logger.info(summary_str)
    logger.info("-" * ml)

    # Detailed summary for skipped reasons, only log when verbose is True.
    skipped_reasons = []
    for quant_type, reasons in self.skipped_map.items():
      for reason in reasons:
        skipped_reasons.append(f"{quant_type}, {reason}")

    if self.verbose and skipped_reasons:
      skipped_reasons_counter = {}
      for reason in skipped_reasons:
        skipped_reasons_counter[reason] = skipped_reasons_counter.get(reason, 0) + 1

      max_name_len = 0
      max_pattern_len = 0
      for reason, count in skipped_reasons_counter.items():
        name, pattern = reason.split("->")
        max_name_len = max(max_name_len, len(name.strip()))
        max_pattern_len = max(max_pattern_len, len(pattern.strip()))

      skipped_reasons_strs = []
      for reason, count in skipped_reasons_counter.items():
        name, pattern = reason.split("->")
        name_str = name.strip().ljust(max_name_len)
        pattern_str = pattern.strip().ljust(max_pattern_len)
        skipped_reasons_strs.append(f"{name_str}: {pattern_str}: {count:<4} layers")

      # update max_reason_len for the count info
      max_reason_len = max(max(len(s) for s in skipped_reasons_strs), 0) + 2
      logger.info("-" * max_reason_len)
      # extend strs with spaces for better formatting, the last char is '|'
      skipped_reasons_strs = [s.ljust(max_reason_len) + "|" for s in skipped_reasons_strs]
      skipped_reasons_str = "\n".join(skipped_reasons_strs)
      logger.info(skipped_reasons_str)
      logger.info("-" * max_reason_len)

  def normalize(self, **kwargs) -> "QuantizeAOContext":
    # This function is used to normalize the quantization context, and it will be called
    # in the _normalize (staticmethod) function. We can do some normalization work here,
    # such as checking the quantization type and setting the quantization config for
    # different quantization types.
    if self.module_ref is not None:
      from ..shard import collect_lora_factor_module_ids
      from ...distributed.tensor_parallel.layers import TensorParallelLinear

      self.lora_factor_ids = collect_lora_factor_module_ids(self.module_ref)
      for parent_name, submod in self.module_ref.named_modules():
        if isinstance(submod, TensorParallelLinear):
          self.tp_linear_names[id(submod.linear)] = (parent_name, *submod._source_layer_names)
          self.tp_local_weight_shapes[id(submod.linear)] = _all_rank_local_weight_shapes(
            submod.out_features,
            submod.in_features,
            submod.runtime.tp_size,
            submod.shard_spec.mode,
            getattr(submod.shard_spec, "packed_blocks", (1, )),
          )
    if self.precision_plan:
      for layer_name, quant_type in self.precision_plan.items():
        quant_type = quant_type.lower()
        assert quant_type in _ALLOWED_QUANTIZE_TYPES, (
          f"quant_type {quant_type} in precision_plan is not supported, allowed "
          f"quantization types: {_ALLOWED_QUANTIZE_TYPES}.")
        if quant_type not in self.reverse_precision_plan:
          self.reverse_precision_plan[quant_type] = []
        self.reverse_precision_plan[quant_type].append(layer_name)
      # remove emplty quant_type in reverse_precision_plan
      self.reverse_precision_plan = {k: v for k, v in self.reverse_precision_plan.items() if v}
      for quant_type in self.reverse_precision_plan:
        self.reverse_precision_plan[quant_type] = list(set(self.reverse_precision_plan[quant_type]))

    self._prepare_extra_layers_info()

    self.repeated_blocks = getattr(
      self.module_ref,
      "_repeated_blocks",
      self.repeated_blocks if self.repeated_blocks else None,
    )
    if not self.repeated_blocks:
      # If the module doesn't have _repeated_blocks attribute and repeated_blocks
      # is not specified, we will set regional_quantize to False to avoid
      # potential issues. An empty list is treated the same: no class name can match it,
      # and regional quantization would fail after scanning the whole module.
      if self.regional_quantize:
        logger.warning(
          f"{self.module_ref.__class__.__name__} declares no repeated blocks, so regional "
          "quantization cannot scope the denoising stack. Falling back to whole-module "
          "quantization; check the component allow/deny lists if that is unintended." +
          (" precision_plan still applies across the whole module." if self.precision_plan else ""))
      self.regional_quantize = False

    if self.module_ref is not None and self.is_float8_per_row():
      # Per-row float8 needs bfloat16 weights. Checkpoints that keep a few projections in
      # float32 (`_keep_in_fp32_modules`, e.g. MiniMax-H3's `proj_in` / `proj_out` /
      # `time_embedder`) cannot be quantized there, so those layers have to be excluded rather
      # than crash the whole run: an excluded layer keeps its own dtype and dtype cast.
      for name, submod in self.module_ref.named_modules():
        if not isinstance(submod, torch.nn.Linear) or id(submod) in self.lora_factor_ids:
          continue
        if self.is_exclude_layer(name, submod):
          continue
        assert submod.weight.dtype == torch.bfloat16, (
          f"Per-row quantization is only supported for linear layers with "
          f"weight dtype of bfloat16, but found dtype {submod.weight.dtype} "
          f"in layer {name}. Add it to `exclude_layers` to keep it in its own dtype.")

    if self.required_fallback() and self.fallback_layers:
      if self.precision_plan is not None:
        self.reverse_precision_plan["float8_per_tensor"] = (
          self.reverse_precision_plan.get("float8_per_tensor", []) + self.fallback_layers)
        self.reverse_precision_plan["float8_per_tensor"] = list(
          set(self.reverse_precision_plan["float8_per_tensor"]))
        self.fallback_layers = []
        logger.info("precision_plan is specified, the fallback layers will be merged "
                    "into the float8_per_tensor plan.")

    return self

  def _prepare_extra_layers_info(self):
    from ..torchao_tp_fallback import (TP_ROWWISE_EXTRA_EXCLUDED_ATTR, TP_ROWWISE_FALLBACK_ATTR,
                                       build_tp_rowwise_guard_report)
    exclude_layers = copy.deepcopy(self.exclude_layers)
    fallback_layers = copy.deepcopy(self.fallback_layers)
    rowwise_layers = copy.deepcopy(self.rowwise_layers)
    guard_disabled = bool(ENV.CACHE_DIT_DISABLE_EXCLUDE_FOR_QUANTIZE_AFTER_TP)
    applied_rowwise = ()
    if (self.module_ref is not None
        and (self.is_float8_per_row() or self.precision_plan is not None)
        and not getattr(self.module_ref, "_cache_dit_requantize_shards", False)
        and _has_legacy_dtensor_linear(self.module_ref)):
      if not guard_disabled:
        rowwise_layers = getattr(self.module_ref, "_rowwise_layers", [])
        if rowwise_layers:
          applied_rowwise = rowwise_layers
          if self.per_tensor_fallback:
            fallback_layers = fallback_layers + rowwise_layers
            logger.debug(f"Add fallback layers: {rowwise_layers}.")
          else:
            exclude_layers = exclude_layers + rowwise_layers
            logger.debug(f"Add exclude layers: {rowwise_layers}.")
    report = build_tp_rowwise_guard_report(
      rowwise_layers=applied_rowwise,
      fallback_layers_before=self.fallback_layers,
      exclude_layers_before=self.exclude_layers,
      per_tensor_fallback=self.per_tensor_fallback,
      guard_disabled=guard_disabled,
    )
    self.rowwise_layers = copy.deepcopy(rowwise_layers)
    self.exclude_layers = copy.deepcopy(exclude_layers)
    self.fallback_layers = copy.deepcopy(fallback_layers)
    if self.module_ref is not None:
      for attr in (TP_ROWWISE_FALLBACK_ATTR, TP_ROWWISE_EXTRA_EXCLUDED_ATTR):
        if hasattr(self.module_ref, attr):
          delattr(self.module_ref, attr)
      if report.metadata_attr is not None:
        setattr(self.module_ref, report.metadata_attr, report.added_layers)
    if report.warning_message is not None:
      logger.warning(report.warning_message)

  def is_int8(self) -> bool:
    return "int8" in self.quant_type

  def is_int8_per_row(self) -> bool:
    return self.quant_type == "int8_per_row"

  def is_int8_per_tensor(self) -> bool:
    return self.quant_type == "int8_per_tensor"

  def is_int8_weight_only(self) -> bool:
    return self.quant_type == "int8_weight_only"

  def is_int4(self) -> bool:
    return "int4" in self.quant_type

  def is_weight_only(self) -> bool:
    return "weight_only" in self.quant_type

  def is_float8(self) -> bool:
    return "float8" in self.quant_type

  def is_float8_per_row(self) -> bool:
    return self.quant_type == "float8_per_row"

  def is_float8_per_tensor(self) -> bool:
    return self.quant_type == "float8_per_tensor"

  def is_float8_per_block(self) -> bool:
    return self.quant_type == "float8_per_block"

  def is_float8_weight_only(self) -> bool:
    return self.quant_type == "float8_weight_only"

  def is_nvfp4(self) -> bool:
    return self.quant_type in ("nvfp4", "nvfp4_weight_only")

  def is_nvfp4_weight_only(self) -> bool:
    return self.quant_type == "nvfp4_weight_only"

  def required_fallback(self) -> bool:
    # Only support float8 per-tensor fallback for rowwise layers if regional quantization is
    # enabled. int8/int4/weight-only do not use this fallback path.
    return (self.per_tensor_fallback and
            (self.is_float8_per_row() or self.is_float8_per_tensor() or self.is_float8_per_block())
            and (not self.is_weight_only() and not self.is_int8() and not self.is_int4())
            and self.regional_quantize and bool(self.fallback_layers))

  def _matches_names(
    self,
    name: str,
    module: torch.nn.Module | None,
    patterns: List[str],
  ) -> bool:
    names = self.resolve_candidate_names(module, name)
    return any(pattern in cand for pattern in patterns for cand in names)

  def is_fallback_layer(self, name: str, module: torch.nn.Module | None = None) -> bool:
    if not self.required_fallback():
      return False
    return self._matches_names(name, module, self.fallback_layers)

  def is_rowwise_layer(self, name: str, module: torch.nn.Module | None = None) -> bool:
    return self._matches_names(name, module, self.rowwise_layers)

  def resolve_candidate_names(
    self,
    module: torch.nn.Module | None,
    name: str,
  ) -> tuple[str, ...]:
    aliases = self.tp_linear_names.get(id(module)) if module is not None else None
    if aliases is None:
      return (name, )
    logical = name[:-7] if name.endswith(".linear") else name
    return (logical, *aliases)

  def is_exclude_layer(self, name: str, module: torch.nn.Module | None = None) -> bool:
    names = self.resolve_candidate_names(module, name)
    return any(exclude_name in cand for exclude_name in self.exclude_layers for cand in names)

  def is_quantized_layer(self, m: torch.nn.Module) -> bool:
    return getattr(m, "_is_inner_quantized", False)

  def get_exclude_name(self, name: str, module: torch.nn.Module | None = None) -> Optional[str]:
    if self.is_rowwise_layer(name, module):
      return "RowwiseParallel"
    names = self.resolve_candidate_names(module, name)
    for exclude_name in self.exclude_layers:
      if any(exclude_name in cand for cand in names):
        return exclude_name
    return None


def _check_if_module_can_quantized(module: torch.nn.Module) -> bool:
  from ...utils import check_quantized

  if check_quantized(module):
    module_cls_name = module.__class__.__name__
    logger.warning(f"Module {module_cls_name} is already quantized, skipping. ")
    return False

  # Apply FP8 DQ for module and skip any `embed` modules
  # by default to avoid non-trivial precision downgrade. Please
  # set `exclude_layers` as `[]` if you don't want this behavior.
  assert isinstance(module, torch.nn.Module)
  assert (current_platform.is_accelerator_available() and current_platform.device_type == "cuda"
          ), "Quantization functionality with torchao backend is only supported on CUDA devices."
  try:
    import torchao  # noqa: F401
  except ImportError:
    raise ImportError("Quantization functionality requires the 'quantization' extra dependencies. "
                      "Install with: pip install cache-dit[quantization]")

  return True


def _get_torchao_config(quant_type: str, **kwargs) -> AOBaseConfig:
  try:
    if quant_type == "float8_per_row":
      from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        PerRow,
      )
      from torchao.quantization.quantize_.common import KernelPreference

      quant_config = Float8DynamicActivationFloat8WeightConfig(
        weight_dtype=kwargs.get(
          "weight_dtype",
          torch.float8_e4m3fn,
        ),
        activation_dtype=kwargs.get(
          "activation_dtype",
          torch.float8_e4m3fn,
        ),
        granularity=(PerRow(), PerRow()),
        kernel_preference=KernelPreference.TORCH,
      )
    elif quant_type == "float8_per_tensor":
      from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        PerTensor,
      )

      quant_config = Float8DynamicActivationFloat8WeightConfig(
        weight_dtype=kwargs.get(
          "weight_dtype",
          torch.float8_e4m3fn,
        ),
        activation_dtype=kwargs.get(
          "activation_dtype",
          torch.float8_e4m3fn,
        ),
        granularity=((PerTensor(), PerTensor())),
      )

    elif quant_type == "float8_per_block":
      try:
        from torchao.quantization import (
          Float8DynamicActivationFloat8WeightConfig,
          PerBlock,
        )
      except ImportError:
        raise ImportError("Blockwise quantization is not supported in current version of torchao. "
                          "Please upgrade the torchao library to use this feature.")
      quant_config = Float8DynamicActivationFloat8WeightConfig(
        weight_dtype=kwargs.get(
          "weight_dtype",
          torch.float8_e4m3fn,
        ),
        activation_dtype=kwargs.get(
          "activation_dtype",
          torch.float8_e4m3fn,
        ),
        # Currently, torchao only supports blockwise FP8 quantization for linear
        # layers with weight tensors that are divisible by block size (128, 128).
        # We will check the block size of the weight tensor and skip quantization
        # if it's not supported. Only '_granularity_is_a_1_128_w_128_128' pattern
        # is supported now, we will add more patterns in the future once torchao
        # supports more blockwise FP8 quantization patterns.
        granularity=((PerBlock([1, 128]), PerBlock([128, 128]))),  # hardcode
      )

    elif quant_type == "float8_weight_only":
      from torchao.quantization import Float8WeightOnlyConfig

      quant_config = Float8WeightOnlyConfig(weight_dtype=kwargs.get(
        "weight_dtype",
        torch.float8_e4m3fn,
      ), )

    elif quant_type == "nvfp4":
      from torchao.prototype.mx_formats.inference_workflow import (
        NVFP4DynamicActivationNVFP4WeightConfig, )

      quant_config = NVFP4DynamicActivationNVFP4WeightConfig(
        use_triton_kernel=True,
        use_dynamic_per_tensor_scale=True,
      )

    elif quant_type == "nvfp4_weight_only":
      from torchao.prototype.mx_formats.inference_workflow import NVFP4WeightOnlyConfig

      quant_config = NVFP4WeightOnlyConfig(use_dynamic_per_tensor_scale=True)

    elif quant_type == "int8_per_row":
      from torchao.quantization import (
        Int8DynamicActivationInt8WeightConfig,
        PerRow,
      )

      # A single granularity applies to both activation and weight. torchao
      # 0.18 no longer accepts an (act, weight) tuple here.
      quant_config = Int8DynamicActivationInt8WeightConfig(granularity=PerRow())
    elif quant_type == "int8_per_tensor":
      from torchao.quantization import (
        Int8DynamicActivationInt8WeightConfig,
        PerTensor,
      )

      quant_config = Int8DynamicActivationInt8WeightConfig(granularity=PerTensor())

    elif quant_type == "int8_weight_only":

      from torchao.quantization import Int8WeightOnlyConfig

      quant_config = Int8WeightOnlyConfig(
        # group_size is None -> per_channel, else per group
        group_size=kwargs.get("group_size", None), )
    elif quant_type == "int4_weight_only":

      from torchao.quantization import Int4WeightOnlyConfig

      quant_config = Int4WeightOnlyConfig(group_size=kwargs.get("group_size", 32), )

    else:
      raise ValueError(f"quant_type: {quant_type} is not supported now!")

  except ImportError as e:
    e.msg += (f"{quant_type} is not supported in torchao backend now! "
              "Please consider to use another quantization type instead. "
              f"Allowed quantization types: {_ALLOWED_QUANTIZE_TYPES}.")
    raise e

  return quant_config


def _basic_filter_fn(
    m: torch.nn.Module,
    name: str,
    quant_ctx: QuantizeAOContext,
    override_quant_type: Optional[str] = None,  # For precision plan.
) -> bool:
  if id(m) in getattr(quant_ctx, "lora_factor_ids", ()):
    return False

  from torchao.float8.float8_linear import Float8Linear

  msg_template = "skip: {name} -> pattern<{pattern}>"
  curr_quant_type = (override_quant_type
                     if override_quant_type is not None else quant_ctx.quant_type)

  # for better code readability, although this function is not used in basic filter fn,
  # but it may be used in the future when we have more complex quantization logic and
  # need to check if a layer is already quantized or not.
  if quant_ctx.is_quantized_layer(m):
    return False

  def _skip_reason(pattern: str) -> str:
    skip_reason = msg_template.format(name=name, pattern=pattern)
    return skip_reason

  if isinstance(m, torch.nn.Linear) and not isinstance(m, Float8Linear):
    candidate_names = quant_ctx.resolve_candidate_names(m, name)
    # NOTE: We should only record this stats in the first quantize pass.
    if not quant_ctx.first_quantize_pass_applied:
      quant_ctx.num_linear_layers += 1

    # If precision_plan is specified, only quantize the layers allowed by the current plan pass.
    if (quant_ctx.precision_plan is not None and not quant_ctx.precision_plan_pass_applied
        and quant_ctx.layers_allowed_to_quantize
        and not any(allow_name in cand for allow_name in quant_ctx.layers_allowed_to_quantize
                    for cand in candidate_names)):
      return False

    is_fallback = quant_ctx.is_fallback_layer(name, m)
    if quant_ctx.is_exclude_layer(name, m) or is_fallback:
      if not is_fallback:
        skip_reason = _skip_reason(quant_ctx.get_exclude_name(name, m))
        quant_ctx.skipped_map[curr_quant_type].append(skip_reason)
        logger.debug(skip_reason)
      return False

    # Check for weight dtype for float8 per-row
    if curr_quant_type == "float8_per_row" and m.weight.dtype != torch.bfloat16:
      skip_reason = _skip_reason(f"dtype({m.weight.dtype})!=bfloat16")
      quant_ctx.skipped_map[curr_quant_type].append(skip_reason)
      logger.debug(skip_reason)
      return False

    candidate_shapes = (quant_ctx.tp_local_weight_shapes.get(id(m)) or (tuple(m.weight.shape), ))

    if curr_quant_type in ("nvfp4", "nvfp4_weight_only"):
      bad_shape = next((s for s in candidate_shapes if s[-2] % 16 != 0 or s[-1] % 16 != 0), None)
      if bad_shape is not None:
        skip_reason = _skip_reason(f"weight_shape{bad_shape}%16!=0")
        quant_ctx.skipped_map[curr_quant_type].append(skip_reason)
        logger.debug(skip_reason)
        return False
      if curr_quant_type == "nvfp4":
        small_shape = next(
          (s for s in candidate_shapes if s[-2] <= 64 or (s[-1] <= 1024 and s[-2] <= 1024)),
          None,
        )
        if small_shape is not None:
          skip_reason = _skip_reason(f"weight_shape{small_shape} is too small")
          quant_ctx.skipped_map[curr_quant_type].append(skip_reason)
          logger.debug(skip_reason)
          return False

    # check blockwise fp8 support for linear layers, if not supported,
    # skip quantization for that layer.
    if (curr_quant_type in [
        "float8_per_block",
    ] and not all(_fp8_blockwise_shape_supported(s) for s in candidate_shapes)):
      weight_shape = candidate_shapes[0]
      skip_reason = _skip_reason(f"w{weight_shape} % blocksize(128, 128) != 0")
      quant_ctx.skipped_map[curr_quant_type].append(skip_reason)
      logger.debug(skip_reason)
      return False

    if curr_quant_type in [
        "float8_per_row",
        "float8_per_tensor",
        "float8_per_block",
    ] and not _check_if_linear_with_bias_fp8_can_support(m):
      skip_reason = _skip_reason("torch._scaled_mm: DTensor + bias NOT supported")
      quant_ctx.skipped_map[curr_quant_type].append(skip_reason)
      logger.debug(skip_reason)
      return False

    # Set this attribute to avoid redundant quantization, which may cause
    # performance regression and other issues.
    m._is_inner_quantized = True  # type: ignore
    quant_ctx.quantized_map[curr_quant_type] += 1
    return True

  return False


def _fallback_filter_fn(
  m: torch.nn.Module,
  name: str,
  quant_ctx: QuantizeAOContext,
) -> bool:
  if id(m) in getattr(quant_ctx, "lora_factor_ids", ()):
    return False

  from torchao.float8.float8_linear import Float8Linear

  msg_template = "fallback: {name} -> pattern<{pattern}>"
  fallback_quant_type = "float8_per_tensor"

  if quant_ctx.is_quantized_layer(m):
    return False

  def _fallback_reason(pattern: str) -> str:
    return msg_template.format(name=name, pattern=pattern)

  if isinstance(m, torch.nn.Linear) and not isinstance(m, Float8Linear):
    if not quant_ctx.is_fallback_layer(name, m):
      if not quant_ctx.is_exclude_layer(name, m) and not quant_ctx.is_quantized_layer(m):
        skip_reason = _fallback_reason("NOT in fallback layers")
        quant_ctx.skipped_map[fallback_quant_type].append(skip_reason)
        logger.debug(skip_reason)
      return False

    if not _check_if_linear_with_bias_fp8_can_support(m):
      skip_reason = _fallback_reason("torch._scaled_mm: DTensor + bias NOT supported")
      quant_ctx.skipped_map[fallback_quant_type].append(skip_reason)
      logger.debug(skip_reason)
      return False

    m._is_inner_quantized = True  # type: ignore
    quant_ctx.quantized_map[fallback_quant_type] += 1
    return True

  return False


def _fp8_blockwise_shape_supported(weight_shape: tuple[int, ...]) -> bool:
  """Return whether a ``(out, in)`` weight shape supports 128x128 blockwise FP8."""

  try:
    from torchao.quantization.utils import get_block_size
    from torchao.quantization import PerBlock
  except ImportError:
    return False

  weight_granularity = PerBlock([128, 128])  # hardcode
  try:
    block_size = get_block_size(weight_shape, weight_granularity)
    logger.debug(f"block_size: {block_size}, weight_granularity.block_size: "
                 f"{weight_granularity.block_size}")
    return block_size == weight_granularity.block_size
  except Exception as e:
    logger.debug(f"Failed to get block size for shape {weight_shape}: {e}")
    return False


def _check_if_linear_with_bias_fp8_can_support(module: torch.nn.Linear) -> bool:
  # Avoid: AssertionError("_scaled_mm on DTensors doesn't support bias")
  if not torch.distributed.is_initialized():
    return True
  if not hasattr(module, "bias") or module.bias is None:
    return True
  from torch.distributed.tensor import DTensor

  weight_tensor = getattr(module, "weight", None)
  bias_tensor = getattr(module, "bias", None)
  if weight_tensor is None or bias_tensor is None:
    return False
  return not isinstance(weight_tensor, DTensor) and not isinstance(bias_tensor, DTensor)
