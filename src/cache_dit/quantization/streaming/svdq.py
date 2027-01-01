"""SVDQ streaming-conversion job model, target specs and single-linear quantize entries.

Bounded-memory conversion turns one rank-local ``nn.Linear`` per job into the tensors of one SVDQ
runtime module. Everything SVDQ-specific lives here so the generic runner and binding stay
format-agnostic:

- target buffer specs are derived from a real ``device="meta"`` runtime module, never from
  hardcoded per-family key lists;
- each job calls the exact single-linear quantizer that online quantization calls, so a streamed
  layer is byte-identical to its online counterpart;
- colwise layers whose smooth factor depends on the weight span get that span MAX-reduced once
  before the collective-free conversion phase.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from ..config import (
  _get_svdq_precision,
  _parse_svdq_quant_type,
  canonical_svdq_manifest_precision,
)
from .journal import canonical_digest

# Version of the ``manifest["svdq"]`` block written by streaming conversion.
SVDQ_STREAMING_FORMAT_VERSION = 1
# Spelling aliases recorded in manifests; runtime quantizers keep both spellings.
SVDQ_PRECISION_ALIASES: dict[str, str] = {"w8a8": "fp8", "fp6": "w6a6"}

_SVDQ_LAYOUT_IDS: dict[str, str] = {
  "int4": "svdq_w4a4_v1",
  "nvfp4": "svdq_w4a4_v1",
  "fp8": "svdq_w8a8_v1",
  "w4a8": "svdq_w4a8_v1",
  "w6a6": "svdq_w6a6_v1",
  "w1a4": "svdq_packed_a4_swizzle_v1",
  "w2a4": "svdq_packed_a4_swizzle_v1",
  "w3a4": "svdq_packed_a4_swizzle_v1",
}
_SVDQ_WEIGHT_BITS: dict[str, int] = {
  "int4": 4,
  "nvfp4": 4,
  "fp8": 8,
  "w4a8": 4,
  "w6a6": 6,
  "w1a4": 1,
  "w2a4": 2,
  "w3a4": 3,
}
_PACKED_A4_PRECISIONS = ("w1a4", "w2a4", "w3a4")
_W4A4_PRECISIONS = ("int4", "nvfp4")
# Smooth strategies that consume a weight span. `weight` and `weight_inv` are the two weight-only
# DQ strategies; `activation` is PTQ-only (a DQ config rejects it in `QuantizeConfig`) and combines
# the activation span with the weight span, so the colwise reduction has to cover it once streaming
# PTQ lands. A colwise `activation` layer therefore needs the shared weight span just like the DQ
# weight strategies do.
_COLWISE_SPAN_STRATEGIES = ("weight", "weight_inv", "activation")


@dataclass(frozen=True)
class SvdqJobContext:
  """Streaming-wide SVDQ inputs shared by every job of one conversion.

  The context carries the pre-reduced colwise weight spans produced before the conversion phase plus
  the calibration-span provider a streamed PTQ run reads its activation spans from. Neither member
  triggers a collective inside the conversion phase.
  """

  config: Any
  weight_spans: Mapping[tuple[str, str], torch.Tensor] = field(default_factory=dict)
  spans: Any = None
  colwise_tp_group: Any = None
  component: str = ""

  def weight_span(self, layer: str) -> torch.Tensor | None:
    """Return the pre-reduced colwise weight span of one layer.

    :param layer: Full module path of the layer.
    :returns: The shared span, or ``None`` when the layer needs no pre-reduction.
    """

    return self.weight_spans.get((self.component, layer))

  def activation_span(self, layer: str) -> torch.Tensor | None:
    """Return the verified calibration span of one layer of this component.

    :param layer: Full module path of the layer.
    :returns: The 1-D activation span, or ``None`` for a run that reads no sidecar.
    :raises ValueError: If the layer has no span in the sidecar.
    """

    if self.spans is None:
      return None
    return self.spans.activation_span(layer)


class SidecarSpanProvider:
  """Verified per-layer activation spans of one calibration-span sidecar.

  The provider serves one conversion rank: it validates the manifest once, then lazily verifies
  the rank file digest and every stored span digest before handing out any span. Only 1-D span
  tensors listed in the manifest are ever read, so a sidecar can never make a conversion load
  weights.
  """

  def __init__(self, sidecar_dir: str, *, tp_rank: int = 0) -> None:
    from ..svdquant.calibration_spans import (
      load_svdq_calibration_spans_manifest,
      sidecar_manifest_digest,
    )

    self.sidecar_dir = str(sidecar_dir)
    self.tp_rank = int(tp_rank)
    self.manifest = load_svdq_calibration_spans_manifest(sidecar_dir)
    self.digest = sidecar_manifest_digest(self.manifest)
    self._spans: dict[str, torch.Tensor] | None = None

  def spans(self) -> dict[str, torch.Tensor]:
    """Return every verified span of this rank, loading them on first use.

    Verification is always bound to the manifest opened in ``__init__`` (never a re-read manifest
    from disk), so the returned spans match ``self.digest``.

    :returns: ``layer -> verified 1-D CPU span``.
    :raises ValueError: If the rank file or any span disagrees with the opened manifest.
    """

    if self._spans is None:
      from ..svdquant.calibration_spans import load_svdq_sidecar_spans

      self._spans = load_svdq_sidecar_spans(self.sidecar_dir,
                                            tp_rank=self.tp_rank,
                                            manifest=self.manifest)
    return self._spans

  def activation_span(self, layer: str) -> torch.Tensor:
    """Return the verified activation span of one layer.

    :param layer: Full module path of the layer, or ``""`` for the root module.
    :returns: The 1-D activation span.
    :raises ValueError: If the layer has no verified span in this sidecar.
    """

    spans = self.spans()
    span = spans.get(layer)
    if span is None:
      raise ValueError(f"SVDQ calibration sidecar {self.sidecar_dir!r} has no activation span for "
                       f"layer {layer or '<root>'!r}.")
    return span


def svdq_path_free_kwargs(svdq_kwargs: Mapping[str, Any]) -> dict[str, Any]:
  """Return the resolved SVDQ kwargs without the machine-local sidecar directory.

  The calibration sidecar directory is provenance that must never reach a manifest, a per-layer
  record or a digest: a manifest binds the sidecar's content digest instead, so a checkpoint stays
  loadable wherever it is copied and every digest stays independent of where the sidecar lived.

  :param svdq_kwargs: Resolved SVDQ kwargs of the run.
  :returns: The kwargs mapping without the calibration sidecar path.
  """

  return {key: value for key, value in dict(svdq_kwargs).items() if key != "calibration_spans_path"}


def svdq_quant_type_details(quant_type: str) -> dict[str, Any]:
  """Split one SVDQ ``quant_type`` into its runtime and manifest spellings.

  :param quant_type: SVDQ quantization type such as `svdq_w8a8_r32_dq`.
  :returns: Mapping with ``precision`` (runtime spelling), ``canonical_precision``, ``rank``,
    ``is_dq`` and ``canonical_quant_type``.
  """

  _, rank, is_dq = _parse_svdq_quant_type(quant_type)
  precision = _get_svdq_precision(quant_type)
  canonical = canonical_svdq_manifest_precision(precision)
  return {
    "precision": precision,
    "canonical_precision": canonical,
    "rank": rank,
    "is_dq": is_dq,
    "canonical_quant_type": f"svdq_{canonical}_r{rank}{'_dq' if is_dq else ''}",
  }


def svdq_weight_bits(canonical_precision: str) -> int:
  """Return the stored weight bit width of one canonical SVDQ precision.

  :param canonical_precision: Canonical precision such as `int4`, `fp8` or `w2a4`.
  :returns: Weight bit width recorded in the manifest.
  """

  return _SVDQ_WEIGHT_BITS[canonical_precision]


def svdq_packed_layout_id(canonical_precision: str) -> str:
  """Return the stored layout identifier of one canonical SVDQ precision.

  :param canonical_precision: Canonical precision such as `int4` or `w2a4`.
  :returns: Layout identifier recorded in the manifest.
  """

  return _SVDQ_LAYOUT_IDS[canonical_precision]


def svdq_packed_a4_selection(
  canonical_precision: str,
  svdq_kwargs: Mapping[str, Any],
) -> tuple[int | None, int | None]:
  """Return the packed A4 ``(stages, inner_group)`` selection of one family.

  Every family outside the packed A4 group stores no stage selection, so both values are ``None``
  and the manifest records that instead of an inherited kwarg.

  :param canonical_precision: Canonical precision of the run.
  :param svdq_kwargs: Resolved SVDQ kwargs carrying the packed selections.
  :returns: ``(packed_a4_stages, packed_a4_inner_group)``.
  """

  if canonical_precision not in _PACKED_A4_PRECISIONS:
    return None, None
  return (int(svdq_kwargs["packed_a4_stages"]), int(svdq_kwargs["packed_a4_inner_group"]))


def svdq_target_key(layer: str, buffer_name: str) -> str:
  """Return the streaming index key of one SVDQ buffer.

  The prefix uses the SVDQ checkpoint naming rule, so a root layer (``""``) is stored under
  ``__root__`` and every other layer keeps its own module path.

  :param layer: Full module path of the layer, or ``""`` for the root module.
  :param buffer_name: Parameter or buffer attribute name of the runtime module.
  :returns: Key recorded in the streaming index and journal.
  """

  return f"{svdq_serialize_prefix(layer)}.{buffer_name}"


def svdq_serialize_prefix(layer: str) -> str:
  """Return the SVDQ checkpoint prefix of one layer.

  :param layer: Full module path of the layer, or ``""`` for the root module.
  :returns: The layer path, or ``__root__`` for the root module.
  """

  from ..svdquant.ptq import _serialize_layer_name

  return _serialize_layer_name(layer)


def build_svdq_meta_module(
  *,
  precision: str,
  in_features: int,
  out_features: int,
  rank: int,
  bias: bool,
  torch_dtype: torch.dtype,
  svdq_kwargs: Mapping[str, Any],
) -> nn.Module:
  """Allocate the local SVDQ runtime module of one family on the meta device.

  :param precision: Runtime precision spelling such as `int4`, `fp8` or `w2a4`.
  :param in_features: Logical local input width.
  :param out_features: Logical local output width.
  :param rank: Low-rank residual rank.
  :param bias: Whether the module owns a bias parameter.
  :param torch_dtype: Dtype of the module's floating-point tensors.
  :param svdq_kwargs: Resolved SVDQ kwargs carrying runtime and packed-stage selections.
  :returns: A ``device="meta"`` module whose ``state_dict()`` defines the target layout.
  """

  from ..svdquant.ptq import _build_local_svdq_module
  from ..svdquant.ptq import _svdq_local_linear_type

  return _build_local_svdq_module(
    linear_type=_svdq_local_linear_type(precision),
    precision=precision,
    in_features=in_features,
    out_features=out_features,
    rank=rank,
    bias=bias,
    torch_dtype=torch_dtype,
    device=torch.device("meta"),
    svdq_kwargs=dict(svdq_kwargs),
  )


def svdq_buffer_specs(module: nn.Module) -> dict[str, dict[str, Any]]:
  """Derive the persistent buffer spec of one SVDQ runtime module.

  :param module: Real or meta SVDQ runtime module.
  :returns: ``name -> {shape, dtype, kind}`` for every ``state_dict()`` entry, where ``kind`` is
    ``"parameter"`` or ``"buffer"`` according to the module's live ownership.
  :raises ValueError: If a state-dict entry is neither a parameter nor a buffer.
  """

  parameters = set(dict(module.named_parameters()))
  buffers = set(dict(module.named_buffers()))
  specs: dict[str, dict[str, Any]] = {}
  for name, tensor in module.state_dict().items():
    if name in parameters:
      kind = "parameter"
    elif name in buffers:
      kind = "buffer"
    else:
      raise ValueError(f"SVDQ module tensor {name!r} is neither a parameter nor a buffer.")
    specs[name] = {
      "shape": [int(dim) for dim in tensor.shape],
      "dtype": str(tensor.dtype),
      "kind": kind,
    }
  return specs


def svdq_padded_features(module: nn.Module) -> tuple[int, int]:
  """Return the padded ``(in_features, out_features)`` of one SVDQ runtime module.

  :param module: Real or meta SVDQ runtime module.
  :returns: Padded input and output widths the family packer allocates.
  :raises ValueError: If the module exposes neither padded-width attribute pair.
  """

  padded_in = getattr(module, "quantized_in_features", None)
  if padded_in is None:
    padded_in = getattr(module, "_padded_in_features", None)
  padded_out = getattr(module, "quantized_out_features", None)
  if padded_out is None:
    padded_out = getattr(module, "_padded_out_features", None)
  if padded_in is None or padded_out is None:
    raise ValueError(f"SVDQ module {type(module).__name__} exposes no padded feature widths.")
  return int(padded_in), int(padded_out)


def build_svdq_layer_entry(
  *,
  quant_type: str,
  svdq_kwargs: Mapping[str, Any],
  in_features: int,
  out_features: int,
  bias: bool,
  torch_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
  """Build the per-layer manifest record and streaming job spec of one SVDQ layer.

  Every shape, dtype and ownership flag comes from a fresh ``device="meta"`` instance of the
  family's local runtime class, so the record follows the family packer instead of repeating its
  padding rules.

  :param quant_type: SVDQ quantization type of the run.
  :param svdq_kwargs: Resolved SVDQ kwargs of the run.
  :param in_features: Logical local input width.
  :param out_features: Logical local output width.
  :param bias: Whether the layer owns a bias.
  :param torch_dtype: Dtype of the module's floating-point tensors.
  :returns: JSON-ready layer record including ``buffers`` and manifest provenance fields.
  """

  details = svdq_quant_type_details(quant_type)
  canonical = details["canonical_precision"]
  meta = build_svdq_meta_module(
    precision=details["precision"],
    in_features=in_features,
    out_features=out_features,
    rank=details["rank"],
    bias=bias,
    torch_dtype=torch_dtype,
    svdq_kwargs=svdq_kwargs,
  )
  padded_in, padded_out = svdq_padded_features(meta)
  resolved_kwargs = svdq_path_free_kwargs(svdq_kwargs)
  packed_stages, packed_inner_group = svdq_packed_a4_selection(canonical, resolved_kwargs)
  return {
    "quant_type": quant_type,
    "canonical_quant_type": details["canonical_quant_type"],
    "precision": details["precision"],
    "canonical_precision": canonical,
    "rank": int(details["rank"]),
    "weight_bits": svdq_weight_bits(canonical),
    "packed_a4_stages": packed_stages,
    "packed_a4_inner_group": packed_inner_group,
    "local_in_features": int(in_features),
    "local_out_features": int(out_features),
    "padded_in_features": padded_in,
    "padded_out_features": padded_out,
    "has_bias": bool(bias),
    "source_bias_features": int(out_features) if bias else 0,
    "packed_layout_id": svdq_packed_layout_id(canonical),
    "resolved_svdq_kwargs": resolved_kwargs,
    "buffers": svdq_buffer_specs(meta),
  }


def svdq_entry_manifest_view(entry: Mapping[str, Any], *, serialize_prefix: str) -> dict[str, Any]:
  """Return the manifest view of a job entry with the layer's checkpoint prefix.

  :param entry: Per-layer record built by :func:`build_svdq_layer_entry`.
  :param serialize_prefix: Checkpoint prefix of the layer, ``__root__`` for the root module.
  :returns: Manifest record with every streaming and non-streaming provenance field.
  """

  payload = dict(entry)
  payload["serialize_prefix"] = serialize_prefix
  return payload


def svdq_entry_structural_view(entry: Mapping[str, Any]) -> dict[str, Any]:
  """Return the rank-invariant portion of a job entry for the shared jobs digest.

  Local widths and buffer shapes differ per rank, so they are excluded here and validated by the
  per-rank geometry and journal metadata checks. Everything that changes what a layer means -
  family, rank, packed stages, smooth strategy, bias presence and the per-buffer
  dtype/ownership layout - stays bound to the jobs digest. Every rank must therefore see the
  same view, which is why the entry records no width that could only be derived locally: a
  "global" width computed from the rank-local slice would silently break the digest agreement on
  an uneven split.

  :param entry: Per-layer record built by :func:`build_svdq_layer_entry`.
  :returns: Rank-invariant description of the entry.
  """

  payload = {
    key: value
    for key, value in dict(entry).items()
    if key not in ("local_in_features", "local_out_features", "padded_in_features",
                   "padded_out_features", "source_bias_features", "buffers")
  }
  payload["buffers"] = {
    name: {
      "dtype": spec["dtype"],
      "kind": spec["kind"]
    }
    for name, spec in dict(entry["buffers"]).items()
  }
  return payload


def svdq_colwise_span_spec(
  entry: Mapping[str, Any] | None,
  shard_mode: str,
) -> tuple[str, torch.dtype] | None:
  """Return the span reduction spec of one colwise SVDQ job.

  A column-sharded layer owns a folded output shard whose input channels are replicated across
  the TP group, so every rank must derive its smooth factor from the group-wide weight span. A
  row-sharded or replicated layer keeps a rank-local span and needs no pre-reduction.

  :param entry: Per-layer record, or ``None`` for non-SVDQ jobs.
  :param shard_mode: Normalized shard mode of the job.
  :returns: ``(precision, math_dtype)`` for :func:`~cache_dit.quantization.svdquant.quantizer.
    compute_local_weight_span`, or ``None`` when the job needs no reduced span.
  """

  if entry is None or str(shard_mode) != "col":
    return None
  kwargs = dict(entry.get("resolved_svdq_kwargs") or {})
  if str(kwargs.get("smooth_strategy", "identity")) not in _COLWISE_SPAN_STRATEGIES:
    return None
  precision = str(entry["canonical_precision"])
  if precision in _W4A4_PRECISIONS:
    from ..svdquant.quantizer import _resolve_math_dtype

    math_dtype = _resolve_math_dtype(torch.bfloat16, str(kwargs.get("calibrate_precision", "low")))
  else:
    math_dtype = torch.float32
  return precision, math_dtype


def local_svdq_colwise_weight_span(
  local_weight: torch.Tensor,
  *,
  precision: str,
  math_dtype: torch.dtype,
  device: torch.device,
) -> torch.Tensor:
  """Return one rank's colwise weight span without reducing it across the TP group.

  The span arithmetic is exactly the shared :func:`~cache_dit.quantization.svdquant.quantizer.
  compute_local_weight_span` arithmetic for a single rank: the helper only issues its
  ``all_reduce(MAX)`` when it receives a process group, so passing ``None`` keeps this call local.
  Streaming splits the two steps because a rank must be able to report a failed read or shape
  check to its peers *before* any rank enters the span collective.

  :param local_weight: Local floating-point weight slab shaped ``[local_out, local_in]``.
  :param precision: Canonical SVDQ family precision.
  :param math_dtype: Family span reduction dtype.
  :param device: Device holding the weight slab.
  :returns: The rank-local 1-D weight span.
  """

  from ..svdquant.quantizer import compute_local_weight_span

  return compute_local_weight_span(
    local_weight,
    precision=precision,
    math_dtype=math_dtype,
    colwise_tp_group=None,
    device=device,
  )


def reduce_svdq_colwise_weight_span(
  span: torch.Tensor,
  *,
  colwise_tp_group: Any,
) -> torch.Tensor:
  """MAX-reduce one colwise weight span across the TP group exactly once.

  This is the second half of the online ``compute_local_weight_span(..., colwise_tp_group=group)``
  call: a single ``all_reduce(MAX)`` over the span. A single-rank run keeps the local span
  untouched, and a MAX over one rank is that same local value, so both paths record the identical
  span digest.

  :param span: Rank-local span produced by :func:`local_svdq_colwise_weight_span`.
  :param colwise_tp_group: TP process group, or ``None`` for single-rank runs.
  :returns: The shared 1-D weight span.
  """

  if colwise_tp_group is None:
    return span
  import torch.distributed as dist

  if not dist.is_initialized():
    return span
  dist.all_reduce(span, op=dist.ReduceOp.MAX, group=colwise_tp_group)
  return span


def colwise_spans_digest(
  component: str,
  spans: Sequence[tuple[str, torch.Tensor]],
) -> str:
  """Hash the reduced colwise weight spans of one component.

  :param component: Pipeline component name.
  :param spans: ``(layer, span)`` pairs in fixed binding job order.
  :returns: Hex SHA-256 digest bound into the journal ``colwise_spans`` entry.
  """

  from .writer import storage_tensor_sha256

  payload = {
    "component":
    component,
    "layers":
    [[layer, storage_tensor_sha256(span.detach().to("cpu").contiguous())] for layer, span in spans],
  }
  return canonical_digest(payload)


def svdq_rowwise_bias_record(
  bias: torch.Tensor,
  *,
  local_out_features: int,
  padded_out_features: int,
) -> torch.Tensor:
  """Return the checkpoint bias tensor of one rowwise SVDQ layer.

  A rowwise TP layer keeps its bias on the runtime wrapper, which owns the logical output vector
  and reads its prefix from the recorded tensor; the baked-checkpoint gather writes exactly that
  zero-padded logical vector, and the loader narrows the record back to ``out_features`` for the
  wrapper. The family layout of the runtime module's own bias parameter (the W4A4 packers permute
  it into the warp scale layout) is therefore never a checkpoint layout for a rowwise layer: a
  rowwise record carries the logical local bias, zero padded to the padded output width.
  Only native TP checkpoints have ``shard_mode == "row"`` (``tp_size > 1`` and ``tp_mode ==
  "native"``), so the loader always consumes this record through ``RowParallelLinear`` and
  never through an unwrapped SVDQ module.

  :param bias: Logical rank-local source bias, shaped ``[local_out_features]``.
  :param local_out_features: Logical local output width of the layer.
  :param padded_out_features: Padded output width the family's checkpoint buffer spec records.
  :returns: The bias tensor recorded in the checkpoint and streaming index.
  :raises ValueError: If the source bias length does not match the logical local width.
  """

  if int(bias.numel()) != int(local_out_features):
    raise ValueError(f"Rowwise SVDQ bias has {int(bias.numel())} entries, expected "
                     f"local_out_features={int(local_out_features)}.")
  if int(padded_out_features) < int(local_out_features):
    raise ValueError(f"Rowwise SVDQ padded_out_features={int(padded_out_features)} is smaller than "
                     f"local_out_features={int(local_out_features)}.")
  if int(padded_out_features) == int(local_out_features):
    return bias.contiguous()
  padded = torch.zeros(int(padded_out_features), dtype=bias.dtype, device=bias.device)
  padded[:int(local_out_features)].copy_(bias)
  return padded


def quantize_svdq_local_linear(
  linear: nn.Linear,
  *,
  entry: Mapping[str, Any],
  device: torch.device,
  torch_dtype: torch.dtype = torch.bfloat16,
  colwise_tp_group: Any = None,
  precomputed_weight_span: torch.Tensor | None = None,
  activation_span: torch.Tensor | None = None,
) -> nn.Module:
  """Quantize one rank-local ``nn.Linear`` with the same entry online quantization uses.

  :param linear: Local floating-point ``nn.Linear`` holding one rank's source weights.
  :param entry: Per-layer record built by :func:`build_svdq_layer_entry`.
  :param device: Device the quantization intermediates live on.
  :param torch_dtype: Dtype of the produced module's floating-point tensors.
  :param colwise_tp_group: TP process group for a colwise layer, else ``None``.
  :param precomputed_weight_span: Already MAX-reduced colwise span, or ``None`` to let the family
    quantizer compute a rank-local span (rowwise and replicated layers).
  :param activation_span: Verified calibration span of a post-training layer, or ``None`` for a
    data-free dynamic-quantization layer. The span is handed to the family quantizer exactly as an
    online calibration hook would, so a streamed layer matches its online counterpart bitwise.
  :returns: The packed local SVDQ runtime module.
  :raises ValueError: If the entry names an unsupported SVDQ family.
  """

  canonical = str(entry["canonical_precision"])
  precision = str(entry["precision"])
  quant_type = str(entry["quant_type"])
  rank = int(entry["rank"])
  kwargs = dict(entry["resolved_svdq_kwargs"])
  strategy = str(kwargs.get("smooth_strategy", "identity"))
  calibrate_precision = str(kwargs.get("calibrate_precision", "low"))
  if canonical in _W4A4_PRECISIONS:
    from ..svdquant.quantizer import _quantize_from_activation_span

    return _quantize_from_activation_span(
      linear,
      activation_span,
      quant_type=quant_type,
      rank=rank,
      smooth_strategy=strategy,
      precision=precision,
      torch_dtype=torch_dtype,
      device=device,
      calibrate_precision=calibrate_precision,
      runtime_kernel=kwargs.get("runtime_kernel"),
      lora_layout=kwargs.get("lora_layout"),
      svd_refine_iters=int(kwargs.get("svd_refine_iters", 0)),
      nvfp4_residual_scale_search=str(kwargs.get("nvfp4_residual_scale_search", "default")),
      colwise_tp_group=colwise_tp_group,
      precomputed_weight_span=precomputed_weight_span,
    )
  if canonical == "fp8":
    from ..svdquant.wNa8 import SVDQW8A8Linear
    from ..svdquant.wNa8 import _quantize_svdq_w8a8

    return _quantize_svdq_w8a8(linear,
                               activation_span,
                               rank=rank,
                               smooth_strategy=strategy,
                               torch_dtype=torch_dtype,
                               device=device,
                               calibrate_precision=calibrate_precision,
                               linear_cls=SVDQW8A8Linear,
                               colwise_tp_group=colwise_tp_group,
                               precomputed_weight_span=precomputed_weight_span)
  if canonical == "w4a8":
    from ..svdquant.wNa8 import SVDQW4A8Linear
    from ..svdquant.wNa8 import _quantize_svdq_w4a8

    return _quantize_svdq_w4a8(linear,
                               activation_span,
                               rank=rank,
                               smooth_strategy=strategy,
                               torch_dtype=torch_dtype,
                               device=device,
                               calibrate_precision=calibrate_precision,
                               linear_cls=SVDQW4A8Linear,
                               colwise_tp_group=colwise_tp_group,
                               precomputed_weight_span=precomputed_weight_span)
  if canonical == "w6a6":
    from ..svdquant.w6a6 import SVDQW6A6Linear
    from ..svdquant.w6a6 import _quantize_svdq_w6a6

    return _quantize_svdq_w6a6(linear,
                               activation_span,
                               rank=rank,
                               smooth_strategy=strategy,
                               torch_dtype=torch_dtype,
                               device=device,
                               calibrate_precision=calibrate_precision,
                               linear_cls=SVDQW6A6Linear,
                               colwise_tp_group=colwise_tp_group,
                               precomputed_weight_span=precomputed_weight_span)
  if canonical in _PACKED_A4_PRECISIONS:
    from ..svdquant.wNa4 import _quantize_svdq_wNa4

    # The packed W1/W2/W3 subclasses inject their own `bits`, so no runtime class is forced here:
    # the family quantizer selects the subclass matching the stored bit width.
    return _quantize_svdq_wNa4(
      linear,
      _SVDQ_WEIGHT_BITS[canonical],
      activation_span,
      rank=rank,
      smooth_strategy=strategy,
      torch_dtype=torch_dtype,
      device=device,
      calibrate_precision=calibrate_precision,
      stages=int(entry["packed_a4_stages"]),
      inner_group=int(entry["packed_a4_inner_group"]),
      colwise_tp_group=colwise_tp_group,
      precomputed_weight_span=precomputed_weight_span,
    )
  raise ValueError(f"Streaming conversion does not support SVDQ precision {canonical!r}.")


__all__ = [
  "SVDQ_PRECISION_ALIASES",
  "SVDQ_STREAMING_FORMAT_VERSION",
  "SidecarSpanProvider",
  "SvdqJobContext",
  "build_svdq_layer_entry",
  "build_svdq_meta_module",
  "colwise_spans_digest",
  "local_svdq_colwise_weight_span",
  "quantize_svdq_local_linear",
  "reduce_svdq_colwise_weight_span",
  "svdq_buffer_specs",
  "svdq_colwise_span_spec",
  "svdq_entry_manifest_view",
  "svdq_entry_structural_view",
  "svdq_packed_a4_selection",
  "svdq_packed_layout_id",
  "svdq_padded_features",
  "svdq_path_free_kwargs",
  "svdq_quant_type_details",
  "svdq_rowwise_bias_record",
  "svdq_serialize_prefix",
  "svdq_target_key",
  "svdq_weight_bits",
]
