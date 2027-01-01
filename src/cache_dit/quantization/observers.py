r"""Opt-in per-layer accuracy observers for quantization analysis.

The observers answer one question: *which* linear layers does a quantization
type hurt? For each observed quantized linear they keep the pre-quantization
bf16 weight and recompute the same GEMM in bf16 on each forward pass.
The statistics accumulated per layer are:

- ``rel_err``: ``||y_q - y_ref|| / ||y_ref||`` over all observed tokens,
- ``cos``: cosine similarity between the flattened outputs,
- ``out_amax``: max ``|y_ref|`` (are we in a large-magnitude regime?),
- ``in_outlier``: ``mean(amax(|x|) / mean(|x|))`` per token, which predicts how
  badly a per-token fp8 scale rounds the bulk of the row,
- ``w_rel_err``: relative L2 error of the *weight* alone
  (``||dequant(quant(W))||`` vs the original ``W``), measured once. Only
  available when the runtime layer exposes a dequantized weight or a compatible
  weight representation. The field is ``null`` for MindIE-SD W8A8.

**Disabled by default.** The only switch is
:attr:`cache_dit.QuantizeConfig.observer`; it is ``None`` unless the caller
opts in::

    from cache_dit import QuantizeConfig, QuantizationObserverConfig

    config = QuantizeConfig(
      quant_type="float8_per_row",
      observer=QuantizationObserverConfig(
        enabled=True,
        json_path="./fp8_observers.json",
        max_steps=1,
        # Optional regex filter (re.search on the fully qualified name):
        # only these layers are observed and snapshotted.
        layer_name_patterns=[r"feed_forward", r"norm1\.linear$"],
      ),
    )

When the switch is off nothing in this module runs: no module walk, no bf16
weight copy, no hooks, so `quantize()` and the inference forward are unchanged
and free of overhead.

**Cost when enabled** (analysis runs only, never for benchmarks):
the observer keeps one bf16 copy of every observed linear weight (host RAM by
default, ``keep_refs_on_gpu=True`` moves it to the device) and adds a bf16 GEMM
per observed layer per forward, i.e. roughly 1.5-2x the transformer forward
time on double/single-stream DiT models, plus a few seconds of host-to-device
traffic when the references stay on the CPU.
"""

import atexit
import dataclasses
import json
import os
import re
import tempfile
from collections.abc import Collection, Mapping
from typing import Dict, List, Optional

import torch

from ..logger import init_logger

logger = init_logger(__name__)


@dataclasses.dataclass
class QuantizationObserverConfig:
  r"""Switch and options for the per-layer quantization observers.

  :param enabled: Master switch; ``False`` (the default) makes the observer a
      no-op, including no module walk and no hooks.
  :param json_path: Where :meth:`QuantizeObserver.dump` writes the aggregated
      statistics; defaults to ``./quant_observer.json`` in the current working
      directory.
  :param max_steps: Refresh the JSON every ``max_steps`` observed root
      transformer forward passes; ``<=0`` only dumps at interpreter exit. A
      final refresh is written at interpreter exit when new samples arrived
      after the last refresh.
  :param keep_refs_on_gpu: Keep the bf16 reference weights on the device
      instead of streaming them per call (faster, but roughly doubles the
      resident weight memory of the observed model).
  :param layer_name_patterns: Python regular expressions matched against the
      fully qualified layer name with ``re.search`` semantics, so an unanchored
      fragment is enough (``r"feed_forward"``,
      ``r"single_stream_layers\.(2[89]|3[01])\."``). Only matching layers are
      observed, and the filter runs before the bf16 snapshot so the others cost
      neither memory nor time. ``None`` or an empty list observes every
      quantized linear.
  """

  enabled: bool = False
  json_path: Optional[str] = None
  max_steps: int = 1
  keep_refs_on_gpu: bool = False
  layer_name_patterns: Optional[List[str]] = None
  _compiled_patterns: tuple = dataclasses.field(default=(), init=False, repr=False, compare=False)

  def __post_init__(self):
    # A single string is a common shorthand for a one-pattern filter.
    if isinstance(self.layer_name_patterns, str):
      self.layer_name_patterns = [self.layer_name_patterns]
    if self.layer_name_patterns:
      try:
        self._compiled_patterns = tuple(re.compile(pattern) for pattern in self.layer_name_patterns)
      except re.error as error:
        raise ValueError(f"invalid layer_name_patterns regex: {error}") from error

  def matches(self, name: str) -> bool:
    """Decide whether one layer should be observed.

    :param name: Fully qualified layer name, e.g.
        ``single_stream_layers.30.feed_forward.linear_3``.
    :returns: True when no filter is configured or any pattern matches.
    """
    if not self._compiled_patterns:
      return True
    return any(pattern.search(name) for pattern in self._compiled_patterns)


def _is_quantized_linear(module) -> bool:
  """Detect a quantized linear, for both supported backends.

  TorchAO keeps ``nn.Linear`` and swaps ``weight`` for a ``Float8Tensor``
  whose ``.dtype`` still reports the logical bf16 dtype, so the class name is
  the reliable signal there. The SVDQuant runtime layer replaces the module
  itself with an ``SVDQW4A4Linear`` that keeps packed 4-bit weights in
  ``qweight`` and has no float ``weight`` attribute at all.

  :param module: Candidate module.
  :returns: True when the module runs a quantized GEMM.
  """
  weight = getattr(module, "weight", None)
  if weight is not None:
    if type(weight).__name__ == "Float8Tensor":
      return True
    if getattr(weight, "dtype", None) in (torch.float8_e4m3fn, torch.float8_e5m2):
      return True
  if getattr(module, "_is_inner_quantized", False):
    return True
  return hasattr(module, "qweight")


def _dequantized_weight(module):
  """Best-effort dense weight of a quantized linear.

  :param module: Quantized linear module.
  :returns: Dense weight tensor, or None when the backend keeps it packed.
  """

  dequantize_weight = getattr(module, "dequantize_weight", None)
  if callable(dequantize_weight):
    return dequantize_weight()
  weight = getattr(module, "weight", None)
  if weight is None:
    return None
  dequantize = getattr(weight, "dequantize", None)
  if dequantize is None:
    return None
  return dequantize()


def _local_shard_measurement(spec, value: torch.Tensor, output, ref_weight: torch.Tensor):
  """Slice a legacy shard layer's input and output to the rank-local columns it multiplied.

  Legacy TP shard layers all-gather their input (and their colwise output when the TP style asks
  for a replicated output) inside their own forward. The local reference GEMM only reproduces the
  rank-local columns, so both sides must be brought back to that view before comparing: a missing
  input width repeats the production all-gather.

  :param spec: Legacy ``ShardSpec`` of the measured layer.
  :param value: Layer input, plain tensor or replicated ``DTensor``.
  :param output: Layer output; must be a plain local tensor.
  :param ref_weight: Local bf16 reference weight of this rank.
  :returns: ``(local_input, local_output)`` all-gathered inputs unwrapped and gathered outputs
    narrowed back to this rank's columns.
  :raises RuntimeError: When the local geometry cannot be reproduced.
  """

  from torch.distributed.tensor import DTensor

  local_x = value.to_local() if isinstance(value, DTensor) else value
  local_x = local_x.detach()
  if local_x.shape[-1] != ref_weight.shape[1]:
    from .shard import prepare_non_rowwise_input

    local_x = prepare_non_rowwise_input(value, spec).detach()
  if not isinstance(output, torch.Tensor) or isinstance(output, DTensor):
    raise RuntimeError("auto_precision legacy shard observer requires a plain local output from "
                       f"{type(output).__name__}; gathered DTensor outputs are not measurable.")
  local_out = output.detach()
  if local_x.shape[-1] != ref_weight.shape[1]:
    raise RuntimeError(
      f"auto_precision legacy shard observer cannot reproduce the all-gathered input: local input "
      f"width {local_x.shape[-1]} != local reference width {ref_weight.shape[1]}.")
  local_columns = ref_weight.shape[0]
  if local_out.shape[-1] != local_columns:
    chunk = (int(spec.full_out_features) + int(spec.tp_size) - 1) // int(spec.tp_size)
    start = int(spec.tp_rank) * chunk
    end = start + local_columns
    if end > local_out.shape[-1]:
      raise RuntimeError(
        f"auto_precision legacy shard observer cannot narrow gathered output {local_out.shape[-1]}"
        f" to local columns [{start}, {end}) for full_out_features={spec.full_out_features}.")
    local_out = local_out[..., start:end]
  return local_x, local_out


class QuantizeObserver:
  """Per-layer accuracy observer for one quantized model.

  The class owns the whole lifecycle of one observation session:

  1. :meth:`capture_references` before quantization, to snapshot the bf16
     weights of the layers that will be quantized,
  2. :meth:`attach` after quantization, to install the reference-recomputing
     forward hooks,
  3. :meth:`dump` to write the aggregated statistics.

  Instances are inert when the config is missing or disabled: every method
  returns immediately, so the quantization path pays nothing.

  :param config: Observer config, typically
      ``QuantizeConfig.observer``.
  """

  def __init__(self, config: Optional[QuantizationObserverConfig] = None) -> None:
    self.config = config
    self.enabled = bool(config is not None and config.enabled)
    self.model_name = ""
    self._refs: Dict[str, tuple] = {}
    self._stats: Dict[str, dict] = {}
    self._hooks: List = []
    self._sentinel = ""
    self._steps = 0
    self._last_dump_step = 0
    self._dumped = False
    self._closed = False

  # -- capture ---------------------------------------------------------------

  def capture_references(
    self,
    model: torch.nn.Module,
    *,
    layer_names: Optional[Collection[str]] = None,
  ) -> dict:
    """Snapshot bf16 weights of selected linear layers before quantization.

    :param model: Module about to be quantized in place.
    :param layer_names: Optional names selected by the quantization backend.
    :returns: Mapping ``fqn -> (weight_cpu, bias_cpu)``; empty when disabled.
    """
    if not self.enabled:
      return {}
    from ..distributed.tensor_parallel.layers import TensorParallelLinear

    # TODO(tp-sp): support per-rank QuantizeObserver on TensorParallelLinear layers.
    if any(isinstance(module, TensorParallelLinear) for module in model.modules()):
      raise NotImplementedError(
        "QuantizeObserver is not supported with TensorParallelLinear layers.")
    refs = {}
    filtered = 0
    for name, module in model.named_modules():
      if not isinstance(module, torch.nn.Linear):
        continue
      if layer_names is not None and name not in layer_names:
        continue
      if not self.config.matches(name):
        filtered += 1
        continue
      weight = getattr(module, "weight", None)
      if weight is None or weight.dtype != torch.bfloat16:
        continue
      bias = getattr(module, "bias", None)
      refs[name] = (
        weight.detach().to("cpu", copy=True),
        None if bias is None else bias.detach().to("cpu", copy=True),
      )
    self._refs = refs
    if refs:
      logger.info(f"[observer] captured {len(refs)} bf16 linear references for "
                  f"{model.__class__.__name__} ({filtered} filtered out by "
                  f"layer_name_patterns={self.config.layer_name_patterns}, diag mode, "
                  f"+1.5~2x forward cost on the observed layers)")
    return refs

  # -- attach ---------------------------------------------------------------

  def attach(
    self,
    model: torch.nn.Module,
    refs: Optional[dict] = None,
    *,
    quantized_linears: Optional[Mapping[str, torch.nn.Module]] = None,
    hook_targets: Optional[Mapping[str, torch.nn.Module]] = None,
    shard_specs: Optional[Mapping[str, object]] = None,
  ) -> int:
    """Register a reference-recomputing forward hook on quantized linears.

    :param model: The already quantized module.
    :param refs: Output of :meth:`capture_references`; defaults to the
        references captured by this instance.
    :param quantized_linears: Runtime layers verified by the backend. For these
        layers, skip generic weight reconstruction and only compare outputs.
    :param hook_targets: Private auto-precision path; registers the hook that
        owns ``name`` on another module, for example the inner ``linear`` of a
        native TP wrapper, while the reference and statistic key stay
        wrapper-qualified.
    :param shard_specs: Private auto-precision path; legacy local-shard
        ``ShardSpec`` per key. Those hooks measure only the rank-local columns
        the layer really multiplied and narrow gathered outputs back first.
    :returns: Number of hooks installed.
    """
    if not self.enabled:
      return 0
    references = self._refs if refs is None else refs
    if not references:
      return 0
    self.model_name = model.__class__.__name__
    installed = 0
    linears = model.named_modules() if quantized_linears is None else quantized_linears.items()
    for name, module in linears:
      if name not in references:
        continue
      if quantized_linears is None and not _is_quantized_linear(module):
        continue
      ref_w, ref_b = references[name]
      if self.config.keep_refs_on_gpu:
        # Pick the layer's own device: dense ``weight`` (TorchAO/FP8), packed
        # ``weight_packed`` (MXFP4) or ``qweight`` (SVDQ). Falling back to cuda
        # unconditionally breaks CPU models and multi-GPU placements.
        device = None
        for attr in ("weight", "weight_packed", "qweight"):
          candidate = getattr(module, attr, None)
          device = getattr(candidate, "device", None)
          if device is not None:
            break
        device = device or torch.device("cuda")
        ref_w = ref_w.to(device)
        ref_b = None if ref_b is None else ref_b.to(device)
      target = module if hook_targets is None else hook_targets.get(name, module)
      shard_spec = None if shard_specs is None else shard_specs.get(name)
      hook = (self._make_hook(name, ref_w, ref_b) if shard_spec is None else self._make_shard_hook(
        name, ref_w, ref_b, shard_spec))
      self._hooks.append(target.register_forward_hook(hook, with_kwargs=True))
      self._sentinel = name
      installed += 1
      if quantized_linears is None:
        self._record_weight_error(name, references, module)
    if installed and self not in _INSTANCES:
      _INSTANCES.append(self)
    logger.info(f"[observer] attached {installed} hooks on {model.__class__.__name__} "
                f"(diag mode, +1.5~2x forward cost)")
    return installed

  # -- statistics ------------------------------------------------------------

  def _observe_local(self, key: str, value: torch.Tensor, output: torch.Tensor, ref_weight,
                     ref_bias) -> None:
    """Accumulate one reference-versus-quantized comparison for ``key``."""

    if not isinstance(output, torch.Tensor) or not isinstance(value, torch.Tensor):
      return
    x = value.detach()
    # Attention / FFN linears see [B, S, D] and packed varlen inputs; both
    # the reference GEMM and the statistics work on any leading shape.
    weight = ref_weight
    if not self.config.keep_refs_on_gpu:
      weight = weight.to(x.device)
    bias = None if ref_bias is None else ref_bias.to(x.device)
    with torch.no_grad():
      y_ref = torch.nn.functional.linear(x.to(torch.bfloat16), weight, bias)
      y_out = output.detach().float()
      diff = y_out - y_ref.float()
      xf = x.float().reshape(-1, x.shape[-1])
      amax_tok = xf.abs().amax(dim=-1)
      mean_tok = xf.abs().mean(dim=-1).clamp_min(1e-8)
      self._accumulate(
        key, {
          "n": diff.numel(),
          "sse": float((diff * diff).sum()),
          "sref": float((y_ref.float() ** 2).sum()),
          "dot": float((y_out * y_ref.float()).sum()),
          "nyq": float((y_out ** 2).sum()),
          "nyref": float((y_ref.float() ** 2).sum()),
          "out_amax": float(y_ref.float().abs().max()),
          "in_outlier": float((amax_tok / mean_tok).mean()),
        })
    if key == self._sentinel and self.config.max_steps > 0:
      self._steps += 1
      if self._steps - self._last_dump_step >= self.config.max_steps:
        self.dump()

  def _make_hook(self, key: str, ref_weight, ref_bias):

    def hook(module, inputs, kwargs, output):
      value = inputs[0] if inputs else kwargs.get("x", kwargs.get("input"))
      self._observe_local(key, value, output, ref_weight, ref_bias)
      return None

    return hook

  def _make_shard_hook(self, key: str, ref_weight, ref_bias, spec):
    """Private auto-precision hook for legacy rank-local TP shard layers.

    The replaced layer performs its own collectives, so the measurement reproduces the production
    local-input slicing and local-output view before comparing. Only additive column statistics are
    measurable this way; ``auto_precision`` fails row-wise shards closed before attaching.
    """

    def hook(module, inputs, kwargs, output):
      del module
      value = inputs[0] if inputs else kwargs.get("x", kwargs.get("input"))
      if not isinstance(value, torch.Tensor):
        return None
      local_x, local_out = _local_shard_measurement(spec, value, output, ref_weight)
      self._observe_local(key, local_x, local_out, ref_weight, ref_bias)
      return None

    return hook

  def _accumulate(self, key: str, entry: dict, w_rel_err=None) -> None:
    row = self._stats.setdefault(
      key, {
        "n": 0,
        "sse": 0.0,
        "sref": 0.0,
        "dot": 0.0,
        "nyq": 0.0,
        "nyref": 0.0,
        "out_amax": 0.0,
        "in_outlier_sum": 0.0,
        "in_calls": 0,
        "w_rel_err": w_rel_err,
      })
    row["n"] += entry["n"]
    row["sse"] += entry["sse"]
    row["sref"] += entry["sref"]
    row["dot"] += entry["dot"]
    row["nyq"] += entry["nyq"]
    row["nyref"] += entry["nyref"]
    row["out_amax"] = max(row["out_amax"], entry["out_amax"])
    row["in_outlier_sum"] += entry["in_outlier"]
    row["in_calls"] += 1

  def _record_weight_error(self, name: str, references: dict, module) -> None:
    """Measure the weight-only quantization error once, when possible."""
    w_rel = None
    with torch.no_grad():
      w_ref = references[name][0].to(torch.float32)
      try:
        w_q = _dequantized_weight(module)
        if w_q is not None:
          w_q = w_q.to(torch.float32).cpu()
          w_rel = float((w_q - w_ref).norm() / w_ref.norm().clamp_min(1e-12))
      except (RuntimeError, AttributeError):
        w_rel = None
    self._accumulate(
      name, {
        "n": 0,
        "sse": 0.0,
        "sref": 0.0,
        "dot": 0.0,
        "nyq": 0.0,
        "nyref": 0.0,
        "out_amax": 0.0,
        "in_outlier": 0.0,
      }, w_rel)

  # -- output ----------------------------------------------------------------

  def rows(self) -> List[dict]:
    """Build the per-layer statistics rows.

    :returns: Rows sorted by descending relative error.
    """
    rows = []
    for name, row in self._stats.items():
      if row["sref"] <= 0 or row["n"] <= 0:
        continue
      denom = (row["nyq"] ** 0.5) * (row["nyref"] ** 0.5)
      rows.append({
        "model":
        self.model_name,
        "name":
        name,
        "rel_err": (row["sse"] / row["sref"]) ** 0.5,
        "cos":
        row["dot"] / denom if denom > 0 else 0.0,
        "out_amax":
        row["out_amax"],
        "in_outlier": (row["in_outlier_sum"] / row["in_calls"] if row["in_calls"] else 0.0),
        "w_rel_err":
        row["w_rel_err"],
        "n":
        row["n"],
      })
    rows.sort(key=lambda item: item["rel_err"], reverse=True)
    return rows

  def dump(self, path: Optional[str] = None) -> Optional[str]:
    """Write the aggregated per-layer statistics as JSON.

    In multi-rank runs (``torch.distributed`` initialized with world size > 1) each rank
    writes ``<stem>.rank<rank><ext>`` so ranks never overwrite one another. The write is
    atomic (temp file + ``os.replace``) and missing parent directories are created.

    :param path: Target file; defaults to the config path, else
        ``./quant_observer.json``.
    :returns: Absolute path actually written (with ``.rank<rank>`` inserted when
        world size > 1), or None when there is nothing to write.
    """
    rows = self.rows()
    if not rows:
      return None
    target = path or self.config.json_path or os.path.abspath("quant_observer.json")
    if torch.distributed.is_available() and torch.distributed.is_initialized() and (
        torch.distributed.get_world_size() > 1):
      root, ext = os.path.splitext(target)
      target = f"{root}.rank{torch.distributed.get_rank()}{ext or '.json'}"
    abs_target = os.path.abspath(target)
    parent_dir = os.path.dirname(abs_target)
    os.makedirs(parent_dir, exist_ok=True)
    tmp_name = None
    try:
      with tempfile.NamedTemporaryFile(mode="w",
                                       encoding="utf-8",
                                       dir=parent_dir,
                                       prefix=".obs_",
                                       suffix=".tmp",
                                       delete=False) as handle:
        tmp_name = handle.name
        json.dump(rows, handle, indent=2)
      os.replace(tmp_name, abs_target)
    finally:
      if tmp_name is not None and os.path.exists(tmp_name):
        os.remove(tmp_name)
    self._dumped = True
    self._last_dump_step = self._steps
    logger.info(f"[observer] wrote {len(rows)} layer stats to {abs_target}")
    return abs_target

  def has_samples(self) -> bool:
    """:returns: True when at least one layer produced a reference sample."""
    return any(row["sref"] > 0 for row in self._stats.values())

  def error_stats(self) -> dict[str, dict[str, float]]:
    """Return raw error accumulators for layers with observed activation samples.

    :returns: Mapping from layer name to ``{"sse", "sref"}``.
    """
    stats = {}
    for name, row in self._stats.items():
      if row["n"] <= 0 or row["sref"] <= 0:
        continue
      stats[name] = {"sse": float(row["sse"]), "sref": float(row["sref"])}
    return stats

  def detach(self, *, clear_refs: bool = True) -> None:
    """Remove observer hooks and stop future dumps; safe to call more than once.

    :param clear_refs: Whether to release the captured bf16 reference weights.
    """
    for handle in self._hooks:
      handle.remove()
    self._hooks.clear()
    self._closed = True
    self.enabled = False
    if clear_refs:
      self._refs = {}
    if self in _INSTANCES:
      _INSTANCES.remove(self)


_INSTANCES: List[QuantizeObserver] = []


def _atexit_dump() -> None:
  """Dump observers that still have samples newer than their last write."""
  for observer in list(_INSTANCES):
    # pylint: disable=protected-access
    if observer._closed or not observer.has_samples():
      continue
    if observer._dumped and observer._steps <= observer._last_dump_step:
      continue
    try:
      observer.dump()
    except Exception as exc:
      # Exit handlers must log failures instead of printing raw tracebacks or
      # skipping the remaining observers.
      logger.error(f"[observer] failed to dump layer stats at exit for "
                   f"{observer.model_name or 'observer'}: {exc}")


atexit.register(_atexit_dump)
