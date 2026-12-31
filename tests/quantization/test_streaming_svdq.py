"""PR-SVDQ-2: streaming SVDQ dynamic quantization, journal plumbing and loader contracts.

Most cases here run on CPU: target-spec derivation, layer selection, single-layer and
component-level ``state_dict()`` parity, journal digest plumbing and the streaming SVDQ loader are
device-independent. End-to-end TP1/TP2 conversion with real SM120 kernels lives in
``test_streaming_svdq_tp.py``.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping

import pytest
import torch
from torch import nn

from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.native_select import select_svdq_targets, svdq_candidate_regions
from cache_dit.quantization.serialization import (
  _build_component_shell,
  _class_ref,
  _load_component_config,
  component_checkpoint_dir,
  load_quantized_component,
  load_quantized_pipeline_components,
)
from cache_dit.quantization.streaming.binding import LinearJob, SourceWeightIndex, build_binding
from cache_dit.quantization.streaming.geometry import local_linear_shape
from cache_dit.quantization.streaming.journal import StreamingJournal, tensor_nbytes
from cache_dit.quantization.streaming.runner import (
  ResourceMonitor,
  SourceReader,
  _convert_one_component,
  _phase_e0_colwise_check,
  _reduce_svdq_colwise_spans,
  _storage_target_specs,
  _svdq_quantized_module,
  _validate_streaming_config,
)
from cache_dit.quantization.streaming.support import (
  SVDQ_PTQ_STREAMING_REASON,
  streaming_quant_supported,
  svdq_streaming_dq_supported,
  svdq_streaming_ptq_supported,
)
from cache_dit.quantization.streaming.svdq import (
  SvdqJobContext,
  build_svdq_layer_entry,
  colwise_spans_digest,
  local_svdq_colwise_weight_span,
  quantize_svdq_local_linear,
  svdq_colwise_span_spec,
  svdq_entry_structural_view,
)
from cache_dit.quantization.svdquant.ptq import SVDQPTQContext
from cache_dit.quantization.svdquant.quantizer import compute_local_weight_span
from cache_dit.distributed.tensor_parallel.layers import RowParallelLinear, TensorParallelLinear
from cache_dit.distributed.tensor_parallel.plans import ActivationLayout, LinearShardSpec
from tests.quantization._streaming_toy import StreamingToyTransformer

REPO_ROOT = Path(__file__).resolve().parents[2]

CANONICAL_DQ_TYPES = (
  "svdq_int4_r32_dq",
  "svdq_nvfp4_r32_dq",
  "svdq_fp8_r32_dq",
  "svdq_w4a8_r32_dq",
  "svdq_w6a6_r32_dq",
  "svdq_w1a4_r32_dq",
  "svdq_w2a4_r32_dq",
  "svdq_w3a4_r32_dq",
)
ALIAS_DQ_TYPES = ("svdq_w8a8_r32_dq", "svdq_fp6_r32_dq")
ALL_DQ_TYPES = CANONICAL_DQ_TYPES + ALIAS_DQ_TYPES
TOY_DIM = 64
TOY_HIDDEN = 128


def _svdq_config(quant_type: str, **overrides) -> QuantizeConfig:
  fields = {
    "backend": "cache_dit",
    "quant_type": quant_type,
    "regional_quantize": False,
  }
  fields.update(overrides)
  return QuantizeConfig(**fields)


def _toy_model(seed: int = 11) -> StreamingToyTransformer:
  torch.manual_seed(seed)
  model = StreamingToyTransformer(dim=TOY_DIM, hidden=TOY_HIDDEN, num_layers=1,
                                  heads=2).to(torch.bfloat16).eval()
  with torch.no_grad():
    for parameter in model.parameters():
      parameter.copy_(torch.randn_like(parameter) * 0.25)
  return model


def _write_source_model(root: Path) -> StreamingToyTransformer:
  from safetensors.torch import save_file

  component = root / "transformer"
  component.mkdir(parents=True, exist_ok=True)
  model = _toy_model()
  state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
  save_file(state,
            str(component / "diffusion_pytorch_model.safetensors"),
            metadata={"format": "pt"})
  model.save_config(str(component))
  (root / "model_index.json").write_text(
    json.dumps({
      "_class_name": "StreamingToyPipeline",
      "transformer": ["tests.quantization._streaming_toy", "StreamingToyTransformer"],
    }),
    encoding="utf-8",
  )
  return model


def _meta_shell() -> StreamingToyTransformer:
  with torch.device("meta"):
    shell = StreamingToyTransformer(dim=TOY_DIM, hidden=TOY_HIDDEN, num_layers=1, heads=2)
  return shell.to(dtype=torch.bfloat16)


def _online_reference_state(model: nn.Module, config: QuantizeConfig) -> dict[str, torch.Tensor]:
  """Return the online ``state_dict()`` the streaming run must match byte for byte.

  ``int4``/``nvfp4`` resolve their module dtype from the quantization device, so this CPU harness
  passes the BF16 dtype a CUDA run resolves to; every other family takes the BF16 source dtype
  from the layer itself.
  """

  precision = config.get_svdq_precision()
  kwargs = config.get_svdq_kwargs()
  if precision not in ("int4", "nvfp4"):
    import cache_dit

    return cache_dit.quantize(model, config).state_dict()
  from cache_dit.quantization.svdquant.quantizer import _quantize_from_activation_span

  state: dict[str, torch.Tensor] = {}
  for name in SVDQPTQContext.from_config(model, config).candidate_layer_names:
    layer = model.get_submodule(name)
    module = _quantize_from_activation_span(
      layer,
      None,
      quant_type=config.quant_type,
      rank=config.get_svdq_rank(),
      smooth_strategy=kwargs["smooth_strategy"],
      precision=precision,
      torch_dtype=torch.bfloat16,
      device=torch.device("cpu"),
      calibrate_precision=kwargs["calibrate_precision"],
      runtime_kernel=kwargs["runtime_kernel"],
      lora_layout=kwargs["lora_layout"],
      svd_refine_iters=kwargs["svd_refine_iters"],
      colwise_tp_group=None,
    )
    for key, value in module.state_dict().items():
      state[f"{name}.{key}"] = value.detach()
  return state


def _stream_convert_component(tmp_path: Path,
                              config: QuantizeConfig,
                              *,
                              shard_size: int = 2048) -> tuple[Path, dict]:
  """Run one bounded conversion pass on CPU and return the component directory plus stats."""

  root = tmp_path / "model"
  _write_source_model(root)
  component_dir = root / "cache_dit_quant" / "transformer"
  component_dir.mkdir(parents=True, exist_ok=True)
  cls = StreamingToyTransformer
  component_config = _load_component_config(cls, root / "transformer" / "config.json")
  shell = _build_component_shell(cls, component_config).to(dtype=torch.bfloat16)
  source_index = SourceWeightIndex.load(root / "transformer")
  binding = build_binding(
    component="transformer",
    shell=shell,
    config=config,
    source_index=source_index,
    tp_plan=None,
    tp_size=1,
    tp_rank=0,
    torch_dtype=torch.bfloat16,
  )
  spans, digests, _stats = _reduce_svdq_colwise_spans(
    bindings={"transformer": binding},
    component_names=["transformer"],
    source_indexes={"transformer": source_index},
    device=torch.device("cpu"),
    colwise_tp_group=None,
  )
  context = SvdqJobContext(config=config, weight_spans=spans, colwise_tp_group=None)
  stats = _convert_one_component(
    component="transformer",
    component_dir=component_dir,
    shell=shell,
    class_ref=_class_ref(cls),
    component_config=component_config,
    config=config,
    binding=binding,
    source_index=source_index,
    state={
      "journal": None,
      "existing_keys": set(),
      "completed": False,
      "existing_output_bytes": 0,
      "adopted_files": 0,
    },
    device=torch.device("cpu"),
    shard_size_bytes=shard_size,
    journal_tp_size=1,
    journal_tp_rank=0,
    resume=False,
    monitor=ResourceMonitor(torch.device("cpu")),
    rank=0,
    resume_check_seconds=0.0,
    svdq_context=context,
    colwise_spans_sha256=digests["transformer"],
  )
  return component_dir, stats


# Shared predicates and gates


def test_streaming_support_predicate_matrix() -> None:
  """Every SVDQ DQ family streams; streaming SVDQ PTQ fails closed with a clear reason."""

  for quant_type in ALL_DQ_TYPES:
    config = _svdq_config(quant_type)
    assert streaming_quant_supported(config) == (True, ""), quant_type
  for quant_type in ("float8_per_row", "float8_weight_only", "nvfp4", "nvfp4_weight_only"):
    assert streaming_quant_supported(_svdq_config(quant_type)) == (True, ""), quant_type
  for quant_type in CANONICAL_DQ_TYPES:
    ptq_type = quant_type.removesuffix("_dq")
    # A PTQ config only exists with a calibration callback until calibration sidecars land.
    config = _svdq_config(ptq_type,
                          calibrate_fn=lambda **kwargs: None,
                          serialize_to=f"/tmp/svdq_ptq/{ptq_type}.safetensors")
    supported, reason = streaming_quant_supported(config)
    assert supported is False
    assert reason == SVDQ_PTQ_STREAMING_REASON
    assert svdq_streaming_ptq_supported(config)[0] is False
  few_shot = _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"smooth_strategy": "few_shot"})
  assert svdq_streaming_dq_supported(few_shot)[0] is False
  assert "few_shot" in svdq_streaming_dq_supported(few_shot)[1]
  fused = _svdq_config("svdq_fp8_r32_dq", svdq_kwargs={"fused_mlp": True})
  assert svdq_streaming_dq_supported(fused)[0] is False
  assert svdq_streaming_dq_supported(_svdq_config("svdq_int4_r32_dq"))[0] is True
  assert streaming_quant_supported(_svdq_config("mxfp4_weight_only"))[0] is False


def test_validate_streaming_config_accepts_svdq_dq_and_rejects_ptq() -> None:
  """The runner gate agrees with the shared predicate for SVDQ DQ and PTQ."""

  _validate_streaming_config(_svdq_config("svdq_w2a4_r64_dq"))
  with pytest.raises(ValueError, match="calibration_spans_path"):
    _validate_streaming_config(
      _svdq_config("svdq_w2a4_r64",
                   calibrate_fn=lambda **kwargs: None,
                   serialize_to="/tmp/svdq_ptq/svdq_w2a4_r64.safetensors"))
  with pytest.raises(ValueError, match="auto_precision"):
    _validate_streaming_config(
      _svdq_config("svdq_int4_r32_dq",
                   auto_precision={
                     "high_quant_type": "bf16",
                     "calibration_fn": lambda *args, **kwargs: None,
                   }))


# Layer selection equivalence


def test_select_svdq_targets_matches_online_candidates() -> None:
  """Streaming and online selection agree on every candidate-planning rule."""

  module = _toy_model()
  cases = [
    _svdq_config("svdq_int4_r32_dq"),
    _svdq_config("svdq_w2a4_r64_dq", exclude_layers=["to_k", "mlp"]),
    _svdq_config("svdq_w2a4_r64_dq", filter_fn=lambda m, module, name: "attn" in name),
    _svdq_config("svdq_int4_r32_dq", regional_quantize=True, repeated_blocks=["StreamingToyBlock"]),
  ]
  for config in cases:
    context = SVDQPTQContext.from_config(module, config)
    assert set(select_svdq_targets(module, config)) == set(context.candidate_layer_names)
  # Skip reasons stay identical too: the offline run never resurrects an excluded layer.
  excluded = _svdq_config("svdq_w2a4_r64_dq", exclude_layers=["to_k", "mlp"])
  context = SVDQPTQContext.from_config(module, excluded)
  assert any("excluded by exclude_layers" in reason for reason in context.skipped_reasons)
  assert set(select_svdq_targets(module, excluded)) == set(context.candidate_layer_names)
  assert "blocks.0.attn.to_k" not in select_svdq_targets(module, excluded)
  declared = _toy_model()
  from cache_dit.utils import declare_repeated_blocks

  declared._repeated_blocks = ["StreamingToyBlock"]
  regional = _svdq_config("svdq_int4_r32_dq",
                          regional_quantize=True,
                          repeated_blocks=["StreamingToyBlock"])
  assert set(select_svdq_targets(declared, regional)) == set(
    SVDQPTQContext.from_config(declared, regional).candidate_layer_names)
  assert "proj_in" not in select_svdq_targets(declared, regional)
  del declare_repeated_blocks


def test_select_svdq_targets_on_meta_shell_matches_online_names(tmp_path: Path) -> None:
  """Selection on a meta shell sees exactly the online candidate set."""

  module = _toy_model()
  config = _svdq_config("svdq_int4_r32_dq")
  assert set(select_svdq_targets(_meta_shell(), config)) == set(
    SVDQPTQContext.from_config(module, config).candidate_layer_names)


# Meta target specs and single-layer parity


@pytest.mark.parametrize("quant_type", ALL_DQ_TYPES)
def test_svdq_layer_entry_specs_match_quantized_module(quant_type: str) -> None:
  """The recorded target layout equals the real runtime module's ``state_dict()`` layout."""

  from cache_dit.quantization.svdquant.ptq import _build_local_svdq_module
  from cache_dit.quantization.svdquant.ptq import _svdq_local_linear_type

  config = _svdq_config(quant_type)
  kwargs = config.get_svdq_kwargs()
  precision = config.get_svdq_precision()
  for bias in (True, False):
    entry = build_svdq_layer_entry(
      quant_type=quant_type,
      svdq_kwargs=kwargs,
      in_features=TOY_DIM,
      out_features=TOY_HIDDEN,
      bias=bias,
      torch_dtype=torch.bfloat16,
    )
    module = _build_local_svdq_module(
      linear_type=_svdq_local_linear_type(precision),
      precision=precision,
      in_features=TOY_DIM,
      out_features=TOY_HIDDEN,
      rank=config.get_svdq_rank(),
      bias=bias,
      torch_dtype=torch.bfloat16,
      device=torch.device("cpu"),
      svdq_kwargs=kwargs,
    )
    parameters = set(dict(module.named_parameters()))
    state = module.state_dict()
    assert set(entry["buffers"]) == set(state)
    if not bias:
      assert "bias" not in entry["buffers"]
    for name, tensor in state.items():
      spec = entry["buffers"][name]
      assert spec["shape"] == list(tensor.shape), (quant_type, name)
      assert spec["dtype"] == str(tensor.dtype), (quant_type, name)
      assert spec["kind"] == ("parameter" if name in parameters else "buffer"), (quant_type, name)


@pytest.mark.parametrize("quant_type", ALL_DQ_TYPES)
@pytest.mark.parametrize("smooth", ("identity", "weight", "weight_inv"))
def test_streaming_single_layer_matches_online_entry(quant_type: str, smooth: str) -> None:
  """One streaming layer is byte-identical to the online single-layer entry."""

  from cache_dit.quantization.svdquant.quantizer import _quantize_from_activation_span
  from cache_dit.quantization.svdquant.w6a6 import SVDQW6A6Linear, _quantize_svdq_w6a6
  from cache_dit.quantization.svdquant.wNa4 import _quantize_svdq_wNa4
  from cache_dit.quantization.svdquant.wNa8 import (
    SVDQW4A8Linear,
    SVDQW8A8Linear,
    _quantize_svdq_w4a8,
    _quantize_svdq_w8a8,
  )

  config = _svdq_config(quant_type, svdq_kwargs={"smooth_strategy": smooth})
  kwargs = config.get_svdq_kwargs()
  precision = config.get_svdq_precision()
  rank = config.get_svdq_rank()
  entry = build_svdq_layer_entry(
    quant_type=quant_type,
    svdq_kwargs=kwargs,
    in_features=TOY_DIM,
    out_features=TOY_HIDDEN,
    bias=True,
    torch_dtype=torch.bfloat16,
  )
  streaming = quantize_svdq_local_linear(_toy_linear(1234),
                                         entry=entry,
                                         device=torch.device("cpu"),
                                         torch_dtype=torch.bfloat16)
  reference_linear = _toy_linear(1234)
  if precision in ("int4", "nvfp4"):
    reference = _quantize_from_activation_span(
      reference_linear,
      None,
      quant_type=quant_type,
      rank=rank,
      smooth_strategy=smooth,
      precision=precision,
      torch_dtype=torch.bfloat16,
      device=torch.device("cpu"),
      calibrate_precision=kwargs["calibrate_precision"],
      runtime_kernel=kwargs["runtime_kernel"],
      lora_layout=kwargs["lora_layout"],
      svd_refine_iters=kwargs["svd_refine_iters"],
    )
  elif precision == "fp8":
    reference = _quantize_svdq_w8a8(reference_linear,
                                    None,
                                    rank=rank,
                                    smooth_strategy=smooth,
                                    torch_dtype=torch.bfloat16,
                                    device=torch.device("cpu"),
                                    calibrate_precision=kwargs["calibrate_precision"],
                                    linear_cls=SVDQW8A8Linear)
  elif precision == "w4a8":
    reference = _quantize_svdq_w4a8(reference_linear,
                                    None,
                                    rank=rank,
                                    smooth_strategy=smooth,
                                    torch_dtype=torch.bfloat16,
                                    device=torch.device("cpu"),
                                    calibrate_precision=kwargs["calibrate_precision"],
                                    linear_cls=SVDQW4A8Linear)
  elif precision in ("w6a6", "fp6"):
    reference = _quantize_svdq_w6a6(reference_linear,
                                    None,
                                    rank=rank,
                                    smooth_strategy=smooth,
                                    torch_dtype=torch.bfloat16,
                                    device=torch.device("cpu"),
                                    calibrate_precision=kwargs["calibrate_precision"],
                                    linear_cls=SVDQW6A6Linear)
  else:
    reference = _quantize_svdq_wNa4(
      reference_linear,
      {
        "w1a4": 1,
        "w2a4": 2,
        "w3a4": 3
      }[precision],
      None,
      rank=rank,
      smooth_strategy=smooth,
      torch_dtype=torch.bfloat16,
      device=torch.device("cpu"),
      calibrate_precision=kwargs["calibrate_precision"],
      stages=int(kwargs["packed_a4_stages"]),
      inner_group=int(kwargs["packed_a4_inner_group"]),
    )
  assert type(streaming) is type(reference)
  streaming_state = streaming.state_dict()
  reference_state = reference.state_dict()
  assert set(streaming_state) == set(reference_state)
  for name, tensor in streaming_state.items():
    assert torch.equal(tensor, reference_state[name]), (quant_type, smooth, name)


def _toy_linear(seed: int) -> nn.Linear:
  """Build one deterministic BF16 source linear shared by both quantization paths."""

  generator = torch.Generator(device="cpu").manual_seed(seed)
  linear = nn.Linear(TOY_DIM, TOY_HIDDEN, bias=True, dtype=torch.bfloat16)
  with torch.no_grad():
    linear.weight.copy_(torch.randn(TOY_HIDDEN, TOY_DIM, generator=generator, dtype=torch.bfloat16))
    linear.bias.copy_(torch.randn(TOY_HIDDEN, generator=generator, dtype=torch.bfloat16))
  return linear


# Component round trip, manifest provenance and loader contracts


@pytest.mark.parametrize("quant_type", ALL_DQ_TYPES)
def test_streaming_svdq_component_state_parity_and_manifest(tmp_path: Path,
                                                            quant_type: str) -> None:
  """A streamed component reloads into the online local modules byte for byte."""

  config = _svdq_config(quant_type, svdq_kwargs={"smooth_strategy": "weight"})
  component_dir, stats = _stream_convert_component(tmp_path, config)
  manifest = json.loads((component_dir / "component_manifest.json").read_text())
  block = manifest["svdq"]
  assert block["format_version"] == 1
  assert block["tp_mode"] == "none" and block["tp_size"] == 1
  assert block["quant_type"] == quant_type
  assert block["sidecar_sha256"] is None
  assert len(block["colwise_spans_sha256"]) == 64
  assert list(manifest["quantized_layers"]) == list(block["layers"])
  assert manifest["streaming"]["digests"]["colwise_spans"] == block["colwise_spans_sha256"]
  assert manifest["streaming"]["digests"]["sidecar"] is None
  assert stats["colwise_weight_span_source_bytes"] == 0
  assert stats["svdq_quantized_payload_bytes"] > 0
  assert 0 < stats["svdq_source_weight_bytes"] < stats["rank_local_source_bytes"]
  assert stats["weight_ratio_scope"].startswith("rank-local logical weight matrices")
  # The manifest records the device the conversion actually quantized on, not the requested
  # `quantize_device` spelling.
  assert block["resolved_svdq_kwargs"]["quantize_device"] == "cpu"
  assert "global_in_features" not in block["layers"][next(iter(block["layers"]))]
  for entry in block["layers"].values():
    assert entry["serialize_prefix"] == entry["serialize_prefix"].lower()
    assert entry["packed_layout_id"].startswith("svdq_")
    assert entry["source_bias_features"] == entry["local_out_features"]
    assert entry["shard_mode"] == "replicate"
    assert "bias" in entry["buffers"]
    # Every layer repeats the component's resolved kwargs, including the recorded device.
    assert entry["resolved_svdq_kwargs"] == block["resolved_svdq_kwargs"]
    assert entry["resolved_svdq_kwargs"]["quantize_device"] == "cpu"
  loaded = load_quantized_component(_meta_shell(), component_dir, device=torch.device("cpu"))
  layers = list(loaded._svdq_quantized_layers)
  assert set(layers) == set(block["layers"])
  reference = _online_reference_state(_toy_model(), config)
  loaded_state = loaded.state_dict()
  compared = 0
  for layer in layers:
    prefix = f"{layer}."
    got = {key: value for key, value in loaded_state.items() if key.startswith(prefix)}
    want = {key: value for key, value in reference.items() if key.startswith(prefix)}
    assert set(got) == set(want), layer
    for key, value in got.items():
      compared += 1
      assert value.shape == want[key].shape and value.dtype == want[key].dtype
      assert torch.equal(value, want[key]), (quant_type, key)
  assert compared == sum(len(block["layers"][layer]["buffers"]) for layer in layers)
  assert loaded._svdq_streaming == {
    "tp_mode": "none",
    "tp_size": 1,
    "tp_rank": 0,
    "colwise_spans_sha256": block["colwise_spans_sha256"],
  }
  assert isinstance(getattr(loaded, "_quantize_config", None), QuantizeConfig)
  assert loaded._quantize_config.quant_type == config.quant_type
  assert loaded._quantize_config.get_svdq_kwargs()["smooth_strategy"] == "weight"


@pytest.mark.parametrize("quant_type", ("svdq_int4_r64_dq", "svdq_w3a4_r0_dq"))
def test_streaming_svdq_identity_smooth_and_rank_zero(tmp_path: Path, quant_type: str) -> None:
  """Identity smoothing records an empty span list and rank 0 stores zero-element tensors."""

  config = _svdq_config(quant_type)
  component_dir, stats = _stream_convert_component(tmp_path, config)
  manifest = json.loads((component_dir / "component_manifest.json").read_text())
  block = manifest["svdq"]
  assert block["colwise_spans_sha256"] == colwise_spans_digest("transformer", [])
  index = json.loads((component_dir / manifest["streaming"]["index"]).read_text())
  if quant_type.endswith("r0_dq"):
    zero_keys = [
      key for key, meta in index["tensors"].items() if 0 in [int(dim) for dim in meta["shape"]]
    ]
    assert zero_keys
    assert all(index["tensors"][key]["bytes"] == 0 for key in zero_keys)
  loaded = load_quantized_component(_meta_shell(), component_dir, device=torch.device("cpu"))
  assert getattr(loaded, "_is_quantized", False) is True
  assert loaded._svdq_kwargs["smooth_strategy"] == "identity"
  for layer in loaded._svdq_quantized_layers:
    module = loaded.get_submodule(layer)
    if not hasattr(module, "_identity_smooth"):
      continue
    smooth = module.smooth_factor[:module.in_features]
    assert bool(module._identity_smooth) == bool(torch.equal(smooth, torch.ones_like(smooth)))
  assert stats["quantized_layers"] == 8


def test_streaming_svdq_loader_preflight_rejects_tampered_manifest(tmp_path: Path) -> None:
  """Manifest, layout and provenance preflight fails closed before the shell is touched.

  Per-tensor shapes and SHA-256 digests are verified while each tensor streams, so this test
  covers the metadata that must be rejected up front: format version, buffer layout, padded
  widths, checkpoint prefix, quant type, TP mode, the per-layer provenance fields the loader
  would otherwise recompute, the streaming-unsupported kwargs no valid conversion records and the
  per-layer kwargs that must repeat the component's resolved kwargs. Every rejected load leaves
  the shell module classes untouched.
  """

  config = _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  component_dir, _stats = _stream_convert_component(tmp_path, config)
  manifest_path = component_dir / "component_manifest.json"
  original = json.loads(manifest_path.read_text())
  first_layer = next(iter(original["svdq"]["layers"]))
  shell = _meta_shell()
  shell_types = {name: type(module).__name__ for name, module in shell.named_modules()}

  def attempt(mutate) -> None:
    payload = json.loads(json.dumps(original))
    mutate(payload)
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    try:
      with pytest.raises(ValueError):
        load_quantized_component(shell, component_dir, device=torch.device("cpu"))
      assert {name: type(module).__name__ for name, module in shell.named_modules()} == shell_types
    finally:
      manifest_path.write_text(json.dumps(original), encoding="utf-8")

  attempt(lambda payload: payload["svdq"].update({"format_version": 2}))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer]["buffers"]["qweight"].update(
    {"shape": [999, 999]}))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer]["buffers"].pop("wscales"))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer]["buffers"]["qweight"].update(
    {"dtype": "torch.float32"}))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer].update({"padded_in_features": 7}))
  attempt(
    lambda payload: payload["svdq"]["layers"][first_layer].update({"serialize_prefix": "wrong"}))
  attempt(lambda payload: payload["svdq"].update({"canonical_precision": "w6a6"}))
  attempt(lambda payload: payload["svdq"].update({"tp_mode": "native"}))
  attempt(
    lambda payload: payload["quantized_layers"].reverse() or payload["quantized_layers"].pop())
  attempt(lambda payload: payload.update({"svdq": None}))
  # Provenance fields the loader would otherwise recompute instead of validating.
  attempt(lambda payload: payload["svdq"]["layers"][first_layer].update({"weight_bits": 8}))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer].update({"rank": 64}))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer].update({"packed_a4_stages": 3}))
  attempt(
    lambda payload: payload["svdq"]["layers"][first_layer].update({"packed_a4_inner_group": 8}))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer].update({"packed_layout_id": "x"}))
  attempt(
    lambda payload: payload["svdq"]["layers"][first_layer].update({"source_bias_features": 3}))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer].update({"shard_mode": "col"}))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer].pop("shard_mode"))
  attempt(lambda payload: payload["svdq"].update({"canonical_quant_type": "svdq_fp8_r32_dq"}))
  attempt(lambda payload: payload["svdq"].update({"precision_aliases": {"w8a8": "int4"}}))
  attempt(lambda payload: payload["svdq"].update({"colwise_spans_sha256": "not-a-digest"}))
  # Streaming-unsupported kwargs a valid conversion can never record.
  attempt(lambda payload: payload["svdq"]["resolved_svdq_kwargs"].update({"fused_mlp": True}))
  attempt(
    lambda payload: payload["svdq"]["resolved_svdq_kwargs"].update({"smooth_strategy": "few_shot"}))
  attempt(
    lambda payload: payload["svdq"]["resolved_svdq_kwargs"].update({"quantize_device": "tpu"}))
  # The per-layer provenance has to repeat the component's resolved kwargs.
  attempt(lambda payload: payload["svdq"]["layers"][first_layer]["resolved_svdq_kwargs"].update(
    {"smooth_strategy": "identity"}))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer].pop("resolved_svdq_kwargs"))
  # A dropped required entry field reports its name instead of a bare KeyError.
  attempt(lambda payload: payload["svdq"]["layers"][first_layer].pop("has_bias"))
  attempt(lambda payload: payload["svdq"]["layers"][first_layer].pop("buffers"))
  load_quantized_component(_meta_shell(), component_dir, device=torch.device("cpu"))


# Journal and colwise span digest plumbing


def _journal_payload(digests: dict) -> dict:
  return {
    "format_version": 1,
    "component": "transformer",
    "tp_size": 1,
    "tp_rank": 0,
    "shard_size_bytes": 64,
    "completed": False,
    "output_bytes": 0,
    "files": [],
    "digests": digests,
  }


def test_journal_optional_digest_schema(tmp_path: Path) -> None:
  """``sidecar``/``colwise_spans`` accept ``None`` or 64-hex and keep the five keys strict."""

  validate = StreamingJournal._validate_payload

  base = {
    "source": "a" * 64,
    "config": "b" * 64,
    "tp_plan": "c" * 64,
    "jobs": "d" * 64,
    "output": "",
  }
  validate(_journal_payload(dict(base)), tmp_path)
  validate(_journal_payload({**base, "sidecar": None, "colwise_spans": None}), tmp_path)
  validate(_journal_payload({**base, "sidecar": "e" * 64, "colwise_spans": "f" * 64}), tmp_path)
  for bad in ("", "z" * 64, "e" * 63, 7):
    with pytest.raises(ValueError):
      validate(_journal_payload({**base, "sidecar": bad}), tmp_path)
    with pytest.raises(ValueError):
      validate(_journal_payload({**base, "colwise_spans": bad}), tmp_path)
  with pytest.raises(ValueError):
    validate(_journal_payload({**base, "jobs": None}), tmp_path)


def test_journal_create_and_resume_carry_colwise_digests(tmp_path: Path) -> None:
  """Fresh journals record both optional digests and resume compares them with dedicated text."""

  component_dir = tmp_path / "cache_dit_quant" / "transformer"
  component_dir.mkdir(parents=True)
  digests = {
    "source": "a" * 64,
    "config": "b" * 64,
    "tp_plan": "c" * 64,
    "jobs": "d" * 64,
  }
  colwise = "1" * 64
  journal = StreamingJournal.create(
    component_dir,
    component="transformer",
    tp_size=1,
    tp_rank=0,
    shard_size_bytes=64,
    digests=digests,
    colwise_spans_digest=colwise,
  )
  assert journal.digests["sidecar"] is None
  assert journal.digests["colwise_spans"] == colwise
  loaded = StreamingJournal.load(component_dir)
  assert loaded is not None
  loaded.validate_resume(component_dir,
                         component="transformer",
                         tp_size=1,
                         tp_rank=0,
                         shard_size_bytes=64,
                         digests=digests,
                         expected_colwise_spans_digest=colwise)
  with pytest.raises(ValueError, match="Resume colwise smooth span digest mismatch"):
    loaded.validate_resume(component_dir,
                           component="transformer",
                           tp_size=1,
                           tp_rank=0,
                           shard_size_bytes=64,
                           digests=digests,
                           expected_colwise_spans_digest="2" * 64)
  with pytest.raises(ValueError, match="Resume sidecar mismatch"):
    loaded.validate_resume(component_dir,
                           component="transformer",
                           tp_size=1,
                           tp_rank=0,
                           shard_size_bytes=64,
                           digests=digests,
                           expected_colwise_spans_digest=colwise,
                           expected_sidecar_digest="3" * 64)
  with pytest.raises(ValueError, match="Resume colwise smooth span digest mismatch"):
    _phase_e0_colwise_check(component_dir, "4" * 64)
  _phase_e0_colwise_check(component_dir, colwise)
  _phase_e0_colwise_check(tmp_path / "missing", colwise)


def test_pre_optional_journal_resumes_for_native_and_svdq(tmp_path: Path) -> None:
  """A journal written before the optional digests resume cleanly with ``None`` expectations."""

  component_dir = tmp_path / "cache_dit_quant" / "transformer"
  component_dir.mkdir(parents=True)
  digests = {
    "source": "a" * 64,
    "config": "b" * 64,
    "tp_plan": "c" * 64,
    "jobs": "d" * 64,
  }
  legacy = _journal_payload({**digests, "output": ""})
  (component_dir / "streaming_journal.json").write_text(json.dumps(legacy), encoding="utf-8")
  journal = StreamingJournal.load(component_dir)
  assert journal is not None
  assert "colwise_spans" not in journal.digests
  journal.validate_resume(component_dir,
                          component="transformer",
                          tp_size=1,
                          tp_rank=0,
                          shard_size_bytes=64,
                          digests=digests)
  with pytest.raises(ValueError, match="Resume colwise smooth span digest mismatch"):
    journal.validate_resume(component_dir,
                            component="transformer",
                            tp_size=1,
                            tp_rank=0,
                            shard_size_bytes=64,
                            digests=digests,
                            expected_colwise_spans_digest="9" * 64)


# Colwise span reduction


def test_colwise_span_spec_and_reduction(tmp_path: Path) -> None:
  """Only colwise non-identity layers need a pre-reduced span, and it matches the online helper."""

  config = _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  kwargs = config.get_svdq_kwargs()
  entry = build_svdq_layer_entry(quant_type="svdq_int4_r32_dq",
                                 svdq_kwargs=kwargs,
                                 in_features=TOY_DIM,
                                 out_features=TOY_HIDDEN,
                                 bias=True,
                                 torch_dtype=torch.bfloat16)
  assert svdq_colwise_span_spec(entry, "col") == ("int4", torch.bfloat16)
  assert svdq_colwise_span_spec(entry, "row") is None
  assert svdq_colwise_span_spec(entry, "replicate") is None
  assert svdq_colwise_span_spec(None, "col") is None
  identity = _svdq_config("svdq_int4_r32_dq")
  identity_entry = build_svdq_layer_entry(quant_type="svdq_int4_r32_dq",
                                          svdq_kwargs=identity.get_svdq_kwargs(),
                                          in_features=TOY_DIM,
                                          out_features=TOY_HIDDEN,
                                          bias=True,
                                          torch_dtype=torch.bfloat16)
  assert svdq_colwise_span_spec(identity_entry, "col") is None
  packed = build_svdq_layer_entry(quant_type="svdq_w2a4_r32_dq",
                                  svdq_kwargs=kwargs,
                                  in_features=TOY_DIM,
                                  out_features=TOY_HIDDEN,
                                  bias=True,
                                  torch_dtype=torch.bfloat16)
  assert svdq_colwise_span_spec(packed, "col") == ("w2a4", torch.float32)
  structural = svdq_entry_structural_view(entry)
  assert "local_in_features" not in structural
  assert set(structural["buffers"]["qweight"]) == {"dtype", "kind"}

  root = tmp_path / "model"
  model = _write_source_model(root)
  index = SourceWeightIndex.load(root / "transformer")
  shell = _meta_shell()
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=config,
                          source_index=index,
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)
  spans, digests, stats = _reduce_svdq_colwise_spans(
    bindings={"transformer": binding},
    component_names=["transformer"],
    source_indexes={"transformer": index},
    device=torch.device("cpu"),
    colwise_tp_group=None,
  )
  # Single-rank conversion has no colwise TP group, so no layer needs a shared span.
  assert spans == {}
  assert digests["transformer"] == colwise_spans_digest("transformer", [])
  assert stats["transformer"] == {
    "source_bytes": 0,
    "layer_count": 0,
    "seconds": stats["transformer"]["seconds"]
  }
  linear_jobs = [job for job in binding.jobs if isinstance(job, LinearJob)]
  assert linear_jobs and any(job.svdq_entry is not None for job in linear_jobs)
  assert all(job.shard_mode == "replicate" for job in linear_jobs if job.svdq_entry is not None)
  # A synthetic colwise job exercises the reduction against the shared online helper.
  from dataclasses import replace

  colwise_job = replace(next(job for job in binding.jobs if job.svdq_entry is not None),
                        shard_mode="col")
  colwise_binding = replace(binding,
                            jobs=(colwise_job, ) +
                            tuple(job for job in binding.jobs if job is not colwise_job))
  spans, digests, stats = _reduce_svdq_colwise_spans(
    bindings={"transformer": colwise_binding},
    component_names=["transformer"],
    source_indexes={"transformer": index},
    device=torch.device("cpu"),
    colwise_tp_group=None,
  )
  layer = colwise_job.path
  weight = model.get_submodule(layer).weight.detach().to(torch.bfloat16)
  expected = compute_local_weight_span(weight,
                                       precision="int4",
                                       math_dtype=torch.bfloat16,
                                       colwise_tp_group=None,
                                       device=torch.device("cpu"))
  assert torch.equal(spans[("transformer", layer)], expected)
  assert digests["transformer"] == colwise_spans_digest("transformer",
                                                        [(layer, spans[("transformer", layer)])])
  assert stats["transformer"]["layer_count"] == 1
  assert stats["transformer"]["source_bytes"] > 0


def test_colwise_span_phase_single_rank_failure_keeps_original_exception(
    tmp_path: Path, monkeypatch) -> None:
  """A single-rank run has no peer to synchronize with, so its own exception propagates."""

  config = _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  root = tmp_path / "model"
  _write_source_model(root)
  index = SourceWeightIndex.load(root / "transformer")
  binding = build_binding(component="transformer",
                          shell=_meta_shell(),
                          config=config,
                          source_index=index,
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)
  colwise_job = dataclasses.replace(next(job for job in binding.jobs
                                         if isinstance(job, LinearJob) and job.svdq_entry),
                                    shard_mode="col")
  colwise_binding = dataclasses.replace(binding, jobs=(colwise_job, ))

  def _failing_read(self, key, slices):
    raise ValueError("simulated single-rank read failure")

  monkeypatch.setattr(SourceReader, "read", _failing_read)
  with pytest.raises(ValueError, match="simulated single-rank read failure"):
    _reduce_svdq_colwise_spans(
      bindings={"transformer": colwise_binding},
      component_names=["transformer"],
      source_indexes={"transformer": index},
      device=torch.device("cpu"),
      colwise_tp_group=None,
    )


# CLI gates


def _run_convert_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
  env = os.environ.copy()
  env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
  env["PYTHONDONTWRITEBYTECODE"] = "1"
  env["CUDA_VISIBLE_DEVICES"] = ""
  return subprocess.run([sys.executable, "-m", "cache_dit.convert", *args],
                        cwd=cwd,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=180)


def test_convert_cli_streaming_svdq_gates(tmp_path: Path) -> None:
  """Streaming SVDQ rejections exit with argparse status 2 and never print a traceback."""

  root = tmp_path / "model"
  root.mkdir()
  (root / "transformer").mkdir()
  (root / "model_index.json").write_text(json.dumps({
    "_class_name":
    "StreamingToyPipeline",
    "transformer": ["tests.quantization._streaming_toy", "StreamingToyTransformer"],
  }),
                                         encoding="utf-8")
  base = [str(root), "--save-dir", str(root), "--streaming"]
  few_shot = _run_convert_cli(
    base + ["--quantize-config", "svdq_int4_r32_dq", "--svdq-config", "smooth_strategy=few_shot"],
    tmp_path)
  assert few_shot.returncode == 2, few_shot.stderr
  assert "Traceback" not in few_shot.stderr
  assert "few_shot" in few_shot.stderr
  dtype = _run_convert_cli(
    base + ["--quantize-config", "svdq_int4_r32_dq", "--torch-dtype", "float16"], tmp_path)
  assert dtype.returncode == 2, dtype.stderr
  assert "Traceback" not in dtype.stderr
  assert "bfloat16" in dtype.stderr


def _stub_cli_quantization(quant_type: str, smooth_strategy: str = "activation"):
  """Return a stand-in for ``_resolve_cli_quantization`` with an arbitrary quant_type.

  The release only exposes SVDQ ``_dq`` types through ``--quantize-config``, so the streaming PTQ
  gate is unreachable from the public parameter list until calibration sidecars land. Replacing
  only the config-resolution step keeps the rest of ``_get_args`` - including every gate and its
  ``parser.error`` exit path - under test.
  """

  def _resolve(args):
    args.quantize_type = quant_type
    args.svdq_kwargs = {"smooth_strategy": smooth_strategy}
    args.quantize_fields = {"quant_type": quant_type, "backend": "cache_dit"}

  return _resolve


def test_convert_cli_rejects_streaming_svdq_ptq_before_config_construction(
    tmp_path: Path, monkeypatch, capsys) -> None:
  """Streaming PTQ reports the calibration-spans boundary cleanly, not the missing callback."""

  import argparse

  from cache_dit.quantization import converter

  parser = argparse.ArgumentParser(prog="cache-dit-convert")
  args = argparse.Namespace(streaming=True, quantize_type="svdq_int4_r32")
  with pytest.raises(SystemExit) as excinfo:
    converter._reject_streaming_svdq_ptq(args, parser)
  assert excinfo.value.code == 2
  stderr = capsys.readouterr().err
  assert "Traceback" not in stderr
  assert "_dq" in stderr and "calibration_spans_path" in stderr
  # A non-streaming SVDQ PTQ request has no calibration callback to offer either, so the same gate
  # rejects it instead of letting a later config construction raise a traceback.
  with pytest.raises(SystemExit) as excinfo:
    converter._reject_streaming_svdq_ptq(
      argparse.Namespace(streaming=False, quantize_type="svdq_int4_r32"), parser)
  assert excinfo.value.code == 2
  stderr = capsys.readouterr().err
  assert "Traceback" not in stderr and "_dq" in stderr and "calibration callback" in stderr
  accepted = [
    argparse.Namespace(streaming=True, quantize_type="svdq_int4_r32_dq"),
    argparse.Namespace(streaming=True, quantize_type="float8_per_row"),
    argparse.Namespace(streaming=True, quantize_type=None),
    argparse.Namespace(streaming=False, quantize_type="svdq_int4_r32_dq"),
  ]
  for candidate in accepted:
    converter._reject_streaming_svdq_ptq(candidate, parser)

  root = tmp_path / "model"
  root.mkdir()
  (root / "transformer").mkdir()
  (root / "model_index.json").write_text(json.dumps({
    "_class_name":
    "StreamingToyPipeline",
    "transformer": ["tests.quantization._streaming_toy", "StreamingToyTransformer"],
  }),
                                         encoding="utf-8")
  monkeypatch.setattr(converter, "_resolve_cli_quantization",
                      _stub_cli_quantization("svdq_int4_r32"))
  with pytest.raises(SystemExit) as excinfo:
    converter._get_args([
      str(root), "--save-dir",
      str(root), "--quantize-config", "svdq_int4_r32", "--streaming", "--parallel-config", "tp=2"
    ])
  assert excinfo.value.code == 2
  assert "Traceback" not in capsys.readouterr().err


def test_convert_cli_streaming_tp_whitelist_accepts_svdq_dq_and_rejects_ptq(
    tmp_path: Path, monkeypatch) -> None:
  """Gate #1 uses the shared predicate: SVDQ DQ passes, SVDQ PTQ fails cleanly."""

  from cache_dit.quantization import converter

  root = tmp_path / "model"
  root.mkdir()
  (root / "transformer").mkdir()
  (root / "model_index.json").write_text(json.dumps({
    "_class_name":
    "StreamingToyPipeline",
    "transformer": ["tests.quantization._streaming_toy", "StreamingToyTransformer"],
  }),
                                         encoding="utf-8")
  args = converter._get_args([
    str(root), "--save-dir",
    str(root), "--quantize-config", "svdq_w2a4_r64_dq", "--streaming", "--parallel-config", "tp=2"
  ])
  assert args.tp_size == 2 and args.streaming and args.quantize_type == "svdq_w2a4_r64_dq"
  monkeypatch.setattr(converter, "_resolve_cli_quantization",
                      _stub_cli_quantization("svdq_w2a4_r64"))
  with pytest.raises(SystemExit) as excinfo:
    converter._get_args([
      str(root), "--save-dir",
      str(root), "--quantize-config", "svdq_w2a4_r64", "--streaming", "--parallel-config", "tp=2"
    ])
  assert excinfo.value.code == 2


# Review follow-ups: rank invariance, regional selection and resume ordering


def test_svdq_entry_structural_view_is_rank_invariant(tmp_path: Path) -> None:
  """The shared jobs digest never depends on a rank-local width."""

  config = _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  kwargs = config.get_svdq_kwargs()
  left_entry = build_svdq_layer_entry(quant_type="svdq_int4_r32_dq",
                                      svdq_kwargs=kwargs,
                                      in_features=4,
                                      out_features=18,
                                      bias=True,
                                      torch_dtype=torch.bfloat16)
  right_entry = build_svdq_layer_entry(quant_type="svdq_int4_r32_dq",
                                       svdq_kwargs=kwargs,
                                       in_features=6,
                                       out_features=16,
                                       bias=True,
                                       torch_dtype=torch.bfloat16)
  assert "global_in_features" not in left_entry
  assert "global_in_features" not in right_entry
  assert svdq_entry_structural_view(left_entry) == svdq_entry_structural_view(right_entry)
  root = tmp_path / "model"
  _write_source_model(root)
  index = SourceWeightIndex.load(root / "transformer")
  binding = build_binding(component="transformer",
                          shell=_meta_shell(),
                          config=config,
                          source_index=index,
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)
  job = next(job for job in binding.jobs if isinstance(job, LinearJob) and job.svdq_entry)
  left = dataclasses.replace(job, svdq_entry=left_entry, local_shape=(4, 18))
  right = dataclasses.replace(job, svdq_entry=right_entry, local_shape=(6, 16))
  assert left.structural_dict() == right.structural_dict()
  assert left.local_dict() != right.local_dict()


def test_svdq_regional_selection_rejects_missing_repeated_blocks() -> None:
  """A declared repeated block that does not exist fails closed like online quantization."""

  module = _toy_model()
  module._repeated_blocks = ["NotARealBlock"]
  config = _svdq_config("svdq_int4_r32_dq",
                        regional_quantize=True,
                        repeated_blocks=["NotARealBlock"])
  with pytest.raises(ValueError) as online:
    SVDQPTQContext.from_config(module, config).candidate_layer_names
  assert "were not found in the target module" in str(online.value)
  with pytest.raises(ValueError) as streaming:
    svdq_candidate_regions(module, config)
  assert str(streaming.value) == str(online.value)
  with pytest.raises(ValueError) as targets:
    select_svdq_targets(module, config)
  assert str(targets.value) == str(online.value)
  # A module without a block declaration keeps the documented whole-module fallback, online and
  # offline alike.
  undeclared = _toy_model()
  fallback = _svdq_config("svdq_int4_r32_dq", regional_quantize=True)
  assert svdq_candidate_regions(undeclared, fallback) == [("", undeclared)]
  assert set(select_svdq_targets(undeclared, fallback)) == set(
    SVDQPTQContext.from_config(undeclared, fallback).candidate_layer_names)


def test_phase_e0_colwise_digest_check_only_runs_for_resume(tmp_path: Path) -> None:
  """A fresh run leaves the artifacts-exist error to Phase D; a resume compares the digest."""

  config = _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  component_dir, _stats = _stream_convert_component(tmp_path, config)
  manifest = json.loads((component_dir / "component_manifest.json").read_text())
  digest = manifest["svdq"]["colwise_spans_sha256"]
  _phase_e0_colwise_check(component_dir, digest, resume=True)
  with pytest.raises(ValueError, match="Resume colwise smooth span digest mismatch"):
    _phase_e0_colwise_check(component_dir, "0" * 64, resume=True)
  # A fresh run never compares the digest, so a leftover directory reaches Phase D's
  # "artifacts already exist ... pass --resume" error instead of a resume mismatch.
  _phase_e0_colwise_check(component_dir, "0" * 64, resume=False)
  _phase_e0_colwise_check(tmp_path / "missing", "0" * 64, resume=False)


def _rebuild_binding(root: Path, config: QuantizeConfig) -> Any:
  component_config = _load_component_config(StreamingToyTransformer,
                                            root / "transformer" / "config.json")
  shell = _build_component_shell(StreamingToyTransformer, component_config).to(dtype=torch.bfloat16)
  return build_binding(component="transformer",
                       shell=shell,
                       config=config,
                       source_index=SourceWeightIndex.load(root / "transformer"),
                       tp_plan=None,
                       tp_size=1,
                       tp_rank=0,
                       torch_dtype=torch.bfloat16), component_config, shell


def test_pre_optional_journal_resumes_real_shards(tmp_path: Path) -> None:
  """A real converted component whose optional digests are stripped still resumes."""

  config = _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  component_dir, stats = _stream_convert_component(tmp_path, config)
  journal_path = component_dir / "streaming_journal.json"
  payload = json.loads(journal_path.read_text())
  assert set(payload["digests"]) == {
    "source", "config", "tp_plan", "jobs", "output", "sidecar", "colwise_spans"
  }
  legacy_digests = {
    key: payload["digests"][key]
    for key in ("source", "config", "tp_plan", "jobs", "output")
  }
  journal_path.write_text(json.dumps({**payload, "digests": legacy_digests}), encoding="utf-8")
  root = tmp_path / "model"
  binding, component_config, shell = _rebuild_binding(root, config)
  journal = StreamingJournal.load(component_dir)
  assert journal is not None and "colwise_spans" not in journal.digests
  storage_specs = _storage_target_specs(binding.target_specs)
  journal.validate_resume(component_dir,
                          component="transformer",
                          tp_size=1,
                          tp_rank=0,
                          shard_size_bytes=2048,
                          digests=binding.digests(),
                          target_specs=storage_specs,
                          expected_sidecar_digest=None,
                          expected_colwise_spans_digest=None)
  with pytest.raises(ValueError, match="Resume colwise smooth span digest mismatch"):
    journal.validate_resume(component_dir,
                            component="transformer",
                            tp_size=1,
                            tp_rank=0,
                            shard_size_bytes=2048,
                            digests=binding.digests(),
                            target_specs=storage_specs,
                            expected_colwise_spans_digest="9" * 64)
  resumed = _convert_one_component(
    component="transformer",
    component_dir=component_dir,
    shell=shell,
    class_ref=_class_ref(StreamingToyTransformer),
    component_config=component_config,
    config=config,
    binding=binding,
    source_index=SourceWeightIndex.load(root / "transformer"),
    state={
      "journal": journal,
      "existing_keys": journal.existing_keys(),
      "completed": journal.completed,
      "existing_output_bytes": journal.output_bytes,
      "adopted_files": 0,
    },
    device=torch.device("cpu"),
    shard_size_bytes=2048,
    journal_tp_size=1,
    journal_tp_rank=0,
    resume=True,
    monitor=ResourceMonitor(torch.device("cpu")),
    rank=0,
    resume_check_seconds=0.0,
    svdq_context=SvdqJobContext(config=config, colwise_tp_group=None),
  )
  assert resumed["completed_by_resume"] is True
  assert resumed["output_digest"] == stats["output_digest"]


def test_phase_e_colwise_quantization_issues_no_collective(tmp_path: Path, monkeypatch) -> None:
  """Phase E consumes the pre-reduced span and never enters a collective."""

  from cache_dit.quantization.svdquant import quantizer as quantizer_mod

  calls: list[str] = []

  class _SpyDist:

    class ReduceOp:
      MAX = "MAX"

    @staticmethod
    def is_initialized() -> bool:
      return True

    @staticmethod
    def all_reduce(tensor: torch.Tensor, op=None, group=None) -> None:
      calls.append(str(tensor.dtype))

  config = _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  root = tmp_path / "model"
  _write_source_model(root)
  component_config = _load_component_config(StreamingToyTransformer,
                                            root / "transformer" / "config.json")
  shell = _build_component_shell(StreamingToyTransformer, component_config).to(dtype=torch.bfloat16)
  index = SourceWeightIndex.load(root / "transformer")
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=config,
                          source_index=index,
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)
  job = dataclasses.replace(next(job for job in binding.jobs
                                 if isinstance(job, LinearJob) and job.svdq_entry),
                            shard_mode="col")
  reader = SourceReader(index)
  weight = reader.read(job.weight_source_key, job.weight_slices).to(dtype=torch.bfloat16)
  bias = reader.read(job.bias_source_key, job.bias_slices).to(dtype=torch.bfloat16)
  reader.close()
  linear = nn.Linear(job.local_shape[0], job.local_shape[1], bias=False, dtype=torch.bfloat16)
  linear.weight = nn.Parameter(weight, requires_grad=False)
  linear.bias = nn.Parameter(bias, requires_grad=False)
  spec = svdq_colwise_span_spec(job.svdq_entry, job.shard_mode)
  assert spec is not None
  span = local_svdq_colwise_weight_span(weight,
                                        precision=spec[0],
                                        math_dtype=spec[1],
                                        device=torch.device("cpu"))
  monkeypatch.setattr(quantizer_mod, "dist", _SpyDist)
  context = SvdqJobContext(config=config,
                           weight_spans={("transformer", job.path): span},
                           colwise_tp_group=object(),
                           component="transformer")
  module = _svdq_quantized_module(job, linear, context, torch.device("cpu"))
  assert calls == []
  assert len(module.state_dict()) == len(job.svdq_entry["buffers"])
  missing = SvdqJobContext(config=config, weight_spans={}, colwise_tp_group=object())
  with pytest.raises(ValueError, match="pre-reduced weight span"):
    _svdq_quantized_module(job, linear, missing, torch.device("cpu"))
  assert calls == []


# Per-rank TP geometry: sharded layers, replicate layers and the tp_plan fallback

_TP_PLAN_MODES = {
  "blocks.0.attn.to_q": "col",
  "blocks.0.attn.to_k": "col",
  "blocks.0.attn.to_v": "col",
  "blocks.0.attn.to_out": "row",
  "blocks.0.mlp.fc1": "col",
  "blocks.0.mlp.fc2": "row",
}
_REPLICATE_LAYERS = ("proj_in", "proj_out")


def _write_tp_source_model(root: Path, *, dim: int, hidden: int) -> StreamingToyTransformer:
  """Write a toy transformer of an arbitrary width so TP splits can be uneven."""

  from safetensors.torch import save_file

  component = root / "transformer"
  component.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(5)
  model = StreamingToyTransformer(dim=dim, hidden=hidden, num_layers=1,
                                  heads=2).to(torch.bfloat16).eval()
  with torch.no_grad():
    for parameter in model.parameters():
      parameter.copy_(torch.randn_like(parameter) * 0.25)
  save_file({
    key: value.detach().cpu().contiguous()
    for key, value in model.state_dict().items()
  },
            str(component / "diffusion_pytorch_model.safetensors"),
            metadata={"format": "pt"})
  model.save_config(str(component))
  (root / "model_index.json").write_text(
    json.dumps({
      "_class_name": "StreamingToyPipeline",
      "transformer": ["tests.quantization._streaming_toy", "StreamingToyTransformer"],
    }),
    encoding="utf-8",
  )
  return model


def _toy_tp_plan(model: StreamingToyTransformer, tp_size: int) -> dict[str, Any]:
  """Record the plan the toy planner would emit: sharded blocks plus untouched replicates."""

  layers = {}
  for path, mode in _TP_PLAN_MODES.items():
    linear = model.get_submodule(path)
    layers[path] = {
      "mode": mode,
      "full_in_features": int(linear.in_features),
      "full_out_features": int(linear.out_features),
    }
  return {"tp_size": tp_size, "layers": layers, "sequence_layout": "replicated"}


def _local_tp_shell(
  *,
  dim: int,
  hidden: int,
  plan: Mapping[str, Any],
  tp_size: int,
  tp_rank: int,
) -> StreamingToyTransformer:
  """Build the meta shell a planner leaves behind: local widths, replicate layers untouched."""

  with torch.device("meta"):
    shell = StreamingToyTransformer(dim=dim, hidden=hidden, num_layers=1, heads=2)
  for path, spec in plan["layers"].items():
    local_in, local_out = local_linear_shape(str(spec["mode"]),
                                             spec,
                                             tp_size,
                                             tp_rank,
                                             full_in=int(spec["full_in_features"]),
                                             full_out=int(spec["full_out_features"]))
    parent_path, _, child = path.rpartition(".")
    parent = shell.get_submodule(parent_path) if parent_path else shell
    setattr(
      parent, child,
      _tp_wrapper(local_in=local_in,
                  local_out=local_out,
                  mode=str(spec["mode"]),
                  full_in=int(spec["full_in_features"]),
                  full_out=int(spec["full_out_features"])))
  return shell.to(dtype=torch.bfloat16)


class _SimulatedTPRuntime:
  """Runtime stand-in carrying only the TP degree a wrapper reads at binding time."""

  def __init__(self, tp_size: int, tp_rank: int) -> None:
    self.tp_size = tp_size
    self.tp_rank = tp_rank


def _tp_wrapper(
  *,
  local_in: int,
  local_out: int,
  mode: str,
  full_in: int,
  full_out: int,
) -> TensorParallelLinear:
  """Build the ``TensorParallelLinear`` a TP planner leaves around one sharded local linear.

  The wrapper carries the shard spec the planner records; no process group is involved because
  streaming conversion only reads the recorded geometry.
  """

  return TensorParallelLinear(
    linear=nn.Linear(local_in, local_out, bias=True, device="meta"),
    runtime=_SimulatedTPRuntime(tp_size=1, tp_rank=0),
    shard_spec=LinearShardSpec(
      mode="colwise" if mode == "col" else "rowwise",
      full_in_features=full_in,
      full_out_features=full_out,
    ),
    layout=ActivationLayout(),
  )


def _convert_tp_rank(
  *,
  root: Path,
  config: QuantizeConfig,
  plan: Mapping[str, Any],
  dim: int,
  hidden: int,
  tp_size: int,
  tp_rank: int,
  shell: StreamingToyTransformer | None = None,
) -> Path:
  """Convert one simulated rank and return its per-rank component directory."""

  component_dir = component_checkpoint_dir(root, "transformer", tp_size, tp_rank)
  component_dir.mkdir(parents=True, exist_ok=True)
  component_config = _load_component_config(StreamingToyTransformer,
                                            root / "transformer" / "config.json")
  if shell is None:
    shell = _local_tp_shell(dim=dim, hidden=hidden, plan=plan, tp_size=tp_size, tp_rank=tp_rank)
  index = SourceWeightIndex.load(root / "transformer")
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=config,
                          source_index=index,
                          tp_plan=plan,
                          tp_size=tp_size,
                          tp_rank=tp_rank,
                          torch_dtype=torch.bfloat16)
  spans, digests, _stats = _reduce_svdq_colwise_spans(
    bindings={"transformer": binding},
    component_names=["transformer"],
    source_indexes={"transformer": index},
    device=torch.device("cpu"),
    colwise_tp_group=None,
  )
  context = SvdqJobContext(config=config, weight_spans=spans, colwise_tp_group=None)
  _convert_one_component(
    component="transformer",
    component_dir=component_dir,
    shell=shell,
    class_ref=_class_ref(StreamingToyTransformer),
    component_config=component_config,
    config=config,
    binding=binding,
    source_index=index,
    state={
      "journal": None,
      "existing_keys": set(),
      "completed": False,
      "existing_output_bytes": 0,
      "adopted_files": 0,
    },
    device=torch.device("cpu"),
    shard_size_bytes=2048,
    journal_tp_size=tp_size,
    journal_tp_rank=tp_rank,
    resume=False,
    monitor=ResourceMonitor(torch.device("cpu")),
    rank=tp_rank,
    resume_check_seconds=0.0,
    svdq_context=context,
    colwise_spans_sha256=digests["transformer"],
  )
  return component_dir


@pytest.mark.parametrize(("tp_size", "dim", "hidden", "quant_type"), (
  (2, 128, 256, "svdq_int4_r32_dq"),
  (4, 54, 110, "svdq_w2a4_r0_dq"),
))
def test_streaming_svdq_tp_mixed_sharded_and_replicate_geometry(tmp_path: Path, tp_size: int,
                                                                dim: int, hidden: int,
                                                                quant_type: str) -> None:
  """Every rank loads its shard shape, and replicate layers keep their full width."""

  root = tmp_path / "model"
  model = _write_tp_source_model(root, dim=dim, hidden=hidden)
  plan = _toy_tp_plan(model, tp_size)
  config = _svdq_config(quant_type)
  for tp_rank in range(tp_size):
    component_dir = _convert_tp_rank(root=root,
                                     config=config,
                                     plan=plan,
                                     dim=dim,
                                     hidden=hidden,
                                     tp_size=tp_size,
                                     tp_rank=tp_rank)
    manifest = json.loads((component_dir / "component_manifest.json").read_text())
    assert manifest["svdq"]["tp_mode"] == "native"
    assert manifest["svdq"]["tp_size"] == tp_size
    loaded = load_quantized_component(_meta_shell_of(dim, hidden),
                                      component_dir,
                                      assign_local=True,
                                      tp_rank=tp_rank,
                                      device=torch.device("cpu"))
    assert loaded._svdq_streaming["tp_size"] == tp_size
    assert loaded._svdq_streaming["tp_rank"] == tp_rank
    for path, spec in plan["layers"].items():
      module = loaded.get_submodule(path)
      expected = local_linear_shape(str(spec["mode"]),
                                    spec,
                                    tp_size,
                                    tp_rank,
                                    full_in=int(spec["full_in_features"]),
                                    full_out=int(spec["full_out_features"]))
      assert (module.in_features, module.out_features) == expected, (path, tp_rank)
    for path in _REPLICATE_LAYERS:
      module = loaded.get_submodule(path)
      assert (module.in_features, module.out_features) == (dim, dim), (path, tp_rank)
    assert set(loaded._svdq_quantized_layers) == set(plan["layers"]) | set(_REPLICATE_LAYERS)


def _meta_shell_of(dim: int, hidden: int) -> StreamingToyTransformer:
  with torch.device("meta"):
    shell = StreamingToyTransformer(dim=dim, hidden=hidden, num_layers=1, heads=2)
  return shell.to(dtype=torch.bfloat16)


def _rowwise_wrapper_shell(*, dim: int, hidden: int, plan: Mapping[str, Any], tp_size: int,
                           tp_rank: int) -> StreamingToyTransformer:
  """Build the local shell whose rowwise layers keep their bias on the TP wrapper.

  A ``RowParallelLinear`` owns the bias of a rowwise layer and its inner linear carries none, so
  the shell mirrors the wrapper layout a real planner leaves behind.
  """

  shell = _local_tp_shell(dim=dim, hidden=hidden, plan=plan, tp_size=tp_size, tp_rank=tp_rank)
  for path, spec in plan["layers"].items():
    if str(spec["mode"]) != "row":
      continue
    local_in, local_out = local_linear_shape(str(spec["mode"]),
                                             spec,
                                             tp_size,
                                             tp_rank,
                                             full_in=int(spec["full_in_features"]),
                                             full_out=int(spec["full_out_features"]))
    wrapper = RowParallelLinear(
      linear=nn.Linear(local_in, local_out, bias=True, device="meta"),
      runtime=_SimulatedTPRuntime(tp_size=tp_size, tp_rank=tp_rank),
      shard_spec=LinearShardSpec(mode="rowwise",
                                 full_in_features=int(spec["full_in_features"]),
                                 full_out_features=int(spec["full_out_features"])),
      layout=ActivationLayout(),
    )
    assert wrapper.bias is not None and wrapper.linear.bias is None
    parent_path, _, child = path.rpartition(".")
    setattr(shell.get_submodule(parent_path) if parent_path else shell, child, wrapper)
  return shell.to(dtype=torch.bfloat16)


def _stored_svdq_buffer(component_dir: Path, key: str) -> torch.Tensor:
  """Read one converted tensor back through the streaming index."""

  index = json.loads((component_dir / "streaming_index.json").read_text())
  name = next(entry["name"] for entry in index["files"] if key in entry["keys"])
  from safetensors import safe_open

  with safe_open(str(component_dir / name), framework="pt") as handle:
    return handle.get_tensor(key)


@pytest.mark.parametrize("quant_type", ("svdq_int4_r32_dq", "svdq_nvfp4_r32_dq", "svdq_fp8_r32_dq"))
@pytest.mark.parametrize(("dim", "hidden"), ((128, 256), (96, 192)))
def test_streaming_svdq_rowwise_layer_records_the_wrapper_bias(tmp_path: Path, quant_type: str,
                                                               dim: int, hidden: int) -> None:
  """A rowwise SVDQ layer records its wrapper's logical bias, zero padded to the family width."""

  tp_size = 2
  root = tmp_path / "model"
  model = _write_tp_source_model(root, dim=dim, hidden=hidden)
  plan = _toy_tp_plan(model, tp_size)
  config = _svdq_config(quant_type)
  for tp_rank in range(tp_size):
    component_dir = _convert_tp_rank(root=root,
                                     config=config,
                                     plan=plan,
                                     dim=dim,
                                     hidden=hidden,
                                     tp_size=tp_size,
                                     tp_rank=tp_rank,
                                     shell=_rowwise_wrapper_shell(dim=dim,
                                                                  hidden=hidden,
                                                                  plan=plan,
                                                                  tp_size=tp_size,
                                                                  tp_rank=tp_rank))
    for path in ("blocks.0.attn.to_out", "blocks.0.mlp.fc2"):
      key = f"{path}.bias"
      stored = _stored_svdq_buffer(component_dir, key)
      # The checkpoint vector is the logical output vector first, then zero padding up to the
      # family's padded width the buffer spec records.
      source_bias = model.get_submodule(path).bias.detach()
      assert stored.numel() == ((dim + 127) // 128) * 128, key
      assert stored.numel() >= int(source_bias.numel())
      assert torch.equal(stored[:source_bias.numel()].float(), source_bias.float()), key
      assert not stored[source_bias.numel():].float().any(), key


def test_svdq_rowwise_bias_record_pads_only_the_rowwise_checkpoint_tensor() -> None:
  """The rowwise checkpoint bias helper keeps the logical prefix and zero pads the tail."""

  from cache_dit.quantization.streaming.svdq import svdq_rowwise_bias_record

  bias = torch.linspace(-1.0, 1.0, steps=32, dtype=torch.bfloat16)
  padded = svdq_rowwise_bias_record(bias, local_out_features=32, padded_out_features=128)
  assert tuple(padded.shape) == (128, )
  assert padded.dtype == bias.dtype
  assert torch.equal(padded[:32], bias)
  assert not padded[32:].any()
  assert torch.equal(svdq_rowwise_bias_record(bias, local_out_features=32, padded_out_features=32),
                     bias)
  with pytest.raises(ValueError, match="expected local_out_features=64"):
    svdq_rowwise_bias_record(bias, local_out_features=64, padded_out_features=128)


def _assert_svdq_expected_geometry_matches_family_layout(binding: Any, tp_rank: int) -> None:
  """Every SVDQ job of ``tp_rank`` matches a fresh family layout of that rank's local widths."""

  summary = binding.expected_geometry(tp_rank)
  jobs = [job for job in binding.jobs if isinstance(job, LinearJob) and job.svdq_entry]
  assert jobs
  for job in jobs:
    local_in, local_out = local_linear_shape(job.shard_mode,
                                             job.plan_layer,
                                             binding.tp_size,
                                             tp_rank,
                                             full_in=job.full_shape[0],
                                             full_out=job.full_shape[1])
    buffers = build_svdq_layer_entry(quant_type=str(job.quant_type),
                                     svdq_kwargs=job.svdq_entry["resolved_svdq_kwargs"],
                                     in_features=local_in,
                                     out_features=local_out,
                                     bias=job.has_bias,
                                     torch_dtype=torch.bfloat16)["buffers"]
    entry = summary[f"linear:{job.path}"]
    assert entry["local_shape"] == [local_in, local_out]
    assert set(entry["records"]) == {record.target_key for record in job.records}
    for record in job.records:
      spec = buffers[record.transform.rsplit(":", 1)[-1]]
      shape = tuple(int(dim) for dim in spec["shape"])
      assert entry["records"][record.target_key] == {
        "shape": list(shape),
        "dtype": str(spec["dtype"]),
        "bytes": tensor_nbytes(shape, str(spec["dtype"])),
      }


@pytest.mark.parametrize("quant_type", ALL_DQ_TYPES)
def test_streaming_svdq_expected_geometry_tp1(tmp_path: Path, quant_type: str) -> None:
  """A TP1 SVDQ binding predicts the padded buffer geometry of every family it converts."""

  root = tmp_path / "model"
  _write_tp_source_model(root, dim=TOY_DIM, hidden=TOY_HIDDEN)
  config = _svdq_config(quant_type)
  binding = build_binding(component="transformer",
                          shell=_meta_shell_of(TOY_DIM, TOY_HIDDEN),
                          config=config,
                          source_index=SourceWeightIndex.load(root / "transformer"),
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)
  assert binding.expected_geometry(0) == binding.geometry_summary()
  _assert_svdq_expected_geometry_matches_family_layout(binding, 0)


@pytest.mark.parametrize(("quant_type", "dim", "hidden"), (
  ("svdq_int4_r32_dq", TOY_DIM, TOY_HIDDEN),
  ("svdq_w8a8_r32_dq", TOY_DIM, TOY_HIDDEN),
  ("svdq_w2a4_r0_dq", 54, 110),
))
def test_streaming_svdq_expected_geometry_every_tp_rank(tmp_path: Path, quant_type: str, dim: int,
                                                        hidden: int) -> None:
  """Each rank predicts every other rank's sharded and replicated SVDQ buffer geometry."""

  root = tmp_path / "model"
  model = _write_tp_source_model(root, dim=dim, hidden=hidden)
  plan = _toy_tp_plan(model, 2)
  config = _svdq_config(quant_type)
  index = SourceWeightIndex.load(root / "transformer")
  bindings = {}
  for tp_rank in (0, 1):
    bindings[tp_rank] = build_binding(component="transformer",
                                      shell=_local_tp_shell(dim=dim,
                                                            hidden=hidden,
                                                            plan=plan,
                                                            tp_size=2,
                                                            tp_rank=tp_rank),
                                      config=config,
                                      source_index=index,
                                      tp_plan=plan,
                                      tp_size=2,
                                      tp_rank=tp_rank,
                                      torch_dtype=torch.bfloat16)
  assert bindings[0].structural_digests() == bindings[1].structural_digests()
  for tp_rank, binding in bindings.items():
    for other_rank, other in bindings.items():
      assert binding.expected_geometry(other_rank) == other.geometry_summary()
      _assert_svdq_expected_geometry_matches_family_layout(binding, other_rank)


def test_streaming_svdq_plan_layer_replicate_fallback() -> None:
  """A replicate layer needs no plan entry; a sharded one must have a matching entry."""

  from cache_dit.quantization.serialization import _streaming_svdq_local_shape

  plan = {
    "tp_size": 2,
    "layers": {
      "a": {
        "mode": "colwise",
        "full_in_features": 8,
        "full_out_features": 8
      },
      "b": {
        "mode": "rowwise",
        "full_in_features": 8,
        "full_out_features": 8
      },
    },
  }
  replicate = {"local_in_features": 8, "local_out_features": 8, "shard_mode": "replicate"}
  assert _streaming_svdq_local_shape(layer="c",
                                     entry=replicate,
                                     tp_plan=plan,
                                     tp_size=2,
                                     tp_rank=0,
                                     tp_mode="native") == (8, 8)
  colwise = {"local_in_features": 8, "local_out_features": 4, "shard_mode": "col"}
  assert _streaming_svdq_local_shape(layer="a",
                                     entry=colwise,
                                     tp_plan=plan,
                                     tp_size=2,
                                     tp_rank=1,
                                     tp_mode="native") == (8, 4)
  with pytest.raises(ValueError, match="no entry for it"):
    _streaming_svdq_local_shape(layer="c",
                                entry=colwise,
                                tp_plan=plan,
                                tp_size=2,
                                tp_rank=0,
                                tp_mode="native")
  with pytest.raises(ValueError, match="requires a recorded tp_plan"):
    _streaming_svdq_local_shape(layer="a",
                                entry=colwise,
                                tp_plan=None,
                                tp_size=2,
                                tp_rank=0,
                                tp_mode="native")
  with pytest.raises(ValueError, match="records shard mode"):
    _streaming_svdq_local_shape(layer="a",
                                entry={
                                  **colwise, "shard_mode": "row"
                                },
                                tp_plan=plan,
                                tp_size=2,
                                tp_rank=0,
                                tp_mode="native")


def test_streaming_svdq_runtime_overrides_reach_loaded_modules(tmp_path: Path) -> None:
  """``svdq_overrides`` reaches the loaded layer modules and leaves the tensors untouched."""

  config = _svdq_config("svdq_nvfp4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  component_dir, _stats = _stream_convert_component(tmp_path, config)
  baseline = load_quantized_component(_meta_shell(), component_dir, device=torch.device("cpu"))
  layer = next(iter(baseline._svdq_quantized_layers))
  baseline_module = baseline.get_submodule(layer)
  assert baseline_module.runtime_kernel == "native"
  assert baseline_module.lora_layout == "native"
  overridden = load_quantized_component(_meta_shell(),
                                        component_dir,
                                        svdq_overrides={"runtime_kernel": "cute"},
                                        device=torch.device("cpu"))
  assert overridden._svdq_kwargs["runtime_kernel"] == "cute"
  module = overridden.get_submodule(layer)
  assert module.runtime_kernel == "cute"
  assert module.lora_layout == "row_major"
  baseline_state = baseline.state_dict()
  overridden_state = overridden.state_dict()
  assert set(baseline_state) == set(overridden_state)
  for key, value in baseline_state.items():
    assert torch.equal(value, overridden_state[key]), key
  with pytest.raises(ValueError):
    load_quantized_component(_meta_shell(),
                             component_dir,
                             svdq_overrides={"lora_layout": "row_major"},
                             device=torch.device("cpu"))


def test_streaming_svdq_loader_rejects_non_runtime_overrides(tmp_path: Path) -> None:
  """Only runtime dispatch choices may override a streaming SVDQ checkpoint on load."""

  config = _svdq_config("svdq_nvfp4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  component_dir, _stats = _stream_convert_component(tmp_path, config)
  for overrides in ({
      "smooth_strategy": "identity"
  }, {
      "quantize_device": "cuda"
  }, {
      "fused_mlp": True
  }, {
      "rank": 64
  }):
    with pytest.raises(ValueError, match="runtime-only overrides"):
      load_quantized_component(_meta_shell(),
                               component_dir,
                               svdq_overrides=overrides,
                               device=torch.device("cpu"))
  loaded = load_quantized_component(_meta_shell(),
                                    component_dir,
                                    svdq_overrides={"runtime_kernel": "cute"},
                                    device=torch.device("cpu"))
  assert loaded._svdq_kwargs["runtime_kernel"] == "cute"
  assert loaded._quantize_config.get_svdq_kwargs()["runtime_kernel"] == "cute"
  assert loaded._quantize_config.get_svdq_kwargs()["smooth_strategy"] == "weight"


def test_streaming_svdq_flashinfer_override_is_cross_validated(tmp_path: Path) -> None:
  """A runtime override cannot bypass the checks a freshly built config clears."""

  config = _svdq_config("svdq_nvfp4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  component_dir, _stats = _stream_convert_component(tmp_path, config)
  manifest_path = component_dir / "component_manifest.json"
  original = json.loads(manifest_path.read_text())
  tampered = json.loads(json.dumps(original))
  tampered["svdq"]["resolved_svdq_kwargs"]["fused_mlp"] = True
  manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
  try:
    with pytest.raises(ValueError, match="fused_mlp"):
      load_quantized_component(_meta_shell(),
                               component_dir,
                               svdq_overrides={"runtime_kernel": "flashinfer+cute-dsl"},
                               device=torch.device("cpu"))
  finally:
    manifest_path.write_text(json.dumps(original), encoding="utf-8")
  load_quantized_component(_meta_shell(),
                           component_dir,
                           svdq_overrides={"runtime_kernel": "flashinfer+cute-dsl"},
                           device=torch.device("cpu"))


def test_streaming_svdq_loader_rejects_tp_wrapped_targets(tmp_path: Path) -> None:
  """An already TP-wrapped target fails closed instead of being silently overwritten."""

  config = _svdq_config("svdq_int4_r32_dq")
  component_dir, _stats = _stream_convert_component(tmp_path, config)
  shell = _meta_shell()
  parent = shell.get_submodule("blocks.0.attn")
  setattr(
    parent, "to_q",
    _tp_wrapper(local_in=TOY_DIM, local_out=TOY_DIM, mode="col", full_in=TOY_DIM, full_out=TOY_DIM))
  with pytest.raises(ValueError, match="tensor-parallel wrapper"):
    load_quantized_component(shell, component_dir, device=torch.device("cpu"))


def test_streaming_svdq_rejects_quantize_device_cpu() -> None:
  """Streaming records the device it quantizes on, so a ``cpu`` override fails closed."""

  cpu = _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"quantize_device": "cpu"})
  supported, reason = svdq_streaming_dq_supported(cpu)
  assert supported is False
  assert "quantize_device" in reason
  assert streaming_quant_supported(cpu)[0] is False
  with pytest.raises(ValueError, match="quantize_device"):
    _validate_streaming_config(cpu)
  for value in ("auto", "cuda"):
    assert streaming_quant_supported(
      _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"quantize_device": value})) == (True, "")


def test_streaming_svdq_pipeline_tp_cross_check(tmp_path: Path) -> None:
  """A component whose recorded TP degree disagrees with the pipeline manifest fails closed."""

  root = tmp_path / "model"
  model = _write_tp_source_model(root, dim=128, hidden=256)
  plan = _toy_tp_plan(model, 2)
  config = _svdq_config("svdq_int4_r32_dq")
  component_dir = _convert_tp_rank(root=root,
                                   config=config,
                                   plan=plan,
                                   dim=128,
                                   hidden=256,
                                   tp_size=2,
                                   tp_rank=0)
  relative = component_dir.relative_to(root).as_posix()
  (root / "quant_manifest.json").write_text(
    json.dumps({
      "format": "cache_dit_quantized_pipeline",
      "version": 1,
      "source_model": str(root),
      "tp_size": 2,
      "components": {
        "transformer": {
          "class": _class_ref(StreamingToyTransformer),
          "config": f"{relative}/config.json",
          "manifest": f"{relative}/component_manifest.json",
          "serialization": "svdq",
          "tp_sharded": True,
        },
      },
    }),
    encoding="utf-8",
  )
  loaded = load_quantized_pipeline_components(root,
                                              tp_size=2,
                                              tp_rank=0,
                                              device=torch.device("cpu"))
  assert set(loaded) == {"transformer"}
  manifest_path = component_dir / "component_manifest.json"
  original = json.loads(manifest_path.read_text())
  tampered = json.loads(json.dumps(original))
  tampered["svdq"]["tp_size"] = 4
  manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
  try:
    with pytest.raises(ValueError, match="records tp_size=4"):
      load_quantized_pipeline_components(root, tp_size=2, tp_rank=0, device=torch.device("cpu"))
  finally:
    manifest_path.write_text(json.dumps(original), encoding="utf-8")


def test_streaming_svdq_pipeline_tp_mixed_sharded_and_unsharded_components(tmp_path: Path) -> None:
  """A pipeline manifest may pair a TP-sharded SVDQ component with an unsharded one."""

  root = tmp_path / "model"
  model = _write_tp_source_model(root, dim=128, hidden=256)
  plan = _toy_tp_plan(model, 2)
  config = _svdq_config("svdq_int4_r32_dq")
  component_dir = _convert_tp_rank(root=root,
                                   config=config,
                                   plan=plan,
                                   dim=128,
                                   hidden=256,
                                   tp_size=2,
                                   tp_rank=0)
  single_dir, _stats = _stream_convert_component(tmp_path / "single", config)
  alt_dir = root / "cache_dit_quant" / "alt"
  shutil.copytree(single_dir, alt_dir)
  relative = component_dir.relative_to(root).as_posix()
  (root / "quant_manifest.json").write_text(
    json.dumps({
      "format": "cache_dit_quantized_pipeline",
      "version": 1,
      "source_model": str(root),
      "tp_size": 2,
      "components": {
        "transformer": {
          "class": _class_ref(StreamingToyTransformer),
          "config": f"{relative}/config.json",
          "manifest": f"{relative}/component_manifest.json",
          "serialization": "svdq",
          "tp_sharded": True,
        },
        "alt": {
          "class": _class_ref(StreamingToyTransformer),
          "config": "cache_dit_quant/alt/config.json",
          "manifest": "cache_dit_quant/alt/component_manifest.json",
          "serialization": "svdq",
          "tp_sharded": False,
        },
      },
    }),
    encoding="utf-8",
  )
  loaded = load_quantized_pipeline_components(root,
                                              tp_size=2,
                                              tp_rank=0,
                                              device=torch.device("cpu"))
  assert set(loaded) == {"transformer", "alt"}
  assert loaded["alt"]._svdq_streaming["tp_mode"] == "none"
  assert loaded["alt"]._svdq_streaming["tp_size"] == 1
  assert loaded["alt"]._svdq_streaming["tp_rank"] == 0
  assert len(loaded["alt"]._svdq_streaming["colwise_spans_sha256"]) == 64
  alt_manifest_path = alt_dir / "component_manifest.json"
  original = json.loads(alt_manifest_path.read_text())
  tampered = json.loads(json.dumps(original))
  tampered["svdq"]["tp_size"] = 2
  tampered["svdq"]["tp_mode"] = "native"
  alt_manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
  try:
    with pytest.raises(ValueError, match="records it as unsharded"):
      load_quantized_pipeline_components(root, tp_size=2, tp_rank=0, device=torch.device("cpu"))
  finally:
    alt_manifest_path.write_text(json.dumps(original), encoding="utf-8")
