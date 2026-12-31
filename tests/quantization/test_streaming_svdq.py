"""PR-SVDQ-2: streaming SVDQ dynamic quantization, journal plumbing and loader contracts.

Most cases here run on CPU: target-spec derivation, layer selection, single-layer and
component-level ``state_dict()`` parity, journal digest plumbing and the streaming SVDQ loader are
device-independent. End-to-end TP1/TP2 conversion with real SM120 kernels lives in
``test_streaming_svdq_tp.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.native_select import select_svdq_targets
from cache_dit.quantization.serialization import (
  _build_component_shell,
  _class_ref,
  _load_component_config,
  load_quantized_component,
)
from cache_dit.quantization.streaming.binding import SourceWeightIndex, build_binding
from cache_dit.quantization.streaming.journal import StreamingJournal
from cache_dit.quantization.streaming.runner import (
  ResourceMonitor,
  _convert_one_component,
  _phase_e0_colwise_check,
  _reduce_svdq_colwise_spans,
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
  quantize_svdq_local_linear,
  svdq_colwise_span_spec,
  svdq_entry_structural_view,
)
from cache_dit.quantization.svdquant.ptq import SVDQPTQContext
from cache_dit.quantization.svdquant.quantizer import compute_local_weight_span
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
  for entry in block["layers"].values():
    assert entry["serialize_prefix"] == entry["serialize_prefix"].lower()
    assert entry["packed_layout_id"].startswith("svdq_")
    assert entry["source_bias_features"] == entry["local_out_features"]
    assert "bias" in entry["buffers"]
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
  assert loaded._svdq_streaming["colwise_spans_sha256"] == block["colwise_spans_sha256"]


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
  """The loader fails closed before touching the shell when the provenance is inconsistent."""

  config = _svdq_config("svdq_int4_r32_dq", svdq_kwargs={"smooth_strategy": "weight"})
  component_dir, _stats = _stream_convert_component(tmp_path, config)
  manifest_path = component_dir / "component_manifest.json"
  original = json.loads(manifest_path.read_text())
  first_layer = next(iter(original["svdq"]["layers"]))

  def attempt(mutate) -> None:
    payload = json.loads(json.dumps(original))
    mutate(payload)
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    try:
      with pytest.raises(ValueError):
        load_quantized_component(_meta_shell(), component_dir, device=torch.device("cpu"))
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
  assert binding.jobs and all(job.svdq_entry is None or job.shard_mode == "replicate"
                              for job in binding.jobs if isinstance(job, type(binding.jobs[0])))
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
  accepted = [
    argparse.Namespace(streaming=False, quantize_type="svdq_int4_r32"),
    argparse.Namespace(streaming=True, quantize_type="svdq_int4_r32_dq"),
    argparse.Namespace(streaming=True, quantize_type="float8_per_row"),
    argparse.Namespace(streaming=True, quantize_type=None),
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
