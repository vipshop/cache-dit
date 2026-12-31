"""Streaming SVDQ post-training conversion driven by a calibration-span sidecar."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
import torch

from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.config import TRANSFORMER_QUANT_TYPES
from cache_dit.quantization.serialization import (
  _build_component_shell,
  _class_ref,
  _load_component_config,
  load_quantized_component,
)
from cache_dit.quantization.streaming.binding import LinearJob, SourceWeightIndex, build_binding
from cache_dit.quantization.streaming.journal import StreamingJournal
from cache_dit.quantization.streaming.runner import (
  ResourceMonitor,
  _convert_one_component,
  _open_streaming_svdq_sidecar,
  _preflight_streaming_svdq_sidecar_layers,
  _reduce_svdq_colwise_spans,
  _svdq_quantized_module,
  _validate_streaming_config,
)
from cache_dit.quantization.streaming.support import (
  SVDQ_PTQ_STREAMING_REASON,
  streaming_quant_supported,
  svdq_streaming_ptq_supported,
)
from cache_dit.quantization.streaming.svdq import (
  SidecarSpanProvider,
  SvdqJobContext,
  build_svdq_layer_entry,
  quantize_svdq_local_linear,
)
from cache_dit.quantization.svdquant.calibration_spans import (
  SVDQ_CALIBRATION_SPANS_MANIFEST,
  build_svdq_calibration_spans,
  calibration_spans_sha256,
  preflight_streaming_svdq_sidecar,
)
from cache_dit.quantization.svdquant.ptq import SVDQPTQContext
from tests.quantization._streaming_toy import StreamingToyTransformer

PTQ_FAMILIES = (
  "svdq_int4_r32",
  "svdq_nvfp4_r32",
  "svdq_fp8_r32",
  "svdq_w4a8_r32",
  "svdq_w6a6_r32",
  "svdq_w1a4_r32",
  "svdq_w2a4_r32",
  "svdq_w3a4_r32",
)
W4A4_FAMILIES = ("svdq_int4_r32", "svdq_nvfp4_r32")
TOY_DIM = 64
TOY_HIDDEN = 128
CALIBRATION_DIM = TOY_DIM


def _toy_model(seed: int = 11) -> StreamingToyTransformer:
  torch.manual_seed(seed)
  model = StreamingToyTransformer(dim=TOY_DIM, hidden=TOY_HIDDEN, num_layers=1,
                                  heads=2).to(torch.bfloat16).eval()
  with torch.no_grad():
    for parameter in model.parameters():
      parameter.copy_(torch.randn_like(parameter) * 0.25)
  return model


def _calibration_batches():
  generator = torch.Generator().manual_seed(23)
  return [
    torch.randn(2, 5, CALIBRATION_DIM, generator=generator, dtype=torch.bfloat16) for _ in range(2)
  ]


def _calibrate(model=None, **kwargs):
  with torch.no_grad():
    for batch in _calibration_batches():
      model(batch)


def _producer_config(quant_type: str, tmp_path: Path) -> QuantizeConfig:
  return QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=_calibrate,
    serialize_to=str(tmp_path / f"{quant_type}-producer"),
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={"quantize_device": "cpu"},
  )


def _streaming_config(quant_type: str, sidecar_dir: Path) -> QuantizeConfig:
  # Streaming always packs on the device it runs on, so the config must not pin a quantize device.
  return QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
  )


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


def _online_hook_config(quant_type: str, tmp_path: Path) -> QuantizeConfig:
  return QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    calibrate_fn=_calibrate,
    serialize_to=str(tmp_path / f"{quant_type}-online"),
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={"quantize_device": "cpu"},
  )


def _online_reference_state(tmp_path: Path, quant_type: str) -> dict[str, torch.Tensor]:
  """Return the online ``state_dict()`` a streamed conversion has to match.

  ``int4``/``nvfp4`` resolve their module dtype from the quantization device while a streaming
  conversion packs in BF16, so this CPU harness compares them against the BF16 dtype a CUDA run
  resolves to, using the span the online calibration hook observes.
  """

  config = _online_hook_config(quant_type, tmp_path)
  model = _toy_model()
  if quant_type not in W4A4_FAMILIES:
    import cache_dit

    return cache_dit.quantize(model, config).state_dict()

  from cache_dit.quantization.svdquant.ptq import SVDQPTQCalibrator
  from cache_dit.quantization.svdquant.quantizer import _quantize_from_activation_span

  context = SVDQPTQContext.from_config(model, config)
  calibrator = SVDQPTQCalibrator(context)
  calibrator.register(observation_device=torch.device("cpu"))
  with torch.inference_mode():
    _calibrate(model=model)
  calibrator.remove()
  quantized_names = set(context.candidate_layer_names)
  state: dict[str, torch.Tensor] = {
    key: value.detach()
    for key, value in _toy_model().state_dict().items()
    if not any(key == name or key.startswith(f"{name}.") for name in quantized_names)
  }
  for name in context.candidate_layer_names:
    module = _quantize_from_activation_span(
      model.get_submodule(name),
      calibrator.activation_spans[name],
      quant_type=config.quant_type,
      rank=config.get_svdq_rank(),
      smooth_strategy="activation",
      precision=config.get_svdq_precision(),
      torch_dtype=torch.bfloat16,
      device=torch.device("cpu"),
      calibrate_precision="low",
      runtime_kernel=None,
      lora_layout=None,
      svd_refine_iters=0,
      colwise_tp_group=None,
    )
    for key, value in module.state_dict().items():
      state[f"{name}.{key}"] = value.detach()
  return state


def journal_digest(component_dir: Path, key: str) -> str | None:
  journal = StreamingJournal.load(component_dir)
  assert journal is not None
  return journal.digests.get(key)


def _stream_component(
  tmp_path: Path,
  quant_type: str,
  *,
  sidecar_dir: Path | None = None,
  shard_size: int = 2048,
) -> tuple[Path, dict, dict]:
  """Run one bounded PTQ conversion pass on CPU and return the checkpoint and its stats."""

  root = tmp_path / f"{quant_type}-model"
  _write_source_model(root)
  if sidecar_dir is None:
    sidecar_dir = tmp_path / f"{quant_type}-sidecar"
    build_svdq_calibration_spans(_toy_model(), _producer_config(quant_type, tmp_path), _calibrate,
                                 str(sidecar_dir))
  config = _streaming_config(quant_type, sidecar_dir)
  _validate_streaming_config(config)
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
  preflight_streaming_svdq_sidecar(
    str(sidecar_dir),
    config,
    layers=[(job.path, int(job.local_shape[0]), int(job.full_shape[0])) for job in binding.jobs
            if isinstance(job, LinearJob) and job.svdq_entry is not None],
    tp_path="none",
    tp_size=1,
    tp_group_ranks=[0],
    tp_rank=0,
    device=torch.device("cpu"),
  )
  provider = SidecarSpanProvider(str(sidecar_dir), tp_rank=0)
  spans, digests, _stats = _reduce_svdq_colwise_spans(
    bindings={"transformer": binding},
    component_names=["transformer"],
    source_indexes={"transformer": source_index},
    device=torch.device("cpu"),
    colwise_tp_group=None,
  )
  context = SvdqJobContext(config=config, weight_spans=spans, spans=provider, colwise_tp_group=None)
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
    sidecar_sha256=provider.digest,
  )
  return component_dir, stats, {"binding": binding, "provider": provider, "root": root}


# Support predicate


def test_ptq_quant_types_are_known_to_the_cli_parameter_table() -> None:
  """PTQ names parse on `--quantize-config` so the dedicated gates can explain the contract."""

  for quant_type in PTQ_FAMILIES + ("svdq_w8a8_r32", "svdq_fp6_r32"):
    assert quant_type in TRANSFORMER_QUANT_TYPES, quant_type


def test_streaming_ptq_support_predicate_matrix(tmp_path: Path) -> None:
  sidecar_dir = tmp_path / "sidecar"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_dir))
  supported_config = _streaming_config("svdq_w2a4_r32", sidecar_dir)
  assert svdq_streaming_ptq_supported(supported_config) == (True, "")
  assert streaming_quant_supported(supported_config) == (True, "")
  # The sidecar path is enough to clear the runner's config gate.
  _validate_streaming_config(supported_config)

  without_sidecar = QuantizeConfig(backend="cache_dit",
                                   quant_type="svdq_w2a4_r32",
                                   calibrate_fn=_calibrate,
                                   serialize_to=str(tmp_path / "plain"),
                                   regional_quantize=False)
  assert svdq_streaming_ptq_supported(without_sidecar) == (False, SVDQ_PTQ_STREAMING_REASON)
  assert streaming_quant_supported(without_sidecar)[0] is False

  with_serialize_to = QuantizeConfig(
    backend="cache_dit",
    quant_type="svdq_w2a4_r32",
    serialize_to=str(tmp_path / "monolithic"),
    regional_quantize=False,
    svdq_kwargs={"calibration_spans_path": str(sidecar_dir)},
  )
  supported, reason = svdq_streaming_ptq_supported(with_serialize_to)
  assert supported is False and "serialize_to" in reason

  few_shot_config = QuantizeConfig(backend="cache_dit",
                                   quant_type="svdq_w2a4_r32_dq",
                                   regional_quantize=False,
                                   svdq_kwargs={"smooth_strategy": "few_shot"})
  assert svdq_streaming_ptq_supported(few_shot_config)[0] is False

  # A non-PTQ type does not take the PTQ path.
  assert svdq_streaming_ptq_supported(
    QuantizeConfig(backend="cache_dit", quant_type="svdq_w2a4_r32_dq",
                   regional_quantize=False))[0] is False


# Binding, single layer and manifest contracts


def test_streaming_ptq_entry_and_binding_stay_path_free(tmp_path: Path) -> None:
  """Neither the per-layer entry nor the binding digest may depend on the sidecar directory."""

  root = tmp_path / "model"
  _write_source_model(root)
  sidecar_dir = tmp_path / "sidecar"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_dir))
  config = _streaming_config("svdq_w2a4_r32", sidecar_dir)
  assert config.get_svdq_kwargs()["calibration_spans_path"] == str(sidecar_dir)
  entry = build_svdq_layer_entry(quant_type="svdq_w2a4_r32",
                                 svdq_kwargs=config.get_svdq_kwargs(),
                                 in_features=TOY_DIM,
                                 out_features=TOY_DIM,
                                 bias=True)
  assert "calibration_spans_path" not in entry["resolved_svdq_kwargs"]
  assert entry["resolved_svdq_kwargs"]["smooth_strategy"] == "activation"

  cls = StreamingToyTransformer
  component_config = _load_component_config(cls, root / "transformer" / "config.json")
  shell = _build_component_shell(cls, component_config).to(dtype=torch.bfloat16)
  source_index = SourceWeightIndex.load(root / "transformer")
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=config,
                          source_index=source_index,
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)
  svdq_jobs = [
    job for job in binding.jobs if isinstance(job, LinearJob) and job.svdq_entry is not None
  ]
  assert svdq_jobs, "the toy transformer has quantizable SVDQ layers"
  for job in svdq_jobs:
    assert "calibration_spans_path" not in job.svdq_entry["resolved_svdq_kwargs"]
  assert str(sidecar_dir) not in json.dumps(binding.digests(), sort_keys=True)
  # SVDQ PTQ records `activation` smoothing, not the dynamic-quantization `identity` default.
  assert svdq_jobs[0].svdq_entry["resolved_svdq_kwargs"]["smooth_strategy"] == "activation"
  # Meta geometry of every rank is predicted from rank-invariant job fields.
  assert binding.expected_geometry(0) == binding.geometry_summary()


def test_single_layer_quantization_feeds_the_sidecar_span_to_the_family(tmp_path: Path) -> None:
  """`quantize_svdq_local_linear` hands the verified span to the family quantizer."""

  sidecar_dir = tmp_path / "sidecar"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_dir))
  provider = SidecarSpanProvider(str(sidecar_dir), tp_rank=0)
  span = provider.activation_span("blocks.0.mlp.fc1")
  entry = build_svdq_layer_entry(quant_type="svdq_w2a4_r32",
                                 svdq_kwargs={
                                   "smooth_strategy": "activation",
                                   "calibrate_precision": "low",
                                   "packed_a4_stages": 3,
                                   "packed_a4_inner_group": 4,
                                 },
                                 in_features=TOY_DIM,
                                 out_features=TOY_HIDDEN,
                                 bias=True)
  torch.manual_seed(3)
  linear = torch.nn.Linear(TOY_DIM, TOY_HIDDEN, bias=True, dtype=torch.bfloat16)
  module = quantize_svdq_local_linear(linear,
                                      entry=entry,
                                      device=torch.device("cpu"),
                                      torch_dtype=torch.bfloat16,
                                      activation_span=span)
  assert module.smooth_factor.shape[0] >= TOY_DIM
  assert torch.isfinite(module.smooth_factor).all()
  with pytest.raises(ValueError, match="no activation span for layer"):
    provider.activation_span("blocks.9.mlp.fc1")


# Component-level parity, manifest and loader


@pytest.mark.parametrize("quant_type", PTQ_FAMILIES)
def test_streamed_ptq_component_matches_online_quantization(quant_type: str,
                                                            tmp_path: Path) -> None:
  """A streamed PTQ layer set matches the online `calibrate_fn` quantization bit for bit."""

  component_dir, stats, extra = _stream_component(tmp_path, quant_type)
  provider = extra["provider"]
  manifest = json.loads((component_dir / "component_manifest.json").read_text("utf-8"))
  svdq_block = manifest["svdq"]
  assert svdq_block["sidecar_sha256"] == provider.digest
  assert svdq_block["colwise_spans_sha256"] == journal_digest(component_dir, "colwise_spans")
  assert "calibration_spans_path" not in svdq_block["resolved_svdq_kwargs"]
  assert "calibration_spans_path" not in manifest["quantize_config"]["svdq_kwargs"]
  for layer in svdq_block["layers"].values():
    assert "calibration_spans_path" not in layer["resolved_svdq_kwargs"]
  raw = (component_dir / "component_manifest.json").read_bytes()
  assert str(provider.sidecar_dir).encode() not in raw

  journal = StreamingJournal.load(component_dir)
  assert journal is not None
  assert journal.digests["sidecar"] == provider.digest
  assert set(journal.digests) == {
    "source", "config", "tp_plan", "jobs", "output", "sidecar", "colwise_spans"
  }

  reference = _online_reference_state(tmp_path, quant_type)
  index = json.loads((component_dir / "streaming_index.json").read_text("utf-8"))
  key_to_file = {key: record["name"] for record in index["files"] for key in record["keys"]}
  from safetensors import safe_open

  streamed: dict[str, torch.Tensor] = {}
  for key, entry in index["tensors"].items():
    with safe_open(str(component_dir / key_to_file[key]), framework="pt") as handle:
      streamed[key] = handle.get_tensor(key)
  assert {key for key in streamed} == set(reference), quant_type
  for key, tensor in reference.items():
    assert torch.equal(tensor, streamed[key]), key


def test_streamed_ptq_checkpoint_loads_without_the_sidecar(tmp_path: Path) -> None:
  """Inference load reads the stored tensors only, so the sidecar may be gone."""

  component_dir, _stats, extra = _stream_component(tmp_path, "svdq_w2a4_r32")
  provider = extra["provider"]
  shutil.rmtree(provider.sidecar_dir)
  cls = StreamingToyTransformer
  shell = _build_component_shell(
    cls,
    _load_component_config(cls,
                           extra["root"] / "transformer" / "config.json")).to(dtype=torch.bfloat16)
  loaded = load_quantized_component(shell, component_dir, device=torch.device("cpu"))
  assert loaded is not None
  assert loaded.blocks[0].mlp.fc1.__class__.__name__.startswith("SVDQ")
  assert loaded._svdq_streaming["tp_mode"] == "none"


def test_sidecar_tamper_is_a_resume_mismatch_before_recompute(tmp_path: Path) -> None:
  """Swapping the sidecar content is rejected against the journal, not recomputed."""

  component_dir, _stats, extra = _stream_component(tmp_path, "svdq_w2a4_r32")
  provider = extra["provider"]
  journal = StreamingJournal.load(component_dir)
  assert journal is not None
  # Same sidecar content in another directory keeps the identical digest.
  moved = tmp_path / "moved-sidecar"
  shutil.copytree(provider.sidecar_dir, moved)
  assert calibration_spans_sha256(str(moved)) == provider.digest

  other_dir = tmp_path / "other-sidecar"
  other_model = _toy_model(seed=97)
  build_svdq_calibration_spans(other_model, _producer_config("svdq_w2a4_r32", tmp_path), _calibrate,
                               str(other_dir))
  assert calibration_spans_sha256(str(other_dir)) != provider.digest
  config = _streaming_config("svdq_w2a4_r32", other_dir)
  with pytest.raises(ValueError, match="Resume sidecar mismatch"):
    journal.validate_resume(
      component_dir,
      component="transformer",
      tp_size=1,
      tp_rank=0,
      shard_size_bytes=2048,
      digests=extra["binding"].digests(),
      target_specs=extra["binding"].target_specs,
      expected_sidecar_digest=calibration_spans_sha256(str(other_dir)),
      expected_colwise_spans_digest=journal.digests["colwise_spans"],
    )
  assert config.get_svdq_kwargs()["calibration_spans_path"] == str(other_dir)


def test_malformed_sidecar_digest_is_rejected_by_the_journal(tmp_path: Path) -> None:
  sidecar_dir = tmp_path / "sidecar"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_dir))
  with pytest.raises(ValueError, match="sidecar"):
    StreamingJournal.create(tmp_path / "component",
                            component="transformer",
                            tp_size=1,
                            tp_rank=0,
                            shard_size_bytes=2048,
                            digests={
                              "source": "a" * 64,
                              "config": "a" * 64,
                              "tp_plan": "a" * 64,
                              "jobs": "a" * 64,
                              "output": "a" * 64,
                            },
                            sidecar_digest="abc")


def test_ptq_manifest_requires_a_sidecar_digest(tmp_path: Path) -> None:
  component_dir, _stats, extra = _stream_component(tmp_path, "svdq_w2a4_r32")
  manifest = json.loads((component_dir / "component_manifest.json").read_text("utf-8"))
  manifest["svdq"]["sidecar_sha256"] = None
  cls = StreamingToyTransformer
  shell = _build_component_shell(
    cls,
    _load_component_config(cls,
                           extra["root"] / "transformer" / "config.json")).to(dtype=torch.bfloat16)
  with pytest.raises(ValueError, match="sidecar_sha256"):
    _load_streaming_component_manifest(shell, component_dir, manifest)


def _load_streaming_component_manifest(shell, component_dir: Path, manifest: dict):
  from cache_dit.quantization.serialization import _load_streaming_svdq_component

  return _load_streaming_svdq_component(shell, component_dir, manifest, torch.device("cpu"))


# Sidecar preflight against a streaming conversion


def test_preflight_rejects_a_sidecar_for_another_topology_or_layer(tmp_path: Path) -> None:
  sidecar_dir = tmp_path / "sidecar"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_dir))
  config = _streaming_config("svdq_w2a4_r32", sidecar_dir)
  layers = [("blocks.0.mlp.fc1", TOY_DIM, TOY_DIM)]
  with pytest.raises(ValueError, match="tp_path"):
    preflight_streaming_svdq_sidecar(str(sidecar_dir),
                                     config,
                                     layers=layers,
                                     tp_path="legacy",
                                     tp_size=1,
                                     tp_group_ranks=[0],
                                     device=torch.device("cpu"))
  with pytest.raises(ValueError, match="tp_path"):
    preflight_streaming_svdq_sidecar(str(sidecar_dir),
                                     config,
                                     layers=layers,
                                     tp_path="native",
                                     tp_size=2,
                                     tp_group_ranks=[0, 1],
                                     device=torch.device("cpu"))
  with pytest.raises(ValueError, match="no activation span for layer 'blocks.9.mlp.fc1'"):
    preflight_streaming_svdq_sidecar(str(sidecar_dir),
                                     config,
                                     layers=[("blocks.9.mlp.fc1", TOY_DIM, TOY_DIM)],
                                     tp_path="none",
                                     tp_size=1,
                                     tp_group_ranks=[0],
                                     device=torch.device("cpu"))
  with pytest.raises(ValueError, match="full_in_features"):
    preflight_streaming_svdq_sidecar(str(sidecar_dir),
                                     config,
                                     layers=[("blocks.0.mlp.fc1", TOY_DIM, TOY_DIM * 2)],
                                     tp_path="none",
                                     tp_size=1,
                                     tp_group_ranks=[0],
                                     device=torch.device("cpu"))
  with pytest.raises(ValueError, match="local span"):
    manifest = json.loads((sidecar_dir / SVDQ_CALIBRATION_SPANS_MANIFEST).read_text("utf-8"))
    manifest["layers"]["blocks.0.mlp.fc1"]["span_width_kind"] = "global"
    tampered_sidecar = tmp_path / "global-sidecar"
    shutil.copytree(sidecar_dir, tampered_sidecar)
    (tampered_sidecar / SVDQ_CALIBRATION_SPANS_MANIFEST).write_text(json.dumps(manifest),
                                                                    encoding="utf-8")
    preflight_streaming_svdq_sidecar(str(tampered_sidecar),
                                     config,
                                     layers=layers,
                                     tp_path="none",
                                     tp_size=1,
                                     tp_group_ranks=[0],
                                     device=torch.device("cpu"))


def test_convert_cli_accepts_streaming_ptq_with_a_sidecar(tmp_path: Path, capsys) -> None:
  """`--streaming --quantize-config svdq_<family>_r<rank> --svdq-config calibration_spans_path`."""

  from cache_dit.quantization import converter

  root = tmp_path / "model"
  _write_source_model(root)
  sidecar_dir = tmp_path / "sidecar"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_dir))
  args = converter._get_args([
    str(root), "--save-dir",
    str(root), "--streaming", "--quantize-config", "svdq_w2a4_r32", "--svdq-config",
    f"calibration_spans_path={sidecar_dir}"
  ])
  assert args.streaming and args.quantize_type == "svdq_w2a4_r32"
  assert args.svdq_kwargs["calibration_spans_path"] == str(sidecar_dir)
  # Post-training quantization defaults to activation smoothing on the CLI.
  assert args.svdq_kwargs["smooth_strategy"] == "activation"
  assert args.tp_size == 1

  # `--parallel-config tp=2` writes native per-rank checkpoints, so a topology-free sidecar is
  # rejected with an explicit topology message.
  with pytest.raises(SystemExit) as excinfo:
    converter._get_args([
      str(root), "--save-dir",
      str(root), "--streaming", "--quantize-config", "svdq_w2a4_r32", "--svdq-config",
      f"calibration_spans_path={sidecar_dir}", "--parallel-config", "tp=2"
    ])
  assert excinfo.value.code == 2
  stderr = capsys.readouterr().err
  assert "Traceback" not in stderr and "tp_path" in stderr and "native" in stderr

  # Without the sidecar the run fails closed with the sidecar contract, not a traceback.
  with pytest.raises(SystemExit) as excinfo:
    converter._get_args(
      [str(root), "--save-dir",
       str(root), "--streaming", "--quantize-config", "svdq_w2a4_r32"])
  assert excinfo.value.code == 2
  stderr = capsys.readouterr().err
  assert "Traceback" not in stderr
  assert "calibration_spans_path" in stderr and "build_svdq_calibration_spans" in stderr

  # Non-streaming SVDQ PTQ stays rejected.
  with pytest.raises(SystemExit) as excinfo:
    converter._get_args([
      str(root), "--save-dir",
      str(root), "--quantize-config", "svdq_w2a4_r32", "--svdq-config",
      f"calibration_spans_path={sidecar_dir}"
    ])
  assert excinfo.value.code == 2
  stderr = capsys.readouterr().err
  assert "Traceback" not in stderr and "PTQ" in stderr

  # A sidecar that belongs to another family is rejected at the gate that builds the config.
  other = tmp_path / "other-sidecar"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w4a8_r32", tmp_path),
                               _calibrate, str(other))
  with pytest.raises(SystemExit) as excinfo:
    converter._get_args([
      str(root), "--save-dir",
      str(root), "--streaming", "--quantize-config", "svdq_w2a4_r32", "--svdq-config",
      f"calibration_spans_path={other}"
    ])
  assert excinfo.value.code == 2
  assert "Traceback" not in capsys.readouterr().err

  # Streaming PTQ cannot be combined with `few_shot` or a fused MLP post-pass.
  with pytest.raises(SystemExit) as excinfo:
    converter._get_args([
      str(root), "--save-dir",
      str(root), "--streaming", "--quantize-config", "svdq_w2a4_r32", "--svdq-config",
      f"calibration_spans_path={sidecar_dir},fused_mlp=true"
    ])
  assert excinfo.value.code == 2
  capsys.readouterr()


def test_sidecar_opening_rejects_multi_transformer_pipelines(tmp_path: Path) -> None:
  """One sidecar covers one module, so a two-transformer pipeline fails closed."""

  sidecar_dir = tmp_path / "sidecar"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_dir))
  config = _streaming_config("svdq_w2a4_r32", sidecar_dir)
  model_index = {
    "_class_name": "StreamingToyPipeline",
    "transformer": ["tests.quantization._streaming_toy", "StreamingToyTransformer"],
    "transformer_2": ["tests.quantization._streaming_toy", "StreamingToyTransformer"],
  }
  with pytest.raises(ValueError, match="exactly one transformer component"):
    _open_streaming_svdq_sidecar(config,
                                 model_index=model_index,
                                 device=torch.device("cpu"),
                                 tp_path="none",
                                 tp_size=1,
                                 tp_group_ranks=[0],
                                 tp_rank=0)
  provider, digest = _open_streaming_svdq_sidecar(
    config,
    model_index={
      "_class_name": "StreamingToyPipeline",
      "transformer": ["tests.quantization._streaming_toy", "StreamingToyTransformer"],
    },
    device=torch.device("cpu"),
    tp_path="none",
    tp_size=1,
    tp_group_ranks=[0],
    tp_rank=0,
  )
  assert digest == provider.digest == calibration_spans_sha256(str(sidecar_dir))


def test_layer_preflight_reads_local_geometry_from_the_binding(tmp_path: Path) -> None:
  root = tmp_path / "model"
  _write_source_model(root)
  sidecar_dir = tmp_path / "sidecar"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_dir))
  config = _streaming_config("svdq_w2a4_r32", sidecar_dir)
  cls = StreamingToyTransformer
  shell = _build_component_shell(cls,
                                 _load_component_config(cls, root / "transformer" /
                                                        "config.json")).to(dtype=torch.bfloat16)
  source_index = SourceWeightIndex.load(root / "transformer")
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=config,
                          source_index=source_index,
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)
  provider = SidecarSpanProvider(str(sidecar_dir), tp_rank=0)
  digest = _preflight_streaming_svdq_sidecar_layers(provider,
                                                    config, {"transformer": binding},
                                                    ["transformer"],
                                                    device=torch.device("cpu"),
                                                    tp_path="none",
                                                    tp_size=1,
                                                    tp_group_ranks=[0],
                                                    tp_rank=0)
  assert digest == provider.digest


def test_streamed_svdq_module_uses_the_context_span(tmp_path: Path) -> None:
  """The per-job quantization step resolves the span through the shared job context."""

  root = tmp_path / "model"
  _write_source_model(root)
  sidecar_dir = tmp_path / "sidecar"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_dir))
  config = _streaming_config("svdq_w2a4_r32", sidecar_dir)
  cls = StreamingToyTransformer
  shell = _build_component_shell(cls,
                                 _load_component_config(cls, root / "transformer" /
                                                        "config.json")).to(dtype=torch.bfloat16)
  source_index = SourceWeightIndex.load(root / "transformer")
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=config,
                          source_index=source_index,
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)
  job = next(job for job in binding.jobs
             if isinstance(job, LinearJob) and job.svdq_entry is not None)
  linear = torch.nn.Linear(int(job.local_shape[0]),
                           int(job.local_shape[1]),
                           bias=job.has_bias,
                           dtype=torch.bfloat16)
  provider = SidecarSpanProvider(str(sidecar_dir), tp_rank=0)
  context = SvdqJobContext(config=config, spans=provider, component="transformer")
  module = _svdq_quantized_module(job, linear, context, torch.device("cpu"))
  assert module.__class__.__name__.startswith("SVDQ")
  # Without a provider the PTQ layer cannot be quantized: it needs an activation span.
  with pytest.raises(ValueError, match="requires representative activations|activation_span"):
    _svdq_quantized_module(job, linear, SvdqJobContext(config=config, component="transformer"),
                           torch.device("cpu"))


# TP2 binding geometry, loader without sidecar, CLI gates and sidecar collective sync


def _write_top_manifest_for_component(root: Path, component_dir: Path, cls_ref: str) -> None:
  rel_dir = component_dir.relative_to(root).as_posix()
  (root / "quant_manifest.json").write_text(
    json.dumps({
      "format": "cache_dit_quantized_pipeline",
      "version": 1,
      "pipeline_class": "cache_dit_test.DummyPipeline",
      "source_model": str(root),
      "components": {
        "transformer": {
          "manifest": f"{rel_dir}/component_manifest.json",
          "config": f"{rel_dir}/config.json",
          "class": cls_ref,
          "serialization": "svdq",
          "tp_sharded": False,
        }
      },
      "local_components": ["transformer"],
      "tp_size": 1,
    }),
    encoding="utf-8",
  )


@pytest.mark.parametrize(
  "quant_type",
  ("svdq_int4_r32", "svdq_nvfp4_r32", "svdq_fp8_r32", "svdq_w4a8_r32", "svdq_w2a4_r32"),
)
@pytest.mark.parametrize(("dim", "hidden"), ((96, 96), (192, 96)))
def test_ptq_build_binding_expected_geometry_every_tp_rank(
  tmp_path: Path,
  quant_type: str,
  dim: int,
  hidden: int,
) -> None:
  """TP2 PTQ bindings predict every rank's padded geometry for partial-group K."""

  from tests.quantization.test_streaming_svdq import (
    _local_tp_shell,
    _toy_tp_plan,
    _write_tp_source_model,
  )

  root = tmp_path / "tp-model"
  model = _write_tp_source_model(root, dim=dim, hidden=hidden)
  plan = _toy_tp_plan(model, 2)
  sidecar_dir = tmp_path / "tp-sidecar"

  def calibrate(model=None, **kwargs):
    with torch.no_grad():
      model(torch.randn(2, 4, dim, dtype=torch.bfloat16))

  producer_cfg = QuantizeConfig(backend="cache_dit",
                                quant_type=quant_type,
                                calibrate_fn=calibrate,
                                serialize_to=str(tmp_path / "tp-producer"),
                                regional_quantize=False,
                                exclude_layers=[],
                                svdq_kwargs={"quantize_device": "cpu"})
  build_svdq_calibration_spans(model, producer_cfg, calibrate, str(sidecar_dir))
  config = _streaming_config(quant_type, sidecar_dir)
  index = SourceWeightIndex.load(root / "transformer")
  bindings = {}
  for tp_rank in (0, 1):
    bindings[tp_rank] = build_binding(
      component="transformer",
      shell=_local_tp_shell(dim=dim, hidden=hidden, plan=plan, tp_size=2, tp_rank=tp_rank),
      config=config,
      source_index=index,
      tp_plan=plan,
      tp_size=2,
      tp_rank=tp_rank,
      torch_dtype=torch.bfloat16,
    )
  assert bindings[0].structural_digests() == bindings[1].structural_digests()
  for binding in bindings.values():
    for other_rank, other in bindings.items():
      assert binding.expected_geometry(other_rank) == other.geometry_summary()


def test_ptq_build_binding_expected_geometry_differs_across_tp_ranks(tmp_path: Path) -> None:
  """Rank-different local geometry must be predicted per tp_rank, never rank-agnostic."""
  from tests.quantization.test_streaming_svdq import (
    _local_tp_shell,
    _toy_tp_plan,
    _write_tp_source_model,
  )

  quant_type = "svdq_w2a4_r32"
  dim, hidden = 96, 101
  root = tmp_path / "uneven-tp-model"
  model = _write_tp_source_model(root, dim=dim, hidden=hidden)
  plan = _toy_tp_plan(model, 2)
  sidecar_dir = tmp_path / "uneven-tp-sidecar"

  def calibrate(model=None, **kwargs):
    with torch.no_grad():
      model(torch.randn(2, 4, dim, dtype=torch.bfloat16))

  producer_cfg = QuantizeConfig(backend="cache_dit",
                                quant_type=quant_type,
                                calibrate_fn=calibrate,
                                serialize_to=str(tmp_path / "uneven-tp-producer"),
                                regional_quantize=False,
                                exclude_layers=[],
                                svdq_kwargs={"quantize_device": "cpu"})
  build_svdq_calibration_spans(model, producer_cfg, calibrate, str(sidecar_dir))
  config = _streaming_config(quant_type, sidecar_dir)
  index = SourceWeightIndex.load(root / "transformer")
  bindings = {
    tp_rank:
    build_binding(
      component="transformer",
      shell=_local_tp_shell(dim=dim, hidden=hidden, plan=plan, tp_size=2, tp_rank=tp_rank),
      config=config,
      source_index=index,
      tp_plan=plan,
      tp_size=2,
      tp_rank=tp_rank,
      torch_dtype=torch.bfloat16,
    )
    for tp_rank in (0, 1)
  }
  assert bindings[0].structural_digests() == bindings[1].structural_digests()
  assert bindings[0].geometry_summary() != bindings[1].geometry_summary()
  assert bindings[0].expected_geometry(0) != bindings[0].expected_geometry(1)
  for binding in bindings.values():
    for other_rank, other in bindings.items():
      assert binding.expected_geometry(other_rank) == other.geometry_summary()


def _run_cpu_dequant_forward(module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
  """Run the module's full block forward on CPU from each SVDQ layer's dequantized weight.

  SVDQ fused forward kernels only ship for CUDA sm120+, so the pure-torch `linear` pass uses the
  loaded module's real packed weights/scales/low-rank factors via `dequantize_weight()`.
  """

  for sub in module.modules():
    if callable(getattr(sub, "dequantize_weight", None)):
      weight = sub.dequantize_weight()
      if hasattr(sub, "in_features") and weight.shape[1] != int(sub.in_features):
        weight = weight[:, :int(sub.in_features)]
      if hasattr(sub, "out_features") and weight.shape[0] != int(sub.out_features):
        weight = weight[:int(sub.out_features)]
      bias = getattr(sub, "bias", None)
      if bias is not None:
        bias = bias[:weight.shape[0]]

      def _forward(inp, _weight=weight, _bias=bias):
        return torch.nn.functional.linear(
          inp.float(), _weight.to(device=inp.device, dtype=torch.float32),
          (None if _bias is None else _bias.to(device=inp.device, dtype=torch.float32))).to(
            dtype=inp.dtype)

      sub.forward = _forward
  with torch.no_grad():
    return module(x)


def test_streamed_ptq_pipeline_loader_runs_after_sidecar_deletion(tmp_path: Path) -> None:
  """Streaming PTQ checkpoints load via component and pipeline loaders without the sidecar."""

  from cache_dit.quantization.serialization import (
    _class_ref,
    load_quantized_pipeline_components,
  )

  component_dir, _stats, extra = _stream_component(tmp_path, "svdq_w4a8_r32")
  root = extra["root"]
  provider = extra["provider"]
  _write_top_manifest_for_component(root, component_dir, _class_ref(StreamingToyTransformer))

  cls = StreamingToyTransformer
  shell_cfg = _load_component_config(cls, root / "transformer" / "config.json")
  shell = _build_component_shell(cls, shell_cfg).to(dtype=torch.bfloat16)
  reference = load_quantized_component(shell, component_dir, device=torch.device("cpu"))
  x = torch.randn(2, 5, TOY_DIM, dtype=torch.bfloat16)
  reference_out = _run_cpu_dequant_forward(reference, x)

  shutil.rmtree(provider.sidecar_dir)
  loaded_components = load_quantized_pipeline_components(root, device=torch.device("cpu"))
  loaded = loaded_components["transformer"]
  fresh_shell = _build_component_shell(cls, shell_cfg).to(dtype=torch.bfloat16)
  loaded_direct = load_quantized_component(fresh_shell, component_dir, device=torch.device("cpu"))
  for name, module in (("pipeline", loaded), ("component", loaded_direct)):
    for key, tensor in reference.state_dict().items():
      assert torch.equal(tensor, module.state_dict()[key]), (name, key)
    assert torch.equal(_run_cpu_dequant_forward(module, x), reference_out), name


@pytest.mark.parametrize("quant_type", ("svdq_w4a8_r32", "svdq_fp8_r32"))
def test_non_streaming_component_and_pipeline_loaders_skip_sidecar_after_save(
  tmp_path: Path,
  quant_type: str,
) -> None:
  """`save_quantized_component`/`save_quantized_pipeline` style saves load without the sidecar."""

  import cache_dit
  from cache_dit.quantization.serialization import (
    _class_ref,
    _save_component_config,
    load_quantized_pipeline_components,
    save_quantized_component,
  )

  sidecar_dir, _summary = _sidecar_for_toy(tmp_path, quant_type)
  root = tmp_path / f"{quant_type}-ckpt-root"
  component_dir = root / "cache_dit_quant" / "transformer"
  ckpt_file = component_dir / f"{quant_type}.safetensors"
  cfg = QuantizeConfig(
    backend="cache_dit",
    quant_type=quant_type,
    serialize_to=str(ckpt_file),
    regional_quantize=False,
    exclude_layers=[],
    svdq_kwargs={
      "quantize_device": "cpu",
      "calibration_spans_path": str(sidecar_dir)
    },
  )
  quantized = cache_dit.quantize(_toy_model(), cfg)
  save_quantized_component(quantized, component_dir, "transformer", cfg)
  _save_component_config(quantized, component_dir)
  _write_top_manifest_for_component(root, component_dir, _class_ref(type(quantized)))
  shutil.rmtree(sidecar_dir)

  cls = StreamingToyTransformer
  shell_cfg = _load_component_config(cls, component_dir / "config.json")
  shell = _build_component_shell(cls, shell_cfg).to(dtype=torch.bfloat16)
  direct = load_quantized_component(shell, component_dir, device=torch.device("cpu"))
  piped = load_quantized_pipeline_components(root, device=torch.device("cpu"))["transformer"]
  x = torch.randn(2, 5, TOY_DIM, dtype=torch.bfloat16)
  expected_out = _run_cpu_dequant_forward(quantized, x)
  for loaded in (direct, piped):
    for key, tensor in quantized.state_dict().items():
      assert torch.equal(tensor, loaded.state_dict()[key]), (quant_type, key)
    assert torch.equal(_run_cpu_dequant_forward(loaded, x), expected_out), quant_type


def _sidecar_for_toy(tmp_path: Path, quant_type: str) -> tuple[Path, dict]:
  sidecar_dir = tmp_path / f"toy-sidecar-{quant_type}"
  summary = build_svdq_calibration_spans(_toy_model(), _producer_config(quant_type, tmp_path),
                                         _calibrate, str(sidecar_dir))
  return sidecar_dir, summary


def test_sidecar_preflights_use_sync_phase_labels_and_consensus(monkeypatch,
                                                                tmp_path: Path) -> None:
  """Both sidecar preflight helpers run through `_sync_phase` and check digest consensus."""

  from cache_dit.quantization.streaming import runner as runner_mod
  from cache_dit.quantization.streaming.runner import (
    _consensus_sidecar_digest,
    _open_streaming_svdq_sidecar_synced,
    _preflight_streaming_svdq_sidecar_layers_synced,
  )

  sidecar_dir, _summary = _sidecar_for_toy(tmp_path, "svdq_w2a4_r32")
  config = _streaming_config("svdq_w2a4_r32", sidecar_dir)
  model_index = {
    "_class_name": "StreamingToyPipeline",
    "transformer": ["tests.quantization._streaming_toy", "StreamingToyTransformer"],
  }
  real_sync_phase = runner_mod._sync_phase
  labels = []

  def spy_sync_phase(dist, world_size, label, fn):
    labels.append(label)
    return real_sync_phase(dist, world_size, label, fn)

  monkeypatch.setattr(runner_mod, "_sync_phase", spy_sync_phase)
  provider, digest = _open_streaming_svdq_sidecar_synced(None,
                                                         1,
                                                         "sidecar-preflight",
                                                         config=config,
                                                         model_index=model_index,
                                                         device=torch.device("cpu"),
                                                         tp_path="none",
                                                         tp_size=1,
                                                         tp_group_ranks=[0],
                                                         tp_rank=0)
  assert digest == provider.digest == calibration_spans_sha256(str(sidecar_dir))

  root = tmp_path / "binding-model"
  _write_source_model(root)
  cls = StreamingToyTransformer
  shell = _build_component_shell(cls,
                                 _load_component_config(cls, root / "transformer" /
                                                        "config.json")).to(dtype=torch.bfloat16)
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=config,
                          source_index=SourceWeightIndex.load(root / "transformer"),
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)
  layer_digest = _preflight_streaming_svdq_sidecar_layers_synced(None,
                                                                 1,
                                                                 "sidecar-layer-preflight",
                                                                 provider,
                                                                 config, {"transformer": binding},
                                                                 ["transformer"],
                                                                 device=torch.device("cpu"),
                                                                 tp_path="none",
                                                                 tp_size=1,
                                                                 tp_group_ranks=[0],
                                                                 tp_rank=0)
  assert layer_digest == provider.digest
  assert labels == ["sidecar-preflight", "sidecar-layer-preflight"]

  assert _consensus_sidecar_digest([{"value": "a"}, {"value": "a"}]) == "a"
  assert _consensus_sidecar_digest([{"value": None}, {"value": None}]) is None
  with pytest.raises(RuntimeError, match="sidecar.*digest mismatch across ranks"):
    _consensus_sidecar_digest([{"value": "a"}, {"value": "b"}])


def _sidecar_gloo_worker(rank: int, init_method: str, scenario: str, sidecar_a: str, sidecar_b: str,
                         out_dir: str) -> None:
  import datetime
  import torch.distributed as dist

  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  from cache_dit.quantization.streaming.runner import (
    _open_streaming_svdq_sidecar_synced,
    _preflight_streaming_svdq_sidecar_layers_synced,
  )

  dist.init_process_group("gloo",
                          rank=rank,
                          world_size=2,
                          init_method=init_method,
                          timeout=datetime.timedelta(seconds=60))
  outcome: dict = {"ok": False}
  try:
    config_a = _streaming_config("svdq_w2a4_r32", Path(sidecar_a))
    model_index = {
      "_class_name": "StreamingToyPipeline",
      "transformer": ["tests.quantization._streaming_toy", "StreamingToyTransformer"],
    }
    if scenario == "open_agree":
      provider, digest = _open_streaming_svdq_sidecar_synced(dist,
                                                             2,
                                                             "sidecar-preflight",
                                                             config=config_a,
                                                             model_index=model_index,
                                                             device=torch.device("cpu"),
                                                             tp_path="none",
                                                             tp_size=1,
                                                             tp_group_ranks=[0],
                                                             tp_rank=0)
      outcome["digest"] = digest
      outcome["provider_digest"] = provider.digest
      outcome["ok"] = True
    elif scenario == "layer_agree":
      provider = SidecarSpanProvider(sidecar_a, tp_rank=0)
      root = Path(out_dir) / f"layer_model_{rank}"
      _write_source_model(root)
      cls = StreamingToyTransformer
      shell = _build_component_shell(
        cls, _load_component_config(cls,
                                    root / "transformer" / "config.json")).to(dtype=torch.bfloat16)
      binding = build_binding(component="transformer",
                              shell=shell,
                              config=config_a,
                              source_index=SourceWeightIndex.load(root / "transformer"),
                              tp_plan=None,
                              tp_size=1,
                              tp_rank=0,
                              torch_dtype=torch.bfloat16)
      digest = _preflight_streaming_svdq_sidecar_layers_synced(dist,
                                                               2,
                                                               "sidecar-layer-preflight",
                                                               provider,
                                                               config_a, {"transformer": binding},
                                                               ["transformer"],
                                                               device=torch.device("cpu"),
                                                               tp_path="none",
                                                               tp_size=1,
                                                               tp_group_ranks=[0],
                                                               tp_rank=0)
      outcome["digest"] = digest
      outcome["ok"] = True
    elif scenario == "open_asymmetric_failure":
      try:
        _open_streaming_svdq_sidecar_synced(dist,
                                            2,
                                            "sidecar-preflight",
                                            config=config_a,
                                            model_index=model_index,
                                            device=torch.device("cpu"),
                                            tp_path="none" if rank == 0 else "legacy",
                                            tp_size=1,
                                            tp_group_ranks=[0],
                                            tp_rank=0)
        outcome["fatal"] = "expected sidecar-preflight RuntimeError was not raised"
      except Exception as exc:  # noqa: BLE001 - outcome asserted in the parent test
        outcome["raised"] = f"{type(exc).__name__}: {exc}"
        outcome["ok"] = True
    elif scenario == "digest_mismatch":
      try:
        _open_streaming_svdq_sidecar_synced(
          dist,
          2,
          "sidecar-preflight",
          config=(_streaming_config("svdq_w2a4_r32", Path(sidecar_a))
                  if rank == 0 else _streaming_config("svdq_w2a4_r32", Path(sidecar_b))),
          model_index=model_index,
          device=torch.device("cpu"),
          tp_path="none",
          tp_size=1,
          tp_group_ranks=[0],
          tp_rank=0)
        outcome["fatal"] = "expected cross-rank digest mismatch was not raised"
      except Exception as exc:  # noqa: BLE001 - outcome asserted in the parent test
        outcome["raised"] = f"{type(exc).__name__}: {exc}"
        outcome["ok"] = True
    else:
      outcome["fatal"] = f"unknown scenario {scenario!r}"
  finally:
    (Path(out_dir) / f"{scenario}_rank{rank}.json").write_text(json.dumps(outcome),
                                                               encoding="utf-8")
    dist.destroy_process_group()


def _join_gloo_processes(processes, timeout_seconds: float = 120.0) -> None:
  import time

  deadline = time.monotonic() + float(timeout_seconds)
  try:
    for process in processes:
      remaining = max(0.1, deadline - time.monotonic())
      process.join(remaining)
    alive = [process for process in processes if process.is_alive()]
    if alive:
      raise AssertionError(f"2-rank Gloo sidecar test timed out after {timeout_seconds}s")
    for process in processes:
      assert process.exitcode == 0, f"Gloo worker exited with code {process.exitcode}"
  finally:
    for process in processes:
      if process.is_alive():
        process.kill()
        process.join(5)


@pytest.mark.skipif(not torch.distributed.is_available()
                    or not torch.distributed.is_gloo_available(),
                    reason="torch.distributed Gloo is unavailable")
@pytest.mark.parametrize("scenario", (
  "open_agree",
  "layer_agree",
  "open_asymmetric_failure",
  "digest_mismatch",
))
def test_sidecar_preflight_two_rank_gloo_consensus_and_fail_closed(tmp_path: Path,
                                                                   scenario: str) -> None:
  """Two-rank Gloo proof: preflight failures sync and mismatched sidecar digests fail closed."""

  import torch.multiprocessing as mp

  sidecar_a = tmp_path / "sidecar_a"
  sidecar_b = tmp_path / "sidecar_b"
  build_svdq_calibration_spans(_toy_model(), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_a))
  build_svdq_calibration_spans(_toy_model(seed=97), _producer_config("svdq_w2a4_r32", tmp_path),
                               _calibrate, str(sidecar_b))
  digest_a = calibration_spans_sha256(str(sidecar_a))
  digest_b = calibration_spans_sha256(str(sidecar_b))
  assert digest_a != digest_b

  init_method = f"file://{tmp_path / f'gloo_init_{scenario}'}"
  context = mp.get_context("spawn")
  processes = [
    context.Process(target=_sidecar_gloo_worker,
                    args=(rank, init_method, scenario, str(sidecar_a), str(sidecar_b),
                          str(tmp_path))) for rank in range(2)
  ]
  for process in processes:
    process.start()
  _join_gloo_processes(processes, timeout_seconds=120)

  outcomes = [
    json.loads((tmp_path / f"{scenario}_rank{rank}.json").read_text(encoding="utf-8"))
    for rank in range(2)
  ]
  for rank, outcome in enumerate(outcomes):
    assert outcome["ok"] is True, (rank, outcome)
    if scenario in ("open_agree", "layer_agree"):
      assert outcome["digest"] == digest_a
    elif scenario == "open_asymmetric_failure":
      message = outcome["raised"]
      assert message.startswith("RuntimeError:"), message
      assert "Streaming conversion sidecar-preflight failed on" in message
      assert "rank1" in message and "tp_path" in message
    elif scenario == "digest_mismatch":
      message = outcome["raised"]
      assert message.startswith("RuntimeError:"), message
      assert "sidecar" in message and "digest mismatch across ranks" in message


def test_cli_streaming_tp1_sidecar_topology_is_topology_free(tmp_path: Path) -> None:
  """`--parallel-config tp=1` normalizes to `tp_path='none'` and accepts a `none` sidecar."""

  from cache_dit.quantization import converter

  sidecar_dir, _summary = _sidecar_for_toy(tmp_path, "svdq_w2a4_r32")
  root = tmp_path / "model"
  _write_source_model(root)
  args = converter._get_args([
    str(root), "--save-dir",
    str(root), "--streaming", "--parallel-config", "tp=1", "--quantize-config", "svdq_w2a4_r32",
    "--svdq-config", f"calibration_spans_path={sidecar_dir}"
  ])
  assert args.tp_size == 1 and args.streaming

  native_dir = tmp_path / "native-sidecar"
  shutil.copytree(sidecar_dir, native_dir)
  manifest = json.loads((native_dir / SVDQ_CALIBRATION_SPANS_MANIFEST).read_text(encoding="utf-8"))
  manifest["tp_path"] = "native"
  (native_dir / SVDQ_CALIBRATION_SPANS_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
  with pytest.raises(SystemExit) as excinfo:
    converter._get_args([
      str(root), "--save-dir",
      str(root), "--streaming", "--parallel-config", "tp=1", "--quantize-config", "svdq_w2a4_r32",
      "--svdq-config", f"calibration_spans_path={native_dir}"
    ])
  assert excinfo.value.code == 2

  preflight_streaming_svdq_sidecar(str(sidecar_dir),
                                   _streaming_config("svdq_w2a4_r32", sidecar_dir),
                                   layers=[("blocks.0.mlp.fc1", TOY_DIM, TOY_DIM)],
                                   tp_path="none",
                                   tp_size=1,
                                   tp_group_ranks=[0],
                                   device=torch.device("cpu"))


def test_cli_streaming_sidecar_transformer_count_gate_is_clean(tmp_path: Path, capsys) -> None:
  """Multi-transformer and transformer-less stubs exit 2 at the gate without a traceback."""

  from cache_dit.quantization import converter

  sidecar_dir, _summary = _sidecar_for_toy(tmp_path, "svdq_w2a4_r32")
  for tag, model_index in (
    ("multi", {
      "_class_name": "StubPipeline",
      "transformer": ["stub_pkg.stub_mod", "StubTransformerA"],
      "transformer_2": ["stub_pkg.stub_mod", "StubTransformerB"],
    }),
    ("none", {
      "_class_name": "StubPipeline",
      "text_encoder": ["stub_pkg.stub_mod", "StubEncoder"],
    }),
  ):
    root = tmp_path / f"stub-{tag}"
    root.mkdir()
    (root / "model_index.json").write_text(json.dumps(model_index), encoding="utf-8")
    argv = [
      str(root), "--save-dir",
      str(root), "--streaming", "--quantize-config", "svdq_w2a4_r32", "--svdq-config",
      f"calibration_spans_path={sidecar_dir}"
    ]
    with pytest.raises(SystemExit) as excinfo:
      converter.entrypoint(argv)
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "Traceback" not in stderr
    assert "exactly one transformer component" in stderr


def _cli_namespace(quant_type: str):
  from cache_dit.cli.entrypoint import get_base_args

  parser = get_base_args(parse=False)
  return parser.parse_args(["--quantize-config", quant_type])


@pytest.mark.parametrize("quant_type", ("svdq_int4_r32", "svdq_w2a4_r32", "svdq_nvfp4_r64"))
def test_resolve_cli_quantization_rejects_svdq_ptq_but_accepts_dq(quant_type: str) -> None:
  from cache_dit.cli.quantize import _resolve_cli_quantization

  args = _cli_namespace(quant_type)
  with pytest.raises(ValueError, match="cache-dit-convert") as excinfo:
    _resolve_cli_quantization(args)
  assert "sidecar" in str(excinfo.value) and "generate/serve" in str(excinfo.value)

  dq_args = _cli_namespace(f"{quant_type}_dq")
  _resolve_cli_quantization(dq_args)
  assert dq_args.quantize_type == f"{quant_type}_dq"
  assert dq_args.svdq_kwargs["smooth_strategy"] == "identity"


def test_generate_and_serve_reject_svdq_ptq_before_model_load(monkeypatch, capsys) -> None:
  """`generate` / `serve` CLI entries reject PTQ with exit 2 before touching the model loader."""

  import sys
  from cache_dit.cli import generate
  from cache_dit.cli.serve import cli as serve_cli

  loader_calls = []

  class _LoadedModel:

    def run(self):
      raise AssertionError("model must not run when PTQ CLI gate rejects the request")

  def fake_get_model(*args, **kwargs):
    loader_calls.append((args, kwargs))
    return _LoadedModel()

  monkeypatch.setattr(generate.ModelRegistry, "get_model", staticmethod(fake_get_model))

  monkeypatch.setattr(sys, "argv",
                      ["cache-dit-generate", "flux", "--quantize-config", "svdq_int4_r32"])
  with pytest.raises(SystemExit) as excinfo:
    generate.entrypoint()
  assert excinfo.value.code == 2
  stderr = capsys.readouterr().err
  assert "Traceback" not in stderr and "SVDQ PTQ" in stderr and "cache-dit-convert" in stderr

  monkeypatch.setattr(sys, "argv",
                      ["cache-dit-serve", "flux", "--quantize-config", "svdq_w2a4_r32"])
  with pytest.raises(SystemExit) as excinfo:
    serve_cli.get_serve_args()
  assert excinfo.value.code == 2
  stderr = capsys.readouterr().err
  assert "Traceback" not in stderr and "SVDQ PTQ" in stderr and "cache-dit-convert" in stderr
  assert loader_calls == []


def _sidecar_b_different(tmp_path: Path, quant_type: str = "svdq_w2a4_r32") -> tuple[Path, dict]:

  def cal_b(model=None, **kwargs):
    gen = torch.Generator().manual_seed(99)
    batches = [torch.randn(2, 5, TOY_DIM, generator=gen, dtype=torch.bfloat16) for _ in range(2)]
    with torch.no_grad():
      for batch in batches:
        model(batch)

  prod_b = QuantizeConfig(backend="cache_dit",
                          quant_type=quant_type,
                          calibrate_fn=cal_b,
                          serialize_to=str(tmp_path / "b_ser"),
                          regional_quantize=False,
                          exclude_layers=[],
                          svdq_kwargs={"quantize_device": "cpu"})
  sidecar_b = tmp_path / "sidecar_b"
  summary_b = build_svdq_calibration_spans(_toy_model(), prod_b, cal_b, str(sidecar_b))
  return sidecar_b, summary_b


def test_sidecar_lazy_spans_bound_to_opened_manifest_under_swap(tmp_path: Path) -> None:
  """Lazy spans verify against the opened manifest; pre-warmed spans come from owned memory."""
  from cache_dit.quantization.svdquant.calibration_spans import (
    load_svdq_sidecar_spans,
    sidecar_rank_file_name,
  )

  sidecar_a, summary_a = _sidecar_for_toy(tmp_path / "a_src", "svdq_w2a4_r32")
  sidecar_b, summary_b = _sidecar_b_different(tmp_path / "b_src", "svdq_w2a4_r32")

  expected_a = load_svdq_sidecar_spans(str(sidecar_a), tp_rank=0)
  expected_b = load_svdq_sidecar_spans(str(sidecar_b), tp_rank=0)
  assert summary_b["sidecar_digest"] != summary_a["sidecar_digest"]
  assert any(not torch.equal(expected_a[k], expected_b[k]) for k in expected_a), (
    "test setup must produce genuinely different span values between sidecar A and sidecar B")

  rank_name = sidecar_rank_file_name(0)
  backup_a = tmp_path / "sidecar_a_pristine"
  shutil.copytree(sidecar_a, backup_a)

  # Lazy load without pre-warm: replacing the directory fails hash checks vs manifest A.
  provider_lazy = SidecarSpanProvider(str(sidecar_a), tp_rank=0)
  shutil.rmtree(sidecar_a)
  shutil.copytree(sidecar_b, sidecar_a)
  with pytest.raises(ValueError) as excinfo:
    provider_lazy.activation_span(next(iter(expected_a)))
  assert str(excinfo.value).strip()
  assert provider_lazy.digest == summary_a["sidecar_digest"]

  # Lazy load without pre-warm: overwriting the rank file in place also fails hash checks.
  shutil.rmtree(sidecar_a)
  shutil.copytree(backup_a, sidecar_a)
  provider_lazy_inplace = SidecarSpanProvider(str(sidecar_a), tp_rank=0)
  shutil.copyfile(sidecar_b / rank_name, sidecar_a / rank_name)
  with pytest.raises(ValueError):
    provider_lazy_inplace.activation_span(next(iter(expected_a)))
  assert provider_lazy_inplace.digest == summary_a["sidecar_digest"]

  # Pre-warmed cache: verified spans are owned memory, immune to in-place overwrite and deletion.
  shutil.rmtree(sidecar_a)
  shutil.copytree(backup_a, sidecar_a)
  provider_warm = SidecarSpanProvider(str(sidecar_a), tp_rank=0)
  provider_warm.spans()
  shutil.copyfile(sidecar_b / rank_name, sidecar_a / rank_name)
  for layer, span_a in expected_a.items():
    assert torch.equal(provider_warm.activation_span(layer), span_a)
  shutil.rmtree(sidecar_a)
  shutil.copytree(sidecar_b, sidecar_a)
  for layer, span_a in expected_a.items():
    assert torch.equal(provider_warm.activation_span(layer), span_a)


def test_sidecar_layer_preflight_verifies_hashes_and_warms_memory_cache(tmp_path: Path) -> None:
  """Layer preflight rejects a corrupted rank file before Phase E and pre-warms verified spans."""
  from safetensors.torch import load_file, save_file

  from cache_dit.quantization.svdquant.calibration_spans import sidecar_rank_file_name
  from tests.quantization.test_streaming_svdq import _write_source_model

  sidecar_a, _summary_a = _sidecar_for_toy(tmp_path / "src", "svdq_w2a4_r32")
  backup_a = tmp_path / "pristine_sidecar"
  shutil.copytree(sidecar_a, backup_a)

  config = _streaming_config("svdq_w2a4_r32", sidecar_a)
  root = tmp_path / "binding-source"
  _write_source_model(root)
  cls = StreamingToyTransformer
  shell = _build_component_shell(cls,
                                 _load_component_config(cls, root / "transformer" /
                                                        "config.json")).to(dtype=torch.bfloat16)
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=config,
                          source_index=SourceWeightIndex.load(root / "transformer"),
                          tp_plan=None,
                          tp_size=1,
                          tp_rank=0,
                          torch_dtype=torch.bfloat16)

  from cache_dit.quantization.svdquant.calibration_spans import load_svdq_sidecar_spans

  expected = load_svdq_sidecar_spans(str(backup_a), tp_rank=0)
  rank_file = sidecar_a / sidecar_rank_file_name(0)
  tensors = load_file(str(rank_file))
  first_key = sorted(tensors)[0]
  tensors[first_key] = tensors[first_key] + 1.0
  save_file(tensors, str(rank_file))

  # Failed preflight must not cache tampered spans: once pristine files are restored, a later
  # lazy load on the same provider still returns only pristine values.
  provider_bad = SidecarSpanProvider(str(sidecar_a), tp_rank=0)
  with pytest.raises(ValueError) as excinfo:
    _preflight_streaming_svdq_sidecar_layers(provider_bad,
                                             config, {"transformer": binding}, ["transformer"],
                                             device=torch.device("cpu"),
                                             tp_path="none",
                                             tp_size=1,
                                             tp_group_ranks=[0],
                                             tp_rank=0)
  assert str(excinfo.value).strip()
  shutil.rmtree(sidecar_a)
  shutil.copytree(backup_a, sidecar_a)
  for layer, span in expected.items():
    assert torch.equal(provider_bad.activation_span(layer), span)

  sidecar_b, _summary_b = _sidecar_b_different(tmp_path / "b_src", "svdq_w2a4_r32")
  provider_ok = SidecarSpanProvider(str(sidecar_a), tp_rank=0)
  digest = _preflight_streaming_svdq_sidecar_layers(provider_ok,
                                                    config, {"transformer": binding},
                                                    ["transformer"],
                                                    device=torch.device("cpu"),
                                                    tp_path="none",
                                                    tp_size=1,
                                                    tp_group_ranks=[0],
                                                    tp_rank=0)
  assert digest == provider_ok.digest

  # Preflight warmed owned in-memory spans: an in-place rank-file overwrite (same inode) and
  # subsequent directory removal cannot change what the provider serves in Phase E.
  shutil.copyfile(sidecar_b / sidecar_rank_file_name(0), rank_file)
  for layer, span in expected.items():
    assert torch.equal(provider_ok.activation_span(layer), span)
  shutil.rmtree(sidecar_a)
  for layer, span in expected.items():
    assert torch.equal(provider_ok.activation_span(layer), span)

  # A provider that never ran preflight has no cache and fails once the sidecar is gone.
  shutil.copytree(backup_a, sidecar_a)
  provider_cold = SidecarSpanProvider(str(sidecar_a), tp_rank=0)
  shutil.rmtree(sidecar_a)
  with pytest.raises(ValueError):
    provider_cold.activation_span(next(iter(expected)))


@pytest.mark.parametrize(
  "quant_type,extra_svdq",
  (("svdq_int4_r32", {}), ("svdq_w2a4_r32", {
    "packed_a4_stages": 3,
    "packed_a4_inner_group": 2
  })),
)
def test_quant_config_snapshot_omits_sidecar_path_and_keeps_other_keys(
  tmp_path: Path,
  quant_type: str,
  extra_svdq: dict,
) -> None:
  """quant_config.json drops calibration_spans_path and keeps other resolved svdq_kwargs keys."""
  from cache_dit.quantization.config import _SVDQ_KWARGS_DEFAULTS
  from cache_dit.quantization.svdquant.ptq import _build_quant_config_snapshot

  svdq_kwargs = {"quantize_device": "cpu", **extra_svdq}
  config = QuantizeConfig(backend="cache_dit",
                          quant_type=quant_type,
                          calibrate_fn=_calibrate,
                          serialize_to=str(tmp_path / f"{quant_type}-snap"),
                          regional_quantize=False,
                          exclude_layers=[],
                          svdq_kwargs=svdq_kwargs)
  kwargs_resolved = config.get_svdq_kwargs()
  checkpoint_path = str(tmp_path / f"{quant_type}.safetensors")
  snapshot = _build_quant_config_snapshot(checkpoint_path=checkpoint_path,
                                          quant_type=config.quant_type,
                                          rank=32,
                                          exclude_layers=list(config.exclude_layers or []),
                                          regional_quantize=bool(config.regional_quantize),
                                          repeated_blocks=config.repeated_blocks,
                                          verbose=bool(config.verbose),
                                          svdq_kwargs=kwargs_resolved,
                                          backend=config.backend)
  expected_keys = set(_SVDQ_KWARGS_DEFAULTS) - {"calibration_spans_path"}
  assert "calibration_spans_path" not in snapshot["svdq_kwargs"]
  assert set(snapshot["svdq_kwargs"]) == expected_keys
  expected_snapshot_kwargs = {
    key: value
    for key, value in kwargs_resolved.items() if key != "calibration_spans_path"
  }
  assert snapshot["svdq_kwargs"] == expected_snapshot_kwargs
  assert (snapshot["svdq_kwargs"]["packed_a4_stages"] == kwargs_resolved["packed_a4_stages"])
  assert "packed_a4_inner_group" in snapshot["svdq_kwargs"]
  assert snapshot["calibration_spans_sha256"] is None

  sidecar_dir, sc_summary = _sidecar_for_toy(tmp_path / f"sc_{quant_type}", quant_type)
  kw_side = dict(kwargs_resolved)
  kw_side["calibration_spans_path"] = str(sidecar_dir)
  snap_side = _build_quant_config_snapshot(checkpoint_path=checkpoint_path,
                                           quant_type=config.quant_type,
                                           rank=32,
                                           exclude_layers=list(config.exclude_layers or []),
                                           regional_quantize=bool(config.regional_quantize),
                                           repeated_blocks=config.repeated_blocks,
                                           verbose=bool(config.verbose),
                                           svdq_kwargs=kw_side,
                                           backend=config.backend)
  assert "calibration_spans_path" not in snap_side["svdq_kwargs"]
  assert set(snap_side["svdq_kwargs"]) == (set(kw_side) - {"calibration_spans_path"})
  assert snap_side["svdq_kwargs"]["packed_a4_stages"] == kw_side["packed_a4_stages"]
  assert str(sidecar_dir) not in json.dumps(snap_side)
  assert snap_side["calibration_spans_sha256"] == sc_summary["sidecar_digest"]
