"""Streaming SVDQ post-training conversion driven by a calibration-span sidecar."""

from __future__ import annotations

import json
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
    tampered = sidecar_dir / "global-manifest.json"
    manifest = json.loads((sidecar_dir / SVDQ_CALIBRATION_SPANS_MANIFEST).read_text("utf-8"))
    manifest["layers"]["blocks.0.mlp.fc1"]["span_width_kind"] = "global"
    tampered_sidecar = tmp_path / "global-sidecar"
    shutil.copytree(sidecar_dir, tampered_sidecar)
    (tampered_sidecar / SVDQ_CALIBRATION_SPANS_MANIFEST).write_text(json.dumps(manifest),
                                                                    encoding="utf-8")
    del tampered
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
  context = SvdqJobContext(config=config, spans=provider).__class__(config=config,
                                                                    spans=provider,
                                                                    component="transformer")
  module = _svdq_quantized_module(job, linear, context, torch.device("cpu"))
  assert module.__class__.__name__.startswith("SVDQ")
  # Without a provider the PTQ layer cannot be quantized: it needs an activation span.
  with pytest.raises(ValueError, match="requires representative activations|activation_span"):
    _svdq_quantized_module(job, linear, SvdqJobContext(config=config, component="transformer"),
                           torch.device("cpu"))
