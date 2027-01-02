"""Atomic text-encoder conversion for streaming checkpoints.

The streaming converter slices transformer components layer by layer; the primary text encoder
is converted as one atomic component instead. It is loaded whole, quantized through the regular
non-streaming text-encoder path, written in the standard component checkpoint format and tracked
with its own journal so ``--resume`` can skip or redo it without touching transformer journals.
"""

from __future__ import annotations

import gc
import hashlib
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Mapping

import torch

from ...logger import init_logger
from ..config import QuantizeConfig
from ..dispatch import quantize
from ..serialization import (
  _class_ref,
  _config_snapshot,
  _save_component_config,
  _serialization_kind,
  save_quantized_component,
)
from .journal import canonical_digest, read_json_strict, write_json_atomic
from .support import streaming_text_encoder_supported

logger = init_logger(__name__)

TEXT_ENCODER_JOURNAL = "text_encoder_journal.json"
_COMPONENT_MANIFEST = "component_manifest.json"
_COMPONENT_CONFIG = "config.json"
_JOURNAL_FORMAT = "cache_dit_streaming_text_encoder_journal"
_JOURNAL_VERSION = 1


def resolve_primary_text_encoder_name(model_index: Mapping[str, Any]) -> str | None:
  """Resolve the primary text-encoder component name from ``model_index.json``.

  Mirrors :func:`cache_dit.utils.parse_text_encoder` without requiring a pipeline instance:
  ``text_encoder_2`` on non-Hunyuan/non-Kandinsky pipelines, then ``text_encoder_3``, then
  ``vision_language_encoder`` on ``GlmImage*`` pipelines, then ``text_encoder``.

  :param model_index: Parsed ``model_index.json`` mapping.
  :returns: Component name, or ``None`` when the pipeline declares no primary text encoder.
  """

  pipeline_class = str(model_index.get("_class_name") or "")

  def declared(name: str) -> bool:
    raw = model_index.get(name)
    return isinstance(raw, (list, tuple)) and len(raw) >= 2

  if declared("text_encoder_2") and not pipeline_class.startswith(("Hunyuan", "Kandinsky")):
    return "text_encoder_2"
  if declared("text_encoder_3"):
    return "text_encoder_3"
  if declared("vision_language_encoder") and pipeline_class.startswith("GlmImage"):
    return "vision_language_encoder"
  if declared("text_encoder"):
    return "text_encoder"
  return None


def text_encoder_quantize_config(args: Any, text_type: str) -> QuantizeConfig:
  """Build the text-encoder quantization config shared with non-streaming conversion.

  Mirrors the text-encoder branch of :func:`cache_dit.quantization.converter.entrypoint`.

  :param args: Parsed ``cache_dit.convert`` arguments with resolved quantization options.
  :param text_type: Resolved text-encoder quant type.
  :returns: Validated text-encoder quantization config.
  """

  from ...cli.quantize import (
    _text_encoder_exclude_layers,
    _text_encoder_fp4_kwargs,
    build_quantize_config,
  )

  return build_quantize_config(
    args,
    quant_type=text_type,
    svdq_kwargs=None,
    fp8_fused_mlp=False,
    fp4_fused_mlp=False,
    fp4_kwargs=_text_encoder_fp4_kwargs(args, text_type),
    exclude_layers=_text_encoder_exclude_layers(),
  )


def _file_sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _artifact_files(component_dir: Path) -> dict[str, dict[str, Any]]:
  files: dict[str, dict[str, Any]] = {}
  for path in sorted(component_dir.iterdir(), key=lambda entry: entry.name):
    if path.name == TEXT_ENCODER_JOURNAL or not path.is_file():
      continue
    files[path.name] = {"bytes": path.stat().st_size, "sha256": _file_sha256(path)}
  return files


def _write_journal(component_dir: Path, payload: Mapping[str, Any]) -> None:
  write_json_atomic(component_dir / TEXT_ENCODER_JOURNAL, dict(payload))


def _load_journal(component_dir: Path) -> dict[str, Any] | None:
  path = component_dir / TEXT_ENCODER_JOURNAL
  if not path.is_file():
    return None
  payload = read_json_strict(path, "text encoder journal")
  if payload.get("format") != _JOURNAL_FORMAT:
    raise ValueError(f"Invalid text encoder journal format at {path}: {payload.get('format')!r}.")
  if payload.get("version") != _JOURNAL_VERSION:
    raise ValueError(f"Unsupported text encoder journal version at {path}: "
                     f"{payload.get('version')!r}.")
  return payload


def text_encoder_expected_identity(
  *,
  component: str,
  class_ref: str,
  config: QuantizeConfig,
) -> dict[str, Any]:
  """Return the journal identity fields a resumable text-encoder component must match.

  :param component: Pipeline component name.
  :param class_ref: ``module:qualname`` reference of the text-encoder class.
  :param config: Text-encoder quantization config.
  :returns: JSON-safe identity mapping recorded in the journal.
  """

  return {
    "component": component,
    "class": class_ref,
    "quant_type": config.quant_type,
    "serialization": _serialization_kind(config),
    "config_digest": canonical_digest(_config_snapshot(config)),
  }


def text_encoder_resume_action(
  component_dir: Path,
  *,
  expected: Mapping[str, Any],
  resume: bool,
) -> dict[str, Any]:
  """Decide how one atomic text-encoder component is handled before any write.

  :param component_dir: Component checkpoint directory (``cache_dit_quant/<name>``).
  :param expected: Expected journal identity fields.
  :param resume: Whether ``--resume`` was requested.
  :returns: ``{"action": "convert" | "redo" | "skip", "journal": payload | None}``.
  :raises FileExistsError: On existing artifacts without ``resume``.
  :raises ValueError: On resume state that cannot be proven to match this conversion.
  """

  component_dir = Path(component_dir)
  if component_dir.exists() and not component_dir.is_dir():
    raise FileExistsError(f"Text-encoder checkpoint path is not a directory: {component_dir}.")
  entries = [entry.name for entry in component_dir.iterdir()] if component_dir.is_dir() else []
  if not entries:
    return {"action": "convert", "journal": None}
  if not resume:
    raise FileExistsError(
      f"Text-encoder quantization artifacts already exist: {component_dir}; pass --resume to "
      "continue or remove them.")
  journal = _load_journal(component_dir)
  if journal is None:
    raise ValueError(
      f"Cannot resume streaming text-encoder checkpoint at {component_dir}: "
      f"{TEXT_ENCODER_JOURNAL} not found; remove the component directory or convert without "
      "--resume.")
  if not journal.get("complete"):
    return {"action": "redo", "journal": journal}
  for key, value in expected.items():
    if journal.get(key) != value:
      raise ValueError(
        f"Cannot resume streaming text-encoder checkpoint at {component_dir}: journal {key} "
        f"{journal.get(key)!r} does not match this conversion ({value!r}).")
  artifacts = journal.get("artifacts")
  if not isinstance(artifacts, Mapping) or not isinstance(artifacts.get("files"), Mapping):
    raise ValueError(f"Streaming text-encoder journal at {component_dir} has no artifact records.")
  recorded = artifacts["files"]
  output_digest = artifacts.get("output_digest")
  if not isinstance(output_digest, str) or canonical_digest(recorded) != output_digest:
    raise ValueError(
      f"Streaming text-encoder journal at {component_dir} has an invalid artifact digest.")
  present = {entry.name for entry in component_dir.iterdir() if entry.name != TEXT_ENCODER_JOURNAL}
  missing = sorted(set(recorded) - present)
  extra = sorted(present - set(recorded))
  if missing or extra:
    raise ValueError(
      f"Cannot resume streaming text-encoder checkpoint at {component_dir}: artifact files "
      f"differ from the journal (missing={missing[:8]}, unexpected={extra[:8]}).")
  actual = _artifact_files(component_dir)
  for name, record in recorded.items():
    if actual.get(name) != record:
      raise ValueError(
        f"Cannot resume streaming text-encoder checkpoint at {component_dir}: artifact "
        f"{name!r} digest changed since the journal was written.")
  return {"action": "skip", "journal": journal}


def clear_text_encoder_component_dir(component_dir: Path) -> None:
  """Remove every leftover entry inside one text-encoder component directory for a redo.

  Only entries directly inside ``component_dir`` are removed; the caller passes the dedicated
  ``cache_dit_quant/<component>`` directory, so no other component or source file is touched.

  :param component_dir: Component checkpoint directory to clear.
  """

  component_dir = Path(component_dir)
  if not component_dir.is_dir():
    return
  for entry in component_dir.iterdir():
    if entry.is_dir() and not entry.is_symlink():
      shutil.rmtree(entry)
    else:
      entry.unlink()


def text_encoder_disk_requirement(source_dir: Path, action: str) -> int:
  """Return conservative free-disk bytes one text-encoder conversion still needs.

  The quantized output is never larger than the source component tree, so the source byte total
  is a safe upper bound.

  :param source_dir: Source text-encoder component directory.
  :param action: Resume action (``convert``, ``redo`` or ``skip``).
  :returns: Required bytes, or ``0`` when a completed component is skipped.
  """

  if action == "skip":
    return 0
  total = 0
  for dirpath, _dirnames, filenames in os.walk(source_dir, followlinks=True):
    for filename in filenames:
      total += (Path(dirpath) / filename).stat().st_size
  return total


def _default_text_encoder_convert(
  *,
  component: str,
  source_dir: Path,
  component_dir: Path,
  cls: type,
  config: QuantizeConfig,
  device: torch.device,
) -> dict[str, Any]:
  module = cls.from_pretrained(str(source_dir), torch_dtype=torch.bfloat16, local_files_only=True)
  module = module.to(device=device).eval()
  # Cast floating parameters only: buffers such as rotary `inv_freq` keep their constructor
  # dtype (float32), which the loader validates against the rebuilt shell.
  for parameter in module.parameters():
    if parameter.dtype != torch.bfloat16:
      parameter.data = parameter.data.to(torch.bfloat16)
  quantized = quantize(module, quantize_config=config)
  del module
  try:
    _save_component_config(quantized, component_dir)
    manifest_path = save_quantized_component(quantized, component_dir, component, config)
    manifest = read_json_strict(manifest_path, "component manifest")
    quantized_layers = len(manifest.get("native_layers") or {})
  finally:
    del quantized
    gc.collect()
    if device.type == "cuda":
      torch.cuda.empty_cache()
  return {"quantized_layers": quantized_layers}


def convert_text_encoder_component(
  *,
  component: str,
  source_dir: Path,
  component_dir: Path,
  cls: type,
  config: QuantizeConfig,
  device: torch.device,
  resume: bool,
  convert_fn: Callable[[], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
  """Convert one atomic text-encoder component with journal-backed skip/redo semantics.

  :param component: Pipeline component name.
  :param source_dir: Source component directory holding the float text encoder.
  :param component_dir: Destination component checkpoint directory.
  :param cls: Text-encoder class resolved from ``model_index.json``.
  :param config: Text-encoder quantization config.
  :param device: Device the conversion runs on.
  :param resume: Whether ``--resume`` was requested.
  :param convert_fn: Optional injected writer used by unit tests; defaults to the real
    load/quantize/save path.
  :returns: Component stats dictionary used for the pipeline manifest and streaming report.
  :raises ValueError: If the config is outside the streaming text-encoder whitelist.
  """

  supported, reason = streaming_text_encoder_supported(config)
  if not supported:
    raise ValueError(
      f"Streaming text-encoder conversion does not support {config.quant_type!r}: {reason}")
  source_dir = Path(source_dir)
  component_dir = Path(component_dir)
  started = time.monotonic()
  class_ref = _class_ref(cls)
  expected = text_encoder_expected_identity(component=component, class_ref=class_ref, config=config)
  state = text_encoder_resume_action(component_dir, expected=expected, resume=resume)
  action = state["action"]
  if action == "skip":
    journal = state["journal"]
    artifacts = journal["artifacts"]
    manifest = read_json_strict(component_dir / _COMPONENT_MANIFEST, "component manifest")
    files = artifacts["files"]
    return {
      "component": component,
      "class": class_ref,
      "quant_type": config.quant_type,
      "serialization": expected["serialization"],
      "quantized_layers": len(manifest.get("native_layers") or {}),
      "output_bytes": sum(int(record["bytes"]) for record in files.values()),
      "output_files": len(files),
      "resumed": True,
      "recomputed": False,
      "artifact_digest": artifacts["output_digest"],
      "elapsed_seconds": round(time.monotonic() - started, 4),
    }
  if action == "redo":
    clear_text_encoder_component_dir(component_dir)
  elif component_dir.is_dir() and any(component_dir.iterdir()):
    raise FileExistsError(
      f"Text-encoder quantization artifacts already exist: {component_dir}; pass --resume to "
      "continue or remove them.")
  component_dir.mkdir(parents=True, exist_ok=True)
  pending = {
    "format": _JOURNAL_FORMAT,
    "version": _JOURNAL_VERSION,
    "complete": False,
    "artifacts": None
  }
  pending.update(expected)
  _write_journal(component_dir, pending)
  writer = convert_fn or (lambda: _default_text_encoder_convert(
    component=component,
    source_dir=source_dir,
    component_dir=component_dir,
    cls=cls,
    config=config,
    device=device,
  ))
  details = dict(writer() or {})
  files = _artifact_files(component_dir)
  for required in (_COMPONENT_MANIFEST, _COMPONENT_CONFIG):
    if required not in files:
      raise RuntimeError(
        f"Text-encoder conversion for {component!r} did not write {required} under "
        f"{component_dir}.")
  artifacts = {"files": files, "output_digest": canonical_digest(files)}
  complete = dict(pending)
  complete["complete"] = True
  complete["artifacts"] = artifacts
  _write_journal(component_dir, complete)
  return {
    "component": component,
    "class": class_ref,
    "quant_type": config.quant_type,
    "serialization": expected["serialization"],
    "quantized_layers": int(details.get("quantized_layers", 0)),
    "output_bytes": sum(int(record["bytes"]) for record in files.values()),
    "output_files": len(files),
    "resumed": False,
    "recomputed": action == "redo",
    "artifact_digest": artifacts["output_digest"],
    "elapsed_seconds": round(time.monotonic() - started, 4),
  }


def text_encoder_manifest_entry(
  *,
  save_dir: Path,
  component_dir: Path,
  class_ref: str,
  serialization: str,
) -> dict[str, Any]:
  """Build the pipeline-manifest ``components`` entry for one converted text encoder.

  The entry uses the same schema non-streaming conversion writes for an unsharded component.

  :param save_dir: Pipeline checkpoint root directory.
  :param component_dir: Converted component directory under ``cache_dit_quant/``.
  :param class_ref: ``module:qualname`` reference of the quantized component class.
  :param serialization: Serialization kind recorded by the component manifest.
  :returns: Manifest component entry with ``tp_sharded=False``.
  """

  save_dir = Path(save_dir)
  component_dir = Path(component_dir)
  return {
    "manifest": (component_dir / _COMPONENT_MANIFEST).relative_to(save_dir).as_posix(),
    "config": (component_dir / _COMPONENT_CONFIG).relative_to(save_dir).as_posix(),
    "class": class_ref,
    "serialization": serialization,
    "tp_sharded": False,
  }


def text_encoder_report(stats: Mapping[str, Any]) -> dict[str, Any]:
  """Return the ``streaming_report.json`` block for one text-encoder conversion.

  :param stats: Stats returned by :func:`convert_text_encoder_component`.
  :returns: JSON-safe report block.
  """

  return {
    "component": stats["component"],
    "quant_type": stats["quant_type"],
    "serialization": stats["serialization"],
    "output_bytes": stats["output_bytes"],
    "output_files": stats["output_files"],
    "resumed": stats["resumed"],
    "recomputed": stats["recomputed"],
    "quantized_layers": stats["quantized_layers"],
    "artifact_digest": stats["artifact_digest"],
    "elapsed_seconds": stats["elapsed_seconds"],
  }
