"""STREAM-1: bounded-memory streaming conversion, journal/writer, binding and loader tests."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cache_dit.config_specs import parse_byte_size
from cache_dit.distributed.tensor_parallel.layers import (
  ColumnParallelLinear,
  RowParallelLinear,
)
from cache_dit.distributed.tensor_parallel.plans import ActivationLayout, LinearShardSpec
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.native_select import select_native_targets
from cache_dit.quantization.streaming.binding import (
  SourceSlice,
  SourceWeightIndex,
  build_binding,
  plan_tensor_parallel,
)
from cache_dit.quantization.streaming.geometry import (
  col_local_len,
  column_slice_ranges,
  layer_packed_blocks,
  local_bias_len,
  local_linear_shape,
  packed_local_len,
  row_slice_range,
)
from cache_dit.quantization.streaming.journal import (
  INDEX_FILENAME,
  StreamingJournal,
  _file_index,
  build_index,
  validate_streaming_spec,
  write_json_atomic,
)
from cache_dit.quantization.streaming.runner import (
  DEFAULT_STREAMING_SHARD_SIZE,
  ExistingOutputReader,
  _emit_tensor,
  _storage_target_specs,
  _validate_exact_target_components,
)
from cache_dit.quantization.streaming.writer import ShardedSafetensorsWriter, storage_tensor_sha256
from tests.quantization._streaming_toy import (
  StreamingAttributeToy,
  StreamingBufferToy,
  StreamingConfigOnlyToyTransformer,
  StreamingCopyToyTransformer,
  StreamingHeadsConfigToyTransformer,
  StreamingPermuteToyTransformer,
  StreamingReturnedConfigToyTransformer,
  StreamingToyTransformer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER = REPO_ROOT / "tests" / "quantization" / "_streaming_convert_worker.py"
VISIBLE_ENV = "CACHE_DIT_STREAM_TEST_CUDA_VISIBLE_DEVICES"


def _visible_devices() -> list[str]:
  raw = os.getenv(VISIBLE_ENV, "0,1")
  return [entry.strip() for entry in raw.split(",") if entry.strip()]


def _gpu_available(required: int) -> bool:
  if not torch.cuda.is_available():
    return False
  if len(_visible_devices()) < required:
    return False
  if torch.cuda.device_count() < required:
    return False
  return torch.cuda.get_device_capability()[0] >= 12


requires_gpu1 = pytest.mark.skipif(not _gpu_available(1),
                                   reason="streaming conversion needs one sm120 GPU")
requires_gpu2 = pytest.mark.skipif(not _gpu_available(2),
                                   reason="streaming TP2 tests need two sm120 GPUs")


def _free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    return int(sock.getsockname()[1])


def _model_index(component: str, cls: type, library: str) -> str:
  return json.dumps(
    {
      "_class_name": "StreamingToyPipeline",
      component: [library, cls.__name__],
    },
    indent=2,
  )


def _write_source_model(root: Path,
                        cls: type = StreamingToyTransformer,
                        *,
                        dim: int = 32,
                        hidden: int = 48,
                        num_layers: int = 1,
                        heads: int = 2,
                        weights_dtype: torch.dtype = torch.bfloat16,
                        library: str = "tests.quantization._streaming_toy",
                        seed: int = 7) -> Path:
  component = root / "transformer"
  component.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(seed)
  model = cls(dim=dim, hidden=hidden, num_layers=num_layers, heads=heads).eval()
  state = {
    key: value.detach().cpu().to(weights_dtype).contiguous()
    for key, value in model.state_dict().items()
  }
  from safetensors.torch import save_file

  save_file(state,
            str(component / "diffusion_pytorch_model.safetensors"),
            metadata={"format": "pt"})
  model.save_config(str(component))
  (root / "model_index.json").write_text(_model_index("transformer", cls, library),
                                         encoding="utf-8")
  return model


def _source_index(root: Path) -> SourceWeightIndex:
  return SourceWeightIndex.load(root / "transformer")


def _toy_config(**overrides) -> QuantizeConfig:
  fields = {
    "backend": "cache_dit",
    "quant_type": "float8_per_row",
    "regional_quantize": False,
  }
  fields.update(overrides)
  return QuantizeConfig(**fields)


def _toy_shell(dim: int = 32,
               hidden: int = 48,
               num_layers: int = 1,
               heads: int = 2,
               dtype: torch.dtype | None = None) -> StreamingToyTransformer:
  with torch.device("meta"):
    shell = StreamingToyTransformer(dim=dim, hidden=hidden, num_layers=num_layers, heads=heads)
  if dtype is not None:
    shell = shell.to(dtype=dtype)
  return shell


# Size parser and CLI flags


def test_parse_byte_size_units() -> None:
  assert parse_byte_size("4GiB") == 4 * 2 ** 30
  assert parse_byte_size("4GB") == 4 * 10 ** 9
  assert parse_byte_size("1KiB") == 1024
  assert parse_byte_size("1KB") == 1000
  assert parse_byte_size("0.5GiB") == 2 ** 29
  assert parse_byte_size("2048B") == 2048
  assert parse_byte_size("2MiB") == 2 * 2 ** 20
  assert parse_byte_size("2MB") == 2 * 10 ** 6
  for value in ("0", "0GiB", "-1GiB", "4XB", "4Gi", "abc", "1.2.3GiB", ""):
    with pytest.raises(argparse.ArgumentTypeError):
      parse_byte_size(value)


def test_cli_streaming_flags_and_default_shard_size(tmp_path: Path) -> None:
  from cache_dit.quantization import converter

  root = tmp_path / "model"
  root.mkdir()
  base = [
    str(root), "--save-dir",
    str(root), "--quantize-config", "float8_per_row,backend=cache_dit"
  ]
  args = converter._get_args(base + ["--streaming"])
  assert args.streaming is True
  assert args.streaming_output_shard_size == 4 * 2 ** 30 == DEFAULT_STREAMING_SHARD_SIZE
  args = converter._get_args(base + ["--streaming", "--streaming-output-shard-size", "1GB"])
  assert args.streaming_output_shard_size == 10 ** 9
  args = converter._get_args(base + ["--streaming", "--streaming-output-shard-size", "2GiB"])
  assert args.streaming_output_shard_size == 2 * 2 ** 30
  args = converter._get_args(base + ["--streaming", "--auto-precision-plan", "plan.json"])
  assert args.auto_precision_plan == "plan.json"
  with pytest.raises(SystemExit):
    converter._get_args(base + ["--streaming-output-shard-size", "1GiB"])
  with pytest.raises(SystemExit):
    converter._get_args(base + ["--auto-precision-plan", "plan.json"])
  with pytest.raises(SystemExit):
    converter._get_args(base + ["--resume"])
  with pytest.raises(SystemExit):
    converter._get_args(base + ["--streaming", "--streaming-output-shard-size", "4XB"])
  with pytest.raises(SystemExit):
    converter._get_args(base + ["--streaming", "--workflow", "t2v"])
  with pytest.raises(SystemExit):
    converter._get_args(base + ["--streaming", "--torch-dtype", "float16"])
  with pytest.raises(SystemExit):
    converter._get_args([
      str(root), "--save-dir",
      str(root), "--quantize-config", "float8_per_row,text:float8_wo,backend=cache_dit",
      "--streaming"
    ])


# Writer and journal


def _read_safetensors_file(path: Path) -> dict[str, torch.Tensor]:
  from safetensors import safe_open

  with safe_open(str(path), framework="pt", device="cpu") as handle:
    return {key: handle.get_tensor(key) for key in handle.keys()}


def test_writer_multishard_alias_indivisible_and_faults(tmp_path: Path, monkeypatch) -> None:
  root = tmp_path / "shards"
  budget = 40
  writer = ShardedSafetensorsWriter(root, budget)
  values = [torch.arange(4, dtype=torch.float32) + index * 10 for index in range(5)]
  for index, tensor in enumerate(values):
    writer.add(f"t{index}", tensor)
  records = writer.close()
  assert [record.name for record in records] == [
    "weights-00000.safetensors", "weights-00001.safetensors", "weights-00002.safetensors"
  ]
  assert all(not record.indivisible for record in records)
  stored = {}
  for record in records:
    stored.update(_read_safetensors_file(root / record.name))
  assert set(stored) == {f"t{index}" for index in range(5)}
  for index, tensor in enumerate(values):
    assert torch.equal(stored[f"t{index}"], tensor)
  for record in records:
    for item in record.tensors:
      assert item.sha256 == storage_tensor_sha256(stored[item.key])

  alias_root = tmp_path / "alias"
  alias_writer = ShardedSafetensorsWriter(alias_root, 1024)
  base = torch.arange(16, dtype=torch.float32)
  alias_writer.add("left", base[:8])
  alias_writer.add("right", base[8:])
  records = alias_writer.close()
  stored = _read_safetensors_file(alias_root / records[0].name)
  assert torch.equal(stored["left"], base[:8])
  assert torch.equal(stored["right"], base[8:])

  big_root = tmp_path / "big"
  big_writer = ShardedSafetensorsWriter(big_root, 16)
  big_writer.add("big", torch.ones(8, dtype=torch.float32))
  big_writer.add("small", torch.ones(2, dtype=torch.float32))
  records = big_writer.close()
  assert records[0].indivisible is True
  assert records[0].tensors[0].key == "big"
  assert records[1].indivisible is False
  assert records[1].tensors[0].key == "small"

  import safetensors.torch as st

  fault_root = tmp_path / "fault"
  fault_writer = ShardedSafetensorsWriter(fault_root, 1024)
  fault_writer.add("x", torch.ones(4))
  monkeypatch.setattr(st, "save_file", lambda *args, **kwargs:
                      (_ for _ in ()).throw(RuntimeError("write boom")))
  with pytest.raises(RuntimeError, match="write boom"):
    fault_writer.flush()
  assert not (fault_root / "weights-00000.safetensors").exists()
  assert not (fault_root / "weights-00000.safetensors.partial").exists()


def test_writer_fp4_stores_uint8(tmp_path: Path) -> None:
  dtype = getattr(torch, "float4_e2m1fn_x2", None)
  if dtype is None:
    pytest.skip("torch has no float4_e2m1fn_x2 dtype")
  root = tmp_path / "fp4"
  writer = ShardedSafetensorsWriter(root, 1024)
  packed = torch.zeros((8, 16), dtype=torch.uint8).view(dtype)
  writer.add("qweight", packed)
  records = writer.close()
  stored = _read_safetensors_file(root / records[0].name)["qweight"]
  assert stored.dtype == torch.uint8
  assert tuple(stored.shape) == (8, 16)
  assert records[0].tensors[0].dtype == "torch.uint8"
  assert records[0].tensors[0].sha256 == storage_tensor_sha256(stored)
  assert _file_index("weights-00000.safetensors") == 0
  assert _file_index("weights-100000.safetensors") == 100000
  assert storage_tensor_sha256(torch.tensor(1.0, dtype=torch.bfloat16)) == storage_tensor_sha256(
    torch.tensor([1.0], dtype=torch.bfloat16))


def _make_journal(root: Path, *, tp_size: int = 1, tp_rank: int = 0, budget: int = 64):
  root.mkdir(parents=True, exist_ok=True)
  digests = {
    "source": "src",
    "config": "cfg",
    "tp_plan": "plan",
    "jobs": "jobs",
  }
  return StreamingJournal.create(root,
                                 component="transformer",
                                 tp_size=tp_size,
                                 tp_rank=tp_rank,
                                 shard_size_bytes=budget,
                                 digests=digests)


def test_journal_strict_resume_and_orphan_adoption(tmp_path: Path, monkeypatch) -> None:
  root = tmp_path / "comp"
  journal = _make_journal(root, budget=64)
  writer = ShardedSafetensorsWriter(root,
                                    64,
                                    start_file_index=journal.next_file_index(),
                                    existing_keys=journal.existing_keys(),
                                    on_file_written=journal.record_file)
  a = torch.ones(4, dtype=torch.bfloat16)
  writer.add("a", a)
  writer.close()
  specs = _storage_target_specs({
    "a": (tuple(a.shape), str(a.dtype)),
    "b": ((2, ), "torch.bfloat16"),
  })
  digests = {"source": "src", "config": "cfg", "tp_plan": "plan", "jobs": "jobs"}
  journal.validate_resume(root,
                          component="transformer",
                          tp_size=1,
                          tp_rank=0,
                          shard_size_bytes=64,
                          digests=digests,
                          target_specs=specs)
  for overrides, needle in (
    ({
      "shard_size_bytes": 32
    }, "shard_size_bytes"),
    ({
      "tp_size": 2
    }, "tp_size"),
    ({
      "tp_rank": 1
    }, "tp_rank"),
  ):
    resume_args = {
      "component": "transformer",
      "tp_size": 1,
      "tp_rank": 0,
      "shard_size_bytes": 64,
      "digests": digests,
      "target_specs": specs,
      **overrides,
    }
    with pytest.raises(ValueError, match=needle):
      journal.validate_resume(root, **resume_args)
  original_name = journal.payload["files"][0]["name"]
  journal.payload["files"][0]["name"] = "weights-00001.safetensors"
  with pytest.raises(ValueError, match="out of sequence"):
    journal.validate_resume(root,
                            component="transformer",
                            tp_size=1,
                            tp_rank=0,
                            shard_size_bytes=64,
                            digests=digests,
                            target_specs=specs)
  journal.payload["files"][0]["name"] = original_name
  journal.payload["output_bytes"] += 1
  with pytest.raises(ValueError, match="output_bytes"):
    journal.validate_resume(root,
                            component="transformer",
                            tp_size=1,
                            tp_rank=0,
                            shard_size_bytes=64,
                            digests=digests,
                            target_specs=specs)
  journal.payload["output_bytes"] -= 1
  with pytest.raises(ValueError, match="digest changed"):
    journal.validate_resume(root,
                            component="transformer",
                            tp_size=1,
                            tp_rank=0,
                            shard_size_bytes=64,
                            digests={
                              **digests, "source": "other"
                            },
                            target_specs=specs)
  with pytest.raises(ValueError, match="does not match the binding"):
    journal.validate_resume(root,
                            component="transformer",
                            tp_size=1,
                            tp_rank=0,
                            shard_size_bytes=64,
                            digests=digests,
                            target_specs={"a": ((4, ), "torch.float32")})
  # Truncated/corrupt shard is rejected.
  shard = root / "weights-00000.safetensors"
  original = shard.read_bytes()
  shard.write_bytes(original[:-3])
  with pytest.raises(ValueError, match="size"):
    journal.validate_resume(root,
                            component="transformer",
                            tp_size=1,
                            tp_rank=0,
                            shard_size_bytes=64,
                            digests=digests,
                            target_specs=specs)
  shard.write_bytes(original)

  # Corrupt / unknown / non-contiguous orphans are rejected without mutation.
  from safetensors.torch import save_file

  (root / "weights-00001.safetensors").write_bytes(b"not-safetensors")
  with pytest.raises(ValueError, match="corrupt"):
    journal.adopt_unrecorded_shards(root, expected_specs=specs, shard_size_bytes=64)
  (root / "weights-00001.safetensors").unlink()

  save_file({"unknown": torch.ones(2, dtype=torch.bfloat16)},
            str(root / "weights-00001.safetensors"))
  with pytest.raises(ValueError, match="unknown tensor"):
    journal.adopt_unrecorded_shards(root, expected_specs=specs, shard_size_bytes=64)
  (root / "weights-00001.safetensors").unlink()

  save_file({"b": torch.ones(2, dtype=torch.bfloat16)}, str(root / "weights-00002.safetensors"))
  with pytest.raises(ValueError, match="contiguous"):
    journal.adopt_unrecorded_shards(root, expected_specs=specs, shard_size_bytes=64)
  (root / "weights-00002.safetensors").unlink()

  save_file({"b": torch.ones(2, dtype=torch.float32)}, str(root / "weights-00001.safetensors"))
  with pytest.raises(ValueError, match="does not match the binding"):
    journal.adopt_unrecorded_shards(root, expected_specs=specs, shard_size_bytes=64)
  (root / "weights-00001.safetensors").unlink()

  b = torch.ones(2, dtype=torch.bfloat16)
  save_file({"b": b}, str(root / "weights-00001.safetensors"))
  journal2 = StreamingJournal.load(root)
  assert journal2 is not None
  adopted = journal2.adopt_unrecorded_shards(root, expected_specs=specs, shard_size_bytes=64)
  assert [record.name for record in adopted] == ["weights-00001.safetensors"]
  assert adopted[0].indivisible is False
  assert journal2.existing_keys() == {"a", "b"}
  reloaded = StreamingJournal.load(root)
  assert reloaded is not None and reloaded.existing_keys() == {"a", "b"}
  assert reloaded.output_bytes == 8 + 4

  # Stale partial cleanup.
  partial = root / "weights-00002.safetensors.partial"
  partial.write_bytes(b"partial")
  reloaded.validate_incomplete_resume_artifacts(root)
  assert not partial.exists()

  # Invalid indivisible flag in the journal payload fails closed.
  payload = json.loads((root / "streaming_journal.json").read_text())
  payload["files"][0]["indivisible"] = True
  (root / "streaming_journal.json").write_text(json.dumps(payload))
  tampered = StreamingJournal.load(root)
  assert tampered is not None
  with pytest.raises(ValueError, match="indivisible"):
    tampered.validate_resume(root,
                             component="transformer",
                             tp_size=1,
                             tp_rank=0,
                             shard_size_bytes=64,
                             digests=digests,
                             target_specs=specs)


def test_journal_rejects_partial_job_value_mismatch(tmp_path: Path) -> None:
  root = tmp_path / "mismatch"
  journal = _make_journal(root, budget=1024)
  writer = ShardedSafetensorsWriter(root, 1024, on_file_written=journal.record_file)
  writer.add("existing", torch.ones(4, dtype=torch.bfloat16))
  writer.close()
  reader = ExistingOutputReader(journal, root)
  try:
    writer2 = ShardedSafetensorsWriter(root, 1024, start_file_index=1)
    with pytest.raises(RuntimeError, match="Resume recomputation mismatch"):
      _emit_tensor(writer2, reader, {"existing"}, "existing", torch.zeros(4, dtype=torch.bfloat16))
    _emit_tensor(writer2, reader, {"existing"}, "existing", torch.ones(4, dtype=torch.bfloat16))
    nan_values = torch.tensor([1.0, float("nan"), 3.0, float("nan")], dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="Resume recomputation mismatch"):
      _emit_tensor(writer2, reader, {"existing"}, "existing", nan_values)
  finally:
    reader.close()

  nan_root = tmp_path / "nan"
  nan_journal = _make_journal(nan_root, budget=1024)
  nan_writer = ShardedSafetensorsWriter(nan_root, 1024, on_file_written=nan_journal.record_file)
  nan_values = torch.tensor([1.0, float("nan"), 3.0, float("nan")], dtype=torch.bfloat16)
  nan_writer.add("existing", nan_values)
  nan_writer.close()
  nan_reader = ExistingOutputReader(nan_journal, nan_root)
  try:
    resumed = ShardedSafetensorsWriter(nan_root, 1024, start_file_index=1)
    _emit_tensor(resumed, nan_reader, {"existing"}, "existing", nan_values.clone())
    different_mask = nan_values.clone()
    different_mask[1] = 2.0
    different_mask[2] = float("nan")
    with pytest.raises(RuntimeError, match="Resume recomputation mismatch"):
      _emit_tensor(resumed, nan_reader, {"existing"}, "existing", different_mask)
  finally:
    nan_reader.close()


def test_streaming_index_and_spec_validation(tmp_path: Path) -> None:
  comp = tmp_path / "comp"
  comp.mkdir()
  journal = _make_journal(comp, budget=1024)
  writer = ShardedSafetensorsWriter(comp, 1024, on_file_written=journal.record_file)
  writer.add("a", torch.ones(4, dtype=torch.bfloat16))
  records = writer.close()
  journal.mark_completed()
  index = build_index(records)
  write_json_atomic(comp / INDEX_FILENAME, index)
  manifest = {
    "streaming": {
      "format_version": 1,
      "weight_files": [records[0].name],
      "index": INDEX_FILENAME,
      "shard_size_bytes": 1024,
      "digests": journal.digests,
    }
  }
  parsed = validate_streaming_spec(manifest, comp)
  assert set(parsed["tensors"]) == {"a"}
  shard = comp / records[0].name
  original_shard = shard.read_bytes()
  stored = _read_safetensors_file(shard)
  stored["a"].view(torch.uint8).reshape(-1)[0] ^= 1
  from safetensors.torch import save_file

  save_file(stored, str(shard))
  assert shard.stat().st_size == len(original_shard)
  with pytest.raises(ValueError, match="SHA-256 mismatch"):
    validate_streaming_spec(manifest, comp)
  shard.write_bytes(original_shard)
  corrupt = dict(index)
  corrupt["tensors"] = {
    "a": {
      **index["tensors"]["a"],
      "shape": [99],
      "bytes": 99 * 2,
    }
  }
  write_json_atomic(comp / INDEX_FILENAME, corrupt)
  with pytest.raises(ValueError, match="metadata"):
    validate_streaming_spec(manifest, comp)


def test_streaming_loader_rejects_missing_unexpected_and_parameter_dtype(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import cache_dit.quantization.streaming.journal as journal_mod
  from cache_dit.quantization.serialization import (
    _load_streaming_native_tensors,
    _validate_streaming_native_entry,
  )

  index = {
    "tensors": {
      "weight": {
        "shape": [2, 2],
        "dtype": "torch.float32"
      }
    },
    "files": [],
  }
  monkeypatch.setattr(journal_mod, "_validate_streaming_spec_metadata",
                      lambda *_args, **_kwargs: index)
  manifest = {"streaming": {"weight_files": []}}
  with pytest.raises(ValueError, match="missing tensors"):
    _load_streaming_native_tensors(nn.Module(), tmp_path, manifest, {"weight", "bias"}, {}, {}, {})
  with pytest.raises(ValueError, match="unexpected tensors"):
    _load_streaming_native_tensors(nn.Module(), tmp_path, manifest, set(), {}, {}, {})

  target = torch.empty(2, 2, dtype=torch.bfloat16)
  with pytest.raises(ValueError, match="shape/dtype"):
    _validate_streaming_native_entry(nn.Module(), "weight", index["tensors"]["weight"], {}, {},
                                     {"weight": target})
  float_shell_target = torch.empty(2, 2, dtype=torch.float32)
  bf16_meta = {**index["tensors"]["weight"], "dtype": "torch.bfloat16"}
  _validate_streaming_native_entry(nn.Module(), "weight", bf16_meta, {}, {},
                                   {"weight": float_shell_target})
  with pytest.raises(ValueError, match="expected.*bfloat16"):
    _validate_streaming_native_entry(nn.Module(), "weight", index["tensors"]["weight"], {}, {},
                                     {"weight": float_shell_target})


def test_streaming_loader_rejects_unhashed_index_keys(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import cache_dit.quantization.streaming.journal as journal_mod
  from cache_dit.quantization.serialization import _load_streaming_native_tensors
  from safetensors.torch import save_file

  stored = {
    "weight": torch.arange(4, dtype=torch.bfloat16).reshape(2, 2),
    "bias": torch.arange(2, dtype=torch.bfloat16),
  }
  save_file(stored, str(tmp_path / "weights.safetensors"))
  complete_index = {
    "tensors": {
      key: {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": storage_tensor_sha256(value),
      }
      for key, value in stored.items()
    },
    "files": [],
  }
  manifest = {"streaming": {"weight_files": ["weights.safetensors"]}}
  for omitted in stored:
    partial_index = {
      **complete_index,
      "files": [{
        "name": "weights.safetensors",
        "keys": [key for key in stored if key != omitted],
      }],
    }
    monkeypatch.setattr(journal_mod,
                        "_validate_streaming_spec_metadata",
                        lambda *_args, _index=partial_index, **_kwargs: _index)
    with torch.device("meta"):
      module = nn.Linear(2, 2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=f"did not hash every indexed tensor.*{omitted}"):
      _load_streaming_native_tensors(module, tmp_path, manifest, set(stored), {}, {}, {})
    assert getattr(module, omitted).is_meta


# Geometry and binding


def test_geometry_packed_and_nondivisible_helpers() -> None:
  layer = {"packed_blocks": [1, 1]}
  assert column_slice_ranges(64, layer, 2, 0) == ((0, 16), (32, 48))
  assert column_slice_ranges(64, layer, 2, 1) == ((16, 32), (48, 64))
  assert packed_local_len(64, (1, 1), 2, 0) == 32
  assert layer_packed_blocks({"packed_blocks": [3, 1]}) == (3, 1)
  assert column_slice_ranges(32, {"packed_blocks": [3, 1]}, 2, 0) == ((0, 12), (24, 28))
  source_layer = {"packed_blocks": [1, 1], "source_out_features": [32, 32]}
  assert col_local_len(64, source_layer, 2, 0) == 32
  assert col_local_len(64, source_layer, 2, 1) == 32
  assert local_linear_shape("col", None, 2, 0, full_in=32, full_out=33) == (32, 17)
  assert local_linear_shape("col", None, 2, 1, full_in=32, full_out=33) == (32, 16)
  assert local_linear_shape("row", None, 2, 1, full_in=33, full_out=24) == (16, 24)
  assert local_linear_shape("replicate", None, 2, 1, full_in=33, full_out=24) == (33, 24)
  assert local_bias_len("col", None, 2, 1, full_out=33) == 16
  assert local_bias_len("row", None, 2, 1, full_out=33) == 33
  assert row_slice_range(33, 2, 1) == (17, 33)


def test_source_index_requires_consistent_index(tmp_path: Path) -> None:
  component = tmp_path / "transformer"
  component.mkdir()
  from safetensors.torch import save_file

  save_file({"a": torch.ones(2)}, str(component / "a.safetensors"))
  save_file({"b": torch.ones(2)}, str(component / "b.safetensors"))
  index = {
    "weight_map": {
      "a": "a.safetensors",
      "missing": "b.safetensors",
    }
  }
  (component / "model.safetensors.index.json").write_text(json.dumps(index))
  with pytest.raises(ValueError, match="mismatches the files"):
    SourceWeightIndex.load(component)


def test_build_binding_toy_meta_cast_and_target_keys(tmp_path: Path) -> None:
  root = tmp_path / "src"
  _write_source_model(root)
  index = _source_index(root)
  shell = _toy_shell(dtype=torch.float32)
  assert shell.proj_in.weight.dtype == torch.float32
  binding = build_binding(
    component="transformer",
    shell=shell,
    config=_toy_config(),
    source_index=index,
  )
  assert sorted(binding.native_layers) == [
    "blocks.0.attn.to_k", "blocks.0.attn.to_out", "blocks.0.attn.to_q", "blocks.0.attn.to_v",
    "blocks.0.mlp.fc1", "blocks.0.mlp.fc2", "proj_in", "proj_out"
  ]
  specs = binding.target_specs
  assert "blocks.0.attn.to_q.qweight" in specs
  assert "blocks.0.attn.to_q.wscales" in specs
  assert "blocks.0.attn.to_q.bias" in specs
  assert "proj_out.qweight" in specs
  assert "norm.weight" in specs and specs["norm.weight"][1] == "torch.bfloat16"
  assert binding.max_source_read_bytes() > 0
  assert binding.output_bytes() > 0
  required = binding.disk_requirement(4096)
  assert required["required_bytes"] >= binding.output_bytes()

  with pytest.raises(ValueError, match="bfloat16"):
    build_binding(
      component="transformer",
      shell=_toy_shell(),
      config=_toy_config(),
      source_index=index,
      torch_dtype=torch.float16,
    )


def test_build_binding_exclude_mixed_and_selection_parity(tmp_path: Path) -> None:
  root = tmp_path / "src"
  _write_source_model(root)
  index = _source_index(root)
  config = _toy_config(exclude_layers=["blocks.0.attn.to_q"])
  shell = _toy_shell()
  binding = build_binding(component="transformer", shell=shell, config=config, source_index=index)
  assert "blocks.0.attn.to_q" not in binding.native_layers
  bf16_job = next(job for job in binding.jobs
                  if getattr(job, "path", None) == "blocks.0.attn.to_q" and job.quant_type is None)
  assert [record.target_key for record in bf16_job.records
          ] == ["blocks.0.attn.to_q.weight", "blocks.0.attn.to_q.bias"]
  assert bf16_job.records[0].target_shape == (32, 32)
  assert bf16_job.records[0].target_dtype == "torch.bfloat16"

  # A structurally unsupported layer is skipped by the shared selection and becomes a BF16
  # copy job so the native_layers key set matches online quantization.
  shell16 = _toy_shell(dtype=torch.bfloat16)
  shell16.blocks[0].attn.to_q.weight = nn.Parameter(
    torch.empty(32, device="meta", dtype=torch.bfloat16))
  selection = select_native_targets(
    shell16,
    _toy_config(),
    allowed_types=frozenset({
      "float8_per_row", "float8_per_tensor", "float8_per_block", "float8_weight_only", "nvfp4",
      "nvfp4_weight_only"
    }),
    label="cache-dit streaming",
    log_tag="STREAM",
  )
  assert "blocks.0.attn.to_q" in selection.skipped_layers
  assert "2D" in selection.skipped_layers["blocks.0.attn.to_q"]
  binding16 = build_binding(component="transformer",
                            shell=shell16,
                            config=_toy_config(),
                            source_index=index)
  assert sorted(binding16.native_layers) == sorted(target.full_name for target in selection.targets)
  skipped_job = next(job for job in binding16.jobs
                     if getattr(job, "path", None) == "blocks.0.attn.to_q")
  assert skipped_job.quant_type is None


def test_build_binding_exact_targets_and_precision_plan(tmp_path: Path) -> None:
  root = tmp_path / "src"
  _write_source_model(root)
  index = _source_index(root)
  shell = _toy_shell()
  names = [
    "blocks.0.attn.to_q", "blocks.0.attn.to_k", "blocks.0.attn.to_v", "blocks.0.attn.to_out",
    "blocks.0.mlp.fc1", "blocks.0.mlp.fc2", "proj_in", "proj_out"
  ]
  exact = {name: "bf16" for name in names}
  exact["proj_in"] = "float8_weight_only"
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=_toy_config(precision_plan=None),
                          source_index=index,
                          exact_targets=exact)
  assert list(binding.native_layers) == ["proj_in"]
  assert binding.native_layers["proj_in"]["type"] == "QW8A16Linear"
  assert "proj_out.weight" in binding.target_specs
  partial = dict(exact)
  partial.pop("proj_out")
  with pytest.raises(ValueError, match="incomplete"):
    build_binding(component="transformer",
                  shell=shell,
                  config=_toy_config(),
                  source_index=index,
                  exact_targets=partial)
  with pytest.raises(ValueError, match="unknown or non-linear"):
    build_binding(component="transformer",
                  shell=shell,
                  config=_toy_config(),
                  source_index=index,
                  exact_targets={
                    **exact, "missing.layer": "bf16"
                  })
  with pytest.raises(ValueError, match="unsupported target"):
    build_binding(component="transformer",
                  shell=shell,
                  config=_toy_config(),
                  source_index=index,
                  exact_targets={
                    **exact, "proj_in": "int8"
                  })
  excluded = _toy_config(exclude_layers=["proj_in"])
  with pytest.raises(ValueError, match="exclude_layers"):
    build_binding(component="transformer",
                  shell=shell,
                  config=excluded,
                  source_index=index,
                  exact_targets=exact)

  plan_config = _toy_config(precision_plan={"proj_in": "float8_weight_only"})
  binding = build_binding(component="transformer",
                          shell=shell,
                          config=plan_config,
                          source_index=index)
  assert binding.native_layers["proj_in"]["type"] == "QW8A16Linear"
  assert binding.native_layers["proj_out"]["type"] == "QW8A8Linear"
  with pytest.raises(ValueError, match="precision_plan contains"):
    bad_config = _toy_config(precision_plan={"proj_in": "int8"})
    build_binding(component="transformer", shell=shell, config=bad_config, source_index=index)


def test_ap_exact_plan_replays_only_plain_linears_and_binds_resume_digest(tmp_path: Path) -> None:
  """AP plans are class/coverage checked and never fuzzy-matched to fused or custom modules."""

  from cache_dit.quantization.streaming.exact_plan import load_streaming_exact_plan

  root = tmp_path / "src"
  _write_source_model(root)
  index = _source_index(root)
  names = [
    "blocks.0.attn.to_q", "blocks.0.attn.to_k", "blocks.0.attn.to_v", "blocks.0.attn.to_out",
    "blocks.0.mlp.fc1", "blocks.0.mlp.fc2", "proj_in", "proj_out"
  ]
  high = {"proj_in": "float8_weight_only", "proj_out": "bf16"}
  low = {name: "float8_per_row" for name in names if name not in high}
  plan = {
    "format_version": 1,
    "match": "exact",
    "model": {
      "class": "tests.quantization._streaming_toy:StreamingToyTransformer",
      "candidate_fingerprint": "3bbf165a0323b91482a1507aee714827c4f3637acc56de54c668f5fc2211d280",
    },
    "low_quant_type": "float8_per_row",
    "high_layers": high,
    "low_layers": low,
    "candidate_layers": sorted(names),
    "supported_low_layers": sorted(names),
    "topology": {
      "world_size": 1
    },
    "report": {
      "policy": "observer"
    },
  }
  binding = build_binding(
    component="transformer",
    shell=_toy_shell(),
    config=_toy_config(),
    source_index=index,
    exact_plan=plan,
  )
  assert set(binding.native_layers) == set(low) | {"proj_in"}
  assert "proj_out" not in binding.native_layers
  assert binding.native_layers["proj_in"]["type"] == "QW8A16Linear"
  assert binding.auto_precision["high_layers"] == high
  assert binding.auto_precision_source_world_size == 1
  changed_report = json.loads(json.dumps(plan))
  changed_report["report"]["policy"] = "fixed_role"
  changed = build_binding(
    component="transformer",
    shell=_toy_shell(),
    config=_toy_config(),
    source_index=index,
    exact_plan=changed_report,
  )
  assert changed.structural_job_digest == binding.structural_job_digest
  assert changed.config_digest != binding.config_digest

  # Produced by the AP-5 build_auto_precision_plan schema (c890bb85), including full metadata.
  ap5 = json.loads(json.dumps(plan))
  ap5["fp4_kwargs"] = {}
  ap5["layer_metadata"] = {}
  for name in names:
    shape = [48, 32] if name.endswith("fc1") else [32, 48] if name.endswith("fc2") else [32, 32]
    ap5["layer_metadata"][name] = {
      "candidate_names": [name],
      "num_params": shape[0] * shape[1],
      "weight_shape": shape,
      "low_reason": None,
      "high_reason": None,
      "shard_mode": None,
      "tp_size": 1,
      "has_bias": True,
    }
  ap5["model"]["candidate_fingerprint"] = (
    "f41936ebdf0d52403f8f5d0b8cdde416c390f9827d46925f3a15ecb1fa4a75f7")
  ap5_binding = build_binding(
    component="transformer",
    shell=_toy_shell(),
    config=_toy_config(),
    source_index=index,
    exact_plan=ap5,
  )
  assert set(ap5_binding.native_layers) == set(low) | {"proj_in"}
  bad_shape = json.loads(json.dumps(ap5))
  bad_shape["layer_metadata"]["proj_in"]["weight_shape"] = [64, 32]
  with pytest.raises(ValueError, match="geometry/support changed"):
    build_binding(
      component="transformer",
      shell=_toy_shell(),
      config=_toy_config(),
      source_index=index,
      exact_plan=bad_shape,
    )
  bad_shard = json.loads(json.dumps(ap5))
  bad_shard["layer_metadata"]["proj_in"].update({"shard_mode": "colwise", "tp_size": 2})
  with pytest.raises(ValueError, match="geometry/support changed"):
    build_binding(
      component="transformer",
      shell=_toy_shell(),
      config=_toy_config(),
      source_index=index,
      exact_plan=bad_shard,
    )

  nvfp4 = json.loads(json.dumps(ap5))
  nvfp4["low_quant_type"] = "nvfp4"
  nvfp4["low_layers"] = {name: "nvfp4" for name in low}
  nvfp4["high_layers"] = {"proj_in": "bf16", "proj_out": "bf16"}
  nvfp4["fp4_kwargs"] = {"weight_scale_search": "4o6"}
  nvfp4_config = _toy_config(quant_type="nvfp4", fp4_kwargs={"weight_scale_search": "4o6"})
  nvfp4_binding = build_binding(
    component="transformer",
    shell=_toy_shell(),
    config=nvfp4_config,
    source_index=index,
    exact_plan=nvfp4,
  )
  assert set(nvfp4_binding.native_layers) == set(low)
  assert all(job.weight_scale_search == "4o6" for job in nvfp4_binding.jobs
             if getattr(job, "quant_type", None) is not None)
  with pytest.raises(ValueError, match="fp4_kwargs"):
    build_binding(
      component="transformer",
      shell=_toy_shell(),
      config=_toy_config(quant_type="nvfp4", fp4_kwargs={"weight_scale_search": "rtn"}),
      source_index=index,
      exact_plan=nvfp4,
    )

  bad_fingerprint = json.loads(json.dumps(plan))
  bad_fingerprint["model"]["candidate_fingerprint"] = "0" * 64
  with pytest.raises(ValueError, match="fingerprint mismatch"):
    build_binding(
      component="transformer",
      shell=_toy_shell(),
      config=_toy_config(),
      source_index=index,
      exact_plan=bad_fingerprint,
    )
  with pytest.raises(ValueError, match="fingerprint mismatch"):
    build_binding(
      component="transformer",
      shell=_toy_shell(dim=64),
      config=_toy_config(),
      source_index=index,
      exact_plan=plan,
    )
  expanded_shell = _toy_shell()
  expanded_shell.new_eligible = nn.Linear(32, 32, device="meta", dtype=torch.bfloat16)
  with pytest.raises(ValueError, match="candidate set changed"):
    build_binding(
      component="transformer",
      shell=expanded_shell,
      config=_toy_config(),
      source_index=index,
      exact_plan=plan,
    )

  incomplete = json.loads(json.dumps(plan))
  incomplete["candidate_layers"] = sorted([*names, "blocks.0.attn.fused_qkv"])
  with pytest.raises(ValueError, match="incomplete or fused"):
    build_binding(
      component="transformer",
      shell=_toy_shell(),
      config=_toy_config(),
      source_index=index,
      exact_plan=incomplete,
    )
  with pytest.raises(ValueError, match="does not support fused projections"):
    build_binding(
      component="transformer",
      shell=_toy_shell(),
      config=_toy_config(),
      source_index=index,
      tp_size=2,
      tp_plan={
        "tp_size": 2,
        "layers": {},
        "fused_projections": [{
          "target_path": "blocks.0.attn.fused_qkv"
        }],
      },
      exact_plan=plan,
    )

  plan_path = tmp_path / "plan.json"
  plan_path.write_text(json.dumps(plan), encoding="utf-8")
  assert load_streaming_exact_plan(plan_path)["low_layers"] == dict(sorted(low.items()))
  duplicate = json.dumps(plan).replace('"match": "exact"', '"match": "exact", "match": "exact"')
  plan_path.write_text(duplicate, encoding="utf-8")
  with pytest.raises(ValueError, match="Duplicate JSON key"):
    load_streaming_exact_plan(plan_path)


def test_exact_targets_require_complete_multi_component_coverage() -> None:
  components = ["transformer", "transformer_2"]
  _validate_exact_target_components({"transformer": {}, "transformer_2": {}}, components)
  for targets, needle in (
    ({
      "transformer": {}
    }, "missing=.*transformer_2"),
    ({
      "transformer": {},
      "transformer_2": {},
      "extra": {}
    }, "unexpected=.*extra"),
    ({
      "transformer": {},
      "transformer_typo": {}
    }, "missing=.*transformer_2"),
  ):
    with pytest.raises(ValueError, match=needle):
      _validate_exact_target_components(targets, components)
  with pytest.raises(TypeError, match="every component"):
    _validate_exact_target_components([], components)


def test_native_selection_conflict_precedes_exclude_for_unified_router() -> None:
  module = nn.Module()
  module.abcdef = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
  config = _toy_config(quant_type="nvfp4",
                       exclude_layers=["abcdef"],
                       precision_plan={
                         "abc": "float8_per_row",
                         "bcd": "nvfp4_weight_only",
                       })
  with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
    select_native_targets(module,
                          config,
                          allowed_types=frozenset({"float8_per_row", "nvfp4", "nvfp4_weight_only"}),
                          label="cache-dit streaming",
                          log_tag="STREAM",
                          resolve_conflicts=True)
  selection = select_native_targets(module,
                                    config,
                                    allowed_types=frozenset(
                                      {"float8_per_row", "nvfp4", "nvfp4_weight_only"}),
                                    label="cache-dit FP4",
                                    log_tag="FP4",
                                    resolve_conflicts=False)
  assert selection.targets == ()


@pytest.mark.parametrize("toy_cls,needle,key", [
  (StreamingBufferToy, "non-persistent buffer", "rope"),
  (StreamingAttributeToy, "tensor attribute", "freqs"),
])
def test_build_binding_rejects_nonpersistent_and_tensor_attributes(tmp_path: Path, toy_cls: type,
                                                                   needle: str, key: str) -> None:
  root = tmp_path / "src"
  component = root / "transformer"
  component.mkdir(parents=True)
  from safetensors.torch import save_file

  save_file(
    {
      "proj.weight": torch.ones(16, 16, dtype=torch.bfloat16),
      "proj.bias": torch.ones(16, dtype=torch.bfloat16),
    },
    str(component / "model.safetensors"),
  )
  with torch.device("meta"):
    shell = toy_cls()
  shell = shell.to(torch.bfloat16)
  index = SourceWeightIndex.load(component)
  with pytest.raises(ValueError, match=needle) as exc:
    build_binding(component="transformer", shell=shell, config=_toy_config(), source_index=index)
  assert key in str(exc.value)


@dataclass
class _FakeRuntime:
  tp_size: int = 2
  tp_rank: int = 0
  group_name: str = "tp"


class _WrapperToy(nn.Module):

  def __init__(self, tp_rank: int) -> None:
    super().__init__()
    runtime = _FakeRuntime(tp_rank=tp_rank)
    col_spec = LinearShardSpec(mode="colwise", full_in_features=32, full_out_features=24)
    col_layout = ActivationLayout(input_layout="replicate", output_layout="shard_last")
    local_col_out = local_linear_shape("col", None, 2, tp_rank, full_in=32, full_out=24)[1]
    self.col = ColumnParallelLinear(
      linear=nn.Linear(32, local_col_out, bias=True, device="meta", dtype=torch.bfloat16),
      runtime=runtime,
      shard_spec=col_spec,
      layout=col_layout,
    )
    row_spec = LinearShardSpec(mode="rowwise", full_in_features=32, full_out_features=24)
    row_layout = ActivationLayout(input_layout="shard_last", output_layout="replicate")
    local_row_in = local_linear_shape("row", None, 2, tp_rank, full_in=32, full_out=24)[0]
    self.row = RowParallelLinear(
      linear=nn.Linear(local_row_in, 24, bias=False, device="meta", dtype=torch.bfloat16),
      runtime=runtime,
      shard_spec=row_spec,
      layout=row_layout,
      bias=nn.Parameter(torch.empty(24, device="meta", dtype=torch.bfloat16), requires_grad=False),
    )
    packed_layer = {
      "mode": "col",
      "packed_blocks": [1, 1],
      "full_in_features": 64,
      "full_out_features": 64
    }
    packed_spec = LinearShardSpec(
      mode="colwise",
      packed_blocks=(1, 1),
      full_in_features=64,
      full_out_features=64,
    )
    packed_out = local_linear_shape("col", packed_layer, 2, tp_rank, full_in=64, full_out=64)[1]
    self.packed = ColumnParallelLinear(
      linear=nn.Linear(64, packed_out, bias=False, device="meta", dtype=torch.bfloat16),
      runtime=runtime,
      shard_spec=packed_spec,
      layout=col_layout,
    )


def test_build_binding_tp_geometry_slices_and_wrapper_keys(tmp_path: Path) -> None:
  from safetensors.torch import save_file

  component = tmp_path / "transformer"
  component.mkdir(parents=True)
  torch.manual_seed(0)
  save_file(
    {
      "col.weight": torch.randn(24, 32, dtype=torch.bfloat16),
      "col.bias": torch.randn(24, dtype=torch.bfloat16),
      "row.weight": torch.randn(24, 32, dtype=torch.bfloat16),
      "row.bias": torch.randn(24, dtype=torch.bfloat16),
      "packed.weight": torch.randn(64, 64, dtype=torch.bfloat16),
    },
    str(component / "model.safetensors"),
  )
  index = SourceWeightIndex.load(component)
  plan = {
    "tp_size": 2,
    "sequence_layout": "replicated",
    "classes": {},
    "layers": {
      "col": {
        "mode": "col",
        "full_in_features": 32,
        "full_out_features": 24,
        "packed_blocks": [1]
      },
      "row": {
        "mode": "row",
        "full_in_features": 32,
        "full_out_features": 24,
        "packed_blocks": [1]
      },
      "packed": {
        "mode": "col",
        "full_in_features": 64,
        "full_out_features": 64,
        "packed_blocks": [1, 1]
      },
    },
  }
  bindings = {}
  for tp_rank in (0, 1):
    bindings[tp_rank] = build_binding(
      component="transformer",
      shell=_WrapperToy(tp_rank),
      config=_toy_config(),
      source_index=index,
      tp_plan=plan,
      tp_size=2,
      tp_rank=tp_rank,
    )
  rank0, rank1 = bindings[0], bindings[1]
  assert sorted(rank0.native_layers) == ["col", "packed", "row"]
  assert rank0.structural_digests() == rank1.structural_digests()

  def _job(binding, path):
    return next(job for job in binding.jobs if getattr(job, "path", None) == path)

  col0, col1 = _job(rank0, "col"), _job(rank1, "col")
  assert col0.weight_slices == (SourceSlice("model.safetensors", row_range=(0, 12)), )
  assert col1.weight_slices == (SourceSlice("model.safetensors", row_range=(12, 24)), )
  assert col0.bias_slices == (SourceSlice("model.safetensors", row_range=(0, 12)), )
  assert col1.bias_slices == (SourceSlice("model.safetensors", row_range=(12, 24)), )
  assert col0.layer_entry == {"type": "QW8A8Linear", "mode": "per_row", "tp_mode": "colwise"}
  row0, row1 = _job(rank0, "row"), _job(rank1, "row")
  assert row0.weight_slices == (SourceSlice("model.safetensors", col_range=(0, 16)), )
  assert row1.weight_slices == (SourceSlice("model.safetensors", col_range=(16, 32)), )
  assert row0.bias_slices == (SourceSlice("model.safetensors"), )
  assert row0.records[0].target_shape == (24, 16)
  assert row0.layer_entry["tp_mode"] == "rowwise"
  packed0, packed1 = _job(rank0, "packed"), _job(rank1, "packed")
  assert packed0.weight_slices[0].row_range == (0, 16)
  assert packed0.weight_slices[1].row_range == (32, 48)
  assert packed1.weight_slices[0].row_range == (16, 32)
  assert packed1.weight_slices[1].row_range == (48, 64)
  assert rank0.expected_geometry(1) == rank1.geometry_summary()
  assert rank1.expected_geometry(0) == rank0.geometry_summary()
  assert rank0.output_bytes() == rank1.output_bytes()

  # Mixed BF16 wrapper target keys match _native_state_dict wrapper paths.
  exclude_config = _toy_config(exclude_layers=["col"])
  bf16_binding = build_binding(component="transformer",
                               shell=_WrapperToy(0),
                               config=exclude_config,
                               source_index=index,
                               tp_plan=plan,
                               tp_size=2,
                               tp_rank=0)
  col_job = _job(bf16_binding, "col")
  assert col_job.quant_type is None
  assert [record.target_key
          for record in col_job.records] == ["col.linear.weight", "col.linear.bias"]
  assert col_job.records[0].target_shape == (12, 32)
  assert col_job.records[1].target_shape == (12, )
  assert col_job.weight_slices[0].row_range == (0, 12)

  unsupported_plan = json.loads(json.dumps(plan))
  unsupported_plan["layers"]["packed"]["source_out_features"] = [32, 32]
  with pytest.raises(ValueError, match="source_out_features"):
    build_binding(component="transformer",
                  shell=_WrapperToy(0),
                  config=_toy_config(),
                  source_index=index,
                  tp_plan=unsupported_plan,
                  tp_size=2,
                  tp_rank=0)


class _RecordedPlanToy(nn.Module):
  """Toy shell whose planned form wraps one colwise Linear and keeps one replica Linear."""

  def __init__(self, *, planned: bool) -> None:
    super().__init__()
    if planned:
      self.col = ColumnParallelLinear(
        linear=nn.Linear(8, 6, bias=True, device="meta", dtype=torch.bfloat16),
        runtime=_FakeRuntime(tp_size=2, tp_rank=0),
        shard_spec=LinearShardSpec(mode="colwise", full_in_features=8, full_out_features=12),
        layout=ActivationLayout(input_layout="replicate", output_layout="shard_last"),
      )
    else:
      self.col = nn.Linear(8, 12, bias=True, device="meta", dtype=torch.bfloat16)
    self.rep = nn.Linear(8, 8, bias=True, device="meta", dtype=torch.bfloat16)


def test_recorded_auto_precision_plan_binds_checkpoint_geometry() -> None:
  """A source replay plan is recorded as the strict AP-4 plan of the written checkpoint."""

  from cache_dit.quantization.auto_precision_plan import (
    candidate_fingerprint,
    validate_auto_precision_plan_data,
    validate_auto_precision_plan_snapshot,
  )
  from cache_dit.quantization.precision_plan import LayerMeta
  from cache_dit.quantization.streaming.exact_plan import (
    _recorded_checkpoint_plan,
    validate_streaming_exact_plan,
  )

  config = _toy_config()
  metas = {
    "col":
    LayerMeta(full_name="col",
              candidate_names=("col", ),
              num_params=12 * 8,
              leaf_name="col",
              parent_path="",
              weight_shape=(12, 8),
              shard_mode="colwise",
              tp_size=2,
              has_bias=True),
    "rep":
    LayerMeta(full_name="rep",
              candidate_names=("rep", ),
              num_params=8 * 8,
              leaf_name="rep",
              parent_path="",
              weight_shape=(8, 8),
              tp_size=1,
              has_bias=True),
  }
  class_ref = f"{_RecordedPlanToy.__module__}:{_RecordedPlanToy.__qualname__}"
  source_plan = {
    "format_version": 1,
    "match": "exact",
    "model": {
      "class": class_ref,
      "candidate_fingerprint": "1" * 64,
    },
    "low_quant_type": "float8_per_row",
    "high_layers": {
      "rep": "float8_weight_only"
    },
    "low_layers": {
      "col": "float8_per_row"
    },
    "candidate_layers": ["col", "rep"],
    "supported_low_layers": ["col", "rep"],
    "topology": {
      "world_size": 1
    },
    "report": {
      "policy": "observer"
    },
  }
  # The source plan omits layer_metadata, so a manifest cannot restore it verbatim.
  with pytest.raises(ValueError, match="layer_metadata must contain exactly"):
    validate_auto_precision_plan_data(source_plan)
  recorded = _recorded_checkpoint_plan(validate_streaming_exact_plan(source_plan),
                                       metas,
                                       shell=_RecordedPlanToy(planned=True),
                                       config=config,
                                       tp_size=2)
  assert validate_auto_precision_plan_data(recorded) == recorded
  assert recorded["topology"] == {"world_size": 2}
  assert recorded["model"] == {
    "class":
    class_ref,
    "candidate_fingerprint":
    candidate_fingerprint(_RecordedPlanToy(planned=True), metas, {"world_size": 2}),
  }
  assert recorded["high_layers"] == {"rep": "float8_weight_only"}
  assert recorded["low_layers"] == {"col": "float8_per_row"}
  assert recorded["candidate_layers"] == ["col", "rep"]
  assert recorded["supported_low_layers"] == ["col", "rep"]
  assert recorded["fp4_kwargs"] == {}
  assert recorded["report"] == {"policy": "observer"}
  assert recorded["layer_metadata"] == {
    "col": {
      "candidate_names": ["col"],
      "num_params": 12 * 8,
      "weight_shape": [12, 8],
      "low_reason": None,
      "high_reason": None,
      "shard_mode": "colwise",
      "tp_size": 2,
      "has_bias": True,
    },
    "rep": {
      "candidate_names": ["rep"],
      "num_params": 8 * 8,
      "weight_shape": [8, 8],
      "low_reason": None,
      "high_reason": None,
      "shard_mode": None,
      "tp_size": 1,
      "has_bias": True,
    },
  }

  shell = _RecordedPlanToy(planned=False)
  tp_plan = {
    "tp_size": 2,
    "layers": {
      "col": {
        "mode": "colwise",
        "full_in_features": 8,
        "full_out_features": 12
      },
    },
    "fused_projections": [],
  }
  restored = validate_auto_precision_plan_snapshot(shell,
                                                   config,
                                                   recorded,
                                                   topology={"world_size": 2},
                                                   unsharded_tp_plan=tp_plan)
  assert restored["layer_metadata"] == recorded["layer_metadata"]

  geometry = json.loads(json.dumps(recorded))
  geometry["layer_metadata"]["col"]["weight_shape"] = [13, 8]
  with pytest.raises(ValueError, match="geometry/support changed"):
    validate_auto_precision_plan_snapshot(shell,
                                          config,
                                          geometry,
                                          topology={"world_size": 2},
                                          unsharded_tp_plan=tp_plan)
  sharding = json.loads(json.dumps(recorded))
  sharding["layer_metadata"]["col"]["shard_mode"] = "rowwise"
  with pytest.raises(ValueError, match="TP mode changed"):
    validate_auto_precision_plan_snapshot(shell,
                                          config,
                                          sharding,
                                          topology={"world_size": 2},
                                          unsharded_tp_plan=tp_plan)
  foreign = json.loads(json.dumps(recorded))
  foreign["topology"] = {"world_size": 4}
  with pytest.raises(ValueError, match="replay topology"):
    validate_auto_precision_plan_snapshot(shell,
                                          config,
                                          foreign,
                                          topology={"world_size": 2},
                                          unsharded_tp_plan=tp_plan)


def test_planner_config_digest_requires_a_mapping_surface() -> None:
  import cache_dit.quantization.streaming.binding as binding_mod

  for shell in (nn.Module(), SimpleNamespace(config=None), SimpleNamespace(_internal_dict=None)):
    with pytest.raises(ValueError, match="requires a mapping config or _internal_dict"):
      binding_mod._planner_config_digest(shell)
  configured = SimpleNamespace(config={"heads": 4})
  assert binding_mod._planner_config_digest(configured) != binding_mod._planner_config_digest(
    SimpleNamespace(config={"heads": 2}))


def test_planner_allowlist_rejects_unlisted_and_flux_aliases(monkeypatch) -> None:
  import cache_dit.quantization.streaming.binding as binding_mod
  from tests.quantization._streaming_toy import StreamingToyTensorParallelismPlanner

  class FluxTransformer2DModel(nn.Module):
    pass

  class Flux2Transformer2DModel(nn.Module):
    pass

  class StreamingToyTransformerLike(nn.Module):
    pass

  assert list(binding_mod.STREAMING_TP_PLANNER_ALLOWLIST) == [
    "cache_dit.distributed.transformers.glm_image:GlmImageTensorParallelismPlanner"
  ]
  with pytest.raises(ValueError, match="not in the verified pure-geometry") as exc:
    plan_tensor_parallel(FluxTransformer2DModel(), 2)
  message = str(exc.value)
  assert "FluxTransformer2DModel" in message
  assert "flux" in message.lower()
  assert "FluxTensorParallelismPlanner" in message
  with pytest.raises(ValueError, match="not in the verified pure-geometry") as exc2:
    plan_tensor_parallel(Flux2Transformer2DModel(), 2)
  assert "Flux2TensorParallelismPlanner" in str(exc2.value)
  # Toy planners are not in the production default and must be injected explicitly.
  with pytest.raises(ValueError, match="not in the verified pure-geometry") as exc3:
    plan_tensor_parallel(StreamingToyTransformerLike(), 2)
  assert "StreamingToyTensorParallelismPlanner" in str(exc3.value)
  assert "StreamingToyTransformer" in str(exc3.value)
  # Class-object injection allows reaching the planner (and then fails on the missing mesh).
  with pytest.raises(Exception) as exc4:
    plan_tensor_parallel(StreamingToyTransformerLike(),
                         2,
                         planner_allowlist=[StreamingToyTensorParallelismPlanner])
  assert "not in the verified pure-geometry" not in str(exc4.value)
  with pytest.raises(Exception) as exc5:
    plan_tensor_parallel(
      StreamingToyTransformerLike(),
      2,
      planner_allowlist={StreamingToyTensorParallelismPlanner: "injected test entry"})
  assert "not in the verified pure-geometry" not in str(exc5.value)


def test_validate_plan_classes_rejects_module_replacement() -> None:
  import cache_dit.quantization.streaming.binding as binding_mod

  class Replacement(nn.Module):
    pass

  planned = nn.Module()
  planned.block = Replacement()
  plan = {"classes": {"block": "Replacement", "norm": "LayerNorm"}}
  original = {"block": "Linear", "norm": "LayerNorm"}
  with pytest.raises(ValueError, match="cannot replay planners that replace modules"):
    binding_mod._validate_plan_classes(original, planned, plan)


def test_streaming_config_validation_rejects_unsupported_features() -> None:
  from cache_dit.quantization.streaming.runner import _validate_streaming_config

  base = dict(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)
  _validate_streaming_config(QuantizeConfig(**base))
  cases = [
    QuantizeConfig(**base, fp8_fused_mlp=True),
    QuantizeConfig(backend="cache_dit",
                   quant_type="nvfp4",
                   regional_quantize=False,
                   fp4_fused_mlp=True),
    QuantizeConfig(**base, observer=SimpleNamespace(enabled=True)),
    QuantizeConfig(**base, components_to_quantize=["transformer"]),
    QuantizeConfig(**base,
                   auto_precision={
                     "high_quant_type": "bf16",
                     "calibration_fn": lambda *args, **kwargs: None,
                   }),
  ]
  for config in cases:
    with pytest.raises(ValueError):
      _validate_streaming_config(config)


# GPU end-to-end tests (subprocess worker)

TOY_ALLOWLIST = "tests.quantization._streaming_toy:StreamingToyTensorParallelismPlanner"


def _run_worker(tmp_path: Path,
                root: Path,
                *,
                env: dict[str, str] | None = None,
                tp: int = 1,
                tag: str = "run",
                timeout: int = 480):
  result_dir = tmp_path / f"result_{tag}"
  merged = os.environ.copy()
  for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
    merged.pop(key, None)
  merged["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
  devices = _visible_devices()
  merged["CUDA_VISIBLE_DEVICES"] = ",".join(devices[:tp])
  merged["TEST_ROOT"] = str(root)
  merged["RESULT_DIR"] = str(result_dir)
  merged["TP"] = str(tp)
  if env:
    merged.update({key: str(value) for key, value in env.items()})
  if tp == 1:
    command = [sys.executable, str(WORKER)]
  else:
    command = [
      sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={tp}", "--master_port",
      str(_free_port()),
      str(WORKER)
    ]
  completed = subprocess.run(command,
                             cwd=REPO_ROOT,
                             env=merged,
                             capture_output=True,
                             text=True,
                             timeout=timeout)
  results = []
  for rank in range(tp):
    path = result_dir / f"worker_result_rank{rank}.json"
    results.append(json.loads(path.read_text()) if path.is_file() else None)
  return completed, results, result_dir


def _component_dir(root: Path, tp: int = 1, rank: int = 0) -> Path:
  path = root / "cache_dit_quant" / "transformer"
  if tp > 1:
    path = path / f"tp{tp}" / f"rank{rank}"
  return path


def _read_json(path: Path):
  return json.loads(path.read_text())


def _source_snapshot(root: Path) -> dict[str, tuple[int, int, str]]:
  import hashlib

  snapshot = {}
  for path in sorted((root / "transformer").iterdir()):
    if path.is_file():
      stat = path.stat()
      snapshot[path.name] = (stat.st_size, stat.st_mtime_ns,
                             hashlib.sha256(path.read_bytes()).hexdigest())
  model_index = root / "model_index.json"
  if model_index.is_file():
    stat = model_index.stat()
    snapshot["../model_index.json"] = (stat.st_size, stat.st_mtime_ns,
                                       hashlib.sha256(model_index.read_bytes()).hexdigest())
  return snapshot


def _truncate_journal(comp_dir: Path,
                      root: Path,
                      *,
                      key: str,
                      delete_removed_files: bool,
                      tamper_existing_key: str | None = None) -> list[str]:
  from safetensors import safe_open
  from safetensors.torch import save_file

  journal_path = comp_dir / "streaming_journal.json"
  payload = json.loads(journal_path.read_text())
  files = payload["files"]
  index = None
  for position, record in enumerate(files):
    if any(item["key"] == key for item in record["tensors"]):
      index = position
      break
  if index is None:
    raise AssertionError(f"journal has no key {key!r}")
  removed = files[index:]
  payload["files"] = files[:index]
  payload["output_bytes"] = sum(item["bytes"] for record in payload["files"]
                                for item in record["tensors"])
  payload["completed"] = False
  payload["digests"]["output"] = ""
  journal_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
  removed_names = [record["name"] for record in removed]
  if delete_removed_files:
    for name in removed_names:
      path = comp_dir / name
      if path.exists():
        path.unlink()
  if tamper_existing_key is not None:
    index_path = comp_dir / INDEX_FILENAME
    index_payload = json.loads(index_path.read_text())
    file_name = index_payload["tensors"][tamper_existing_key]["file"]
    file_path = comp_dir / file_name
    with safe_open(str(file_path), framework="pt", device="cpu") as handle:
      keys = list(handle.keys())
      tensors = {name: handle.get_tensor(name) for name in keys}
    target = tensors[tamper_existing_key]
    tensors[tamper_existing_key] = torch.zeros_like(target)
    save_file(tensors, str(file_path))
    payload = json.loads(journal_path.read_text())
    for record in payload["files"]:
      if record["name"] == file_name:
        record["size_bytes"] = file_path.stat().st_size
    journal_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
  top = root / "quant_manifest.json"
  if top.exists():
    top.unlink()
  return removed_names


def _tamper_stored_tensor(comp_dir: Path, key: str) -> Path:
  from safetensors import safe_open
  from safetensors.torch import save_file

  index = _read_json(comp_dir / INDEX_FILENAME)
  path = comp_dir / index["tensors"][key]["file"]
  original_size = path.stat().st_size
  with safe_open(str(path), framework="pt", device="cpu") as handle:
    tensors = {name: handle.get_tensor(name) for name in handle.keys()}
  tensors[key].view(torch.uint8).reshape(-1)[0] ^= 1
  save_file(tensors, str(path))
  assert path.stat().st_size == original_size
  return path


@requires_gpu1
def test_streaming_tp1_roundtrip_spy_parity_and_reports(tmp_path: Path) -> None:
  root = tmp_path / "model"
  _write_source_model(root, dim=32, hidden=48, heads=2)
  before = _source_snapshot(root)
  completed, results, _ = _run_worker(
    tmp_path,
    root,
    env={
      "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
      "SHARD": "512",
      "SPY": "1",
      "FAIL_ON_SPY": "1",
      "LOAD": "1",
      "PARITY": "1",
      "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
    },
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is True
  assert result["from_linear_calls"] == 8
  spy = result["spy"]
  assert spy["source_get_tensor_violations"] == []
  assert spy["forbidden_calls"] == []
  assert spy["safe_open_calls"] > 0
  assert spy["get_slice_calls"] > 0
  parity = result["parity"]
  assert parity["keys_match"] is True
  assert parity["mismatches"] == []
  assert parity["native_layers_match"] is True
  assert parity["max_abs_diff"] <= 1e-2
  assert result["stream_output"]["shape"] == [2, 5, 32]
  assert result["stream_output"]["dtype"] == "torch.bfloat16"

  man = _read_json(root / "quant_manifest.json")
  assert man["format"] == "cache_dit_quantized_pipeline"
  assert man["version"] == 1
  assert man["pipeline_class"] == "diffusers:StreamingToyPipeline"
  assert man["local_components"] == ["transformer"]
  component_manifest = _read_json(_component_dir(root) / "component_manifest.json")
  assert component_manifest["version"] == 1
  assert component_manifest["streaming"]["format_version"] == 1
  assert component_manifest["streaming"]["shard_size_bytes"] == 512
  assert component_manifest["streaming"]["file_count"] > 1
  assert len(component_manifest["streaming"]["weight_files"]) > 1
  assert component_manifest["streaming"]["index"] == INDEX_FILENAME
  # The optional `sidecar` and `colwise_spans` digests always land so later releases can bind
  # calibration sidecars and colwise smooth spans without changing the journal schema.
  assert set(component_manifest["streaming"]["digests"]) == {
    "source", "config", "tp_plan", "jobs", "output", "sidecar", "colwise_spans"
  }
  assert component_manifest["streaming"]["digests"]["sidecar"] is None
  assert component_manifest["streaming"]["digests"]["colwise_spans"] is None
  assert (root / "quant_manifest.json").is_file()
  files = sorted(path.name for path in _component_dir(root).iterdir())
  assert "streaming_report.rank0.json" in files
  assert "streaming_index.json" in files
  assert "streaming_journal.json" in files
  saved_config = _read_json(_component_dir(root) / "config.json")
  source_config = _read_json(root / "transformer" / "config.json")
  assert saved_config == source_config
  report = _read_json(_component_dir(root) / "streaming_report.rank0.json")
  assert report["rank"] == 0
  assert report["quantized_layers"] == 8
  assert report["bf16_layers"] == 0
  assert report["resumed"] is False
  assert report["resources"]["cpu_peak_anonymous_bytes"] > 0
  assert report["resources"]["cpu_peak_rss_bytes"] >= report["resources"][
    "cpu_peak_anonymous_bytes"]
  assert report["resources"]["cuda_peak_allocated_bytes"] > 0
  assert _source_snapshot(root) == before


@requires_gpu2
def test_toy_planner_pure_geometry(tmp_path: Path) -> None:
  """The toy planner only shards geometry; original meta tensors stay byte-identical."""

  completed, results, _ = _run_worker(
    tmp_path,
    tmp_path / "unused",
    tp=2,
    env={"PLAN_ONLY": "1"},
    tag="plan_only",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  for result in results:
    assert result is not None and result["ok"] is True, result
    assert result["unchanged"] is True
    assert result["plan_layers"] == 6
    assert result["plan_classes"] > 0
    assert result["planned_type"] == "StreamingToyTransformer"


@requires_gpu1
def test_streaming_nvfp4_tp1_packed_parity(tmp_path: Path) -> None:
  """NVFP4 streaming stores uint8-packed qweight and matches online quantization bitwise."""

  root = tmp_path / "model"
  _write_source_model(root, dim=32, hidden=48, heads=2)
  completed, results, _ = _run_worker(
    tmp_path,
    root,
    env={
      "QCFG": "nvfp4,backend=cache_dit,regional_quantize=false",
      "SHARD": "4096",
      "LOAD": "1",
      "PARITY": "1",
      "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
    },
    tag="nvfp4",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is True
  parity = result["parity"]
  assert parity["keys_match"] is True, parity
  assert parity["mismatches"] == []
  assert parity["native_layers_match"] is True
  index = _read_json(_component_dir(root) / "streaming_index.json")
  qweight = index["tensors"]["proj_out.qweight"]
  assert qweight["dtype"] == "torch.uint8"
  manifest = _read_json(_component_dir(root) / "component_manifest.json")
  assert manifest["storage_dtypes"]["proj_out.qweight"] == "torch.float4_e2m1fn_x2"
  assert manifest["native_layers"]["proj_out"]["type"] == "NVFP4Linear"


@requires_gpu2
def test_streaming_tp2_mixed_bf16_nondivisible_padding_and_parity(tmp_path: Path) -> None:
  root = tmp_path / "model"
  _write_source_model(root, dim=32, hidden=97, heads=2)
  before = _source_snapshot(root)
  completed, results, _ = _run_worker(
    tmp_path,
    root,
    tp=2,
    env={
      "QCFG": ("float8_per_row,backend=cache_dit,regional_quantize=false,"
               "exclude_layers=blocks.0.attn.to_q"),
      "SHARD":
      "512",
      "LOAD":
      "1",
      "PARITY":
      "1",
      "ALLOWLIST_EXTRA":
      TOY_ALLOWLIST,
    },
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  for rank, result in enumerate(results):
    assert result["ok"] is True, result
    assert result["from_linear_calls"] == 7
    parity = result["parity"]
    assert parity["keys_match"] is True, parity
    assert parity["mismatches"] == []
    assert parity["native_layers_match"] is True, parity
    assert "blocks.0.attn.to_q" not in parity["stream_layers"]
    assert parity["max_abs_diff"] <= 1e-2
    manifest = _read_json(_component_dir(root, 2, rank) / "component_manifest.json")
    assert manifest["streaming"]["file_count"] > 1
    assert manifest["native_layers"].keys().isdisjoint({"blocks.0.attn.to_q"})
  # Both ranks and the online reference produce the same full forward output.
  out0 = torch.load(tmp_path / "result_run" / "stream_out_rank0.pt", weights_only=True)
  out1 = torch.load(tmp_path / "result_run" / "stream_out_rank1.pt", weights_only=True)
  torch.testing.assert_close(out0, out1, rtol=0, atol=0)
  # Non-divisible hidden=97 -> rank0 col chunk 49 pads to 56, rank1 48 stays 48.
  manifest0 = _read_json(_component_dir(root, 2, 0) / "component_manifest.json")
  manifest1 = _read_json(_component_dir(root, 2, 1) / "component_manifest.json")
  assert manifest0["native_layers"]["blocks.0.mlp.fc1"]["type"] == "QW8A8Linear"
  assert manifest1["native_layers"]["blocks.0.mlp.fc1"]["type"] == "QW8A8Linear"
  assert manifest0["tp_plan"]["layers"]["blocks.0.mlp.fc1"]["full_out_features"] == 97
  index0 = _read_json(_component_dir(root, 2, 0) / "streaming_index.json")
  index1 = _read_json(_component_dir(root, 2, 1) / "streaming_index.json")
  assert index0["tensors"]["blocks.0.mlp.fc1.qweight"]["shape"][0] == 56
  assert index1["tensors"]["blocks.0.mlp.fc1.qweight"]["shape"][0] == 48
  # Mixed BF16 sharded layer uses the wrapper keys and loads via local shell rewrite.
  assert "blocks.0.attn.to_q.linear.weight" in index0["tensors"]
  assert "blocks.0.attn.to_q.linear.bias" in index0["tensors"]
  assert "blocks.0.attn.to_q.linear.weight" in index1["tensors"]
  assert "blocks.0.attn.to_q.bias" not in index0["tensors"]
  assert _source_snapshot(root) == before


@requires_gpu1
def test_streaming_resume_completed_orphan_and_partial_readback(tmp_path: Path) -> None:
  root = tmp_path / "model"
  _write_source_model(root, dim=32, hidden=48, heads=2)
  before = _source_snapshot(root)
  base_env = {
    "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
    "SHARD": "64",
    "LOAD": "1",
    "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
  }
  completed, results, _ = _run_worker(tmp_path, root, env=base_env, tag="fresh")
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert results[0]["ok"] is True
  original_output = torch.load(tmp_path / "result_fresh" / "stream_out_rank0.pt", weights_only=True)
  component_dir = _component_dir(root)
  shard_before = {
    path.name: (path.stat().st_size, path.stat().st_mtime_ns)
    for path in component_dir.glob("weights-*.safetensors")
  }
  journal_before = (component_dir / "streaming_journal.json").read_bytes()

  # Direct completed-state coverage: no --resume must not be reported as a resume invocation.
  from cache_dit.quantization.streaming.runner import (
    ResourceMonitor,
    _convert_one_component,
    _prepare_component,
  )

  info = _prepare_component(
    name="transformer",
    cls=StreamingToyTransformer,
    component_dir=root / "transformer",
    config=_toy_config(),
  )
  completed_binding = build_binding(
    component="transformer",
    shell=info["shell"],
    config=_toy_config(),
    source_index=info["source_index"],
    component_config_digest=info["component_config_digest"],
  )
  completed_journal = StreamingJournal.load(component_dir)
  no_resume_report = _convert_one_component(
    component="transformer",
    component_dir=component_dir,
    shell=info["shell"],
    class_ref=info["class_ref"],
    component_config=info["config"],
    config=_toy_config(),
    binding=completed_binding,
    source_index=info["source_index"],
    state={
      "existing_keys": completed_journal.existing_keys(),
      "completed": True,
      "journal": completed_journal,
      "adopted_files": 0,
    },
    device=torch.device("cuda", 0),
    shard_size_bytes=64,
    journal_tp_size=1,
    journal_tp_rank=0,
    resume=False,
    monitor=ResourceMonitor(torch.device("cuda", 0)),
    rank=0,
    resume_check_seconds=0.0,
  )
  assert no_resume_report["resume_invocations"] == 0

  # Completed resume skips every job (zero quantization calls) and keeps shards intact.
  completed, results, _ = _run_worker(tmp_path,
                                      root,
                                      env={
                                        **base_env, "RESUME": "1"
                                      },
                                      tag="completed_resume")
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is True
  assert result["from_linear_calls"] == 0
  resumed_output = torch.load(tmp_path / "result_completed_resume" / "stream_out_rank0.pt",
                              weights_only=True)
  torch.testing.assert_close(resumed_output, original_output, rtol=0, atol=0)
  report = _read_json(component_dir / "streaming_report.rank0.json")
  assert report["completed_by_resume"] is True
  assert report["resumed"] is True
  assert report["resume_invocations"] == 1
  assert (component_dir / "streaming_journal.json").read_bytes() == journal_before
  assert {
    path.name: (path.stat().st_size, path.stat().st_mtime_ns)
    for path in component_dir.glob("weights-*.safetensors")
  } == shard_before

  # A same-size payload flip invalidates both completed resume and the direct streaming loader.
  completed_tamper_root = tmp_path / "completed_tamper"
  shutil.copytree(root, completed_tamper_root)
  _tamper_stored_tensor(_component_dir(completed_tamper_root), "proj_out.qweight")
  completed, results, _ = _run_worker(tmp_path,
                                      completed_tamper_root,
                                      env={
                                        **base_env, "RESUME": "1",
                                        "EXPECT_ERROR": "1"
                                      },
                                      tag="completed_tamper_resume")
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert results[0]["ok"] is False
  assert "SHA-256 mismatch" in results[0]["error"]
  from cache_dit.quantization.serialization import load_quantized_pipeline_components

  with pytest.raises(ValueError, match="SHA-256 mismatch"):
    load_quantized_pipeline_components(completed_tamper_root)

  # Second conversion without --resume is rejected by the directory guard.
  completed, results, _ = _run_worker(
    tmp_path,
    root,
    env={
      **base_env, "EXPECT_ERROR": "1"
    },
    tag="already_converted",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert results[0]["ok"] is False
  assert "already" in results[0]["error"]

  # Orphan adoption: journal loses its tail entries but files remain -> adopt + finish.
  orphan_root = tmp_path / "orphan"
  shutil.copytree(root, orphan_root)
  _truncate_journal(_component_dir(orphan_root),
                    orphan_root,
                    key="proj_out.bias",
                    delete_removed_files=False)
  completed, results, _ = _run_worker(
    tmp_path,
    orphan_root,
    env={
      **base_env, "RESUME": "1"
    },
    tag="orphan_resume",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is True
  assert result["from_linear_calls"] == 0
  report = _read_json(_component_dir(orphan_root) / "streaming_report.rank0.json")
  assert report["adopted_files"] >= 1
  assert report["completed_by_resume"] is False
  orphan_manifest = _read_json(_component_dir(orphan_root) / "component_manifest.json")
  original_manifest = _read_json(component_dir / "component_manifest.json")
  assert orphan_manifest["streaming"]["digests"] == original_manifest["streaming"]["digests"]
  assert _read_json(orphan_root / "quant_manifest.json")["streaming"] == _read_json(
    root / "quant_manifest.json")["streaming"]

  # Partial job resume: recompute the job, compare existing shard values, write missing key.
  partial_root = tmp_path / "partial"
  shutil.copytree(root, partial_root)
  _truncate_journal(_component_dir(partial_root),
                    partial_root,
                    key="proj_out.bias",
                    delete_removed_files=True)
  completed, results, _ = _run_worker(
    tmp_path,
    partial_root,
    env={
      **base_env, "RESUME": "1"
    },
    tag="partial_resume",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is True
  assert result["from_linear_calls"] > 0
  report = _read_json(_component_dir(partial_root) / "streaming_report.rank0.json")
  assert report["recomputed_partial_jobs"] >= 1
  assert report["completed_by_resume"] is False
  partial_manifest = _read_json(_component_dir(partial_root) / "component_manifest.json")
  assert partial_manifest["streaming"]["digests"] == original_manifest["streaming"]["digests"]
  completed, results, _ = _run_worker(
    tmp_path,
    partial_root,
    env={
      **base_env, "RESUME": "1",
      "LOAD": "1"
    },
    tag="partial_reload",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  reloaded = torch.load(tmp_path / "result_partial_reload" / "stream_out_rank0.pt",
                        weights_only=True)
  torch.testing.assert_close(reloaded, original_output, rtol=0, atol=0)

  # Partial job resume with a tampered existing shard fails the deterministic readback.
  tamper_root = tmp_path / "tamper"
  shutil.copytree(root, tamper_root)
  _truncate_journal(_component_dir(tamper_root),
                    tamper_root,
                    key="proj_out.bias",
                    delete_removed_files=True,
                    tamper_existing_key="proj_out.qweight")
  completed, results, _ = _run_worker(
    tmp_path,
    tamper_root,
    env={
      **base_env, "RESUME": "1",
      "EXPECT_ERROR": "1"
    },
    tag="tamper_resume",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is False
  assert "SHA-256 mismatch" in result["error"]
  assert not (tamper_root / "quant_manifest.json").exists()

  # Resume rejects a changed source fingerprint (mtime change, same bytes).
  touched_root = tmp_path / "touched"
  shutil.copytree(root, touched_root)
  weights = touched_root / "transformer" / "diffusion_pytorch_model.safetensors"
  stat = weights.stat()
  os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
  completed, results, _ = _run_worker(
    tmp_path,
    touched_root,
    env={
      **base_env, "RESUME": "1",
      "EXPECT_ERROR": "1"
    },
    tag="digest_resume",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is False
  assert "digest changed" in result["error"]
  assert _source_snapshot(touched_root) == {
    **before, "diffusion_pytorch_model.safetensors":
    (stat.st_size, stat.st_mtime_ns + 1_000_000, before["diffusion_pytorch_model.safetensors"][2])
  }


@requires_gpu2
def test_streaming_tp2_rank1_journal_resume(tmp_path: Path) -> None:
  root = tmp_path / "model"
  _write_source_model(root, dim=32, hidden=48, heads=2)
  base_env = {
    "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
    "SHARD": "512",
    "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
  }
  completed, results, _ = _run_worker(tmp_path, root, env=base_env, tp=2, tag="fresh")
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert all(result["ok"] for result in results)
  # Rank 0 keeps a completed journal; rank 1 journal loses its tail shard.
  _truncate_journal(_component_dir(root, 2, 1),
                    root,
                    key="proj_out.bias",
                    delete_removed_files=True)
  completed, results, _ = _run_worker(tmp_path,
                                      root,
                                      env={
                                        **base_env, "RESUME": "1"
                                      },
                                      tp=2,
                                      tag="resume")
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert [result["ok"] for result in results] == [True, True]
  assert results[0]["from_linear_calls"] == 0
  assert results[1]["from_linear_calls"] > 0
  assert (root / "quant_manifest.json").is_file()
  assert _read_json(_component_dir(root, 2, 0) /
                    "streaming_report.rank0.json")["completed_by_resume"] is True
  assert _read_json(_component_dir(root, 2, 1) /
                    "streaming_report.rank1.json")["completed_by_resume"] is False


@requires_gpu1
def test_streaming_faults_disk_budget_and_oversized_source(tmp_path: Path) -> None:
  for fault, needle in (("read", "injected read fault"), ("quantize", "injected quantize fault"),
                        ("flush", "injected flush fault")):
    root = tmp_path / f"fault_{fault}"
    _write_source_model(root, dim=32, hidden=48, heads=2)
    completed, results, _ = _run_worker(
      tmp_path,
      root,
      env={
        "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
        "SHARD": "512",
        "FAULT": fault,
        "FAULT_RANK": "0",
        "EXPECT_ERROR": "1",
        "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
      },
      tag=f"fault_{fault}",
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    result = results[0]
    assert result["ok"] is False
    assert needle in result["error"], result["error"]
    assert not (root / "quant_manifest.json").exists()
    component_dir = _component_dir(root)
    assert not list(component_dir.glob("*.partial"))

  # Disk budget is checked before any output directory is created.
  disk_root = tmp_path / "disk"
  _write_source_model(disk_root, dim=32, hidden=48, heads=2)
  completed, results, _ = _run_worker(
    tmp_path,
    disk_root,
    env={
      "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
      "SHARD": "512",
      "DISK_FREE": "1",
      "EXPECT_ERROR": "1",
      "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
    },
    tag="disk",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is False
  assert "No space left on device" in result["error"] or "OSError" in result["error_type"], result
  assert not _component_dir(disk_root).exists()
  assert not (disk_root / "quant_manifest.json").exists()

  # Oversized single-job source read fails closed in preflight.
  big_root = tmp_path / "oversized"
  _write_source_model(big_root, dim=32, hidden=48, heads=2)
  completed, results, _ = _run_worker(
    tmp_path,
    big_root,
    env={
      "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
      "SHARD": "512",
      "MAX_SOURCE_READ_BYTES": "64",
      "EXPECT_ERROR": "1",
      "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
    },
    tag="oversized",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is False
  assert "source read budget exceeded" in result["error"]
  assert not (big_root / "quant_manifest.json").exists()


@requires_gpu2
def test_streaming_tp2_rank1_fault_syncs_error_without_hang(tmp_path: Path) -> None:
  for fault, needle in (
    ("read", "injected read fault"),
    ("binding_digest", "binding digests"),
    ("binding_geometry", "local geometry mismatch"),
  ):
    root = tmp_path / fault
    _write_source_model(root, dim=32, hidden=48, heads=2)
    completed, results, _ = _run_worker(
      tmp_path,
      root,
      tp=2,
      tag=f"rank1_{fault}",
      timeout=300,
      env={
        "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
        "SHARD": "512",
        "FAULT": fault,
        "FAULT_RANK": "1",
        "EXPECT_ERROR": "1",
        "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
      },
    )
    # Worker catches the synchronized failure and exits cleanly instead of hanging.
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert [result["ok"] for result in results] == [False, False]
    assert all(needle in result["error"] for result in results)
    assert not (root / "quant_manifest.json").exists()
    if fault != "read":
      assert not _component_dir(root, 2, 0).exists()
      assert not _component_dir(root, 2, 1).exists()
    else:
      assert not list(_component_dir(root, 2, 0).glob("*.partial"))
      assert not list(_component_dir(root, 2, 1).glob("*.partial"))


@requires_gpu2
def test_streaming_tp2_disk_budget_sums_all_ranks_before_writes(tmp_path: Path) -> None:
  root = tmp_path / "disk_sum"
  _write_source_model(root, dim=32, hidden=48, heads=2)
  completed, results, _ = _run_worker(
    tmp_path,
    root,
    tp=2,
    env={
      "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
      "SHARD": "512",
      "DISK_FREE": "1500",
      "DISK_REQUIREMENT": "1000",
      "EXPECT_ERROR": "1",
      "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
    },
    tag="disk_sum",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert [result["ok"] for result in results] == [False, False]
  assert all("2000 bytes" in result["error"] for result in results)
  assert all("1500 bytes" in result["error"] for result in results)
  assert not _component_dir(root, 2, 0).exists()
  assert not _component_dir(root, 2, 1).exists()
  assert not (root / "quant_manifest.json").exists()


@requires_gpu2
def test_streaming_planner_rejects_unrecorded_config_rewrite(tmp_path: Path) -> None:
  for model_cls, planner_name in (
    (StreamingHeadsConfigToyTransformer, "StreamingHeadsConfigTensorParallelismPlanner"),
    (StreamingConfigOnlyToyTransformer, "StreamingConfigOnlyTensorParallelismPlanner"),
    (StreamingReturnedConfigToyTransformer, "StreamingReturnedConfigTensorParallelismPlanner"),
  ):
    root = tmp_path / model_cls.__name__
    _write_source_model(root, cls=model_cls, dim=32, hidden=48, heads=4)
    completed, results, _ = _run_worker(
      tmp_path,
      root,
      tp=2,
      env={
        "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
        "SHARD": "512",
        "EXPECT_ERROR": "1",
        "ALLOWLIST_EXTRA": (f"{TOY_ALLOWLIST},tests.quantization._streaming_toy:{planner_name}"),
      },
      tag=f"config_guard_{planner_name}",
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert [result["ok"] for result in results] == [False, False]
    assert all("rewrote shell.config" in result["error"] for result in results)
    assert not (root / "quant_manifest.json").exists()
    assert not _component_dir(root, 2, 0).exists()


@requires_gpu2
def test_streaming_planner_mutation_guards_on_meta(tmp_path: Path) -> None:
  for model_cls, planner_name, needle in (
    (StreamingPermuteToyTransformer, "StreamingPermuteTensorParallelismPlanner",
     "mutated original parameter"),
    (StreamingCopyToyTransformer, "StreamingCopyTensorParallelismPlanner", "in-place write"),
  ):
    root = tmp_path / model_cls.__name__
    _write_source_model(root, cls=model_cls, dim=32, hidden=48, heads=2)
    completed, results, _ = _run_worker(
      tmp_path,
      root,
      tp=2,
      env={
        "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
        "SHARD": "512",
        "EXPECT_ERROR": "1",
        "ALLOWLIST_EXTRA": (f"{TOY_ALLOWLIST},tests.quantization._streaming_toy:{planner_name}"),
      },
      tag=f"guard_{planner_name}",
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert [result["ok"] for result in results] == [False, False]
    assert all(needle in result["error"] for result in results)
    assert not (root / "quant_manifest.json").exists()
    assert not _component_dir(root, 2, 0).exists()


def _write_glm_image_source(root: Path, *, weights_dtype: torch.dtype = torch.float32) -> Path:
  from diffusers import GlmImageTransformer2DModel
  from safetensors.torch import save_file

  component = root / "transformer"
  component.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(11)
  model = GlmImageTransformer2DModel(
    patch_size=2,
    in_channels=16,
    out_channels=16,
    num_layers=1,
    attention_head_dim=16,
    num_attention_heads=4,
    text_embed_dim=32,
    time_embed_dim=16,
    condition_dim=16,
    prior_vq_quantizer_codebook_size=8,
  ).eval()
  state = {
    key: value.detach().cpu().to(weights_dtype).contiguous()
    for key, value in model.state_dict().items()
  }
  save_file(state,
            str(component / "diffusion_pytorch_model.safetensors"),
            metadata={"format": "pt"})
  model.save_config(str(component))
  (root / "model_index.json").write_text(json.dumps(
    {
      "_class_name": "GlmImagePipeline",
      "transformer": ["diffusers", "GlmImageTransformer2DModel"],
    },
    indent=2,
  ),
                                         encoding="utf-8")
  return model


@requires_gpu1
def test_glm_image_real_component_streaming(tmp_path: Path) -> None:
  root = tmp_path / "glm"
  _write_glm_image_source(root, weights_dtype=torch.float32)
  before = _source_snapshot(root)
  completed, results, _ = _run_worker(
    tmp_path,
    root,
    env={
      "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
      "SHARD": "16384",
      "LOAD": "1",
      "SKIP_FORWARD": "1",
    },
    tag="glm_tp1",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is True
  assert result["loaded_class"] == "GlmImageTransformer2DModel"
  man = _read_json(root / "quant_manifest.json")
  assert man["pipeline_class"] == "diffusers:GlmImagePipeline"
  assert man["local_components"] == ["transformer"]
  component_dir = _component_dir(root)
  manifest = _read_json(component_dir / "component_manifest.json")
  assert manifest["class"] == (
    "diffusers.models.transformers.transformer_glm_image:GlmImageTransformer2DModel")
  assert manifest["streaming"]["file_count"] > 1
  assert sorted(manifest["native_layers"]) == [
    "glyph_projector.net.0.proj", "glyph_projector.net.2", "image_projector.proj",
    "norm_out.linear", "prior_projector.net.0.proj", "prior_projector.net.2", "proj_out",
    "transformer_blocks.0.attn1.to_k", "transformer_blocks.0.attn1.to_out.0",
    "transformer_blocks.0.attn1.to_q", "transformer_blocks.0.attn1.to_v",
    "transformer_blocks.0.ff.net.0.proj", "transformer_blocks.0.ff.net.2",
    "transformer_blocks.0.norm1.linear"
  ]
  assert _read_json(component_dir / "config.json") == _read_json(root / "transformer" /
                                                                 "config.json")
  report = _read_json(component_dir / "streaming_report.rank0.json")
  assert report["quantized_layers"] == 14
  assert report["resources"]["cuda_peak_allocated_bytes"] > 0
  assert _source_snapshot(root) == before


@requires_gpu2
def test_glm_image_real_component_streaming_tp2_plan_replay(tmp_path: Path) -> None:
  root = tmp_path / "glm"
  _write_glm_image_source(root, weights_dtype=torch.float32)
  before = _source_snapshot(root)
  completed, results, _ = _run_worker(
    tmp_path,
    root,
    tp=2,
    env={
      "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=true",
      "SHARD": "16384",
      "LOAD": "1",
      "SKIP_FORWARD": "1",
      "CHECK_HEADS": "1",
    },
    tag="glm_tp2",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  for rank, result in enumerate(results):
    assert result["ok"] is True, result
    assert result["loaded_class"] == "GlmImageTransformer2DModel"
    assert result["attn_heads"]["heads"] == 2
    manifest = _read_json(_component_dir(root, 2, rank) / "component_manifest.json")
    assert "tp_plan" in manifest
    assert manifest["tp_plan"]["tp_size"] == 2
    assert len(manifest["tp_plan"]["layers"]) == 6
    assert _read_json(_component_dir(root, 2, rank) / "config.json")["num_attention_heads"] == 4
    assert sorted(manifest["native_layers"]) == [
      "transformer_blocks.0.attn1.to_k", "transformer_blocks.0.attn1.to_out.0",
      "transformer_blocks.0.attn1.to_q", "transformer_blocks.0.attn1.to_v",
      "transformer_blocks.0.ff.net.0.proj", "transformer_blocks.0.ff.net.2",
      "transformer_blocks.0.norm1.linear"
    ]
  man = _read_json(root / "quant_manifest.json")
  assert man["tp_size"] == 2
  assert man["streaming"]["components"]["transformer"]["rank_dirs"] == [
    "cache_dit_quant/transformer/tp2/rank0",
    "cache_dit_quant/transformer/tp2/rank1",
  ]
  first = _read_json(_component_dir(root, 2, 0) / "streaming_report.rank0.json")
  second = _read_json(_component_dir(root, 2, 1) / "streaming_report.rank1.json")
  assert first["quantized_layers"] == second["quantized_layers"] == 7
  assert first["output_bytes"] > 0 and second["output_bytes"] > 0
  assert _source_snapshot(root) == before


@requires_gpu1
def test_streaming_exact_targets_tp1(tmp_path: Path) -> None:
  root = tmp_path / "model"
  _write_source_model(root, dim=32, hidden=48, heads=2)
  names = [
    "blocks.0.attn.to_q", "blocks.0.attn.to_k", "blocks.0.attn.to_v", "blocks.0.attn.to_out",
    "blocks.0.mlp.fc1", "blocks.0.mlp.fc2", "proj_in", "proj_out"
  ]
  exact = {name: "bf16" for name in names}
  exact["proj_in"] = "float8_weight_only"
  completed, results, _ = _run_worker(
    tmp_path,
    root,
    env={
      "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
      "SHARD": "512",
      "LOAD": "1",
      "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
      "EXACT_TARGETS_JSON": json.dumps({"transformer": exact}),
    },
    tag="exact",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  result = results[0]
  assert result["ok"] is True
  assert result["stream_output"]["shape"] == [2, 5, 32]
  manifest = _read_json(_component_dir(root) / "component_manifest.json")
  assert list(manifest["native_layers"]) == ["proj_in"]
  assert manifest["native_layers"]["proj_in"]["type"] == "QW8A16Linear"
  index = _read_json(_component_dir(root) / "streaming_index.json")
  assert "proj_out.weight" in index["tensors"]
  assert "proj_out.bias" in index["tensors"]
  assert "blocks.0.attn.to_q.weight" in index["tensors"]


@requires_gpu2
def test_streaming_ap_exact_plan_tp2_load_resources_and_resume(tmp_path: Path) -> None:
  """The real TP2 CLI replays mixed plans and emits auditable rank/aggregate resources."""

  root = tmp_path / "model"
  _write_source_model(root, dim=32, hidden=48, heads=2)
  names = [
    "blocks.0.attn.to_q", "blocks.0.attn.to_k", "blocks.0.attn.to_v", "blocks.0.attn.to_out",
    "blocks.0.mlp.fc1", "blocks.0.mlp.fc2", "proj_in", "proj_out"
  ]
  high = {"proj_in": "float8_weight_only", "proj_out": "bf16"}
  low = {name: "float8_per_row" for name in names if name not in high}
  plan = {
    "format_version": 1,
    "match": "exact",
    "model": {
      "class": "tests.quantization._streaming_toy:StreamingToyTransformer",
      "candidate_fingerprint": "3bbf165a0323b91482a1507aee714827c4f3637acc56de54c668f5fc2211d280",
    },
    "low_quant_type": "float8_per_row",
    "high_layers": high,
    "low_layers": low,
    "candidate_layers": sorted(names),
    "supported_low_layers": sorted(names),
    "topology": {
      "world_size": 1
    },
    "report": {
      "policy": "observer"
    },
  }
  plan_path = tmp_path / "exact.json"
  plan_path.write_text(json.dumps(plan), encoding="utf-8")
  env = {
    "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
    "SHARD": "512",
    "LOAD": "1",
    "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
    "EXACT_PLAN_JSON": str(plan_path),
  }
  completed, results, _ = _run_worker(tmp_path, root, tp=2, env=env, tag="ap_exact_tp2")
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert all(result["ok"] is True for result in results)
  assert all(result["stream_output"]["shape"] == [2, 5, 32] for result in results)
  reports = []
  for rank in range(2):
    component_dir = _component_dir(root, 2, rank)
    manifest = _read_json(component_dir / "component_manifest.json")
    assert manifest["auto_precision"]["high_layers"] == high
    assert set(manifest["native_layers"]) == set(low) | {"proj_in"}
    report = _read_json(component_dir / f"streaming_report.rank{rank}.json")
    assert report["source_bytes"] > report["rank_local_source_bytes"] > 0
    assert report["target_bytes"] == report["output_bytes"] > 0
    assert report["max_local_source_tensor_bytes"] > 0
    assert report["max_local_target_tensor_bytes"] > 0
    assert report["timing"]["source_io_seconds"] > 0
    assert report["timing"]["output_io_seconds"] > 0
    assert report["timing"]["quantization_seconds"] > 0
    assert report["resume_invocations"] == 0
    assert report["source_tree_copied"] is False
    assert (report["actual_quantized_weight_ratio"] + report["actual_bf16_weight_ratio"] +
            report["actual_fp32_weight_ratio"]) == pytest.approx(1.0)
    reports.append(report)
  aggregate = _read_json(root / "streaming_report.json")["components"]["transformer"]
  assert aggregate["target_bytes"] == sum(report["target_bytes"] for report in reports)
  assert aggregate["replicated_tensor_multiplier"] == pytest.approx(2.0)
  assert aggregate["source_read_amplification"] > 1.0
  assert aggregate["timing"]["quantization_seconds"] > 0
  assert aggregate["provenance"]["backend"] == "CACHE_DIT"
  assert aggregate["provenance"]["auto_precision"]["match"] == "exact"
  assert aggregate["provenance"]["auto_precision"]["source_world_size"] == 1
  assert aggregate["provenance"]["auto_precision"]["checkpoint_world_size"] == 2
  assert aggregate["resume_invocations"] == 0
  top_manifest = _read_json(root / "quant_manifest.json")
  assert top_manifest["streaming_report"] == "streaming_report.json"

  resumed_env = dict(env)
  resumed_env["RESUME"] = "1"
  resumed_env.pop("LOAD")
  completed, results, _ = _run_worker(tmp_path,
                                      root,
                                      tp=2,
                                      env=resumed_env,
                                      tag="ap_exact_tp2_resume")
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert all(result["ok"] is True for result in results)
  for rank in range(2):
    report = _read_json(_component_dir(root, 2, rank) / f"streaming_report.rank{rank}.json")
    assert report["completed_by_resume"] is True
    assert report["resume_invocations"] == 1
    assert report["timing"]["quantization_seconds"] == 0.0
    assert report["timing"]["resume_check_seconds"] > 0

  plan["report"]["policy"] = "fixed_role"
  plan_path.write_text(json.dumps(plan), encoding="utf-8")
  changed_env = dict(resumed_env)
  changed_env["EXPECT_ERROR"] = "1"
  completed, results, _ = _run_worker(tmp_path,
                                      root,
                                      tp=2,
                                      env=changed_env,
                                      tag="ap_exact_tp2_changed_plan")
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert all(result["ok"] is False for result in results)
  assert all("config digest changed" in result["error"] for result in results)

  # The recorded plan binds the checkpoint geometry: editing it must fail the load closed.
  plan["report"]["policy"] = "observer"
  plan_path.write_text(json.dumps(plan), encoding="utf-8")
  tampered_env = dict(resumed_env)
  tampered_env["LOAD"] = "1"
  tampered_env["EXPECT_ERROR"] = "1"
  tampered_env["TAMPER_AUTO_PRECISION"] = "1"
  completed, results, _ = _run_worker(tmp_path,
                                      root,
                                      tp=2,
                                      env=tampered_env,
                                      tag="ap_exact_tp2_tampered_geometry")
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert all(result["ok"] is False for result in results)
  assert all("geometry/support changed" in result["error"] for result in results)


@requires_gpu2
def test_streaming_exact_targets_missing_component_fails_both_ranks_without_writes(
  tmp_path: Path, ) -> None:
  root = tmp_path / "multi_component"
  _write_source_model(root, dim=32, hidden=48, heads=2)
  shutil.copytree(root / "transformer", root / "transformer_2")
  model_index = _read_json(root / "model_index.json")
  model_index["transformer_2"] = model_index["transformer"]
  (root / "model_index.json").write_text(json.dumps(model_index), encoding="utf-8")

  completed, results, _ = _run_worker(
    tmp_path,
    root,
    tp=2,
    env={
      "QCFG": "float8_per_row,backend=cache_dit,regional_quantize=false",
      "SHARD": "512",
      "EXPECT_ERROR": "1",
      "ALLOWLIST_EXTRA": TOY_ALLOWLIST,
      "EXACT_TARGETS_JSON": json.dumps({
        "transformer": {},
        "transformer_2": {}
      }),
      "EXACT_TARGETS_RANK1_ONLY": "1",
    },
    tag="exact_missing_component",
  )
  assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
  assert [result["ok"] for result in results] == [False, False]
  assert all("preflight failed" in result["error"] for result in results)
  assert all("rank1: ValueError" in result["error"] for result in results)
  assert all("missing=['transformer_2']" in result["error"] for result in results)
  assert not (root / "cache_dit_quant").exists()
  assert not (root / "quant_manifest.json").exists()
