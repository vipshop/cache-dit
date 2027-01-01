"""Opt-in non-persistent buffer support for streaming conversion.

The streaming meta-shell preflight normally fails closed on every non-persistent buffer. These
tests cover the explicit ``--allow-non-persistent-buffers`` opt-in: exact full-name matching,
fail-closed unknown/remaining buffers, constructor-only buffer extraction, and the existing
``nonpersistent_buffers`` manifest/``buffers.safetensors`` loader contract.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import cache_dit.quantization.streaming.binding as binding_module
import cache_dit.quantization.streaming.runner as runner_module
import cache_dit.quantization.streaming.support as support_module
from cache_dit.quantization import QuantizeConfig
from cache_dit.quantization.backend import QuantizeBackend


@pytest.fixture
def allow_quant_backends(monkeypatch):
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **k: True))


def _toy_config() -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit", quant_type="float8_per_row", regional_quantize=False)


class _ConstantBufferToy(nn.Module):

  def __init__(self, dim: int = 16) -> None:
    super().__init__()
    self.proj = nn.Linear(dim, dim, bias=True)
    freqs = torch.exp(-math.log(10000.0) * torch.arange(0, 8, dtype=torch.float32) / 8)
    self.register_buffer("freqs", freqs, persistent=False)
    self.register_buffer("extra_rope", torch.arange(1, 5, dtype=torch.float32), persistent=False)

  @classmethod
  def from_config(cls, config=None):
    del config
    return cls()

  @classmethod
  def load_config(cls, path):
    del path
    return {}

  def save_config(self, path):
    Path(path).mkdir(parents=True, exist_ok=True)
    (Path(path) / "config.json").write_text("{}", encoding="utf-8")


class _ExplicitMetaBufferToy(_ConstantBufferToy):

  def __init__(self, dim: int = 16) -> None:
    super().__init__(dim)
    self.register_buffer("meta_rope", torch.empty(4, device="meta"), persistent=False)


class _MixedToy(_ConstantBufferToy):

  def __init__(self, dim: int = 16) -> None:
    super().__init__(dim)
    angles = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    self.rope = [torch.polar(torch.ones_like(angles), angles * (index + 1)) for index in range(2)]


class _ExplicitMetaAttrToy(_ConstantBufferToy):

  def __init__(self, dim: int = 16) -> None:
    super().__init__(dim)
    self.meta_attr = torch.empty(2, 2, device="meta")


class _NonFiniteToy(_ConstantBufferToy):

  def __init__(self, dim: int = 16) -> None:
    super().__init__(dim)
    self.bad_attr = torch.tensor([1.0, float("nan")])
    self.register_buffer("bad_buf", torch.tensor([float("inf")]), persistent=False)


class _ConcreteOnlyStateToy(nn.Module):
  """Concrete CPU constructor state is already materialized and needs no opt-in."""

  def __init__(self, dim: int = 16) -> None:
    super().__init__()
    self.proj = nn.Linear(dim, dim, bias=True)
    self.rope_bands = torch.arange(8, dtype=torch.float32, device="cpu")
    self.register_buffer("cpu_bands",
                         torch.arange(4, dtype=torch.float32, device="cpu"),
                         persistent=False)

  @classmethod
  def from_config(cls, config=None):
    del config
    return cls()

  @classmethod
  def load_config(cls, path):
    del path
    return {}

  def save_config(self, path):
    Path(path).mkdir(parents=True, exist_ok=True)
    (Path(path) / "config.json").write_text("{}", encoding="utf-8")


class _MixedMetaConcreteToy(_ConstantBufferToy):
  """Meta constructor buffers plus concrete CPU constructor state."""

  def __init__(self, dim: int = 16) -> None:
    super().__init__(dim)
    self.rope_bands = torch.arange(8, dtype=torch.float32, device="cpu")
    self.register_buffer("cpu_bands",
                         torch.arange(4, dtype=torch.float32, device="cpu"),
                         persistent=False)


def _write_component_source(component_dir: Path, dim: int = 16) -> None:
  from safetensors.torch import save_file

  component_dir.mkdir(parents=True, exist_ok=True)
  save_file(
    {
      "proj.weight": torch.ones(dim, dim, dtype=torch.bfloat16),
      "proj.bias": torch.ones(dim, dtype=torch.bfloat16),
    },
    str(component_dir / "model.safetensors"),
  )
  (component_dir / "config.json").write_text("{}", encoding="utf-8")


def _meta_shell(cls=_ConstantBufferToy):
  with torch.device("meta"):
    shell = cls()
  return shell.to(torch.bfloat16)


def _fresh_reference_buffers(cls=_ConstantBufferToy):
  reference = cls()
  return {
    "freqs": reference.freqs.detach().clone(),
    "extra_rope": reference.extra_rope.detach().clone(),
  }


def test_parse_non_persistent_buffer_names_contract() -> None:
  parse = support_module.parse_non_persistent_buffer_names
  assert parse(None) is None
  assert parse("time_text_embed.time_proj.freqs") == ("time_text_embed.time_proj.freqs", )
  assert parse(" a , b ,a") == ("a", "b")
  for bad in ("", " ", ",", "a,,b", "freqs,", ",freqs"):
    with pytest.raises(ValueError, match="allow-non-persistent-buffers"):
      parse(bad)

  normalize = support_module.normalize_non_persistent_buffer_names
  assert normalize(None) is None
  assert normalize(["a", "b", "a"]) == ("a", "b")
  with pytest.raises(ValueError, match="allow-non-persistent-buffers"):
    normalize([])
  with pytest.raises(ValueError, match="allow-non-persistent-buffers"):
    normalize(["", "a"])
  with pytest.raises(ValueError, match="allow-non-persistent-buffers"):
    normalize([1])


def test_resolve_allowlist_default_exact_and_partial_rejection() -> None:
  resolve = support_module.resolve_non_persistent_buffer_allowlist
  assert resolve([], None) == ()
  assert resolve(["freqs", "extra_rope"], ["freqs", "extra_rope", "freqs"]) == (
    "freqs",
    "extra_rope",
  )

  with pytest.raises(ValueError) as excinfo:
    resolve(["freqs", "extra_rope"], None)
  message = str(excinfo.value)
  assert "non-persistent buffer" in message
  assert "freqs" in message and "extra_rope" in message
  assert "--allow-non-persistent-buffers" in message

  with pytest.raises(ValueError) as excinfo:
    resolve(["freqs", "extra_rope"], ["freqs"])
  message = str(excinfo.value)
  assert "non-persistent buffer" in message
  assert "extra_rope" in message

  for bad_allow in (["missing.name"], ["freq"], ["proj.freqs"]):
    with pytest.raises(ValueError) as excinfo:
      resolve(["freqs", "extra_rope"], bad_allow)
    message = str(excinfo.value)
    assert bad_allow[0] in message
    assert "non-persistent buffer" in message
    assert "extra_rope" in message


def test_converter_cli_flag_parsing_and_streaming_only(tmp_path, monkeypatch, capsys) -> None:
  from cache_dit.quantization import converter

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *a, **k: True))
  root = tmp_path / "model"
  root.mkdir()
  base = [
    str(root),
    "--save-dir",
    str(root),
    "--quantize-config",
    "float8_per_row,backend=cache_dit",
  ]
  assert converter._get_args(base).allow_non_persistent_buffers is None
  args = converter._get_args(
    base + ["--streaming", "--allow-non-persistent-buffers", "time_text_embed.time_proj.freqs"])
  assert args.allow_non_persistent_buffers == ("time_text_embed.time_proj.freqs", )
  args = converter._get_args(base + ["--streaming", "--allow-non-persistent-buffers", "a, b ,a"])
  assert args.allow_non_persistent_buffers == ("a", "b")

  with pytest.raises(SystemExit) as excinfo:
    converter._get_args(base + ["--allow-non-persistent-buffers", "freqs"])
  assert excinfo.value.code == 2
  assert "--allow-non-persistent-buffers requires --streaming" in capsys.readouterr().err

  with pytest.raises(SystemExit) as excinfo:
    converter._get_args(base + ["--streaming", "--allow-non-persistent-buffers", "freqs,"])
  assert excinfo.value.code == 2
  assert "allow-non-persistent-buffers" in capsys.readouterr().err

  with pytest.raises(SystemExit):
    converter._get_args(["--help"])
  assert "--allow-non-persistent-buffers" in capsys.readouterr().out


def test_build_binding_rejects_default_and_allows_exact_nonpersistent(
  tmp_path,
  allow_quant_backends,
) -> None:
  component_dir = tmp_path / "component"
  _write_component_source(component_dir)
  shell = _meta_shell()
  index = binding_module.SourceWeightIndex.load(component_dir)
  config = _toy_config()

  with pytest.raises(ValueError) as excinfo:
    binding_module.build_binding(component="transformer",
                                 shell=shell,
                                 config=config,
                                 source_index=index)
  message = str(excinfo.value)
  assert "non-persistent buffer" in message
  assert "freqs" in message and "extra_rope" in message
  assert "--allow-non-persistent-buffers" in message

  with pytest.raises(ValueError) as excinfo:
    binding_module.build_binding(component="transformer",
                                 shell=shell,
                                 config=config,
                                 source_index=index,
                                 allow_non_persistent_buffers=("freqs", ))
  message = str(excinfo.value)
  assert "non-persistent buffer" in message
  assert "extra_rope" in message

  binding = binding_module.build_binding(
    component="transformer",
    shell=shell,
    config=config,
    source_index=index,
    allow_non_persistent_buffers=("freqs", "extra_rope"),
  )
  assert binding.allowed_non_persistent_buffers == ("freqs", "extra_rope")
  assert set(binding.target_specs) == {"proj.qweight", "proj.wscales", "proj.bias"}
  assert not any("freqs" in key or "extra_rope" in key for key in binding.target_specs)

  for bad_allow in (("time_text_embed.time_proj.freqs", ), ("freq", )):
    with pytest.raises(ValueError) as excinfo:
      binding_module.build_binding(component="transformer",
                                   shell=shell,
                                   config=config,
                                   source_index=index,
                                   allow_non_persistent_buffers=bad_allow)
    message = str(excinfo.value)
    assert bad_allow[0] in message
    assert "freqs" in message and "extra_rope" in message


def test_prepare_component_extracts_constructor_buffers(tmp_path, allow_quant_backends) -> None:
  component_dir = tmp_path / "component"
  _write_component_source(component_dir)
  expected = _fresh_reference_buffers()

  info = runner_module._prepare_component(name="transformer",
                                          cls=_ConstantBufferToy,
                                          component_dir=component_dir,
                                          config=_toy_config(),
                                          allow_non_persistent_buffers=("freqs", "extra_rope"))
  extracted = info["nonpersistent_buffers"]
  assert set(extracted) == {"freqs", "extra_rope"}
  for name, value in extracted.items():
    assert value.device.type == "cpu"
    assert value.dtype == expected[name].dtype
    assert torch.equal(value, expected[name])
    assert bool(torch.isfinite(value).all())

  with pytest.raises(ValueError, match="non-persistent buffer"):
    runner_module._prepare_component(name="transformer",
                                     cls=_ConstantBufferToy,
                                     component_dir=component_dir,
                                     config=_toy_config())

  with pytest.raises(ValueError, match="meta"):
    runner_module._prepare_component(name="transformer",
                                     cls=_ExplicitMetaBufferToy,
                                     component_dir=component_dir,
                                     config=_toy_config(),
                                     allow_non_persistent_buffers=("meta_rope", ))


def test_manifest_loader_roundtrip_for_allowed_buffers(tmp_path, allow_quant_backends) -> None:
  from safetensors import safe_open

  from cache_dit.quantization import serialization

  component_dir = tmp_path / "component"
  component_dir.mkdir()
  expected = _fresh_reference_buffers()
  buffers = runner_module._materialize_constructor_buffers(_ConstantBufferToy, {},
                                                           ("freqs", "extra_rope"))
  spec = runner_module._save_nonpersistent_buffers(component_dir, buffers)
  assert spec == {
    "weights": "buffers.safetensors",
    "tensors": ["extra_rope", "freqs"],
  }
  with safe_open(str(component_dir / "buffers.safetensors"), framework="pt", device="cpu") as f:
    assert set(f.keys()) == {"freqs", "extra_rope"}

  binding = SimpleNamespace(
    jobs=(),
    native_layers={},
    storage_dtypes={},
    tp_plan=None,
    auto_precision=None,
  )
  journal = SimpleNamespace(files=[], output_bytes=0, digests={})
  manifest = runner_module._component_manifest(
    component="transformer",
    class_ref="tests:ConstantBufferToy",
    config=_toy_config(),
    binding=binding,
    journal=journal,
    shard_size_bytes=1024,
    nonpersistent_buffers=spec,
  )
  assert manifest["nonpersistent_buffers"] == spec
  default_manifest = runner_module._component_manifest(
    component="transformer",
    class_ref="tests:ConstantBufferToy",
    config=_toy_config(),
    binding=binding,
    journal=journal,
    shard_size_bytes=1024,
  )
  assert "nonpersistent_buffers" not in default_manifest
  assert set(manifest) - set(default_manifest) == {"nonpersistent_buffers"}

  with torch.device("meta"):
    meta_module = _ConstantBufferToy()
  assert meta_module.freqs.is_meta and meta_module.extra_rope.is_meta
  serialization._load_nonpersistent_buffers(meta_module, component_dir, manifest)
  for name, value in expected.items():
    restored = getattr(meta_module, name)
    assert not restored.is_meta
    assert restored.dtype == value.dtype
    assert torch.equal(restored, value)
    assert bool(torch.isfinite(restored).all())


def test_resolve_state_allowlist_handles_buffers_and_attributes() -> None:
  resolve = support_module.resolve_non_persistent_state_allowlist
  assert resolve([], [], None) == ((), ())
  assert resolve(["freqs"], ["rope"], ["freqs", "rope"]) == (("freqs", ), ("rope", ))

  with pytest.raises(ValueError) as excinfo:
    resolve([], ["rope"], None)
  message = str(excinfo.value)
  assert "Streaming conversion cannot materialize tensor attribute(s)" in message
  assert "(meta shells hold no values); convert with the existing pipeline converter or remove " \
         "those attributes." in message
  assert "rope" in message and "--allow-non-persistent-buffers" in message

  with pytest.raises(ValueError, match="tensor attribute"):
    resolve(["freqs"], ["rope"], ["freqs"])
  with pytest.raises(ValueError, match="non-persistent buffer"):
    resolve(["freqs"], ["rope"], ["rope"])
  with pytest.raises(ValueError) as excinfo:
    resolve(["freqs"], ["rope"], ["missing"])
  message = str(excinfo.value)
  assert "missing" in message
  assert "Non-persistent buffers" in message and "tensor attributes" in message
  assert "freqs" in message and "rope" in message
  with pytest.raises(ValueError, match="non-persistent buffer"):
    resolve(["same"], ["same"], None)
  with pytest.raises(ValueError, match="ambiguous"):
    resolve(["same"], ["same"], ["same"])


def test_binding_requires_all_mixed_nonpersistent_state_listed(
  tmp_path,
  allow_quant_backends,
) -> None:
  component_dir = tmp_path / "component"
  _write_component_source(component_dir)
  shell = _meta_shell(_MixedToy)
  from cache_dit.quantization.serialization import _iter_tensor_attributes

  index = binding_module.SourceWeightIndex.load(component_dir)
  config = _toy_config()
  assert sorted(path for path, _k, _v in _iter_tensor_attributes(shell)) == ["rope"]

  with pytest.raises(ValueError, match="non-persistent buffer"):
    binding_module.build_binding(component="transformer",
                                 shell=shell,
                                 config=config,
                                 source_index=index)
  with pytest.raises(ValueError, match="tensor attribute"):
    binding_module.build_binding(component="transformer",
                                 shell=shell,
                                 config=config,
                                 source_index=index,
                                 allow_non_persistent_buffers=("freqs", "extra_rope"))
  with pytest.raises(ValueError, match="non-persistent buffer"):
    binding_module.build_binding(component="transformer",
                                 shell=shell,
                                 config=config,
                                 source_index=index,
                                 allow_non_persistent_buffers=("rope", ))
  binding = binding_module.build_binding(
    component="transformer",
    shell=shell,
    config=config,
    source_index=index,
    allow_non_persistent_buffers=("freqs", "extra_rope", "rope"),
  )
  assert binding.allowed_non_persistent_buffers == ("freqs", "extra_rope")
  assert binding.allowed_tensor_attributes == ("rope", )
  assert not any("freqs" in key or "rope" in key for key in binding.target_specs)


def test_mixed_manifest_loader_roundtrip_passes_assert_materialized(
  tmp_path,
  allow_quant_backends,
) -> None:
  from cache_dit.quantization import serialization

  component_dir = tmp_path / "component"
  _write_component_source(component_dir)
  reference = _MixedToy()
  info = runner_module._prepare_component(
    name="transformer",
    cls=_MixedToy,
    component_dir=component_dir,
    config=_toy_config(),
    allow_non_persistent_buffers=("freqs", "extra_rope", "rope"),
  )
  buffers = info["nonpersistent_buffers"]
  attributes = info["tensor_attributes"]
  assert set(buffers) == {"freqs", "extra_rope"}
  assert set(attributes) == {"rope"}
  assert attributes["rope"][0] == "list"
  for index, tensor in enumerate(attributes["rope"][1]):
    assert torch.equal(tensor, reference.rope[index])
    assert bool(torch.isfinite(tensor.real).all()) and bool(torch.isfinite(tensor.imag).all())

  buffer_spec = runner_module._save_nonpersistent_buffers(component_dir, buffers)
  attribute_spec = runner_module._save_tensor_attributes(component_dir, attributes)
  assert attribute_spec["weights"] == "attributes.safetensors"
  assert attribute_spec["entries"] == [{"path": "rope", "kind": "list", "length": 2}]
  assert set(attribute_spec["complex"]) == {"rope.0", "rope.1"}

  binding = SimpleNamespace(jobs=(),
                            native_layers={},
                            storage_dtypes={},
                            tp_plan=None,
                            auto_precision=None)
  journal = SimpleNamespace(files=[], output_bytes=0, digests={})
  default_manifest = runner_module._component_manifest(component="transformer",
                                                       class_ref="tests:MixedToy",
                                                       config=_toy_config(),
                                                       binding=binding,
                                                       journal=journal,
                                                       shard_size_bytes=1024)
  manifest = runner_module._component_manifest(component="transformer",
                                               class_ref="tests:MixedToy",
                                               config=_toy_config(),
                                               binding=binding,
                                               journal=journal,
                                               shard_size_bytes=1024,
                                               nonpersistent_buffers=buffer_spec,
                                               tensor_attributes=attribute_spec)
  assert manifest["nonpersistent_buffers"] == buffer_spec
  assert manifest["tensor_attributes"] == attribute_spec
  assert set(manifest) - set(default_manifest) == {
    "nonpersistent_buffers",
    "tensor_attributes",
  }

  with torch.device("meta"):
    meta_module = _MixedToy()
  meta_module.proj.weight = torch.nn.Parameter(torch.zeros(meta_module.proj.weight.shape,
                                                           dtype=meta_module.proj.weight.dtype),
                                               requires_grad=False)
  meta_module.proj.bias = torch.nn.Parameter(torch.zeros(meta_module.proj.bias.shape,
                                                         dtype=meta_module.proj.bias.dtype),
                                             requires_grad=False)
  serialization._load_nonpersistent_buffers(meta_module, component_dir, manifest)
  serialization._load_tensor_attributes(meta_module, component_dir, manifest, torch.device("cpu"))
  serialization._assert_materialized(meta_module)
  assert torch.equal(meta_module.freqs, reference.freqs)
  assert torch.equal(meta_module.extra_rope, reference.extra_rope)
  for restored, expected in zip(meta_module.rope, reference.rope):
    assert restored.dtype == expected.dtype
    assert torch.equal(restored, expected)


def test_constructor_state_rejects_meta_and_nonfinite_values(allow_quant_backends) -> None:
  with pytest.raises(ValueError, match="meta"):
    runner_module._materialize_constructor_state(_ExplicitMetaAttrToy, {},
                                                 attribute_names=("meta_attr", ))
  with pytest.raises(ValueError, match="non-finite"):
    runner_module._materialize_constructor_state(_NonFiniteToy, {}, attribute_names=("bad_attr", ))
  with pytest.raises(ValueError, match="non-finite"):
    runner_module._materialize_constructor_state(_NonFiniteToy, {}, buffer_names=("bad_buf", ))


def test_meta_candidates_exclude_concrete_cpu_state() -> None:
  candidates = support_module.meta_non_persistent_state_candidates
  shell = _meta_shell(_MixedMetaConcreteToy)
  assert shell.rope_bands.device.type == "cpu" and not shell.rope_bands.is_meta
  assert shell.cpu_bands.device.type == "cpu" and not shell.cpu_bands.is_meta
  assert candidates(shell) == (["extra_rope", "freqs"], [])
  assert candidates(_ConcreteOnlyStateToy()) == ([], [])

  buffers, attributes = candidates(shell)
  with pytest.raises(ValueError) as excinfo:
    support_module.resolve_non_persistent_state_allowlist(buffers, attributes, None)
  message = str(excinfo.value)
  assert "freqs" in message and "extra_rope" in message
  assert "rope_bands" not in message and "cpu_bands" not in message

  for bad in (("freqs", "extra_rope", "rope_bands"), ("rope_bands", ), ("cpu_bands", )):
    with pytest.raises(ValueError) as excinfo:
      support_module.resolve_non_persistent_state_allowlist(buffers, attributes, bad)
    message = str(excinfo.value)
    assert "do not match any meta non-persistent buffer or tensor attribute" in message
    assert bad[-1] in message
    assert ("Non-persistent buffers (2): ['extra_rope', 'freqs']; tensor attributes (0): []"
            in message)


def test_prepare_component_concrete_state_needs_no_allowlist(tmp_path,
                                                             allow_quant_backends) -> None:
  component_dir = tmp_path / "component"
  _write_component_source(component_dir)
  config = _toy_config()

  info = runner_module._prepare_component(name="transformer",
                                          cls=_ConcreteOnlyStateToy,
                                          component_dir=component_dir,
                                          config=config)
  assert info["nonpersistent_buffers"] == {}
  assert info["tensor_attributes"] == {}
  shell = info["shell"]
  assert not shell.rope_bands.is_meta and shell.rope_bands.device.type == "cpu"
  assert not shell.cpu_bands.is_meta and shell.cpu_bands.device.type == "cpu"
  for concrete in ("rope_bands", "cpu_bands"):
    with pytest.raises(ValueError, match="do not match any meta"):
      runner_module._prepare_component(name="transformer",
                                       cls=_ConcreteOnlyStateToy,
                                       component_dir=component_dir,
                                       config=config,
                                       allow_non_persistent_buffers=(concrete, ))

  with pytest.raises(ValueError) as excinfo:
    runner_module._prepare_component(name="transformer",
                                     cls=_MixedMetaConcreteToy,
                                     component_dir=component_dir,
                                     config=config)
  message = str(excinfo.value)
  assert "freqs" in message and "extra_rope" in message
  assert "rope_bands" not in message and "cpu_bands" not in message

  mixed = runner_module._prepare_component(name="transformer",
                                           cls=_MixedMetaConcreteToy,
                                           component_dir=component_dir,
                                           config=config,
                                           allow_non_persistent_buffers=("freqs", "extra_rope"))
  assert set(mixed["nonpersistent_buffers"]) == {"freqs", "extra_rope"}
  assert mixed["tensor_attributes"] == {}
  assert "cpu_bands" not in mixed["nonpersistent_buffers"]
  assert runner_module._save_tensor_attributes(component_dir, mixed["tensor_attributes"]
                                               or None) is None
  assert not (component_dir / "attributes.safetensors").exists()

  binding = SimpleNamespace(jobs=(),
                            native_layers={},
                            storage_dtypes={},
                            tp_plan=None,
                            auto_precision=None)
  journal = SimpleNamespace(files=[], output_bytes=0, digests={})
  default_manifest = runner_module._component_manifest(component="transformer",
                                                       class_ref="tests:MixedMetaConcreteToy",
                                                       config=config,
                                                       binding=binding,
                                                       journal=journal,
                                                       shard_size_bytes=1024)
  buffer_spec = runner_module._save_nonpersistent_buffers(component_dir,
                                                          mixed["nonpersistent_buffers"])
  manifest = runner_module._component_manifest(component="transformer",
                                               class_ref="tests:MixedMetaConcreteToy",
                                               config=config,
                                               binding=binding,
                                               journal=journal,
                                               shard_size_bytes=1024,
                                               nonpersistent_buffers=buffer_spec,
                                               tensor_attributes=None)
  assert "tensor_attributes" not in manifest
  assert manifest["nonpersistent_buffers"] == buffer_spec
  assert set(manifest) - set(default_manifest) == {"nonpersistent_buffers"}


def test_build_binding_candidates_ignore_concrete_state(tmp_path, allow_quant_backends) -> None:
  component_dir = tmp_path / "component"
  _write_component_source(component_dir)
  shell = _meta_shell(_MixedMetaConcreteToy)
  index = binding_module.SourceWeightIndex.load(component_dir)
  config = _toy_config()

  with pytest.raises(ValueError) as excinfo:
    binding_module.build_binding(component="transformer",
                                 shell=shell,
                                 config=config,
                                 source_index=index)
  message = str(excinfo.value)
  assert "non-persistent buffer" in message
  assert "freqs" in message and "extra_rope" in message
  assert "rope_bands" not in message and "cpu_bands" not in message

  with pytest.raises(ValueError, match="do not match any meta"):
    binding_module.build_binding(component="transformer",
                                 shell=shell,
                                 config=config,
                                 source_index=index,
                                 allow_non_persistent_buffers=("freqs", "extra_rope", "rope_bands"))
  binding = binding_module.build_binding(component="transformer",
                                         shell=shell,
                                         config=config,
                                         source_index=index,
                                         allow_non_persistent_buffers=("freqs", "extra_rope"))
  assert binding.allowed_non_persistent_buffers == ("freqs", "extra_rope")
  assert binding.allowed_tensor_attributes == ()
  assert not any("freqs" in key or "extra_rope" in key or "rope_bands" in key
                 for key in binding.target_specs)


def test_prepare_component_magi2_base_concrete_bands_default(tmp_path,
                                                             allow_quant_backends) -> None:
  import dataclasses
  import json

  from safetensors.torch import save_file

  from cache_dit.models.pipelines.magi2.base_configuration import Magi2BaseConfig, \
      Magi2BaseMoEConfig
  from cache_dit.models.pipelines.magi2.base_transformer import Magi2BaseTransformer

  moe = dataclasses.replace(Magi2BaseMoEConfig(), layers=(0, ))
  component_config = dataclasses.replace(Magi2BaseConfig(),
                                         num_layers=1,
                                         multimodal_layers=(),
                                         moe=moe,
                                         packed_experts=True)
  component_dir = tmp_path / "transformer"
  component_dir.mkdir()
  (component_dir / "config.json").write_text(json.dumps(component_config.to_dict()),
                                             encoding="utf-8")
  save_file({"dummy": torch.zeros(1, dtype=torch.bfloat16)},
            str(component_dir / "model.safetensors"))
  config = QuantizeConfig(backend="cache_dit", quant_type="nvfp4", regional_quantize=False)

  info = runner_module._prepare_component(name="transformer",
                                          cls=Magi2BaseTransformer,
                                          component_dir=component_dir,
                                          config=config)
  shell = info["shell"]
  bands = shell.pre_adapter.rope.bands
  assert not bands.is_meta and bands.device.type == "cpu" and bands.dtype == torch.float32
  assert info["nonpersistent_buffers"] == {}
  assert info["tensor_attributes"] == {}
  with pytest.raises(ValueError) as excinfo:
    runner_module._prepare_component(name="transformer",
                                     cls=Magi2BaseTransformer,
                                     component_dir=component_dir,
                                     config=config,
                                     allow_non_persistent_buffers=("pre_adapter.rope.bands", ))
  message = str(excinfo.value)
  assert "pre_adapter.rope.bands" in message
  assert "do not match any meta non-persistent buffer or tensor attribute" in message
  assert "Non-persistent buffers (0): []; tensor attributes (0): []" in message

  binding = SimpleNamespace(jobs=(),
                            native_layers={},
                            storage_dtypes={},
                            tp_plan=None,
                            auto_precision=None)
  journal = SimpleNamespace(files=[], output_bytes=0, digests={})
  manifest = runner_module._component_manifest(component="transformer",
                                               class_ref="cache_dit:Magi2BaseTransformer",
                                               config=config,
                                               binding=binding,
                                               journal=journal,
                                               shard_size_bytes=1024)
  assert "tensor_attributes" not in manifest
  assert "nonpersistent_buffers" not in manifest
  assert not (component_dir / "attributes.safetensors").exists()
