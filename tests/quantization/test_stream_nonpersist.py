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


def test_streaming_text_encoder_supported_whitelist_matrix(allow_quant_backends) -> None:
  from cache_dit.quantization.streaming.support import STREAMING_TEXT_ENCODER_QUANT_TYPES
  from cache_dit.quantization.streaming.support import streaming_text_encoder_supported

  assert set(STREAMING_TEXT_ENCODER_QUANT_TYPES) == {
    "float8_per_row", "float8_per_tensor", "float8_per_block", "float8_weight_only",
    "nvfp4_weight_only"
  }
  for quant_type in sorted(STREAMING_TEXT_ENCODER_QUANT_TYPES):
    config = QuantizeConfig(backend="cache_dit", quant_type=quant_type, regional_quantize=False)
    supported, reason = streaming_text_encoder_supported(config)
    assert supported is True and reason == ""
  for quant_type in ("int8_per_row", "int8_weight_only", "int4_weight_only", "nvfp4"):
    fake = SimpleNamespace(quant_type=quant_type, backend=QuantizeBackend.TORCHAO)
    supported, reason = streaming_text_encoder_supported(fake)
    assert supported is False
    assert "float8_per_row" in reason and "nvfp4_weight_only" in reason
    assert "backend=cache_dit" in reason and repr(quant_type) in reason
  torchao_config = QuantizeConfig(backend="torchao",
                                  quant_type="float8_weight_only",
                                  regional_quantize=False)
  supported, reason = streaming_text_encoder_supported(torchao_config)
  assert supported is False
  assert "backend='TORCHAO'" in reason and "pass backend=cache_dit" in reason
  assert "float8_weight_only" in reason


def test_streaming_cli_gate_accepts_whitelisted_text_encoder(tmp_path,
                                                             allow_quant_backends) -> None:
  import importlib

  converter = importlib.import_module("cache_dit.quantization.converter")
  root = tmp_path / "model"
  root.mkdir()
  base = [str(root), "--save-dir", str(root), "--streaming"]
  cases = [
    ("nvfp4,backend=cache_dit,text:nvfp4_weight_only", "nvfp4_weight_only"),
    ("float8_per_row,backend=cache_dit,text:float8_weight_only", "float8_weight_only"),
    ("float8_per_row,backend=cache_dit,text:float8_wo", "float8_weight_only"),
    ("float8_weight_only,backend=cache_dit,text_encoder=true", "float8_weight_only"),
    ("nvfp4,backend=cache_dit,text:float8_per_row", "float8_per_row"),
  ]
  for quantize_config, expected_type in cases:
    args = converter._get_args(base + ["--quantize-config", quantize_config])
    assert args.quantize is True
    assert args.quantize_fields["text_encoder"] == expected_type
    assert args.streaming is True


def test_streaming_cli_gate_rejects_unsupported_text_encoder_combinations(
    tmp_path, allow_quant_backends, capsys) -> None:
  import importlib

  converter = importlib.import_module("cache_dit.quantization.converter")
  root = tmp_path / "model"
  root.mkdir()
  base = [str(root), "--save-dir", str(root), "--streaming"]
  cases = [
    ("nvfp4,backend=cache_dit,text:int4_weight_only",
     ["float8_per_row", "nvfp4_weight_only", "backend=cache_dit", "'int4_weight_only'"]),
    ("float8_per_row,backend=cache_dit,text:int8_per_row",
     ["float8_per_block", "backend=cache_dit", "'int8_per_row'"]),
    ("nvfp4,text:nvfp4_weight_only",
     ["backend=cache_dit", "nvfp4_weight_only", "TORCHAO", "pass backend=cache_dit"]),
    ("text_encoder=float8_weight_only", ["transformer quant_type", "text-encoder-only"]),
    ("nvfp4,backend=cache_dit,text:float8_per_row,precision_plan=proj:float8_per_row",
     ["uniform quant_type", "precision_plan"]),
  ]
  for quantize_config, expected_parts in cases:
    with pytest.raises(SystemExit) as excinfo:
      converter._get_args(base + ["--quantize-config", quantize_config])
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    for part in expected_parts:
      assert part in stderr, (quantize_config, part, stderr)
  with pytest.raises(SystemExit) as excinfo:
    converter._get_args(base + [
      "--quantize-config", "nvfp4,backend=cache_dit,text:float8_weight_only", "--parallel-config",
      "tp=2"
    ])
  assert excinfo.value.code == 2
  assert "single-rank" in capsys.readouterr().err
  assert not (root / "cache_dit_quant").exists()
  assert not (root / "quant_manifest.json").exists()
  non_stream = converter._get_args(
    [str(root), "--save-dir",
     str(root), "--quantize-config", "nvfp4,text:int4_weight_only"])
  assert non_stream.quantize_fields["text_encoder"] == "int4_weight_only"


def test_primary_text_encoder_selection_matches_parse_text_encoder() -> None:
  from cache_dit.quantization.streaming.text_encoder import resolve_primary_text_encoder_name
  from cache_dit.utils import parse_text_encoder

  def make_pipe(class_name: str, names: tuple[str, ...]):
    return type(class_name, (), {name: None for name in names})()

  cases = [
    ("FluxPipeline", ("text_encoder", "text_encoder_2"), "text_encoder_2"),
    ("QwenImage21Pipeline", ("text_encoder", ), "text_encoder"),
    ("HunyuanVideoPipeline", ("text_encoder", "text_encoder_2"), "text_encoder"),
    ("Kandinsky5Pipeline", ("text_encoder", "text_encoder_2"), "text_encoder"),
    ("HiDreamImagePipeline", ("text_encoder", "text_encoder_3"), "text_encoder_3"),
    ("GlmImagePipeline", ("vision_language_encoder", "text_encoder"), "vision_language_encoder"),
    ("Flux2KleinPipeline", ("text_encoder", "vision_language_encoder"), "text_encoder"),
    ("SchedulerOnlyPipeline", (), None),
  ]
  for class_name, names, expected in cases:
    model_index = {"_class_name": class_name}
    for name in names:
      model_index[name] = ["transformers", "DummyEncoder"]
    resolved = resolve_primary_text_encoder_name(model_index)
    _, parsed = parse_text_encoder(make_pipe(class_name, names))
    assert resolved == expected, (class_name, resolved, expected)
    assert parsed == expected, (class_name, parsed, expected)


def _journal_writer(component_dir: Path,
                    *,
                    payload: bytes,
                    calls: list | None = None,
                    stale_file: bool = False,
                    interrupt: bool = False):

  def write() -> dict:
    if calls is not None:
      calls.append(payload)
    (component_dir / "component_manifest.json").write_text('{"native_layers": {"a": {}, "b": {}}}',
                                                           encoding="utf-8")
    (component_dir / "config.json").write_text("{}", encoding="utf-8")
    (component_dir / "weights.safetensors").write_bytes(payload)
    if stale_file:
      (component_dir / "stale.bin").write_bytes(b"stale")
    if interrupt:
      raise RuntimeError("simulated interruption")
    return {"quantized_layers": 2}

  return write


def _te_config(quant_type: str = "nvfp4_weight_only") -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit", quant_type=quant_type, regional_quantize=False)


class _FakeTextEncoder(nn.Module):
  pass


def test_text_encoder_journal_state_machine_interruption_and_tamper(tmp_path,
                                                                    allow_quant_backends) -> None:
  import json

  from cache_dit.quantization.streaming.journal import canonical_digest
  from cache_dit.quantization.streaming.text_encoder import TEXT_ENCODER_JOURNAL
  from cache_dit.quantization.streaming.text_encoder import clear_text_encoder_component_dir
  from cache_dit.quantization.streaming.text_encoder import convert_text_encoder_component

  def convert(component_dir: Path, *, config=None, resume: bool, writer):
    return convert_text_encoder_component(component="text_encoder",
                                          source_dir=tmp_path / "source",
                                          component_dir=component_dir,
                                          cls=_FakeTextEncoder,
                                          config=config or _te_config(),
                                          device=torch.device("cpu"),
                                          resume=resume,
                                          convert_fn=writer)

  def read_journal(component_dir: Path):
    return json.loads((component_dir / TEXT_ENCODER_JOURNAL).read_text(encoding="utf-8"))

  component_dir = tmp_path / "cache_dit_quant" / "text_encoder"
  calls: list = []
  stats = convert(component_dir,
                  resume=False,
                  writer=_journal_writer(component_dir, payload=b"v1", calls=calls))
  assert stats["resumed"] is False and stats["recomputed"] is False
  assert stats["quantized_layers"] == 2 and stats["output_files"] == 3
  journal = read_journal(component_dir)
  assert journal["format"] == "cache_dit_streaming_text_encoder_journal"
  assert journal["complete"] is True and journal["quant_type"] == "nvfp4_weight_only"
  recorded = journal["artifacts"]["files"]
  assert set(recorded) == {"component_manifest.json", "config.json", "weights.safetensors"}
  assert TEXT_ENCODER_JOURNAL not in recorded
  assert journal["artifacts"]["output_digest"] == canonical_digest(recorded)

  skip_calls: list = []
  skipped = convert(component_dir,
                    resume=True,
                    writer=_journal_writer(component_dir, payload=b"never", calls=skip_calls))
  assert skipped["resumed"] is True and skipped["recomputed"] is False
  assert skip_calls == [] and skipped["artifact_digest"] == stats["artifact_digest"]

  interrupted_dir = tmp_path / "cache_dit_quant" / "interrupted" / "text_encoder"
  with pytest.raises(RuntimeError, match="simulated interruption"):
    convert(interrupted_dir,
            resume=False,
            writer=_journal_writer(interrupted_dir,
                                   payload=b"partial",
                                   stale_file=True,
                                   interrupt=True))
  pending = read_journal(interrupted_dir)
  assert pending["complete"] is False and pending["artifacts"] is None
  assert (interrupted_dir / "stale.bin").is_file()
  redo_calls: list = []
  redone = convert(interrupted_dir,
                   resume=True,
                   writer=_journal_writer(interrupted_dir, payload=b"v2", calls=redo_calls))
  assert redone["recomputed"] is True and redone["resumed"] is False
  assert len(redo_calls) == 1
  assert not (interrupted_dir / "stale.bin").exists()
  assert (interrupted_dir / "weights.safetensors").read_bytes() == b"v2"
  assert set(read_journal(interrupted_dir)["artifacts"]["files"]) == {
    "component_manifest.json", "config.json", "weights.safetensors"
  }

  tampered_dir = tmp_path / "tampered"
  convert(tampered_dir, resume=False, writer=_journal_writer(tampered_dir, payload=b"good"))
  (tampered_dir / "weights.safetensors").write_bytes(b"bad")
  with pytest.raises(ValueError, match="digest changed"):
    convert(tampered_dir, resume=True, writer=_journal_writer(tampered_dir, payload=b"x"))

  extra_dir = tmp_path / "extra"
  convert(extra_dir, resume=False, writer=_journal_writer(extra_dir, payload=b"good"))
  (extra_dir / "unexpected.bin").write_bytes(b"x")
  with pytest.raises(ValueError, match="unexpected"):
    convert(extra_dir, resume=True, writer=_journal_writer(extra_dir, payload=b"x"))

  missing_dir = tmp_path / "missing"
  convert(missing_dir, resume=False, writer=_journal_writer(missing_dir, payload=b"good"))
  (missing_dir / "weights.safetensors").unlink()
  with pytest.raises(ValueError, match="missing"):
    convert(missing_dir, resume=True, writer=_journal_writer(missing_dir, payload=b"x"))

  reconfig_dir = tmp_path / "reconfig"
  convert(reconfig_dir, resume=False, writer=_journal_writer(reconfig_dir, payload=b"good"))
  with pytest.raises(ValueError, match="quant_type"):
    convert(reconfig_dir,
            config=_te_config("float8_weight_only"),
            resume=True,
            writer=_journal_writer(reconfig_dir, payload=b"x"))
  digest_dir = tmp_path / "digest"
  convert(digest_dir, resume=False, writer=_journal_writer(digest_dir, payload=b"good"))
  changed_excludes = QuantizeConfig(backend="cache_dit",
                                    quant_type="nvfp4_weight_only",
                                    exclude_layers=["custom_exclude"],
                                    regional_quantize=False)
  with pytest.raises(ValueError, match="config_digest"):
    convert(digest_dir,
            config=changed_excludes,
            resume=True,
            writer=_journal_writer(digest_dir, payload=b"x"))

  foreign_dir = tmp_path / "foreign"
  foreign_dir.mkdir()
  (foreign_dir / "weights.safetensors").write_bytes(b"foreign")
  with pytest.raises(FileExistsError):
    convert(foreign_dir, resume=False, writer=_journal_writer(foreign_dir, payload=b"x"))
  with pytest.raises(ValueError, match="text_encoder_journal.json not found"):
    convert(foreign_dir, resume=True, writer=_journal_writer(foreign_dir, payload=b"x"))

  empty_dir = tmp_path / "empty"
  empty_dir.mkdir()
  empty_stats = convert(empty_dir,
                        resume=False,
                        writer=_journal_writer(empty_dir, payload=b"fresh"))
  assert empty_stats["resumed"] is False and empty_stats["recomputed"] is False

  sibling = tmp_path / "sibling.txt"
  sibling.write_text("keep", encoding="utf-8")
  (empty_dir / "nested").mkdir()
  (empty_dir / "nested" / "file.bin").write_bytes(b"x")
  clear_text_encoder_component_dir(empty_dir)
  assert list(empty_dir.iterdir()) == []
  assert sibling.read_text(encoding="utf-8") == "keep"


def test_text_encoder_manifest_entry_and_pipeline_manifest_merge(tmp_path, monkeypatch) -> None:
  import json

  from transformers import Qwen3Config, Qwen3ForCausalLM

  from cache_dit.quantization.serialization import _class_ref
  from cache_dit.quantization.serialization import detect_quantized_pipeline
  from cache_dit.quantization.serialization import load_quantized_pipeline_components
  from cache_dit.quantization.streaming.runner import _top_manifest
  from cache_dit.quantization.streaming.text_encoder import text_encoder_manifest_entry

  root = tmp_path / "ckpt"
  te_class_ref = _class_ref(Qwen3ForCausalLM)
  transformer_dir = root / "cache_dit_quant" / "transformer"
  te_dir = root / "cache_dit_quant" / "text_encoder"
  transformer_dir.mkdir(parents=True)
  te_dir.mkdir(parents=True)
  (root / "text_encoder").mkdir()
  (root / "transformer").mkdir()
  component_manifest = {
    "format": "cache_dit_quantized_component",
    "version": 1,
    "component": "transformer",
    "backend": "CACHE_DIT",
    "quant_type": "nvfp4",
    "serialization": "native_fp4",
    "class": te_class_ref,
    "quantize_config": {},
  }
  for component_dir in (transformer_dir, te_dir):
    (component_dir / "component_manifest.json").write_text(json.dumps(component_manifest),
                                                           encoding="utf-8")
    Qwen3Config(hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                vocab_size=64).save_pretrained(component_dir)
  (te_dir / "text_encoder_journal.json").write_text("{}", encoding="utf-8")

  te_entry = text_encoder_manifest_entry(save_dir=root,
                                         component_dir=te_dir,
                                         class_ref=te_class_ref,
                                         serialization="native_fp4")
  assert set(te_entry) == {"manifest", "config", "class", "serialization", "tp_sharded"}
  assert te_entry["tp_sharded"] is False
  assert te_entry["manifest"] == "cache_dit_quant/text_encoder/component_manifest.json"
  assert te_entry["config"] == "cache_dit_quant/text_encoder/config.json"

  model_index = {
    "_class_name": "QwenImage21Pipeline",
    "transformer": ["diffusers", "FluxTransformer2DModel"],
    "text_encoder": ["transformers", "Qwen3ForCausalLM"],
  }
  rank_stats = [{
    "transformer": {
      "component_dir_rel": "cache_dit_quant/transformer",
      "class": te_class_ref,
      "serialization": "native_fp4",
      "output_digest": "a" * 64,
    }
  }]
  manifest = _top_manifest(save_dir=root,
                           source_model=str(root),
                           model_index=model_index,
                           component_names=["transformer"],
                           rank_stats=rank_stats,
                           tp_size=1,
                           text_encoder_entry=("text_encoder", te_entry))
  assert set(manifest["components"]) == {"transformer", "text_encoder"}
  assert set(manifest["streaming"]["components"]) == {"transformer"}
  assert manifest["components"]["text_encoder"] == te_entry
  assert "text_encoder" in manifest["local_components"]
  plain = _top_manifest(save_dir=root,
                        source_model=str(root),
                        model_index=model_index,
                        component_names=["transformer"],
                        rank_stats=rank_stats,
                        tp_size=1)
  assert set(plain["components"]) == {"transformer"}
  assert "text_encoder" not in plain["components"]
  (root / "quant_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
  parsed = detect_quantized_pipeline(root)
  assert parsed is not None and parsed["components"]["text_encoder"]["tp_sharded"] is False

  import cache_dit.quantization.serialization as serialization_module

  loaded = {}

  def fake_load(module,
                component_dir,
                *,
                svdq_overrides=None,
                assign_local=False,
                tp_rank=0,
                device=None):
    loaded[str(component_dir)] = {
      "svdq_overrides": svdq_overrides,
      "assign_local": assign_local,
      "tp_rank": tp_rank,
    }
    return module

  monkeypatch.setattr(serialization_module, "load_quantized_component", fake_load)
  load_quantized_pipeline_components(root)
  te_key = str(te_dir.resolve())
  assert te_key in loaded
  assert loaded[te_key] == {
    "svdq_overrides": None,
    "assign_local": False,
    "tp_rank": 0,
  }
  assert loaded[str(transformer_dir.resolve())]["assign_local"] is False


def test_text_encoder_config_builder_matches_non_streaming_te_config(tmp_path,
                                                                     allow_quant_backends) -> None:
  import importlib

  converter = importlib.import_module("cache_dit.quantization.converter")
  from cache_dit.cli.quantize import _text_encoder_exclude_layers
  from cache_dit.cli.quantize import _text_encoder_fp4_kwargs
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.quantization.streaming.text_encoder import text_encoder_quantize_config

  root = tmp_path / "model"
  root.mkdir()
  cases = [
    ("nvfp4,backend=cache_dit,text:nvfp4_weight_only", "nvfp4_weight_only"),
    ("float8_per_row,backend=cache_dit,text:float8_weight_only", "float8_weight_only"),
  ]
  for quantize_config, text_type in cases:
    args = converter._get_args(
      [str(root), "--save-dir",
       str(root), "--streaming", "--quantize-config", quantize_config])
    actual = text_encoder_quantize_config(args, text_type)
    expected = build_quantize_config(args,
                                     quant_type=text_type,
                                     svdq_kwargs=None,
                                     fp8_fused_mlp=False,
                                     fp4_fused_mlp=False,
                                     fp4_kwargs=_text_encoder_fp4_kwargs(args, text_type),
                                     exclude_layers=_text_encoder_exclude_layers())
    for field in ("quant_type", "backend", "exclude_layers", "fp4_kwargs", "regional_quantize",
                  "per_tensor_fallback"):
      assert getattr(actual, field) == getattr(expected, field), field
    assert actual.exclude_layers == _text_encoder_exclude_layers()
    assert "mod" not in actual.exclude_layers
