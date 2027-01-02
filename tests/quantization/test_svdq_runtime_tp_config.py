"""CPU oracle for SVDQ rank authority, aliases, packed stages, TP chunking and meta specs."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from torch import nn

import cache_dit
from cache_dit import QuantizeConfig
from cache_dit.distributed.tensor_parallel.layers import (
  local_chunk_bounds,
  require_non_empty_local_chunk,
)
from cache_dit.quantization.config import (
  SVDQ_DQ_QUANT_TYPES,
  SVDQ_FAMILY_RANKS,
  _get_svdq_precision,
  canonical_svdq_manifest_precision,
  canonical_svdq_quant_type,
  is_offline_svdq_dq_tp_supported,
)
from cache_dit.quantization.shard import ShardSpec, slice_rowwise_input

CANONICAL_FAMILIES = ("int4", "nvfp4", "fp8", "w4a8", "w6a6", "w1a4", "w2a4", "w3a4")
ALIAS_FAMILIES = {"w8a8": "fp8", "fp6": "w6a6"}
BASE_SHAPE = (384, 768)


def _calibrate_noop(**kwargs) -> None:
  return None


def _ptq_config(quant_type: str, save_dir: Path, **kwargs) -> QuantizeConfig:
  return QuantizeConfig(quant_type=quant_type,
                        calibrate_fn=_calibrate_noop,
                        serialize_to=str(save_dir),
                        regional_quantize=False,
                        **kwargs)


def _dq_config(quant_type: str, **kwargs) -> QuantizeConfig:
  return QuantizeConfig(quant_type=quant_type,
                        regional_quantize=False,
                        svdq_kwargs={"quantize_device": "cpu"},
                        **kwargs)


@pytest.mark.parametrize("family", sorted(SVDQ_FAMILY_RANKS))
def test_svdq_rank_matrix_accepts_every_listed_rank(family: str, tmp_path: Path) -> None:
  """Every rank in the authority table constructs both DQ and PTQ configs."""

  save_dir = tmp_path / "ptq"
  for rank in SVDQ_FAMILY_RANKS[family]:
    dq = QuantizeConfig(quant_type=f"svdq_{family}_r{rank}_dq", regional_quantize=False)
    assert dq.get_svdq_rank() == rank
    ptq = _ptq_config(f"svdq_{family}_r{rank}", save_dir)
    assert ptq.get_svdq_rank() == rank


@pytest.mark.parametrize(("family", "bad_rank"), [
  ("int4", 7),
  ("int4", 512),
  ("nvfp4", 130),
  ("fp8", 16),
  ("w8a8", 256),
  ("w4a8", 512),
  ("w6a6", 16),
  ("fp6", 512),
  ("w1a4", 16),
  ("w2a4", 96),
  ("w3a4", 512),
])
def test_svdq_invalid_rank_fails_before_creating_directories(
  monkeypatch: pytest.MonkeyPatch,
  tmp_path: Path,
  family: str,
  bad_rank: int,
) -> None:
  """An illegal rank raises `supports rank` before `serialize_to` touches the filesystem."""

  created: list[str] = []
  monkeypatch.setattr("os.makedirs", lambda path, *a, **k: created.append(str(path)))
  with pytest.raises(ValueError, match="supports rank"):
    QuantizeConfig(quant_type=f"svdq_{family}_r{bad_rank}_dq",
                   regional_quantize=False,
                   serialize_to=str(tmp_path / "never"))
  with pytest.raises(ValueError, match="supports rank"):
    _ptq_config(f"svdq_{family}_r{bad_rank}", tmp_path / "never")
  assert not created
  assert not (tmp_path / "never").exists()


def test_svdq_alias_precision_and_manifest_helpers() -> None:
  assert _get_svdq_precision("svdq_w8a8_r32_dq") == "fp8"
  assert _get_svdq_precision("svdq_fp6_r32_dq") == "fp6"
  assert _get_svdq_precision("svdq_w6a6_r32_dq") == "w6a6"
  assert canonical_svdq_manifest_precision("w8a8") == "fp8"
  assert canonical_svdq_manifest_precision("fp6") == "w6a6"
  assert canonical_svdq_manifest_precision("w4a8") == "w4a8"
  assert canonical_svdq_quant_type("svdq_fp6_r64_dq") == "svdq_w6a6_r64_dq"
  assert canonical_svdq_quant_type("svdq_w8a8_r128") == "svdq_fp8_r128"
  for alias, canonical in ALIAS_FAMILIES.items():
    assert set(SVDQ_FAMILY_RANKS[alias]) == set(SVDQ_FAMILY_RANKS[canonical])
  for spelling in ("w8a8", "fp6", "w6a6", "fp8"):
    assert f"svdq_{spelling}_r32_dq" in SVDQ_DQ_QUANT_TYPES


def test_svdq_alias_configs_normalize_precision() -> None:
  assert QuantizeConfig(quant_type="svdq_w8a8_r32_dq",
                        regional_quantize=False).get_svdq_precision() == "fp8"
  assert QuantizeConfig(quant_type="svdq_w6a6_r32_dq",
                        regional_quantize=False).get_svdq_precision() == "w6a6"
  assert QuantizeConfig(quant_type="svdq_fp6_r32_dq",
                        regional_quantize=False).get_svdq_precision() == "fp6"


def test_svdq_precision_plan_rejected_before_mutation(monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path) -> None:
  created: list[str] = []
  monkeypatch.setattr("os.makedirs", lambda path, *a, **k: created.append(str(path)))
  with pytest.raises(ValueError, match="precision_plan is not supported for SVDQuant"):
    QuantizeConfig(
      quant_type="svdq_fp8_r32_dq",
      regional_quantize=False,
      serialize_to=str(tmp_path / "never"),
      precision_plan={"to_q": "float8_per_row"},
    )
  assert not created


def test_svdq_packed_stage_matrix_and_validation(tmp_path: Path) -> None:
  """Stages and inner_group combinations validate exactly like the packed quantizer contract."""

  assert QuantizeConfig(quant_type="svdq_w1a4_r64_dq",
                        regional_quantize=False).get_svdq_kwargs()["packed_a4_stages"] == 3
  assert QuantizeConfig(quant_type="svdq_w2a4_r64_dq",
                        regional_quantize=False).get_svdq_kwargs()["packed_a4_stages"] == 3
  assert QuantizeConfig(quant_type="svdq_w3a4_r64_dq",
                        regional_quantize=False).get_svdq_kwargs()["packed_a4_stages"] == 2
  explicit = QuantizeConfig(quant_type="svdq_w3a4_r64_dq",
                            regional_quantize=False,
                            svdq_kwargs={
                              "packed_a4_stages": 3,
                              "packed_a4_inner_group": 4
                            })
  assert explicit.get_svdq_kwargs()["packed_a4_stages"] == 3
  QuantizeConfig(quant_type="svdq_w1a4_r64_dq",
                 regional_quantize=False,
                 svdq_kwargs={
                   "packed_a4_stages": 3,
                   "packed_a4_inner_group": 2
                 })
  with pytest.raises(ValueError, match="only supported for W1A4/W2A4"):
    QuantizeConfig(quant_type="svdq_w3a4_r64_dq",
                   regional_quantize=False,
                   svdq_kwargs={
                     "packed_a4_stages": 3,
                     "packed_a4_inner_group": 2
                   })
  with pytest.raises(ValueError, match="requires svdq_kwargs\\['packed_a4_stages'\\] = 3"):
    QuantizeConfig(quant_type="svdq_w1a4_r64_dq",
                   regional_quantize=False,
                   svdq_kwargs={
                     "packed_a4_stages": 2,
                     "packed_a4_inner_group": 2
                   })
  with pytest.raises(ValueError, match="only supported for"):
    QuantizeConfig(quant_type="svdq_fp8_r32_dq",
                   regional_quantize=False,
                   svdq_kwargs={"packed_a4_stages": 3})


def test_local_chunk_bounds_and_empty_chunk_guard() -> None:
  """`local_chunk_bounds` stays `(start, length)`; the guard returns `(start, end)`."""

  assert [local_chunk_bounds(10, 4, rank) for rank in range(4)] == [(0, 3), (3, 3), (6, 3), (9, 1)]
  assert [local_chunk_bounds(3, 8, rank) for rank in range(8)] == [(0, 1), (1, 1),
                                                                   (2, 1)] + [(3, 0)] * 5
  assert require_non_empty_local_chunk(10, 4, 3) == (9, 10)
  for rank in (3, 7):
    with pytest.raises(ValueError, match="empty local shard"):
      require_non_empty_local_chunk(3, 8, rank)

  spec = ShardSpec(mesh=None, tp_size=4, tp_rank=2, mode="row", full_in_features=10)
  activation = torch.arange(20, dtype=torch.float32).reshape(2, 10)
  sliced = slice_rowwise_input(activation, spec)
  assert tuple(sliced.shape) == (2, 3)
  assert torch.equal(sliced, activation[:, 6:9])
  already_local = torch.zeros(2, 3)
  assert slice_rowwise_input(already_local, spec) is already_local
  empty_spec = ShardSpec(mesh=None, tp_size=8, tp_rank=5, mode="row", full_in_features=3)
  with pytest.raises(ValueError, match="empty local shard"):
    slice_rowwise_input(torch.zeros(2, 3), empty_spec)


def _meta_state_spec(module: nn.Module) -> dict[str, tuple[tuple[int, ...], torch.dtype, str]]:
  parameters = {name for name, _ in module.named_parameters()}
  return {
    name: (tuple(tensor.shape), tensor.dtype, "parameter" if name in parameters else "buffer")
    for name, tensor in module.state_dict().items()
  }


def _online_module(family: str,
                   *,
                   rank: int,
                   stages: int | None = None,
                   inner_group: int = 4,
                   shape: tuple[int, int] = BASE_SHAPE) -> nn.Module:
  module = nn.Sequential(nn.Linear(shape[0], shape[1], bias=True, dtype=torch.bfloat16).eval())
  svdq_kwargs = {"quantize_device": "cpu"}
  if stages is not None:
    svdq_kwargs["packed_a4_stages"] = stages
  if inner_group != 4:
    svdq_kwargs["packed_a4_inner_group"] = inner_group
  quantized = cache_dit.quantize(
    module,
    QuantizeConfig(quant_type=f"svdq_{family}_r{rank}_dq",
                   regional_quantize=False,
                   svdq_kwargs=svdq_kwargs))
  return quantized[0]


def _meta_module(family: str,
                 *,
                 rank: int,
                 stages: int | None = None,
                 inner_group: int = 4,
                 torch_dtype: torch.dtype = torch.bfloat16,
                 shape: tuple[int, int] = BASE_SHAPE) -> nn.Module:
  from cache_dit.quantization.svdquant.wNa4 import (SVDQW1A4Linear, SVDQW2A4Linear, SVDQW3A4Linear,
                                                    SVDQW4A4Linear)
  from cache_dit.quantization.svdquant.w6a6 import SVDQW6A6Linear
  from cache_dit.quantization.svdquant.wNa8 import SVDQW4A8Linear, SVDQW8A8Linear

  in_features, out_features = shape
  common = dict(in_features=in_features,
                out_features=out_features,
                rank=rank,
                bias=True,
                torch_dtype=torch_dtype,
                device="meta")
  if family in ("int4", "nvfp4"):
    return SVDQW4A4Linear(precision=family, **common)
  if family == "fp8":
    return SVDQW8A8Linear(**common)
  if family == "w4a8":
    return SVDQW4A8Linear(**common)
  if family in ("w6a6", "fp6"):
    return SVDQW6A6Linear(**common)
  linear_type = {"w1a4": SVDQW1A4Linear, "w2a4": SVDQW2A4Linear, "w3a4": SVDQW3A4Linear}[family]
  resolved_stages = stages if stages is not None else (3 if family in ("w1a4", "w2a4") else 2)
  return linear_type(stages=resolved_stages, inner_group=inner_group, **common)


@pytest.mark.parametrize(("family", "rank"), [
  ("int4", 0),
  ("int4", 32),
  ("nvfp4", 0),
  ("nvfp4", 32),
  ("fp8", 32),
  ("w4a8", 32),
  ("w6a6", 32),
  ("fp6", 32),
  ("w1a4", 32),
  ("w2a4", 32),
  ("w3a4", 32),
  ("w1a4", 512),
])
def test_meta_state_dict_matches_online_quantized_module(family: str, rank: int) -> None:
  """Meta instances built from explicit resolved arguments match the online runtime surface."""

  shape = (768, 768) if rank > 384 else BASE_SHAPE
  online = _online_module(family, rank=rank, shape=shape)
  # The CPU quantization path resolves its packed dtype from the device (`float16` on CPU), so
  # the meta instance is rebuilt with the dtype the online runtime actually materialized.
  online_dtype = online.state_dict()["smooth_factor"].dtype
  meta = _meta_module(family, rank=rank, torch_dtype=online_dtype, shape=shape)
  assert type(meta) is type(online) or isinstance(meta, type(online)) or isinstance(
    online, type(meta))
  assert _meta_state_spec(meta) == _meta_state_spec(online)


def test_meta_state_dict_covers_packed_stage_and_inner_group_variants() -> None:
  for family, stages, inner_group in (("w1a4", 3, 2), ("w1a4", 2, 4), ("w2a4", 3, 4),
                                      ("w3a4", 3, 4), ("w3a4", 2, 4)):
    online = _online_module(family, rank=32, stages=stages, inner_group=inner_group)
    meta = _meta_module(family,
                        rank=32,
                        stages=stages,
                        inner_group=inner_group,
                        torch_dtype=online.state_dict()["smooth_factor"].dtype)
    assert _meta_state_spec(meta) == _meta_state_spec(online)
    assert getattr(online, "stages") == stages
    assert getattr(online, "inner_group") == inner_group
    if stages == 3:
      assert "wmicroscales" in online.state_dict()
    else:
      assert "wmicroscales" not in online.state_dict()


def test_family_state_layout_invariants() -> None:
  """Rank-0 shapes, gain-scale dtypes and LoRA orientation stay family specific."""

  int4 = _online_module("int4", rank=32).state_dict()
  nvfp4 = _online_module("nvfp4", rank=32).state_dict()
  assert "wcscales" not in int4 and "wcscales" in nvfp4
  assert len(int4) == 7 and len(nvfp4) == 8
  assert int4["wscales"].dtype == int4["smooth_factor"].dtype
  assert nvfp4["wscales"].dtype == torch.float8_e4m3fn

  w4a4 = _online_module("nvfp4", rank=0).state_dict()
  w8a8 = _online_module("fp8", rank=0).state_dict()
  w4a8 = _online_module("w4a8", rank=0).state_dict()
  w6a6 = _online_module("w6a6", rank=0).state_dict()
  packed = _online_module("w2a4", rank=0).state_dict()
  assert tuple(w4a4["proj_down"].shape)[1] == 0
  assert tuple(w4a4["proj_up"].shape)[1] == 0
  for state in (w8a8, w4a8, w6a6):
    assert tuple(state["proj_down"].shape)[0] == 0
    assert tuple(state["proj_up"].shape)[1] == 0
  assert tuple(packed["proj_down"].shape)[1] == 0
  assert tuple(packed["proj_up"].shape)[1] == 0


def test_w3a4_three_stage_path_roundtrips_strict(tmp_path: Path) -> None:
  """`wNaN` forwards resolved packed stages, so w3a4 stages=3 survives a strict save/load."""

  torch.manual_seed(3)
  model = nn.Sequential(nn.Linear(384, 512, bias=True, dtype=torch.bfloat16).eval(), )
  fresh = copy.deepcopy(model)
  config = QuantizeConfig(quant_type="svdq_w3a4_r64_dq",
                          regional_quantize=False,
                          serialize_to=str(tmp_path / "w3a4_s3"),
                          svdq_kwargs={
                            "quantize_device": "cpu",
                            "packed_a4_stages": 3,
                          })
  quantized = cache_dit.quantize(model, config)
  layer = quantized[0]
  assert getattr(layer, "stages") == 3
  assert "wmicroscales" in layer.state_dict()
  loaded = cache_dit.load(fresh, str(tmp_path / "w3a4_s3"))
  loaded_layer = loaded[0]
  assert getattr(loaded_layer, "stages") == 3
  assert set(loaded_layer.state_dict()) == set(layer.state_dict())
  for key, value in layer.state_dict().items():
    assert torch.equal(value, loaded_layer.state_dict()[key]), key


def test_tp_overlap_rejects_packed_svdq_layers(monkeypatch: pytest.MonkeyPatch) -> None:
  """Mixed BF16 + SVDQ models fail closed instead of silently skipping the SVDQ layers."""

  import torch.distributed as dist

  from cache_dit.distributed.tensor_parallel import (ActivationLayout, ColumnParallelLinear,
                                                     LinearShardSpec, RowParallelLinear,
                                                     TPGroupRuntime)
  from cache_dit.distributed.tp_overlap import enable_tp_overlap
  from cache_dit.platforms import current_platform
  from cache_dit.quantization.svdquant.wNa4 import SVDQW4A4Linear

  if current_platform.device_type != "cuda":
    pytest.skip("tp_overlap requires the CUDA platform")

  monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
  monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
  runtime = TPGroupRuntime(type("FakeGroup", (), {"group_name": "tp"})())

  for local, wrapper in (
    (SVDQW4A4Linear(64, 64, rank=32, bias=False, torch_dtype=torch.bfloat16),
     lambda inner: RowParallelLinear(inner, runtime, LinearShardSpec(mode="rowwise"),
                                     ActivationLayout("shard_last", "replicate"))),
    (SVDQW4A4Linear(64, 64, rank=32, bias=False, torch_dtype=torch.bfloat16),
     lambda inner: ColumnParallelLinear(inner, runtime, LinearShardSpec(mode="colwise"),
                                        ActivationLayout("shard_seq", "shard_last"))),
  ):
    model = nn.Module()
    model.bf16 = RowParallelLinear(nn.Linear(64, 64, bias=False, dtype=torch.bfloat16), runtime,
                                   LinearShardSpec(mode="rowwise"),
                                   ActivationLayout("shard_last", "replicate"))
    model.svdq = wrapper(local)
    with pytest.raises(ValueError, match="tp_overlap does not support SVDQ layer 'svdq'"):
      enable_tp_overlap([model])


def test_offline_svdq_dq_tp_whitelist() -> None:
  """The converter whitelist covers exactly the verified canonical DQ families."""

  for family in CANONICAL_FAMILIES + ("w8a8", "fp6"):
    rank = SVDQ_FAMILY_RANKS[family][-1]
    dq_type = f"svdq_{family}_r{rank}_dq"
    assert is_offline_svdq_dq_tp_supported(dq_type), dq_type
    ptq_type = f"svdq_{family}_r{rank}"
    assert not is_offline_svdq_dq_tp_supported(ptq_type), ptq_type
  assert not is_offline_svdq_dq_tp_supported("nvfp4")
  assert not is_offline_svdq_dq_tp_supported("svdq_int4_r7_dq")


def _convert_argv(tmp_path: Path, quant_type: str, *extra: str) -> list[str]:
  return [
    "/org/model", "--quantize-config", quant_type, "--save-dir",
    str(tmp_path / "out"), "--parallel-config", "tp=2", *extra
  ]


def test_convert_cli_accepts_every_canonical_dq_family_with_tp(tmp_path: Path, capsys) -> None:
  from cache_dit.quantization.converter import _get_args

  for family in CANONICAL_FAMILIES:
    rank = SVDQ_FAMILY_RANKS[family][-1]
    args = _get_args(_convert_argv(tmp_path, f"svdq_{family}_r{rank}_dq"))
    assert args.tp_size == 2
  for alias in ("w8a8", "fp6"):
    rank = SVDQ_FAMILY_RANKS[alias][-1]
    args = _get_args(_convert_argv(tmp_path, f"svdq_{alias}_r{rank}_dq"))
    assert args.tp_size == 2
  # Non-`_dq` SVDQ parses (the `--quantize-config` table lists every SVDQ family so the dedicated
  # gates can explain their contract) and is rejected by the converter's offline gate instead.
  with pytest.raises(SystemExit) as excinfo:
    _get_args(_convert_argv(tmp_path, "svdq_fp8_r32"))
  assert excinfo.value.code == 2
  stderr = capsys.readouterr().err
  assert "Offline conversion supports SVDQ dynamic quantization" in stderr
  assert "Traceback" not in stderr


PADDED_RULE_FAMILIES = ("w4a4", "w4a8", "w6a6", "wNa4")
RULE_SAMPLE_PARAMS = ("qweight", "qweight_hi", "wscales", "wcscales", "proj_up", "proj_down",
                      "smooth_factor", "smooth_factor_orig", "wmicroscales", "wsf", "bias",
                      "unknown_tensor")


@pytest.mark.parametrize("family", PADDED_RULE_FAMILIES)
@pytest.mark.parametrize("mode", ["colwise", "rowwise"])
def test_svdq_checkpoint_rules_delegate_to_the_padded_family_table(family: str, mode: str) -> None:
  """The checkpoint rule helper stays a thin view over `_SVDQ_PADDED_FAMILY_RULES`."""

  from cache_dit.quantization.svdquant import dtensor as dtensor_mod
  from cache_dit.quantization.svdquant import ptq as ptq_mod

  for key in RULE_SAMPLE_PARAMS:
    assert ptq_mod._svdq_rule_for_mode(mode, key, family) == dtensor_mod._padded_shard_rule(
      family, mode, key), f"{family}/{mode}/{key}"


def test_svdq_checkpoint_rules_reject_unknown_family_and_mode() -> None:
  """Misrouted families and non-linear TP modes fail clearly instead of raising `KeyError`."""

  from cache_dit.quantization.svdquant import ptq as ptq_mod

  for mode in ("colwise", "rowwise"):
    with pytest.raises(NotImplementedError, match="no padded-family shard rules"):
      ptq_mod._svdq_rule_for_mode(mode, "qweight", family="fp8")
  for family in PADDED_RULE_FAMILIES:
    with pytest.raises(NotImplementedError, match="only handles colwise and rowwise"):
      ptq_mod._svdq_rule_for_mode("replicate", "qweight", family=family)


def test_svdq_shard_spec_family_selects_rules_and_survives_replication() -> None:
  """`SVDQShardSpec.family` picks the rule table, validates it and is kept by replication."""

  from torch.distributed.tensor import Shard

  from cache_dit.quantization.svdquant import dtensor as dtensor_mod

  default_spec = dtensor_mod.SVDQShardSpec(mesh=None, placement=Shard(0), tp_size=2, tp_rank=0)
  assert default_spec.family == "w4a4"
  for key in RULE_SAMPLE_PARAMS:
    assert default_spec.state_dict_rule(key) == dtensor_mod._padded_shard_rule(
      "w4a4", "colwise", key)

  bogus_spec = dtensor_mod.SVDQShardSpec(mesh=None,
                                         placement=Shard(0),
                                         tp_size=2,
                                         tp_rank=0,
                                         family="bogus")
  with pytest.raises(ValueError, match="bogus"):
    bogus_spec.state_dict_rule("qweight")

  w4a8_spec = dtensor_mod.SVDQShardSpec(mesh=None,
                                        placement=Shard(1),
                                        tp_size=2,
                                        tp_rank=1,
                                        family="w4a8")
  replicated = w4a8_spec.with_output_replicate(True)
  assert replicated.family == "w4a8"
  assert replicated.output_replicate is True
  for key in RULE_SAMPLE_PARAMS:
    assert w4a8_spec.state_dict_rule(key) == dtensor_mod._padded_shard_rule("w4a8", "rowwise", key)


def test_padded_gather_rejects_uneven_per_rank_local_shapes(
  monkeypatch: pytest.MonkeyPatch, ) -> None:
  """Uneven padded local shards cannot be assembled into one checkpoint tensor."""

  from cache_dit.quantization.svdquant import dtensor as dtensor_mod

  layer = nn.Linear(16, 64, bias=False, dtype=torch.bfloat16)
  monkeypatch.setattr(dtensor_mod.dist, "is_initialized", lambda: True)
  monkeypatch.setattr(
    dtensor_mod, "_all_gather_objects", lambda payload, group, tp_size: [{
      "weight": ((64, 16), "torch.bfloat16")
    }, {
      "weight": ((60, 16), "torch.bfloat16")
    }])
  with pytest.raises(NotImplementedError, match="identical per-rank local buffer shapes"):
    dtensor_mod.gather_padded_svdq_state_dict(layer,
                                              family="w4a4",
                                              mode="colwise",
                                              tp_size=2,
                                              tp_rank=0,
                                              group=None)


def _write_svdq_checkpoint(path: Path, *, quant_type: str, rank: int, layer_names: list[str],
                           tensors: dict[str, torch.Tensor], **payload_extra) -> Path:
  """Write one minimal but schema-valid SVDQ checkpoint for load-path tests."""

  from safetensors.torch import save_file

  payload = {
    "format": "cache_dit_svdq_ptq",
    "version": 2,
    "quant_type": quant_type,
    "rank": rank,
    "precision": _get_svdq_precision(quant_type),
    "quantized_layer_names": layer_names,
    "svdq_kwargs": {},
  }
  payload.update(payload_extra)
  save_file(tensors, str(path), metadata={"cache_dit_svdq_ptq": json.dumps(payload)})
  return path


class _SingleProjection(nn.Module):

  def __init__(self) -> None:
    super().__init__()
    self.proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)


def test_load_svdq_rejects_tp_degree_mismatch(tmp_path: Path) -> None:
  """A TP-assembled checkpoint must not silently load into a differently sharded target."""

  from cache_dit.quantization.svdquant.ptq import load_svdq

  checkpoint = _write_svdq_checkpoint(
    tmp_path / "tp2.safetensors",
    quant_type="svdq_fp8_r32_dq",
    rank=32,
    layer_names=["proj"],
    tensors={"proj.smooth_factor": torch.ones(64, dtype=torch.bfloat16)},
    tp_size=2)
  with pytest.raises(ValueError, match="tp_size=2"):
    load_svdq(_SingleProjection().eval(), str(checkpoint), device="cpu")


def test_load_svdq_local_shard_rejects_packed_blocks(tmp_path: Path) -> None:
  """Fused `packed_blocks` projections are rejected by the local-shard load path too."""

  from cache_dit.quantization.svdquant.ptq import load_svdq

  checkpoint = _write_svdq_checkpoint(
    tmp_path / "local_shard.safetensors",
    quant_type="svdq_fp8_r32_dq",
    rank=32,
    layer_names=["proj"],
    tensors={"proj.smooth_factor": torch.ones(64, dtype=torch.bfloat16)},
    tp_size=2,
    tp_layout="local_shard")
  tp_plan = {
    "tp_size": 2,
    "sequence_layout": "replicated",
    "attrs": [],
    "classes": {
      "proj": "Linear"
    },
    "layers": {
      "proj": {
        "mode": "col",
        "packed_blocks": [1, 1],
        "quant_block_size": 1,
        "full_in_features": 64,
        "full_out_features": 64,
        "input_layout": "replicate",
        "output_layout": "shard_last",
        "seq_dim": 1,
      }
    },
  }
  with pytest.raises(NotImplementedError, match="packed_blocks"):
    load_svdq(_SingleProjection().eval(),
              str(checkpoint),
              device="cpu",
              assign_local=True,
              tp_plan=tp_plan,
              tp_rank=0)


def test_weight_span_requires_precision_and_keeps_family_dtype_rule() -> None:
  """`compute_local_weight_span` takes a mandatory precision and keeps the shipped dtype rules."""

  from cache_dit.quantization.svdquant.quantizer import _compute_weight_span
  from cache_dit.quantization.svdquant.quantizer import compute_local_weight_span

  weight = torch.randn(8, 16, dtype=torch.bfloat16)
  math_dtype = torch.float16
  for precision in ("int4", "nvfp4"):
    span = compute_local_weight_span(weight, precision=precision, math_dtype=math_dtype)
    assert span.dtype == math_dtype
  for precision in ("fp8", "w8a8", "w4a8", "w6a6", "fp6", "w1a4", "w2a4", "w3a4"):
    span = compute_local_weight_span(weight, precision=precision, math_dtype=math_dtype)
    assert span.dtype == torch.float32
  # The internal wrapper requires explicit precision and applies the same family dtype rule.
  assert _compute_weight_span(weight, math_dtype, precision="int4").dtype == math_dtype
  assert _compute_weight_span(weight, math_dtype, precision="w6a6").dtype == torch.float32
  with pytest.raises(TypeError):
    compute_local_weight_span(weight, math_dtype=math_dtype)
  with pytest.raises(TypeError):
    _compute_weight_span(weight, math_dtype)
  with pytest.raises(ValueError, match="non-empty"):
    compute_local_weight_span(torch.empty(0, 16), precision="int4")
  with pytest.raises(ValueError, match="non-empty"):
    compute_local_weight_span(torch.empty(16, 0), precision="w4a8")
  with pytest.raises(ValueError, match="non-empty"):
    compute_local_weight_span(torch.empty(16), precision="int4")


def test_svdq_runtime_worker_root_helpers_replicated_and_keyed() -> None:
  """Root float weights are replicated across ambient RNG states and use the empty plan key."""
  import importlib.util
  import sys

  worker_path = Path(__file__).with_name("_svdq_runtime_tp_worker.py")
  spec = importlib.util.spec_from_file_location("_svdq_runtime_tp_worker_cpu_probe", worker_path)
  assert spec is not None and spec.loader is not None
  worker = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = worker
  spec.loader.exec_module(worker)

  layer = {"name": "proj", "in": 32, "out": 48, "bias": True, "shard": "col"}
  root_spec = {"root": True, "layers": [layer], "seed": 1234}
  with torch.random.fork_rng():
    torch.manual_seed(7)
    first = worker._build_float(root_spec, torch.device("cpu"), torch.bfloat16)
    torch.manual_seed(9999)
    second = worker._build_float(root_spec, torch.device("cpu"), torch.bfloat16)
    for key, value in first.state_dict().items():
      assert torch.equal(value, second.state_dict()[key])
    other_seed = worker._build_float({
      **root_spec, "seed": 4321
    }, torch.device("cpu"), torch.bfloat16)
    assert not torch.equal(first.weight, other_seed.weight)
    default_seed = worker._build_float({
      "root": True,
      "layers": [layer]
    }, torch.device("cpu"), torch.bfloat16)
    for key, value in first.state_dict().items():
      assert torch.equal(value, default_seed.state_dict()[key])
  assert worker._layer_plan_key(root_spec, layer) == ""
  assert worker._inner_linear(first, "") is first
  chain_spec = {"layers": [layer, {**layer, "name": "other"}]}
  assert worker._layer_plan_key(chain_spec, layer) == "proj"


# On CPU-only runners the compiled extension / torchao are unavailable, so QuantizeConfig's
# construction-time platform gate rejects config-only test fixtures. Treat those backends as
# supported on CPU only; real GPU runs always take the passthrough branch.
def _mock_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  import torch

  if torch.cuda.is_available():
    return
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))


@pytest.fixture(autouse=True)
def _mock_quant_backend_platform_support(monkeypatch: pytest.MonkeyPatch) -> None:
  _mock_platform_support(monkeypatch)
