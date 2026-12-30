"""Model-owned source binding tests for the formal 482B MAGI-2 checkpoint.

Covers: TP1 identity, TP8 byte-exact equivalence with ``shard_for_tp`` /
``shard_checkpoint_weight`` / expert head slicing, fixed modality-major segment order,
replicated FP32 whitelist (full sinks), and real 856-entry metadata coverage without loading
weights.
"""

import os
from pathlib import Path

import pytest
import torch

from cache_dit.models.pipelines.magi2.formal_binding import (
  apply_formal_binding,
  assert_no_generic_tp_plan,
  build_formal_source_binding,
  expected_formal_source_shapes,
)
from cache_dit.models.pipelines.magi2.formal_configuration import Magi2FormalConfig
from cache_dit.models.pipelines.magi2.formal_transformer import Magi2FormalTransformer
from cache_dit.models.pipelines.magi2.parallel import Magi2ParallelGroup, reset_magi2_groups
from tests.utils.test_magi2_formal_model import tiny_config, tiny_transformer

_DEFAULT_FORMAL_DIR = "/workspace/dev/vipshop/hf_models/MAGI-2"


def _source_snapshot(model: Magi2FormalTransformer):
  return {key: value.detach().clone() for key, value in model.state_dict().items()}


def test_tp1_binding_is_identity():
  """TP1 records are full copies and cover every state-dict key once."""

  reset_magi2_groups()
  model = tiny_transformer(seed=2)
  snapshot = _source_snapshot(model)
  records = build_formal_source_binding(model.config, 1, 0)
  assert len(records) == len(snapshot)
  assert {record.source_key for record in records} == set(snapshot)
  for record in records:
    assert record.transform == "copy"
    assert record.target_shape == tuple(snapshot[record.source_key].shape)
    assert record.target_dtype == str(snapshot[record.source_key].dtype)
    assert len(record.slices) == 1
    assert record.slices[0].row_range is None and record.slices[0].col_range is None
  bound = apply_formal_binding(records, snapshot)
  assert set(bound) == set(snapshot)
  for key, tensor in snapshot.items():
    assert torch.equal(bound[key], tensor), key


def test_binding_forwards_sp_size_to_geometry_validation():
  """SP>1 is rejected by the public binding builder before any source slicing."""

  config = tiny_config()
  build_formal_source_binding(config, 1, 0, sp_size=1)
  with pytest.raises(NotImplementedError, match="SP=1"):
    build_formal_source_binding(config, 1, 0, sp_size=2)


def test_tp8_binding_matches_sharded_model_byte_exact():
  """TP8 binding applied to full weights equals ``shard_for_tp`` state bytes for every rank."""

  reset_magi2_groups()
  config = tiny_config()
  model = tiny_transformer(seed=3)
  snapshot = _source_snapshot(model)
  for rank in (0, 1, 3, 7):
    reset_magi2_groups()
    sharded = Magi2FormalTransformer(config).eval().requires_grad_(False)
    sharded.load_state_dict(snapshot)
    group = Magi2ParallelGroup(None, 8, rank, replicated_sequence=True)
    sharded.shard_for_tp(group)
    records = build_formal_source_binding(config, 8, rank)
    bound = apply_formal_binding(records, snapshot)
    for record in records:
      if len(record.slices) == 1 and record.slices[0].col_range is not None:
        assert bound[record.target_key].is_contiguous(), record.target_key
    state = sharded.state_dict()
    assert set(bound) == set(state)
    for key, local in state.items():
      assert torch.equal(bound[key], local), f"rank {rank} {key}"
  reset_magi2_groups()


def test_binding_matches_shard_checkpoint_weight_and_expert_slicing():
  """Grouped linear shards and expert head rows agree byte-for-byte with direct slicing."""

  reset_magi2_groups()
  config = tiny_config()
  model = tiny_transformer(seed=4)
  snapshot = _source_snapshot(model)
  rank = 5
  sharded = Magi2FormalTransformer(config).eval().requires_grad_(False)
  sharded.load_state_dict(snapshot)
  group = Magi2ParallelGroup(None, 8, rank, replicated_sequence=True)
  sharded.shard_for_tp(group)
  records = build_formal_source_binding(config, 8, rank)
  bound = apply_formal_binding(records, snapshot)
  modules = dict(sharded.named_modules())
  grouped_names = (
    "block.layers.0.attention.linear_g.weight",
    "block.layers.0.attention.linear_qkv.weight",
    "block.layers.0.attention.linear_proj.weight",
    "block.layers.0.mlp.gate_up_proj.weight",
    "block.layers.0.mlp.down_proj.weight",
    "block.layers.1.mlp.split_linear.weight",
    "block.layers.1.mlp.merge_linear.weight",
    "block.layers.1.mlp.shared_gate_up_proj.weight",
    "block.layers.1.mlp.shared_down_proj.weight",
    "block.layers.1.mlp.modality_gate_up_proj.weight",
    "block.layers.1.mlp.modality_down_proj.weight",
  )
  for name in grouped_names:
    module = modules[name.rsplit(".", 1)[0]]
    direct = module.shard_checkpoint_weight(snapshot[name])
    assert torch.equal(direct, bound[name]), name
    assert torch.equal(direct, sharded.state_dict()[name]), name

  moe = sharded.layers[1].mlp.moe_mlp
  start = moe.head_start * moe.num_experts
  stop = start + moe.local_heads * moe.num_experts
  for suffix in ("W_gate_up", "W_down", "router.weight", "router.expert_bias"):
    key = f"block.layers.1.mlp.moe_mlp.{suffix}"
    expected = snapshot[key][start:stop]
    assert torch.equal(bound[key], expected), key
    assert torch.equal(bound[key], sharded.state_dict()[key]), key
  reset_magi2_groups()


def test_binding_concat_order_is_modality_major_then_segment_order():
  """Column grouped records list modality blocks ascending then q/k/v or gate/up segments."""

  config = tiny_config()
  records = {record.source_key: record for record in build_formal_source_binding(config, 8, 2)}
  rank = 2
  qkv = records["block.layers.0.attention.linear_qkv.weight"]
  q_size = config.num_heads_q * config.head_dim
  kv_size = config.num_heads_kv * config.head_dim
  expected = []
  for modality in range(3):
    base = modality * (q_size + 2 * kv_size)
    for offset, size in ((0, q_size), (q_size, kv_size), (q_size + kv_size, kv_size)):
      local = size // 8
      expected.append((base + offset + rank * local, base + offset + rank * local + local))
  assert [item.row_range for item in qkv.slices] == expected
  assert qkv.transform == "grouped_qkv_column"

  gate_up = records["block.layers.0.mlp.gate_up_proj.weight"]
  intermediate = config.intermediate_size
  expected = []
  for modality in range(3):
    base = modality * 2 * intermediate
    for offset in (0, intermediate):
      local = intermediate // 8
      expected.append((base + offset + rank * local, base + offset + rank * local + local))
  assert [item.row_range for item in gate_up.slices] == expected
  assert gate_up.transform == "grouped_column"

  linear_g = records["block.layers.0.attention.linear_g.weight"]
  local_heads = config.num_heads_q // 8
  assert [item.row_range for item in linear_g.slices
          ] == [(modality * config.num_heads_q + rank * local_heads,
                 modality * config.num_heads_q + (rank + 1) * local_heads) for modality in range(3)]
  assert linear_g.target_dtype == "torch.float32"


def test_binding_keeps_fp32_whitelist_and_full_sinks():
  """FP32 whitelist tensors replicate full and are never cast; sinks stay full [num_heads_q]."""

  config = Magi2FormalConfig()
  records = {record.source_key: record for record in build_formal_source_binding(config, 8, 6)}
  full_width = config.virtual_width
  replicated = {
    "pre_adapter.video_embedder.weight": ((full_width, config.video_in_channels), "torch.float32"),
    "pre_adapter.text_embedder.bias": ((full_width, ), "torch.float32"),
    "post_adapter.final_linear_audio.weight":
    ((config.audio_in_channels, full_width), "torch.float32"),
    "block.layers.0.attention.sinks": ((config.num_heads_q, ), "torch.float32"),
    "block.layers.2.attention.q_norm.weight": ((config.head_dim, ), "torch.float32"),
    "block.layers.0.attention.pre_norm.weight": ((3 * config.hidden_size, ), "torch.float32"),
    "block.layers.2.mlp.pre_norm.weight": ((3 * config.hidden_size, ), "torch.float32"),
    "block.layers.0.mhc_attn.proj.weight":
    ((3 * (2 * config.num_streams + config.num_streams ** 2),
      config.num_streams * config.hidden_size), "torch.float32"),
    "block.layers.0.mhc_mlp.bias":
    ((2 * config.num_streams + config.num_streams ** 2, ), "torch.float32"),
  }
  for key, (shape, dtype) in replicated.items():
    record = records[key]
    assert record.target_shape == shape, key
    assert record.target_dtype == dtype, key
    assert record.transform == "copy", key
    assert len(record.slices) == 1, key
    assert record.slices[0].row_range is None and record.slices[0].col_range is None, key
  expert = records["block.layers.2.mlp.moe_mlp.router.expert_bias"]
  local_heads = config.moe.num_heads // 8
  head_start = 6 * local_heads
  start = head_start * config.moe.num_experts
  stop = (head_start + local_heads) * config.moe.num_experts
  assert expert.slices[0].row_range == (start, stop)
  assert expert.target_dtype == "torch.float32"
  assert expert.target_shape == (stop - start, )


def test_apply_binding_rejects_missing_and_dtype_cast():
  """The binding applies strictly: missing source keys and FP32->BF16 casts are rejected."""

  config = tiny_config()
  model = tiny_transformer(seed=6)
  snapshot = _source_snapshot(model)
  records = build_formal_source_binding(config, 1, 0)
  missing = dict(snapshot)
  missing.pop(records[0].source_key)
  with pytest.raises(KeyError, match="missing"):
    apply_formal_binding(records, missing)
  cast = dict(snapshot)
  sinks = "block.layers.0.attention.sinks"
  cast[sinks] = cast[sinks].bfloat16()
  with pytest.raises(ValueError, match="FP32 whitelist"):
    apply_formal_binding(records, cast)
  extra = dict(snapshot)
  extra["block.layers.0.moe_mlp.unexpected"] = torch.zeros(1)
  with pytest.raises(ValueError, match="not covered"):
    apply_formal_binding(records, extra)


def test_assert_no_generic_tp_plan_rejects_tampered_manifest():
  """Formal components must never carry a generic DTensor tp_plan block."""

  assert_no_generic_tp_plan({"magi2_packed": {"layers": {}}, "version": 1})
  with pytest.raises(ValueError, match="tp_plan"):
    assert_no_generic_tp_plan({"tp_plan": {"tp_size": 8, "layers": {}}})
  with pytest.raises(ValueError, match="tp_plan"):
    assert_no_generic_tp_plan({"magi2_packed": {"layers": {"a": {"tp_plan": {"x": 1}}}}})


def test_real_formal_config_metadata_coverage_856():
  """The pure-CPU formal binding must cover all 856 released checkpoint entries."""

  root = Path(os.environ.get("CACHE_DIT_MAGI2_FORMAL_DIR", _DEFAULT_FORMAL_DIR))
  if not root.is_dir():
    pytest.skip(f"MAGI-2 formal weights directory not found: {root}")

  from safetensors import safe_open
  import json

  config = Magi2FormalConfig()
  expected = expected_formal_source_shapes(config)
  counts = {"common": 0, "dense": 0, "moe": 0, "adapter": 0}
  for key in expected:
    if key.startswith(("pre_adapter.", "post_adapter.")):
      counts["adapter"] += 1
    elif any(token in key for token in (".mlp.moe_mlp.", ".mlp.split_linear.", ".mlp.merge_linear.",
                                        ".mlp.shared_", ".mlp.modality_")):
      counts["moe"] += 1
    elif ".mlp.gate_up_proj." in key or ".mlp.down_proj." in key:
      counts["dense"] += 1
    else:
      counts["common"] += 1
  assert counts == {"common": 480, "dense": 8, "moe": 360, "adapter": 8}
  assert sum(counts.values()) == len(expected) == 856

  index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
  records = build_formal_source_binding(config, 8, 0)
  assert len(records) == 856
  assert {record.source_key for record in records} == set(index)

  by_file = {}
  for key, shard in index.items():
    by_file.setdefault(shard, []).append(key)
  checked = 0
  for shard, keys in by_file.items():
    with safe_open(root / shard, framework="pt") as handle:
      for key in keys:
        sl = handle.get_slice(key)
        shape, dtype = tuple(sl.get_shape()), str(sl.get_dtype())
        expected_shape, expected_dtype = expected[key]
        assert shape == expected_shape, f"{key}: {shape} != {expected_shape}"
        torch_dtype = str(getattr(torch, {"F32": "float32", "BF16": "bfloat16"}[dtype]))
        assert torch_dtype == str(expected_dtype), f"{key}: {torch_dtype} != {expected_dtype}"
        checked += 1
  assert checked == 856
