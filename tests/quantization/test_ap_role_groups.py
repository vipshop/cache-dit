"""Role-group ordering, attn-out role and SwiGLU ``w1/w2/w3`` grouping contracts."""

import copy
import json

import pytest
import torch
from torch import nn

from cache_dit.quantization import QuantizeConfig, quantize
from cache_dit.quantization.auto_precision import (
  RoleGroup,
  _block_index,
  build_role_groups,
  fixed_role_key,
  select_groups,
)
from cache_dit.quantization.auto_precision_plan import (
  dump_auto_precision_plan,
  load_auto_precision_plan,
)
from cache_dit.quantization.auto_precision_replay import replay_auto_precision
from cache_dit.quantization.backend import QuantizeBackend
from cache_dit.quantization.fp4.linear import NVFP4Linear
from cache_dit.quantization.fp8 import linear as fp8_linear
from cache_dit.quantization.precision_plan import LayerMeta, collect_auto_meta

_CONTAINERS = (
  "transformer_blocks",
  "single_transformer_blocks",
  "double_blocks",
  "blocks",
  "layers",
  "single_stream_blocks",
  "double_stream_blocks",
  "joint_transformer_blocks",
  "vace_blocks",
  "refiner_blocks",
  "visual_transformer_blocks",
)


class _FakeQuantLinear(nn.Module):
  """CPU stand-in returned by the patched native ``from_linear`` hooks."""

  def __init__(self, linear: nn.Linear, tag: str) -> None:
    super().__init__()
    self.in_features = linear.in_features
    self.out_features = linear.out_features
    self.tag = tag
    self.weight = nn.Parameter(linear.weight.detach().clone() * 0.97, requires_grad=False)
    self.bias = (None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(),
                                                               requires_grad=False))

  def forward(self, hidden_states: torch.Tensor, activation=None) -> torch.Tensor:
    del activation
    return torch.nn.functional.linear(hidden_states, self.weight, self.bias)


def _install_cpu_native(monkeypatch: pytest.MonkeyPatch) -> None:
  import cache_dit.quantization.precision_plan as precision_plan

  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

  @classmethod
  def _fp4(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del cls, quantize_device, weight_scale_search
    return _FakeQuantLinear(linear, "fp4")

  @classmethod
  def _fp8(cls, linear, mode, *, quantize_device=None):
    del cls, quantize_device
    return _FakeQuantLinear(linear, "fp8:" + mode)

  monkeypatch.setattr(NVFP4Linear, "from_linear", _fp4)
  monkeypatch.setattr(fp8_linear.QW8A8Linear, "from_linear", _fp8)


def _fixed_config(budget: float = 0.2) -> QuantizeConfig:
  return QuantizeConfig(backend="cache_dit",
                        quant_type="nvfp4",
                        regional_quantize=False,
                        auto_precision={
                          "policy": "fixed_role",
                          "high_quant_type": "float8_per_row",
                          "budget_ratio": budget,
                        })


def _layer_meta(model: nn.Module, name: str) -> LayerMeta:
  module = model.get_submodule(name)
  inner = getattr(module, "linear", module)
  params = inner.in_features * inner.out_features
  if inner.bias is not None:
    params += inner.bias.numel()
  parent, _, leaf = name.rpartition(".")
  return LayerMeta(full_name=name,
                   candidate_names=(name, ),
                   num_params=params,
                   leaf_name=leaf,
                   parent_path=parent)


def _manual_groups(model: nn.Module):
  records = {
    name: _layer_meta(model, name)
    for name, module in model.named_modules() if isinstance(module, nn.Linear)
  }
  return build_role_groups(model, records, set(records))


def _auto_groups(model: nn.Module):
  from cache_dit.quantization.precision_plan import collect_auto_meta

  metas = collect_auto_meta(model, _fixed_config(), "nvfp4", "float8_per_row")
  eligible = {name for name, meta in metas.items() if meta.low_reason is None}
  return build_role_groups(model, metas, eligible)


def _assert_late_block_selection(selected_indices: set[int]) -> None:
  assert selected_indices
  assert max(selected_indices) == 3
  assert 0 not in selected_indices
  lowest = min(selected_indices)
  assert lowest >= 1
  assert all(index in selected_indices for index in range(lowest, 4))


def _assert_group_partition(model: nn.Module, groups: list[RoleGroup]) -> None:
  linear_names = {name for name, module in model.named_modules() if isinstance(module, nn.Linear)}
  seen: list[str] = []
  for group in groups:
    assert group.layer_names
    assert group.num_params == sum(
      _layer_meta(model, name).num_params for name in group.layer_names)
    seen.extend(group.layer_names)
  assert len(seen) == len(set(seen)), "groups overlap"
  assert set(seen) == linear_names, sorted(linear_names ^ set(seen))


class _Attn(nn.Module):

  def __init__(self, dim: int = 8, *, module_list_out: bool = True) -> None:
    super().__init__()
    self.to_q = nn.Linear(dim, dim, bias=True)
    self.to_k = nn.Linear(dim, dim, bias=True)
    self.to_v = nn.Linear(dim, dim, bias=True)
    if module_list_out:
      self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=True), nn.Dropout(0.0)])
    else:
      self.to_out = nn.Linear(dim, dim, bias=True)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    out = self.to_q(hidden) + self.to_k(hidden) + self.to_v(hidden)
    if isinstance(self.to_out, nn.ModuleList):
      return self.to_out[1](self.to_out[0](out))
    return self.to_out(out)


class _HiDreamSwiGLU(nn.Module):
  """Same direct-child names and geometry as diffusers HiDreamImageFeedForwardSwiGLU."""

  def __init__(self, dim: int = 8, hidden: int = 16) -> None:
    super().__init__()
    self.w1 = nn.Linear(dim, hidden, bias=False)
    self.w2 = nn.Linear(hidden, dim, bias=False)
    self.w3 = nn.Linear(dim, hidden, bias=False)
    self.act = nn.SiLU()

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.w2(self.act(self.w1(hidden)) * self.w3(hidden))


class _MoeSwiGLU(nn.Module):
  """HiDream-style ``ff_i`` holder with shared and routed SwiGLU experts."""

  def __init__(self, dim: int = 8, hidden: int = 16) -> None:
    super().__init__()
    self.shared_experts = _HiDreamSwiGLU(dim, hidden // 2)
    self.experts = nn.ModuleList([_HiDreamSwiGLU(dim, hidden)])

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    out = self.shared_experts(hidden)
    for expert in self.experts:
      out = out + expert(hidden)
    return out


class _Block(nn.Module):

  def __init__(self, dim: int = 8, hidden: int = 16, *, module_list_out: bool = True) -> None:
    super().__init__()
    self.attn = _Attn(dim, module_list_out=module_list_out)
    self.ff_i = _MoeSwiGLU(dim, hidden)
    self.ff_t = _HiDreamSwiGLU(dim, hidden * 2)
    self.norm = nn.Linear(dim, dim, bias=True)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    return self.norm(hidden + self.attn(hidden) + self.ff_i(hidden) + self.ff_t(hidden))


class _ContainerModel(nn.Module):

  def __init__(self,
               container: str,
               *,
               n: int = 4,
               dim: int = 8,
               hidden: int = 16,
               module_list_out: bool = True) -> None:
    super().__init__()
    self.container = container
    setattr(self, container,
            nn.ModuleList([_Block(dim, hidden, module_list_out=module_list_out) for _ in range(n)]))
    self.proj_out = nn.Linear(dim, dim, bias=False)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    for block in getattr(self, self.container):
      hidden = block(hidden)
    return self.proj_out(hidden)


@pytest.mark.parametrize("container", _CONTAINERS)
@pytest.mark.parametrize("index", [0, 2, 10, 12])
def test_block_index_parses_known_and_prefixed_block_containers(container: str, index: int) -> None:
  group = RoleGroup(name=f"{container}.{index}.attn:qkv",
                    role="qkv",
                    layer_names=(f"{container}.{index}.attn.to_q", ),
                    num_params=1)
  assert _block_index(group) == index
  assert fixed_role_key(group) == (-index, 2, f"{container}.{index}.attn:qkv")


@pytest.mark.parametrize("name", [
  "blocks_num.3.attn.to_q",
  "my_blocks_extra.2.attn.to_q",
  "layers2.5.attn.to_q",
  "block.3.attn.to_q",
  "block_layers_extra.1.attn.to_q",
  "attn.to_q",
  "embedder.0.linear",
  "single_stream_blocks.attn.to_q",
])
def test_block_index_rejects_non_container_segments(name: str) -> None:
  group = RoleGroup(name="g", role="other", layer_names=(name, ), num_params=1)
  assert _block_index(group) == -1


def test_block_index_takes_the_highest_index_across_group_members() -> None:
  group = RoleGroup(name="g",
                    role="mlp",
                    layer_names=("single_stream_blocks.2.ff.w1", "single_stream_blocks.7.ff.w2",
                                 "single_stream_blocks.3.ff.w3"),
                    num_params=3)
  assert _block_index(group) == 7


def test_fixed_role_key_orders_late_blocks_before_early_blocks() -> None:
  early = RoleGroup(name="single_stream_blocks.0.attn:qkv",
                    role="qkv",
                    layer_names=("single_stream_blocks.0.attn.to_q", ),
                    num_params=1)
  late = RoleGroup(name="single_stream_blocks.9.attn:qkv",
                   role="qkv",
                   layer_names=("single_stream_blocks.9.attn.to_q", ),
                   num_params=1)
  assert fixed_role_key(late) < fixed_role_key(early)
  assert sorted([early, late], key=fixed_role_key)[0] is late


@pytest.mark.parametrize("container", _CONTAINERS)
def test_fixed_role_selects_late_blocks_for_all_block_containers(container: str) -> None:
  torch.manual_seed(0)
  model = _ContainerModel(container, n=4).to(torch.bfloat16).eval()
  groups = _manual_groups(model)
  selected, _, _ = select_groups(groups, 0.2, policy="fixed_role")
  selected_indices = {_block_index(group) for group in selected}
  assert all(index >= 0 for index in selected_indices), selected_indices
  _assert_late_block_selection(selected_indices)


@pytest.mark.parametrize("container", _CONTAINERS)
def test_generic_block_containers_group_w123_atomically(container: str) -> None:
  torch.manual_seed(0)
  model = _ContainerModel(container, n=3).to(torch.bfloat16).eval()
  groups = _manual_groups(model)
  _assert_group_partition(model, groups)
  mlp_groups = {
    group.layer_names[0].rsplit(".", 1)[0]: group
    for group in groups if group.layer_names[0].endswith(".w1")
  }
  assert len(mlp_groups) == 9, sorted(mlp_groups)
  for prefix, group in mlp_groups.items():
    assert group.role == "mlp"
    assert group.layer_names == tuple(sorted(f"{prefix}.{attr}" for attr in ("w1", "w2", "w3")))
    assert group.name == f"{prefix}:mlp"
  assert all(
    len(group.layer_names) == 1 or group.layer_names[0].endswith(".w1") or group.role == "qkv"
    for group in groups)


def test_attn_out_modulelist_and_linear_roles() -> None:

  class _Roles(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.attn = nn.Module()
      self.attn.to_out = nn.ModuleList([nn.Linear(8, 8), nn.Dropout(0.0)])
      self.attn2 = nn.Module()
      self.attn2.to_out = nn.Linear(8, 8)
      self.attn3 = nn.Module()
      self.attn3.to_out = nn.ModuleList([nn.Linear(8, 8)])
      self.attn4 = nn.Module()
      self.attn4.to_add_out = nn.ModuleList([nn.Linear(8, 8)])
      self.other = nn.Linear(8, 8)
      self.proj_out = nn.Linear(8, 8)
      self.norm1 = nn.Linear(8, 8)

  model = _Roles().to(torch.bfloat16).eval()
  groups = _manual_groups(model)
  _assert_group_partition(model, groups)
  by_layer = {group.layer_names[0]: group for group in groups}
  expected = {
    "attn.to_out.0": "attn_out",
    "attn2.to_out": "attn_out",
    "attn3.to_out.0": "attn_out",
    "attn4.to_add_out.0": "attn_out",
    "other": "other",
    "proj_out": "proj_out",
    "norm1": "norm",
  }
  for layer, role in expected.items():
    assert by_layer[layer].role == role, layer
    assert by_layer[layer].name == layer
  assert fixed_role_key(by_layer["attn.to_out.0"])[1] == 0
  assert fixed_role_key(by_layer["attn4.to_add_out.0"])[1] == 0


def test_w123_geometry_mismatch_is_not_grouped() -> None:

  class _OddMLP(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.w1 = nn.Linear(8, 16, bias=False)
      self.w2 = nn.Linear(12, 8, bias=False)
      self.w3 = nn.Linear(8, 16, bias=False)

  model = _OddMLP().to(torch.bfloat16).eval()
  groups = _manual_groups(model)
  _assert_group_partition(model, groups)
  assert all(group.role == "other" for group in groups)
  assert all(len(group.layer_names) == 1 for group in groups)


def test_w123_partial_mlp_is_not_grouped_as_trio() -> None:

  class _PartialMLP(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.w1 = nn.Linear(8, 16, bias=False)
      self.w3 = nn.Linear(8, 16, bias=False)

  model = _PartialMLP().to(torch.bfloat16).eval()
  groups = _manual_groups(model)
  _assert_group_partition(model, groups)
  assert all(len(group.layer_names) == 1 for group in groups)


def test_w123_group_name_and_role_match_existing_mlp_groups() -> None:

  class _Parent(nn.Module):

    def __init__(self) -> None:
      super().__init__()
      self.ff_t = _HiDreamSwiGLU(8, 16)

  model = _Parent().to(torch.bfloat16).eval()
  groups = _manual_groups(model)
  assert len(groups) == 1
  group = groups[0]
  assert group.name == "ff_t:mlp"
  assert group.role == "mlp"
  assert group.layer_names == ("ff_t.w1", "ff_t.w2", "ff_t.w3")


@pytest.mark.parametrize("container", [
  "transformer_blocks",
  "single_transformer_blocks",
  "double_blocks",
  "blocks",
])
@pytest.mark.parametrize("n,index", [(1, 0), (2, 1), (3, 2)])
def test_legacy_block_containers_keep_existing_block_indices(container: str, n: int,
                                                             index: int) -> None:
  torch.manual_seed(0)
  model = _ContainerModel(container, n=n, module_list_out=False).to(torch.bfloat16).eval()
  groups = _manual_groups(model)
  late_name = f"{container}.{n - 1}"
  late_group = next(group for group in groups if group.layer_names[0].startswith(f"{late_name}."))
  assert _block_index(late_group) == index
  assert _block_index(next(group for group in groups
                           if group.name == f"{late_name}.attn:qkv")) == index


def test_quantize_fixed_role_late_block_plan_replays_bit_exactly(monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path) -> None:
  """A fixed_role plan on a generic block container selects late blocks and replays exactly."""

  _install_cpu_native(monkeypatch)
  torch.manual_seed(0)
  model = _ContainerModel("single_stream_blocks", n=4, dim=8, hidden=16).to(torch.bfloat16).eval()
  origin_state = copy.deepcopy(model.state_dict())
  inputs = torch.randn(3, 8, dtype=torch.bfloat16)
  quantize(model, _fixed_config(budget=0.2))
  plan = json.loads(json.dumps(model._auto_precision_plan))
  report = model._auto_precision_result
  assert plan["high_layers"]
  high = set(plan["high_layers"])
  high_blocks = {int(name.split(".")[1]) for name in high}
  _assert_late_block_selection(high_blocks)
  for group in report["groups"]:
    members = set(group["layer_names"])
    assert group["selected"] == (members <= high)
  for index in range(4):
    prefix = f"single_stream_blocks.{index}.ff_i.shared_experts"
    parts = {f"{prefix}.{attr}" in high for attr in ("w1", "w2", "w3")}
    assert len(parts) == 1, (prefix, parts)
    prefix = f"single_stream_blocks.{index}.ff_t"
    parts = {f"{prefix}.{attr}" in high for attr in ("w1", "w2", "w3")}
    assert len(parts) == 1, (prefix, parts)
  to_out_roles = {
    group["role"]
    for group in report["groups"] if any(
      name.endswith(".attn.to_out.0") for name in group["layer_names"])
  }
  assert to_out_roles == {"attn_out"}
  with torch.no_grad():
    expected = model(inputs).clone()

  path = tmp_path / "fixed-role-late-blocks.json"
  dump_auto_precision_plan(path, plan)
  loaded = load_auto_precision_plan(path)
  assert loaded == plan
  torch.manual_seed(0)
  replay = _ContainerModel("single_stream_blocks", n=4, dim=8, hidden=16).to(torch.bfloat16).eval()
  replay.load_state_dict(origin_state)
  replay_config = QuantizeConfig(backend="cache_dit",
                                 quant_type="nvfp4",
                                 regional_quantize=False,
                                 auto_precision={
                                   "policy": "replay",
                                   "plan_path": str(path),
                                 })
  replayed = replay_auto_precision(replay, replay_config)
  assert replayed._auto_precision_plan == plan
  assert set(replayed._auto_precision_result["high_layers"]) == high
  with torch.no_grad():
    assert torch.equal(replayed(inputs), expected)


def test_fixed_role_plan_late_block_selection_without_quantization() -> None:
  torch.manual_seed(0)
  model = _ContainerModel("single_stream_blocks", n=4).to(torch.bfloat16).eval()
  groups = _manual_groups(model)
  selected, budget_params, selected_params = select_groups(groups, 0.2, policy="fixed_role")
  selected_indices = {_block_index(group) for group in selected}
  _assert_late_block_selection(selected_indices)
  assert budget_params > 0 and 0 < selected_params <= budget_params


def test_real_hidream_diffusers_model_groups_w123_atomically(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from diffusers.models.transformers.transformer_hidream_image import (
    HiDreamImageTransformer2DModel, )

  _install_cpu_native(monkeypatch)
  torch.manual_seed(0)
  model = HiDreamImageTransformer2DModel(patch_size=1,
                                         in_channels=4,
                                         out_channels=4,
                                         num_layers=2,
                                         num_single_layers=2,
                                         attention_head_dim=8,
                                         num_attention_heads=2,
                                         caption_channels=(8, 8),
                                         text_emb_dim=8,
                                         num_routed_experts=2,
                                         num_activated_experts=1,
                                         axes_dims_rope=(4, 4),
                                         max_resolution=(4, 4),
                                         llama_layers=[0] * 3)
  model = model.to(torch.bfloat16).eval()
  metas = collect_auto_meta(model, _fixed_config(), "nvfp4", "float8_per_row")
  eligible = {name for name, meta in metas.items() if meta.low_reason is None}
  groups = build_role_groups(model, metas, eligible)
  seen: set[str] = set()
  for group in groups:
    assert not (seen & set(group.layer_names))
    seen.update(group.layer_names)
  assert seen == eligible
  w123_prefixes = sorted(
    {name.rsplit(".", 1)[0]
     for name in eligible if name.rsplit(".", 1)[-1] in ("w1", "w2", "w3")})
  assert len(w123_prefixes) == 14, w123_prefixes
  grouped_mlp = {
    group.layer_names[0].rsplit(".", 1)[0]: group
    for group in groups if group.layer_names[0].endswith(".w1")
  }
  assert sorted(grouped_mlp) == w123_prefixes
  for prefix, group in grouped_mlp.items():
    assert group.role == "mlp"
    assert group.layer_names == tuple(sorted(f"{prefix}.{attr}" for attr in ("w1", "w2", "w3")))
  late_group = next(group for group in groups
                    if group.layer_names[0].startswith("single_stream_blocks.1."))
  early_group = next(group for group in groups
                     if group.layer_names[0].startswith("single_stream_blocks.0."))
  assert _block_index(late_group) == 1 and _block_index(early_group) == 0
  assert fixed_role_key(late_group) < fixed_role_key(early_group)
  selected, _, _ = select_groups(groups, 0.25, policy="fixed_role")
  high = {name for group in selected for name in group.layer_names}
  for prefix in w123_prefixes:
    parts = {f"{prefix}.{attr}" in high for attr in ("w1", "w2", "w3")}
    assert len(parts) == 1, (prefix, parts)


def test_real_flux_models_group_signatures_and_to_out_roles(
    monkeypatch: pytest.MonkeyPatch) -> None:
  from diffusers import Flux2Transformer2DModel, FluxTransformer2DModel

  _install_cpu_native(monkeypatch)
  torch.manual_seed(0)
  flux1 = FluxTransformer2DModel(patch_size=1,
                                 in_channels=4,
                                 out_channels=4,
                                 num_layers=2,
                                 num_single_layers=2,
                                 attention_head_dim=8,
                                 num_attention_heads=2,
                                 joint_attention_dim=8,
                                 pooled_projection_dim=8,
                                 guidance_embeds=True,
                                 axes_dims_rope=(2, 2, 4)).to(torch.bfloat16).eval()
  groups = _auto_groups(flux1)
  by_layer = {name: group for group in groups for name in group.layer_names}
  by_name = {group.name: group for group in groups}
  assert len(groups) == 22
  for index in range(2):
    assert by_layer[f"transformer_blocks.{index}.attn.to_out.0"].role == "attn_out"
    assert by_layer[f"transformer_blocks.{index}.attn.to_add_out"].role == "attn_out"
    assert by_name[f"transformer_blocks.{index}.attn:qkv"].role == "qkv"
    assert by_name[f"transformer_blocks.{index}.attn:qkv"].layer_names == tuple(
      sorted([
        f"transformer_blocks.{index}.attn.add_k_proj",
        f"transformer_blocks.{index}.attn.add_q_proj",
        f"transformer_blocks.{index}.attn.add_v_proj",
        f"transformer_blocks.{index}.attn.to_k",
        f"transformer_blocks.{index}.attn.to_q",
        f"transformer_blocks.{index}.attn.to_v",
      ]))
    assert by_name[f"transformer_blocks.{index}.ff:mlp"].layer_names == tuple(
      sorted([
        f"transformer_blocks.{index}.ff.net.0.proj",
        f"transformer_blocks.{index}.ff.net.2",
      ]))
    assert by_name[f"single_transformer_blocks.{index}:mlp"].layer_names == tuple(
      sorted([
        f"single_transformer_blocks.{index}.proj_mlp",
        f"single_transformer_blocks.{index}.proj_out",
      ]))
  assert by_layer["proj_out"].role == "proj_out"

  torch.manual_seed(0)
  flux2 = Flux2Transformer2DModel(patch_size=1,
                                  in_channels=4,
                                  out_channels=4,
                                  num_layers=1,
                                  num_single_layers=1,
                                  attention_head_dim=8,
                                  num_attention_heads=2,
                                  joint_attention_dim=8,
                                  timestep_guidance_channels=8,
                                  mlp_ratio=2.0,
                                  axes_dims_rope=(2, 2, 2, 2),
                                  guidance_embeds=True).to(torch.bfloat16).eval()
  groups2 = _auto_groups(flux2)
  by_layer2 = {name: group for group in groups2 for name in group.layer_names}
  by_name2 = {group.name: group for group in groups2}
  assert by_layer2["transformer_blocks.0.attn.to_out.0"].role == "attn_out"
  assert by_layer2["single_transformer_blocks.0.attn.to_out"].role == "mlp"
  assert by_name2["single_transformer_blocks.0.attn:mlp"].layer_names == tuple(
    sorted([
      "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
      "single_transformer_blocks.0.attn.to_out",
    ]))
