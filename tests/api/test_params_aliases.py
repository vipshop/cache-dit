"""Coverage for the `--xxx-config` aliases and the bare first-entry type shorthand."""

import pytest
import torch

from cache_dit.cli.entrypoint import get_args
from cache_dit.cli.utils import maybe_postprocess_args
from cache_dit.distributed.cfg_adapters import CFGAdapter, get_cfg_adapter

parser = get_args(parse=False)

_EMBEDS = torch.zeros(2, 4, 8)
_POOLED = torch.zeros(2, 3)


def _resolve(argv):
  return maybe_postprocess_args(parser.parse_args(argv))


@pytest.mark.parametrize("params_flag, config_flag, value, attribute, expected", [
  ("--cache-params", "--cache-config", "DBCache,rdt=0.2", "residual_diff_threshold", 0.2),
  ("--parallel-params", "--parallel-config", "ulysses=2", "parallel_type", "ulysses"),
  ("--attn-params", "--attn-config", "native", "attn", "native"),
  ("--quantize-params", "--quantize-config", "float8_per_row", "quantize_type", "float8_per_row"),
  ("--svdq-params", "--svdq-config", "smooth_strategy=few_shot", "svdq_params", {
    "smooth_strategy": "few_shot"
  }),
  ("--quant-communicate-params", "--quant-communicate-config", "bits=8", "quant_communicate_params",
   {
     "bits": "8"
   }),
  ("--quant-communicate-params", "--quant-comm-params", "bits=8", "quant_communicate_params", {
    "bits": "8"
  }),
  ("--quant-communicate-params", "--quant-comm-config", "bits=8", "quant_communicate_params", {
    "bits": "8"
  }),
])
def test_config_is_an_alias_of_params(params_flag, config_flag, value, attribute, expected):
  argv = ["--quantize-params", "svdq_int4_r32_dq"] if params_flag == "--svdq-params" else []
  args = _resolve([*argv, params_flag, value])
  assert getattr(args, attribute) == expected
  alias = _resolve([*argv, config_flag, value])
  assert getattr(alias, attribute) == expected


def test_calibrator_config_alias_and_bare_type():
  args = _resolve(["--cache-params", "DBCache", "--calibrator-config", "svd,tau=0.8"])
  assert args.calibrator == "svd"
  assert args.calibrator_fields == {"svd_tau": 0.8}


@pytest.mark.parametrize("flag, value, attribute, expected", [
  ("--cache-config", "SeaCache,seacache_mode=vp", "seacache_mode", "vp"),
  ("--quantize-config", "float8_per_row,backend=cache_dit", "quantize_type", "float8_per_row"),
  ("--attn-config", "ffpa_fp8,hybrid=true", "attn", "ffpa_fp8"),
  ("--attn-config", "ffpa,bits=8", "attn", "ffpa_fp8"),
])
def test_bare_first_entry_sets_the_type(flag, value, attribute, expected):
  assert getattr(_resolve([flag, value]), attribute) == expected


def test_explicit_type_still_wins_on_the_first_entry():
  args = _resolve(["--cache-config", "type=SoftCache,softcache_tau=0.4"])
  assert args.cache_type == "softcache"
  assert args.softcache_tau == 0.4


@pytest.mark.parametrize("argv", [
  ["--cache-config", "Nope"],
  ["--attn-config", "nope"],
])
def test_unknown_bare_type_is_rejected(argv):
  with pytest.raises((SystemExit, ValueError)):
    _resolve(argv)


def test_bare_type_still_allows_options():
  args = _resolve(["--cache-config", "DBCache,Fn=2,Bn=1,scm=fast"])
  assert (args.Fn_compute_blocks, args.Bn_compute_blocks, args.mask_policy) == (2, 1, "fast")


def test_flux_pipeline_cfg_adapter_declaration():
  # The adapter registry dispatches on the exact class name so downstream
  # dynamically created subclasses of a pipeline stay supported.
  flux = type("FluxPipeline", (), {})
  adapter = get_cfg_adapter(flux())
  assert adapter == CFGAdapter("flux", "sequential")
  assert adapter.batch_fields == ()
  assert adapter.branch_order == ("cond", "uncond")
  assert adapter.model_names == ("transformer", )


# The explicit adapter declarations frozen at the time FluxPipeline was added.
_BASE_ADAPTERS = {
  "ZImagePipeline":
  CFGAdapter("zimage", "batch", ("x", "t", "cap_feats")),
  "StableDiffusion3Pipeline":
  CFGAdapter("sd3", "batch",
             ("hidden_states", "encoder_hidden_states", "pooled_projections", "timestep"),
             ("uncond", "cond")),
  "CogVideoXPipeline":
  CFGAdapter("cogvideo", "batch", ("hidden_states", "encoder_hidden_states", "timestep"),
             ("uncond", "cond")),
  "QwenImagePipeline":
  CFGAdapter("qwen", "sequential"),
  "QwenImageEditPipeline":
  CFGAdapter("qwen", "sequential"),
  "QwenImageEditPlusPipeline":
  CFGAdapter("qwen", "sequential"),
  "WanPipeline":
  CFGAdapter("wan", "sequential", model_names=("transformer", "transformer_2")),
  "WanImageToVideoPipeline":
  CFGAdapter("wan", "sequential", model_names=("transformer", "transformer_2")),
}


@pytest.mark.parametrize("name", sorted(_BASE_ADAPTERS))
def test_existing_cfg_adapters_are_unchanged(name):
  registered = type(name, (), {})()
  assert get_cfg_adapter(registered) == _BASE_ADAPTERS[name]


def test_unregistered_cfg_pipeline_is_rejected():
  with pytest.raises(ValueError, match="Unsupported CFG pipeline SomeUnknownPipeline"):
    get_cfg_adapter(type("SomeUnknownPipeline", (), {})())


@pytest.mark.parametrize("values, expected", [
  (dict(true_cfg_scale=3.5, negative_prompt="blurry"), True),
  (dict(true_cfg_scale=3.5, negative_prompt_embeds=_EMBEDS,
        negative_pooled_prompt_embeds=_POOLED), True),
  (dict(true_cfg_scale=3.5), False),
  (dict(true_cfg_scale=3.5, negative_prompt_embeds=_EMBEDS), False),
  (dict(true_cfg_scale=1.0, negative_prompt="blurry"), False),
  (dict(negative_prompt="blurry"), False),
])
def test_flux_cfg_active_matches_diffusers_true_cfg(values, expected):
  # Flux is guidance-distilled: its negative branch runs only under true_cfg_scale > 1
  # combined with a negative prompt or a full negative embeddings pair.
  flux = type("FluxPipeline", (), {})()
  assert get_cfg_adapter(flux).cfg_active(values) is expected


class _Request:

  def __init__(self, cfg_active):
    self.cfg_active = cfg_active
    self.conditions = []


def _flux_adapter():
  return get_cfg_adapter(type("FluxPipeline", (), {})())


def test_flux_capture_prompt_order_contract():
  cond_embeds, uncond_embeds = torch.zeros(1, 2, 3), torch.ones(1, 2, 3)
  cond_pooled, uncond_pooled = torch.zeros(1, 4), torch.ones(1, 4)
  cond_ids, uncond_ids = torch.zeros(1, 2, 3), torch.ones(1, 2, 3)
  adapter = _flux_adapter()
  request = _Request(cfg_active=True)
  # Flux encodes the positive condition first, then the negative one.
  adapter.capture_prompt(request, (cond_embeds, cond_pooled, cond_ids))
  adapter.capture_prompt(request, (uncond_embeds, uncond_pooled, uncond_ids))
  assert len(request.conditions) == 2
  assert torch.equal(request.conditions[0][0][0], cond_embeds)
  assert torch.equal(request.conditions[0][0][1], cond_pooled)
  assert torch.equal(request.conditions[0][0][2], cond_ids)
  assert torch.equal(request.conditions[1][0][0], uncond_embeds)
  assert torch.equal(request.conditions[1][0][1], uncond_pooled)
  assert torch.equal(request.conditions[1][0][2], uncond_ids)
  with pytest.raises(ValueError, match="exactly three values"):
    adapter.capture_prompt(request, (cond_embeds, cond_pooled))
  with pytest.raises(ValueError, match="extra Flux encode_prompt"):
    adapter.capture_prompt(request, (cond_embeds, cond_pooled, cond_ids))
  off = _Request(cfg_active=False)
  adapter.capture_prompt(off, (cond_embeds, cond_pooled, cond_ids))
  with pytest.raises(ValueError, match="extra Flux encode_prompt"):
    adapter.capture_prompt(off, (uncond_embeds, uncond_pooled, uncond_ids))


def test_flux_negative_arguments_replaces_exactly_three_text_conditions():
  cond = (torch.zeros(2, 7, 5), torch.zeros(2, 3), torch.zeros(7, 3))
  uncond = (torch.ones(2, 4, 5), torch.ones(2, 3), torch.ones(4, 3))
  latents, timestep, guidance, img_ids = torch.randn(
    2, 16, 4), torch.randn(2), torch.randn(2), torch.randn(16, 3)
  adapter = _flux_adapter()
  request = _Request(cfg_active=True)
  adapter.capture_prompt(request, cond)
  adapter.capture_prompt(request, uncond)
  arguments = dict(
    hidden_states=latents,
    timestep=timestep,
    guidance=guidance,
    pooled_projections=cond[1],
    encoder_hidden_states=cond[0],
    txt_ids=cond[2],
    img_ids=img_ids,
  )
  negative = adapter.negative_arguments(request, arguments)
  # The uncond call swaps all three text conditions and nothing else.
  assert torch.equal(negative["encoder_hidden_states"], uncond[0])
  assert torch.equal(negative["pooled_projections"], uncond[1])
  assert torch.equal(negative["txt_ids"], uncond[2])
  assert torch.equal(negative["hidden_states"], latents)
  assert torch.equal(negative["timestep"], timestep)
  assert torch.equal(negative["guidance"], guidance)
  assert torch.equal(negative["img_ids"], img_ids)
  assert set(negative) == set(arguments)
  missing = _Request(cfg_active=True)
  with pytest.raises(ValueError, match="Missing sequential CFG conditions"):
    adapter.negative_arguments(missing, arguments)


def test_flux_sequential_rejects_callback_on_step_end():
  adapter = _flux_adapter()
  with pytest.raises(ValueError, match="callback_on_step_end"):
    adapter.validate_request({"callback_on_step_end": lambda *args: None})


def test_precision_plan_glob_and_regex_pattern_matching():
  import random

  from cache_dit.config_specs import _precision_plan
  from cache_dit.quantization.precision_plan import resolve_quant_type
  from cache_dit.quantization.shard import resolve_layer_quant_type

  names = (
    "transformer_blocks.0.attn.to_q",
    "transformer_blocks.1.attn.to_q",
    "transformer_blocks.10.attn.to_q",
    "transformer_blocks.12.attn.to_k",
    "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
    "single_transformer_blocks.3.attn.to_q",
    "time_text_embed.timestep_embedder.linear_1",
    "proj_out",
  )
  glob_plan = {"@*.attn.to_q": "float8_weight_only"}
  assert resolve_layer_quant_type(("transformer_blocks.0.attn.to_q", ), "float8_per_row",
                                  glob_plan) == "float8_weight_only"
  assert resolve_layer_quant_type(("single_transformer_blocks.3.attn.to_q", ), "float8_per_row",
                                  glob_plan) == "float8_weight_only"
  for skipped in ("transformer_blocks.0.attn.to_qkv",
                  "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
                  "transformer_blocks.0.attn.to_q_norm", "transformer_blocks.0.attn.to_k"):
    assert resolve_layer_quant_type((skipped, ), "float8_per_row", glob_plan) == "float8_per_row"
  assert resolve_layer_quant_type(("blocks.1.attn", ), "float8_per_row",
                                  {"@blocks.1.*": "float8_weight_only"}) == "float8_weight_only"
  assert resolve_layer_quant_type(("blocks.12.attn", ), "float8_per_row",
                                  {"@blocks.1.*": "float8_weight_only"}) == "float8_per_row"
  with pytest.raises(ValueError, match="must be followed by a pattern body"):
    resolve_layer_quant_type(("attn.to_q", ), "float8_per_row", {"@": "float8_weight_only"})
  with pytest.raises(ValueError, match="must be followed by a pattern body"):
    resolve_quant_type(("attn.to_q", ), "float8_per_row", {"=": "float8_weight_only"})

  plus_plan = {"=attn\\.(to_q|to_k)\\+proj$": "float8_per_block"}
  assert resolve_layer_quant_type(("attn.to_q+proj", ), "float8_per_row",
                                  plus_plan) == "float8_per_block"
  assert resolve_layer_quant_type(("xattn.to_q+proj", ), "float8_per_row",
                                  plus_plan) == "float8_per_row"
  assert resolve_layer_quant_type(("attn.to_q+proj.extra", ), "float8_per_row",
                                  plus_plan) == "float8_per_row"
  brace_plan = {"=attn\\.(to_q|to_k)(\\.\\d{1,3})?$": "float8_per_block"}
  assert resolve_layer_quant_type(("attn.to_k.12", ), "float8_per_row",
                                  brace_plan) == "float8_per_block"
  assert resolve_layer_quant_type(("attn.to_k.1234", ), "float8_per_row",
                                  brace_plan) == "float8_per_row"
  assert resolve_layer_quant_type(("to_q", ), "float8_per_row",
                                  {"=to_q": "float8_weight_only"}) == "float8_weight_only"
  assert resolve_layer_quant_type(("attn.to_q", ), "float8_per_row",
                                  {"=to_q": "float8_weight_only"}) == "float8_per_row"
  with pytest.raises(ValueError, match="Invalid precision_plan regex pattern"):
    resolve_layer_quant_type(("to_q", ), "float8_per_row", {"=([bad": "float8_per_row"})

  assert resolve_layer_quant_type(("attn.to_q", ), "float8_per_row",
                                  {"to_q": "float8_weight_only"}) == "float8_weight_only"
  assert resolve_layer_quant_type(("attn.to_qkv", ), "float8_per_row",
                                  {"to_q": "float8_weight_only"}) == "float8_weight_only"
  assert resolve_layer_quant_type(("attn.to_q", ), "float8_per_row",
                                  {"*to_q": "float8_weight_only"}) == "float8_per_row"
  assert resolve_layer_quant_type(("a.b", ), "float8_per_row", {
    "@a.b": "float8_weight_only",
    "a.b": "float8_per_block",
  }) == "float8_weight_only"
  for plan in ({
      "@abc": "float8_weight_only",
      "=a.*": "float8_per_row"
  }, {
      "=a.*": "float8_per_row",
      "@abc": "float8_weight_only"
  }):
    with pytest.raises(ValueError, match="Conflicting precision_plan patterns"):
      resolve_layer_quant_type(("abc", ), "float8_per_row", plan)

  assert _precision_plan("@*.attn.to_q:float8_per_row") == {"@*.attn.to_q": "float8_per_row"}
  mapping = {
    "=attn\\.(to_q|to_v)\\+x": "float8_per_block",
    "=attn\\.(to_q|to_k)(\\.\\d{1,3})?$": "float8_per_row",
  }
  assert _precision_plan(mapping) == mapping
  with pytest.raises(ValueError, match="pattern:quant_type"):
    _precision_plan("=attn\\.(to_q|to_v)+x:float8_per_block")

  common_patterns = (
    "to_q",
    "to_qkv",
    "to_k",
    "attn",
    "transformer_blocks",
    "blocks.1",
    "blocks.0",
    "single_transformer_blocks",
    "embed",
    "linear",
    "qkv_mlp",
    "proj",
    "missing",
  )

  def _matches(pattern, name):
    return resolve_layer_quant_type((name, ), "float8_per_row",
                                    {pattern: "float8_weight_only"}) == "float8_weight_only"

  for pattern in common_patterns:
    assert {name
            for name in names
            if _matches(pattern, name)} == {name
                                            for name in names if pattern in name}
  rng = random.Random(20270101)
  types = ("float8_per_row", "float8_weight_only", "float8_per_block")
  for _ in range(150):
    plan = {
      pattern: rng.choice(types)
      for pattern in rng.sample(common_patterns, rng.randint(1, 3))
    }
    name = rng.choice(names)
    matches = [(p, q) for p, q in plan.items() if p in name]
    matched = [p for p, _ in matches]
    if not matches:
      expected = ("float8_per_row", matched, [])
    else:
      max_len = max(len(p) for p, _ in matches)
      top = [(p, q) for p, q in matches if len(p) == max_len]
      expected = ((top[0][1] if len({q
                                     for _, q in top}) == 1 else "float8_per_row"), matched,
                  [] if len({q
                             for _, q in top}) == 1 else top)
    assert resolve_quant_type((name, ), "float8_per_row", plan) == expected


def test_precision_plan_glob_cli_config_parse(monkeypatch):
  from cache_dit.cli.entrypoint import get_args
  from cache_dit.cli.quantize import build_quantize_config
  from cache_dit.cli.utils import maybe_postprocess_args
  from cache_dit.config_specs import (QUANTIZE_PARAM_SPECS, parse_quantize_params,
                                      resolve_param_pairs)
  from cache_dit.quantization.backend import QuantizeBackend

  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  raw = parse_quantize_params("nvfp4,cache_dit,precision_plan=@*.attn.to_q:float8_per_row")
  fields = resolve_param_pairs(raw, QUANTIZE_PARAM_SPECS, "--quantize-config")
  assert fields["precision_plan"] == {"@*.attn.to_q": "float8_per_row"}
  parser = get_args(parse=False)
  args = maybe_postprocess_args(
    parser.parse_args(
      ["--quantize-config", "nvfp4,cache_dit,precision_plan=@*.attn.to_q:float8_per_row"]))
  assert build_quantize_config(args).precision_plan == {"@*.attn.to_q": "float8_per_row"}
  args = maybe_postprocess_args(
    parser.parse_args(
      ["--quantize-config", "float8_per_row,cache_dit,precision_plan==to_q:float8_per_row"]))
  assert build_quantize_config(args).precision_plan == {"=to_q": "float8_per_row"}
  with pytest.raises(ValueError, match="Invalid --quantize-config"):
    args = maybe_postprocess_args(
      parser.parse_args([
        "--quantize-config",
        "float8_per_row,cache_dit,precision_plan==attn\\.(to_q|to_v)+x:float8_per_row"
      ]))
    build_quantize_config(args)


def test_gc_tp_tp4_nvfp4_spec_gate():
  from cache_dit.distributed.config import ParallelismConfig
  from cache_dit.kernels import gc_tp as gc_tp_mod

  cfg = ParallelismConfig(tp_size=4, tp_overlap=True)
  assert cfg.tp_size == 4 and cfg.tp_overlap and cfg.strify() == "TP4_TPOV"
  for tp_size in (2, 4, 8):
    assert gc_tp_mod._validate_gc_tp_spec(3072,
                                          512,
                                          "nvfp4",
                                          "all_reduce",
                                          tp_size,
                                          allow_unit=False) is None
  assert gc_tp_mod._validate_gc_tp_spec(3072, 512, "nvfp4", "all_reduce", 3,
                                        allow_unit=False) is not None
  for collective in ("reduce_scatter", "all_gather"):
    assert gc_tp_mod._validate_gc_tp_spec(3072, 512, "nvfp4", collective, 4,
                                          allow_unit=False) is not None
  assert gc_tp_mod._validate_gc_tp_spec(3072, 384, "nvfp4", "all_reduce", 4,
                                        allow_unit=False) is not None
  assert gc_tp_mod._validate_gc_tp_spec(3100, 512, "nvfp4", "all_reduce", 4,
                                        allow_unit=False) is not None


def test_gc_tp_tp4_nvfp4_row_schedule_128_aligned():
  from cache_dit.kernels import gc_tp as gc_tp_mod

  cap = 8 << 20
  for n_pad in (3072, 12288):
    for m in (1, 127, 128, 513, 4096, 9217):
      rows = gc_tp_mod._select_row_counts("nvfp4", m, n_pad, None, tp_size=4, capacity_bytes=cap)
      assert sum(rows) == m and all(r > 0 for r in rows)
      assert all(r % 128 == 0 for r in rows[:-1])
      assert all(r * n_pad * 2 <= cap for r in rows)
