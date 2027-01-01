import gc
import pytest
import torch
import cache_dit
from cache_dit import ForwardPattern, BlockAdapter, DBCacheConfig
from cache_dit.caching.cache_contexts.cache_manager import CachedContextManager
from cache_dit.platforms import current_platform
from utils import RandPipeline

DEVICES = (["cpu"] if not current_platform.is_accelerator_available() else
           ["cpu", current_platform.device_type])
PATTERNS = [
  ForwardPattern.Pattern_0,
  ForwardPattern.Pattern_1,
  ForwardPattern.Pattern_2,
  ForwardPattern.Pattern_3,
  ForwardPattern.Pattern_4,
  ForwardPattern.Pattern_5,
]

DTYPES = ([torch.float32]
          if not current_platform.is_accelerator_available() else [torch.float32, torch.bfloat16])


@pytest.mark.parametrize(
  "enable_separate_cfg,cfg_compute_first",
  [
    (False, False),
    (True, False),
    (True, True),
  ],
)
@pytest.mark.parametrize(
  "cache_kwargs,expected",
  [
    pytest.param({}, list(range(4, 19, 2)), id="cap"),
    pytest.param(
      {
        "max_warmup_steps": 8,
        "warmup_interval": 2
      },
      list(range(1, 19, 2)),
      id="interleaved-warmup",
    ),
    pytest.param(
      {
        "max_warmup_steps": 0,
        "steps_computation_mask": [1, 0] * 9 + [1]
      },
      list(range(1, 19, 2)),
      id="dynamic-mask",
    ),
  ],
)
def test_continuous_cache_limit_restarts_after_compute_step(
  enable_separate_cfg,
  cfg_compute_first,
  cache_kwargs,
  expected,
):
  config = DBCacheConfig(
    max_warmup_steps=4,
    max_continuous_cached_steps=1,
    residual_diff_threshold=0.06,
    enable_separate_cfg=enable_separate_cfg,
    cfg_compute_first=cfg_compute_first,
    cfg_diff_compute_separate=not cfg_compute_first,
  )
  config.update(**cache_kwargs)
  manager = CachedContextManager()
  context = manager.new_context(cache_config=config)
  manager.set_context(context)
  cached_steps = {False: [], True: []}

  num_forwards = 19 * (2 if enable_separate_cfg else 1)
  for _ in range(num_forwards):
    manager.mark_step_begin()
    residual = manager.get_Fn_buffer()
    if residual is None:
      residual = torch.ones(1)

    if manager.can_cache(residual):
      manager.add_cached_step()
      cached_steps[manager.is_separate_cfg_step()].append(manager.get_current_step())
    else:
      manager.set_Fn_buffer(residual)

  assert cached_steps[False] == expected
  assert cached_steps[True] == (expected if enable_separate_cfg else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_refresh_context(device, pattern, dtype):
  gc.collect()
  pipe = RandPipeline(pattern=pattern)  # type: RandPipeline
  transformer = pipe.transformer

  transformer = pipe.transformer
  adapter = cache_dit.enable_cache(
    BlockAdapter(
      transformer=transformer,
      blocks=transformer.transformer_blocks,
      forward_pattern=pipe.pattern,
    ),
    cache_config=DBCacheConfig(
      Fn_compute_blocks=8,
      Bn_compute_blocks=0,
      residual_diff_threshold=0.05,
    ),
  )

  # Transformer only API
  bs, seq_len, headdim = 1, 1024, 64

  hidden_states = torch.normal(
    mean=100.0,
    std=20.0,
    size=(bs, seq_len, headdim),
    dtype=dtype,
  )

  encoder_hidden_states = None
  if pattern in [
      ForwardPattern.Pattern_0,
      ForwardPattern.Pattern_1,
      ForwardPattern.Pattern_2,
  ]:
    encoder_hidden_states = torch.normal(
      mean=100.0,
      std=20.0,
      size=(bs, seq_len, headdim),
      dtype=dtype,
    )

  if device == current_platform.device_type:
    pipe.to(device)
    hidden_states = hidden_states.to(device)
    if encoder_hidden_states is not None:
      encoder_hidden_states = encoder_hidden_states.to(device)

  STEPS = [16, 28, 50]
  if pattern in [
      ForwardPattern.Pattern_0,
      ForwardPattern.Pattern_1,
      ForwardPattern.Pattern_2,
  ]:
    for i, steps in enumerate(STEPS):
      # Refresh cache context
      if i == 0:
        # Test num_inference_steps only case
        cache_dit.refresh_context(
          transformer,
          num_inference_steps=steps,
          verbose=True,
        )
      else:
        cache_dit.refresh_context(
          transformer,
          cache_config=DBCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            residual_diff_threshold=0.08,
            num_inference_steps=steps,
            steps_computation_mask=cache_dit.steps_mask(
              mask_policy="fast",
              total_steps=steps,
            ),
            steps_computation_policy="dynamic",
            enable_separate_cfg=False,
          ),
          verbose=True,
        )
      _ = pipe(
        hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        num_inference_steps=steps,
      )
  else:
    for i, steps in enumerate(STEPS):
      if i == 0:
        # Test num_inference_steps only case
        cache_dit.refresh_context(
          transformer,
          num_inference_steps=steps,
          verbose=True,
        )
      else:
        # Refresh cache context
        cache_dit.refresh_context(
          transformer,
          cache_config=DBCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            residual_diff_threshold=0.08,
            num_inference_steps=steps,
            steps_computation_mask=cache_dit.steps_mask(
              mask_policy="fast",
              total_steps=steps,
            ),
            steps_computation_policy="dynamic",
            enable_separate_cfg=False,
          ),
          verbose=True,
        )
      _ = pipe(
        hidden_states,
        num_inference_steps=steps,
      )

  cache_dit.summary(transformer)
  # We have to disable cache before deleting the pipe and adapter
  # using block adapter instance due to the fake pipe we used in
  # transformer only API.
  cache_dit.disable_cache(adapter)

  del pipe
  del adapter
  del hidden_states
  if encoder_hidden_states is not None:
    del encoder_hidden_states
  gc.collect()


class _AtomicRefreshBlock(torch.nn.Module):

  def __init__(self, scale):
    super().__init__()
    self.scale = scale

  def forward(self, hidden_states):
    return hidden_states * self.scale + 0.1


class _AtomicRefreshDualStack(torch.nn.Module):

  def __init__(self, n1=8, n2=6):
    super().__init__()
    self.transformer_blocks = torch.nn.ModuleList(
      [_AtomicRefreshBlock(0.9 + 0.01 * i) for i in range(n1)])
    self.single_transformer_blocks = torch.nn.ModuleList(
      [_AtomicRefreshBlock(1.1 + 0.01 * i) for i in range(n2)])

  def forward(self, hidden_states):
    h = hidden_states
    for block in self.transformer_blocks:
      h = block(hidden_states=h)
    for block in self.single_transformer_blocks:
      h = block(hidden_states=h)
    return h


def _enable_atomic_dual_stack(mode="v2"):
  t = _AtomicRefreshDualStack()
  adapter = BlockAdapter(
    transformer=t,
    blocks=[t.transformer_blocks, t.single_transformer_blocks],
    blocks_name=["transformer_blocks", "single_transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_3, ForwardPattern.Pattern_3],
  )
  cache_dit.enable_cache(
    adapter,
    cache_config=DBCacheConfig(
      mode=mode,
      Fn_compute_blocks=1,
      Bn_compute_blocks=1,
      max_warmup_steps=0,
      max_cached_steps=-1,
      max_continuous_cached_steps=-1,
      residual_diff_threshold=1e9,
    ),
  )
  return t, adapter


def test_refresh_context_invalid_v2_config_is_rejected_atomically():
  t = _AtomicRefreshDualStack(n1=8, n2=6)
  adapter = BlockAdapter(
    transformer=t,
    blocks=t.transformer_blocks,
    blocks_name="transformer_blocks",
    forward_pattern=ForwardPattern.Pattern_3,
  )
  x = torch.ones(1, 4)
  try:
    cache_dit.enable_cache(
      adapter,
      cache_config=DBCacheConfig(mode="v2",
                                 Fn_compute_blocks=1,
                                 Bn_compute_blocks=1,
                                 max_warmup_steps=0,
                                 max_cached_steps=-1,
                                 max_continuous_cached_steps=-1,
                                 residual_diff_threshold=1e9),
    )
    with torch.no_grad():
      t(hidden_states=x)
      t(hidden_states=x)
    name = t._context_names[0]
    manager = t._context_manager
    old_ctx = manager.get_context(name)
    assert old_ctx.buffers
    buf_snapshot = {k: v.clone() for k, v in old_ctx.buffers.items()}

    for bad_cfg in (
        DBCacheConfig().reset(Fn_compute_blocks=7, Bn_compute_blocks=2),
        DBCacheConfig().reset(Fn_compute_blocks=0),
        DBCacheConfig().reset(enable_softcache=True),
    ):
      with pytest.raises(ValueError):
        cache_dit.refresh_context(t, cache_config=bad_cfg)
      assert manager.get_context(name) is old_ctx
      assert set(old_ctx.buffers) == set(buf_snapshot)
      for k, v in old_ctx.buffers.items():
        assert torch.equal(v, buf_snapshot[k])

    with torch.no_grad():
      t(hidden_states=x)
    assert manager.get_context(name) is old_ctx
    assert len(old_ctx.get_cached_steps()) >= 2
  finally:
    cache_dit.disable_cache(adapter)


def test_refresh_context_multi_context_commit_is_atomic_across_contexts():
  adapter = None
  x = torch.ones(1, 4)
  try:
    t, adapter = _enable_atomic_dual_stack(mode="v2")
    with torch.no_grad():
      t(hidden_states=x)
      t(hidden_states=x)
    manager = t._context_manager
    names = list(t._context_names)
    assert len(names) == 2
    old0 = manager.get_context(names[0])
    old1 = manager.get_context(names[1])
    bufs0 = {k: v.clone() for k, v in old0.buffers.items()}

    # Fn=6, Bn=1 is valid on N1=8 (6+1 < 8) and invalid on N2=6 (6+1 >= 6).
    with pytest.raises(ValueError, match="at least one block can be skipped"):
      cache_dit.refresh_context(t, cache_config=DBCacheConfig().reset(Fn_compute_blocks=6))

    assert manager.get_context(names[0]) is old0
    assert manager.get_context(names[1]) is old1
    assert set(old0.buffers) == set(bufs0)
    for k, v in old0.buffers.items():
      assert torch.equal(v, bufs0[k])

    with torch.no_grad():
      t(hidden_states=x)
    assert len(old0.get_cached_steps()) >= 2 and len(old1.get_cached_steps()) >= 2
  finally:
    if adapter is not None:
      cache_dit.disable_cache(adapter)


def test_calibrator_only_params_modifier_alongside_cache_modifier():
  from cache_dit import ParamsModifier
  from cache_dit.caching.cache_contexts.calibrators import TaylorSeerCalibratorConfig

  t = _AtomicRefreshDualStack()
  adapter = BlockAdapter(
    transformer=t,
    blocks=[t.transformer_blocks, t.single_transformer_blocks],
    blocks_name=["transformer_blocks", "single_transformer_blocks"],
    forward_pattern=[ForwardPattern.Pattern_3, ForwardPattern.Pattern_3],
  )
  try:
    ts_cfg = TaylorSeerCalibratorConfig(enable_calibrator=True, taylorseer_order=2)
    cache_dit.enable_cache(
      adapter,
      cache_config=DBCacheConfig(mode="v2",
                                 Fn_compute_blocks=1,
                                 Bn_compute_blocks=1,
                                 max_warmup_steps=1,
                                 max_cached_steps=-1,
                                 max_continuous_cached_steps=-1,
                                 residual_diff_threshold=1e9),
      params_modifiers=[
        ParamsModifier(cache_config=DBCacheConfig().reset(max_warmup_steps=3)),
        ParamsModifier(calibrator_config=ts_cfg),
      ],
    )
    c0 = t._context_manager.get_context(t._context_names[0])
    c1 = t._context_manager.get_context(t._context_names[1])
    assert c0.cache_config.max_warmup_steps == 3
    assert c0.get_calibrators()[0] is None
    assert c1.get_calibrators()[0] is not None
    assert c1.calibrator_config.taylorseer_order == 2

    # Incremental calibrator-only refresh_context still merges and keeps cache_config.
    cache_dit.refresh_context(t,
                              calibrator_config=TaylorSeerCalibratorConfig(enable_calibrator=True,
                                                                           taylorseer_order=1))
    c1_new = t._context_manager.get_context(t._context_names[1])
    assert c1_new.calibrator_config.taylorseer_order == 1
    assert c1_new.cache_config.Fn_compute_blocks == 1
  finally:
    cache_dit.disable_cache(adapter)


def test_refresh_context_cached_context_init_failure_keeps_old_contexts():
  t, adapter = _enable_atomic_dual_stack(mode="v2")
  x = torch.ones(1, 4)
  try:
    with torch.no_grad():
      t(hidden_states=x)
      t(hidden_states=x)
    manager = t._context_manager
    names = list(t._context_names)
    old0 = manager.get_context(names[0])
    old1 = manager.get_context(names[1])
    bufs0 = {k: v.clone() for k, v in old0.buffers.items()}

    # `DBCacheConfig` accepts these flags; the assert lives in `CachedContext.__post_init__`
    # (`Stage 1`), which must run before any registered context is replaced.
    bad_cfg = DBCacheConfig().reset(
      enable_separate_cfg=True,
      cfg_compute_first=True,
      cfg_diff_compute_separate=True,
    )
    with pytest.raises(AssertionError, match="cfg_compute_first"):
      cache_dit.refresh_context(t, cache_config=bad_cfg)

    assert manager.get_context(names[0]) is old0
    assert manager.get_context(names[1]) is old1
    for k, v in bufs0.items():
      assert torch.equal(old0.buffers[k], v)
    with torch.no_grad():
      t(hidden_states=x)
    assert manager.get_context(names[0]) is old0
  finally:
    cache_dit.disable_cache(adapter)


def test_vae_world_size_alias_matches_auto_encoder_world_size():
  from cache_dit import ParallelismConfig

  cfg = ParallelismConfig(tp_size=2)
  assert cfg.strify() == "TP2"
  assert cfg._has_auto_encoder is False
  assert cfg.vae_world_size == 2
  assert cfg._has_auto_encoder is True
  assert "VAEP" in cfg.strify()
  assert cfg.auto_encoder_world_size == 2


def test_parse_text_encoder_shared_heuristic_and_cli_wrapper():
  from diffusers import DiffusionPipeline

  from cache_dit.cli.parallel import get_text_encoder_from_pipe
  from cache_dit.utils import parse_extra_modules, parse_text_encoder

  def make_pipe(name, **attrs):
    # Uninitialized instance: ConfigMixin.__getattr__ skips missing _internal_dict.
    cls = type(name, (DiffusionPipeline, ), {})
    obj = object.__new__(cls)
    obj.__dict__.update(attrs)
    return obj

  te1, te2, te3, te_vlm = (torch.nn.Linear(2, 2) for _ in range(4))
  flux = make_pipe("FluxPipeline", text_encoder=te1, text_encoder_2=te2)
  cases = [
    (flux, (te2, "text_encoder_2")),
    (make_pipe("HunyuanVideoPipeline", text_encoder=te1,
               text_encoder_2=te2), (te1, "text_encoder")),
    (make_pipe("Kandinsky5Pipeline", text_encoder=te1, text_encoder_2=te2), (te1, "text_encoder")),
    (make_pipe("HiDreamLikePipeline", text_encoder=te1,
               text_encoder_3=te3), (te3, "text_encoder_3")),
    (make_pipe("GlmImagePipeline", text_encoder=te1,
               vision_language_encoder=te_vlm), (te_vlm, "vision_language_encoder")),
    (make_pipe("PlainPipeline", text_encoder=te1), (te1, "text_encoder")),
    (make_pipe("EmptyPipeline"), (None, None)),
  ]
  for pipe, (expected_mod, expected_name) in cases:
    for fn in (parse_text_encoder, get_text_encoder_from_pipe):
      mod, name = fn(pipe)
      assert mod is expected_mod
      assert name == expected_name

  parsed_default = parse_extra_modules(flux, ["text_encoder"])
  assert len(parsed_default) == 1 and parsed_default[0] is te2
  assert getattr(te2, "_actual_module_name", None) == "text_encoder_2"
  parsed_skip = parse_extra_modules(flux, ["text_encoder"], skip_text_encoder_override=True)
  assert len(parsed_skip) == 1 and parsed_skip[0] is te1


def test_auto_precision_plan_snapshot_binding_guards(monkeypatch, caplog):
  """Snapshot validation binds candidate names and high support, and only warns on extra layers."""
  import copy
  import logging

  from cache_dit.quantization import QuantizeConfig, precision_plan, quantize
  from cache_dit.quantization.auto_precision_plan import build_auto_precision_plan
  from cache_dit.quantization.auto_precision_plan import validate_auto_precision_plan_snapshot
  from cache_dit.quantization.backend import QuantizeBackend
  from cache_dit.quantization.fp4.linear import NVFP4Linear
  from cache_dit.quantization.fp8.linear import QW8A8Linear
  from cache_dit.quantization.precision_plan import collect_auto_meta

  monkeypatch.setattr(precision_plan, "_check_cuda_gate", lambda _types: None)
  monkeypatch.setattr(QuantizeBackend, "is_supported", classmethod(lambda cls, *_a, **_kw: True))
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 0))
  monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

  class _FakeLinear(torch.nn.Module):

    def __init__(self, linear, tag):
      super().__init__()
      self.in_features = linear.in_features
      self.out_features = linear.out_features
      self.weight = torch.nn.Parameter(linear.weight.detach().clone() * 0.97, requires_grad=False)
      self.bias = (None if linear.bias is None else torch.nn.Parameter(linear.bias.detach().clone(),
                                                                       requires_grad=False))

    def forward(self, hidden, activation=None):
      del activation
      return torch.nn.functional.linear(hidden, self.weight, self.bias)

  @classmethod
  def _fp4_hook(cls, linear, *, quantize_device=None, weight_scale_search="rtn"):
    del cls, quantize_device, weight_scale_search
    return _FakeLinear(linear, "fp4")

  @classmethod
  def _fp8_hook(cls, linear, mode, *, quantize_device=None):
    del cls, quantize_device
    return _FakeLinear(linear, "fp8:" + mode)

  monkeypatch.setattr(NVFP4Linear, "from_linear", _fp4_hook)
  monkeypatch.setattr(QW8A8Linear, "from_linear", _fp8_hook)

  class _OfflineFeedForward(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.net = torch.nn.ModuleList([
        torch.nn.GELU(approximate="tanh"),
        torch.nn.Identity(),
        torch.nn.Linear(16, 8),
      ])
      self.net[0].proj = torch.nn.Linear(8, 16)

    def forward(self, hidden):
      return self.net[2](self.net[0](self.net[0].proj(hidden)))

  class _OfflineBlock(torch.nn.Module):

    def __init__(self):
      super().__init__()
      self.attn = torch.nn.Module()
      for name in ("to_q", "to_k", "to_v", "to_out"):
        setattr(self.attn, name, torch.nn.Linear(8, 8, bias=(name == "to_q")))
      self.ff = _OfflineFeedForward()

    def forward(self, hidden):
      attn = self.attn.to_q(hidden) + self.attn.to_k(hidden) + self.attn.to_v(hidden)
      return hidden + self.attn.to_out(attn) + self.ff(hidden)

  class _OfflineModel(torch.nn.Module):

    def __init__(self, blocks=2):
      super().__init__()
      self.blocks = torch.nn.ModuleList([_OfflineBlock() for _ in range(blocks)])
      self.proj_out = torch.nn.Linear(8, 8, bias=False)

    def forward(self, hidden):
      for block in self.blocks:
        hidden = block(hidden)
      return self.proj_out(hidden)

  def _shell(seed=91, blocks=2):
    torch.manual_seed(seed)
    return _OfflineModel(blocks=blocks).to(torch.bfloat16).eval()

  def _meta_shell(blocks=2):
    with torch.device("meta"):
      model = _OfflineModel(blocks=blocks)
    return model.eval()

  def _restored_config():
    return QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          exclude_layers=[])

  def _auto_config(high="float8_per_row"):
    return QuantizeConfig(backend="cache_dit",
                          quant_type="nvfp4",
                          regional_quantize=False,
                          exclude_layers=[],
                          auto_precision={
                            "policy": "fixed_role",
                            "high_quant_type": high,
                            "budget_ratio": 0.5,
                          })

  # Legal fixed_role plans (native and bf16 high) pass on real and meta fp32 shells.
  for seed, high in ((91, "float8_per_row"), (92, "bf16")):
    model, config = _shell(seed), _auto_config(high)
    quantize(model, config)
    plan = model._auto_precision_plan
    assert plan["high_layers"]
    assert all(qtype == high for qtype in plan["high_layers"].values())
    assert plan["report"]["high_quant_type"] == high
    assert validate_auto_precision_plan_snapshot(_shell(seed), _restored_config(),
                                                 plan)["layer_metadata"] == plan["layer_metadata"]
    meta = _meta_shell()
    assert meta.blocks[0].attn.to_q.weight.is_meta
    validate_auto_precision_plan_snapshot(meta, _restored_config(), plan)

  # Legal observer plan also passes on real and meta shells.
  torch.manual_seed(93)
  observer_model = _OfflineModel().to(torch.bfloat16).eval()
  torch.manual_seed(94)
  inputs = torch.randn(4, 8, dtype=torch.bfloat16)

  def _calibration(module=None, model=None, **kwargs):
    del model, kwargs
    with torch.no_grad():
      module(inputs)

  observer_config = QuantizeConfig(backend="cache_dit",
                                   quant_type="nvfp4",
                                   regional_quantize=False,
                                   exclude_layers=[],
                                   auto_precision={
                                     "policy": "observer",
                                     "high_quant_type": "float8_per_row",
                                     "budget_ratio": 0.5,
                                     "calibration_fn": _calibration,
                                   })
  quantize(observer_model, observer_config)
  observer_plan = observer_model._auto_precision_plan
  assert observer_plan["report"]["policy"] == "observer"
  validate_auto_precision_plan_snapshot(_shell(), _restored_config(), observer_plan)
  validate_auto_precision_plan_snapshot(_meta_shell(), _restored_config(), observer_plan)

  # Reportless plans without a unique high type skip the high_reason comparison.
  source = _shell(95)
  config = _restored_config()
  metas = collect_auto_meta(source, config, "nvfp4", "float8_per_row")
  high = {"blocks.1.attn.to_q": "float8_per_row", "blocks.1.attn.to_k": "bf16"}
  low = {name: "nvfp4" for name in metas if name not in high}
  reportless = build_auto_precision_plan(source,
                                         metas,
                                         "nvfp4",
                                         high,
                                         low,
                                         report={"exclude_layers": []})
  validate_auto_precision_plan_snapshot(_shell(95), config, reportless)
  all_low = build_auto_precision_plan(source,
                                      metas,
                                      "nvfp4", {}, {name: "nvfp4"
                                                    for name in metas},
                                      report={})
  all_low["layer_metadata"]["blocks.0.attn.to_q"]["high_reason"] = "ambiguous high type"
  validate_auto_precision_plan_snapshot(_shell(95), config, all_low)

  # Tampered candidate_names and high_reason are rejected on any candidate layer.
  model, config = _shell(96), _auto_config()
  quantize(model, config)
  plan = model._auto_precision_plan
  tampered = copy.deepcopy(plan)
  tampered["layer_metadata"]["blocks.0.attn.to_q"]["candidate_names"] = ["fake"]
  with pytest.raises(ValueError, match="geometry/support changed") as exc:
    validate_auto_precision_plan_snapshot(_shell(96), _restored_config(), tampered)
  assert "candidate_names" in str(exc.value)
  for name in (next(iter(plan["high_layers"])), next(iter(plan["low_layers"]))):
    tampered = copy.deepcopy(plan)
    tampered["layer_metadata"][name]["high_reason"] = "TAMPERED high reason"
    with pytest.raises(ValueError, match="geometry/support changed") as exc:
      validate_auto_precision_plan_snapshot(_shell(96), _restored_config(), tampered)
    assert name in str(exc.value) and "high_reason" in str(exc.value)

  # Extra shell candidates only emit a warning and never fail the snapshot binding.
  logger = logging.getLogger("cache_dit.quantization.auto_precision_plan")
  logger.addHandler(caplog.handler)
  try:
    caplog.clear()
    validated = validate_auto_precision_plan_snapshot(_shell(96, blocks=3), _restored_config(),
                                                      plan)
    messages = [record.getMessage() for record in caplog.records]
  finally:
    logger.removeHandler(caplog.handler)
  assert validated["candidate_layers"] == plan["candidate_layers"]
  assert any("extra shell candidate" in message and "blocks.2." in message
             for message in messages), messages


def _qk13_empty_auto_precision():
  return {}


def test_ray_plan_path_preflight_requires_a_readable_file(tmp_path):
  """The driver-side auto_precision plan_path check accepts readable files only."""

  import types

  from cache_dit.caching.cache_interface import _validate_auto_precision_plan_path

  _validate_auto_precision_plan_path(
    types.SimpleNamespace(get_auto_precision=_qk13_empty_auto_precision))
  plan_path = tmp_path / "plan.json"
  plan_path.write_bytes(b"{}")
  _validate_auto_precision_plan_path(
    types.SimpleNamespace(get_auto_precision=lambda: {"plan_path": str(plan_path)}))
  missing_path = tmp_path / "missing.json"
  with pytest.raises(ValueError, match="plan_path is not readable"):
    _validate_auto_precision_plan_path(
      types.SimpleNamespace(get_auto_precision=lambda: {"plan_path": str(missing_path)}))


def test_ray_quantize_config_serialization_preflight_without_ray(monkeypatch, tmp_path):
  """Ray preflight rejects unserializable configs and unreadable plans before actor launch."""

  import importlib.util
  import pickle
  import sys
  import threading
  import types

  from cache_dit.caching.cache_interface import _validate_ray_quantize_config_serializable

  if importlib.util.find_spec("cloudpickle") is not None:
    import cloudpickle as cloudpickle_backend
    serializer = types.SimpleNamespace(dumps=cloudpickle_backend.dumps)
  else:
    serializer = types.SimpleNamespace(dumps=pickle.dumps)
  fake_ray = types.ModuleType("ray")
  fake_ray.cloudpickle = serializer
  monkeypatch.setitem(sys.modules, "ray", fake_ray)

  lock = threading.Lock()

  def _locked_calibrate(module):
    return lock.acquire()

  bad = types.SimpleNamespace(
    calibrate_fn=_locked_calibrate,
    filter_fn=None,
    get_auto_precision=_qk13_empty_auto_precision,
  )
  with pytest.raises(ValueError, match="cloudpickle"):
    _validate_ray_quantize_config_serializable(bad)

  good = types.SimpleNamespace(
    calibrate_fn=None,
    filter_fn=None,
    get_auto_precision=_qk13_empty_auto_precision,
  )
  _validate_ray_quantize_config_serializable(good)

  missing_plan = types.SimpleNamespace(
    calibrate_fn=None,
    filter_fn=None,
    get_auto_precision=lambda: {"plan_path": str(tmp_path / "missing_plan.json")},
  )
  with pytest.raises(ValueError, match="plan_path is not readable"):
    _validate_ray_quantize_config_serializable(missing_plan)

  monkeypatch.delitem(sys.modules, "ray")
  assert "ray" not in sys.modules
