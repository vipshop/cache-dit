#!/usr/bin/env python
"""CPU compatibility probe for SGLang's magi2_cache.py against real cache-dit.

Usage:
  PYTHONPATH=<cache-dit>/src CUDA_VISIBLE_DEVICES="" <python> probe_magi2.py \
    --sglang <sglang-repo> --label v1.5.14 --expect modern \
    --expect-root <cache-dit>/src/cache_dit --json-out result.json

``legacy`` expects the pre-v1.5.10 static-mask semantics (no guards and no pass
snapshot); ``modern`` expects the v1.5.10+ static-mask guards. Both profiles expect
``exception_external_calibrator_rollback`` to report CHANGED: legacy has no pass
snapshot, v1.5.10-v1.5.11 have guards without pass snapshot, and v1.5.12+ snapshots
do not fully restore the external calibrator.
"""

import argparse
import dataclasses
import inspect
import json
import math
import os
import sys
import traceback

# Force CPU-only execution even if the caller forgot CUDA_VISIBLE_DEVICES or runs --help.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("CACHE_DIT_ENABLE_LOGGERS_SUPPRESS", "1")

CHECK_NAMES = (
  "environment_and_source_resolution",
  "api_and_private_state_surface",
  "taylor_formulas_and_private_clearing",
  "modality_split_layout_dtype",
  "prefetch_real_pattern3_and_lifecycle",
  "static_scm_cold_start",
  "static_scm_past_mask",
  "asym_cpu_and_real_manager_wrappers",
  "exception_external_calibrator_rollback",
  "missing_modality_ids_fallback",
  "sglang_highlevel_lifecycle",
)

# These CHANGED entries are deliberate behavior pins: if cache-dit fixes external-calibrator
# rollback or restores legacy static-mask behavior, the check mismatches intentionally so
# this table and magi2-compatibility.md must be updated rather than passing silently.
EXPECTED = {}
for _mode in ("modern", "legacy"):
  EXPECTED[_mode] = {name: "PASS" for name in CHECK_NAMES}
for _name in ("exception_external_calibrator_rollback", ):
  EXPECTED["modern"][_name] = "CHANGED"
for _name in (
    "static_scm_cold_start",
    "static_scm_past_mask",
    "exception_external_calibrator_rollback",
):
  EXPECTED["legacy"][_name] = "CHANGED"

results = []
torch = nn = cache_dit = None
BlockAdapter = BlockAdapterRegister = None
DBCacheConfig = ForwardPattern = TaylorSeerCalibratorConfig = None
CachedBlocks_Pattern_3_4_5 = CachedBlocks_Pattern_Base = None
CachedContext = CachedContextManager = TaylorSeerState = None
mc = CacheDitConfig = ci = None
CLI = None


class _ReferenceTaylor:
  """Independent finite-difference oracle that never calls cache-dit code."""

  def __init__(self, order):
    self.order = order
    self.current = -1
    self.last_anchor = -1
    self.curr = [None] * (order + 1)

  def begin(self):
    self.current += 1

  def update(self, y):
    prior = self.curr
    d = [None] * (self.order + 1)
    d[0] = y.clone()
    window = self.current - self.last_anchor
    for i in range(self.order):
      if prior[i] is None or self.current <= 1:
        break
      d[i + 1] = (d[i] - prior[i]) / window
    self.curr = d
    self.last_anchor = self.current

  def formula(self, alpha1=1.0, beta2=1.0):
    elapsed = self.current - self.last_anchor
    d = self.curr
    out = d[0]
    if len(d) > 1 and d[1] is not None:
      out = out + d[1] * (alpha1 * elapsed)
    if len(d) > 2 and d[2] is not None:
      out = out + d[2] * (0.5 * beta2 * (elapsed ** 2))
    return out

  def approximate(self):
    elapsed = self.current - self.last_anchor
    out = 0
    for i, derivative in enumerate(self.curr):
      if derivative is None:
        break
      out = out + derivative * (elapsed ** i) / math.factorial(i)
    return out


def _emit(name, status, detail):
  expected = EXPECTED[CLI.expect][name]
  mismatch = status != expected
  item = {
    "check": name,
    "status": status,
    "expected_status": expected,
    "mismatch": mismatch,
    "detail": str(detail),
  }
  results.append(item)
  flag = "MISMATCH" if mismatch else "ok"
  print(f"[{status:7s}] {name} (expect {expected}, {flag}): {detail}")


def _run_check(name, fn):
  try:
    out = fn()
    if isinstance(out, tuple):
      status, detail = out
    else:
      status, detail = "PASS", out
  except Exception:  # noqa: BLE001 - failures are probe evidence
    status = "FAIL"
    detail = traceback.format_exc(limit=20)
  _emit(name, status, detail)


def _check_env():
  real_cd = os.path.realpath(cache_dit.__file__)
  expect_root = os.path.realpath(CLI.expect_root)
  sglang_root = os.path.realpath(CLI.sglang)
  assert real_cd.startswith(expect_root + os.sep), (real_cd, expect_root)
  assert os.path.realpath(mc.__file__).startswith(sglang_root + os.sep)
  assert not torch.cuda.is_initialized()
  return (f"cache_dit.__file__ under --expect-root; reported_version={cache_dit.__version__}; "
          f"magi2 under --sglang; torch={torch.__version__}; cuda_initialized=False")


def _check_api_surface():
  cm_methods = (
    "get_calibrator",
    "mark_step_begin",
    "get_context",
    "set_context",
    "can_cache",
    "apply_cache",
    "set_Bn_buffer",
    "get_Bn_buffer",
    "add_cached_step",
    "is_cache_residual",
    "enable_separate_cfg",
    "is_steps_computation_mask_enabled",
    "get_steps_computation_policy",
    "Fn_compute_blocks",
    "Bn_compute_blocks",
  )
  for name in cm_methods:
    assert callable(getattr(CachedContextManager, name, None)), name
  for name in ("call_Fn_blocks", "call_Bn_blocks", "call_Mn_blocks", "forward"):
    assert callable(getattr(CachedBlocks_Pattern_3_4_5, name, None)), name
  assert callable(getattr(CachedBlocks_Pattern_Base, "_Mn_blocks", None))

  manager_init_src = inspect.getsource(CachedBlocks_Pattern_Base.__init__)
  for attr in ("transformer", "cache_prefix", "cache_context", "context_manager"):
    assert f"self.{attr}" in manager_init_src, attr

  cfg_fields = {f.name for f in dataclasses.fields(DBCacheConfig)}
  for name in ("num_inference_steps", "Fn_compute_blocks", "Bn_compute_blocks", "max_warmup_steps",
               "residual_diff_threshold", "max_continuous_cached_steps", "steps_computation_mask",
               "steps_computation_policy", "enable_separate_cfg"):
    assert name in cfg_fields, name
  assert "taylorseer_order" in {f.name for f in dataclasses.fields(TaylorSeerCalibratorConfig)}
  ctx_fields = {f.name for f in dataclasses.fields(CachedContext)}
  for name in ("buffers", "cache_config", "calibrator", "encoder_calibrator", "cfg_calibrator",
               "cfg_encoder_calibrator"):
    assert name in ctx_fields, name

  st = TaylorSeerState(n_derivatives=1)
  assert st.order == 2 and st.n_derivatives == 1
  assert all(
    isinstance(st.state[k], list) and len(st.state[k]) == st.order
    for k in ("dY_prev", "dY_current"))
  st.state["dY_current"][1] = None
  st.state["dY_prev"] = [None] * st.order

  guard_attrs = (
    hasattr(CachedContextManager, "has_stored_Bn_value"),
    hasattr(CachedContextManager, "is_step_covered_by_mask"),
    hasattr(CachedContext, "has_stored_Bn_value"),
    hasattr(CachedContext, "mark_Bn_value_stored"),
  )
  assert all(guard_attrs) or not any(guard_attrs), (
    f"incomplete static-mask guard surface: {guard_attrs}")
  sig = str(inspect.signature(CachedContextManager.can_cache))
  assert "states_tensor" in sig
  return f"can_cache{sig}; static_guard_surface={all(guard_attrs)}"


def _quad_signal(step):
  # Quadratic in step so first and second finite differences are both non-zero.
  return torch.tensor([
    0.7 + 0.3 * step + 0.5 * step * step,
    -1.2 + 0.2 * step - 0.4 * step * step,
  ],
                      dtype=torch.float32)


def _check_taylor_and_clearing():
  # _ModalitySliceCalibrator creates TaylorSeerState lazily inside its first update, so
  # TaylorSeerState.mark_step_begin() has not run at loop step 0 and its clock starts at -1.
  # Both _ts_state.current_step and ref.current therefore equal (step - 1) when step > 0.
  compute_steps = (0, 1, 2, 3, 4, 7)
  compared_steps = (5, 6, 8, 9)

  mine = mc._ModalitySliceCalibrator("ts", order=2)
  ref = _ReferenceTaylor(2)
  for step in range(10):
    if step > 0:
      mine.mark_step_begin()
      ref.begin()
    y = _quad_signal(step)
    if step in compute_steps:
      mine.update(y, step)
      ref.update(y)
    elif step in compared_steps:
      assert ref.curr[2] is not None and torch.linalg.vector_norm(ref.curr[2]) > 0.1
      torch.testing.assert_close(mine.approximate(torch.float32, step),
                                 ref.approximate(),
                                 rtol=1e-4,
                                 atol=1e-4)
    else:
      raise AssertionError(f"unhandled loop step {step}")

  for mode, order, alpha1, beta2 in (("ts_o1", 1, 0.8, 0.0), ("ts_o2", 2, 0.7, 0.4)):
    ids = torch.ones(4, dtype=torch.long)
    split = mc._Magi2ModalitySplitCalibrator(video_order=1,
                                             audio_mode=mode,
                                             audio_alpha1=alpha1,
                                             audio_beta2=beta2,
                                             num_steps=16)
    split.set_pending_modality_ids(ids)
    ref = _ReferenceTaylor(order)
    sensitive_steps = 0
    for step in range(10):
      if step > 0:
        split.mark_step_begin()
        ref.begin()
      y = _quad_signal(step).unsqueeze(0).repeat(4, 1)
      if step in compute_steps:
        split.update(y, name="p")
        ref.update(y[0])
      else:
        assert ref.curr[1] is not None and torch.linalg.vector_norm(ref.curr[1]) > 0.1
        expected = ref.formula(alpha1, beta2)
        if order == 2:
          assert ref.curr[2] is not None and torch.linalg.vector_norm(ref.curr[2]) > 0.1
        if not torch.allclose(expected, ref.formula(1.0, 0.0), rtol=1e-3, atol=1e-3):
          sensitive_steps += 1
        got = split.approximate("p")[0]
        torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)
    # Non-vacuity gate: alpha1/beta2 tuning must actually change the extrapolation output.
    assert sensitive_steps >= 2, (mode, sensitive_steps)

  mask = [1, 0, 0, 1, 0, 0]
  anchors = {0: torch.tensor([1.0, 2.0]), 3: torch.tensor([4.0, 8.0])}

  def replay(clear):
    st = TaylorSeerState(n_derivatives=1)
    out = []
    for step, compute in enumerate(mask):
      st.mark_step_begin()
      if compute:
        if clear and st.n_derivatives == 1:
          st.state["dY_current"][1] = None
        st.update(anchors[step])
        if clear:
          st.state["dY_prev"] = [None] * st.order
        out.append(None)
      else:
        out.append(st.approximate().clone())
    return out

  cleared, plain = replay(True), replay(False)
  for a, b in zip(cleared, plain):
    if a is None:
      assert b is None
    else:
      torch.testing.assert_close(a, b, rtol=0, atol=0)
  expected = {1: [1.0, 2.0], 2: [1.0, 2.0], 4: [5.0, 10.0], 5: [6.0, 12.0]}
  for step, values in expected.items():
    torch.testing.assert_close(cleared[step], torch.tensor(values))
  return "independent TS_O2 oracle, tuned formulas, and fixed order-1 manual-clear expectations pass"


def _check_modality_layouts():
  for ids in (torch.tensor([0, 0, 1, 2]), torch.tensor([0, 1, 0, 2])):
    split = mc._Magi2ModalitySplitCalibrator(video_order=1,
                                             audio_mode="ts_o1",
                                             audio_alpha1=0.8,
                                             text_mode="plain",
                                             num_steps=8)
    split.set_pending_modality_ids(ids)
    refs = {0: _ReferenceTaylor(1), 1: _ReferenceTaylor(1)}
    last_y = None
    for step in range(5):
      if step > 0:
        split.mark_step_begin()
        for ref in refs.values():
          ref.begin()
      if step < 4:
        last_y = (torch.tensor([[1.0, 2.0], [3.0, 5.0], [2.0, 4.0], [5.0, 7.0]]) +
                  torch.tensor([[0.2, 0.1], [0.5, 0.3], [0.3, 0.2], [0.7, 0.4]]) *
                  (step + 0.3 * step * step)).to(torch.bfloat16)
        split.update(last_y, name="p")
        for modality in (0, 1):
          mask = ids == modality
          refs[modality].update(last_y[mask].float())
    assert refs[0].curr[1] is not None and refs[1].curr[1] is not None
    got = split.approximate("p")
    # FP32 audio state computes in FP32 and rounds once to BF16 on output; compare
    # bitwise after the same single BF16 rounding so 0.8 vs 1.0 is still caught.
    assert not torch.allclose(refs[1].formula(0.8, 0.0).bfloat16(),
                              refs[1].formula(1.0, 0.0).bfloat16(),
                              rtol=1e-2,
                              atol=1e-2)
    torch.testing.assert_close(got[ids == 1], refs[1].formula(0.8, 0.0).bfloat16(), rtol=0, atol=0)
    # Native BF16 video slice uses unit coefficient alpha1=1.0 in BF16 arithmetic.
    torch.testing.assert_close(got[ids == 0].float(),
                               refs[0].formula(1.0, 0.0),
                               rtol=3e-2,
                               atol=0.15)
    # plain text mode returns the last full-compute anchor verbatim in original row order.
    assert torch.equal(got[ids == 2], last_y[ids == 2])
    trackers = split._get_trackers("p")
    assert trackers[0]._ts_state.state["dY_current"][0].dtype == torch.bfloat16
    assert trackers[1]._ts_state.state["dY_current"][0].dtype == torch.float32
  return "contiguous/non-contiguous order, active d1 formula checks, FP32 audio and native BF16 state pass"


def _make_block_class():

  class Block(nn.Module):

    def __init__(self, index):
      super().__init__()
      self.layer_idx = index
      self.attention = type("Attention", (), {
        "num_kv_heads": 4,
        "size": 1,
        "dim": 8,
        "_asym_kv_capture": None,
      })()

    def forward(self, hidden_states, ids, *args, **kwargs):
      h = hidden_states
      cached = kwargs.get("cached_video_kv")
      ids_f = ids.to(h.device, h.dtype).unsqueeze(-1)
      if cached is not None:
        k_vid, v_vid, _group = cached
        extra = k_vid.float().mean().to(h.dtype) * 0.2 + v_vid.float().mean().to(h.dtype) * 0.1
        return h * (1.08 + 0.01 * self.layer_idx) + ids_f * 0.04 + extra
      factor = 1.0 + 0.025 * (self.layer_idx + 1)
      return h * factor + ids_f * (0.03 * (self.layer_idx + 1)) + 0.07 * (self.layer_idx + 1)

  return Block


def _make_transformer_class():

  class ProbeTransformer(nn.Module):
    _prefetched_cache_step = None

    def __init__(self):
      super().__init__()
      self.blocks = nn.ModuleList([_Block(i) for i in range(6)])
      self.size = 1
      self.group = None
      self._expert_prefetch = type("Prefetch", (), {"heads": 1})()
      self.config = type("Cfg", (), {"num_stream": 4})()
      self.prefetch_dispatches = 0
      self.wrapper_types = []
      self.wrapper_contract = False

    def forward(self, hidden_states, ids, *args, **kwargs):
      self.wrapper_types.append(type(self.blocks[0]).__name__)
      if self._prefetched_cache_step is not None:
        self.prefetch_dispatches += 1
        (cached, ) = self.blocks
        self.wrapper_contract = all(
          hasattr(cached, attr)
          for attr in ("cache_prefix", "cache_context", "context_manager", "transformer"))
        return self._prefetched_cache_step(cached, hidden_states, ids, *args, **kwargs)
      for block in self.blocks:
        hidden_states = block(hidden_states, ids, *args, **kwargs)
      return hidden_states

  ProbeTransformer.__name__ = f"ProbeTransformer_{id(ProbeTransformer)}"
  return ProbeTransformer


def _mount_fixture(mask, *, audio_never_skip=False, order=1):
  torch.manual_seed(1234)
  t = _make_transformer_class()()
  cache_cfg = DBCacheConfig(num_inference_steps=len(mask),
                            Fn_compute_blocks=2,
                            Bn_compute_blocks=2,
                            max_warmup_steps=0,
                            residual_diff_threshold=0.2,
                            max_continuous_cached_steps=3,
                            enable_separate_cfg=False,
                            steps_computation_mask=list(mask),
                            steps_computation_policy="static")
  cal_cfg = TaylorSeerCalibratorConfig(taylorseer_order=order)
  adapter = BlockAdapter(transformer=t,
                         blocks=t.blocks,
                         forward_pattern=ForwardPattern.Pattern_3,
                         check_forward_pattern=False,
                         check_num_outputs=False,
                         has_separate_cfg=False)
  mounted = cache_dit.enable_cache(adapter,
                                   cache_config=cache_cfg,
                                   calibrator_config=cal_cfg,
                                   parallelism_config=None)
  mounted = mounted if mounted is not None else adapter
  cm = t._context_manager
  name = t._context_names[0]
  cm.set_context(name)
  cfg = CacheDitConfig(enabled=True,
                       Fn_compute_blocks=2,
                       Bn_compute_blocks=2,
                       max_warmup_steps=0,
                       residual_diff_threshold=0.2,
                       max_continuous_cached_steps=3,
                       enable_taylorseer=True,
                       taylorseer_order=order,
                       num_inference_steps=len(mask),
                       steps_computation_mask=list(mask),
                       steps_computation_policy="static",
                       modality_audio_calibrator="ts_o1",
                       modality_text_calibrator="plain",
                       audio_never_skip=audio_never_skip)
  mc.on_mount(t, cm, cfg, "cpu-probe")
  return t, mounted, cm, name


def _cleanup_mount(t, mounted, cm):
  mc.on_disable(t)
  cache_dit.disable_cache(mounted)
  assert t._prefetched_cache_step is None
  assert "get_calibrator" not in vars(cm)
  assert "can_cache" not in vars(cm)
  assert "set_Fn_buffer" not in vars(cm)


def _call_t(t, h, ids):
  return t(h, ids, None, 0, slice(None), slice(None), reuse=False)


def _check_prefetch_lifecycle():
  t, mounted, cm, name = _mount_fixture([1, 0, 0, 1], order=1)
  try:
    assert t._prefetched_cache_step is mc._prefetched_cache_step
    cal = cm.get_calibrator()[0]
    assert isinstance(cal, mc._Magi2ModalitySplitCalibrator)
    ctx = cm.get_context(name)
    assert ctx.calibrator is not cal
    stock_fn_calls = []
    orig_set_fn = cm.set_Fn_buffer

    def tracked_set_fn(*a, **kw):
      stock_fn_calls.append(1)
      return orig_set_fn(*a, **kw)

    mc._patch_cm_attr(t, cm, "set_Fn_buffer", tracked_set_fn)
    h = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]], dtype=torch.bfloat16)
    ids = torch.tensor([0, 1], dtype=torch.long)
    outputs = []
    for step in range(4):
      try:
        outputs.append(_call_t(t, h + 0.05 * step, ids))
      except Exception as exc:
        raise AssertionError(f"prefetch failed at probe_step={step}") from exc
    # Outside forward, cache-dit restores the original 6-block ModuleList.
    assert len(t.blocks) == 6 and all(isinstance(b, _Block) for b in t.blocks)
    assert all(torch.isfinite(o).all() for o in outputs)
    assert t.prefetch_dispatches == 4
    assert t.wrapper_types == ["CachedBlocks_Pattern_3_4_5"] * 4
    assert t.wrapper_contract and cm.get_context is not None
    assert stock_fn_calls == []
    assert ctx.cached_steps == [1, 2]
    assert torch.equal(cal._pending_ids, ids)
    tracked_states = [
      tr._ts_state for group in cal._trackers.values() for tr in group if tr._ts_state is not None
    ]
    assert tracked_states
    assert all(all(v is None for v in st.state["dY_prev"]) for st in tracked_states)
    assert all(any(v is not None for v in st.state["dY_current"]) for st in tracked_states)
    cached_steps_before = list(ctx.cached_steps)
    mc.release_cache_step_buffers(t)
    assert ctx.buffers == {}
    assert list(ctx.cached_steps) == cached_steps_before
    assert all(tr._ts_state is None for group in cal._trackers.values() for tr in group)
    assert cal._pending_ids is None
  finally:
    _cleanup_mount(t, mounted, cm)
  return "real Pattern_3_4_5: 4 prefetched dispatches, 2 hits, no stock Fn writes, release/disable clean"


def _cold_guard_present(cm):
  ctx = cm.get_context()
  return all((
    hasattr(cm, "has_stored_Bn_value"),
    hasattr(cm, "is_step_covered_by_mask"),
    hasattr(ctx, "has_stored_Bn_value"),
    hasattr(ctx, "mark_Bn_value_stored"),
  ))


def _check_cold_start():
  t, mounted, cm, name = _mount_fixture([0, 1], order=1)
  h = torch.ones((2, 4), dtype=torch.bfloat16)
  ids = torch.tensor([0, 1])
  try:
    guarded = _cold_guard_present(cm)
    try:
      _call_t(t, h, ids)
    except (AssertionError, AttributeError, RuntimeError) as exc:
      if guarded:
        raise AssertionError(
          f"guarded static cold start raised {type(exc).__name__}: {exc}") from exc
      return "CHANGED", (f"legacy cold-start can_cache=True then {type(exc).__name__} "
                         "on missing Taylor state")
    if not guarded:
      return "PASS", "unguarded build unexpectedly computed cold start safely"
    assert cm.get_context(name).cached_steps == []
    return "PASS", "static cold-start guard present: mask[0]=0 computes instead"
  finally:
    _cleanup_mount(t, mounted, cm)


def _check_past_mask():
  t, mounted, cm, name = _mount_fixture([1], order=1)
  try:
    cm.set_context(name)
    cm.mark_step_begin()
    h = torch.ones((2, 4), dtype=torch.bfloat16)
    cm.set_Bn_buffer(h, prefix="probe_Bn_residual")
    if hasattr(cm, "is_step_covered_by_mask"):
      assert cm.is_step_covered_by_mask()
    cm.mark_step_begin()
    assert cm.get_context(name).get_current_step() == 1
    decision = cm.can_cache(h)
    if not _cold_guard_present(cm):
      if decision is True:
        return "CHANGED", "legacy past-mask can_cache=True (mask length does not bound reuse)"
      return "PASS", "legacy build unexpectedly bounded static mask reuse"
    assert cm.is_step_covered_by_mask() is False
    assert decision is False
    return "PASS", "past-mask covered=False and prefetch dynamic fallback returns False"
  finally:
    _cleanup_mount(t, mounted, cm)


def _check_asym_wrappers():
  ctrl = mc._Magi2AsymCacheController(num_steps=4,
                                      steps_computation_mask=[1, 0, 0, 1],
                                      steps_computation_policy="static")
  assert [ctrl.should_capture_kv_on_step(i) for i in range(4)] == [True, True, False, False]
  old_env = {
    k: os.environ.get(k)
    for k in ("SGLANG_MAGI2_ASYM_KV_OFFLOAD", "SGLANG_MAGI2_ASYM_KV_MAX_GIB")
  }
  try:
    os.environ["SGLANG_MAGI2_ASYM_KV_OFFLOAD"] = "always"
    os.environ.pop("SGLANG_MAGI2_ASYM_KV_MAX_GIB", None)
    ids = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2])
    coords = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    ctrl.begin_forward(coords=coords,
                       modality=ids,
                       valid=8,
                       video_prefix_len=4,
                       count=8,
                       start=0,
                       perm=slice(None),
                       inv_perm=slice(None),
                       bands=torch.ones(3),
                       group=None,
                       size=1,
                       rank=0,
                       rope_fn=lambda c, b: (c, b))
    standalone_blocks = [_Block(2), _Block(3)]
    assert ctrl.resolve_kv_storage_mode(standalone_blocks,
                                        dtype=torch.bfloat16,
                                        device=torch.device("cpu")) == "cpu_offload"
    for blk in standalone_blocks:
      cap = ctrl.make_capture_fn(blk.layer_idx, 4)
      cap(torch.ones(1, 4, 4, 8), torch.ones(1, 4, 4, 8), 0, 4)
    assert ctrl.has_cached_kv_for(standalone_blocks)

    t, mounted, cm, name = _mount_fixture([1, 0, 1], audio_never_skip=True, order=1)
    try:
      t_ctrl = t._sglang_asym_cache_controller
      t_ctrl.begin_forward(coords=coords,
                           modality=ids,
                           valid=8,
                           video_prefix_len=4,
                           count=8,
                           start=0,
                           perm=slice(None),
                           inv_perm=slice(None),
                           bands=torch.ones(3),
                           group=None,
                           size=1,
                           rank=0,
                           rope_fn=lambda c, b: (c, b))
      for method in ("mark_step_begin", "can_cache", "set_Bn_buffer", "apply_cache"):
        assert method in vars(cm), method
      cm.set_context(name)
      cm.mark_step_begin()
      cm.mark_step_begin()
      assert cm.get_context(name).get_current_transformer_step() == 1
      assert t_ctrl.current_step == 1

      h = (torch.arange(32, dtype=torch.float32).reshape(8, 4) / 50 + 1).bfloat16()
      prefix = "probe_Bn_residual"
      cm.set_Bn_buffer(torch.ones_like(h), prefix=prefix)
      t_ctrl._kv_mode = "gpu"
      t_ctrl._kv_by_block.clear()
      mn_blocks = tuple(t.blocks)[2:4]
      saved_kv = {}
      for blk in mn_blocks:
        cap = t_ctrl.make_capture_fn(blk.layer_idx, 4)
        k = torch.ones(1, 4, 4, 8, dtype=torch.bfloat16) * (blk.layer_idx + 1)
        v = torch.ones(1, 4, 4, 8, dtype=torch.bfloat16) * 0.5
        cap(k, v, 0, 4)
        saved_kv[blk.layer_idx] = (k.clone(), v.clone())
      assert t_ctrl.has_cached_kv_for(mn_blocks)
      got, enc = cm.apply_cache(h, prefix=prefix)
      assert enc is None
      expected = h + 1
      ids_nv = ids[4:]
      ref = h[4:].clone()
      for blk in mn_blocks:
        k_vid, v_vid = saved_kv[blk.layer_idx]
        ref = blk(ref,
                  ids_nv, (torch.ones_like(ids_nv), torch.ones_like(ids_nv)),
                  None,
                  slice(None),
                  slice(None),
                  cached_video_kv=(k_vid, v_vid, None))
      expected[4:] = ref
      torch.testing.assert_close(got, expected, rtol=0, atol=0)
      assert t_ctrl._kv_by_block == {}

      mc.on_refresh(t,
                    cm,
                    num_inference_steps=5,
                    steps_computation_mask=[1, 1, 0, 0, 1],
                    steps_computation_policy="static")
      cal = cm._sglang_modality_calibrator
      assert cal.num_steps == 5 and cal.current_step == -1
      assert t_ctrl._num_steps == 5 and t_ctrl.current_step == -1
    finally:
      _cleanup_mount(t, mounted, cm)
      for method in ("mark_step_begin", "can_cache", "set_Bn_buffer", "apply_cache"):
        bound = getattr(cm, method)
        assert getattr(bound, "__func__", None) is getattr(CachedContextManager, method)

    ctrl.clear_kv()
    os.environ["SGLANG_MAGI2_ASYM_KV_OFFLOAD"] = "off"
    os.environ["SGLANG_MAGI2_ASYM_KV_MAX_GIB"] = "0.0000001"
    assert ctrl.resolve_kv_storage_mode(standalone_blocks,
                                        dtype=torch.bfloat16,
                                        device=torch.device("cpu")) == "disabled"
    assert ctrl._kv_by_block == {}
  finally:
    for key, value in old_env.items():
      if value is None:
        os.environ.pop(key, None)
      else:
        os.environ[key] = value
  return "CPU KV storage/replay/splice, real CM wrappers, refresh, LIFO disable and budget guards pass"


def _check_exception_rollback():
  t, mounted, cm, name = _mount_fixture([1, 0, 1], order=1)
  try:
    cal = cm.get_calibrator()[0]
    try:
      from cache_dit.caching.cache_contexts._pass_snapshot import run_v1_forward_with_snapshot
    except ImportError:
      cm.mark_step_begin()
      cm.set_Bn_buffer(torch.ones((2, 4)), prefix="snap_probe")
      ctx = cm.get_context(name)
      assert ctx.transformer_executed_steps == 1 and cal.current_step == 0
      return "CHANGED", "no pass snapshot module; context and external calibrator both stay advanced"

    def failing(h):
      cm.mark_step_begin()
      cm.set_Bn_buffer(torch.ones_like(h), prefix="snap_probe")
      raise RuntimeError("injected failure after state update")

    try:
      run_v1_forward_with_snapshot(cm, name, failing, torch.ones((2, 4)))
    except RuntimeError as exc:
      assert str(exc) == "injected failure after state update"
    ctx = cm.get_context(name)
    partial = (ctx.transformer_executed_steps == 0 and cal.current_step == 0
               and any(tr._ts_state is not None for g in cal._trackers.values() for tr in g))
    assert partial, (ctx.transformer_executed_steps, cal.current_step)
    return "CHANGED", "partial rollback: context counters restored to 0, external calibrator stays at step 0"
  finally:
    _cleanup_mount(t, mounted, cm)


def _check_missing_ids_fallback():
  split = mc._Magi2ModalitySplitCalibrator(video_order=1, audio_mode="ts_o1")
  split.mark_step_begin()
  y = torch.ones((4, 2), dtype=torch.bfloat16)
  split.update(y, name="p")
  assert split._vid_end == 4 and split._non_contiguous_masks is None
  trackers = split._get_trackers("p")
  assert trackers[0]._ts_state is not None
  assert trackers[1]._ts_state is None and trackers[2]._ts_state is None
  assert split.approximate("p").shape == y.shape
  return "without modality ids the current code intentionally treats all rows as video"


def _check_sglang_highlevel_lifecycle():
  # Uses the real SGLang entrypoints so extension prepare/on_mount/on_refresh/on_disable
  # are all exercised through cache_dit_integration, with taylorseer_order=2 so the
  # _prefetched_cache_step override is disabled and the pre-hook is the only writer
  # of cal._pending_ids before each forward.
  transformer_cls = _make_transformer_class()
  transformer_cls.__name__ = "Magi2BaseDiT"
  transformer_cls.__qualname__ = "Magi2BaseDiT"
  t = transformer_cls()
  registry_supported = (BlockAdapterRegister.is_supported(t) if hasattr(
    BlockAdapterRegister, "is_supported") else None)
  if registry_supported is not None:
    assert registry_supported is False

  mask = [1, 1, 0, 1]
  cfg = CacheDitConfig(enabled=True,
                       Fn_compute_blocks=2,
                       Bn_compute_blocks=2,
                       max_warmup_steps=0,
                       residual_diff_threshold=0.2,
                       max_continuous_cached_steps=3,
                       enable_taylorseer=True,
                       taylorseer_order=2,
                       num_inference_steps=len(mask),
                       steps_computation_mask=list(mask),
                       steps_computation_policy="static",
                       modality_audio_calibrator="ts_o1",
                       modality_text_calibrator="plain",
                       audio_never_skip=False)
  # Pure prepare() contract checks: modality mode validation and size>1 group fallback.
  assert mc.prepare(t, cfg, None) is None
  assert mc.prepare(t, cfg, "explicit-group") == "explicit-group"
  t_small = transformer_cls()
  t_small.size = 2
  t_small.group = "model-sp-group"
  assert mc.prepare(t_small, cfg, None) == "model-sp-group"
  bad_cfg = dataclasses.replace(cfg, modality_audio_calibrator="not_a_mode")
  try:
    mc.prepare(t, bad_cfg, None)
  except ValueError:
    pass
  else:
    raise AssertionError("prepare accepted an invalid modality_audio_calibrator")

  cm = None
  mounted = False
  ci.enable_cache_on_transformer(t, cfg, model_name="magi2-base-cpu-probe", has_separate_cfg=False)
  mounted = True
  try:
    cm = t._context_manager
    assert t._sglang_cache_dit_adapter is not None
    assert len(t.blocks) == 6 and all(isinstance(b, _Block) for b in t.blocks)
    assert t._prefetched_cache_step is None
    cal = cm._sglang_modality_calibrator
    assert isinstance(cal, mc._Magi2ModalitySplitCalibrator)
    h = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]], dtype=torch.bfloat16)
    ids = torch.tensor([0, 1], dtype=torch.long)
    for step in range(4):
      cal._pending_ids = None
      out = _call_t(t, h + 0.03 * step, ids)
      # After the first forward binds cached_context on cm, get_calibrator() must
      # also return the mounted modality calibrator (and the unmounted one otherwise).
      assert cm.get_calibrator()[0] is cal
      assert torch.is_tensor(out) and torch.isfinite(out).all()
      assert cal._pending_ids is not None and torch.equal(cal._pending_ids, ids), (
        f"non-prefetch pre-hook did not capture modality ids at step {step}")
    assert len(t.blocks) == 6 and all(isinstance(b, _Block) for b in t.blocks)

    ci.refresh_context_on_transformer(t,
                                      num_inference_steps=6,
                                      steps_computation_mask=[1, 1, 0, 0, 1, 1],
                                      steps_computation_policy="static")
    assert cal.num_steps == 6 and cal.current_step == -1
  finally:
    if mounted:
      ci.disable_cache_on_transformer(t)
  assert t._prefetched_cache_step is None
  assert not hasattr(t, "_sglang_cache_dit_modality_hook")
  assert not hasattr(t, "_sglang_magi2_cm_patches")
  assert "get_calibrator" not in vars(cm)
  assert "mark_step_begin" not in vars(cm)
  reg_str = "N/A" if registry_supported is None else str(registry_supported)
  return (f"SGLang enable/refresh/disable PASS; non-prefetch pre-hook captures ids on all 4 steps; "
          f"prepare guards PASS; BlockAdapterRegister.is_supported={reg_str}")


def main():
  """Run all probes and return 0 only when actual statuses match --expect."""
  global CLI, torch, nn, cache_dit, BlockAdapter, BlockAdapterRegister
  global DBCacheConfig, ForwardPattern, TaylorSeerCalibratorConfig
  global CachedBlocks_Pattern_3_4_5, CachedBlocks_Pattern_Base
  global CachedContext, CachedContextManager, TaylorSeerState
  global mc, CacheDitConfig, ci, _Block

  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--sglang", required=True)
  ap.add_argument("--label", required=True)
  ap.add_argument("--expect", required=True, choices=("modern", "legacy"))
  ap.add_argument("--expect-root", required=True)
  ap.add_argument("--json-out")
  CLI = ap.parse_args()
  sys.path.insert(0, os.path.join(CLI.sglang, "python"))

  try:
    import torch as torch_mod
    from torch import nn as nn_mod
    import cache_dit as cache_dit_mod
    from cache_dit import BlockAdapter as BA
    from cache_dit import DBCacheConfig as DBC, ForwardPattern as FP
    from cache_dit import TaylorSeerCalibratorConfig as TCC
    from cache_dit.caching.cache_blocks.pattern_3_4_5 import CachedBlocks_Pattern_3_4_5 as CB345
    from cache_dit.caching.cache_blocks.pattern_base import CachedBlocks_Pattern_Base as CBB
    from cache_dit.caching.cache_contexts.cache_context import CachedContext as CC
    from cache_dit.caching.cache_contexts.cache_manager import CachedContextManager as CCM
    from cache_dit.caching.cache_contexts.calibrators.taylorseer import TaylorSeerState as TS
    from sglang.multimodal_gen.runtime.cache import magi2_cache as mc_mod
    from sglang.multimodal_gen.runtime.cache import cache_dit_integration as ci_mod
    from sglang.multimodal_gen.runtime.cache.cache_dit_integration import CacheDitConfig as CDC

    torch, nn, cache_dit = torch_mod, nn_mod, cache_dit_mod
    BlockAdapter, BlockAdapterRegister = BA, ci_mod.BlockAdapterRegister
    DBCacheConfig, ForwardPattern = DBC, FP
    TaylorSeerCalibratorConfig = TCC
    CachedBlocks_Pattern_3_4_5 = CB345
    CachedBlocks_Pattern_Base = CBB
    CachedContext, CachedContextManager, TaylorSeerState = CC, CCM, TS
    mc, CacheDitConfig, ci = mc_mod, CDC, ci_mod
    _Block = _make_block_class()
  except Exception:  # noqa: BLE001 - write machine-readable import failure
    _emit("environment_and_source_resolution", "FAIL", traceback.format_exc())
    results.extend({
      "check": name,
      "status": "NOT_RUN",
      "expected_status": EXPECTED[CLI.expect][name],
      "mismatch": True,
      "detail": "skipped because imports failed",
    } for name in CHECK_NAMES if name != "environment_and_source_resolution")
  else:
    checks = (
      ("environment_and_source_resolution", _check_env),
      ("api_and_private_state_surface", _check_api_surface),
      ("taylor_formulas_and_private_clearing", _check_taylor_and_clearing),
      ("modality_split_layout_dtype", _check_modality_layouts),
      ("prefetch_real_pattern3_and_lifecycle", _check_prefetch_lifecycle),
      ("static_scm_cold_start", _check_cold_start),
      ("static_scm_past_mask", _check_past_mask),
      ("asym_cpu_and_real_manager_wrappers", _check_asym_wrappers),
      ("exception_external_calibrator_rollback", _check_exception_rollback),
      ("missing_modality_ids_fallback", _check_missing_ids_fallback),
      ("sglang_highlevel_lifecycle", _check_sglang_highlevel_lifecycle),
    )
    for public_name, check in checks:
      _run_check(public_name, check)

  counts = {
    s: sum(r["status"] == s for r in results)
    for s in ("PASS", "CHANGED", "FAIL", "NOT_RUN")
  }
  mismatches = sum(r["mismatch"] for r in results)
  summary = {
    "label": CLI.label,
    "expect": CLI.expect,
    "python": sys.executable,
    "reported_version": getattr(cache_dit, "__version__", "unavailable"),
    "cache_dit_file": getattr(cache_dit, "__file__", None),
    "magi2_cache_file": getattr(mc, "__file__", None),
    "torch_version": getattr(torch, "__version__", None),
    "cuda_initialized": bool(torch.cuda.is_initialized()) if torch is not None else None,
    "counts": counts,
    "mismatches": mismatches,
    "results": results,
  }
  if CLI.json_out:
    out_path = os.path.abspath(CLI.json_out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
      json.dump(summary, fh, indent=2, ensure_ascii=False)
  print(json.dumps({"label": CLI.label, "counts": counts, "mismatches": mismatches}))
  return 1 if counts["FAIL"] or mismatches else 0


if __name__ == "__main__":
  raise SystemExit(main())
