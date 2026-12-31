#!/usr/bin/env python
"""CPU contract probe for vLLM-Omni's Cache-DiT integration against real cache-dit.

Usage:
  PYTHONPATH=<cache-dit>/src CUDA_VISIBLE_DEVICES="" <python> probe_vllm_omni.py \
    --label main --expect-root <cache-dit>/src/cache_dit \
    [--repo <vllm-omni-checkout>] [--json-out result.json]

This is an import/contract-level probe, not a vLLM runtime end-to-end check: it verifies
that every cache-dit symbol vLLM-Omni imports (public top-level names plus the private
``cache_dit.caching.*`` names from ``backend.py`` / ``config.py`` / ``model_specific.py``)
resolves on the target revision, that the call faces vLLM-Omni actually uses still accept
its keyword arguments, and that the private state contract (``_context_manager`` /
``_context_names`` / ``_is_cached`` / ``ContextNotExistError`` / context cache-config
write-back) holds on a synthetic CPU pipeline. Pass ``--repo`` to additionally resolve
every cache-dit import binding found in that vLLM-Omni checkout against the live target.

The probe exits 1 on any FAIL.
"""

import argparse
import ast
import importlib
import inspect
import json
import os
import sys
import traceback

# Force CPU-only execution even if the caller forgot CUDA_VISIBLE_DEVICES or runs --help.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("CACHE_DIT_ENABLE_LOGGERS_SUPPRESS", "1")

results = []
torch = nn = cache_dit = None
BlockAdapter = DBCacheConfig = ForwardPattern = ParamsModifier = None
CalibratorConfig = TaylorSeerCalibratorConfig = None
FakeDiffusionPipeline = CachedAdapter = None
CachedBlocks_Pattern_0_1_2 = CachedBlocks_Pattern_3_4_5 = None
BasicCacheConfig = CachedContextManager = ContextNotExistError = None
CLI = None
_ProbeTransformer = None

PUBLIC_SYMBOLS = (
  "BlockAdapter",
  "DBCacheConfig",
  "ForwardPattern",
  "ParamsModifier",
  "CalibratorConfig",
  "TaylorSeerCalibratorConfig",
)

PRIVATE_SYMBOLS = (
  ("cache_dit.caching.block_adapters", "FakeDiffusionPipeline"),
  ("cache_dit.caching.cache_adapters.cache_adapter", "CachedAdapter"),
  ("cache_dit.caching.cache_blocks.pattern_0_1_2", "CachedBlocks_Pattern_0_1_2"),
  ("cache_dit.caching.cache_blocks.pattern_3_4_5", "CachedBlocks_Pattern_3_4_5"),
  ("cache_dit.caching.cache_contexts", "BasicCacheConfig"),
  ("cache_dit.caching.cache_contexts.cache_manager", "CachedContextManager"),
  ("cache_dit.caching.cache_contexts.cache_manager", "ContextNotExistError"),
)


def _emit(check, status, detail):
  results.append({"check": check, "status": status, "detail": str(detail)})
  print(f"[{status:7s}] {check}: {detail}")


def _run_check(check, fn):
  try:
    out = fn()
    if isinstance(out, tuple):
      status, detail = out
    else:
      status, detail = "PASS", out
  except Exception:  # noqa: BLE001 - failures are probe evidence
    status, detail = "FAIL", traceback.format_exc(limit=12)
  _emit(check, status, detail)


def _make_toy_classes():
  # Built lazily so the module imports cleanly even before torch is resolved in main().
  class Block(nn.Module):

    def forward(self, hidden_states, encoder_hidden_states):
      return hidden_states + 1, encoder_hidden_states

  class ProbeTransformer(nn.Module):
    # Mirrors the generic single-transformer DiT vLLM-Omni enables Cache-DiT on: one
    # ModuleList stack, Pattern_1 style forward returning a 1-tuple.
    wrapper_kinds = []

    def __init__(self, n=4):
      super().__init__()
      self.transformer_blocks = nn.ModuleList([Block() for _ in range(n)])

    def forward(self, hidden_states, encoder_hidden_states=None, **kwargs):
      for block in self.transformer_blocks:
        if hasattr(block, "cache_context") and hasattr(block, "context_manager"):
          ProbeTransformer.wrapper_kinds.append(type(block).__name__)
        hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states)
      return (hidden_states, )

  return ProbeTransformer


def _build_adapter(residual_diff_threshold=1e9):
  from cache_dit import BlockAdapter, DBCacheConfig, ForwardPattern

  transformer = _ProbeTransformer()
  config = DBCacheConfig(num_inference_steps=4,
                         Fn_compute_blocks=1,
                         Bn_compute_blocks=0,
                         max_warmup_steps=0,
                         residual_diff_threshold=residual_diff_threshold)
  adapter = BlockAdapter(transformer=transformer,
                         blocks=[transformer.transformer_blocks],
                         forward_pattern=[ForwardPattern.Pattern_1],
                         check_forward_pattern=False)
  return adapter, transformer, config


def _run_denoise_loop(transformer, steps=4):
  from cache_dit import BlockAdapter

  assert BlockAdapter.is_cached(transformer)
  manager = transformer._context_manager
  manager.set_context(transformer._context_names[0])
  hidden = torch.ones((2, 3))
  encoder = torch.ones((2, 3))
  outputs = []
  for step in range(steps):
    manager.mark_step_begin()
    outputs.append(transformer(hidden + 0.01 * step, encoder))
  stats = cache_dit.summary(transformer, details=False, logging=False)
  hits = sum(len(getattr(s, "cached_steps", None) or ()) for s in stats)
  assert len(stats) > 1, f"summary returned {len(stats)} entries; never assume a single one"
  tensors = [t for out in outputs for t in (out if isinstance(out, tuple) else (out, ))]
  assert tensors and all(torch.isfinite(t).all() for t in tensors)
  return stats, hits


def _cleanup(adapter):
  cache_dit.disable_cache(adapter)
  pipe_cls = type(adapter.pipe)
  if "_is_cached" in vars(pipe_cls):
    del pipe_cls._is_cached


def _check_environment():
  from cache_dit import BlockAdapter

  real_cd = os.path.realpath(cache_dit.__file__)
  expect_root = os.path.realpath(CLI.expect_root)
  assert real_cd.startswith(expect_root + os.sep), (real_cd, expect_root)
  assert not torch.cuda.is_initialized()
  # is_cached is the exact face vLLM-Omni's backend.py uses before every lifecycle call.
  assert callable(BlockAdapter.is_cached)
  return (f"cache_dit.__file__ under --expect-root; version={cache_dit.__version__}; "
          f"torch={torch.__version__}; cuda_initialized=False")


def _check_import_face_public():
  from cache_dit import CalibratorConfig as CC
  from cache_dit import BlockAdapter as BA
  from cache_dit import DBCacheConfig as DBC
  from cache_dit import ForwardPattern as FP
  from cache_dit import ParamsModifier as PM
  from cache_dit import TaylorSeerCalibratorConfig as TCC

  resolved = {
    "BlockAdapter": BA,
    "DBCacheConfig": DBC,
    "ForwardPattern": FP,
    "ParamsModifier": PM,
    "CalibratorConfig": CC,
    "TaylorSeerCalibratorConfig": TCC,
  }
  assert tuple(resolved) == PUBLIC_SYMBOLS
  for name, obj in resolved.items():
    assert obj is not None, name
  globals().update(resolved)
  return f"{len(resolved)} top-level symbols importable: {', '.join(resolved)}"


def _check_import_face_private():
  resolved = {}
  for module_name, symbol in PRIVATE_SYMBOLS:
    module = importlib.import_module(module_name)
    obj = getattr(module, symbol)
    assert obj is not None, f"{module_name}.{symbol}"
    resolved[f"{module_name.split('.')[-1]}.{symbol}"] = obj
  globals().update({
    "FakeDiffusionPipeline":
    importlib.import_module("cache_dit.caching.block_adapters").FakeDiffusionPipeline,
    "CachedAdapter":
    importlib.import_module("cache_dit.caching.cache_adapters.cache_adapter").CachedAdapter,
    "CachedBlocks_Pattern_0_1_2":
    importlib.import_module(
      "cache_dit.caching.cache_blocks.pattern_0_1_2").CachedBlocks_Pattern_0_1_2,
    "CachedBlocks_Pattern_3_4_5":
    importlib.import_module(
      "cache_dit.caching.cache_blocks.pattern_3_4_5").CachedBlocks_Pattern_3_4_5,
    "BasicCacheConfig":
    importlib.import_module("cache_dit.caching.cache_contexts").BasicCacheConfig,
    "CachedContextManager":
    importlib.import_module("cache_dit.caching.cache_contexts.cache_manager").CachedContextManager,
    "ContextNotExistError":
    importlib.import_module("cache_dit.caching.cache_contexts.cache_manager").ContextNotExistError,
  })
  return f"{len(resolved)} private caching symbols importable (backend/config/model_specific face)"


def _check_static_call_contract():
  # vLLM-Omni backend.py call faces: summary(details=, logging=), steps_mask(mask_policy=,
  # total_steps=), enable_cache(cache_config=, calibrator_config=), disable_cache(target).
  for fn_name, kwargs in (
    ("summary", ("details", "logging")),
    ("steps_mask", ("mask_policy", "total_steps")),
    ("enable_cache", ("cache_config", "calibrator_config")),
  ):
    params = inspect.signature(getattr(cache_dit, fn_name)).parameters
    missing = [kw for kw in kwargs if kw not in params]
    assert not missing, f"cache_dit.{fn_name} lost kwargs {missing}"
  assert callable(cache_dit.disable_cache)
  assert callable(cache_dit.refresh_context)

  # vLLM-Omni calls DBCacheConfig().reset(...) with exactly these six keys (backend.py).
  reset_params = inspect.signature(DBCacheConfig.reset).parameters
  assert any(kind is inspect.Parameter.VAR_KEYWORD
             for kind in (p.kind for p in reset_params.values())), "reset(**kwargs) gone"
  reset = DBCacheConfig().reset(num_inference_steps=6,
                                enable_separate_cfg=False,
                                steps_computation_mask=[1, 0, 0, 1],
                                steps_computation_policy="static",
                                force_refresh_step_hint=None,
                                force_refresh_step_policy="once")
  assert reset.num_inference_steps == 6 and reset.steps_computation_policy == "static"
  assert reset.steps_computation_mask == [1, 0, 0, 1]

  # Custom adapter / blocks / manager subclassing faces used by model_specific.py.
  for name in ("apply", "check_context_kwargs", "modify_context_params", "apply_stats_hooks",
               "apply_params_hooks"):
    assert callable(getattr(CachedAdapter, name, None)), f"CachedAdapter.{name}"
  manager_params = inspect.signature(CachedContextManager.__init__).parameters
  for name in ("name", "persistent_context"):
    assert name in manager_params, f"CachedContextManager.__init__ lost {name}"
  for name in ("reset_context", "enter_context", "get_context"):
    assert callable(getattr(CachedContextManager, name, None)), name
  blocks_params = inspect.signature(CachedBlocks_Pattern_3_4_5.__init__).parameters
  for name in ("transformer", "forward_pattern", "check_forward_pattern", "check_num_outputs"):
    assert name in blocks_params, f"CachedBlocks_Pattern_3_4_5.__init__ lost {name}"
  assert callable(BasicCacheConfig.update)
  assert callable(BlockAdapter.assert_normalized)
  return "summary/steps_mask/enable_cache kwargs, DBCacheConfig().reset(6 keys), subclass faces ok"


def _check_dynamic_call_contract():
  # refresh_context is **kwargs-shaped, so its face is verified with real calls, including
  # the cache_config= form vLLM-Omni uses for SCM masks and separate-CFG switches.
  mask = cache_dit.steps_mask(mask_policy="fast", total_steps=6)
  assert isinstance(mask, list) and len(mask) == 6
  adapter, transformer, _ = _build_adapter()
  cache_dit.enable_cache(adapter, cache_config=DBCacheConfig(num_inference_steps=4))
  try:
    cache_dit.refresh_context(transformer, num_inference_steps=8, verbose=False)
    cache_dit.refresh_context(transformer,
                              cache_config=DBCacheConfig().reset(num_inference_steps=6,
                                                                 steps_computation_mask=mask,
                                                                 steps_computation_policy="static"),
                              verbose=False)
  finally:
    _cleanup(adapter)
  return f"steps_mask(fast,6)={mask}; refresh_context(num_inference_steps=|cache_config=|verbose=) ok"


def _check_enable_lifecycle():
  adapter, transformer, config = _build_adapter()
  try:
    returned = cache_dit.enable_cache(adapter, cache_config=config, calibrator_config=None)
    assert returned is adapter, "enable_cache must hand back the adapter vLLM-Omni disables with"
    assert isinstance(adapter.pipe, FakeDiffusionPipeline), type(adapter.pipe)
    pipe_cls = type(adapter.pipe)
    assert "_is_cached" in vars(pipe_cls), "pipe class marker _is_cached missing"
    assert BlockAdapter.is_cached(transformer)
    assert hasattr(transformer, "_context_manager") and hasattr(transformer, "_context_names")
    assert isinstance(transformer._context_names, (list, tuple))

    stats, hits = _run_denoise_loop(transformer)
    assert hits > 0, ("no cache hits on rdt=1e9 positive control; caching did not engage")
    assert all(hasattr(s, "cached_steps") for s in stats)
    assert _ProbeTransformer.wrapper_kinds, "no CachedBlocks wrapper observed during forward"
    assert all(kind.startswith("CachedBlocks_") for kind in _ProbeTransformer.wrapper_kinds)

    manager = transformer._context_manager
    context = manager.get_context(transformer._context_names[0])
    try:
      manager.get_context("vllm-omni-probe-bogus-context")
    except ContextNotExistError:
      pass
    else:
      raise AssertionError("get_context accepted an unknown context name")
    # backend.py::_clear_steps_computation_mask mutates these two fields directly.
    context.cache_config.steps_computation_mask = None
    context.cache_config.steps_computation_policy = "dynamic"

    # QwenImage21CachedBlocks contract: set_context(self.cache_context) on the wrapper's
    # duck-typed context manager, with ContextNotExistError for unknown names.
    for block in transformer.transformer_blocks:
      if hasattr(block, "cache_context"):
        block.context_manager.set_context(block.cache_context)
        break
  finally:
    _ProbeTransformer.wrapper_kinds.clear()
    _cleanup(adapter)
  assert not BlockAdapter.is_cached(transformer)
  assert not hasattr(transformer, "_context_manager")
  assert getattr(transformer, "_is_cached", None) is None
  return (f"enable->FakeDiffusionPipeline->hits(rdt=1e9, {hits} cached steps)->context write-back"
          "->disable(original adapter) all hold")


def _check_custom_adapter_apply():
  # vLLM-Omni's custom enablers call ``adapter_cls.apply(cache_target, cache_config=...,
  # calibrator_config=...)`` directly (backend.py::enable_cache_for_dit).
  adapter, transformer, config = _build_adapter()
  try:
    returned = CachedAdapter.apply(adapter, cache_config=config, calibrator_config=None)
    assert returned is adapter
    assert BlockAdapter.is_cached(transformer)
    _, hits = _run_denoise_loop(transformer)
    assert hits > 0, "CachedAdapter.apply path did not engage caching on the positive control"
  finally:
    _ProbeTransformer.wrapper_kinds.clear()
    _cleanup(adapter)
  return f"CachedAdapter.apply(cache_config=, calibrator_config=) engages cache ({hits} cached steps)"


def _check_reenable_after_marker_cleanup():
  # backend.py::_maybe_build_block_adapter deletes the shared pipe-class ``_is_cached``
  # marker before enabling, because cache-dit marks FakeDiffusionPipeline per class.
  adapter, transformer, config = _build_adapter()
  cache_dit.enable_cache(adapter, cache_config=config)
  _cleanup(adapter)
  from cache_dit import TaylorSeerCalibratorConfig

  adapter, transformer, config = _build_adapter()
  try:
    pipe_cls = type(adapter.pipe)
    if "_is_cached" in vars(pipe_cls):
      del pipe_cls._is_cached
    cache_dit.enable_cache(adapter,
                           cache_config=config,
                           calibrator_config=TaylorSeerCalibratorConfig(taylorseer_order=1))
    assert BlockAdapter.is_cached(transformer)
    _, hits = _run_denoise_loop(transformer)
    assert hits > 0, "re-enable after marker cleanup did not engage caching"
  finally:
    _ProbeTransformer.wrapper_kinds.clear()
    _cleanup(adapter)
  return f"disable -> del pipe-class _is_cached -> enable(+TaylorSeer) re-engages ({hits} cached steps)"


def _collect_repo_bindings(repo):
  package = os.path.join(repo, "vllm_omni")
  if not os.path.isdir(package):
    raise FileNotFoundError(f"no vllm_omni package under {repo}")
  bindings = set()
  for dirpath, dirnames, filenames in os.walk(package):
    dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__")]
    for filename in filenames:
      if not filename.endswith(".py"):
        continue
      path = os.path.join(dirpath, filename)
      with open(path, "r", encoding="utf-8", errors="replace") as fh:
        try:
          tree = ast.parse(fh.read())
        except SyntaxError:
          continue
      for node in ast.walk(tree):
        if isinstance(node,
                      ast.ImportFrom) and node.module and (node.module == "cache_dit"
                                                           or node.module.startswith("cache_dit.")):
          for alias in node.names:
            bindings.add((node.module, alias.name))
        elif isinstance(node, ast.Import):
          for alias in node.names:
            if alias.name == "cache_dit" or alias.name.startswith("cache_dit."):
              bindings.add((alias.name, ""))
  return bindings


def _check_repo_import_resolution():
  if not CLI.repo:
    return "SKIPPED", "--repo not provided; probe ran cache-dit-side checks only"
  bindings = _collect_repo_bindings(CLI.repo)
  assert bindings, f"no cache_dit import bindings found under {CLI.repo}"
  missing = []
  for module_name, symbol in sorted(bindings):
    try:
      module = importlib.import_module(module_name)
    except ImportError as exc:
      missing.append(f"{module_name} ({exc})")
      continue
    if symbol and getattr(module, symbol, None) is None:
      missing.append(f"{module_name}.{symbol}")
  assert not missing, f"vLLM-Omni imports unresolvable on this cache-dit: {missing}"
  return (f"{len(bindings)} distinct import bindings from --repo resolve against this "
          f"cache-dit ({cache_dit.__version__})")


CHECKS = (
  ("environment_and_source_resolution", _check_environment),
  ("import_face_public", _check_import_face_public),
  ("import_face_private", _check_import_face_private),
  ("static_call_contract", _check_static_call_contract),
  ("dynamic_call_contract", _check_dynamic_call_contract),
  ("enable_lifecycle_private_attrs", _check_enable_lifecycle),
  ("custom_adapter_apply_path", _check_custom_adapter_apply),
  ("reenable_after_marker_cleanup", _check_reenable_after_marker_cleanup),
  ("repo_import_resolution", _check_repo_import_resolution),
)


def main():
  """Run all probes and return 0 only when every check passes."""
  global CLI, torch, nn, cache_dit
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--label", required=True)
  ap.add_argument("--expect-root", required=True)
  ap.add_argument("--repo")
  ap.add_argument("--json-out")
  CLI = ap.parse_args()

  try:
    import torch as torch_mod
    from torch import nn as nn_mod
    import cache_dit as cache_dit_mod
    torch, nn, cache_dit = torch_mod, nn_mod, cache_dit_mod
    global _ProbeTransformer
    _ProbeTransformer = _make_toy_classes()
  except Exception:  # noqa: BLE001 - write machine-readable import failure
    _emit("environment_and_source_resolution", "FAIL", traceback.format_exc())
    results.extend({
      "check": name,
      "status": "FAIL",
      "detail": "skipped because imports failed",
    } for name, _ in CHECKS if name != "environment_and_source_resolution")
  else:
    for name, check in CHECKS:
      _run_check(name, check)

  counts = {
    status: sum(r["status"] == status for r in results)
    for status in ("PASS", "FAIL", "SKIPPED")
  }
  summary = {
    "label": CLI.label,
    "python": sys.executable,
    "cache_dit_file": getattr(cache_dit, "__file__", None),
    "reported_version": getattr(cache_dit, "__version__", "unavailable"),
    "torch_version": getattr(torch, "__version__", None),
    "cuda_initialized": bool(torch.cuda.is_initialized()) if torch is not None else None,
    "repo": CLI.repo,
    "counts": counts,
    "results": results,
  }
  if CLI.json_out:
    out_path = os.path.abspath(CLI.json_out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
      json.dump(summary, fh, indent=2, ensure_ascii=False)
  print(json.dumps({"label": CLI.label, "counts": counts}))
  return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
  raise SystemExit(main())
