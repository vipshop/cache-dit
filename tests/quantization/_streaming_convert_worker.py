"""Worker for streaming-conversion tests (torchrun TP1/TP2, spy, faults, parity)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import traceback

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
  sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))


class ConversionSpy:
  """Wrap safe_open and forbid materialization helpers during conversion."""

  def __init__(self, source_root: Path) -> None:
    self.source_root = source_root.resolve()
    self.stats = {
      "safe_open_calls": 0,
      "get_slice_calls": 0,
      "get_tensor_calls": 0,
      "source_get_tensor_violations": [],
      "forbidden_calls": [],
    }
    self._originals = {}
    self._original_safe_open = None

  def _source_path(self, path: str) -> bool:
    resolved = Path(path).resolve()
    try:
      relative = resolved.relative_to(self.source_root)
    except ValueError:
      return False
    return "cache_dit_quant" not in relative.parts

  def __enter__(self) -> "ConversionSpy":
    import safetensors
    import safetensors.torch as st

    spy = self
    original_safe_open = safetensors.safe_open
    self._original_safe_open = original_safe_open

    class ContextProxy:

      def __init__(self, real_context, path: str) -> None:
        self._real_context = real_context
        self._path = path
        self._handle = None

      def __enter__(self):
        if self._handle is None:
          spy.stats["safe_open_calls"] += 1
          self._handle = self._real_context.__enter__()
        return self

      def __exit__(self, exc_type, exc, tb):
        return self._real_context.__exit__(exc_type, exc, tb)

      def keys(self):
        return self._handle.keys()

      def get_slice(self, key: str):
        spy.stats["get_slice_calls"] += 1
        return self._handle.get_slice(key)

      def get_tensor(self, key: str):
        spy.stats["get_tensor_calls"] += 1
        if spy._source_path(self._path):
          shape = tuple(self._handle.get_slice(key).get_shape())
          if len(shape) != 0:
            message = f"whole-key get_tensor on source tensor {key!r} ({shape}) in {self._path}"
            spy.stats["source_get_tensor_violations"].append(message)
            raise RuntimeError(f"spy violation: {message}")
        return self._handle.get_tensor(key)

    def spying_safe_open(filename, framework="pt", device="cpu"):
      return ContextProxy(original_safe_open(filename, framework=framework, device=device),
                          str(filename))

    self._originals["safetensors.safe_open"] = original_safe_open
    safetensors.safe_open = spying_safe_open
    self._spy_safe_open = spying_safe_open
    for name, module in list(sys.modules.items()):
      if module is None:
        continue
      if getattr(module, "safe_open", None) is original_safe_open:
        setattr(module, "safe_open", spying_safe_open)

    original_load_file = st.load_file

    def forbidden_load_file(*args, **kwargs):
      spy.stats["forbidden_calls"].append("safetensors.torch.load_file")
      raise RuntimeError("spy violation: safetensors.torch.load_file called during conversion")

    self._originals["safetensors.torch.load_file"] = original_load_file
    st.load_file = forbidden_load_file

    original_torch_load = torch.load

    def forbidden_torch_load(*args, **kwargs):
      spy.stats["forbidden_calls"].append("torch.load")
      raise RuntimeError("spy violation: torch.load called during conversion")

    self._originals["torch.load"] = original_torch_load
    torch.load = forbidden_torch_load

    try:
      import diffusers
      original_from_pretrained = diffusers.DiffusionPipeline.from_pretrained.__func__

      def forbidden_from_pretrained(cls, *args, **kwargs):
        spy.stats["forbidden_calls"].append("DiffusionPipeline.from_pretrained")
        raise RuntimeError("spy violation: DiffusionPipeline.from_pretrained called during "
                           "streaming conversion")

      self._originals["DiffusionPipeline.from_pretrained"] = original_from_pretrained
      diffusers.DiffusionPipeline.from_pretrained = classmethod(forbidden_from_pretrained)
    except ImportError:
      pass
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    import safetensors
    import safetensors.torch as st

    original = self._originals.get("safetensors.safe_open")
    if original is not None:
      safetensors.safe_open = original
    for name, module in list(sys.modules.items()):
      if module is None:
        continue
      if getattr(module, "safe_open", None) is getattr(self, "_spy_safe_open", None):
        setattr(module, "safe_open", original)
    if "safetensors.torch.load_file" in self._originals:
      st.load_file = self._originals["safetensors.torch.load_file"]
    if "torch.load" in self._originals:
      torch.load = self._originals["torch.load"]
    if "DiffusionPipeline.from_pretrained" in self._originals:
      import diffusers
      diffusers.DiffusionPipeline.from_pretrained = classmethod(
        self._originals["DiffusionPipeline.from_pretrained"])


def _write_result(result_dir: Path, rank: int, payload: dict) -> None:
  result_dir.mkdir(parents=True, exist_ok=True)
  path = result_dir / f"worker_result_rank{rank}.json"
  path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _install_quantize_counter() -> dict:
  from cache_dit.quantization.fp4 import linear as fp4_linear
  from cache_dit.quantization.fp8 import linear as fp8_linear

  counter = {"calls": 0}

  def wrap(cls):
    descriptor = cls.__dict__["from_linear"]
    fn = descriptor.__func__ if isinstance(descriptor, classmethod) else descriptor

    def counted(cls_self, *args, **kwargs):
      counter["calls"] += 1
      return fn(cls_self, *args, **kwargs)

    cls.from_linear = classmethod(counted)

  wrap(fp8_linear.QW8A8Linear)
  wrap(fp8_linear.QW8A16Linear)
  wrap(fp4_linear.NVFP4Linear)
  wrap(fp4_linear.NVFP4WeightOnlyLinear)
  return counter


def _install_fault(fault: str, fault_rank: int, rank: int) -> None:
  if not fault or rank != fault_rank:
    return
  import cache_dit.quantization.streaming.runner as runner

  if fault == "read":
    original = runner.SourceReader.read
    state = {"raised": False}

    def failing_read(self, key, slices):
      if not state["raised"]:
        state["raised"] = True
        raise RuntimeError("injected read fault")
      return original(self, key, slices)

    runner.SourceReader.read = failing_read
    return
  if fault == "quantize":
    from cache_dit.quantization.fp4 import linear as fp4_linear
    from cache_dit.quantization.fp8 import linear as fp8_linear

    state = {"raised": False}

    def wrap(cls):
      descriptor = cls.__dict__["from_linear"]
      fn = descriptor.__func__ if isinstance(descriptor, classmethod) else descriptor

      def failing(cls_self, *args, **kwargs):
        if not state["raised"]:
          state["raised"] = True
          raise RuntimeError("injected quantize fault")
        return fn(cls_self, *args, **kwargs)

      cls.from_linear = classmethod(failing)

    wrap(fp8_linear.QW8A8Linear)
    wrap(fp8_linear.QW8A16Linear)
    wrap(fp4_linear.NVFP4Linear)
    wrap(fp4_linear.NVFP4WeightOnlyLinear)
    return
  if fault == "binding_digest":
    original = runner.ComponentBinding.structural_digests

    def inconsistent_digests(self):
      value = original(self)
      value["jobs"] = "rank-local-injected-mismatch"
      return value

    runner.ComponentBinding.structural_digests = inconsistent_digests
    return
  if fault == "binding_geometry":
    original = runner.ComponentBinding.geometry_summary

    def inconsistent_geometry(self):
      value = original(self)
      value["injected_rank_local_geometry"] = {"rank": int(os.environ.get("RANK", "0"))}
      return value

    runner.ComponentBinding.geometry_summary = inconsistent_geometry
    return
  if fault == "flush":
    import safetensors.torch as st

    original = st.save_file
    state = {"raised": False}

    def failing_save_file(*args, **kwargs):
      state["raised"] = True
      raise RuntimeError("injected flush fault")

    st.save_file = failing_save_file
    return
  raise ValueError(f"Unknown fault {fault!r}")


def _run_exact_targets(args_obj, *, tp: int, device, planner_allowlist) -> None:
  """Exercise the runner with the same distributed initialization as the converter entrypoint."""

  from cache_dit.quantization.streaming.runner import run_streaming_conversion

  dist = None
  conversion_rank = 0
  conversion_device = device
  if tp > 1:
    import torch.distributed as torch_dist
    from cache_dit.cli.parallel import maybe_init_distributed

    conversion_rank, conversion_device = maybe_init_distributed(args_obj)
    dist = torch_dist
  exact_targets = json.loads(os.environ["EXACT_TARGETS_JSON"])
  if os.environ.get("EXACT_TARGETS_RANK1_ONLY") == "1" and int(os.environ.get("RANK", "0")) == 1:
    exact_targets.pop("transformer_2")
  run_streaming_conversion(
    args_obj,
    exact_targets=exact_targets,
    dist=dist,
    rank=conversion_rank,
    device=conversion_device,
    planner_allowlist=planner_allowlist,
  )


def main() -> None:
  test_root = Path(os.environ["TEST_ROOT"])
  result_dir = Path(os.environ.get("RESULT_DIR", str(test_root.parent / "_result")))
  rank = int(os.environ.get("RANK", "0"))
  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
  if torch.cuda.is_available():
    torch.cuda.set_device(local_rank)
  device = torch.device(os.environ.get("DEVICE", "cuda"))
  qcfg = os.environ.get("QCFG", "float8_per_row,backend=cache_dit,regional_quantize=false")
  shard = os.environ.get("SHARD", "4096")
  resume = os.environ.get("RESUME") == "1"
  spy_enabled = os.environ.get("SPY") == "1"
  fault = os.environ.get("FAULT", "")
  fault_rank = int(os.environ.get("FAULT_RANK", "0"))
  expect_error = os.environ.get("EXPECT_ERROR") == "1"
  want_load = os.environ.get("LOAD") == "1"
  want_parity = os.environ.get("PARITY") == "1"
  fail_fast = os.environ.get("FAIL_ON_SPY") == "1"

  result: dict = {"rank": rank, "world_size": world_size, "ok": False}
  converter = None
  if os.environ.get("PLAN_ONLY") == "1":
    try:
      import torch.distributed as dist

      from tests.quantization._streaming_toy import (
        StreamingToyTensorParallelismPlanner,
        StreamingToyTransformer,
      )

      import cache_dit.quantization.streaming.binding as binding_mod

      if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
      dist.init_process_group("nccl")
      with torch.device("meta"):
        shell = StreamingToyTransformer(dim=32, hidden=48, num_layers=1, heads=2)
      shell = shell.to(torch.bfloat16)
      before = binding_mod._snapshot_plan_inputs(shell)
      planned, plan = binding_mod.plan_tensor_parallel(
        shell, world_size, planner_allowlist=[StreamingToyTensorParallelismPlanner])
      unchanged = True
      for entry in before.values():
        tensor = entry["tensor"]
        identity, _ = binding_mod._storage_signature(tensor)
        current = (identity, tuple(int(dim) for dim in tensor.shape),
                   tuple(int(step) for step in tensor.stride()))
        if current != entry["signature"]:
          unchanged = False
      result = {
        "rank": rank,
        "world_size": world_size,
        "ok": unchanged,
        "plan_layers": len(plan.get("layers") or {}),
        "plan_classes": len(plan.get("classes") or {}),
        "unchanged": unchanged,
        "planned_type": type(planned).__name__,
      }
      _write_result(result_dir, rank, result)
      dist.barrier()
      dist.destroy_process_group()
      return
    except Exception as exc:
      result["ok"] = False
      result["error"] = f"{type(exc).__name__}: {exc}"
      _write_result(result_dir, rank, result)
      try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
          dist.destroy_process_group()
      except Exception:
        pass
      return
  try:
    from tests.quantization import _streaming_toy  # noqa: F401  (registers toy planners)

    import cache_dit.quantization.streaming.binding as binding

    extra = [entry for entry in os.environ.get("ALLOWLIST_EXTRA", "").split(",") if entry]
    planner_allowlist = None
    if extra:
      planner_allowlist = list(binding.STREAMING_TP_PLANNER_ALLOWLIST) + extra
    if os.environ.get("DISK_FREE"):
      from types import SimpleNamespace

      free_value = int(os.environ["DISK_FREE"])
      import cache_dit.quantization.streaming.runner as runner_mod

      runner_mod.shutil.disk_usage = lambda path: SimpleNamespace(
        total=free_value, used=0, free=free_value)
    if os.environ.get("DISK_REQUIREMENT"):
      import cache_dit.quantization.streaming.runner as runner_mod

      required = int(os.environ["DISK_REQUIREMENT"])
      runner_mod.ComponentBinding.disk_requirement = lambda self, shard_size: {
        "required_bytes": required
      }
    if os.environ.get("MAX_SOURCE_READ_BYTES"):
      import cache_dit.quantization.streaming.runner as runner_mod

      runner_mod.STREAMING_MAX_SOURCE_READ_BYTES = int(os.environ["MAX_SOURCE_READ_BYTES"])
    quantize_counter = _install_quantize_counter()
    result["from_linear_calls_so_far"] = 0

    from cache_dit.quantization import converter

    argv = [
      str(test_root),
      "--save-dir",
      str(test_root),
      "--quantize-config",
      qcfg,
      "--streaming",
      "--streaming-output-shard-size",
      shard,
      "--device",
      str(device),
    ]
    tp = int(os.environ.get("TP", "1"))
    if tp > 1:
      argv.extend(["--parallel-config", f"tp={tp}"])
    if resume:
      argv.append("--resume")
    if os.environ.get("EXACT_PLAN_JSON"):
      argv.extend(["--auto-precision-plan", os.environ["EXACT_PLAN_JSON"]])

    spy = ConversionSpy(test_root) if spy_enabled else None
    _install_fault(fault, fault_rank, rank)
    try:
      if spy is not None:
        with spy:
          if os.environ.get("EXACT_TARGETS_JSON"):
            args_obj = converter._get_args(argv)
            _run_exact_targets(args_obj, tp=tp, device=device, planner_allowlist=planner_allowlist)
          elif planner_allowlist is None:
            converter.entrypoint(argv)
          else:
            converter.entrypoint(argv, planner_allowlist=planner_allowlist)
      else:
        if os.environ.get("EXACT_TARGETS_JSON"):
          args_obj = converter._get_args(argv)
          _run_exact_targets(args_obj, tp=tp, device=device, planner_allowlist=planner_allowlist)
        elif planner_allowlist is None:
          converter.entrypoint(argv)
        else:
          converter.entrypoint(argv, planner_allowlist=planner_allowlist)
    finally:
      result["from_linear_calls"] = quantize_counter["calls"]
      if spy is not None:
        result["spy"] = spy.stats
        if fail_fast and (spy.stats["source_get_tensor_violations"]
                          or spy.stats["forbidden_calls"]):
          raise RuntimeError(f"spy violations detected: {spy.stats}")

    result["ok"] = True
    if want_load or want_parity:
      from torch.distributed.device_mesh import init_device_mesh

      import cache_dit
      import cache_dit.quantization.streaming.runner as runner_mod
      from cache_dit.quantization.presharded import TpPlanCollector, apply_tp_plan
      from cache_dit.quantization.serialization import (
        _load_component_config,
        _restore_config,
        component_checkpoint_dir,
        load_quantized_pipeline_components,
        save_quantized_component,
      )

      comp_dir = component_checkpoint_dir(test_root, "transformer",
                                          world_size if world_size > 1 else 1,
                                          rank if world_size > 1 else 0)
      if os.environ.get("TAMPER_AUTO_PRECISION") == "1":
        tampered_path = comp_dir / "component_manifest.json"
        tampered = json.loads(tampered_path.read_text())
        layer = tampered["auto_precision"]["candidate_layers"][0]
        shape = list(tampered["auto_precision"]["layer_metadata"][layer]["weight_shape"])
        shape[0] += 1
        tampered["auto_precision"]["layer_metadata"][layer]["weight_shape"] = shape
        tampered_path.write_text(json.dumps(tampered, indent=2, sort_keys=True), encoding="utf-8")
      stream_components = load_quantized_pipeline_components(test_root,
                                                             tp_size=max(world_size, 1),
                                                             tp_rank=rank)
      loaded = stream_components["transformer"]
      result["loaded_class"] = type(loaded).__name__
      stream_manifest = json.loads((comp_dir / "component_manifest.json").read_text())
      plan = stream_manifest.get("tp_plan")
      if world_size > 1 and plan is not None:
        mesh = init_device_mesh("cuda", (world_size, ))
        apply_tp_plan(loaded, plan, mesh)
      else:
        mesh = None
      loaded = loaded.to(device).eval()
      if os.environ.get("CHECK_HEADS") == "1":
        for module_name, module in loaded.named_modules():
          value = getattr(module, "heads", None)
          if module_name and isinstance(value, int):
            result["attn_heads"] = {"module": module_name, "heads": value}
            break
      if os.environ.get("SKIP_FORWARD") == "1":
        return
      torch.manual_seed(999)
      dim = int(loaded.proj_in.in_features) if hasattr(loaded, "proj_in") else 64
      inputs = torch.randn(2, 5, dim, dtype=torch.bfloat16, device=device) * 0.25
      with torch.no_grad():
        stream_out = loaded(inputs)
      stream_out_path = result_dir / f"stream_out_rank{rank}.pt"
      result_dir.mkdir(parents=True, exist_ok=True)
      torch.save(stream_out.detach().cpu(), str(stream_out_path))
      result["stream_output"] = {
        "shape": list(stream_out.shape),
        "dtype": str(stream_out.dtype),
        "mean_abs": float(stream_out.float().abs().mean()),
        "path": str(stream_out_path),
      }
      if want_parity:
        from cache_dit.distributed.config import ParallelismBackend
        from cache_dit.distributed.config import ParallelismConfig, force_native_tp_runtime
        from cache_dit.distributed.transformers.dispatch import _ensure_tp_planners_activated
        from cache_dit.distributed.transformers.register import TensorParallelismPlannerRegister
        from safetensors import safe_open

        model_index = json.loads((test_root / "model_index.json").read_text())
        library, class_name = model_index["transformer"]
        cls = runner_mod._resolve_component_class(library, class_name)
        config = _load_component_config(cls, test_root / "transformer" / "config.json")
        model = cls.from_config(config)
        model = model.to(torch.bfloat16)
        with safe_open(str(test_root / "transformer" / "diffusion_pytorch_model.safetensors"),
                       framework="pt",
                       device="cpu") as handle:
          state = {key: handle.get_tensor(key) for key in handle.keys()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
          raise RuntimeError(f"online model load mismatch: {missing} {unexpected}")
        model = model.to(device).eval()
        _ensure_tp_planners_activated()
        plan_online = None
        if world_size > 1:
          planner_cls = TensorParallelismPlannerRegister.get_planner(model)
          planner = planner_cls()
          parallelism_config = ParallelismConfig(tp_size=world_size,
                                                 backend=ParallelismBackend.AUTO)
          with force_native_tp_runtime():
            collector = TpPlanCollector(model)
            with collector:
              model = planner.apply(transformer=model, parallelism_config=parallelism_config)
            plan_online = collector.plan(model, world_size)
        config_snapshot = stream_manifest["quantize_config"]
        quant_config = _restore_config(config_snapshot)
        model = cache_dit.quantize(model, quant_config)
        online_dir = result_dir / f"online_rank{rank}"
        save_quantized_component(model,
                                 online_dir,
                                 "transformer",
                                 quant_config,
                                 tp_plan=plan_online,
                                 allow_tp_shards=world_size > 1)
        online_manifest = json.loads((online_dir / "component_manifest.json").read_text())
        with safe_open(str(online_dir / online_manifest["weights"]), framework="pt",
                       device="cpu") as handle:
          online_state = {key: handle.get_tensor(key) for key in handle.keys()}
        stream_weights = stream_manifest["streaming"]["weight_files"]
        stream_state = {}
        for name in stream_weights:
          with safe_open(str(comp_dir / name), framework="pt", device="cpu") as handle:
            for key in handle.keys():
              stream_state[key] = handle.get_tensor(key)
        keys_match = set(online_state) == set(stream_state)
        mismatches = []
        if keys_match:
          for key in sorted(online_state):
            left, right = online_state[key], stream_state[key]
            if left.shape != right.shape or left.dtype != right.dtype:
              mismatches.append(f"{key}: {tuple(left.shape)}/{left.dtype} vs "
                                f"{tuple(right.shape)}/{right.dtype}")
            elif left.numel() and not torch.equal(left, right):
              mismatches.append(f"{key}: values differ")
        fp8_layers = list(getattr(model, "_fp8_quantized_layers", ()))
        fp4_layers = list(getattr(model, "_fp4_quantized_layers", ()))
        online_layers = sorted(fp8_layers + fp4_layers)
        stream_layers = sorted(stream_manifest["native_layers"])
        with torch.no_grad():
          online_out = model(inputs)
        diff = (online_out.float() - stream_out.float()).abs().max().item()
        torch.testing.assert_close(stream_out, online_out, rtol=1e-2, atol=1e-2)
        result["parity"] = {
          "keys_match": keys_match,
          "online_keys": len(online_state),
          "stream_keys": len(stream_state),
          "mismatches": mismatches[:8],
          "native_layers_match": online_layers == stream_layers,
          "online_layers": online_layers,
          "stream_layers": stream_layers,
          "max_abs_diff": diff,
        }
  except Exception as exc:
    result["ok"] = False
    result["error_type"] = type(exc).__name__
    result["error"] = str(exc)
    result["traceback"] = traceback.format_exc()
    if not expect_error:
      _write_result(result_dir, rank, result)
      raise
  finally:
    _write_result(result_dir, rank, result)
    if expect_error:
      try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
          dist.destroy_process_group()
      except Exception:
        pass


if __name__ == "__main__":
  main()
