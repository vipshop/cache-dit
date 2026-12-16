"""Post-process PyTorch/Kineto Chrome traces for SM120 Green-Context TP-Overlap."""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import accumulate, pairwise
from pathlib import Path
from typing import Any

try:
  import orjson  # type: ignore
except ImportError:
  orjson = None

GPU_EXEC_CATS = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})
EPS_US = 1e-4

_ROLE_KEYS = ("main_compute", "compute_gc", "ce_dma", "comm_gc", "barrier_tp4", "fallback_comm",
              "ulysses_a2a", "nccl_tp")
_SIDE_ROLE_KEYS = ("compute_gc", "ce_dma", "comm_gc", "barrier_tp4", "fallback_comm")
GEMM_HINTS = ("gemmuniversal", "gemm_w8a8_kernel", "nvjet", "cutlass", "cublas", "kernel2", "gemm",
              "xmma")
NON_GEMM_MAIN_HINTS = ("rms_norm", "layer_norm", "persist_d_ws_fwd", "fused_qkv", "o_permute",
                       "triton_", "elementwise", "silu", "rope", "rotary", "quantize_w8a8")
ATTN_OUT_HINTS = ("o_permute", "persist_d_ws_fwd", "flash_fwd", "fmha", "sdpa",
                  "efficient_attention", "sageattn", "ffpa")
FLASHINFER_HINTS = ("flashinfer::comm::pcie_ipc", "reduce_pcie", "ipc_tp2_remote_push_kernel",
                    "ipc_rsag_push_param_kernel")
BRIDGING_ANNOTATION_HINTS = ("CompiledFxGraph", "ProfilerStep", "denoise_step", "denoise_loop",
                             "H3_STEP_", "H3_E2E_")
_STREAM_PATTERNS = (
  ("tp4_comm", ("tp4_add3_rank_order_kernel", "tp4_copy_packs_kernel")),
  ("tp4_barrier", ("tp4_barrier4_kernel", )),
  ("flashinfer", FLASHINFER_HINTS),
  ("sendrecv", ("nccldevkernel_sendrecv", )),
  ("allreduce", ("nccldevkernel_allreduce", )),
  ("allgather", ("nccldevkernel_allgather", )),
  ("gemm", GEMM_HINTS),
  ("non_gemm_main", NON_GEMM_MAIN_HINTS),
)
_OVERLAP_OP_HINTS = ("gemm_allreduce", "gemm_reducescatter", "allgather_gemm")
_SYNC_PROTOCOL = "csrc/kernels/gc_tp/comm_tp2_ce.cu"
_SYNC_NOTE = ("Synthetic interval inferred from csrc/kernels/gc_tp/comm_tp2_ce.cu; "
              "CUPTI does not emit GPU activity records for cuStreamBatchMemOp_v2.")


@dataclass
class StreamRoles:
  pid: Any
  main_compute: Any = None
  compute_gc: Any = None
  ce_dma: Any = None
  comm_gc: Any = None
  barrier_tp4: Any = None
  fallback_comm: Any = None
  ulysses_a2a: Any = None
  nccl_tp: Any = None
  other_streams: list[Any] = field(default_factory=list)

  def side_streams(self) -> set[Any]:
    return {
      tid
      for k in _SIDE_ROLE_KEYS if (tid := getattr(self, k)) is not None and tid != self.main_compute
    }

  def role_of(self, tid: Any) -> str:
    return next((k for k in _ROLE_KEYS if getattr(self, k) == tid), "other")

  def to_dict(self) -> dict[str, Any]:
    return {**{k: getattr(self, k) for k in _ROLE_KEYS}, "other_streams": self.other_streams}


@dataclass
class Invocation:
  idx: int
  label: str
  op_name: str
  compute: list[dict[str, Any]] = field(default_factory=list)
  ce: list[dict[str, Any]] = field(default_factory=list)
  comm: list[dict[str, Any]] = field(default_factory=list)
  other: list[dict[str, Any]] = field(default_factory=list)

  @property
  def all_events(self) -> list[dict[str, Any]]:
    return self.compute + self.ce + self.comm + self.other


def _load_trace(path: Path) -> dict[str, Any]:
  raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
  return orjson.loads(raw) if orjson is not None else json.loads(raw.decode("utf-8"))


def _save_trace(trace: dict[str, Any], path: Path) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  payload = (orjson.dumps(trace)
             if orjson is not None else json.dumps(trace, separators=(",", ":")).encode("utf-8"))
  path.write_bytes(gzip.compress(payload, compresslevel=5) if path.suffix == ".gz" else payload)


def _tid_sort_key(tid: Any) -> tuple[int, Any]:
  if isinstance(tid, int):
    return (0, tid)
  s = str(tid)
  return (0, int(s)) if s.lstrip("-").isdigit() else (1, s)


def _is_bf16_add(ev: dict[str, Any]) -> bool:
  return ev.get("cat") == "kernel" and "bf16_add_inplace_kernel" in ev.get("name", "")


def _grid_x(ev: dict[str, Any]) -> int | None:
  grid = ev.get("args", {}).get("grid")
  try:
    return int(grid[0]) if isinstance(grid, (list, tuple)) and grid else None
  except (TypeError, ValueError):
    return None


def _discover_gpu_pids(events: Sequence[dict[str, Any]]) -> set[Any]:
  return {
    ev["pid"]
    for ev in events
    if (ev.get("ph") == "X" and ev.get("cat") in GPU_EXEC_CATS) or (ev.get("ph") == "M" and ev.get(
      "name") == "process_labels" and str(ev.get("args", {}).get("labels", "")).startswith("GPU"))
  }


def detect_stream_roles(events: Sequence[dict[str, Any]], gpu_pid: Any) -> StreamRoles:
  """Infer CUDA stream roles on one GPU process from kernel and memcpy signatures."""
  by_tid = defaultdict(list)
  for ev in events:
    if ev.get("pid") == gpu_pid and ev.get("ph") == "X" and ev.get("cat") in GPU_EXEC_CATS:
      by_tid[ev["tid"]].append(ev)

  roles = StreamRoles(pid=gpu_pid)
  if not by_tid:
    return roles

  counts, dom_ctx = {}, {}
  for tid, evs in by_tid.items():
    c, ctx_c = Counter(total=len(evs)), Counter()
    for ev in evs:
      lname, args = ev.get("name", "").lower(), ev.get("args", {})
      if isinstance((ctx := args.get("context", args.get("inContext"))), int):
        ctx_c[ctx] += 1
      if ev.get("cat") == "gpu_memcpy" and "memcpy ptop" in lname:
        c["p2p"] += 1
      if "bf16_add_inplace_kernel" in lname and (gx := _grid_x(ev)) is not None:
        c["bf16_small" if gx <= 16 else "bf16_tail"] += 1
      for key, hints in _STREAM_PATTERNS:
        if any(h in lname for h in hints):
          c[key] += 1
    counts[tid] = c
    dom_ctx[tid] = ctx_c.most_common(1)[0][0] if ctx_c else None

  assigned = set()

  def pick(pred, key, fn=max):
    cands = [t for t, c in counts.items() if t not in assigned and pred(t, c)]
    if not cands:
      return None
    chosen = fn(cands, key=lambda t: key(t, counts[t]))
    assigned.add(chosen)
    return chosen

  roles.ce_dma = pick(lambda _, c: 0 < c["p2p"] >= 0.8 * c["total"], lambda _, c: c["p2p"])
  roles.comm_gc = pick(
    lambda _, c: 0 < (c["bf16_small"] + c["tp4_comm"]) >= 0.8 * c["total"],
    lambda _, c: c["bf16_small"] + c["tp4_comm"],
  )
  roles.barrier_tp4 = pick(lambda _, c: c["tp4_barrier"] > 0, lambda _, c: c["tp4_barrier"])
  roles.fallback_comm = pick(lambda _, c: c["flashinfer"] > 0, lambda _, c: c["flashinfer"])
  roles.ulysses_a2a = pick(lambda _, c: c["sendrecv"] > 0, lambda _, c: c["sendrecv"])
  roles.main_compute = pick(
    lambda _, c: c["allreduce"] < 0.8 * c["total"] and c["allgather"] < 0.8 * c["total"],
    lambda t, c: (c["non_gemm_main"] > 0, c["non_gemm_main"], int(t == 7), c["total"]),
  )
  primary_ctx = dom_ctx[roles.main_compute] if roles.main_compute is not None else None
  roles.compute_gc = pick(
    lambda t, c: c["bf16_tail"] > 0 or (c["gemm"] > 0 and dom_ctx[t] != primary_ctx),
    lambda _, c: (c["bf16_tail"] > 0, c["gemm"], c["total"]),
  )
  roles.nccl_tp = pick(lambda _, c: c["allreduce"] > 0, lambda _, c: c["allreduce"]) or pick(
    lambda _, c: 0 < c["allgather"] >= 0.8 * c["total"], lambda t, _: _tid_sort_key(t), fn=min)
  roles.other_streams = sorted([t for t in counts if t not in assigned], key=_tid_sort_key)
  return roles


def _has_main_between(t_start: float, t_end: float, main_evs: Sequence[dict[str, Any]],
                      main_starts: Sequence[float]) -> bool:
  if t_end <= t_start or not main_evs:
    return False
  idx = bisect.bisect_left(main_starts, t_start - EPS_US)
  while idx < len(main_evs) and main_evs[idx]["ts"] < t_end - EPS_US:
    if main_evs[idx]["ts"] + main_evs[idx]["dur"] > t_start + EPS_US:
      return True
    idx += 1
  return False


def _infer_projection_tag(inv_start: float, prev_end: float, main_evs: Sequence[dict[str, Any]],
                          main_starts: Sequence[float], seq_in_fx: int | None) -> str:
  """Classify an invocation as attn.to_out vs ffn.down_proj from preceding main ops."""
  hi = bisect.bisect_right(main_starts, inv_start)
  lo = bisect.bisect_left(main_starts, prev_end - EPS_US) if prev_end > 0 else max(0, hi - 40)
  between = main_evs[lo:hi]
  names = " ".join(e.get("name", "").lower() for e in between)
  if any(h in names for h in ATTN_OUT_HINTS):
    return "attn.to_out"
  if (any(h in names for h in ("silu", "gelu", "swiglu"))
      or (prev_end > 0 and 1 <= len(between) <= 20 and any(h in names for h in GEMM_HINTS))):
    return "ffn.down_proj"
  return {0: "attn.to_out", 1: "ffn.down_proj"}.get(seq_in_fx, "tp_overlap")


def cluster_tp_overlap_invocations(
  events: Sequence[dict[str, Any]],
  roles: StreamRoles,
  overlap_cpu_ops: dict[int, dict[str, Any]],
  main_evs: Sequence[dict[str, Any]],
  main_starts: Sequence[float],
) -> list[Invocation]:
  """Group TP-Overlap side-stream events into per-projection invocations."""
  side_tids = roles.side_streams()
  side_evs = sorted(
    (e for e in events if e.get("pid") == roles.pid and e.get("tid") in side_tids
     and e.get("ph") == "X" and e.get("cat") in GPU_EXEC_CATS),
    key=lambda e: (e["ts"], -e["dur"]),
  ) if side_tids else []
  if not side_evs:
    return []

  raw_clusters, cur_ext, cur_list = [], None, []
  cur_max_end = saw_tail_end = -1.0
  for ev in side_evs:
    ext = ev.get("args", {}).get("External id")
    ext_match = ext if isinstance(ext, int) and ext in overlap_cpu_ops else None
    is_tail, end = ev["tid"] == roles.compute_gc and _is_bf16_add(ev), ev["ts"] + ev["dur"]
    start_new = bool(cur_list) and (
      (ext_match is not None and cur_ext is not None and ext_match != cur_ext)
      or _has_main_between(cur_max_end, ev["ts"], main_evs, main_starts) or
      (saw_tail_end > 0 and ev["ts"] > max(cur_max_end, saw_tail_end) + 25.0))
    if start_new:
      raw_clusters.append((cur_ext, cur_list))
      cur_ext, cur_list, cur_max_end = ext_match, [ev], end
      saw_tail_end = end if is_tail else -1.0
    else:
      cur_ext = ext_match if cur_ext is None else cur_ext
      cur_list.append(ev)
      cur_max_end = max(cur_max_end, end)
      if is_tail:
        saw_tail_end = max(saw_tail_end, end)
  raw_clusters.append((cur_ext, cur_list))

  fx_windows = sorted(
    (e["ts"], e["ts"] + e["dur"]) for e in events
    if e.get("pid") == roles.pid and e.get("tid") == roles.main_compute and e.get("ph") == "X"
    and e.get("cat") == "gpu_user_annotation" and "CompiledFxGraph" in e.get("name", ""))
  fx_counts, invocations, prev_end, prev_tag = Counter(), [], -1.0, ""
  for idx, (ext_id, evs) in enumerate(raw_clusters):
    inv_start, inv_end = min(e["ts"] for e in evs), max(e["ts"] + e["dur"] for e in evs)
    fx_idx = next(
      (wi for wi, (ws, we) in enumerate(fx_windows) if ws - 20.0 <= inv_start <= we + 20.0), None)
    seq_in_fx = None
    if fx_idx is not None:
      seq_in_fx = fx_counts[fx_idx]
      fx_counts[fx_idx] += 1
    op_name = (overlap_cpu_ops[ext_id]["name"].split("::")[-1]
               if ext_id in overlap_cpu_ops else "tp_overlap") or "tp_overlap"
    is_ag = ("allgather_gemm" in op_name
             or (roles.compute_gc is not None and all(e["tid"] == roles.ce_dma for e in evs)))
    if is_ag:
      proj_tag = "ffn.up_proj" if prev_tag == "attn.to_out" else "attn.to_qkv"
    else:
      proj_tag = _infer_projection_tag(inv_start, prev_end, main_evs, main_starts, seq_in_fx)
    prev_end, prev_tag = inv_end, proj_tag
    inv = Invocation(idx, proj_tag, op_name)
    for ev in evs:
      (inv.compute if ev["tid"] == roles.compute_gc else inv.ce if ev["tid"] == roles.ce_dma else
       inv.comm if ev["tid"] == roles.comm_gc else inv.other).append(ev)
    for bucket in (inv.compute, inv.ce, inv.comm, inv.other):
      bucket.sort(key=lambda e: (e["ts"], -e["dur"]))
    invocations.append(inv)
  return invocations


def _build_inferred_sync_and_flows(
  invocations: Sequence[Invocation],
  roles: StreamRoles,
  main_evs: Sequence[dict[str, Any]],
  tid_of_event: dict[int, Any],
  annotate_sync: bool,
  add_sync_flows: bool,
  starvation_threshold_us: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
  sync_slices, flow_events, flow_id = [], [], 900_000_000
  main_starts = [e["ts"] for e in main_evs]

  def ev_tid(ev: dict[str, Any]) -> Any:
    return tid_of_event.get(id(ev), ev["tid"])

  def add_gap(src, dst, tid_ev, lo, hi, label, reason, inv, delay_after=None):
    ts, dur = src["ts"] + src["dur"], dst["ts"] - (src["ts"] + src["dur"])
    margin = min(0.05, dur * 0.1)
    if not (lo <= dur <= hi) or dur - 2.0 * margin < 0.2:
      return
    sfx = " + CPU delay" if delay_after is not None and dur > delay_after else ""
    sync_slices.append({
      "ph": "X",
      "cat": "tp_overlap_inferred_sync",
      "pid": roles.pid,
      "tid": ev_tid(tid_ev),
      "name": f"[inferred] {label}{sfx} ({dur:.1f}us)",
      "ts": ts + margin,
      "dur": dur - 2.0 * margin,
      "args": {
        "inferred": True,
        "protocol": _SYNC_PROTOCOL,
        "reason": reason,
        "invocation_idx": inv.idx,
        "projection": inv.label,
        "raw_gap_us": round(dur, 3),
        "note": _SYNC_NOTE,
      },
    })

  def emit_flow(src, dst, label):
    nonlocal flow_id
    if not add_sync_flows:
      return
    base = {"id": flow_id, "pid": roles.pid, "cat": "tp_overlap_sync_flow", "name": label}
    flow_id += 1
    flow_events.extend((
      {
        **base, "ph": "s",
        "tid": ev_tid(src),
        "ts": src["ts"] + src["dur"] * 0.5
      },
      {
        **base, "ph": "f",
        "tid": ev_tid(dst),
        "ts": dst["ts"],
        "bp": "e"
      },
    ))

  for inv in invocations:
    gemms = [e for e in inv.compute if not _is_bf16_add(e)]
    tails = [e for e in inv.compute if _is_bf16_add(e)]
    dmas, bgs = inv.ce, inv.comm
    all_evs = inv.all_events
    inv_start, inv_end = min(e["ts"] for e in all_evs), max(e["ts"] + e["dur"] for e in all_evs)

    pos_prev = bisect.bisect_right(main_starts, inv_start) - 1
    prev_main = main_evs[pos_prev] if pos_prev >= 0 else None
    pos_next = bisect.bisect_left(main_starts, inv_end - EPS_US)
    while pos_next < len(main_evs) and main_evs[pos_next]["ts"] < inv_end - EPS_US:
      pos_next += 1
    next_main = main_evs[pos_next] if pos_next < len(main_evs) else None

    if prev_main is not None and gemms:
      emit_flow(prev_main, gemms[0], "entry_event fork (main->GC)")
    if gemms and dmas:
      emit_flow(gemms[0], dmas[0], "gemm_done_event (GEMM0->DMA0)")
    for k in range(min(len(dmas), len(bgs))):
      if dmas[k]["ts"] <= bgs[k]["ts"]:
        emit_flow(dmas[k], bgs[k], f"MemOp [S2]->[W2] (DMA{k}->Red{k})")
    if bgs and tails:
      emit_flow(bgs[-1], tails[-1], "comm_done_event (CommGC->Tail128)")
    if tails and next_main is not None:
      emit_flow(tails[-1], next_main, "ce_done/gemm_done join (GC->main)")

    if not annotate_sync:
      continue
    if gemms and prev_main is not None:
      add_gap(prev_main,
              gemms[0],
              gemms[0],
              0.3,
              500.0,
              "entry_event fork",
              "entry_event_fork",
              inv,
              delay_after=20.0)
    gemm_gap_label = ("send_buf_free / CPU launch gap"
                      if "reducescatter" in inv.op_name else "CPU launch starvation gap")
    gemm_gap_reason = ("rs_send_buf_or_cpu_gap"
                       if "reducescatter" in inv.op_name else "cpu_launch_starvation")
    for a, b in pairwise(gemms):
      add_gap(a, b, a, starvation_threshold_us, math.inf, gemm_gap_label, gemm_gap_reason, inv)
    if gemms and tails:
      add_gap(gemms[-1], tails[0], tails[0], 1.0, math.inf, "comm_done + MemOp[W2] PCIe drain",
              "pcie_dma_drain_wait", inv)
    if tails and next_main is not None:
      add_gap(tails[-1],
              next_main,
              tails[-1],
              0.3,
              500.0,
              "ce_done/gemm_done join",
              "ce_gemm_done_join",
              inv,
              delay_after=20.0)
    if dmas and gemms:
      add_gap(gemms[0], dmas[0], dmas[0], 0.5, 500.0, "gemm_done + MemOp[W3]",
              "ce_wait_gemm_and_w3", inv)
    for a, b in pairwise(dmas):
      add_gap(a, b, a, 0.5, math.inf, "MemOp[S2]+[W3]", "ce_memop_s2_w3", inv)
    if bgs and dmas:
      add_gap(dmas[0], bgs[0], bgs[0], 0.5, 500.0, "MemOp[W2] peer DMA", "comm_wait_w2", inv)
    for a, b in pairwise(bgs):
      add_gap(a, b, a, 0.5, math.inf, "MemOp[R3]+[W2] wait peer", "comm_memop_r3_w2", inv)

  return sync_slices, flow_events


def _ensure_no_partial_annotation_overlaps(
  annotations: list[dict[str, Any]],
  exec_by_tid: dict[tuple[Any, Any], list[dict[str, Any]]],
) -> None:
  """Expand gpu_user_annotation spans so none partially overlaps a GPU event."""
  by_key = defaultdict(list)
  for ann in annotations:
    by_key[(ann["pid"], ann["tid"])].append(ann)
  for key, anns in by_key.items():
    if not (evs := exec_by_tid.get(key)):
      continue
    evs_sorted = sorted(evs, key=lambda e: e["ts"])
    starts = [e["ts"] for e in evs_sorted]
    ends = [e["ts"] + e["dur"] for e in evs_sorted]
    pmax = list(accumulate(ends, max))
    for ann in anns:
      for _ in range(3):
        a_s, a_e, changed = ann["ts"], ann["ts"] + ann["dur"], False
        i_l = bisect.bisect_right(starts, a_s) - 1
        while i_l >= 0 and pmax[i_l] > a_s + EPS_US:
          if ends[i_l] > a_s + EPS_US and starts[i_l] < a_s:
            a_s, changed = starts[i_l], True
          if ends[i_l] > a_e:
            a_e, changed = ends[i_l], True
          i_l -= 1
        i_r = bisect.bisect_left(starts, a_e - EPS_US) - 1
        while i_r >= 0 and starts[i_r] >= a_s - EPS_US:
          if ends[i_r] > a_e + EPS_US:
            a_e, changed = ends[i_r], True
          if i_r > 0 and pmax[i_r - 1] <= a_e + EPS_US:
            break
          i_r -= 1
        if not changed:
          break
        ann["ts"], ann["dur"] = a_s, a_e - a_s


def _drop_overlapping_inferred_sync(
  sync_slices: list[dict[str, Any]],
  exec_by_tid: dict[tuple[Any, Any], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
  """Drop any inferred sync slice that overlaps an authentic event or earlier sync slice."""
  idx_map = {
    k: ([s for s, _ in iv], iv)
    for k, evs in exec_by_tid.items()
    for iv in (sorted((e["ts"], e["ts"] + e["dur"]) for e in evs), )
  }
  kept, sync_end = [], defaultdict(lambda: -1.0)
  for sl in sorted(sync_slices, key=lambda e: (e["ts"], e["dur"])):
    key, s_s, s_e = (sl["pid"], sl["tid"]), sl["ts"], sl["ts"] + sl["dur"]
    if s_s < sync_end[key] + EPS_US:
      continue
    if key in idx_map:
      starts, iv = idx_map[key]
      pos = bisect.bisect_right(starts, s_e)
      if any(es < s_e - EPS_US and ee > s_s + EPS_US
             for es, ee in iv[max(0, pos - 4):min(len(iv), pos + 2)]):
        continue
    kept.append(sl)
    sync_end[key] = s_e
  return kept


def convert_trace(
  trace: dict[str, Any],
  mode: str = "merge-compute",
  annotate_sync: bool = False,
  add_sync_flows: bool = False,
  per_op_annotations: bool = True,
  starvation_threshold_us: float = 10.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
  """Convert a PyTorch/Kineto trace dictionary for clean Perfetto inspection."""
  if mode not in ("merge-compute", "align", "pack-all"):
    raise ValueError(f"Unsupported mode: {mode}")

  orig_events = trace.get("traceEvents", [])
  gpu_pids = _discover_gpu_pids(orig_events)
  overlap_cpu_ops = {
    ext_id: ev
    for ev in orig_events
    if ev.get("ph") == "X" and ev.get("cat") == "cpu_op" and "gc_tp_" in ev.get("name", "") and any(
      h in ev.get("name", "") for h in _OVERLAP_OP_HINTS) and isinstance((
        ext_id := ev.get("args", {}).get("External id")), int)
  }

  roles_by_pid = {pid: detect_stream_roles(orig_events, pid) for pid in gpu_pids}
  invocations_by_pid, main_evs_by_pid, main_starts_by_pid = {}, {}, {}
  for pid, roles in roles_by_pid.items():
    main_evs = sorted(
      (e for e in orig_events if e.get("pid") == pid and e.get("tid") == roles.main_compute
       and e.get("ph") == "X" and e.get("cat") in GPU_EXEC_CATS),
      key=lambda e: (e["ts"], -e["dur"]),
    )
    main_starts = [e["ts"] for e in main_evs]
    main_evs_by_pid[pid], main_starts_by_pid[pid] = main_evs, main_starts
    invocations_by_pid[pid] = cluster_tp_overlap_invocations(orig_events, roles, overlap_cpu_ops,
                                                             main_evs, main_starts)

  out_events, gpu_annotations, ac2g_f_events = [], [], []
  gpu_exec_by_target = defaultdict(list)
  dropped_bridging = 0

  for idx, ev in enumerate(orig_events):
    pid, ph, cat = ev.get("pid"), ev.get("ph"), ev.get("cat")
    if pid not in roles_by_pid:
      out_events.append(ev)
      continue
    if ph == "M" and ev.get("name") in ("thread_name", "thread_sort_index"):
      continue
    roles = roles_by_pid[pid]
    side_tids = roles.side_streams()
    if ph == "X" and cat == "gpu_user_annotation":
      if ev.get("tid") in side_tids and (any(
          h in ev.get("name", "") for h in BRIDGING_ANNOTATION_HINTS) or _has_main_between(
            ev["ts"], ev["ts"] + ev["dur"], main_evs_by_pid[pid], main_starts_by_pid[pid])):
        dropped_bridging += 1
        continue
      gpu_annotations.append({**ev, "args": dict(ev.get("args", {}))})
    elif ph == "X" and cat in GPU_EXEC_CATS:
      orig_tid = ev["tid"]
      target_tid = (roles.main_compute if roles.main_compute is not None and
                    ((mode == "merge-compute" and orig_tid == roles.compute_gc) or
                     (mode == "pack-all" and orig_tid in side_tids)) else orig_tid)
      gpu_exec_by_target[(pid, target_tid)].append((idx, orig_tid, id(ev), {
        **ev, "args": dict(ev.get("args", {}))
      }))
    elif ph == "f" and cat == "ac2g":
      ac2g_f_events.append(dict(ev))
    else:
      out_events.append(ev)

  spill_counts, relocated_counts = Counter(), Counter()
  corr_to_new_tid, corr_ts_to_new_tid, orig_id_to_new_tid = {}, {}, {}
  exec_by_final_tid = defaultdict(list)
  active_tids, spill_lanes = defaultdict(set), defaultdict(set)

  for (pid, target_tid), items in gpu_exec_by_target.items():
    roles = roles_by_pid[pid]
    items.sort(key=lambda x: (x[3]["ts"], -x[3]["dur"], x[0]))
    lane_last_end: list[float] = []
    for _, orig_tid, orig_id, ev in items:
      ts, end = ev["ts"], ev["ts"] + ev["dur"]
      lane_idx = next((i for i, e in enumerate(lane_last_end) if ts >= e - EPS_US),
                      len(lane_last_end))
      if lane_idx == len(lane_last_end):
        lane_last_end.append(end)
      else:
        lane_last_end[lane_idx] = end

      if lane_idx == 0:
        new_tid: Any = target_tid
      else:
        new_tid = f"{target_tid}_ov{lane_idx}"
        spill_counts[(pid, target_tid)] += 1
        spill_lanes[(pid, target_tid)].add(lane_idx)

      if new_tid != orig_tid:
        relocated_counts[(pid, orig_tid, new_tid)] += 1
        ev["args"]["orig_tid"] = orig_tid
        ev["args"]["tp_overlap_role"] = roles.role_of(orig_tid)

      ev["tid"] = new_tid
      active_tids[pid].add(new_tid)
      exec_by_final_tid[(pid, new_tid)].append(ev)
      out_events.append(ev)
      orig_id_to_new_tid[orig_id] = new_tid
      if (corr := ev["args"].get("correlation")) is not None:
        corr_to_new_tid[(pid, orig_tid, corr)] = new_tid
        corr_ts_to_new_tid[(pid, orig_tid, corr, ev["ts"])] = new_tid

  rewritten_ac2g = 0
  for f_ev in ac2g_f_events:
    corr = f_ev.get("id")
    new_tid = corr_ts_to_new_tid.get((f_ev["pid"], f_ev["tid"], corr, f_ev.get("ts")))
    if new_tid is None:
      new_tid = corr_to_new_tid.get((f_ev["pid"], f_ev["tid"], corr))
    if new_tid is not None and new_tid != f_ev["tid"]:
      f_ev["tid"] = new_tid
      rewritten_ac2g += 1
    out_events.append(f_ev)

  added_op_annotations = 0
  if per_op_annotations:

    def add_op_ann(pid, inv, name, tid, evs, **extra):
      nonlocal added_op_annotations
      if tid is None or not evs:
        return
      s, en = min(e["ts"] for e in evs), max(e["ts"] + e["dur"] for e in evs)
      gpu_annotations.append({
        "ph": "X",
        "cat": "gpu_user_annotation",
        "name": name,
        "pid": pid,
        "tid": tid,
        "ts": s,
        "dur": en - s,
        "args": {
          "tp_overlap_invocation": inv.idx,
          "projection": inv.label,
          "op_name": inv.op_name,
          **extra
        },
      })
      added_op_annotations += 1

    for pid, invs in invocations_by_pid.items():
      roles = roles_by_pid[pid]
      for inv in invs:
        if mode == "pack-all":
          lane0 = [e for e in inv.all_events if orig_id_to_new_tid.get(id(e)) == roles.main_compute]
          add_op_ann(pid, inv, f"TP-Overlap [{inv.label}] ({inv.op_name})", roles.main_compute,
                     lane0)
        else:
          gc_tid = roles.main_compute if mode == "merge-compute" else roles.compute_gc
          gc_extra = {"orig_stream": roles.compute_gc} if mode == "merge-compute" else {}
          for tag, tid, evs, extra in (
            ("GC-Compute", gc_tid, inv.compute, gc_extra),
            ("CE-DMA", roles.ce_dma, inv.ce, {}),
            ("Comm-GC", roles.comm_gc, inv.comm, {}),
          ):
            add_op_ann(pid, inv, f"TP-Overlap [{inv.label}] {tag} ({inv.op_name})", tid, evs,
                       **extra)

  _ensure_no_partial_annotation_overlaps(gpu_annotations, exec_by_final_tid)
  for ann in gpu_annotations:
    active_tids[ann["pid"]].add(ann["tid"])
    out_events.append(ann)

  added_sync_slices = added_sync_flows = 0
  if annotate_sync or add_sync_flows:
    for pid, roles in roles_by_pid.items():
      sync_slices, flow_evs = _build_inferred_sync_and_flows(invocations_by_pid[pid], roles,
                                                             main_evs_by_pid[pid],
                                                             orig_id_to_new_tid, annotate_sync,
                                                             add_sync_flows,
                                                             starvation_threshold_us)
      if annotate_sync:
        sync_slices = _drop_overlapping_inferred_sync(sync_slices, exec_by_final_tid)
        added_sync_slices += len(sync_slices)
        for sl in sync_slices:
          active_tids[sl["pid"]].add(sl["tid"])
          out_events.append(sl)
      if add_sync_flows:
        added_sync_flows += len(flow_evs) // 2
        out_events.extend(flow_evs)

  def emit_track(pid, tid, sort_idx, name, pid_tracks, emitted):
    out_events.extend((
      {
        "ph": "M",
        "pid": pid,
        "tid": tid,
        "name": "thread_name",
        "args": {
          "name": name
        }
      },
      {
        "ph": "M",
        "pid": pid,
        "tid": tid,
        "name": "thread_sort_index",
        "args": {
          "sort_index": sort_idx
        }
      },
    ))
    pid_tracks.append({"tid": tid, "sort_index": sort_idx, "name": name})
    emitted.add(tid)

  track_order_summary = {}
  for pid, roles in sorted(roles_by_pid.items(), key=lambda x: str(x[0])):
    ordered_base = []
    if roles.main_compute is not None:
      lbl = (f"stream {roles.main_compute} + GC-Compute (st{roles.compute_gc}) [Main+GEMM]"
             if mode == "merge-compute" and roles.compute_gc is not None else
             f"stream {roles.main_compute} [Packed Main + TP-Overlap Lane 0]" if mode == "pack-all"
             and roles.side_streams() else f"stream {roles.main_compute} [Main Compute]")
      ordered_base.append((roles.main_compute, 10, lbl))
    for tid, sort_idx, tag, allowed in (
      (roles.compute_gc, 20, "TP-Overlap Compute GC", ("align", )),
      (roles.ce_dma, 30, "TP-Overlap Copy Engine P2P DMA", ("align", "merge-compute")),
      (roles.comm_gc, 40, "TP-Overlap Comm GC Reduce", ("align", "merge-compute")),
      (roles.barrier_tp4, 45, "TP4 Barrier", ("align", "merge-compute")),
      (roles.fallback_comm, 48, "TP-Overlap Fallback Comm", ("align", "merge-compute")),
      (roles.ulysses_a2a, 50, "Ulysses Head-Chunk A2A", ("align", "merge-compute", "pack-all")),
      (roles.nccl_tp, 60, "NCCL TP AllReduce/AllGather", ("align", "merge-compute", "pack-all")),
    ):
      if tid is not None and mode in allowed:
        ordered_base.append((tid, sort_idx, f"stream {tid} [{tag}]"))
    ordered_base.extend(
      (t, 200 + i * 10, f"stream {t} [Other/Aux]") for i, t in enumerate(roles.other_streams))

    pid_tracks, emitted = [], set()
    for base_tid, base_sort, base_name in ordered_base:
      if base_tid in active_tids[pid]:
        emit_track(pid, base_tid, base_sort, base_name, pid_tracks, emitted)
      for lane_idx in sorted(spill_lanes.get((pid, base_tid), ())):
        sp_tid = f"{base_tid}_ov{lane_idx}"
        if sp_tid in active_tids[pid]:
          sp_name = (f"stream {base_tid} [TP-Overlap Packed Lane {lane_idx}]"
                     if mode == "pack-all" and base_tid == roles.main_compute else
                     f"stream {base_tid} [Overlap Spill #{lane_idx}]")
          emit_track(pid, sp_tid, base_sort + lane_idx, sp_name, pid_tracks, emitted)
    for extra_tid in sorted(active_tids[pid] - emitted, key=_tid_sort_key):
      emit_track(pid, extra_tid, 500, f"stream {extra_tid}", pid_tracks, emitted)
    track_order_summary[str(pid)] = sorted(pid_tracks, key=lambda x: x["sort_index"])

  out_trace = {k: v for k, v in trace.items() if k != "traceEvents"}
  out_trace["traceEvents"] = out_events
  summary = {
    "mode": mode,
    "annotate_sync": annotate_sync,
    "add_sync_flows": add_sync_flows,
    "per_op_annotations": per_op_annotations,
    "orig_events": len(orig_events),
    "out_events": len(out_events),
    "roles": {
      str(pid): r.to_dict()
      for pid, r in roles_by_pid.items()
    },
    "invocations_detected": {
      str(pid): len(invs)
      for pid, invs in invocations_by_pid.items()
    },
    "relocated_gpu_events": {
      f"pid{p}:{o}->{n}": c
      for (p, o, n), c in sorted(relocated_counts.items(), key=lambda x: str(x[0]))
    },
    "overlap_spills": {
      f"pid{p}:base{t}": c
      for (p, t), c in sorted(spill_counts.items(), key=lambda x: str(x[0]))
    },
    "rewritten_ac2g_flows": rewritten_ac2g,
    "dropped_bridging_annotations": dropped_bridging,
    "added_op_annotations": added_op_annotations,
    "added_inferred_sync_slices": added_sync_slices,
    "added_sync_flow_arrows": added_sync_flows,
    "track_order": track_order_summary,
  }
  return out_trace, summary


def verify_invariants(orig_trace: dict[str, Any], out_trace: dict[str, Any]) -> dict[str, Any]:
  """Verify strict conservation, overlap, annotation nesting, and ac2g invariants."""

  def count_exec(evs: Sequence[dict[str, Any]]) -> Counter[str]:
    return Counter(e["cat"] for e in evs if e.get("ph") == "X" and e.get("cat") in GPU_EXEC_CATS)

  orig_evs, out_evs = orig_trace.get("traceEvents", []), out_trace.get("traceEvents", [])
  orig_exec, out_exec = count_exec(orig_evs), count_exec(out_evs)
  exec_conserved = orig_exec == out_exec

  by_lane, ann_by_lane = defaultdict(list), defaultdict(list)
  exec_corr_tids, exec_corr_ts_tids = defaultdict(set), defaultdict(set)
  gpu_pids = _discover_gpu_pids(out_evs)
  for ev in out_evs:
    if ev.get("pid") not in gpu_pids or ev.get("ph") != "X":
      continue
    cat = ev.get("cat")
    if cat in GPU_EXEC_CATS or cat == "tp_overlap_inferred_sync":
      by_lane[(ev["pid"], ev["tid"])].append((ev["ts"], ev["ts"] + ev["dur"]))
      if cat in GPU_EXEC_CATS and (corr := ev.get("args", {}).get("correlation")) is not None:
        exec_corr_tids[(ev["pid"], corr)].add(ev["tid"])
        exec_corr_ts_tids[(ev["pid"], corr, ev["ts"])].add(ev["tid"])
    elif cat == "gpu_user_annotation":
      ann_by_lane[(ev["pid"], ev["tid"])].append((ev["ts"], ev["ts"] + ev["dur"]))

  exec_overlaps = 0
  for ivs in by_lane.values():
    ivs.sort()
    max_end = -1.0
    for s, en in ivs:
      exec_overlaps += int(s < max_end - EPS_US)
      max_end = max(max_end, en)

  ann_partial_overlaps = 0
  for key, anns in ann_by_lane.items():
    if not (ivs := by_lane.get(key)):
      continue
    starts = [x[0] for x in ivs]
    for a_s, a_e in anns:
      lo = max(0, bisect.bisect_right(starts, a_s) - 2)
      hi = bisect.bisect_left(starts, a_e - EPS_US)
      ann_partial_overlaps += sum(
        e_e > a_s + EPS_US and e_s < a_e - EPS_US and (e_s < a_s - EPS_US or e_e > a_e + EPS_US)
        for e_s, e_e in ivs[lo:min(len(ivs), hi + 1)])

  ac2g_checked = ac2g_mismatches = 0
  for ev in out_evs:
    if ev.get("pid") not in gpu_pids or ev.get("ph") != "f" or ev.get("cat") != "ac2g":
      continue
    corr = ev.get("id")
    exp_tids = exec_corr_ts_tids.get((ev["pid"], corr, ev.get("ts"))) or exec_corr_tids.get(
      (ev["pid"], corr))
    if exp_tids:
      ac2g_checked += 1
      ac2g_mismatches += int(ev["tid"] not in exp_tids)

  return {
    "exec_conserved":
    exec_conserved,
    "orig_exec_counts":
    dict(orig_exec),
    "out_exec_counts":
    dict(out_exec),
    "same_lane_exec_overlaps":
    exec_overlaps,
    "annotation_partial_overlaps":
    ann_partial_overlaps,
    "ac2g_checked":
    ac2g_checked,
    "ac2g_tid_mismatches":
    ac2g_mismatches,
    "all_ok": (exec_conserved and exec_overlaps == 0 and ann_partial_overlaps == 0
               and ac2g_mismatches == 0),
  }


def _default_output_path(inp: Path, mode: str, annotate_sync: bool) -> Path:
  tag = f"{mode}_sync" if annotate_sync else mode
  for ext in (".pt.trace.json.gz", ".pt.trace.json", ".trace.json.gz", ".trace.json", ".json.gz",
              ".json"):
    if inp.name.endswith(ext):
      return inp.with_name(f"{inp.name[:-len(ext)]}.perfetto_{tag}{ext}")
  return inp.with_name(f"{inp.name}.perfetto_{tag}.json.gz")


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
    description="Convert SM120 Green-Context TP-Overlap torch.profiler traces for Perfetto.")
  parser.add_argument("input", type=Path, help="Input .trace.json[.gz] or .pt.trace.json[.gz]")
  parser.add_argument("-o", "--output", type=Path, default=None, help="Output trace path")
  parser.add_argument("--mode",
                      choices=("merge-compute", "align", "pack-all"),
                      default="merge-compute",
                      help="Track layout mode (default: merge-compute)")
  parser.add_argument("--annotate-sync",
                      action="store_true",
                      help="Add [inferred] MemOp/event wait slices in tp_overlap_inferred_sync")
  parser.add_argument("--add-sync-flows",
                      action="store_true",
                      help="Add cross-stream comm_tp2_ce.cu dependency flow arrows")
  parser.add_argument("--no-per-op-annotations",
                      action="store_true",
                      help="Do not emit per-projection TP-Overlap gpu_user_annotation bars")
  parser.add_argument("--starvation-threshold-us",
                      type=float,
                      default=10.0,
                      help="Inter-GEMM gap threshold (us) for CPU starvation (default: 10.0)")
  parser.add_argument("--no-verify",
                      action="store_false",
                      dest="verify",
                      default=True,
                      help="Skip conservation/overlap/flow invariant checks before saving")
  args = parser.parse_args(argv)

  out = args.output or _default_output_path(args.input, args.mode, args.annotate_sync)
  orig_trace = _load_trace(args.input)
  out_trace, summary = convert_trace(orig_trace,
                                     mode=args.mode,
                                     annotate_sync=args.annotate_sync,
                                     add_sync_flows=args.add_sync_flows,
                                     per_op_annotations=not args.no_per_op_annotations,
                                     starvation_threshold_us=args.starvation_threshold_us)
  invariants = verify_invariants(orig_trace, out_trace) if args.verify else {}
  _save_trace(out_trace, out)
  print(
    json.dumps(
      {
        "input": str(args.input),
        "output": str(out),
        "summary": summary,
        "invariants": invariants
      },
      indent=2))
  if args.verify and not invariants.get("all_ok", False):
    print("ERROR: Invariant verification FAILED!", file=sys.stderr)
    return 2
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
