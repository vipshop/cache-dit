"""Unit tests for bench/profile/tp_overlap/convert_tp_overlap_trace.py."""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT_PATH = (Path(__file__).resolve().parents[2] / "bench" / "profile" / "tp_overlap" /
                "convert_tp_overlap_trace.py")
_SPEC = importlib.util.spec_from_file_location("convert_tp_overlap_trace", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

convert_trace, verify_invariants, cli_main = _MOD.convert_trace, _MOD.verify_invariants, _MOD.main


def _ev(name, tid, ts, dur, cat="kernel", **args):
  return {
    "ph": "X",
    "cat": cat,
    "name": name,
    "pid": 0,
    "tid": tid,
    "ts": ts,
    "dur": dur,
    "args": {
      "stream": tid,
      **args
    }
  }


def _ann(name, tid, ts, dur, ext=10):
  return {
    "ph": "X",
    "cat": "gpu_user_annotation",
    "name": name,
    "pid": 0,
    "tid": tid,
    "ts": ts,
    "dur": dur,
    "args": {
      "External id": ext
    }
  }


def _ac2g(corr, tid, ts):
  return {
    "ph": "f",
    "id": corr,
    "pid": 0,
    "tid": tid,
    "ts": ts,
    "cat": "ac2g",
    "name": "ac2g",
    "bp": "e"
  }


def _base_trace(events):
  return {
    "schemaVersion":
    1,
    "displayTimeUnit":
    "ms",
    "traceEvents": [
      {
        "ph": "M",
        "pid": 0,
        "tid": 0,
        "name": "process_labels",
        "args": {
          "labels": "GPU 0"
        }
      },
      {
        "ph": "M",
        "pid": 100,
        "tid": 0,
        "name": "process_labels",
        "args": {
          "labels": "CPU"
        }
      },
      *events,
    ],
  }


@pytest.mark.parametrize("mode", ["merge-compute", "align", "pack-all"])
def test_unsorted_pdl_ac2g_and_sync_invariants(mode):
  """Verify sorting, PDL spill, ac2g rewrite, envelope nesting, and inferred sync isolation."""
  tr = _base_trace([
    # Intentionally unsorted on Compute GC stream 161 with 2 us PDL overlap.
    _ev("nvjet_sm120_gemm", 161, 108.0, 20.0, context=5, correlation=2),
    _ev("nvjet_sm120_gemm", 161, 100.0, 10.0, context=5, correlation=1),
    _ev("cache_dit::gc_tp::bf16_add_inplace_kernel",
        161,
        160.0,
        2.0,
        context=5,
        grid=[128, 1, 1],
        correlation=3),
    _ev("Memcpy PtoP (Device -> Device)",
        155,
        112.0,
        30.0,
        cat="gpu_memcpy",
        fromDevice=0,
        toDevice=1,
        correlation=4),
    _ev("cache_dit::gc_tp::bf16_add_inplace_kernel",
        158,
        135.0,
        15.0,
        context=4,
        grid=[8, 1, 1],
        correlation=5),
    _ev("triton_per_fused_rms_norm", 7, 50.0, 20.0, context=1, correlation=6),
    _ev("triton_per_fused_rms_norm", 7, 170.0, 25.0, context=1, correlation=7),
    # Ends mid-tail to verify binary-search envelope expansion; side bars bridge across Tmid.
    _ann("## Call CompiledFxGraph None ##", 7, 50.0, 111.0),
    _ann("## Call CompiledFxGraph None ##", 155, 112.0, 200.0),
    _ann("## Call CompiledFxGraph None ##", 158, 135.0, 200.0),
    _ann("custom_block_span", 161, 100.0, 120.0),
    _ac2g(1, 161, 100.0),
    _ac2g(2, 161, 108.0),
    _ac2g(3, 161, 160.0),
    _ac2g(4, 155, 112.0),
    _ac2g(5, 158, 135.0),
  ])
  out, summ = convert_trace(tr, mode=mode, annotate_sync=True, add_sync_flows=True)
  inv = verify_invariants(tr, out)

  assert inv["all_ok"], inv
  roles = summ["roles"]["0"]
  assert (roles["compute_gc"], roles["ce_dma"], roles["comm_gc"]) == (161, 155, 158)
  assert summ["dropped_bridging_annotations"] == 3
  assert sum(summ["overlap_spills"].values()) >= 1
  assert summ["added_inferred_sync_slices"] >= 1 and summ["added_sync_flow_arrows"] >= 1

  evs = out["traceEvents"]
  gemms = [e for e in evs if e.get("ph") == "X" and e.get("name") == "nvjet_sm120_gemm"]
  assert len(gemms) == 2 and all(e["args"]["stream"] == 161 for e in gemms)
  if mode != "align":
    assert all(e["args"]["orig_tid"] == 161 and e["args"]["tp_overlap_role"] == "compute_gc"
               for e in gemms)
  syncs = [e for e in evs if e.get("cat") == "tp_overlap_inferred_sync"]
  assert syncs and all(e["name"].startswith("[inferred]") and e["args"]["inferred"] for e in syncs)
  flows = [e for e in evs if e.get("cat") == "tp_overlap_sync_flow"]
  assert flows and all(e["id"] >= 900_000_000 for e in flows)


def test_cuda_only_projection_classification():
  """Verify attn.to_out vs ffn.down_proj detection without any CPU ops or External ids."""
  tr = _base_trace([
    _ev("flash_fwd_splitkv_kernel", 7, 10.0, 30.0, context=1),
    _ev("cutlass::device_kernel<GemmUniversal>", 168, 45.0, 20.0, context=5),
    _ev("Memcpy PtoP (Device -> Device)", 162, 55.0, 25.0, cat="gpu_memcpy"),
    _ev("cache_dit::gc_tp::bf16_add_inplace_kernel", 168, 85.0, 2.0, context=5, grid=[128, 1, 1]),
    _ev("triton_per_fused_rms_norm", 7, 90.0, 10.0, context=1),
    _ev("cutlass::device_kernel<GemmUniversal>", 7, 102.0, 40.0, context=1),
    _ev("triton_poi_fused_silu_quant", 7, 144.0, 8.0, context=1),
    _ev("cutlass::device_kernel<GemmUniversal>", 168, 156.0, 20.0, context=5),
    _ev("Memcpy PtoP (Device -> Device)", 162, 166.0, 25.0, cat="gpu_memcpy"),
    _ev("cache_dit::gc_tp::bf16_add_inplace_kernel", 168, 196.0, 2.0, context=5, grid=[128, 1, 1]),
  ])
  out, summ = convert_trace(tr, mode="merge-compute", annotate_sync=True)
  assert verify_invariants(tr, out)["all_ok"]
  assert summ["invocations_detected"]["0"] == 2
  ann_names = [
    e["name"] for e in out["traceEvents"]
    if e.get("cat") == "gpu_user_annotation" and e.get("tid") == 7
  ]
  assert any("TP-Overlap [attn.to_out]" in n for n in ann_names)
  assert any("TP-Overlap [ffn.down_proj]" in n for n in ann_names)


def test_tp4_flashinfer_and_baseline_detection():
  """Verify TP4 barrier/reduce, FlashInfer SM-Push, and baseline tp_overlap=false traces."""
  tr_tp4 = _base_trace([
    _ev("triton_per_fused_rms_norm", 7, 10.0, 10.0, context=1, correlation=1),
    _ev("GemmUniversal", 7, 25.0, 30.0, context=1, correlation=2),
    _ev("Memcpy PtoP (Device -> Device)",
        80,
        30.0,
        40.0,
        cat="gpu_memcpy",
        fromDevice=0,
        toDevice=1,
        correlation=3),
    _ev("cache_dit::gc_tp::tp4_add3_rank_order_kernel", 83, 45.0, 20.0, context=4, correlation=4),
    _ev("cache_dit::gc_tp::tp4_barrier4_kernel", 86, 72.0, 5.0, context=4, correlation=5),
  ])
  out_tp4, summ_tp4 = convert_trace(tr_tp4, mode="merge-compute")
  assert verify_invariants(tr_tp4, out_tp4)["all_ok"]
  r = summ_tp4["roles"]["0"]
  assert (r["main_compute"], r["compute_gc"], r["ce_dma"], r["comm_gc"],
          r["barrier_tp4"]) == (7, None, 80, 83, 86)

  tr_fi = _base_trace([
    _ev("triton_per_fused_rms_norm", 7, 10.0, 10.0, context=1, correlation=1),
    _ev("ipc_tp2_remote_push_kernel", 42, 22.0, 30.0, context=1, correlation=2),
  ])
  out_fi, summ_fi = convert_trace(tr_fi, mode="align")
  assert verify_invariants(tr_fi, out_fi)["all_ok"]
  assert summ_fi["roles"]["0"]["fallback_comm"] == 42

  tr_base = _base_trace([
    _ev("triton_per_fused_rms_norm", 7, 10.0, 10.0),
    _ev("ncclDevKernel_SendRecv", 27, 12.0, 15.0),
    _ev("ncclDevKernel_AllReduce_Sum", 31, 30.0, 20.0),
  ])
  out_base, summ_base = convert_trace(tr_base, mode="align")
  assert verify_invariants(tr_base, out_base)["all_ok"]
  r = summ_base["roles"]["0"]
  assert (r["main_compute"], r["ulysses_a2a"], r["nccl_tp"]) == (7, 27, 31)


def test_cli_roundtrip_trace_json_gz(tmp_path):
  """Verify CLI handles cache_dit.profile .trace.json.gz naming and writes valid gzip JSON."""
  inp = tmp_path / "sample-loop0-window0.trace.json.gz"
  tr = _base_trace([_ev("triton_per_fused_rms_norm", 7, 10.0, 10.0)])
  with gzip.open(inp, "wb") as f:
    f.write(json.dumps(tr).encode("utf-8"))

  assert cli_main([str(inp), "--mode", "merge-compute", "--annotate-sync"]) == 0
  expected_out = tmp_path / "sample-loop0-window0.perfetto_merge-compute_sync.trace.json.gz"
  assert expected_out.exists()
  with gzip.open(expected_out, "rb") as f:
    loaded = json.loads(f.read().decode("utf-8"))
  assert verify_invariants(tr, loaded)["all_ok"]


def test_b2_classification_and_cuda_graph_shared_correlation_ac2g():
  """Verify B2 AG/RS tags and shared cudaGraphLaunch correlation ac2g rewriting."""
  cpu = lambda name, ext, ts: {
    "ph": "X",
    "cat": "cpu_op",
    "name": name,
    "pid": 100,
    "tid": 1,
    "ts": ts,
    "dur": 5.0,
    "args": {
      "External id": ext
    },
  }
  ag, rs = "cache_dit_cuda_ops::overlap_fp8_allgather_gemm", (
    "cache_dit_cuda_ops::overlap_fp8_scaled_gemm_reducescatter")
  tr = _base_trace([
    cpu(ag, 1, 5.0),
    cpu(rs, 2, 40.0),
    cpu(ag, 3, 95.0),
    cpu(rs, 4, 150.0),
    _ev("triton_per_fused_rms_norm", 7, 1.0, 5.0, context=1),
    _ev("GemmUniversal", 7, 10.0, 20.0, context=1),
    _ev("Memcpy PtoP (Device -> Device)", 145, 11.0, 12.0, cat="gpu_memcpy", **{"External id": 1}),
    _ev("persist_d_ws_fwd_cute_fp8_sm120", 7, 32.0, 10.0, context=1),
    _ev("GemmUniversal", 151, 45.0, 20.0, context=5, **{"External id": 2}),
    _ev("Memcpy PtoP (Device -> Device)", 145, 55.0, 20.0, cat="gpu_memcpy", **{"External id": 2}),
    _ev("cache_dit::gc_tp::bf16_add_inplace_kernel",
        151,
        80.0,
        2.0,
        context=5,
        grid=[128, 1, 1],
        **{"External id": 2}),
    _ev("triton_per_fused_rms_norm", 7, 88.0, 8.0, context=1),
    _ev("GemmUniversal", 7, 100.0, 30.0, context=1),
    _ev("Memcpy PtoP (Device -> Device)", 145, 101.0, 12.0, cat="gpu_memcpy", **{"External id": 3}),
    _ev("quantize_swiglu_per_row_kernel", 7, 135.0, 8.0, context=1),
    _ev("GemmUniversal", 151, 155.0, 20.0, context=5, **{"External id": 4}),
    _ev("Memcpy PtoP (Device -> Device)", 145, 165.0, 20.0, cat="gpu_memcpy", **{"External id": 4}),
    _ev("cache_dit::gc_tp::bf16_add_inplace_kernel",
        151,
        190.0,
        2.0,
        context=5,
        grid=[128, 1, 1],
        **{"External id": 4}),
  ])
  out, summ = convert_trace(tr, mode="merge-compute", annotate_sync=True)
  assert verify_invariants(tr, out)["all_ok"] and summ["invocations_detected"]["0"] == 4
  anns = {e["name"] for e in out["traceEvents"] if e.get("cat") == "gpu_user_annotation"}
  assert {
    "TP-Overlap [attn.to_qkv] CE-DMA (overlap_fp8_allgather_gemm)",
    "TP-Overlap [attn.to_out] GC-Compute (overlap_fp8_scaled_gemm_reducescatter)",
    "TP-Overlap [ffn.up_proj] CE-DMA (overlap_fp8_allgather_gemm)",
    "TP-Overlap [ffn.down_proj] GC-Compute (overlap_fp8_scaled_gemm_reducescatter)",
  }.issubset(anns)

  corr = 777
  ac2g_flows = [{
    "ph": "f",
    "cat": "ac2g",
    "id": corr,
    "pid": 0,
    "tid": t,
    "ts": ts,
    "bp": "e"
  } for t, ts in ((7, 10.0), (151, 20.0), (145, 25.0))]
  tr_cg = _base_trace([
    _ev("triton_per_fused_rms_norm", 7, 10.0, 20.0, context=1, correlation=corr),
    _ev("GemmUniversal", 151, 20.0, 20.0, context=5, correlation=corr),
    _ev("Memcpy PtoP (Device -> Device)", 145, 25.0, 10.0, cat="gpu_memcpy", correlation=corr),
    *ac2g_flows,
  ])
  out_cg, summ_cg = convert_trace(tr_cg, mode="merge-compute", annotate_sync=False)
  inv = verify_invariants(tr_cg, out_cg)
  assert inv["all_ok"] and inv["ac2g_checked"] == 3 and summ_cg["rewritten_ac2g_flows"] == 1
  flow = {e["ts"]: e["tid"] for e in out_cg["traceEvents"] if e.get("cat") == "ac2g"}
  assert flow == {10.0: 7, 20.0: "7_ov1", 25.0: 145}
