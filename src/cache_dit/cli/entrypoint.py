"""The generate CLI parser and its post-processing entry point."""

import argparse

from ..caching.cache_contexts.calibrators import normalize_calibrator_type
from ..config_specs import parse_compile_params, parse_quantize_params
from ..distributed.config import validate_tp_compatibility
from ..launch_config import LaunchConfig, load_launch_config
from .attention import _apply_attn_params
from .cache import (
  _resolve_cli_cache_params,
  parse_cli_calibrator_params,
  resolve_calibrator_params,
)
from .compile import _resolve_cli_compile
from .extra import _resolve_cli_extra, parse_extra_params
from .offload import _resolve_cli_offload, parse_offload_params
from .parallel import _resolve_cli_parallelism, _validate_cfg_parallel_args
from .params import pairs_parser, parse_attn_params, parse_cache_params
from .quantize import _resolve_cli_quantization, parse_quant_communicate_params
from .sampling import _resolve_cli_sampling, parse_sampling_params


def get_args(parse: bool = True, ) -> argparse.ArgumentParser | argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--model-path",
                      type=str,
                      default=None,
                      help="Override model path if provided")
  parser.add_argument("--controlnet-path",
                      type=str,
                      default=None,
                      help="Override controlnet model path if provided")
  parser.add_argument("--lora-path",
                      type=str,
                      default=None,
                      help="Override lora model path if provided")
  parser.add_argument("--transformer-path",
                      type=str,
                      default=None,
                      help="Override transformer model path if provided")
  parser.add_argument("--image-path",
                      type=str,
                      default=None,
                      help="Override image path if provided")
  parser.add_argument(
    "--prompt-enhancer",
    type=str,
    default=None,
    help=("Local path of an optional prompt-enhancer repository. When set, the models that own "
          "such a step expand the prompt with it instead of rendering the prompt as given; the "
          "per-model docstring says where the weights come from and what else changes. Off by "
          "default: the expanded caption is a different input distribution, and the enhancer is "
          "18-19 GiB that no `--parallel-config` option covers."),
  )
  parser.add_argument("--mask-image-path",
                      type=str,
                      default=None,
                      help="Override mask image path if provided")
  parser.add_argument(
    "--last-image-path",
    type=str,
    default=None,
    help=("Path of the *last* frame for first/last-frame conditioning (MiniMax-H3 `fl2va`, which "
          "takes `image` and `last_image` together)"),
  )
  parser.add_argument(
    "--driving-video-path",
    type=str,
    default=None,
    help=("Path of the driving video for a character-animation model (Wan-Animate-2). Falls back "
          "to `$WAN_ANIMATE_2_DEMO_DIR/template.mp4`, then to frames synthesized from the "
          "reference image"),
  )
  parser.add_argument(
    "--driving-video-fps",
    type=float,
    default=None,
    help="Frame rate of the driving video, used to resample it to the model fps",
  )
  parser.add_argument(
    "--audio-path",
    type=str,
    default=None,
    help=("Path of the driving waveform for a speech-to-video model (Wan2.2-S2V). Falls back to "
          "`$WAN_2_2_S2V_DEMO_DIR/*.wav`, then to the model wav next to the checkpoint"),
  )
  for _flag, _kind in (
    ("--reference-image-path", "image"),
    ("--reference-video-path", "video"),
    ("--reference-audio-path", "audio"),
  ):
    parser.add_argument(
      _flag,
      nargs="+",
      default=None,
      help=(f"Path(s) of {_kind} reference(s) for a reference-conditioned model (MiniMax-H3 "
            "`ref2va`). References are consumed in image -> video -> audio order"),
    )
  parser.add_argument(
    "--launch-config",
    type=str,
    default=None,
    help="Path to a launch YAML covering optimization and sampling sections.",
  )
  parser.add_argument("--prompt",
                      type=str,
                      default=None,
                      help="Override default prompt if provided")
  parser.add_argument(
    "--sampling-config",
    "--sampling-params",
    dest="sampling_params",
    type=parse_sampling_params,
    default=None,
    help="Sampling defaults as k=v pairs, e.g. 'height=1024,width=1024,steps=28'. "
    "Aliases: H/W, steps, frames and fps. Unknown keys are forwarded as pipeline input kwargs.",
  )
  parser.add_argument("--warmup",
                      type=int,
                      default=1,
                      help="Number of warmup steps before measuring performance")
  parser.add_argument(
    "--warmup-num-inference-steps",
    "--warmup-steps",
    type=int,
    default=None,
    help="Number of warmup inference steps per warmup before measuring performance")
  parser.add_argument(
    "--warmup-seed",
    type=int,
    default=None,
    help=(
      "Optional random seed used only for warmup forwards. When set, warmup uses this seed while "
      "formal repeated inference continues to use --sampling-config seed=<n>. This is especially "
      "useful for few-shot SVDQ runs where runtime quantization usually happens during warmup."),
  )
  parser.add_argument(
    "--warmup-prompt",
    type=str,
    default=None,
    help=("Optional prompt used only for warmup forwards. When set, warmup uses this prompt while "
          "formal repeated inference continues to use --prompt or the model default prompt."),
  )
  parser.add_argument("--repeat",
                      type=int,
                      default=1,
                      help="Number of times to repeat the inference for performance measurement")
  parser.add_argument("--save-path",
                      type=str,
                      default=None,
                      help="Path to save the generated output, e.g., output.png or output.mp4")

  parser.add_argument(
    "--cache-config",
    "--cache-params",
    dest="cache_params",
    type=parse_cache_params,
    default=None,
    help="Enable Cache Acceleration; options as a comma separated key=value list whose optional "
    "'type' key selects DBCache, SeaCache or SoftCache. The type may also be the first bare entry, "
    "e.g. 'DBCache,rdt=0.2'. Keys include Fn, Bn, rdt, ws, wi, mc, mcc, scm, steps_mask and "
    "SeaCache/SoftCache-specific options.",
  )
  parser.add_argument("--cache-summary",
                      "--summary",
                      action="store_true",
                      default=False,
                      help="Enable Cache Summary logging")
  parser.add_argument(
    "--calibrator-config",
    "--calibrator-params",
    dest="calibrator_params",
    type=parse_cli_calibrator_params,
    default=None,
    help="Enable a DBCache calibrator (requires --cache-config); options as a comma separated "
    "key=value list whose 'type' key selects the calibrator (it may also be the first bare entry): "
    "taylorseer, dmd, foca, svd, hicache, brace, bezicast, or residual_motion.",
  )
  parser.add_argument(
    "--quantize-config",
    "--quantize-params",
    dest="quantize_params",
    type=parse_quantize_params,
    default=None,
    help="Quantize the transformer and optionally the primary text encoder. The first bare entry "
    "selects the transformer type, e.g. 'float8_per_row,text:float8_wo'. Other keys include "
    "backend, exclude_layers, regional_quantize, per_tensor_fallback (TorchAO FP8 on the default "
    "PyTorch DTensor TP path; ignored by native zero-DTensor TP), fp8_fused_mlp (TP only on the "
    "explicit native zero-DTensor runtime) and fp4_fused_mlp. precision_plan takes "
    "pattern:type pairs separated by '+' (e.g. 'precision_plan=attn.to_q:float8_weight_only'), "
    "observer takes true/false or key=value pairs (e.g. 'observer=json_path=/tmp/obs.json'), "
    "and fp4_kwargs takes key=value pairs (e.g. 'fp4_kwargs=weight_scale_search=4o6'). "
    "auto_precision takes auto_precision=policy=fixed_role+high_quant_type=...+budget_ratio=... or "
    "auto_precision=plan_path=<path> (policy=replay is implied by plan_path), plus budget_scope; "
    "it requires an explicit quant_type in the same group, backend=cache_dit and a native "
    "FP8/NVFP4 type, cannot be combined with precision_plan or observer, and "
    "auto_precision=enabled=false may appear alone. Only fixed_role and replay are accepted on "
    "the CLI/YAML; policy=observer, policy=gradient, calibration_fn, allocator, score_aggregation "
    "and the gradient-only keys are Python-only. Pass a plan_path containing ',' or '+' through "
    "a --launch-config YAML auto_precision mapping. "
    "Common values: 'float8' "
    "(= float8_per_row), 'float8,cache_dit', 'float8_weight_only,cache_dit', 'nvfp4', "
    "'nvfp4_weight_only,cache_dit', 'fp6_weight_only', 'fp6_w6a6', 'SVDQ,rank=32' (NVFP4 DQ on "
    "sm120, else INT4 DQ), and 'w8a8_npu' for single-device Ascend generate or serve. VAE "
    "quantization is not supported.",
  )
  parser.add_argument(
    "--explain-quant-plan",
    action="store_true",
    default=False,
    help="Write a read-only audit report of the native precision_plan selection to "
    "quant_plan_report.json next to --save-path (or ./quant_plan_report.json) before "
    "quantizing, then continue the normal run. Requires --quantize-config with native "
    "cache_dit FP8/NVFP4 quantization; the report never changes the selected layers.",
  )
  parser.add_argument(
    "--quant-coverage-report",
    nargs="?",
    const=True,
    default=None,
    metavar="PATH",
    help="Write a JSON report of the actual quantized transformer linears to PATH, or to "
    "quant_coverage_report.json next to --save-path (or ./quant_coverage_report.json) when "
    "PATH is omitted. The report contains layer_coverage (layer count ratio) and "
    "param_coverage (weight-element ratio). Requires --quantize-config with transformer "
    "quantization. Supports local single-process runs including --cache-config; Ray and "
    "multi-process parallel runs are rejected.",
  )
  parser.add_argument(
    "--quant-min-coverage",
    type=float,
    default=None,
    metavar="FLOAT",
    help="Fail-closed gate on the report's param_coverage (min_param_coverage field): after "
    "writing the coverage report, raise an error when param_coverage is below this finite "
    "threshold in [0, 1]. Requires --quantize-config with transformer quantization and "
    "automatically enables the default quant_coverage_report.json report when "
    "--quant-coverage-report is omitted. Supports local single-process runs including "
    "--cache-config; Ray and multi-process parallel runs are rejected.",
  )
  parser.add_argument(
    "--svdq-config",
    "--svdq-params",
    dest="svdq_params",
    type=pairs_parser("--svdq-config", "'smooth_strategy=few_shot,runtime_kernel=cute'"),
    default=None,
    help="SVDQuant algorithm options as k=v pairs, requires an svdq_* quant_type. Includes smooth, "
    "runtime, calibration and fusion options. All layerwise offload and placement options belong "
    "to --offload-config type=svdq.",
  )

  parser.add_argument(
    "--parallel-config",
    "--parallel-params",
    dest="parallel_params",
    type=pairs_parser("--parallel-config", "'ulysses=2,ring=1,tp=1'", allow_empty=False),
    default=None,
    help="Enable parallelism; options as a comma separated key=value list. The degrees are "
    "'ulysses', 'ring' and 'tp' (their product times 'cfg' must equal the number of "
    "processes). 'cfg=2' (alias 'cfg_size=2') runs two classifier-free guidance branches "
    "with torchrun. Components: "
    "'vae=true', 'text=true', 'controlnet=true'. Plain 'tp=N' keeps the default PyTorch DTensor "
    "TP path. 'tp_overlap=true' or 'tp_sequence_parallel=true' explicitly opts into the native "
    "zero-DTensor TP runtime: 'tp_overlap=true' enables SM120 GEMM + PCIe AllReduce/RS/AG "
    "overlap on TP2/TP4/TP8, and 'tp_sequence_parallel=true' enables 2D sequence parallelism in "
    "the TP group. 'local_weight_shards=true' initializes supported TP weights from CPU slices. "
    "Ulysses and Ring options are accepted too.",
  )
  parser.add_argument(
    "--launcher",
    choices=["auto", "ray", "local"],
    default="auto",
    help="How to start workers when --parallel-config needs several processes and the run is not "
    "already under torchrun: on CUDA, 'auto' prefers Ray when installed; on Ascend, it uses local "
    "subprocesses. 'ray' is CUDA-only for multi-device launches. 'local' spawns local processes.",
  )
  parser.add_argument(
    "--ray-device",
    choices=("cuda", "npu"),
    default="cuda",
    help="Accelerator for Ray workers. 'npu' runs text-to-image or flux2_klein_4b_edit "
    "on one NPU with BF16 source weights.",
  )
  parser.add_argument(
    "--attn-config",
    "--attn-params",
    dest="attn_params",
    type=parse_attn_params,
    default=None,
    help="Select the attention backend and options as k=v pairs whose first bare entry or 'type' "
    "selects the backend, e.g. 'native' or 'ffpa,bits=8'.",
  )
  parser.add_argument(
    "--quant-communicate-config",
    "--quant-comm-config",
    "--quant-communicate-params",
    "--quant-comm-params",
    dest="quant_communicate_params",
    type=parse_quant_communicate_params,
    default=None,
    help="Ulysses low-precision communication options as k=v pairs, e.g. "
    "'bits=6,quant_type=per_group_32,quantize_k=false'",
  )
  parser.add_argument(
    "--offload-config",
    "--offload-params",
    dest="offload_params",
    type=parse_offload_params,
    default=None,
    help="Select one offload mode and its options: layerwise, svdq, cpu_offload, "
    "sequential_cpu_offload, adaln_host, adaln_online or device_map. Example: "
    "'layerwise,text=true,async_transfer=true,transfer_buckets=4'. Layerwise and SVDQ default to "
    "async_transfer=true and transfer_buckets=4.",
  )
  parser.add_argument(
    "--extra-config",
    "--extra-params",
    dest="extra_params",
    type=parse_extra_params,
    default=None,
    help="Miscellaneous optimization options as k=v pairs, e.g. "
    "'vae_tiling=true,vae_slicing=false'.",
  )
  parser.add_argument(
    "--compile-config",
    "--compile-params",
    dest="compile_params",
    type=parse_compile_params,
    default=None,
    help="Compile components and options, e.g. 'transformer,vae' or "
    "'transformer,text,vae,repeated_blocks=true,dynamic=false'. Components: transformer, text, "
    "text_encoder, vae and controlnet. Options: repeated_blocks, dynamic, cuda_graph, full_graph "
    "and max_autotune. Options without components default to transformer.",
  )
  parser.add_argument(
    "--compile",
    action="store_true",
    default=False,
    help=
    "Compatibility switch that compiles only the transformer, using repeated blocks by default.",
  )

  parser.add_argument("--track-memory",
                      "--mem",
                      action="store_true",
                      default=False,
                      help="Track and report peak GPU memory usage")
  parser.add_argument("--profile",
                      action="store_true",
                      default=False,
                      help="Enable profiling with torch.profiler")
  parser.add_argument("--profile-name",
                      type=str,
                      default=None,
                      help="Name for the profiling session")
  parser.add_argument("--profile-dir",
                      type=str,
                      default=None,
                      help="Directory to save profiling results")
  parser.add_argument("--profile-activities",
                      type=str,
                      nargs="+",
                      default=["CPU", "GPU"],
                      choices=["CPU", "GPU", "MEM"],
                      help="Activities to profile (CPU, GPU, MEM)")
  parser.add_argument("--profile-with-stack",
                      action="store_true",
                      default=True,
                      help="profile with stack for better traceability")
  parser.add_argument("--profile-record-shapes",
                      action="store_true",
                      default=True,
                      help="profile record shapes for better analysis")
  parser.add_argument("--disable-fuse-lora",
                      action="store_true",
                      default=False,
                      help="Disable fuse_lora even if lora weights are provided.")

  args_or_parser = parser.parse_args() if parse else parser
  if parse:
    return maybe_postprocess_args(args_or_parser)
  return args_or_parser


def get_base_args(parse: bool = True) -> argparse.Namespace | argparse.ArgumentParser:
  return get_args(parse=parse)


def maybe_postprocess_args(args: argparse.Namespace) -> argparse.Namespace:
  if args.launch_config is not None and not isinstance(args.launch_config, LaunchConfig):
    args.launch_config = load_launch_config(args.launch_config)
  if isinstance(args.launch_config, LaunchConfig):
    args.launch_config.apply_to_args(args)
  _resolve_cli_sampling(args)
  _resolve_cli_offload(args)
  _resolve_cli_compile(args)
  _resolve_cli_cache_params(args)
  _resolve_cli_parallelism(args)
  _resolve_cli_quantization(args)
  from ..quantization.coverage_report import validate_quant_coverage_args
  validate_quant_coverage_args(args)
  validate_tp_compatibility(
    tp_overlap=args.tp_overlap,
    tp_sequence_parallel=args.tp_sequence_parallel,
    tp_size=args.parallel_degrees["tp"],
    ulysses_async=args.ulysses_async,
    quant_type=args.quantize_type if args.quantize else None,
    # TODO(tp-sp): also forward svdq_kwargs offload flags into CLI validate_tp_compatibility.
    offload_type=args.offload_type,
    svdq_few_shot=str((args.svdq_kwargs or {}).get("smooth_strategy", "")).lower() == "few_shot",
  )
  if args.ulysses_head_chunk and args.ulysses_head_chunk_groups != 1 and args.cuda_graph:
    raise ValueError("ulysses_head_chunk=True does not support cuda_graph=True unless "
                     "ulysses_head_chunk_groups=1.")
  _resolve_cli_extra(args)
  _apply_attn_params(args)
  _validate_cfg_parallel_args(args)

  raw_calibrator = args.calibrator_params
  args.calibrator = None
  args.calibrator_fields = None
  if raw_calibrator is not None:
    if not args.cache:
      raise ValueError(f"--calibrator-config type={raw_calibrator['type']} requires "
                       f"--cache-config, e.g. type=DBCache.")
    args.calibrator = normalize_calibrator_type(raw_calibrator["type"])
    options = {key: text for key, text in raw_calibrator.items() if key != "type"}
    args.calibrator_fields = resolve_calibrator_params(args.calibrator, options)

  return args


def preflight_quantize_config(args: argparse.Namespace) -> None:
  """Validate the CLI quantization configs before any model weights are loaded.

  ``generate`` and ``serve`` build their ``QuantizeConfig`` objects only after the
  pipeline is loaded. Building the same configs during argument post-processing turns
  an unsupported backend or quant_type (for example a CPU-only host without the
  compiled CUDA extension) into a readable CLI error before weights are materialized.

  :param args: Post-processed CLI arguments.
  :raises QuantizeBackendUnsupportedError: If the requested quantization backend cannot
      serve the requested quant_type on this host.
  """

  if getattr(args, "task", None) == "list":
    return
  from .quantize import (
    _quantize_fields,
    _text_encoder_exclude_layers,
    _text_encoder_fp4_kwargs,
    build_quantize_config,
  )
  from ..quantization.config import QuantizeConfig

  quant_type = getattr(args, "quantize_type", None)
  if getattr(args, "quantize", False) and quant_type not in ("bitsandbytes_4bit", "bnb_4bit"):
    config = build_quantize_config(args)
    QuantizeConfig.expand_configs(config)
  text_type = _quantize_fields(args).get("text_encoder")
  if text_type not in (None, "bitsandbytes_4bit", "bnb_4bit"):
    config = build_quantize_config(
      args,
      quant_type=text_type,
      svdq_kwargs=None,
      fp8_fused_mlp=False,
      fp4_fused_mlp=False,
      fp4_kwargs=_text_encoder_fp4_kwargs(args, text_type),
      exclude_layers=_text_encoder_exclude_layers(),
    )
    QuantizeConfig.expand_configs(config)
