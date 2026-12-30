"""Coverage for sampling, compile, offload, extra and component quantization params."""

from types import SimpleNamespace

import pytest
import torch

from cache_dit.caching import BlockAdapter
from cache_dit.cli.entrypoint import get_args, maybe_postprocess_args
from cache_dit.cli.offload import _resolve_generic_offload_targets
from cache_dit.config_specs import parse_quantize_params

parser = get_args(parse=False)


def resolve(argv):
  return maybe_postprocess_args(parser.parse_args(argv))


def test_sampling_aliases_defaults_and_pipeline_extras():
  args = resolve([
    "--sampling-config",
    "H=768,W=1024,steps=20,frames=124,fps=24,seed=42,negative_prompt=blur,"
    "skip_negative_prompt=true,generator_device=cpu,guidance_scale=3.5,cfg_normalization=false",
  ])
  assert (args.height, args.width, args.num_inference_steps) == (768, 1024, 20)
  assert (args.num_frames, args.saved_fps, args.seed) == (124, 24, 42)
  assert args.negative_prompt == "blur"
  assert args.skip_negative_prompt is True
  assert args.generator_device == "cpu"
  assert args.extra_input_kwargs == {
    "guidance_scale": 3.5,
    "cfg_normalization": False,
  }
  assert resolve([]).saved_fps == 8


def test_compile_components_options_and_legacy_union():
  args = resolve([
    "--compile-config",
    "vae,text,repeated_blocks=false,dynamic=false,cuda_graph=true,full_graph=true,max_autotune=true",
  ])
  assert args.compile is False
  assert args.compile_vae is True
  assert args.compile_text_encoder is True
  assert args.disable_compile_repeated_blocks is True
  assert args.compile_dynamic is False
  assert args.cuda_graph is True
  assert args.compile_full_graph is True
  assert args.max_autotune is True

  args = resolve(["--compile", "--compile-config", "vae"])
  assert args.compile is True
  assert args.compile_vae is True
  assert args.compile_dynamic is None


def test_offload_modes_defaults_overrides_and_validation():
  args = resolve(["--offload-config", "layerwise,text=true,text_transfer_buckets=2"])
  assert args.offload_type == "layerwise"
  assert args.module_layerwise_cpu_offload is True
  assert args.layerwise_async_transfer is True
  assert args.layerwise_transfer_buckets == 4
  assert args.layerwise_text_transfer_buckets == 2

  args = resolve(["--offload-config", "sequential_cpu_offload"])
  assert args.sequential_cpu_offload is True
  assert args.cpu_offload is False
  with pytest.raises(ValueError, match="does not accept keys"):
    resolve(["--offload-config", "cpu_offload,async_transfer=true"])
  with pytest.raises(ValueError, match="requires an svdq"):
    resolve(["--offload-config", "svdq"])


def test_svdq_offload_contains_all_migrated_options():
  args = resolve([
    "--quantize-config",
    "svdq_int4_r32_dq",
    "--offload-config",
    "svdq,async_transfer=false,transfer_buckets=2,persistent_buckets=1,persistent_bins=1,"
    "offload_quantized_layers_to_cpu=true,defer_move_to_execution_device=true",
  ])
  assert args.offload_type == "svdq"
  assert args.module_layerwise_cpu_offload is False
  assert args.svdq_kwargs["layerwise_offload"] is True
  assert args.svdq_kwargs["async_transfer"] is False
  assert args.svdq_kwargs["transfer_buckets"] == 2
  assert args.svdq_kwargs["offload_quantized_layers_to_cpu"] is True
  assert args.svdq_kwargs["defer_move_to_execution_device"] is True
  with pytest.raises(ValueError, match="Unknown --svdq-config keys"):
    resolve(["--quantize-config", "svdq_int4_r32_dq", "--svdq-config", "layerwise_offload=true"])


def test_component_quantize_aliases_and_vae_rejection():
  args = resolve(["--quantize-config", "float8_per_row,text:float8_wo"])
  assert args.quantize_type == "float8_per_row"
  assert args.quantize_fields["text_encoder"] == "float8_weight_only"
  args = resolve(["--quantize-config", "int8_per_row,text:int8_wo"])
  assert args.quantize_fields["text_encoder"] == "int8_weight_only"
  with pytest.raises(Exception, match="VAE quantization is not available"):
    parse_quantize_params("float8_per_row,vae:float8_wo")


def test_extra_vae_flags():
  args = resolve(["--extra-config", "vae_tiling=true,vae_slicing=true"])
  assert args.vae_tiling is True
  assert args.vae_slicing is True
  with pytest.raises(ValueError, match="Unknown --extra-config keys"):
    resolve(["--extra-config", "unknown=true"])


def test_layerwise_targets_include_all_components_behind_block_adapter():
  pipe = SimpleNamespace(
    components={
      "transformer": torch.nn.Linear(2, 2),
      "text_encoder": torch.nn.Linear(2, 2),
      "vae": torch.nn.Linear(2, 2),
    })
  adapter = BlockAdapter(pipe=pipe, transformer=pipe.components["transformer"])
  targets = _resolve_generic_offload_targets(adapter)
  assert [name for name, _ in targets] == ["transformer", "text_encoder", "vae"]


@pytest.mark.parametrize("flag", [
  "--steps",
  "--height",
  "--width",
  "--seed",
  "--num-frames",
  "--fps",
  "--extra-input-kwargs",
  "--generator-device",
  "--cpu-offload",
  "--sequential-cpu-offload",
  "--layerwise-offload",
  "--module-layerwise-cpu-offload",
  "--layerwise-async-transfer",
  "--layerwise-transfer-buckets",
  "--adaln-host-residency",
  "--adaln-online",
  "--device-map-balance",
  "--vae-tiling",
  "--vae-slicing",
  "--compile-vae",
  "--compile-text-encoder",
  "--compile-controlnet",
  "--compile-full-graph",
  "--force-compile-dynamic",
  "--cuda-graph",
  "--max-autotune",
  "--disable-compile-repeated-blocks",
  "--config",
  "--config-path",
  "--ray-use-compile",
  "--disable-per-row",
])
def test_removed_flags_are_rejected(flag):
  with pytest.raises(SystemExit):
    parser.parse_args([flag])


def test_quantize_config_precision_plan_parses_via_unified_parser():
  from cache_dit.config_specs import parse_quantize_params, resolve_param_pairs, QUANTIZE_PARAM_SPECS

  raw = parse_quantize_params(
    "float8_per_row,precision_plan=attn.to_q:float8_wo+attn.to_k:float8_per_row")
  assert raw["precision_plan"] == "attn.to_q:float8_wo+attn.to_k:float8_per_row"
  fields = resolve_param_pairs(raw, QUANTIZE_PARAM_SPECS, "--quantize-config")
  assert fields["precision_plan"] == {
    "attn.to_q": "float8_weight_only",
    "attn.to_k": "float8_per_row",
  }
