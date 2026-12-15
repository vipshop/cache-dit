import pytest

from comfyui.config import ConfigError, build_args, load_key, parse_launch_yaml


def test_launch_yaml_fn_bn_roundtrip():
  args = build_args(
    "flux",
    launch_yaml="cache:\n  type: DBCache\n  fn: 1\n  bn: 1\n",
    warmup=0,
  )
  assert args.Fn_compute_blocks == 1
  assert args.Bn_compute_blocks == 1


def test_cache_none_is_rejected():
  with pytest.raises(ConfigError, match="Unsupported cache type"):
    parse_launch_yaml("cache:\n  type: none\n")


def test_legacy_cache_schema_is_rejected():
  with pytest.raises(ConfigError):
    parse_launch_yaml("cache_config:\n  residual_diff_threshold: 0.1\n")


def test_task_mismatch_is_node_error():
  with pytest.raises(ConfigError):
    build_args("minimax_h3", task="T2I")


def test_load_key_tracks_steps_but_not_request_fields():
  args = build_args("flux", launch_yaml="cache:\n  type: DBCache\n  rdt: 0.12\n", warmup=0)
  first = load_key(args)
  args.prompt = "another prompt"
  args.seed = 123
  args.width = 512
  assert load_key(args) == first
  args.num_inference_steps = 4
  assert load_key(args) != first
  args.residual_diff_threshold = 0.2
  assert load_key(args) != first


def test_ray_device_defaults_and_load_key():
  cuda = build_args("flux2_klein_4b")
  npu = build_args("flux2_klein_4b", ray_device="npu")
  assert cuda.ray_device == "cuda"
  assert npu.ray_device == "npu"
  assert load_key(cuda) != load_key(npu)


@pytest.mark.parametrize(("task", "model"), [("T2I", "flux2_klein_4b"),
                                             ("IE2I", "flux2_klein_4b_edit")])
def test_npu_recipe_uses_existing_w8a8_backend(tmp_path, task, model):
  checkpoint = tmp_path / "FLUX.2-klein-4B"
  checkpoint.mkdir()
  args = build_args(
    str(checkpoint),
    task=task,
    ray_device="npu",
    launch_yaml="quantize:\n  quant_type: w8a8_npu\n",
  )
  assert args.model == model
  assert args.executor == "ray"
  assert args.quantize_fields["backend"] == "mindiesd"


@pytest.mark.parametrize("ray_device", ["cpu", None])
def test_invalid_ray_device_is_node_error(ray_device):
  with pytest.raises(ConfigError):
    build_args("flux2_klein_4b", ray_device=ray_device)
