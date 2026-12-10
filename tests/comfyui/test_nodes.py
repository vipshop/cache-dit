import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from comfyui import nodes


class _FakeRuntime:

  def __init__(self):
    self.data = None

  def infer(self, data, *, images=None, mask=None):
    del images, mask
    self.data = data
    output = SimpleNamespace(image=[Image.new("RGB", (4, 4), "green")], video=None)
    return output, [{"accumulated_cached_steps": 1}], {"size": "4x4"}


def test_sample_keeps_auto_fields_out(monkeypatch):
  runtime = _FakeRuntime()
  monkeypatch.setattr(nodes, "RUNTIMES", SimpleNamespace())
  result = nodes.CacheDiTSample().generate(
    runtime,
    prompt="cat",
    negative_prompt="",
    width=0,
    height=0,
    num_inference_steps=0,
    seed=7,
    guidance_scale=-1.0,
    true_cfg_scale=-1.0,
    seconds=0.0,
    num_frames=0,
    fps=0.0,
  )
  assert runtime.data == {"prompt": "cat", "seed": 7}
  image, video = result["result"]
  assert image.shape == (1, 4, 4, 3)
  assert video is None
  assert result["ui"]["cache_dit"]["cache_stats"][0]["accumulated_cached_steps"] == 1


def test_node_mappings():
  assert nodes.NODE_CLASS_MAPPINGS["CacheDiTModel"] is nodes.CacheDiTModel
  assert nodes.NODE_CLASS_MAPPINGS["CacheDiTSample"] is nodes.CacheDiTSample


def test_model_passes_explicit_device_and_accepts_legacy_inputs(monkeypatch):
  monkeypatch.setattr(nodes, "RUNTIMES", SimpleNamespace(acquire=lambda args: args))
  node = nodes.CacheDiTModel()
  legacy_inputs = ("flux2_klein_4b", "T2I", "", 1, 0, "", "", "auto")

  assert node.INPUT_TYPES()["optional"]["ray_device"][0] == ["cuda", "npu"]
  assert node.load(*legacy_inputs)[0].ray_device == "cuda"
  assert node.load(*legacy_inputs, ray_device="npu")[0].ray_device == "npu"


def test_ascend_example_widget_positions():
  path = Path(
    __file__).resolve().parents[2] / "comfyui/examples/flux2_klein_4b_ascend_quickstart.json"
  workflow = json.loads(path.read_text())
  model_node = next(node for node in workflow["nodes"] if node["type"] == "CacheDiTModel")
  schema = nodes.CacheDiTModel.INPUT_TYPES()
  widget_names = [*schema["required"], *schema["optional"]]
  inputs = dict(zip(widget_names, model_node["widgets_values"], strict=True))
  assert inputs["ray_device"] == "npu"
  assert inputs["ray_transfer_backend"] == "auto"
  assert inputs["warmup"] >= 1
