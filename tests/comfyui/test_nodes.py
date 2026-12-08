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
