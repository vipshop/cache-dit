from __future__ import annotations

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

from cache_dit.cli.serve.app import create_app
from conftest import FakeExample, make_args, png_bytes


def test_generations_b64_health_models_and_content(example, tmp_path):
  app = create_app(example, make_args(tmp_path))
  client = TestClient(app)

  assert client.get("/health").json()["status"] == "ok"
  assert client.get("/v1/models").json()["data"][0]["id"] == "fake"
  response = client.post(
    "/v1/images/generations",
    json={
      "model": "fake",
      "prompt": "a cat",
      "size": "32x32",
      "seed": 7,
      "num_inference_steps": 4,
      "response_format": "b64_json",
    },
  )
  assert response.status_code == 200, response.text
  payload = response.json()
  assert payload["seed"] == 7
  assert payload["size"] == "32x32"
  image = Image.open(io.BytesIO(base64.b64decode(payload["data"][0]["b64_json"])))
  assert image.size == (32, 32)

  response = client.post(
    "/v1/images/generations",
    json={
      "prompt": "a cat",
      "size": "32x32",
      "response_format": "url"
    },
  )
  url = response.json()["data"][0]["url"]
  content = client.get(url)
  assert content.status_code == 200
  assert Image.open(io.BytesIO(content.content)).size == (32, 32)
  with client:
    pass
  assert example.closed


def test_protocol_error_envelope(example, tmp_path):
  client = TestClient(create_app(example, make_args(tmp_path)))
  response = client.post("/v1/images/generations", json={"prompt": "x", "n": 2})
  assert response.status_code == 400
  assert response.json()["error"]["param"] == "n"
  response = client.post("/v1/images/generations", json={"prompt": "x", "stream": True})
  assert response.status_code == 400
  response = client.post("/v1/images/generations", json={"prompt": "x", "size": "31x31"})
  assert response.status_code == 400
  response = client.post("/v1/images/generations", json={"model": "other", "prompt": "x"})
  assert response.status_code == 404
  assert response.json()["error"]["code"] == "not_found"


def test_fixed_sample_sigmas_locks_steps(tmp_path):
  example = FakeExample(sample_sigmas=[1.0, 0.8, 0.6, 0.4])
  client = TestClient(create_app(example, make_args(tmp_path)))
  response = client.post("/v1/images/generations", json={"prompt": "x", "num_inference_steps": 2})
  assert response.status_code == 400
  assert response.json()["error"]["code"] == "steps_locked"
  response = client.post("/v1/images/generations", json={"prompt": "x", "num_inference_steps": 4})
  assert response.status_code == 200


def test_actual_config_steps_mask_locks_steps(tmp_path):
  example = FakeExample(steps_mask=False)
  example.args._serve_locked_steps = 4
  client = TestClient(create_app(example, make_args(tmp_path)))
  response = client.post("/v1/images/generations", json={"prompt": "x", "num_inference_steps": 2})
  assert response.status_code == 400
  assert response.json()["error"]["code"] == "steps_locked"
  response = client.post("/v1/images/generations", json={"prompt": "x", "num_inference_steps": 4})
  assert response.status_code == 200


def test_edits_single_and_multiple_images(edit_example, tmp_path):
  client = TestClient(create_app(edit_example, make_args(tmp_path)))
  files = [
    ("image", ("a.png", png_bytes(), "image/png")),
    ("prompt", (None, "make it blue")),
    ("size", (None, "32x32")),
  ]
  response = client.post("/v1/images/edits", files=files)
  assert response.status_code == 200, response.text

  files = [
    ("image", ("a.png", png_bytes(), "image/png")),
    ("image", ("b.png", png_bytes(color="black"), "image/png")),
    ("prompt", (None, "combine the inputs")),
    ("size", (None, "32x32")),
  ]
  response = client.post("/v1/images/edits", files=files)
  assert response.status_code == 200, response.text
  response = client.post("/v1/images/edits", files=[("prompt", (None, "missing image"))])
  assert response.status_code in (400, 422)


def test_edits_accepts_openai_sdk_array_field(edit_example, tmp_path):
  client = TestClient(create_app(edit_example, make_args(tmp_path)))
  files = [
    ("image[]", ("a.png", png_bytes(), "image/png")),
    ("image[]", ("b.png", png_bytes(color="black"), "image/png")),
    ("prompt", (None, "combine the inputs")),
    ("size", (None, "32x32")),
  ]
  response = client.post("/v1/images/edits", files=files)
  assert response.status_code == 200, response.text


def test_edit_mask_uses_openai_alpha_semantics(edit_example, tmp_path):
  captured = {}

  def infer(kwargs, *, seed=None):
    captured.update(kwargs)
    return edit_example.pipe(**kwargs)

  edit_example.infer = infer
  client = TestClient(create_app(edit_example, make_args(tmp_path)))
  mask = Image.new("RGBA", (16, 16), (255, 255, 255, 255))
  mask.putpixel((0, 0), (0, 0, 0, 0))
  buffer = io.BytesIO()
  mask.save(buffer, format="PNG")
  files = [
    ("image", ("a.png", png_bytes(), "image/png")),
    ("mask", ("mask.png", buffer.getvalue(), "image/png")),
    ("prompt", (None, "edit the transparent pixel")),
    ("size", (None, "32x32")),
  ]
  response = client.post("/v1/images/edits", files=files)
  assert response.status_code == 200, response.text
  mapped_mask = captured["mask_image"]
  assert mapped_mask.mode == "L"
  assert mapped_mask.getpixel((0, 0)) == 255
  assert mapped_mask.getpixel((31, 31)) == 0

  files = [
    ("image", ("a.png", png_bytes(), "image/png")),
    ("mask", ("mask.png", png_bytes(), "image/png")),
    ("prompt", (None, "missing alpha")),
  ]
  response = client.post("/v1/images/edits", files=files)
  assert response.status_code == 400
  assert response.json()["error"]["code"] == "invalid_mask"


def test_task_gate_and_api_key(example, tmp_path):
  client = TestClient(create_app(example, make_args(tmp_path, api_key="secret")))
  assert client.get("/health").status_code == 200
  assert client.get("/v1/models").status_code == 401
  assert client.get("/v1/models", headers={"Authorization": "Bearer secret"}).status_code == 200
  files = [
    ("image", ("a.png", png_bytes(), "image/png")),
    ("prompt", (None, "edit")),
  ]
  response = client.post(
    "/v1/images/edits",
    files=files,
    headers={"Authorization": "Bearer secret"},
  )
  assert response.status_code == 400
  assert response.json()["error"]["code"] == "invalid_value"
