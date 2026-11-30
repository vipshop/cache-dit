"""Regression tests for image response encoding and scheduling."""

from __future__ import annotations

import asyncio
import base64
import io
import threading
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from cache_dit.cli.serve.app import create_app
from cache_dit.cli.serve.engine import ServeEngine
from cache_dit.cli.serve.store import OutputStore
from conftest import make_args, png_bytes


def test_default_jpeg_and_explicit_lossless_png(example, tmp_path):
  client = TestClient(create_app(example, make_args(tmp_path)))
  response = client.post("/v1/images/generations", json={"prompt": "x", "size": "32x32"})
  assert response.status_code == 200, response.text
  payload = response.json()
  assert payload["output_format"] == "jpeg"
  assert payload["output_bytes"] > 0
  assert payload["serialization_time_s"] >= 0
  image = Image.open(io.BytesIO(base64.b64decode(payload["data"][0]["b64_json"])))
  assert image.format == "JPEG"
  assert image.size == (32, 32)

  response = client.post(
    "/v1/images/generations",
    json={
      "prompt": "x",
      "size": "32x32",
      "output_format": "png"
    },
  )
  payload = response.json()
  assert payload["output_format"] == "png"
  image = Image.open(io.BytesIO(base64.b64decode(payload["data"][0]["b64_json"])))
  assert image.format == "PNG"
  assert image.getpixel((0, 0)) == (40, 120, 200)


def test_edits_also_default_to_jpeg(edit_example, tmp_path):
  client = TestClient(create_app(edit_example, make_args(tmp_path)))
  response = client.post(
    "/v1/images/edits",
    files=[("image", ("a.png", png_bytes(), "image/png")), ("prompt", (None, "edit"))],
  )
  assert response.status_code == 200, response.text
  payload = response.json()
  assert payload["output_format"] == "jpeg"
  image = Image.open(io.BytesIO(base64.b64decode(payload["data"][0]["b64_json"])))
  assert image.format == "JPEG"


def test_store_reuses_memory_bytes_and_skips_url_base64(tmp_path):
  store = OutputStore(str(tmp_path))
  image = Image.new("RGB", (16, 16), (20, 40, 60))
  with (
      patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected disk readback")),
      patch("cache_dit.cli.serve.store.base64.b64encode", wraps=base64.b64encode) as encode,
  ):
    record, payload, output_bytes = store.save(
      image,
      output_format="png",
      seed=0,
      size="16x16",
      include_b64=True,
    )
    url_record, url_payload, url_bytes = store.save(
      image,
      output_format="png",
      seed=0,
      size="16x16",
      include_b64=False,
    )
  assert encode.call_count == 1
  assert base64.b64decode(payload) == record.path.read_bytes()
  assert output_bytes == record.path.stat().st_size
  assert url_payload is None
  assert url_record.path.read_bytes() == record.path.read_bytes()
  assert url_bytes == output_bytes


def test_encoding_releases_the_inference_lock(example, tmp_path):
  engine = ServeEngine(
    example,
    served_model_name="fake",
    output_dir=str(tmp_path),
    public_url=None,
  )
  encoding_started = threading.Event()
  release_encoding = threading.Event()
  second_inference_started = threading.Event()
  original_save = engine.store.save
  original_infer = example.infer
  inference_calls = 0

  def infer(kwargs, *, seed=None):
    nonlocal inference_calls
    inference_calls += 1
    if inference_calls == 2:
      second_inference_started.set()
    return original_infer(kwargs, seed=seed)

  def slow_save(*args, **kwargs):
    encoding_started.set()
    if not release_encoding.wait(5):
      raise RuntimeError("timed out waiting to finish the test encoding")
    return original_save(*args, **kwargs)

  example.infer = infer
  engine.store.save = slow_save
  data = {
    "prompt": "x",
    "size": "32x32",
    "seed": 0,
    "response_format": "b64_json",
    "output_format": "jpeg",
  }

  async def run_test():
    first = asyncio.create_task(engine.run(data, base_url="http://testserver/"))
    assert await asyncio.to_thread(encoding_started.wait, 2)
    second = asyncio.create_task(engine.run(data, base_url="http://testserver/"))
    second_started = await asyncio.to_thread(second_inference_started.wait, 2)
    release_encoding.set()
    await asyncio.gather(first, second)
    assert second_started

  asyncio.run(run_test())
  assert inference_calls == 2
